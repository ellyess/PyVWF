"""Bias correction utilities for PyVWF."""

import warnings

import numpy as np
from scipy.optimize import brentq, minimize

from pyvwf.wind import (
    fast_simulate_cf,
    interpolate_wind,
    prepare_offset_arrays,
    train_simulate_wind_from_ws,
)
from pyvwf.time_utils import parse_time_slice
from pyvwf.metrics import weighted_mean


def calculate_scalar(gen_cf, time_res):
    """Calculate multiplicative (scalar) correction factors.

    Args:
        gen_cf: DataFrame with observed and simulated capacity factors.
        time_res: Time resolution used for aggregation.

    Returns:
        pandas.DataFrame: DataFrame with ``year``, ``time_slice``, ``cluster``,
        ``obs``, ``sim``, and ``scalar`` columns.
    """

    def weighted_avg(group_df, whole_df, values, weights, required=("obs", "sim")):
        """Compute a weighted average for a group, over the ROWS THAT HAVE A VALUE.

        ``sim`` exists for every turbine but ``obs`` does not. Dividing by the
        group's whole capacity would count plants that reported nothing in the
        denominator while the numerator skipped them, scaling ``obs`` down by
        the reporting fraction and leaving ``sim`` untouched, so the scalar
        came out as ``true_scalar * reporting_fraction``. On the real US fleet
        only 43% of capacity reports monthly, which turned a correct scalar of
        1.09 into 0.47 and made the correction worse than no correction at all,
        in-sample as well as out.

        The presence mask is shared across ``required`` rather than computed per
        column, so ``obs`` and ``sim`` are averaged over the SAME plants. Masking
        each column against only its own presence puts ``obs`` over the reporters
        and ``sim`` over the whole fleet, and the ratio then compares two
        different samples: the plant-to-plant spread in ``sim`` no longer cancels
        and the scalar carries the difference. That is harmless when reporting is
        independent of output, but reporting is not independent of output, and at
        the 43% reporting rate above a moderate correlation biases the scalar by
        about 7%, a strong one by about 14%, always in the same direction.
        """
        idx = group_df.index
        w = whole_df.loc[idx, weights]
        present = w.notna()
        for col in required:
            present &= whole_df.loc[idx, col].notna()
        v = whole_df.loc[idx, values]
        # min_count=1 so an all-missing group returns NaN rather than 0.0
        # (an empty sum is 0.0 by default), and NaN/0 keeps that NaN.
        # The mask is shared across ``required``, so it is applied here rather
        # than left to weighted_mean's own per-value masking.
        return weighted_mean(v.where(present), w.where(present))

    df = gen_cf.groupby([time_res, "cluster", "year"]).agg(
        {
            "obs": lambda x: weighted_avg(x, gen_cf, "obs", "capacity"),
            "sim": lambda x: weighted_avg(x, gen_cf, "sim", "capacity"),
        }
    )

    df["scalar"] = df["obs"] / df["sim"]

    df = df.reset_index()
    df.columns = ["time_slice", "cluster", "year", "obs", "sim", "scalar"]

    return df[["year", "time_slice", "cluster", "obs", "sim", "scalar"]]


#: Width of each step the bracketed search takes outward from zero, in m/s,
#: while it looks for a change of sign in the residual.
OFFSET_BRACKET_STEP = 0.5

#: The bracketed search's tolerance on the offset itself, in m/s.
OFFSET_XTOL = 1e-6

#: The interval every offset search is confined to, in m/s: the per-cluster
#: bracketed search and the country-level joint fit. A root at either end, to
#: within ``OFFSET_XTOL``, is refused. ``fit_quality`` and the reachability
#: work read this limit, so it is named once.
OFFSET_BOUNDS = (-10.0, 10.0)

#: Largest capacity-factor residual the bracketed search may leave. Brent's
#: method converges to within ``OFFSET_XTOL`` of the root, and the capacity
#: factor changes by at most about 0.2 per m/s of offset, so a genuine root
#: leaves a residual near 2e-7. A larger one means the residual changed sign by
#: jumping, not by crossing zero: an off-curve value dropping out of the mean.
BRACKETED_MAX_RESIDUAL = 1e-6

#: Stopping tolerances of the country-level joint offset fit. Its objective is
#: the squared capacity-factor error, about 1e-4 at the start of a typical
#: fit, and L-BFGS-B divides the change in it by ``max(|f|, 1)``, so ``ftol``
#: acts as an absolute threshold. At the former 1e-6, a fit whose first step
#: lowered the squared error by less than that stopped there: an error of
#: 3e-3 capacity factor was left in full, with the offsets still at zero. At
#: 1e-12 the fit stops once the error is near 1e-6, and ``gtol`` stops it
#: near 1e-7, the same scale as ``BRACKETED_MAX_RESIDUAL``. Tighter still,
#: the line search runs into rounding and reports an abnormal end.
JOINT_FIT_FTOL = 1e-12
JOINT_FIT_GTOL = 1e-8


def _find_offset_bracketed(
    row,
    offset_arrays,
    bounds=OFFSET_BOUNDS,
    bracket_step=OFFSET_BRACKET_STEP,
    xtol=OFFSET_XTOL,
    residual_tolerance=BRACKETED_MAX_RESIDUAL,
):
    """The offset at which the simulated capacity factor equals the observed one.

    Steps outward from zero, in the direction that moves the simulation toward
    the observation, until the residual changes sign; then solves that bracket
    with Brent's method. So it returns the root nearest zero on that side, as
    the iterative search it replaced aimed to. The capacity factor is not
    monotonic in the offset once enough speeds pass the cut-out, which is why
    the bracket is found by stepping rather than taken from the bounds.

    Args:
        row: Row with ``obs``, ``scalar`` and the cluster's identity.
        offset_arrays: Pre-extracted numpy arrays from ``prepare_offset_arrays``.
        bounds: The search is confined to this interval, in m/s.
        bracket_step: Width of each outward step, in m/s.
        xtol: Tolerance on the offset, in m/s.
        residual_tolerance: Largest capacity-factor residual accepted.

    Returns:
        float: The offset, or ``np.nan`` when the search refuses: the residual
        does not change sign before a bound (no root inside the bounds on that
        side), the root lies at a bound, or the residual at the root exceeds
        ``residual_tolerance``. Each refusal is explicit, never a value at the
        edge of the interval.
    """
    lo, hi = float(bounds[0]), float(bounds[1])

    def residual(offset):
        return float(row.obs - fast_simulate_cf(offset_arrays, row.scalar, offset))

    start = 0.0
    f_start = residual(start)
    if not np.isfinite(f_start):
        return np.nan
    if f_start == 0.0:
        return start
    direction = 1.0 if f_start > 0 else -1.0  # observed above simulated: raise the speed
    a, f_a = start, f_start
    while True:
        b = min(max(a + direction * bracket_step, lo), hi)
        f_b = residual(b)
        if not np.isfinite(f_b):
            return np.nan
        if f_b == 0.0:
            root = b
            break
        if np.sign(f_b) != np.sign(f_a):
            root = brentq(residual, min(a, b), max(a, b), xtol=xtol)
            break
        if b in (lo, hi):
            return np.nan  # no change of sign inside the bounds
        a, f_a = b, f_b
    if min(abs(root - lo), abs(root - hi)) <= xtol:
        return np.nan  # a root at the edge of the search is not accepted
    if abs(residual(root)) > residual_tolerance:
        return np.nan
    return float(root)


def find_offset(
    row,
    turb_info,
    reanalysis,
    powerCurveFile,
    bounds=OFFSET_BOUNDS,
    verbose=False,
    seasons=None,
    cluster_ws=None,
):
    """Optimize the additive offset correction factor.

    Solves for the root with :func:`_find_offset_bracketed`: a bracket found by
    stepping outward from zero, then Brent's method, refusing a result at a
    bound or with a residual above :data:`BRACKETED_MAX_RESIDUAL`.

    Args:
        row (pandas.Series): Row with ``year``, ``cluster``, ``time_slice``, ``obs``, ``sim``, ``scalar``.
        turb_info (pandas.DataFrame): Turbine metadata including height and coordinates.
        reanalysis (xarray.Dataset): Wind parameters on a grid.
        powerCurveFile (pandas.DataFrame): Capacity factor vs. wind speed curves.
        bounds (tuple): The interval the search is confined to, in m/s
            (default: ``OFFSET_BOUNDS``, -10 to 10). A root at either end is
            refused.
        verbose (bool): Print warnings for failed optimizations (default: False).
        seasons: Optional season-name → month-list mapping, for regions
            whose seasons differ from the Northern-Hemisphere defaults.
            Default None keeps the hardcoded NH season months.
        cluster_ws (dict, optional): Each cluster's hub-height winds over the
            whole of ``reanalysis``, ``interpolate_wind(reanalysis, units)`` for
            the cluster's units, keyed by cluster. The row's period is then cut
            from them rather than interpolated again. Interpolation is pointwise
            in time, so the winds are the same to the bit; a fit over many
            periods per cluster spent most of its time interpolating them.

    Returns:
        float: The offset, or np.nan when the search refuses (see
        :func:`_find_offset_bracketed`) or the cluster has no units.
    """
    # Parse time slice to months
    months = parse_time_slice(row["time_slice"], seasons)

    def in_period(data):
        return np.logical_and(data.time.dt.year == row.year, data.time.dt.month.isin(months))

    # Pre-filter cluster turbines once
    cluster_turbs = turb_info.loc[turb_info["cluster"] == row.cluster].copy()

    # Handle case where cluster filtering returns empty
    if len(cluster_turbs) == 0:
        if verbose:
            print(
                f"Warning: No turbines found for cluster={row.cluster} (available: {sorted(turb_info['cluster'].unique())})"
            )
        return np.nan

    if cluster_ws is None:
        unc_ws = interpolate_wind(reanalysis.sel(time=in_period(reanalysis)), cluster_turbs)
    else:
        # Cut in the winds' own memory order. A boolean selection returns C
        # order, interpolating the period returns interpolate_wind's order,
        # which is time-contiguous, and the time mean in fast_simulate_cf sums
        # in memory order: in C order the offsets moved in the last bit.
        full = cluster_ws[row.cluster]
        unc_ws = full.sel(time=in_period(full))
        if full.values.flags.f_contiguous:
            unc_ws = unc_ws.copy(data=np.asfortranarray(unc_ws.values))

    # Pre-extract numpy arrays for fast iteration (avoids xarray overhead per iteration)
    offset_arrays = prepare_offset_arrays(unc_ws, powerCurveFile)

    offset = _find_offset_bracketed(row, offset_arrays, bounds=bounds)

    # Optional warning for failed optimizations
    if verbose and np.isnan(offset):
        print(
            f"Warning: Offset optimization failed for cluster={row.cluster}, "
            f"year={row.year}, time_slice={row['time_slice']}"
        )

    return offset


def find_offsets_country_level(
    year,
    time_slice,
    obs_country_cf,
    scalars_by_cluster,
    turb_info,
    reanalysis,
    powerCurveFile,
    seasons=None,
):
    """Optimize offsets for all clusters in country-level mode.

    For country-level data, all clusters share the same country-wide observation.
    This function optimizes each cluster's offset simultaneously to minimize the
    error when aggregated to country level.

    Args:
        year: Year to process
        time_slice: Time period (e.g., '1/1' for fixed, 'winter' for season)
        obs_country_cf: Observed country-wide capacity factor
        scalars_by_cluster: Dict mapping cluster ID to scalar value
        turb_info: Turbine/grid point metadata with cluster assignments
        reanalysis: xarray Dataset with wind data
        powerCurveFile: Power curve lookup table
        seasons: Optional season-name → month-list mapping, for regions
            whose seasons differ from the Northern-Hemisphere defaults.
            Default None keeps the hardcoded NH season months.

    Returns:
        dict: Mapping of cluster ID to optimized offset value. Every offset
        of the period is NaN, with a warning, when the fit raises, does not
        converge, or puts any offset within ``OFFSET_XTOL`` of a bound.
    """
    # Parse time_slice to month list
    months = parse_time_slice(time_slice, seasons)

    # Filter reanalysis to time period
    reanalysis_period = reanalysis.sel(
        time=np.logical_and(reanalysis.time.dt.year == year, reanalysis.time.dt.month.isin(months))
    )

    # Get cluster IDs
    clusters = sorted(turb_info["cluster"].unique())

    # Get capacity weights for aggregation
    capacity_by_cluster = turb_info.groupby("cluster")["capacity"].sum()

    # Each cluster's hub-height winds, interpolated once per period. The
    # objective used to interpolate them again on every evaluation, which the
    # optimiser calls several times per iteration; interpolation does not
    # depend on the offsets, so the result is the same to the bit.
    cluster_ws: dict = {}

    def objective(offsets):
        """Objective function: squared error between simulated and observed country CF."""
        cluster_cfs = []
        cluster_weights = []

        for i, cluster_id in enumerate(clusters):
            scalar = scalars_by_cluster.get(cluster_id, 1.0)
            offset = offsets[i]

            if cluster_id not in cluster_ws:
                continue

            # Simulate with this cluster's corrections
            mean_cf = train_simulate_wind_from_ws(
                cluster_ws[cluster_id], powerCurveFile, scalar, offset
            )

            cluster_cfs.append(mean_cf)
            cluster_weights.append(capacity_by_cluster[cluster_id])

        # Aggregate to country level (capacity-weighted average)
        if len(cluster_cfs) == 0 or sum(cluster_weights) == 0:
            return 1e6  # Large penalty

        country_cf_sim = sum(cf * w for cf, w in zip(cluster_cfs, cluster_weights)) / sum(
            cluster_weights
        )

        # Return squared error
        return (country_cf_sim - obs_country_cf) ** 2

    # Initial guess: all offsets = 0
    x0 = np.zeros(len(clusters))

    bounds = [OFFSET_BOUNDS for _ in clusters]

    # A failed joint fit is refused, never replaced by a value: every offset of
    # the period is NaN, so format_bc_factors leaves the year out of each
    # cluster's accepted years, as the turbine-level search does for its own
    # refusals. The offsets are fitted jointly, so one that sits on a bound
    # conditions all the others, and the whole period is refused with it.
    refused = {cluster_id: np.nan for cluster_id in clusters}
    where = f"year={year}, time_slice={time_slice}"
    try:
        # Inside the try, so an interpolation that raises is refused like any
        # other failure of the fit, as it was when the objective interpolated.
        for cluster_id in clusters:
            cluster_turbs = turb_info[turb_info["cluster"] == cluster_id]
            if len(cluster_turbs):
                cluster_ws[cluster_id] = interpolate_wind(reanalysis_period, cluster_turbs)
        result = minimize(
            objective,
            x0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 50, "ftol": JOINT_FIT_FTOL, "gtol": JOINT_FIT_GTOL},
        )
    except Exception as e:
        warnings.warn(f"Country offset fit raised for {where}; offsets refused: {e}", stacklevel=2)
        return refused
    if not result.success:
        warnings.warn(
            f"Country offset fit did not converge for {where}; offsets refused: {result.message}",
            stacklevel=2,
        )
        return refused
    x = np.asarray(result.x, dtype=float)
    lo, hi = np.array(bounds, dtype=float).T
    if np.any(np.isclose(x, lo, atol=OFFSET_XTOL) | np.isclose(x, hi, atol=OFFSET_XTOL)):
        warnings.warn(
            f"Country offset fit put an offset on a bound for {where}; offsets refused",
            stacklevel=2,
        )
        return refused
    return {cluster_id: float(x[i]) for i, cluster_id in enumerate(clusters)}
