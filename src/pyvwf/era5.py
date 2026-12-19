"""ERA5 reanalysis import and preprocessing utilities."""

import glob
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import cast

import xarray as xr
import warnings

import numpy as np


def unify_time_coordinate(ds):
    """Ensure the dataset uses a single ``time`` coordinate.

    Args:
        ds: Input dataset that may contain ``valid_time`` or ``time``.

    Returns:
        Dataset with a normalized ``time`` coordinate.
    """
    # CASE 1: both exist
    if "valid_time" in ds.coords and "time" in ds.coords:
        # check if values identical
        if ds["valid_time"].equals(ds["time"]):
            ds = ds.drop_vars("valid_time")
        else:
            # force rename valid_time → time, overwriting
            ds = ds.drop_vars("time")  # remove existing time first
            ds = ds.rename({"valid_time": "time"})  # now rename safely

    # CASE 2: only valid_time exists
    elif "valid_time" in ds.coords and "time" not in ds.coords:
        ds = ds.rename({"valid_time": "time"})

    # CASE 3: only time exists → nothing to do
    else:
        pass

    # Fix dimensions if needed
    if "valid_time" in ds.dims:
        ds = ds.rename_dims({"valid_time": "time"})
    return ds


def _normalise_longitudes(ds: xr.Dataset) -> xr.Dataset:
    """Bring a 0..360 longitude coordinate onto the [-180, 180] convention.

    The whole pipeline (bounding boxes, turbine metadata) speaks [-180, 180].
    ERA5 files arrive in either convention depending on the download route; a
    0..360 file sliced with a [-180, 180] bbox returns an empty or wrong
    subset SILENTLY, so the convention is normalised here, unconditionally,
    before any slicing. No-op for data already in [-180, 180].
    """
    if "lon" in ds.coords and float(ds.lon.max()) > 180.0:
        ds = ds.assign_coords(lon=((ds.lon + 180.0) % 360.0) - 180.0).sortby("lon")
    return ds


def _slice_bbox(ds: xr.Dataset, bbox: tuple[float, float, float, float]) -> xr.Dataset:
    """Slice a dataset to a lon/lat bounding box.

    Args:
        ds: Input dataset with ``lon`` and ``lat`` coordinates, longitudes in
            [-180, 180] (see ``_normalise_longitudes``).
        bbox: Tuple of ``(lon_min, lon_max, lat_min, lat_max)``.

    Returns:
        Dataset spatially subset to the bounding box.
    """
    lon_min, lon_max, lat_min, lat_max = bbox

    lat_desc = bool(ds.lat[0] > ds.lat[-1])
    lat_slice = slice(lat_max, lat_min) if lat_desc else slice(lat_min, lat_max)

    return ds.sel(lon=slice(lon_min, lon_max), lat=lat_slice)


def _extent_shortfall(ds: xr.Dataset, bbox: tuple[float, float, float, float]) -> dict[str, float]:
    """How far, per side, the loaded grid stops short of the requested bbox.

    A shortfall of up to one grid step is normal (the bbox need not fall on
    grid lines), so only sides short by more than one step are returned.
    """
    lon = np.asarray(ds["lon"].values, dtype=float)
    lat = np.asarray(ds["lat"].values, dtype=float)
    if lon.size == 0 or lat.size == 0:
        return {"west": float("inf")}
    step_lon = float(np.min(np.abs(np.diff(np.sort(lon))))) if lon.size > 1 else 0.25
    step_lat = float(np.min(np.abs(np.diff(np.sort(lat))))) if lat.size > 1 else 0.25
    lon_min, lon_max, lat_min, lat_max = bbox
    short = {
        "west": lon.min() - lon_min,
        "east": lon_max - lon.max(),
        "south": lat.min() - lat_min,
        "north": lat_max - lat.max(),
    }
    steps = {"west": step_lon, "east": step_lon, "south": step_lat, "north": step_lat}
    return {side: float(d) for side, d in short.items() if d > steps[side] + 1e-9}


def _read_era5_file(path, bbox, years):
    """One file's part of :func:`prep_era5`'s read: renamed, cut and loaded.

    Module level so a worker process can import it. Every step works on each
    time step and grid cell alone, so a file cut on its own matches its part of
    the whole record cut at once.
    """
    with xr.open_dataset(path) as ds:
        ds = unify_time_coordinate(ds)
        for old, new in [("longitude", "lon"), ("latitude", "lat")]:
            if old in ds.coords:
                ds = ds.rename({old: new})
        # 0..360 downloads sliced with [-180, 180] boxes fail silently: normalise.
        ds = _normalise_longitudes(ds)
        if bbox is not None:
            ds = _slice_bbox(ds, bbox)
        if years is not None:
            ds = ds.sel(time=slice(f"{years[0]}-01-01", f"{years[1]}-12-31"))
        return ds.load()


#: Environment variable setting how many processes :func:`prep_era5` reads the
#: files with. Reading them can take most of a run, and netCDF reads hold a
#: process-wide lock, so only processes read in parallel.
ERA5_WORKERS_ENV = "PYVWF_ERA5_WORKERS"


ROUGHNESS_TREATMENTS = ("stored", "derived")

#: The roughness lengths the inversion may return, in metres.
Z0_BOUNDS = (1e-6, 2.0)

#: Floor on a wind speed before it enters a logarithm or a division, in m/s.
WIND_SPEED_FLOOR = 1e-4

#: Smallest ``|w100 - w10|`` from which a roughness is derived, in m/s; below it
#: the profile is too flat to invert.
SHEAR_FLOOR = 1e-4


def log_roughness_from_shear(wind10: xr.DataArray, wind100: xr.DataArray) -> xr.DataArray:
    """The log of the roughness length z0, from the 10 m and 100 m wind speeds.

    Inverts the log wind profile between the two heights:
    ``ln z0 = (w100 ln 10 - w10 ln 100) / (w100 - w10)``. The one definition
    all three roughness routes use (``CONTEXT.md``, roughness route): the
    derivation at load in :func:`prep_era5`, the annual-mean field of the
    archived ``combine_era5_files.py`` (at tag ``archive/research-2026-10-27``)
    and the daily files of ``scripts/era5/combine.py``.

    Where the shear is near zero (``|w100 - w10| <= 1e-4``) or the result would
    give z0 of 1 m or more, the value is missing, then back-filled along time
    over whatever the caller passes. The routes pass different spans, so the
    fill reaches differently: :func:`prep_era5` passes one calendar year at a
    time (and then fills a year's trailing gap forward), ``scripts/era5/combine.py``
    one month, and the archived combiner its whole record. The result is
    clipped to the logs of :data:`Z0_BOUNDS`. The caller clips the speeds first
    and takes the exponential, because the routes differ there.

    Args:
        wind10: 10 m wind speed, m/s, already clipped away from zero.
        wind100: 100 m wind speed, m/s, already clipped away from zero.
    """
    num = wind100 * np.log(10) - wind10 * np.log(100)
    denom = wind100 - wind10
    # mask near-zero shear (this is what avoids divide-by-zero)
    denom = denom.where(np.abs(denom) > SHEAR_FLOOR)
    z0_log = num / denom
    # physically: log(z0) < 0  ->  z0 < 1 m
    z0_log = z0_log.where(z0_log < 0)
    z0_log = z0_log.bfill("time")
    # avoid insane roughness lengths
    return z0_log.clip(min=np.log(Z0_BOUNDS[0]), max=np.log(Z0_BOUNDS[1]))


#: The global attribute naming one file's ERA5 source. The ARCO fetch
#: (scripts/fetch/era5_arco.py) writes ``"arco"``; a file without it counts as CDS.
SOURCE_ATTR = "pyvwf_era5_source"
#: The ``expver`` of an ERA5T hour: the preliminary release, later replaced by
#: final ERA5 (``0001``).
ERA5T_EXPVER = "0005"


def era5_sources(files, years=None) -> dict:
    """Which ERA5 source each month read came from, and how many hours were ERA5T.

    Each file's header is read on its own, because ``xr.open_mfdataset`` keeps
    only the first file's global attributes and so cannot show a directory
    that mixes CDS and ARCO months. Only the time and ``expver`` variables
    are read, not the winds.

    Args:
        files: The ERA5 NetCDF files a run opens.
        years: The years the run reads, or None for every year in the files.
            Months and hours outside them are not counted, and a file with
            none inside them is skipped.

    Returns:
        dict: ``months`` maps each ERA5 source to its sorted ``YYYY-MM``
        months. ``era5t_hours`` counts the hours whose ``expver`` is ERA5T's.
        ``files_without_expver`` counts the files read with no ``expver``,
        none of whose time steps is counted in ``era5t_hours``; the
        pre-combined daily files carry none.
    """
    months: dict[str, set[str]] = {}
    era5t_hours = 0
    files_without_expver = 0
    for path in files:
        with xr.open_dataset(path) as header:
            header = unify_time_coordinate(header)
            times = header["time"].values
            read = np.ones(times.shape, dtype=bool)
            if years is not None:
                read = np.isin(times.astype("datetime64[Y]").astype(int) + 1970, list(years))
            if not read.any():
                continue
            source = str(header.attrs.get(SOURCE_ATTR, "cds"))
            months.setdefault(source, set()).update(
                times[read].astype("datetime64[M]").astype(str).tolist()
            )
            if "expver" not in header.variables:
                files_without_expver += 1
                continue
            era5t = header["expver"].astype(str).values == ERA5T_EXPVER
            era5t_hours += int((np.broadcast_to(era5t, times.shape) & read).sum())
    return {
        "months": {source: sorted(seen) for source, seen in sorted(months.items())},
        "era5t_hours": era5t_hours,
        "files_without_expver": files_without_expver,
    }


def _apply_roughness(ds, country, calc_z0, roughness):
    """:func:`prep_era5`'s roughness step, split out of it as CONTRIBUTING.md asks.

    Returns:
        ``(ds, applied)``: the loaded dataset with ``roughness`` set and the
        wind components dropped, and the treatment applied (None when
        ``calc_z0`` is False).
    """
    applied = None
    if calc_z0:
        ds = ds.drop_vars("fsr", errors="ignore")

        if roughness == "derived":
            # Asked for the per-timestep derivation, so a stored field is not
            # used even when the files carry one.
            missing = [v for v in ("u10", "v10") if v not in ds.data_vars]
            if missing:
                raise ValueError(
                    f"roughness='derived' needs the 10 m wind components, and the ERA5 "
                    f"files for {country} lack {missing}. The stored field is the only "
                    "roughness those files can supply."
                )
            ds = ds.drop_vars(["z0", "roughness"], errors="ignore")

        # Check if roughness already exists (from preprocessing)
        if "z0" in ds.data_vars or "roughness" in ds.data_vars:
            # Use existing pre-calculated roughness
            if "z0" in ds.data_vars:
                ds = ds.rename({"z0": "roughness"})
                print("Using pre-calculated roughness (z0) from combined ERA5 files")
            else:
                print("Using pre-calculated roughness from combined ERA5 files")

            applied = "stored"
            # Drop unnecessary wind component variables
            ds = ds.drop_vars(
                ["u100", "v100", "u10", "v10", "number", "expver"],
                errors="ignore",
            )
        else:
            applied = "derived"
            # Calculate roughness from wind shear (fallback if not preprocessed)
            print("Calculating surface roughness from 10m/100m wind shear...")

            # np.sqrt keeps the DataArray; numpy's stubs only say ndarray.
            wnd10m = cast(xr.DataArray, np.sqrt(ds["u10"] ** 2 + ds["v10"] ** 2))

            wnd10m = wnd10m.clip(min=WIND_SPEED_FLOOR)
            ds["wnd100m"] = ds["wnd100m"].clip(min=WIND_SPEED_FLOOR)

            # The fill stays inside each calendar year, back then forward, so a
            # year's roughness depends on that year's ERA5 alone. Filled along
            # the whole record, a year's last undefined hours took the next
            # year's value, which for a training run can be its test year
            # (docs/results.md#roughness-back-fill-within-each-year).
            year = ds["time"].dt.year.values
            axis = wnd10m.get_axis_num("time")
            z0_log = None
            undefined = []
            for y in np.unique(year):
                part = year == y
                filled = log_roughness_from_shear(
                    wnd10m.isel(time=part), ds["wnd100m"].isel(time=part)
                ).ffill("time")
                if z0_log is None:
                    z0_log = np.empty(wnd10m.shape, dtype=filled.dtype)
                index = [slice(None)] * wnd10m.ndim
                index[axis] = part
                z0_log[tuple(index)] = filled.transpose(*wnd10m.dims).values
                n_undefined = int(filled.isnull().all("time").sum())
                if n_undefined:
                    undefined.append(f"{y}: {n_undefined}")
            if undefined:
                warnings.warn(
                    f"ERA5 roughness for {country} is undefined for a whole year in some "
                    f"cells (year: cells) {', '.join(undefined)}; they stay missing, and so "
                    "does any wind interpolated from them.",
                    stacklevel=3,
                )

            ds["roughness"] = np.exp(xr.DataArray(z0_log, coords=wnd10m.coords, dims=wnd10m.dims))
            ds["roughness"] = ds["roughness"].clip(min=1e-6)  # prevents log(0) later

            ds = ds.drop_vars(
                ["u100", "v100", "u10", "v10", "number", "expver", "wnd10m"],
                errors="ignore",
            )
            print("Calculated surface roughness length")
    else:
        ds = ds.drop_vars(["u100", "v100", "u10", "v10", "number", "expver"], errors="ignore")
    return ds, applied


def prep_era5(
    country,
    train=False,
    calc_z0=True,
    bbox=None,
    *,
    era5_dir,
    resample_daily=True,
    allow_extrapolation=False,
    roughness="derived",
    years: tuple[int, int] | None = None,
):
    """Preprocess ERA5 reanalysis data.

    Args:
        country: Region code, used in messages only.
        train: If True, use training-period files where applicable.
        calc_z0: If True, compute surface roughness length from 10m/100m winds.
        bbox: Optional ``(lon_min, lon_max, lat_min, lat_max)`` tuple, the
            region config's ``[era5] bbox``. None reads the files' whole extent.
        era5_dir: Directory holding the ERA5 ``*.nc`` files, the region
            config's ``[era5] path`` under the input root.
        resample_daily: If True (default), average to daily means, which is what
            every published PyVWF result is built on. Set False to keep the
            file's native resolution, which for the raw hourly downloads is
            hourly. NOTE this is not a free switch: the power curve is convex, so
            the daily mean of simulated power is not the power of the daily mean
            wind, and a run at native resolution is a materially different model,
            not a finer view of the same one. Default True so existing results
            and the golden regression path are unchanged.
        allow_extrapolation: Attached to the returned dataset, where
            ``pyvwf.wind.interpolate_wind`` reads it: whether units outside the
            loaded extent may have their winds extrapolated. Default False, so
            such units are refused. A region opts in with
            ``[era5] allow_extrapolation = true``.
        roughness: Which temporal treatment of the roughness to apply.
            ``"derived"`` (default) ignores any stored field and inverts the
            log profile per timestep from the 10 m and 100 m winds. That is
            the method, adopted on 2026-09-12
            (``docs/results.md#roughness-treatment``), so it is what a
            caller gets without asking.

            ``"stored"`` uses a roughness field the files already carry, and
            has to be asked for. Two kinds of file carry one and they are not
            the same treatment: the ``era5/EU`` archive stores one annual mean
            per year, which is the superseded treatment, while the daily
            pre-combined files (``era5/US_daily``, ``era5/BR_daily``) store a
            per-timestep roughness that ``scripts/era5/combine.py`` already
            averaged to daily. Those files carry no 10 m winds, so
            ``"derived"`` raises on them and ``"stored"`` is the only way to
            read them; a region on that route sets the key explicitly.

            A file with no stored field is derived whichever is asked for. The
            treatment actually applied is attached to the returned dataset as
            ``pyvwf_roughness_treatment``, and a harness run records both what
            it asked for and what it applied. The three routes and the two
            treatments they produce are in
            ``docs/design/roughness-temporal-treatment.md``.
        years: Optional inclusive ``(start, end)`` years. When given, only
            those years are read. Loading is the slow step (decompressing every
            file), so a run that needs one year of nine reads one. The result
            is identical to the whole record cut to the same years, because the
            derived roughness is filled within each calendar year and nothing
            else reads across a year's end. The years are recorded as
            ``pyvwf_era5_window``. Default None reads the whole record.

    The files are read one by one in this process, or across
    ``PYVWF_ERA5_WORKERS`` processes when that is above 1; the result is the
    same to the bit. The workers are started with ``spawn``, which imports the
    calling script again, so a script run with it set must guard its entry
    point with ``if __name__ == "__main__":``.

    Returns:
        xarray.Dataset: Preprocessed ERA5 dataset. Its ``pyvwf_era5_sources``
        attribute is :func:`era5_sources` over the files and years read.
    """
    print(f"prepping ERA5 data for {country}, train={train}, calc_z0={calc_z0}")

    data_dir = Path(era5_dir)
    # Sorted as strings, the order xarray's open_mfdataset read them in.
    files = sorted(glob.glob(str(data_dir / "*.nc")))
    if not files:
        raise OSError("no files to open")
    workers = int(os.environ.get(ERA5_WORKERS_ENV, "0") or "0")
    tasks = (files, [bbox] * len(files), [years] * len(files))
    if workers > 1:
        spawn = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(min(workers, len(files)), mp_context=spawn) as pool:
            parts = list(pool.map(_read_era5_file, *tasks))
    else:
        parts = list(map(_read_era5_file, *tasks))
    # Combined as open_mfdataset combined them, keeping the first file's
    # attributes; a file with no hour in the years read is left out. The parts
    # are dropped once combined: kept, they held a second copy of the hourly
    # record through the roughness step, the run's peak memory.
    attrs = dict(parts[0].attrs)
    ds = cast(
        xr.Dataset,
        xr.combine_by_coords(
            [part for part in parts if part.sizes.get("time", 1)], combine_attrs="override"
        ),
    )
    del parts
    ds.attrs = attrs
    sources = era5_sources(
        sorted(data_dir.glob("*.nc")),
        None if years is None else range(years[0], years[1] + 1),
    )
    # These are the first file's alone, so they would name one ERA5 source for a
    # mixed directory; pyvwf_era5_sources replaces them.
    for name in (SOURCE_ATTR, "pyvwf_era5_store"):
        ds.attrs.pop(name, None)

    if bbox is not None:
        # The cheap check: a download that stops short of the box would leave
        # units beyond the data. The ES, IT and PT country boxes reached south
        # of the old `era5/EU` archive's 42N edge, and nothing said so at load
        # time.
        shortfall = _extent_shortfall(ds, bbox)
        if shortfall:
            sides = ", ".join(f"{side} by {d:.2f} degrees" for side, d in shortfall.items())
            warnings.warn(
                f"ERA5 for {country} stops short of the requested bbox {tuple(bbox)}: "
                f"{sides} (files in {data_dir}). Units beyond the data are refused "
                "unless the region allows extrapolation.",
                stacklevel=2,
            )

    # Wind speed at 100m. Pre-combined files may already carry wnd100m
    # (computed from HOURLY components before any daily averaging: mean
    # speed, not speed of mean components); recomputing from daily-mean u/v
    # would be wrong, and raw files carry components, so compute only when
    # absent.
    if "wnd100m" not in ds.data_vars:
        ds["wnd100m"] = np.sqrt(ds["u100"] ** 2 + ds["v100"] ** 2)

    if roughness not in ROUGHNESS_TREATMENTS:
        raise ValueError(f"roughness must be one of {ROUGHNESS_TREATMENTS}, got {roughness!r}")

    ds, applied = _apply_roughness(ds, country, calc_z0, roughness)

    # Daily resampling (the published resolution; see resample_daily).
    if resample_daily:
        ds = ds.resample(time="1D").mean()

    # Rounding coordinates
    ds = ds.assign_coords(
        lon=np.round(ds.lon.astype(float), 5),
        lat=np.round(ds.lat.astype(float), 5),
    )

    from pyvwf.wind import EXTRAPOLATION_ATTR

    ds.attrs[EXTRAPOLATION_ATTR] = bool(allow_extrapolation)
    # What was applied, not what was asked for: a run that asks for the stored
    # field and gets the derivation, because the files carry none, must say so.
    ds.attrs["pyvwf_roughness_treatment"] = applied if applied else "reanalysis-field"
    if applied == "derived":
        ds.attrs["pyvwf_roughness_fill"] = "within each calendar year"
    if years is not None:
        ds.attrs["pyvwf_era5_window"] = f"{years[0]}-{years[1]}"
    ds.attrs["pyvwf_era5_sources"] = sources
    print("ERA5 for " + country + " ready")
    return ds
