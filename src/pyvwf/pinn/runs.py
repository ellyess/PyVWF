"""Scoring shared by the physics-informed run drivers.

The drivers themselves (leave one region out, leave one country out) are at tag
``archive/research-2026-10-27``. Scoring every condition on the same common rows
is what makes their records comparable, so that part stays in one place here.
Nothing here imports torch.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pyvwf.harness.skill import (
    collapse_pseudo_replicates,
    restrict_to_common_rows,
    skill_metrics,
    summarise_exclusions,
)
from pyvwf.metrics import weighted_mean

UNIT_KEYS = ["ID", "year", "month"]


def score_on_common_rows(conditions: dict, spec) -> tuple[dict, pd.DataFrame, dict]:
    """Score every condition of one holdout on the unit-months all can score.

    Pseudo-replicates are collapsed first, as the harness does before it
    restricts, so the common rows are stations rather than turbine-shaped rows.

    Args:
        conditions: Label to ``(arm, seed, frame)`` with per-unit frames.
        spec: The holdout's region config.

    Returns:
        Metrics per label, the excluded rows, and the exclusion summary.
    """
    pairs = {
        label: collapse_pseudo_replicates(frame, spec)
        for label, (_, _, frame) in conditions.items()
    }
    restricted, excluded = restrict_to_common_rows(pairs, UNIT_KEYS, weight="capacity")
    summary = summarise_exclusions(pairs, excluded, UNIT_KEYS, weight="capacity", unit="ID")
    metrics = {label: skill_metrics(frame) for label, frame in restricted.items()}
    return metrics, excluded, summary


def level_spatial(frame: pd.DataFrame) -> dict[str, float | int]:
    """Split one fleet's per-unit monthly error into a level and a spatial part.

    A national or fleet-wide series keeps only the level, so it cannot show
    whether a correction improved the differences between units, which is the
    part terrain could explain. With ``e`` the simulated minus observed monthly
    capacity factor:

    - the level ``L_m`` is the capacity-weighted mean of ``e`` over the units
      observed in month ``m``;
    - a unit's spatial error ``s_i`` is the mean of ``e - L_m`` over its
      observed months;
    - spatial RMSE is the root of the mean of ``s_i`` squared, each unit
      weighted by capacity times its number of observed months;
    - level RMSE is the root of the capacity-weighted mean of ``L_m`` squared
      over unit-months.

    Args:
        frame: Paired per-unit frame with ``ID``, ``year``, ``month``,
            ``cf_sim``, ``cf_obs`` and ``capacity``, already restricted to the
            rows every compared condition can score.

    Returns:
        ``spatial_rmse``, ``level_rmse``, ``rmse`` (per-unit, capacity-weighted
        over unit-months), ``n_units`` and ``n_samples``.
    """
    f = frame.dropna(subset=["cf_sim", "cf_obs", "capacity"]).copy()
    if f.empty:
        raise ValueError("level_spatial needs at least one complete row")
    f["e"] = f["cf_sim"] - f["cf_obs"]
    f["we"] = f["e"] * f["capacity"]
    month = f.groupby(["year", "month"])[["we", "capacity"]].sum()
    level = (month["we"] / month["capacity"]).rename("level")
    f = f.join(level, on=["year", "month"])
    f["dev"] = f["e"] - f["level"]
    unit = f.groupby("ID").agg(s=("dev", "mean"), cap=("capacity", "mean"), n=("dev", "size"))
    w_unit = unit["cap"] * unit["n"]
    spatial = float(np.sqrt(weighted_mean(unit["s"] ** 2, w_unit)))
    level_rmse = float(np.sqrt(weighted_mean(f["level"] ** 2, f["capacity"])))
    rmse = float(np.sqrt(weighted_mean(f["e"] ** 2, f["capacity"])))
    return {
        "spatial_rmse": spatial,
        "level_rmse": level_rmse,
        "rmse": rmse,
        "n_units": int(len(unit)),
        "n_samples": int(len(f)),
    }
