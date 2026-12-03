"""Driver end-to-end on synthetic data: train, evaluate, country-level fit."""

import json

import numpy as np
import pandas as pd
import pytest

from pyvwf.data import train_set
from pyvwf.harness import get_correction
from pyvwf.harness.driver import run_evaluate, run_train, run_transfer
from pyvwf.sources import InMemoryCountrySource, get_source
from support import make_spec


def test_driver_train_then_evaluate(synthetic_dk):
    """The full harness loop: train writes factors + fleet + manifest;
    evaluate writes metrics with the correction beating the uncorrected
    baseline on the planted-bias fixture."""
    spec = make_spec()
    out = synthetic_dk["root"] / "validation"

    train_dir = run_train(spec, out, mode="onshore", run_name="t1")
    assert (train_dir / "factors_fixed_2.csv").is_file()
    assert (train_dir / "train_turb_info_2.csv").is_file()

    manifest = json.loads((train_dir / "run_manifest.json").read_text())
    assert manifest["run_mode"] == "train"
    assert manifest["observations"]["obs_unit"] == "turbine"
    assert manifest["curve_library"]["library"] == "synthetic-bundled"

    factors = pd.read_csv(train_dir / "factors_fixed_2.csv")
    assert (factors["scalar"] < 1.0).all()  # the planted over-prediction

    eval_dir = run_evaluate(spec, train_dir, out, mode="onshore", run_name="e1")
    metrics = pd.read_csv(eval_dir / "metrics.csv")
    assert set(metrics["variant"]) == {"uncorrected", "affine-wind"}

    unc = metrics[metrics["variant"] == "uncorrected"].iloc[0]
    cor = metrics[metrics["variant"] == "affine-wind"].iloc[0]
    assert cor["rmse"] < unc["rmse"]
    assert abs(cor["mbe"]) < abs(unc["mbe"])
    assert unc["n_units"] == len(synthetic_dk["fleet"])

    eval_manifest = json.loads((eval_dir / "run_manifest.json").read_text())
    assert eval_manifest["run_mode"] == "evaluate"
    assert eval_manifest["evaluation_year"] == 2016

    # The corrected simulation is physical: one column per unit, every value a
    # finite capacity factor. (Carried over from the legacy PyVWF tests.)
    cor_cf = pd.read_csv(eval_dir / "cor_cf_fixed_2.csv")
    values = cor_cf.drop(columns="time").to_numpy(dtype=float)
    assert values.shape[1] == len(synthetic_dk["fleet"])
    assert np.isfinite(values).all()
    assert ((values >= 0.0) & (values <= 1.0)).all()

    # Evaluating the same training run again reproduces the metrics exactly.
    again = run_evaluate(spec, train_dir, out, mode="onshore", run_name="e1-again")
    pd.testing.assert_frame_equal(pd.read_csv(again / "metrics.csv"), metrics)


def test_country_level_fit_is_a_delegation_wrapper(synthetic_dk):
    """AffineWindCorrection.fit(obs_level='country') delegates to the legacy
    joint-offset optimiser and returns a factors table of the same shape as
    the turbine path."""
    grid_points = pd.DataFrame(
        {
            "ID": ["g0", "g1", "g2", "g3"],
            "lon": [8.1, 8.3, 9.2, 9.4],
            "lat": [55.2, 55.4, 55.6, 55.8],
            "height": [100.0] * 4,
            "capacity": [2000.0] * 4,
            "cluster": [0, 0, 1, 1],
            "type": ["onshore"] * 4,
        }
    )
    times = pd.date_range("2015-01-01", "2015-12-31", freq="D", tz="UTC")
    obs = pd.DataFrame({"capacity_factor": 0.2}, index=times)

    source = InMemoryCountrySource(grid_points, obs)
    gen_cf, turb_info, reanalysis, power_curves = train_set(
        "ZZ",
        calc_z0=True,
        mode="all",
        obs_level="country",
        source=source,
        era5_dir=synthetic_dk["era5"],
    )

    model = get_correction("affine-wind")
    factors, clus_info = model.fit(
        gen_cf,
        turb_info,
        reanalysis,
        power_curves,
        num_clusters=2,
        time_res="fixed",
        obs_level="country",
    )

    assert set(factors.columns) == {"cluster", "fixed", "scalar", "offset", "n_years"}
    assert sorted(factors["cluster"]) == [0, 1]
    assert (factors["n_years"] == 1).all()  # the one training year, accepted
    # Planted bias: synthetic winds over-predict a 0.2 CF, so the fitted
    # correction must pull the simulation down.
    assert (factors["scalar"] < 1.0).all()
    assert factors["offset"].notna().all()


def test_country_level_evaluate_saves_frames_and_metrics(synthetic_dk, tmp_path):
    """The country-level driver evaluate path: reuses grid clusters, saves
    corrected-CF frames, and scores the capacity-weighted country aggregate."""
    from pyvwf.harness.driver import run_evaluate, run_train

    grid_points = pd.DataFrame(
        {
            "ID": ["g0", "g1", "g2", "g3"],
            "lon": [8.1, 8.3, 9.2, 9.4],
            "lat": [55.2, 55.4, 55.6, 55.8],
            "height": [100.0] * 4,
            "capacity": [2000.0, 2000.0, 4000.0, 4000.0],
            "model": ["2019COE_Market_Average_2.6MW_121"] * 4,
            "cluster": [0, 0, 1, 1],
            "type": ["onshore"] * 4,
        }
    )
    train_idx = pd.date_range("2015-01-01", "2015-12-31 23:00", freq="h", tz="UTC")
    test_idx = pd.date_range("2016-01-01", "2016-12-31 23:00", freq="h", tz="UTC")
    train_obs = pd.DataFrame({"capacity_factor": 0.2}, index=train_idx)
    test_obs = pd.DataFrame({"capacity_factor": 0.2}, index=test_idx)

    spec = make_spec(
        source="in-memory-country",
        obs_level="country",
        obs_unit="country",
        cluster_list=(2,),
    )
    out = synthetic_dk["root"] / "cl_validation"

    train_src = InMemoryCountrySource(grid_points, train_obs)
    test_src = InMemoryCountrySource(grid_points, test_obs)

    train_dir = run_train(spec, out, source=train_src, run_name="t")
    assert (train_dir / "factors_fixed_2.csv").is_file()

    eval_dir = run_evaluate(spec, train_dir, out, source=test_src, run_name="e")
    assert (eval_dir / "cor_cf_fixed_2.csv").is_file()
    assert (eval_dir / "unc_cf.csv").is_file()

    metrics = pd.read_csv(eval_dir / "metrics.csv")
    assert set(metrics["variant"]) == {"uncorrected", "affine-wind"}
    assert "n_months" in metrics.columns  # country metric shape
    unc = metrics[metrics["variant"] == "uncorrected"].iloc[0]
    cor = metrics[metrics["variant"] == "affine-wind"].iloc[0]
    assert abs(cor["mbe"]) < abs(unc["mbe"])  # correction shrinks country bias


def test_a_source_with_no_observation_gate_records_nothing():
    """Turbine-level sources run no country gate, and the recorder must not
    invent a zero that reads as a measurement."""
    from pyvwf.harness.driver import _record_observation_quality

    class Bare:
        pass

    assert _record_observation_quality(Bare()) == {}


def test_the_clipped_count_is_recorded_in_a_form_a_manifest_can_store(tmp_path):
    """A row on the fetcher's 1.5 ceiling is a value that was discarded, so a
    metric over the series is computed on fewer observations than it claims.
    The count stopped at the audit script; ``_record_observation_quality`` now
    returns it, and the driver writes that into the manifest and ``metrics.csv``.
    This checks the record, not those two writes."""
    import json

    from pyvwf.harness.driver import _record_observation_quality
    from pyvwf.loaders.country_obs_checks import CLIP_CEILING, check_country_cf

    idx = pd.date_range("2015-01-01", periods=2000, freq="h", tz="UTC")
    cf = np.full(2000, 0.25)
    cf[0] = 0.93
    cf[:3] = CLIP_CEILING
    frame = pd.DataFrame({"capacity_factor": cf}, index=idx)

    class WithReport:
        obs_report = check_country_cf(frame, "XX", warn=False)

    recorded = _record_observation_quality(WithReport())
    assert recorded["n_clipped"] == 3
    assert recorded["clipped_share"] == pytest.approx(3 / 2000)
    # It has to survive json, since that is how a manifest stores it.
    assert json.loads(json.dumps(recorded))["n_clipped"] == 3


def test_a_reused_run_name_is_refused(synthetic_dk):
    """A second run under the same name would write beside the first one's files."""
    spec = make_spec()
    out = synthetic_dk["root"] / "reuse"
    run_train(spec, out, mode="onshore", run_name="same")
    with pytest.raises(FileExistsError, match="already holds a run"):
        run_train(spec, out, mode="onshore", run_name="same")


def test_an_empty_run_directory_can_be_used(synthetic_dk):
    """Only a directory that holds files is refused, so a pre-made one still works."""
    spec = make_spec()
    out = synthetic_dk["root"] / "empty"
    (out / spec.code / "train-fresh").mkdir(parents=True)
    run_dir = run_train(spec, out, mode="onshore", run_name="fresh")
    assert (run_dir / "run_manifest.json").is_file()


def test_evaluate_reads_only_its_test_year_and_matches_reading_every_year(
    synthetic_dk, monkeypatch
):
    """val_set asks prep_era5 for the test year alone; the outputs must not change.

    The second evaluate reads the whole record and cuts it to the test year
    afterwards, as val_set did before it passed ``years``, so the two runs
    differ only in what was read.
    """
    import pyvwf.data

    spec = make_spec()
    out = synthetic_dk["root"] / "window"
    train_dir = run_train(spec, out, mode="onshore", run_name="t")
    windowed = run_evaluate(spec, train_dir, out, mode="onshore", run_name="windowed")

    read_all = pyvwf.data.prep_era5
    monkeypatch.setattr(
        pyvwf.data,
        "prep_era5",
        lambda *a, years, **k: read_all(*a, **k).sel(time=str(years[0])),
    )
    whole = run_evaluate(spec, train_dir, out, mode="onshore", run_name="whole")

    for name in ("metrics.csv", "unc_cf.csv", "cor_cf_fixed_2.csv"):
        assert (windowed / name).read_bytes() == (whole / name).read_bytes(), name
    loaded = {
        d: json.loads((d / "run_manifest.json").read_text())["era5_extent"]["loaded_years"]
        for d in (windowed, whole)
    }
    assert loaded == {windowed: "2016-2016", whole: "whole record"}


def test_training_reads_only_its_training_years_and_matches_reading_every_year(
    synthetic_dk, monkeypatch
):
    """A turbine-level train_set asks prep_era5 for its training years only.

    The second run drops ``years`` on the way into prep_era5, so it reads the
    whole record; train_set cuts to the observation years either way.
    """
    import pyvwf.data

    spec = make_spec()
    out = synthetic_dk["root"] / "train-window"
    windowed = run_train(spec, out, mode="onshore", run_name="windowed")
    read_all = pyvwf.data.prep_era5
    monkeypatch.setattr(pyvwf.data, "prep_era5", lambda *a, years=None, **k: read_all(*a, **k))
    whole = run_train(spec, out, mode="onshore", run_name="whole")

    names = sorted(p.name for p in windowed.glob("*.csv"))
    assert names == sorted(p.name for p in whole.glob("*.csv"))
    assert "factors_fixed_2.csv" in names
    for name in names:
        assert (windowed / name).read_bytes() == (whole / name).read_bytes(), name
    loaded = {
        d: json.loads((d / "run_manifest.json").read_text())["era5_extent"]["loaded_years"]
        for d in (windowed, whole)
    }
    assert loaded == {windowed: "2015-2015", whole: "whole record"}


def test_the_manifest_records_each_era5_source_the_run_read(synthetic_dk):
    """December 2016 is an ARCO month beside a CDS record.

    Training reads 2015 alone, so its manifest names the CDS only; the
    evaluation and the transfer read 2016, so theirs name both.
    """
    import xarray as xr

    path = synthetic_dk["era5"] / "era5_synthetic.nc"
    with xr.open_dataset(path) as ds:
        ds = ds.load()
    path.unlink()
    ds = ds.assign_coords(expver=("time", np.full(ds.sizes["time"], "0001", dtype=object)))
    december = ds.time.dt.strftime("%Y-%m") == "2016-12"
    ds.sel(time=~december).to_netcdf(synthetic_dk["era5"] / "era5_DK_cds.nc")
    arco = ds.sel(time=december)
    arco.attrs["pyvwf_era5_source"] = "arco"
    arco.to_netcdf(synthetic_dk["era5"] / "era5_DK_arco.nc")

    spec = make_spec()
    out = synthetic_dk["root"] / "sources"
    train_dir = run_train(spec, out, mode="onshore", run_name="t")
    eval_dir = run_evaluate(spec, train_dir, out, mode="onshore", run_name="e")
    # A transfer needs a source region: the same fleet trained under another code.
    source_spec = make_spec(code="AU-NEM")
    source_dir = run_train(
        source_spec, out, mode="onshore", run_name="s", source=get_source("european-turbine", "DK")
    )
    transfer_dir = run_transfer(source_spec, source_dir, spec, out, mode="onshore", run_name="x")

    sources = {
        d: json.loads((d / "run_manifest.json").read_text())["era5_sources"]
        for d in (train_dir, eval_dir, transfer_dir)
    }
    assert sources[train_dir] == {
        "months": {"cds": [f"2015-{m:02d}" for m in range(1, 13)]},
        "era5t_hours": 0,
        "files_without_expver": 0,
    }
    assert sources[eval_dir] == {
        "months": {"arco": ["2016-12"], "cds": [f"2016-{m:02d}" for m in range(1, 12)]},
        "era5t_hours": 0,
        "files_without_expver": 0,
    }
    assert sources[transfer_dir] == sources[eval_dir]
