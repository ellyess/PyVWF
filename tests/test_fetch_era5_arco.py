"""The ARCO ERA5 fetch script (scripts/fetch/era5_arco.py).

Synthetic and offline only: no GCS, no reads under ``input/``. The store is
an in-memory xarray Dataset shaped like ARCO (long names, ``time``, 0..360
longitudes). ``gcsfs`` / live Zarr are imported inside ``open_arco_store``,
which these tests never call.
"""

import calendar
import os
import threading
import time
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from support import load_script

fetch = load_script(
    Path(__file__).resolve().parents[1] / "scripts" / "fetch" / "era5_arco.py",
    "fetch_era5_arco",
)

EU_BOX = [-12.0, 31.5, 36.0, 72.0]
WEST_BOX = [-95.5, -74.0, 41.5, 49.0]


def args(**kwargs):
    base = {"region": None, "code": None, "bbox": None, "file_tag": None, "years": None}
    return Namespace(**{**base, **kwargs})


def test_a_bare_box_needs_only_the_flags():
    spec, years = fetch.resolve_spec(
        args(code="eu", bbox=EU_BOX, file_tag="EU_2026-09", years=[2016, 2015])
    )
    assert (spec.code, spec.file_tag) == ("eu", "EU_2026-09")
    assert spec.bbox == (-12.0, 31.5, 36.0, 72.0)
    assert years == [2015, 2016]


def test_a_region_supplies_every_default():
    spec, years = fetch.resolve_spec(args(region="nz"))
    assert (spec.code, spec.file_tag) == ("NZ", "NZ")
    assert spec.bbox == (166.0, 179.0, -48.0, -36.0)
    assert years == [2019, 2020, 2021, 2022, 2023, 2024]


@pytest.mark.parametrize(
    "bbox",
    [
        [31.5, -12.0, 36.0, 72.0],
        [-12.0, 31.5, 72.0, 36.0],
        [-12.0, 31.5, 36.0, 95.0],
    ],
)
def test_an_unusable_box_stops_the_run(bbox):
    with pytest.raises(SystemExit):
        fetch.check_bbox(bbox)


def test_western_box_is_one_0360_segment():
    assert fetch.arco_lon_segments(WEST_BOX) == [(264.5, 286.0)]


def test_greenwich_crossing_box_is_two_0360_segments():
    assert fetch.arco_lon_segments(EU_BOX) == [(348.0, 360.0), (0.0, 31.5)]


def test_plan_chunks_stay_inside_one_year():
    todo = [(y, m, Path(f"{y}_{m}.nc")) for y in range(2015, 2018) for m in range(1, 13)]
    chunks = fetch.plan_chunks(todo, 3)
    assert len(chunks) == 12
    assert all(len({y for (y, _, _) in chunk}) == 1 for _, chunk in chunks)


def _arco_store(year=2015, months=(1, 2, 3), final_until="2026-06-30"):
    """ARCO-shaped synthetic winds: values encode longitude so reordering is visible.

    One hour per calendar day so day-wise loads in ``fetch_chunk`` find data
    without building a full hourly month in memory. ``final_until`` is the
    store's ``valid_time_stop``, the last day of final ERA5.
    """
    times = np.array(
        [
            np.datetime64(f"{year}-{m:02d}-{d:02d}")
            for m in months
            for d in range(1, calendar.monthrange(year, m)[1] + 1)
        ],
        dtype="datetime64[h]",
    )
    # 0..360 style longitudes covering a western box and a Greenwich-crossing box.
    lons = np.concatenate(
        [np.arange(0.0, 36.0, 0.25), np.arange(260.0, 290.0, 0.25), np.arange(340.0, 360.0, 0.25)]
    )
    lats = np.arange(72.0, 35.0, -0.25)  # north to south, like ARCO / CDS
    shape = (len(times), len(lats), len(lons))
    lon2d = np.broadcast_to(lons[np.newaxis, np.newaxis, :], shape).astype("float32")
    data = {
        name: (("time", "latitude", "longitude"), lon2d.copy()) for name in fetch.ARCO_VARIABLES
    }
    return xr.Dataset(
        data,
        coords={"time": times, "latitude": lats, "longitude": lons},
        attrs={"valid_time_stop": final_until},
    )


def _chunk(tmp_path, year, months, tag="eu"):
    return [(year, m, tmp_path / f"era5_{tag}_{year}_{m:02d}.nc") for m in months]


def test_to_cds_layout_maps_0360_onto_greenwich_and_renames():
    ds = _arco_store(months=(1,))
    # Keep a small western strip so the conversion is easy to read.
    ds = ds.sel(longitude=slice(264.5, 265.0), latitude=slice(49.0, 41.5), time=ds.time[:2])
    out = fetch.to_cds_layout(ds)
    assert set(out.data_vars) == {"u100", "v100", "u10", "v10"}
    assert "valid_time" in out.coords and "time" not in out.coords
    assert float(out.longitude.min()) >= -180.0
    assert float(out.longitude.max()) < 180.0
    assert list(out.longitude.values) == sorted(out.longitude.values)
    assert float(out.latitude[0]) > float(out.latitude[-1])
    # Values still sit on the longitude they encode (now in Greenwich).
    assert float(out["u100"].isel(valid_time=0, latitude=0, longitude=0)) == pytest.approx(
        float(out.longitude[0] % 360.0), abs=1e-4
    )


def test_a_worker_writes_greenwich_monthly_files(tmp_path):
    spec, _ = fetch.resolve_spec(args(code="ca_on", bbox=WEST_BOX, years=[2015]))
    store = _arco_store(year=2015, months=(1, 2))
    chunk = _chunk(tmp_path, 2015, [1, 2], tag="ca_on")
    result = fetch.fetch_chunk(lambda: store, spec, "ca_on", 2015, chunk)
    assert result["error"] is None, result["error"]
    assert [p.name for p in result["written"]] == [p.name for (_, _, p) in chunk]
    assert list(tmp_path.glob("*.part")) == []
    with xr.open_dataset(chunk[0][2]) as ds:
        assert set(ds.data_vars) == {"u100", "v100", "u10", "v10"}
        assert "valid_time" in ds.coords
        assert float(ds.longitude.min()) == pytest.approx(-95.5)
        assert float(ds.longitude.max()) == pytest.approx(-74.0)
        assert float(ds.latitude[0]) > float(ds.latitude[-1])
        # Same on-disk encoding as Copernicus CDS monthly files.
        assert ds["u100"].encoding.get("zlib") is True
        assert ds["u100"].encoding.get("complevel") == 1
        assert ds["u100"].encoding.get("shuffle") is True


def test_greenwich_crossing_select_concatenates_two_segments():
    store = _arco_store(year=2015, months=(1,))
    sliced = fetch.select_region(store, EU_BOX, 2015, [1])
    out = fetch.to_cds_layout(sliced)
    assert float(out.longitude.min()) == pytest.approx(-12.0)
    assert float(out.longitude.max()) == pytest.approx(31.5)
    assert list(out.longitude.values) == sorted(out.longitude.values)


def test_winds_are_rounded_to_cds_precision():
    ds = _arco_store(months=(1,)).sel(longitude=slice(264.5, 286.0), latitude=slice(49.0, 41.5))
    ds = ds.isel(time=slice(0, 3))
    rng = np.random.default_rng(0)
    raw = rng.uniform(-20.0, 20.0, ds["100m_u_component_of_wind"].shape).astype("float32")
    ds["100m_u_component_of_wind"] = (ds["100m_u_component_of_wind"].dims, raw)
    out = fetch.to_cds_layout(ds)["u100"].sortby("latitude", ascending=False)
    # A 40 m/s range packs at 16 bits with a step of 2**-10.
    step = 2.0**-10
    packed = out.values.astype("float64")
    low = packed.min(axis=(1, 2), keepdims=True)
    assert np.array_equal((packed - low) / step, np.round((packed - low) / step))
    assert not np.array_equal(packed, raw)
    assert np.abs(packed - raw).max() <= step / 2
    # A field already at CDS precision passes unchanged.
    again = fetch.to_cds_layout(
        ds.assign({"100m_u_component_of_wind": (ds["100m_u_component_of_wind"].dims, out.values)})
    )
    assert np.array_equal(again["u100"].sortby("latitude", ascending=False).values, out.values)


def test_hours_after_the_stores_final_day_are_marked_era5t(tmp_path):
    spec, _ = fetch.resolve_spec(args(code="ca_on", bbox=WEST_BOX, years=[2015]))
    store = _arco_store(year=2015, months=(1, 2), final_until="2015-01-31")
    chunk = _chunk(tmp_path, 2015, [1, 2], tag="ca_on")
    result = fetch.fetch_chunk(lambda: store, spec, "ca_on", 2015, chunk)
    assert result["error"] is None, result["error"]
    with xr.open_dataset(chunk[0][2]) as jan, xr.open_dataset(chunk[1][2]) as feb:
        assert set(jan.expver.values) == {"0001"}
        assert set(feb.expver.values) == {"0005"}
        assert jan.expver.dims == ("valid_time",)
        assert int(jan.number) == 0
        assert jan.number.attrs["standard_name"] == "realization"
        assert jan.attrs[fetch.SOURCE_ATTR] == fetch.SOURCE_VALUE
        assert jan.attrs[fetch.STORE_ATTR] == fetch.ARCO_ZARR_URI
        assert feb.attrs[fetch.SOURCE_ATTR] == fetch.SOURCE_VALUE
        assert "pyvwf_era5_source" not in jan.coords
        assert "pyvwf_era5_source" not in jan.data_vars


def test_an_arco_month_combines_with_a_cds_month(tmp_path):
    spec, _ = fetch.resolve_spec(args(code="ca_on", bbox=WEST_BOX, years=[2015]))
    store = _arco_store(year=2015, months=(1, 2))
    chunk = _chunk(tmp_path, 2015, [1, 2], tag="ca_on")
    result = fetch.fetch_chunk(lambda: store, spec, "ca_on", 2015, chunk)
    assert result["error"] is None, result["error"]
    # Rewrite February as CDS writes it: its own time units and attributes.
    feb_path = chunk[1][2]
    with xr.open_dataset(feb_path) as feb:
        cds = feb.load()
    cds.attrs = {"Conventions": "CF-1.7"}
    cds.valid_time.encoding = {"units": "seconds since 1970-01-01", "dtype": "int64"}
    cds.to_netcdf(feb_path)
    with xr.open_mfdataset(str(tmp_path / "*.nc"), combine="by_coords") as both:
        assert both.sizes["valid_time"] == len(store.time)
    # Without the CDS coordinates in the ARCO month, the same open is refused.
    jan_path = chunk[0][2]
    with xr.open_dataset(jan_path) as jan:
        bare = jan.drop_vars(["number", "expver"]).load()
    bare.to_netcdf(jan_path)
    with pytest.raises(ValueError, match="not present in all datasets"):
        xr.open_mfdataset(str(tmp_path / "*.nc"), combine="by_coords")


def test_a_worker_reports_a_refusal_instead_of_raising(tmp_path):
    """A store that lacks the requested month must not raise into the pool."""
    spec, _ = fetch.resolve_spec(args(code="eu", bbox=EU_BOX, years=[2015]))
    store = _arco_store(year=2015, months=(2,))  # January absent
    result = fetch.fetch_chunk(lambda: store, spec, "eu", 2015, _chunk(tmp_path, 2015, [1]))
    assert result["error"] is not None
    assert "no timesteps" in result["error"] or "missing month" in result["error"]
    assert result["written"] == []
    assert list(tmp_path.glob("*.nc")) == []
    assert list(tmp_path.glob("*.part")) == []


def test_each_thread_builds_its_own_store():
    built = []

    def factory():
        built.append(object())
        return built[-1]

    stores = fetch.thread_local_stores(factory)
    started = threading.Barrier(3, timeout=10)

    def take(_):
        got = id(stores())
        started.wait()
        return got

    with ThreadPoolExecutor(max_workers=3) as pool:
        got = list(pool.map(take, range(24)))
    assert len(set(got)) == len(built) == 3


def test_zlib_monthly_writes_never_run_in_two_workers_at_once(tmp_path, monkeypatch):
    """Day temps are NetCDF3 (no HDF5); zlib NetCDF4 monthly writes take NETCDF_LOCK."""
    spec, _ = fetch.resolve_spec(args(code="eu", bbox=EU_BOX, years=[2015]))
    store = _arco_store(year=2015, months=(1, 2, 3, 4))
    groups = ([1], [2], [3], [4])

    inside, overlaps = [], []
    real_to_netcdf = xr.Dataset.to_netcdf

    def watched(self, *args, **kwargs):
        # Only the compressed monthly write uses encoding=NETCDF_ENCODING.
        if kwargs.get("encoding"):
            inside.append(1)
            if len(inside) > 1:
                overlaps.append(len(inside))
            time.sleep(0.02)
            try:
                return real_to_netcdf(self, *args, **kwargs)
            finally:
                inside.pop()
        return real_to_netcdf(self, *args, **kwargs)

    monkeypatch.setattr(xr.Dataset, "to_netcdf", watched)
    stores = fetch.thread_local_stores(lambda: store)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(fetch.fetch_chunk, stores, spec, "eu", 2015, _chunk(tmp_path, 2015, ms))
            for ms in groups
        ]
        results = [f.result() for f in as_completed(futures)]

    assert not overlaps, "two workers were inside zlib to_netcdf at once"
    assert all(r["error"] is None for r in results), [r["error"] for r in results if r["error"]]


@pytest.mark.parametrize("workers", ["0", "7"])
def test_the_worker_count_is_bounded(workers, monkeypatch):
    monkeypatch.setattr("sys.argv", ["era5_arco.py", "--region", "nz", "--workers", workers])
    with pytest.raises(SystemExit) as e:
        fetch.main()
    assert "--workers must be 1.." in str(e.value)


def _capture_os_stderr(fn):
    """Run ``fn`` with OS stderr (fd 2) tee'd to a temp file; return its text."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        err_path = Path(tmp) / "stderr.txt"
        err_fd = os.open(err_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
        saved = os.dup(2)
        try:
            os.dup2(err_fd, 2)
            os.close(err_fd)
            err_fd = None
            fn()
        finally:
            os.dup2(saved, 2)
            os.close(saved)
            if err_fd is not None:
                os.close(err_fd)
        return err_path.read_text(errors="replace")


def test_monthly_netcdf4_create_stays_quiet_on_worker_threads(tmp_path):
    """The HDF5 create probe prints on a bare worker thread, not via fetch_chunk."""
    # Warm netCDF on this (main) thread so worker creates are the ones that probe.
    warm = xr.Dataset({"u100": (("x",), np.arange(4, dtype="float32"))})
    encoding = {"u100": dict(fetch.NETCDF_ENCODING["u100"])}
    warm.to_netcdf(tmp_path / "warm.nc", encoding=encoding)

    bare = tmp_path / "bare.nc"
    bare_done = threading.Event()

    def create_bare():
        try:
            warm.to_netcdf(bare, encoding=encoding)
        finally:
            bare_done.set()

    bare_err = _capture_os_stderr(
        lambda: (threading.Thread(target=create_bare).start(), bare_done.wait(10))
    )
    assert bare.is_file()
    # Once Unidata/netcdf-c#3193 is fixed the bare create stays quiet and the
    # suppress has nothing left to prove.
    if not bare_err.strip():
        pytest.skip("netcdf-c no longer prints on worker creates")

    # fetch_chunk must run on a worker thread too: on the main thread netCDF
    # has already silenced HDF5, so the suppress would not be under test.
    spec, _ = fetch.resolve_spec(args(code="eu", bbox=EU_BOX, years=[2015]))
    store = _arco_store(year=2015, months=(1,))
    chunk = _chunk(tmp_path, 2015, [1])
    result_box = {}
    fetch_done = threading.Event()

    def run_fetch():
        try:
            result_box["result"] = fetch.fetch_chunk(lambda: store, spec, "eu", 2015, chunk)
        finally:
            fetch_done.set()

    fetch_err = _capture_os_stderr(
        lambda: (threading.Thread(target=run_fetch).start(), fetch_done.wait(60))
    )
    assert result_box["result"]["error"] is None, result_box["result"]["error"]
    assert chunk[0][2].is_file()
    assert "HDF5-DIAG" not in fetch_err
