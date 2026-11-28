#!/usr/bin/env python
"""Fetch the ERA5 subset for a region from ARCO-ERA5 on Google Cloud.

USER-EXECUTED. An alternate to ``scripts/fetch/era5.py`` that reads the public
ARCO-ERA5 analysis-ready Zarr instead of the Copernicus CDS. No CDS account
or ``~/.cdsapirc`` is required. The monthly NetCDF layout is the same, so
``prep_era5`` and ``scripts/era5/combine.py`` need no change:

    pip install gcsfs zarr            # not a PyVWF base dependency; in [data]
    python scripts/fetch/era5_arco.py --region cl
    python scripts/fetch/era5_arco.py --region cl --dry-run
    python scripts/fetch/era5_arco.py --code eu --file-tag EU_2026-09 \\
        --bbox -12 31.5 36 72 --years 2015 2016 --workers 4

Store (0.25° hourly, anon GCS)::

    gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3

Variables written as CDS short names ``u100``, ``v100``, ``u10``, ``v10``.
Longitudes are converted from ARCO's 0..360 grid to Greenwich-centred
[-180, 180] before writing, matching the CDS fetch. Latitudes are written
north to south.

The files are meant to sit beside CDS ones in one directory, so they match the
CDS files in two more ways. They carry the coordinates CDS writes: ``number``
(always 0) and ``expver`` per hour, ``0001`` for final ERA5 and ``0005`` for
ERA5T. ARCO has no per-hour flag; its ``valid_time_stop`` attribute is the
last day of final ERA5, so later hours are ERA5T as of the fetch. Without
these coordinates ``open_mfdataset`` refuses to combine the two kinds of file.
Each monthly file also carries global attributes ``pyvwf_era5_source=arco``
and ``pyvwf_era5_store`` (the Zarr URI), once per file, so a mixed directory
can be audited without changing variables or coordinates.
And the winds are rounded to CDS precision. CDS decodes GRIB packed at 16 bits
per value, offset by each hour's minimum over the box, with the smallest
power-of-two step that spans the hour's range. ARCO keeps the bits that packing
drops, which make a month's file about 30% larger; rounding them away moves no
value by more than half a step (2**-11 m/s for a range under 64 m/s). The
result sits on the same grid as CDS each hour but is not identical to it:
ARCO and CDS usually agree within about two packing steps (about 0.002 m/s
when the hour's range is under 64 m/s). See ``docs/guides/data-sources.md``
for more details.

ARCO chunks are ``time: 1`` over the full globe, so a regional select still
pulls a global spatial chunk per hour. Each chunk is fetched day by day into
a private temp directory (raw CDS-layout day files, then staged monthly
files); only a finished month is moved into the output tree. That bounds
memory, keeps workers from writing NetCDF into the same directory, and lets
``--workers`` overlap months. There is no CDS cost limit. Defaults match the
CDS script for a familiar CLI (``--chunk-months 3``, ``--workers 1``, cap 6).

Output: ``<input-root>/era5/<file_tag>/era5_<tag>_<YYYY>_<MM>.nc``, with the
same zlib+shuffle encoding CDS uses so files at rest stay compact. Resumable:
completed months are skipped. Day staging uses classic NetCDF3 (no HDF5) so workers can write temps
concurrently; assembling and writing the zlib NetCDF4 monthly files holds
``NETCDF_LOCK``. GCS downloads stay concurrent. Each worker opens its own
Zarr handle and temp dir.
"""

import argparse
import calendar
import contextlib
import os
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import numpy as np

from pyvwf.harness.regions import load_region_by_code

ARCO_ZARR_URI = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
# Global NetCDF attrs on each monthly file (header only; not per value).
SOURCE_ATTR = "pyvwf_era5_source"
SOURCE_VALUE = "arco"
STORE_ATTR = "pyvwf_era5_store"
ARCO_TO_CDS = {
    "100m_u_component_of_wind": "u100",
    "100m_v_component_of_wind": "v100",
    "10m_u_component_of_wind": "u10",
    "10m_v_component_of_wind": "v10",
}
ARCO_VARIABLES = tuple(ARCO_TO_CDS)
GRIB_BITS_PER_VALUE = 16
ERA5_EXPVER = "0001"
ERA5T_EXPVER = "0005"
NUMBER_ATTRS = {
    "long_name": "ensemble member numerical id",
    "units": "1",
    "standard_name": "realization",
}
# Match Copernicus CDS monthly NetCDFs: zlib + shuffle at complevel 1.
NETCDF_ENCODING = {
    name: {"zlib": True, "complevel": 1, "shuffle": True} for name in ARCO_TO_CDS.values()
}
# Day staging uses the scipy classic-NetCDF writer so concurrent workers never
# touch HDF5 (the netCDF4 backend probes new paths with H5Fis_accessible and
# spam HDF5-DIAG under threads). Final monthly files are NetCDF4 + zlib.
DAY_NETCDF_FORMAT = "NETCDF3_64BIT"
DAY_NETCDF_ENGINE = "scipy"
MAX_CHUNK_MONTHS = 12
MAX_WORKERS = 6
RECOMMENDED_WORKERS = 4
# Final NetCDF4 open/write is process-global HDF5; serialise it across workers.
NETCDF_LOCK = threading.Lock()
_POOL_THREAD = threading.local()


def _pool_thread_number():
    """1-based id for this pool worker, from the executor's thread name.

    ``ThreadPoolExecutor`` names workers ``ThreadPoolExecutor-<n>_<i>``; the
    trailing ``i`` is already unique per worker, so no shared counter is needed.
    """
    number = getattr(_POOL_THREAD, "number", None)
    if number is not None:
        return number
    suffix = threading.current_thread().name.rsplit("_", 1)[-1]
    number = int(suffix) + 1 if suffix.isdigit() else 1
    _POOL_THREAD.number = number
    return number


@contextlib.contextmanager
def _suppress_os_stderr():
    """Hide OS stderr (fd 2) for the duration of the block.

    netCDF silences HDF5's auto error printer on the thread that first loads
    it. Pool workers keep the default printer, so the expected
    ``H5Fis_accessible`` miss when creating a new NetCDF4 file is printed as
    ``HDF5-DIAG``. Progress goes to stdout; only this create needs quieting.
    NOTE: We can remove this workaround once the upstream issue is fixed:
       https://github.com/Unidata/netcdf-c/issues/3193
    """
    devnull = os.open(os.devnull, os.O_WRONLY)
    saved = os.dup(2)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)


@dataclass(frozen=True)
class DownloadSpec:
    """What a download needs: a name, a box and a directory to write into."""

    code: str
    bbox: tuple[float, float, float, float]
    file_tag: str


def check_bbox(bbox):
    """Validate a [W, E, S, N] box, as ``RegionSpec`` does for a config."""
    w, e, s, n = (float(v) for v in bbox)
    if w >= e or s >= n:
        sys.exit(f"bbox must be [W, E, S, N] with W < E and S < N, got {list(bbox)}")
    if not (w >= -180 and e <= 360 and s >= -90 and n <= 90):
        sys.exit(f"bbox is outside the globe: {list(bbox)}")
    return (w, e, s, n)


def resolve_spec(args):
    """The box, tag and years to fetch, from a region config or from the flags."""
    if args.region is None:
        missing = [
            n
            for n, v in (("--code", args.code), ("--bbox", args.bbox), ("--years", args.years))
            if not v
        ]
        if missing:
            sys.exit(f"without --region these are required: {', '.join(missing)}")
        code = args.code
        return DownloadSpec(code, check_bbox(args.bbox), args.file_tag or code.upper()), sorted(
            args.years
        )

    try:
        spec = load_region_by_code(args.region)
    except (FileNotFoundError, ValueError) as exc:
        sys.exit(str(exc))
    years = (
        sorted(args.years)
        if args.years
        else list(range(spec.train_years[0], spec.test_years[-1] + 1))
    )
    return DownloadSpec(
        args.code or spec.code,
        check_bbox(args.bbox) if args.bbox else tuple(spec.bbox),
        args.file_tag or spec.file_tag,
    ), years


def output_dir(spec) -> Path:
    root = Path(os.environ.get("PYVWF_INPUT", "input"))
    return root / "era5" / spec.file_tag


def plan_chunks(todo, chunk_months: int):
    """Group missing (year, month, path) into per-year chunks of <= N months."""
    chunks = []
    for year, grp in groupby(todo, key=lambda t: t[0]):
        items = list(grp)
        for i in range(0, len(items), chunk_months):
            chunks.append((year, items[i : i + chunk_months]))
    return chunks


def lon_to_0360(lon):
    """Map a Greenwich longitude onto ARCO's [0, 360) axis."""
    return float(lon) % 360.0


def arco_lon_segments(bbox):
    """One or two [lo, hi] longitude segments on the 0..360 axis for a bbox.

    A box that crosses Greenwich in [-180, 180] is non-contiguous in 0..360
    and returns two segments; otherwise one.
    """
    w, e, _, _ = bbox
    w360, e360 = lon_to_0360(w), lon_to_0360(e)
    if w < 0 <= e:
        return [(w360, 360.0), (0.0, e360)]
    return [(w360, e360)]


def _latitude_slice(latitude, south, north):
    """``slice`` oriented to the coordinate's stored direction."""
    if float(latitude[0]) > float(latitude[-1]):
        return slice(north, south)
    return slice(south, north)


def _wind_vars(ds):
    missing = [v for v in ARCO_VARIABLES if v not in ds]
    if missing:
        raise KeyError(f"store is missing variables: {missing}")
    return ds[list(ARCO_VARIABLES)]


def select_region(ds, bbox, year, months):
    """Slice variables, time and the bbox from an ARCO-shaped dataset."""
    ds = _wind_vars(ds)
    first, last = months[0], months[-1]
    t0 = f"{year}-{first:02d}-01"
    t1 = f"{year}-{last:02d}-{calendar.monthrange(year, last)[1]}T23:00"
    tname = "time" if "time" in ds.coords else "valid_time"
    ds = ds.sel({tname: slice(t0, t1)})
    return _select_bbox(ds, bbox)


def _select_bbox(ds, bbox):
    """Spatial slice; concatenates two longitude segments when needed."""
    import xarray as xr

    _, _, s, n = bbox
    lat_sel = _latitude_slice(ds.latitude, s, n)
    pieces = []
    for lo, hi in arco_lon_segments(bbox):
        # ARCO longitudes stop at 359.75; a segment ending at 360 means "to the end".
        lon_slice = slice(lo, None) if hi >= 360.0 else slice(lo, hi)
        pieces.append(ds.sel(latitude=lat_sel, longitude=lon_slice))
    if len(pieces) == 1:
        return pieces[0]
    return xr.concat(pieces, dim="longitude")


def _iter_days(year, months):
    """Yield (start, end) inclusive ISO strings for each calendar day."""
    for month in months:
        n_days = calendar.monthrange(year, month)[1]
        for day in range(1, n_days + 1):
            start = f"{year}-{month:02d}-{day:02d}"
            yield start, f"{start}T23:00"


def to_cds_layout(ds):
    """Rename to CDS short names, round to CDS precision, and convert coords to Greenwich / N→S.

    ``ds`` must be the whole box: the rounding grid of each hour depends on
    that hour's range over it.
    """
    rename = {src: dst for src, dst in ARCO_TO_CDS.items() if src in ds}
    ds = ds.rename(rename)
    for name in rename.values():
        field = ds[name].astype("float64")
        low = field.min(("latitude", "longitude"))
        span = field.max(("latitude", "longitude")) - low
        step = 2.0 ** np.ceil(np.log2(span.where(span > 0, 1.0) / (2**GRIB_BITS_PER_VALUE - 1)))
        packed = (low + ((field - low) / step).round() * step).astype("float32")
        ds[name] = packed.assign_attrs(ds[name].attrs)
    if "time" in ds.coords and "valid_time" not in ds.coords:
        ds = ds.rename({"time": "valid_time"})
    lon = ((ds.longitude.astype("float64") + 180.0) % 360.0) - 180.0
    ds = ds.assign_coords(longitude=lon).sortby("longitude")
    if float(ds.latitude[0]) < float(ds.latitude[-1]):
        ds = ds.reindex(latitude=ds.latitude[::-1])
    return ds


def stage_days(ds, bbox, year, months, tmp_dir, progress=None):
    """Download each day into ``tmp_dir/days`` as classic NetCDF3.

    NetCDF3 avoids HDF5, so workers may write day files concurrently without
    ``H5Fis_accessible`` races. Staging off the output tree avoids holding a
    whole multi-month field in memory.
    """
    days_dir = Path(tmp_dir) / "days"
    days_dir.mkdir(parents=True, exist_ok=True)
    ds = _wind_vars(ds)
    tname = "time" if "time" in ds.coords else "valid_time"
    days = list(_iter_days(year, months))
    paths = []
    for i, (t0, t1) in enumerate(days, start=1):
        day = _select_bbox(ds.sel({tname: slice(t0, t1)}), bbox).load()
        if day.sizes.get(tname, 0) == 0:
            raise ValueError(f"store has no timesteps for {t0}")
        path = days_dir / f"day_{i:04d}.nc"
        to_cds_layout(day).to_netcdf(path, format=DAY_NETCDF_FORMAT, engine=DAY_NETCDF_ENGINE)
        paths.append(path)
        if progress is not None:
            progress(i, len(days), t0)
    return paths


def stage_months(day_paths, chunk, tmp_dir):
    """Concat staged day files and write one monthly NetCDF4 per chunk entry.

    Open/load and every zlib ``to_netcdf`` hold ``NETCDF_LOCK`` (HDF5). Returns
    ``(final_path, staged_path)`` pairs for ``publish_months``.
    """
    import xarray as xr

    months_dir = Path(tmp_dir) / "months"
    months_dir.mkdir(parents=True, exist_ok=True)
    # Day files are already in time order from stage_days. Open them under the
    # lock so classic/NetCDF4 backends never run concurrent with a zlib write.
    pieces = []
    for p in day_paths:
        with xr.open_dataset(p, engine=DAY_NETCDF_ENGINE) as day:
            pieces.append(day.load())
    tname = "valid_time" if "valid_time" in pieces[0].coords else "time"
    ds = xr.concat(pieces, dim=tname)
    # Added here, not per day: NetCDF3 day files cannot hold the variable-length
    # strings CDS uses for expver.
    final_until = np.datetime64(ds.attrs["valid_time_stop"]) + np.timedelta64(1, "D")
    ds = ds.assign_coords(
        number=((), np.int64(0), NUMBER_ATTRS),
        expver=(tname, np.where(ds[tname].values < final_until, ERA5_EXPVER, ERA5T_EXPVER)),
    )
    ds.attrs[SOURCE_ATTR] = SOURCE_VALUE
    ds.attrs[STORE_ATTR] = ARCO_ZARR_URI
    month_of = ds[tname].dt.month.values
    pairs = []
    for _, m, path in chunk:
        idx = np.nonzero(month_of == m)[0]
        if idx.size == 0:
            raise ValueError(f"chunk download is missing month {m:02d}")
        staged = months_dir / path.name
        piece = ds.isel({tname: idx})
        encoding = {v: dict(NETCDF_ENCODING[v]) for v in piece.data_vars if v in NETCDF_ENCODING}
        # Only the zlib NetCDF4 write needs the lock (HDF5). Suppress the
        # worker-thread create probe (see ``_suppress_os_stderr``).
        with NETCDF_LOCK, _suppress_os_stderr():
            piece.to_netcdf(staged, encoding=encoding)
        pairs.append((path, staged))
    return pairs


def publish_months(pairs):
    """Move staged monthly files into the output tree."""
    written = []
    for final, staged in pairs:
        final.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staged, final)
        written.append(final)
    return written


def thread_local_stores(factory):
    """A callable handing each thread its own opened store."""
    local = threading.local()

    def store():
        if not hasattr(local, "store"):
            local.store = factory()
        return local.store

    return store


def open_arco_store():
    """Open the public ARCO analysis-ready Zarr anonymously."""
    import aiohttp
    import xarray as xr

    return xr.open_zarr(
        ARCO_ZARR_URI,
        chunks=None,
        storage_options={
            "token": "anon",
            # gcsfs passes None by default, which disables aiohttp's timeouts, and
            # zarr waits on reads with no timeout: a stalled GCS connection would
            # block a worker forever. A read timeout raises a retriable error instead.
            "requests_timeout": aiohttp.ClientTimeout(sock_connect=30, sock_read=60),
        },
    )


def fetch_chunk(stores, spec, tag, year, chunk):
    """Fetch one chunk into a temp dir, then publish its months. Never raises."""
    months = [m for (_, m, _) in chunk]
    span = (
        f"{year}-{months[0]:02d}"
        if len(months) == 1
        else f"{year}-{months[0]:02d}..{months[-1]:02d}"
    )
    thread = _pool_thread_number()
    thread_tag = f" (thread {thread})"
    result = {
        "year": year,
        "months": months,
        "span": span,
        "thread": thread,
        "written": [],
        "mb": 0.0,
        "seconds": 0.0,
        "error": None,
    }
    print(f"  {span} submitted ({len(months)} month(s)){thread_tag}", flush=True)
    t0 = time.time()
    try:

        def progress(i, n, day):
            print(f"  {span} day {i}/{n} ({day}){thread_tag}", flush=True)

        with tempfile.TemporaryDirectory(prefix=f"era5_arco_{tag}_{year}_") as tmp:
            tmp_path = Path(tmp)
            day_paths = stage_days(stores(), spec.bbox, year, months, tmp_path, progress=progress)
            pairs = stage_months(day_paths, chunk, tmp_path)
            written = publish_months(pairs)
        result["written"] = written
        result["mb"] = sum(p.stat().st_size for p in written) / 1e6
    except Exception as exc:  # noqa: BLE001  (reported, not swallowed)
        result["error"] = str(exc)
    finally:
        result["seconds"] = time.time() - t0
    return result


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--region",
        default=None,
        help="Region code (e.g. cl, ar, nz). Omit to fetch a bare box, "
        "which then needs --code, --bbox and --years",
    )
    ap.add_argument(
        "--years",
        type=int,
        nargs="+",
        default=None,
        help="Override the year span (default: train[0]..test[-1])",
    )
    ap.add_argument(
        "--bbox",
        type=float,
        nargs=4,
        default=None,
        metavar=("W", "E", "S", "N"),
        help="Override the bounding box, in config order [W, E, S, N]",
    )
    ap.add_argument(
        "--code",
        default=None,
        help="Override the region code. Files key on --file-tag, not on this",
    )
    ap.add_argument(
        "--file-tag", default=None, help="Override the output directory under <input-root>/era5/"
    )
    ap.add_argument("--months", type=int, nargs="+", default=list(range(1, 13)))
    ap.add_argument(
        "--chunk-months",
        type=int,
        default=3,
        help="Months loaded per worker task within a year (1-12, default 3)",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=1,
        help=f"Chunk fetches in flight at once (1-{MAX_WORKERS}, default 1). "
        f"{RECOMMENDED_WORKERS} is recommended for overlapping GCS I/O",
    )
    ap.add_argument(
        "--dry-run", action="store_true", help="Print the request plan and exit without downloading"
    )
    args = ap.parse_args()

    if not 1 <= args.chunk_months <= MAX_CHUNK_MONTHS:
        sys.exit(f"--chunk-months must be 1..{MAX_CHUNK_MONTHS}")
    if not 1 <= args.workers <= MAX_WORKERS:
        sys.exit(f"--workers must be 1..{MAX_WORKERS}")

    spec, years = resolve_spec(args)
    tag = spec.file_tag.lower()
    out_dir = output_dir(spec)

    plan = [
        (y, m, out_dir / f"era5_{tag}_{y}_{m:02d}.nc") for y in years for m in sorted(args.months)
    ]
    todo = [(y, m, out_file) for y, m, out_file in plan if not out_file.is_file()]
    chunks = plan_chunks(todo, args.chunk_months)
    segments = arco_lon_segments(spec.bbox)
    print(f"Region {spec.code}: bbox {spec.bbox} -> ARCO lon segments {segments}")
    print(f"Store: {ARCO_ZARR_URI}")
    print(f"Output directory: {out_dir}")
    print(
        f"{len(plan)} month(s) in plan, {len(plan) - len(todo)} already present, "
        f"{len(todo)} to fetch in {len(chunks)} chunk(s) "
        f"(up to {args.chunk_months} month(s) each)."
    )

    if args.dry_run:
        for year, chunk in chunks:
            months = [m for (_, m, _) in chunk]
            names = ", ".join(p.name for (_, _, p) in chunk)
            print(f"  would fetch {year} months {months} -> {names}")
        return
    if not todo:
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    stores = thread_local_stores(open_arco_store)

    done = 0
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(fetch_chunk, stores, spec, tag, year, chunk) for year, chunk in chunks
        ]
        for future in as_completed(futures):
            result = future.result()
            done += 1
            span = result["span"]
            thread_tag = f" (thread {result['thread']})"
            if result["error"] is None:
                print(
                    f"[{done}/{len(chunks)}] {span} done in {result['seconds']:.0f}s "
                    f"-> {len(result['written'])} file(s), {result['mb']:.0f} MB"
                    f"{thread_tag}",
                    flush=True,
                )
            else:
                failures.append((result["year"], result["months"], result["error"]))
                print(
                    f"[{done}/{len(chunks)}] {span} FAILED: {result['error']}{thread_tag}",
                    flush=True,
                )

    if failures:
        print(
            f"\n{len(failures)} chunk(s) failed; re-run to retry just those "
            f"(completed months are skipped):"
        )
        for year, months, err in failures:
            print(f"  {year} {months}: {err[:100]}")
        sys.exit(1)
    print("\nAll requested months present.")


if __name__ == "__main__":
    main()
