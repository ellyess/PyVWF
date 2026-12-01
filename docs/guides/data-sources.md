# Data sources and preprocessing

What each data source is, its licence, how it is fetched, and **what the
processing does to it**, for every region. The step-by-step acquisition is in
each region's runbook (`docs/runbooks/<cc>.md`), and the adapter contract in
[adding an adapter](adding-a-region.md#adding-an-adapter).

**Licence key**, used in the `Lic.` column below: **open** = redistributable;
**mixed** = open coordinates over a confidential generation series;
**confidential** = confidential or commercial, never redistributed.

Nothing under `input/` is committed except the region shapes in
`input/reference/shapes/`; the open curve library ships in the package. Every
fetch script runs under your own credentials (CDS, ENTSO-E, CEN keys).
Results *derived* from confidential inputs are shareable; the inputs are not.

## Input layout

Paths are defined centrally in [`src/pyvwf/config.py`](../../src/pyvwf/config.py)
(`PyVWFPaths`); `PYVWF_INPUT` redirects the root.

| Data | Format | Location |
|---|---|---|
| ERA5 winds | NetCDF | `input/era5/<TAG>/*.nc` |
| Turbine metadata + generation | CSV | `input/observations/turbine/<CC>/` |
| Country grid points + observations | CSV | `input/observations/country/{grid_points,observations}/<cc>/` |
| Power curves + models | CSV | `src/pyvwf/resources/{power_curves,models}.csv` (the open library), or `<input root>/reference/` for another |

`<CC>` is the upper-case code, `<cc>` lower-case.

---

## 1. Data sources by region

Each region declares its data source in `configs/regions/<code>.toml`; the
harness resolves it to an adapter in `src/pyvwf/sources/`. Every data source is
reduced to a **monthly capacity factor** before correction.

| Region | Code | Adapter | Source | Lic. | Fetch → Process | Runbook |
|---|---|---|:---:|:---:|---|---|
| Denmark | DK | `european-turbine` | Danish Energy Agency turbine register (monthly kWh) | open | `fetch/dk.py` → `process/dk.py` | [DK](../runbooks/dk.md) |
| United Kingdom | UK | `european-turbine` | REPD metadata + Ofgem ROC certificates | mixed | `fetch/uk.py` → `process/uk.py` | [UK](../runbooks/uk.md) |
| Germany | DE | `european-turbine` | WindStats per-turbine register (commercial) | confidential | (none) → `process/de.py` | [DE](../runbooks/de.md) |
| Spain (hist.) | ES-WS | `windstats` | WindStats generation + GWPT coordinates | mixed | (none) → `process/windstats.py` | [ES](../runbooks/es.md) |
| United States | US | `eia-us` | EIA-923 netgen + EIA-860 + USWTDB heights | open | (none) → `process/eia_us.py` | [US](../runbooks/us.md) |
| Brazil | BR | `ons-br` | ONS `FATOR_CAPACIDADE` hourly CF + constrained-off | open | (none) → `process/ons_br.py` | [BR](../runbooks/br.md) |
| Australia (NEM) | AU-NEM | `aemo-nem` | AEMO NEMWEB 5-min SCADA + Generation Information | open | `fetch/aemo_au.sh` → `process/aemo_au.py` | [AU-NEM](../runbooks/au_nem.md) |
| New Zealand | NZ | `emi-nz` | EA EMI `Generation_MD` half-hourly injection | open | `fetch/emi_nz.py` → `process/emi_nz.py` | [NZ](../runbooks/nz.md) |
| Chile | CL | `cen-cl` | Coordinador SIP `generacion-real` hourly | open | `fetch/cen_cl.py` → `process/cen_cl.py` | [CL](../runbooks/cl.md) |
| Argentina | AR | `cammesa-ar` | CAMMESA/MEM monthly generation | open | `fetch/cammesa_ar.py` → `process/cammesa_ar.py` | [AR](../runbooks/ar.md) |
| Spain, Ireland, Netherlands | ES IE NL | `entsoe-country` | ENTSO-E national generation; Ireland's capacity rebuilt from GWPT; NL excluded | open | `datasets/generate_country_level_training_data.py`; IE then `region_tools/repair_country_capacity.py` | [ENTSO-E](../runbooks/entsoe.md) |
| Italy | IT | `entsoe-country` | ENTSO-E generation over Eurostat's year-end wind fleet | open | generator → `region_tools/build_it_capacity_from_eurostat.py` | [ENTSO-E](../runbooks/entsoe.md) |
| Sweden | SE | `entsoe-country` | ENTSO-E generation over Energimyndigheten's year-end wind fleet | open | generator → `region_tools/build_se_capacity_from_energimyndigheten.py` | [ENTSO-E](../runbooks/entsoe.md) |
| Norway | NO | `entsoe-country` | NVE metered farm output over NVE's turbine register (2015-21); ENTSO-E generation over the register (2023) | open, attribution | generator → `region_tools/build_no_obs_from_nve.py` | [ENTSO-E](../runbooks/entsoe.md) |
| Portugal | PT | `entsoe-country` | ENTSO-E generation over REN Data Hub's month-end wind fleet | mixed | generator → `region_tools/build_pt_capacity_from_ren.py` | [ENTSO-E](../runbooks/entsoe.md) |
| Belgium | BE | `entsoe-country` | Elia Open Data `ods031` output and monitored capacity | open | `region_tools/build_be_obs_from_elia.py` | [ENTSO-E](../runbooks/entsoe.md) |
| France | FR | `entsoe-country` | RTE eCO2mix definitive output and year-end fleet, from ODRE | open | `region_tools/build_fr_obs_from_rte.py` | [ENTSO-E](../runbooks/entsoe.md) |
| Sweden (per zone) | SE-BZ | `entsoe-zonal` | The same fetch, read per bidding zone | open | `datasets/generate_country_level_training_data.py` | [ENTSO-E](../runbooks/entsoe.md) |

## 2. What the processing does (per region)

The common shape: raw generation → align to UTC monthly bins → divide by
installed capacity → monthly CF, plus a coordinate/curve/height join where the
source lacks them. The region-specific work:

- **DK**: `european-turbine`. Convert ETRS89/UTM 32N to lon/lat, map
  `Land`/`Hav` to onshore/offshore, reshape per-year sheets to long
  `ID,year,month,generation_kwh`. Coordinates are exact and per-turbine, so no
  GWPT join. kWh → CF at load.
- **UK**: REPD gives open metadata; Ofgem ROC certificates give energy, banded
  to generation. Open RER export or the confidential certificate warehouse (the
  mixed-licence split is flagged in the runbook and the processor).
- **DE**: WindStats per-turbine register; postcode → coordinate via
  `geolocate.germany.csv`. Confidential: writes only to git-ignored `input/`.
- **ES-WS**: WindStats generation joined to GWPT coordinates by a
  thewindpower name map. Historical 1998-2000 fleet (old ~600 kW machines).
- **US**: EIA-923 net generation, EIA-860 nameplate + coordinates, USWTDB hub
  heights. Drops annual (`A`) respondents (imputed months); `--bbox` must match
  the ERA5 box or out-of-domain plants snap to the wrong cell. Curves matched to
  the curve library by rating band and specific power.
- **BR**: ONS publishes CF per *complex* (collector-substation coordinates and
  time-varying capacity in the same file). A constrained-off (`RESTRICAO_COFF`)
  series builds a curtailment mask; the Nordeste curtails heavily. One default
  curve for every unit.
- **AU-NEM**: 5-min SCADA summed to monthly energy, AEST → UTC, over
  Generation Information nameplate. Real turbine specs
  (`configs/curation/au_turbine_models.csv`) drive matched curves.
- **NZ**: half-hourly metered injection, trading-period → UTC through
  `Pacific/Auckland` (DST 46/48/50-period days pinned by tests), summed over
  multi-POC farms, against a staged-capacity history. Curated farm table gives
  coordinates, hub heights, and turbine models; commissioning-ramp months masked.
- **CL**: hourly `generacion-real` (delivered energy) → monthly CF against
  registered capacity, in Chilean civil time with daylight saving, the clock
  changes' unplaceable hours dropped. Coordinates joined from GWPT;
  turbine specs (`configs/curation/cl_turbine_specs.csv`) drive matched curves
  and hub heights; leading pre-operational months stripped.
- **AR**: monthly GWh (native resolution, no timezone logic). CAMMESA carries
  no capacity, so the CF denominator is joined from GWPT, corrected to the real
  per-phase nameplate (turbine count × unit MW) in
  `configs/curation/ar_coord_overrides.csv` where GWPT gave a phase-split
  full-farm value. Zero-generation and steady-underperforming codes are dropped
  (`configs/curation/ar_fleet_exclusions.csv`). Turbine specs drive matched
  curves.
- **Country-level (ENTSO-E)**: see §4.

Turbine-level sources report at different native units (turbine / farm / plant /
complex); the per-adapter unit, time convention, and curtailment handling are in
the [built-in adapters](adding-a-region.md#built-in-adapters) table.

### Source URLs

| Source | Endpoint | Access | Licence |
|---|---|---|---|
| Danish Energy Agency | `ens.dk/media/4945/download`, `.../4948/download` | download | open, attribution |
| UK REPD | `gov.uk/.../renewable-energy-planning-database-quarterly-extract` | download | OGL |
| Ofgem ROC | `rer.ofgem.gov.uk` (open) / certificate warehouse (confidential) | export / licensed | mixed |
| EIA-923 / EIA-860 | `eia.gov/electricity/data/` | download | US public domain |
| USWTDB | `energy.usgs.gov/uswtdb/data/` | download | US public domain |
| ONS Brazil | `dados.ons.org.br` (`fator-capacidade-2`) | open portal | ONS Open Data |
| AEMO NEM | `nemweb.com.au/Data_Archive/.../MMSDM` | download | open |
| EA EMI (NZ) | `emi.ea.govt.nz/Wholesale/Datasets/Generation/Generation_MD/` | download | open |
| CEN Chile | `sipub.api.coordinador.cl` (SIP) | API (free key) | public transparency |
| CAMMESA (AR) | `cammesaweb.cammesa.com/erenovables/` | download | public |
| ENTSO-E | `transparency.entsoe.eu` | API (free key) | public-by-regulation |
| Elia (BE) | `opendata.elia.be`, dataset `ods031` | open portal | Elia Open Data Licence |
| ODRE (FR) | `odre.opendatasoft.com`, datasets `eco2mix-national-cons-def` and `parc-prod-par-filiere` | open portal | Licence Ouverte v2.0 |
| Energimyndigheten (SE) | `pxexternal.energimyndigheten.se`, table `Vindkraftsstatistik/EN0105_1` | API | Swedish official statistics; no licence stated |
| NVE (NO) | `nve.no/media/13399/vindprod2002-2021_kraftverk_utcplus1.xlsx`; `api.nve.no/web/WindPowerplant/GetWindPowerPlants` | download / API | NVE credited, content unchanged; register NLOD |
| REN Data Hub (PT) | `servicebus.ren.pt/datahubapi/electricity/ElectricityInstalledPowerMonthly` | API | no reuse licence published ("All rights reserved"); kept local |
| Eurostat (audit; IT capacity) | `nrg_bal_peh`, gross wind production; `nrg_inf_epcrw`, net wind capacity | download | reuse with the source acknowledged |
| WindStats (DE, ES) | commercial subscription | (none) | confidential, commercial |

---

## 3. Shared inputs (all regions)

**ERA5 reanalysis (the wind field).** Hourly 100 m + 10 m u/v winds at 0.25°,
written as per-month `era5_<tag>_<YYYY>_<MM>.nc` under `<input-root>/era5/`.
Two fetch paths write the same file names, variable names and coordinate
order (Greenwich-centred longitudes for boxes in [-180, 180]); pick one:

- Copernicus CDS (`reanalysis-era5-single-levels`): needs a CDS account
  (`~/.cdsapirc`). `scripts/fetch/era5.py --region <cc>` takes the box and
  years from the region TOML and batches 3 months per CDS request (the
  cost-limit ceiling).
- [ARCO-ERA5](https://github.com/google-research/arco-era5) on Google Cloud
  (analysis-ready Zarr, anonymous GCS): no CDS account.
  `scripts/fetch/era5_arco.py` takes the same flags; install `gcsfs` and
  `zarr` (the `data` extra). ARCO longitudes are 0..360 and are converted to
  [-180, 180] before writing. The files also carry the CDS `number` and
  `expver` coordinates, so ARCO and CDS months can share one directory, and
  winds rounded to the precision of CDS's 16-bit GRIB packing. That puts them
  on the same step as CDS each hour, but not on the same values: the two
  usually agree within about one packing step (about 0.001 m/s when the
  hour's range is under 64 m/s), and within two steps in the check below.
  Each ARCO month also sets global attributes `pyvwf_era5_source=arco` and
  `pyvwf_era5_store` (the Zarr URI), once per file, so a mixed directory can
  be audited without changing variables or coordinates. ARCO has no per-hour
  ERA5T flag: hours after the store's `valid_time_stop` are written as
  `expver` `0005` as of the fetch.

In general, CDS is better for small map regions because it clips and downloads
the exact region you request. ARCO downloads timeslices for the entire globe
and then extracts the requested box. However, recently CDS has experienced long
queueing times, and has introduced [restrictions](https://forum.ecmwf.int/t/data-stores-service-protection-measures-affecting-data-downloads-and-account-access-cds-ads-ewds-ecds/15481)
on parallel downloads. ARCO is backed by Google Cloud Storage and therefore
has far higher throughput capacity. If you're downloading a large region, and
are on a fast connection, or using a Google Cloud VM, you may find ARCO more
performant. Also note that fetched ARCO files are roughly 5% larger than equivalent
CDS files (Eg: 1 month for all of Canada is 175MB from ARCO, 166MB from CDS).

On 2026-11-28, Canada January 2020 from live ARCO
(`input/era5/CA/era5_ca_2020_01.arco.nc`) was compared pointwise to a CDS
file for the same month and box (`input/era5/CA/era5_ca_2020_01.nc`). The
grids and hourly times matched (744 × 75 × 353; latitude 60.0→41.5,
longitude −140.0→−52.0), with `number=0`, `expver=0001`, and no missing
winds. Mean absolute differences on `u100`/`v100`/`u10`/`v10` were about
2.3×10⁻⁴ to 3.1×10⁻⁴ m/s and maxima about 8.8×10⁻⁴ to 1.05×10⁻³ m/s;
every point lay within two reconstructed CDS packing steps (4.88×10⁻⁴ or
9.77×10⁻⁴ m/s that month), and about 2–3% of points exceeded one step.
That check is one month and one box only.

Big boxes (US, BR) are reduced to yearly daily means by
`scripts/era5/combine.py`.

**Which ERA5 each European config reads.** Every European config, maintained
and scorecard alike, reads `era5/EU_2026-09`, and ES-WS reads `era5/ES`. The
first carries no roughness field, so `prep_era5` derives the roughness per
timestep, which is the default. The reasons are in
[`roughness-temporal-treatment.md`](../design/roughness-temporal-treatment.md).

The European rows published before 2026-09-13 read the older `era5/EU`
archive: one hourly file per year, 2015 to 2023, each carrying `z0` as one
static field, the annual mean of the roughness derived from the 10 m to 100 m
shear. No configuration on main reads it, and it is kept unchanged so those
rows stay reproducible. Its builder is at tag `archive/research-2026-10-27`
([archive.md](../archive.md#reproducing-a-result-from-the-tag)):

```bash
git checkout archive/research-2026-10-27
python src/pyvwf/datasets/combine_era5_files.py --all-years --add-roughness \
    --roughness-source pyvwf
```

**Coordinates and capacity: Global Wind Power Tracker (GWPT).** Global Energy
Monitor, CC-BY-4.0, at `input/reference/gwpt/`. Supplies coordinates (CL, AR,
ES-WS) and per-phase capacity (AR). Also supplies capacity weights for every
country-level grid via `scripts/region_tools/weight_country_grid_points.py`
(§4 and the region guide); start/retirement years let the fleet be reconstructed by year. One known
spurious record is excluded in `configs/curation/gwpt_exclusions.csv`.
Records the tracker leaves undated take a start year from
`configs/curation/gwpt_start_years.csv` where a national register dates them;
the rest are counted in every year.

**Registers that date the tracker's records.** Written into
`configs/curation/gwpt_start_years.csv` by
`scripts/region_tools/backfill_gwpt_start_years.py`, which reads them from
`input/reference/registers/` (local, git-ignored):

- `nve_wind_in_operation_<date>.json`: NVE's wind plants in operation, with
  each plant's turbines and their dates, from
  `https://api.nve.no/web/WindPowerplant/GetWindPowerPlantsInOperation`
  (NLOD).
- `odre_registre_eolien_<date>.csv`: the ODRE national register of production
  installations, filtered to wind (`codefiliere = "EOLIE"`), from
  `odre.opendatasoft.com`, dataset
  `registre-national-installation-production-stockage-electricite-agrege`
  (Licence Ouverte). Most installation names are confidential, so matching is
  by commune and capacity.
- `fr_communes_centre_<date>.json`: French commune centres, from
  `https://geo.api.gouv.fr/communes?fields=code,nom,centre` (Licence Ouverte).

**Bidding-zone geometry.** Real polygons vendored under
`configs/curation/zones/` (SE from entsoe-py, MIT; NO from NVE, NLOD).
Used by the zone-aware weighting in
`scripts/region_tools/weight_country_grid_points.py` so a grid-point cluster is the bidding zone its observations describe.
That directory's README carries provenance and caveats. Not used:
electricitymaps-contrib (AGPL) or PyPSA-Eur's derived zones.

**Hub heights: GOWIRES.** Global hub-height dataset (Zenodo, CC-BY-4.0), ~32%
coverage, a fallback where the source omits height. NZ, CL and AR use curated
per-farm heights instead.

**Power curves and turbine models.**
- *Open (shipped, committed):* `src/pyvwf/resources/{power_curves,models}.csv`,
  the NREL/turbine-models library (BSD-3-Clause, DOI 10.11578/dc.20210112.1,
  VWF-smoothed), the default for any input root without curve tables.
  Provenance in `power_curves_provenance.csv`.
- *Licensed (local only, confidential):* `input/reference/{power_curves,models}.real.csv`,
  the renewables.ninja/VWF library from thewindpower.net. Swap in for production
  runs; the merged set is under `input/combined/reference/` (`PYVWF_INPUT=input/combined`).

**Region shapes.** `input/reference/shapes/*.geojson`, onshore/offshore outlines
for clustering (committed).

---

## 4. Country-level (ENTSO-E) layout

The nine country-level regions use grid-sampled ERA5 against a national
observed series. `python -m pyvwf.datasets.generate_country_level_training_data`
builds the grid points of all nine and fetches the ENTSO-E observations of
seven; the harness then trains and evaluates like any region. The steps,
including the capacity weighting and the observation audit, are in
[A country-level region](adding-a-region.md#a-country-level-region), and the
order for the shipped regions is in the [ENTSO-E runbook](../runbooks/entsoe.md).

- **ENTSO-E (ES, IE, NL, and the files the SE, NO, PT and IT builders start
  from).** The fetch takes every wind type, onshore and offshore, unless
  `--psr-type` names one. Generation is
  the wind types' output, with any consumption column left out. An hour in
  which a wind type that reports is missing is dropped, so the remaining types
  are never taken for the whole fleet; outside a type's first and last reported
  hour it is taken not to exist yet. The capacity-factor denominator is
  ENTSO-E's installed capacity.
- **IE: capacity rebuilt.** ENTSO-E's register is frozen for 2015-21 while the
  fleet nearly doubled, so `scripts/region_tools/repair_country_capacity.py IE
  --from-year 2017` rewrites the capacity from GWPT and writes the 2017-21
  training file the IE row reads.
- **SE: Energimyndigheten.**
  `scripts/region_tools/build_se_capacity_from_energimyndigheten.py` keeps
  ENTSO-E's generation and divides it by Energimyndigheten's 31 December wind
  fleet, onshore and offshore, interpolated linearly through the year. The
  per-zone files are not changed.
- **NO: NVE.** `scripts/region_tools/build_no_obs_from_nve.py` builds 2015-21
  from NVE's hourly output per farm, metered at the grid connection, over
  NVE's turbine register. A farm counts in a month only when it is metered
  every hour, its registered capacity is above zero and fixed, and its output
  stays within 1.05 times that capacity. NVE's metered file ends in 2021, so
  2023 keeps ENTSO-E's generation over the register. The per-zone files are
  not changed.
- **PT: REN.** `scripts/region_tools/build_pt_capacity_from_ren.py` keeps
  ENTSO-E's generation and divides it by REN Data Hub's month-end wind fleet,
  onshore and offshore, interpolated linearly through each month.
- **IT: Eurostat.** ENTSO-E's Italian register ran about two years behind
  the fleet in 2016-23 (checked 2026-11-09), so
  `scripts/region_tools/build_it_capacity_from_eurostat.py` keeps ENTSO-E's
  generation and divides it by Eurostat's year-end wind fleet
  (`nrg_inf_epcrw`), interpolated linearly through the year. Eurostat's
  metadata page no longer resolves; the 31 December date was checked against
  Sweden's and France's year-end fleets, which Eurostat matches within 2%.
- **BE: Elia.** `scripts/region_tools/build_be_obs_from_elia.py` sums Elia's
  onshore and offshore output and monitored capacity every 15 minutes,
  averages each hour, and divides output by monitored capacity, so both cover
  the same fleet in every hour. A step with no monitored capacity is a gap.
- **FR: RTE.** `scripts/region_tools/build_fr_obs_from_rte.py` averages RTE's
  half-hourly national wind output (onshore and offshore) to hours and divides
  it by RTE's 31 December wind fleet, interpolated linearly through the year.
  It reads both from ODRE. Three hours of each year's two clock-change days are
  left empty, because RTE's series cannot place them.

The generator run for BE or FR without `--skip-observations` overwrites the
builders' files with ENTSO-E's ([runbook](../runbooks/entsoe.md)); for SE,
NO, PT and IT, a new fetch is followed by their builders again. The generator and
the builders write this layout:

```
input/observations/country/
├── grid_points/<cc>/<cc>_grid_points[_<year>].csv   # ID,lat,lon,height,model,capacity,cluster
└── observations/<cc>/<cc>_{train_<a>_<b>,test_<y>}.csv   # capacity_factor,generation_mw,capacity_mw
```

Zonal regions (NO, SE) also carry per-zone files and an `_aggregated` national
series.

`scripts/analysis/audit_country_observations.py` divides each year's observed
energy by Eurostat's gross wind production, from
`configs/curation/eurostat_wind_gwh.csv`. The physical gates cannot see a
series that measures only part of the fleet; this comparison can.

---

## 5. Evaluated but not shipped

- **Turkey (TR):** EPİAŞ Şeffaflık, evaluated in July 2026. No reachable
  endpoint returns per-plant generation: the injection-quantity (UEVM) endpoint
  returns the national series for any `powerPlantId`, which two plants giving
  byte-identical numbers exposed, and the real-time endpoint refuses the Data
  Consultation subscription. A subscription covering `renewables-service` would
  allow a retest. The runbook and the probe are at the archive tag:
  [`docs/runbooks/tr.md`](https://github.com/ellyess/PyVWF/blob/archive/research-2026-10-27/docs/runbooks/tr.md),
  [`scripts/fetch/epias_tr.py`](https://github.com/ellyess/PyVWF/blob/archive/research-2026-10-27/scripts/fetch/epias_tr.py).
- **Sweden & Finland (WindStats):** the format supports them, but GWPT matches
  only 7-9% of their fragmented fleets. Parked pending a thewindpower.net
  coordinate table ([ES runbook](../runbooks/es.md)).

## 6. Redistribution summary

| May be committed / shared | Must stay local (confidential or mixed) |
|---|---|
| Open curve library, region shapes, zone polygons | WindStats DE/ES generation and per-turbine derivatives |
| All fetch/process scripts, configs, curation tables | Ofgem confidential certificate-warehouse exports |
| Model results / metrics from any source | The licensed `*.real.csv` curve library |
| Provenance and audit tables | Raw `input/` of every region (git-ignored) |

Scripts that touch confidential data print a banner and write only to
git-ignored `input/`. Mixed-licence regions (UK confidential path, ES-WS) flag
the split in their runbook and processor.
