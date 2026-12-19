# The Python Virtual Wind Farm (PyVWF) model

[![CI](https://github.com/ellyess/PyVWF/actions/workflows/ci.yml/badge.svg)](https://github.com/ellyess/PyVWF/actions/workflows/ci.yml)
[![Documentation](https://readthedocs.org/projects/pyvwf/badge/?version=latest)](https://pyvwf.readthedocs.io/en/latest/)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)](https://www.python.org/)
[![License: BSD-3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-green)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.21236619-blue)](https://doi.org/10.5281/zenodo.21236619)

PyVWF turns ERA5 reanalysis into bias-corrected wind power generation. It
started as a Python version of Iain Staffell's
[VWF model](https://github.com/renewables-ninja/pyvwf), which runs the wind
simulations on [Renewables.ninja](https://www.renewables.ninja/), and it
implements the bias correction of
[Benmoufok et al. (2024)](https://doi.org/10.1016/j.energy.2024.133759).

ERA5 winds are biased, and the bias changes from place to place. So capacity
factors simulated straight from ERA5 drift away from what wind farms actually
generate. PyVWF learns an affine correction of the wind speed
(`w_corrected = a*w + b`) from observed generation, for each cluster of units
and each time slice. It then converts the corrected wind to power, so the
non-linear power curve works on corrected winds. Every run records the code,
config and curve library behind its numbers, and
[`pyvwf.viz`](docs/guides/visualisation.md) maps what the correction learned.

```mermaid
flowchart TD
    A[ERA5 reanalysis winds] --> B[Hub-height extrapolation via log wind profile]
    B --> C[Interpolation to turbine locations]
    C --> D["Bias correction on wind speed: w_corrected = a*w + b"]
    O[Observed generation] -. learns a, b per cluster and time slice .-> D
    D --> E[Power curve conversion]
    E --> F[Capacity factors]
```

## Install and run

```bash
git clone https://github.com/ellyess/PyVWF.git
cd PyVWF
pip install -e .
python examples/run_minimal.py   # synthetic data, no downloads, a few seconds
```

With conda, replace the `pip` line with
`conda env create -f environment.yaml && conda activate pyvwf`. The example
prints the error the correction removed. The
[installation guide](docs/guides/installation.md) covers the optional extras
and Docker.

To correct your own fleet, you need two CSV files, one of unit metadata and one
of monthly generation ([your own fleet data](docs/guides/training.md#your-own-fleet-data)).
To run a shipped region, build its inputs with its runbook (the
[New Zealand one](docs/runbooks/nz.md), for example) and run its config:

```bash
pyvwf-validate train --region configs/regions/nz.toml
pyvwf-validate evaluate --region configs/regions/nz.toml \
    --train-run output/validation/NZ/train-<timestamp>
```

The [training guide](docs/guides/training.md) covers the region config, the
input root and the `transfer` command. If you work with a coding agent, point
it at the [`run-pyvwf` skill](skills/run-pyvwf/SKILL.md), which takes it
through the same steps.

## Results

The correction lowers the error in fourteen of the fifteen regions below, and
makes France worse. Most fits carry a caveat marker, and the corrections do not
transfer between regions
([why](docs/results.md#why-corrections-do-not-transfer)). The table gives
capacity-factor RMSE, fitted on the training years and scored on a single test
year the fit never saw. Turbine-level rows score each farm or turbine.
Country-level rows score the national series, simulated on a representative
turbine.

| Region | Level | Train → test | Uncorrected | Corrected |
|---|---|---|---|---|
| Germany (DE) | turbine | 2015-18 → 2019 | 0.086 | **0.057** † |
| Denmark (DK) | turbine | 2015-19 → 2020 | 0.148 | **0.085** § |
| Brazil (BR) | turbine | 2021-23 → 2024 | 0.130 | **0.097** † |
| United States (US) | turbine | 2019-21 → 2022 | 0.108 | **0.096** † |
| Australia (AU-NEM) | turbine | 2020-22 → 2023 | 0.116 | **0.079** † |
| United Kingdom (UK) | turbine | 2015-18 → 2019 | 0.139 | 0.116 † ‡ |
| New Zealand (NZ) | turbine | 2019-23 → 2024 | 0.157 | 0.105 ‡ |
| Chile (CL) | turbine | 2021-23 → 2024 | 0.110 | 0.104 † ‡ |
| Argentina (AR) | turbine | 2021-23 → 2024 | 0.140 | **0.122** † |
| France (FR) | country | 2015-21 → 2023 | 0.019 | 0.022 † (worse) |
| Belgium (BE) | country | 2015-21 → 2023 | 0.081 | **0.018** |
| Ireland (IE) | country | 2017-21 → 2023 | 0.045 | **0.021** |
| Sweden (SE) | country | 2015-21 → 2023 | 0.092 | **0.027** |
| Norway (NO) | country | 2015-21 → 2023 | 0.131 | **0.026** † |
| Spain (ES) | country | 2015-21 → 2023 | 0.071 | **0.030** |

Read each number with its markers:

- † means the fit is degenerate: a cluster's scalar falls outside 0.2 to 3.0,
  or its offset did not converge. The aggregate is real, but not every
  per-cluster factor is usable. Seven of the nine turbine-level rows carry it,
  and two of the six country-level rows.
- ‡ means the gain cannot be told apart from zero when the test year's units
  are resampled.
- § means a small share of the fleet lies outside the loaded ERA5 extent, so
  its winds were extrapolated.
- Italy and Portugal are suspended, because most of their fits are refused on
  their representative turbine's curve. The Netherlands is excluded for a
  defect in its observed series.

The [scorecard](docs/scorecard.md) is the home of these numbers, with the run
behind each one and [how to reproduce it](docs/scorecard.md#reproducing-a-row).
`tests/test_readme_results.py` checks this table against it. Every finished
study, negative results included, is on the [results page](docs/results.md).

## Physics-informed correction (experimental)

`pyvwf.pinn` is a research alternative to the affine correction, for a region
with no observed generation to fit against. It is experimental and
unpublished, `pyvwf-validate` does not use it, and it has no stable API. The
method and its results so far are on the
[results page](docs/results.md#physics-informed-correction).

## Limitations

- The correction is statistical. It does not model wake effects explicitly, and
  the choice of power curve changes the result a lot.
- PyVWF is screening-level, not an accredited yield assessment. Nothing here is
  MEASNET or DNV accredited, and none of it is investment advice.
- Each region has one test year. The result to report is the drop from
  uncorrected to corrected. The ordering of two close configurations means
  nothing, and neither does the exact best cluster count.

The full list is in [docs/design/limitations.md](docs/design/limitations.md).

## How this is built

I wrote PyVWF by hand during my PhD at Imperial College London, from 2022. The
method, the affine correction and its first validation all came before I used
any coding agent. Since mid-2026 I have developed it with Claude Code, under
written rules ([AGENTS.md](AGENTS.md)) and checks a machine runs. I make every
scientific decision, and I review every diff before it is committed.

[Development with coding agents](docs/design/ai-native-development.md) lists
what each check misses and the mistakes that reached publication. The research
record is archived at tag `archive/research-2026-10-27`
([archive.md](docs/archive.md)), including
[a study](https://github.com/ellyess/PyVWF/blob/archive/research-2026-10-27/docs/findings/method-physics-informed-turbine-prereg.md)
registered before any fit and
[reported](https://github.com/ellyess/PyVWF/blob/archive/research-2026-10-27/docs/findings/method-physics-informed-turbine.md)
with the control that failed it.

## Documentation

The documentation is at [pyvwf.readthedocs.io](https://pyvwf.readthedocs.io/),
and the same pages are plain Markdown in [`docs/`](docs/README.md).

## Citation

Please cite both the software and the method paper. The Zenodo DOI is the
*concept* DOI. For the exact version you ran, take the version DOI from the
[record](https://doi.org/10.5281/zenodo.21236619).

> Benmoufok, E. F., Warder, S. C., and Piggott, M. D. *PyVWF: An open Python
> framework for bias-corrected wind power simulation from reanalysis data.*
> Zenodo. [doi:10.5281/zenodo.21236619](https://doi.org/10.5281/zenodo.21236619)

> Benmoufok, E. F., Warder, S. C., Zhu, E., Bhaskaran, B., Staffell, I., and
> Piggott, M. D. (2024). *Improving wind power modelling through granular
> spatial and temporal bias correction of reanalysis data.* Energy.
> [doi:10.1016/j.energy.2024.133759](https://doi.org/10.1016/j.energy.2024.133759)

Wang et al. (2026) also applies the method, in *Energy Conversion and
Management*, [doi:10.1016/j.enconman.2026.121066](https://doi.org/10.1016/j.enconman.2026.121066).
[`CITATION.cff`](CITATION.cff) has the metadata, and
[publications.md](docs/publications.md) the commit behind each published
result.

## Contributing

I am happy to take contributions, especially documentation, new bias-correction
methods, validation case studies and performance work.
[CONTRIBUTING.md](CONTRIBUTING.md) covers setup and tests. For a larger change,
open an issue first.

## Credits, contact and licence

PyVWF is developed by Ellyess F. Benmoufok (benmoufok.ellyess@gmail.com). The
original VWF model is by Iain Staffell (i.staffell@imperial.ac.uk). PyVWF is
part of the [Renewables.ninja](https://renewables.ninja) project, developed by
Stefan Pfenninger and Iain Staffell.

PyVWF is released under the [BSD-3-Clause licence](LICENSE), as is the bundled
open library of power curves, which derives from the NREL turbine-models
archive. Licensed curve libraries and confidential observations are not
redistributed, and [data sources](docs/guides/data-sources.md) gives each
source's terms.
