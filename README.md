# nature

A metalog fit to every location-month of five real datasets, at scale, on rented GPUs,
with [metalog-jax](https://github.com/tjefferies/metalog_jax) 3.0.2.
The results, with a data preview, a sample fit and a sample location's monthly series
for each dataset, go in `REPORT.md`, generated after each dataset's run.

## What a run does

A run fits one dataset, on one or more Runpod pods:

1. **Units:** the dataset is cut into work units: one variable and a range of
   locations, about 5 minutes of fitting each. Pod *k* of *N* takes units *k*,
   *k* + *N*, *k* + 2*N*, and so on.
2. **Each unit:**
   - **Reading:** a prefetch thread reads its groups from the zarr store.
   - **Preparing:** on the device, each group's values become its quantiles at the
     105 `DEFAULT_Y` levels (see Inputs).
   - **Fitting:** `fit_grid` with `MetalogFitMethod.Feasible` fits every group at 3,
     5, 7, 9 and 12 terms. It tries OLS first at each term count, keeps every
     feasible OLS fit, and runs the exchange method only on the rest, so every fit is
     a valid distribution.
   - **Choosing:** each group keeps its lowest-KS fit among the term counts it has
     enough distinct values for.
   - **Writing:** the fits go into a sorted SST file, then onto the fits volume, and
     a done marker follows.
3. **The merge:** once every unit is done, a CPU pod ingests every SST into one
   RocksDB database per dataset. It writes `results.jsonl` and a report bundle, which
   `scripts/report.sh` turns into `REPORT.md`.

Rerunning with the same run ID does only the units that aren't done, so a lost pod
costs only a rerun of its units.

## The data

The stores are zarr v3, on a Runpod volume, made by `data/` (see Getting the data). Each is grouped by location and month, in canonical units.

| Dataset | Variables | Boundedness | Groups (about) |
|---|---|---|---|
| EPA AQS, hourly, 1980–2025 | `ozone` (ppb), `pm25` (µg/m³) | lower bound 0 | 0.6 million |
| NOAA OISST v2.1, daily, 1982–2025 | `sst` (°C) | unbounded | 365 million |
| ISD-Lite, hourly, 2000–2024 | `air_temperature` (°C) | unbounded | 2.5 million |
| GHCN-Daily, 1750–2025 | `TMAX`, `TMIN` (°C); `PRCP`, `SNOW`, `SNWD` (mm) | unbounded; lower bound 0 | 90 million |
| gridMET, daily, 1979–2025 | `tmmx`, `tmmn` (°C); `pr` (mm) | unbounded; lower bound 0 | 820 million |

[`plan.json`](plan.json) holds each variable's settings: its boundedness, its storage
step (its resolution), and the fewest values a group needs.

## Getting the data

`data/` downloads the datasets onto a Runpod global volume, checksumming every file,
then transforms them to the zarr v3 stores the benchmark reads. It's its own uv
project, run from the repository root:

```sh
uv run --project data -m data --help         # or the wrappers in data/scripts/
uv run --project data -m data sizes          # what a fetch would download
uv run --project data -m data fetch --run    # a pod downloads onto the raw volume
uv run --project data -m data transform epa --run    # a pod writes the zarr to staging
uv run --project data -m data copy epa --run         # staging to the transformed volume
```

- **Dependencies:** downloading and the pods' plumbing use only the standard library.
  The transforms need the `transform` group, which the transform pods install from a
  hash-pinned requirements file.
- **Payloads:** a pod's code travels in its environment variables, as an xz tar of
  just the modules its command needs, plus `nature/shared/serve.py`.
- **Keys:** `RUNPOD_API_KEY` (and `USGS_API_KEY`, for USGS) come from the environment,
  or from `.env` at the repository root, which git ignores.
- **Names kept from before the move:** the volumes' marker files
  (`.real_world_data-volume.json`), and the laptop's records in
  `~/.cache/metalog_jax/real_world/`.

## Inputs

- **Values on a bound:** a strict bound sends a value on it to −∞, so zeros can't be
  fit. The stores' read filters keep only wet days and snow days, and EPA's values ≤ 0
  were dropped when its store was written. The report gives each variable's share of
  values filtered out.
- **Ties:** values are stored at a fixed step, such as 0.1 °C, so a month of 30
  values has many ties. Before the quantiles are taken, each value gets uniform
  noise within half a step. The noise is deterministic per group, and stays inside
  the bound.
- **Too little data:**
  - **Skipped groups:** a group needs the variable's minimum count of values, and at
    least 6 distinct values. Otherwise it's skipped and counted, as are OISST's
    sea-ice months, a single repeated −1.8 °C.
  - **Term counts:** a term count is eligible only with 2 distinct values per term.
- **Empty location-months:** those with no values at all, such as a station's months
  outside its record, aren't groups and cost nothing.

## The fits database

One RocksDB database per dataset, at `<fits volume>/<dataset>.rocksdb`.

- **Keys:** 7 bytes, `variable u8 | location u32 | month u16`, big-endian, so a
  location's months come back in time order.
- **Values:** the method (OLS or the fallback), the term count, the bounds, the KS,
  the value count, the KS at each term count, and the fit's own coefficients.
- **Metadata:** the database describes itself in `meta|…` keys: variable codes,
  every location's coordinates, and station IDs. A query needs nothing else.

Plaintext queries are translated to keys:

```sh
python -m nature.fitsdb /fits/epa.rocksdb "ozone 34.05,-118.24 2024-07"
python -m nature.fitsdb /fits/ghcn.rocksdb "TMAX station:USW00023174 2020-01..2024-12"
python -m nature.fitsdb /fits/oisst.rocksdb --info
```

A location is given by coordinates (the nearest stored location, by great-circle
distance) or `station:<id>`, optionally followed by a year, a month, or a range of
months. In Python, `fitsdb.query.iter_location` yields each month's fit rebuilt as a
`Metalog`, ready for `ppf`, `cdf` and `pdf`.

## Scripts

| Script | What it does | Cost |
|---|---|---|
| [`scripts/build_image.sh`](scripts/build_image.sh) | Builds and pushes the image on GitHub, then prints it by digest; `--local` builds it here | — |
| [`scripts/run_docker.sh`](scripts/run_docker.sh) | Runs the image on the synthetic sample stores, on this machine's CPU: 2 workers, the merge and a query | — |
| [`scripts/run_runpod.sh`](scripts/run_runpod.sh) | The Runpod launcher: the fits volume, runs, status, the merge, fetching results, cleanup. A dry run unless `--run`. | Per dataset |
| [`scripts/report.sh`](scripts/report.sh) | Renders `REPORT.md` and its charts from the fetched runs | — |

On Runpod, with RUNPOD_API_KEY and REAL_WORLD_DATA_VOLUME set:

```sh
IMAGE=$(scripts/build_image.sh | tail -n 1)
scripts/run_runpod.sh volume create --run            # once
scripts/run_runpod.sh run --dataset epa --pods 2 --image "$IMAGE"         # dry run
scripts/run_runpod.sh run --dataset epa --pods 2 --image "$IMAGE" --run
scripts/run_runpod.sh watch <run>                    # until the workers finish, ending each
scripts/run_runpod.sh merge <run> --run
scripts/report.sh <run>
```

## Costs

Fitting cost is about the same per group on an H200, an H100 or an A100, near $0.02
per million groups at Secure Cloud prices. More pods shorten a run almost linearly,
and add a few minutes of start-up each. The dry run prints the estimate for the
dataset and pod count; after each run, `REPORT.md` compares it with the actual charges.

| Dataset | One H200 | Eight GPUs |
|---|---|---|
| EPA | minutes, under $1 | — |
| OISST | 1.6–3 h, $8–16 | 16–27 min, $11–19 |
| gridMET | 3.4–7 h, $18–36 | 30–55 min, $21–39 |

The fits volume costs $0.07 per GB per month while it exists.

## Setup and tests

```sh
make install     # uv sync: nature, metalog-jax 3.0.2 from PyPI, and the dev group
make ci          # format check, lint, the tests, and data/'s tests
```

The tests build small synthetic stores (`nature/data/sample.py`) with the real
stores' layout, and fit them on the CPU: about two minutes. Nothing reaches Runpod;
the launcher's tests use a fake client.

## Layout

| Path | What's in it |
|---|---|
| `nature/data/` | Reading the zarr stores; the synthetic sample stores |
| `nature/fit/` | Preparing batches on the device, the Feasible grid and per-group selection |
| `nature/fitsdb/` | The RocksDB database's keys, values and metadata; plaintext queries; the CLI |
| `nature/run/` | Work units, the worker loop on each pod, aggregates, and the merge |
| `nature/report/` | The report bundle (on the merge pod) and `REPORT.md` (on the laptop) |
| `nature/launch/` | The Runpod launcher |
| `nature/shared/` | Helpers copied from metalog-jax's GPU benchmark: Runpod's API, the results server, the run manifest and the charts' theme |
| `nature/plan.json` | Per-variable settings, batch sizes, the Feasible solver's chunk size and estimates; `plan.local.json` for the sample stores |
| `data/` | Downloading the datasets and transforming them to zarr: its own uv project, with its own tests |
| `docs/` | The plan, the task list and the PR draft this repository started from |
