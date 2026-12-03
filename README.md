# nature

A metalog fit to every location-month of five real datasets, at scale, on rented GPUs,
with [metalog-jax](https://github.com/tjefferies/metalog_jax) 3.0.2.
The results, with a data preview, a sample fit and a sample location's monthly series
for each dataset, go in `REPORT.md`, generated after each dataset's run.

## What a run does

A run fits one dataset, on one or more Runpod pods:

1. **Units:** the dataset is cut into work units: one variable and a range of
   locations. A unit is sized to take `unit_target_s` (5 minutes) at the plan's
   estimated speed (`estimates.us_per_group`), so it's only as close to 5 minutes as
   that estimate is (see Costs). Pod *k* of *N* takes units *k*, *k* + *N*,
   *k* + 2*N*, and so on.
2. **Each unit:**
   - **Reading:** a prefetch thread reads its groups from the zarr store, one reader
     batch at a time.
   - **Preparing:** on the device, each group's values become its quantiles at the
     105 `DEFAULT_Y` levels (see Inputs). Prepared batches have fixed shapes that
     follow the values: dense ones `batch_groups` rows, ragged ones bucketed by
     group size, up to 524,288 rows of short groups.
   - **Gathering:** only the groups to be fit go on to fitting, not skipped groups or
     the padding that fills out a prepared batch. They wait across reader batches
     until `batch_groups` (131,072) of them fill a fit batch, so nearly every fit has
     the same full shape. A unit's last fit batch is padded with a fixed row that OLS
     fits exactly, which costs the solver little.
   - **Fitting:** `fit_grid` with `MetalogFitMethod.Feasible` fits every group at 3,
     5, 7, 9 and 12 terms. It tries OLS first at each term count, keeps every
     feasible OLS fit, and runs the exchange method only on the rest, so every fit is
     a valid distribution. The exchange method runs in chunks of up to `chunk_size`
     (65,536) fits, from a fixed set of sizes, so it stops compiling once each size
     has run.
   - **Choosing:** each group keeps its lowest-KS fit among the term counts it has
     enough distinct values for.
   - **Writing:** once all of a reader batch's groups are fit, its fits go into a
     sorted SST file, in key order. At the end of the unit, the SST goes onto the fits
     volume, and a done marker follows.
3. **The merge:** once every unit is done, a CPU pod ingests every SST into one
   RocksDB database per dataset. It writes `results.jsonl` and a report bundle, which
   `scripts/report.sh` turns into `REPORT.md`.

Rerunning with `--run-id <run>` and the same plan, with any number of pods, does only
the units that aren't done. So a lost pod costs a rerun of its units; a unit that was
in progress starts over.

## The data

The stores are zarr v3, on a Runpod volume, made by `data/` (see Getting the data). Each is grouped by location and month, in canonical units.

| Dataset | Variables | Boundedness | Groups (about) |
|---|---|---|---|
| EPA AQS, hourly, 1980–2025 | `ozone` (ppb), `pm25` (µg/m³) | lower bound 0 | 0.6 million |
| NOAA OISST v2.1, daily, 1982–2025 | `sst` (°C) | unbounded | 365 million |
| ISD-Lite, hourly, 2000–2024 | `air_temperature` (°C) | unbounded | 3.3 million |
| GHCN-Daily, 1750–2025 | `TMAX`, `TMIN` (°C); `PRCP`, `SNOW`, `SNWD` (mm) | unbounded; lower bound 0 | 90 million |
| gridMET, daily, 1979–2025 | `tmmx`, `tmmn` (°C); `pr` (mm) | unbounded; lower bound 0 | 820 million |

[`nature/plan.json`](nature/plan.json) holds each variable's settings: its
boundedness, its storage step (its resolution), and the fewest values a group needs.
It also holds the batch sizes, the solver's `chunk_size`, and the speed estimates.
A run is pinned to its plan's SHA-256, so a run can only be resumed with the same plan.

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
  - **Coverage (ISD):** an hourly month must also cover the month. It needs values on
    20 of its days, and no stretch of the day longer than 6 hours may be empty on
    every day (hours wrap at midnight). So months from stations that report every 3
    or 6 hours are fit, and months observed only in daytime aren't, whatever their
    count. ISD's minimum count is 80: 20 days at 4 values a day. Before this rule,
    ISD needed 480 values, and half its station-months were skipped.
  - **What's skipped:** for each variable, the report counts groups by outcome (fit,
    or why not), by days with values and, for hourly data, by values per day with
    values. 24 is hourly reporting, 8 every 3 hours, 4 every 6.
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
| [`scripts/run_runpod.sh`](scripts/run_runpod.sh) | The Runpod launcher: the fits volume, runs, status and watch, the merge, fetching results and logs, cleanup. A dry run unless `--run`. | Per dataset |
| [`scripts/report.sh`](scripts/report.sh) | Renders `REPORT.md` and its charts from the fetched runs | — |

On Runpod, with `RUNPOD_API_KEY` and `REAL_WORLD_DATA_VOLUME` set (or `--data-volume`
passed to `run`). Unlike `data/`, the launcher doesn't read `.env`, so export the key
first:

```sh
export RUNPOD_API_KEY="$(sed -n 's/^RUNPOD_API_KEY=//p' .env)"
IMAGE=$(scripts/build_image.sh | tail -n 1)
scripts/run_runpod.sh volume create --run            # once
scripts/run_runpod.sh run --dataset epa --pods 2 --image "$IMAGE"         # dry run
scripts/run_runpod.sh run --dataset epa --pods 2 --image "$IMAGE" --run
scripts/run_runpod.sh watch <run>                    # until the workers finish, ending each
scripts/run_runpod.sh merge <run> --run
scripts/run_runpod.sh watch <run>                    # until the merge finishes
scripts/run_runpod.sh fetch <run>                    # results and logs, then ends the merge pod
scripts/report.sh <run>
```

To resume a run, run `run` again with `--run-id <run>`.

**Logs:**
- **Where:** each pod logs to its container output and to `<fits volume>/<run>/logs/`
  (`worker-<k>.log`, `merge.log`). `fetch` downloads them into `results/<run>/`.
- **What:**
  - At start: the image, metalog-jax and JAX versions, the GPU, the plan and the
    solver's chunk size.
  - While a unit runs, a progress line every minute:
    `unit …: N reader batches read, M written, F fits so far, T in`. Reader batches
    are written in bursts as each fit batch finishes: about five at a time for EPA.
  - When a unit is done: its fits, groups/s, and read, prepare, fit and write times.
  - JAX's compilations.
- **Settings:** `BENCH_LOG_LEVEL=DEBUG` logs more, and `BENCH_LOG_COMPILES=0` turns
  off the compilation lines.

## Costs

Measured so far, at Secure Cloud prices:

| Dataset | GPUs | Time | Cost |
|---|---|---|---|
| EPA, 0.6 million groups | one H100 | 20 min, start-up included | about $1.50 |
| ISD, 480-value rule: 3.3 million groups, half fit | four H100s | 10–12 min per pod, start-up included | about $3.20, plus the merge |
| ISD, coverage rule: 2.7 million fit | four H100s | 11–13 min per pod, start-up included | about $3.40, plus a 4-minute merge |

**Rates per fitted group, on an H100:**
- **EPA:** about 1,700 µs, before fit batches were filled across reader batches.
- **ISD, coverage rule:** 589 µs once a pod has warmed up, with full fit batches
  and 16 larger units. Each pod's first unit also spent about 110 s warming up.
  The 480-value run, with 30 smaller units, managed 854 µs.

**The plan's estimates come from ISD's coverage run.**
- **Where they live:** `estimates` in the plan, which says its source in
  `estimates.source`.
- **Which GPUs:** the H100's rate is ISD's, rounded to 600 µs. It's applied to every
  group as if all were fit, so a dataset that skips groups finishes sooner. The
  H200's and A100's rates are scaled from it by metalog-jax's GPU benchmark.
- **Pod overhead:** 300 s per pod covers start-up, the first unit's warm-up, and
  collecting the results.
- **What uses them:**
  - The dry run's time and cost.
  - `REPORT.md`'s comparison with each run's actual charges.
  - The size of a work unit: about 590,000 location-months, at most 6 minutes on an
    H100.

Projected from ISD's rate:

| Dataset | Groups | One H100 | Eight H100s |
|---|---|---|---|
| EPA | 0.6 million | 0.2 h, $1 | 0.1 h, $3 |
| ISD | 3.3 million | 0.6 h, $3 | 0.2 h, $5 |
| GHCN | 90 million | 15 h, $66 | 2.0 h, $69 |
| OISST | 365 million | 61 h, $270 | 7.7 h, $270 |
| gridMET | 820 million | 137 h, $600 | 17 h, $600 |

**The daily datasets are projections.**
- **Why they may differ:** ISD's groups are hourly. A daily group has about 31
  values, and its fits may need the exchange method more or less often than ISD's
  (42%) or EPA's (43%).
- **How to measure:** before committing to a big run, run one pod with a short
  `--hours` for a few units, and read the units' groups/s.
- **The merge scales too:** ISD's merge handled 2.7 million fits in 80 s, so
  OISST's would take about 3 hours. Give it `merge --hours 6`.

More pods shorten a run almost linearly, and add a few minutes of start-up each. A
pod stops taking new units as it nears its `--hours` cap (4 by default). A longer run
is resumed with `--run-id`, or given more hours. The fits volume costs $0.07 per GB
per month while it exists.

## Setup and tests

```sh
make install     # uv sync: nature, metalog-jax 3.0.2 from PyPI, and the dev group
make ci          # format check, lint, the tests, and data/'s tests
```

The tests build small synthetic stores (`nature/data/sample.py`) with the real
stores' layout, and fit them on the CPU: about a minute. Nothing reaches Runpod;
the launcher's tests use a fake client.

## Layout

| Path | What's in it |
|---|---|
| `nature/data/` | Reading the zarr stores; the synthetic sample stores |
| `nature/fit/` | Preparing batches on the device; gathering groups into fit batches, the Feasible grid and per-group selection |
| `nature/fitsdb/` | The RocksDB database's keys, values and metadata; plaintext queries; the CLI |
| `nature/run/` | Work units, the worker loop on each pod, aggregates, and the merge |
| `nature/report/` | The report bundle (on the merge pod) and `REPORT.md` (on the laptop) |
| `nature/launch/` | The Runpod launcher |
| `nature/shared/` | Helpers copied from metalog-jax's GPU benchmark: Runpod's API, the results server, the run manifest and the charts' theme |
| `nature/plan.json` | Per-variable settings, batch sizes, the Feasible solver's chunk size and estimates; `plan.local.json` for the sample stores |
| `data/` | Downloading the datasets and transforming them to zarr: its own uv project, with its own tests |
| `docs/` | The plan, the task list and the PR draft this repository started from |
