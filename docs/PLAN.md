# Real-world benchmark: fit a metalog to every location-month, at scale

## Context

The transformed stores are on the Runpod global volume (its ID is in `REAL_WORLD_DATA_VOLUME`): `zarr/{epa,gridmet,oisst,ghcn,isd}.zarr`, 29.7 GB in all. Each is grouped by location × month-year, in canonical units, and the untracked `real_world_data/reader.py` reads them.

The goal is a tracked benchmark that fits a metalog to every group, with OLS first and a Feasible fallback. It runs one dataset at a time, over all of that dataset's data, on N GPU pods, and stores the fits in RocksDB for drift analysis. It runs in an image built from the metalog-jax GPU image.

- **EPA first,** to prove the path; then OISST; then the rest, each when you say so.
- **No train/test split,** and no per-method comparison.

### Simplifications from the review

| Was | Now | Why |
|---|---|---|
| Claims, heartbeats and stale-claim takeover | Static interleaved shards, plus done markers | A rerun finishes whatever isn't done, so there's no coordination to get wrong |
| Copying chunks to local NVMe, with checksums and prefetch | Read directly with zarr's thread pool | Dense chunks are 13–18 MB each, so per-file latency barely matters, and the copy pod already checksummed the stores |
| A three-stage threaded pipeline | One prefetch thread for reading, plus JAX's async dispatch | Covers the only stage likely to stall the GPU |
| A WriteBatch fallback for SST writes | None; the `rocksdict` version is pinned for `SstFileWriter` and `ingest_external_file` | One write path |
| Six query forms | Location (coordinates or station) plus an optional month range | Covers the drift use case; bounding boxes and "every location" come later if needed |
| Tie counting, straggler handling, 16+ vCPUs, a per-pod status server, per-pod volumes | Dropped | Not needed for the first runs; the iteration counts and the fallback rate are still recorded |

## Step 1: update issue #60

Edit the live body (`gh issue view 60`, which is newer than `ISSUE_REAL_WORLD_BENCHMARK.md`), then copy the result to the draft file:
- **Datasets:**
  - **The table** becomes what was fetched and transformed:

    | Dataset | One distribution per |
    |---|---|
    | EPA, 1980–2025 | PM2.5 or ozone × location × month |
    | gridMET, 1979–2025 | `tmmx`, `tmmn` or `pr` × cell × month |
    | OISST, 1982–2025 | cell × month |
    | GHCN-Daily, global 1750–2025 | TMAX, TMIN, PRCP, SNOW or SNWD × location × month |
    | ISD-Lite, 2000–2024 | hourly air temperature × location × local solar month |

  - **USGS** is fetched but not transformed. BTS is excluded. ERA5 and the market datasets are later.
- **Grouping:** location × month-year, so each location's months form a drift series.
- **Boundedness:** the table below replaces the issue's generic one. It adds dequantization of rounded values, the sea-ice floor, and the distinct-value rule for term counts.
- **Data handling:** zarr v3 on a Runpod global volume, in canonical units, with the read filters (precipitation and snow > 0; EPA values ≤ 0 dropped).
- **First version:**
  - fit every group with the library's OLS-first, Feasible-fallback grid
  - store the fits in RocksDB
  - report the fallback rates and throughput, in a generated `REPORT.md` with a data preview and a sample group and series per dataset
  - Held-out scoring, Lasso, SPT and the baselines are follow-ups.
- **The GPU benchmark:** it moves to "done".
- **Publishing:** `gh issue edit 60 --body-file <scratchpad>/issue60.md`, then compare.

## Boundedness and inputs, per variable

Each variable gets the boundedness that matches its support. The lower bound is 0, in the canonical unit, wherever the data can't be negative. The read filters and EPA's drop already make every such value strictly positive, which a strict bound requires.

| Dataset | Variable (unit) | Boundedness | Bound | Resolution δ | Minimum count | Notes |
|---|---|---|---|---|---|---|
| gridMET | `tmmx`, `tmmn` (°C) | `UNBOUNDED` | — | 0.1 | 20 days | |
| gridMET | `pr` (mm, wet days) | `STRICTLY_LOWER_BOUND` | 0 | 0.1 | 6 wet days | dry days removed by the read filter |
| OISST | `sst` (°C) | `UNBOUNDED` | — | 0.01 | 20 days | see the sea-ice note |
| GHCN | TMAX, TMIN (°C) | `UNBOUNDED` | — | 0.1 | 20 days | |
| GHCN | PRCP (mm, wet days) | `STRICTLY_LOWER_BOUND` | 0 | 0.1 | 6 wet days | |
| GHCN | SNOW, SNWD (mm, > 0) | `STRICTLY_LOWER_BOUND` | 0 | 1 | 6 days | snow depth persists from day to day, so its daily values are far from independent |
| ISD | air temperature (°C, hourly) | `UNBOUNDED` | — | 0.1 | 480 hours (about ⅔ of a month) | |
| EPA | PM2.5 (µg/m³) | `STRICTLY_LOWER_BOUND` | 0 | the finest step in the data (checked at implementation, about 0.1) | 100 hours | values ≤ 0 were dropped |
| EPA | ozone (ppb) | `STRICTLY_LOWER_BOUND` | 0 | 1 | 100 hours | |

- **Why nothing is `BOUNDED` or upper-bounded:** none of these variables has a natural upper limit. Relative humidity, which would have one, isn't in the stores. Temperatures are fit unbounded; absolute zero is far from any data.
- **Sea ice (OISST):** under sea ice, OISST sets SST to about −1.8 °C, the freezing point of seawater. Polar cells have long runs of that one value, a point mass that no continuous distribution fits.
  - **Fit:** `sst` stays `UNBOUNDED`, and the distinct-value rule below skips the degenerate months.
  - **Report:** the share of values at the ice floor, per year. The floor is checked against the store's minimum at implementation.
- **Values on the bound:** the bound sends a value on it to −∞, so precipitation's and snow's zeros can't be fit. The read filters remove them. The report gives each variable's share of filtered values (dry days, snow-free days) as "mass on the bound", as the issue proposes.
- **Ties, and dequantization:** every variable is stored at a fixed resolution δ, so a month of 30 values at 0.01 °C or 0.1 mm has many ties.
  - **The problem:** ties make the 105 quantiles repeat, and with precomputed quantiles, metalog-jax requires x to be strictly ascending.
  - **The fix:** before the quantiles, each value gets deterministic uniform dequantization noise in (−δ/2, +δ/2), seeded per group. This is the standard way to treat rounded data as continuous. Because δ/2 is below the smallest positive value, a lower-bounded variable stays strictly above 0. Implementation first checks how `fit_grid` reacts to ties, and the report states that dequantization was applied.
- **Too little data for the terms:** a group with few distinct values can't support 12 terms. Its interpolated quantiles would be fitted exactly, which means nothing.
  - **The rule:** a term count is eligible only when the group has at least 2 × `num_terms` distinct values. Ineligible counts are masked out in `find_best_config`, alongside `feasible`.
  - **Skipped groups:** a group with fewer distinct values than the smallest eligible count needs (6, for 3 terms) is skipped and counted.
- **Skip reasons in the results and report:** too few values, too few distinct values, and the sea-ice floor (a subset of too few distinct values, counted for OISST).

## How a run works

`scripts/run_runpod.sh --dataset epa --pods 2 [--gpus H200,H100,A100] [--wait 60] --run`. Without `--run`, it's a dry run that prints the units, the estimated wall time and the cost.

1. **Units:** each variable's locations are cut into units of about 5 minutes of work.
   - **Dense stores:** a unit is whole zarr chunks.
   - **EPA:** units are balanced by value count.
   - **Assignment:** pod *k* of *N* takes units *k*, *k* + *N*, *k* + 2*N*, … The interleave spreads the slow and fast parts of the location range across pods.
2. **Each unit, on its pod:**
   - **Reading:** a prefetch thread reads the next unit's batches with `iter_groups`. Groups are padded to a fixed batch size B, so the shapes stay fixed.
   - **Preparing (JAX):**
     - **Masking:** groups below the minimum count, or with too few distinct values, are masked, and replaced by a valid dummy row so that NaN never reaches the fitter.
     - **Quantiles:** values are dequantized, then become 105 `DEFAULT_Y` quantiles with `jnp.nanquantile`.
     - **Eligibility:** each group's distinct-value count sets which term counts are eligible.
   - **Fitting:** one call: `fit_grid(x, broadcast(DEFAULT_Y), params(Feasible), num_terms=[3, 5, 7, 9, 12])`.
     - **What it does:** this is the library's OLS-first, Feasible-fallback grid. At each term count, it keeps each feasible OLS fit and runs the exchange method only on the infeasible ones. `iterations == 0` marks a kept OLS fit.
     - **The result:** each group keeps its lowest-KS fit among the term counts it has enough distinct values for. Every fit is feasible. Its `method` is "OLS" or "fallback", from `iterations`.
     - **Note:** per-group selection is a masked `argmin`, because `find_best_config` picks one configuration across the whole array.
   - **Writing:** the batch is encoded in numpy and appended to the unit's SST with `SstFileWriter`. Its keys are already sorted.
   - **Finishing:** the SST is copied to `/fits/<run>/sst/<unit>.sst` (a temporary name, then a rename). Then `done/<unit>.json` is written with the unit's aggregates and the GPU type.
3. **Resuming:** rerunning with the same run ID, with any number of pods, does only the units without a done marker. A lost pod costs only a rerun of its units.
4. **The merge:** `launch merge <run>`, on a cheap CPU pod that mounts the fits volume at `/fits` and the global volume at `/data`. It needs `/data` for the report bundle.
   - **What it does:** it ingests every SST into `/fits/<dataset>.rocksdb` with one `ingest_external_file` call. The ranges don't overlap, so this takes minutes.
   - **Then:** it writes the metadata and builds `results.jsonl` from the done files. It serves both through `benchmarks/gpu/serve.py`, so the launcher can download them.
5. **Status:** `launch status <run>` counts the done markers and prints an ETA.

**Shared across pods:** JAX's compile cache is on `/fits/jax-cache`, so later pods reuse its compilations.

Time and cost estimates are in the next section.

## Cost: 1 GPU vs 8 GPUs

**Prices:** Runpod's live catalog on 2026-11-29, Secure Cloud. Network volumes work only there, so Community prices don't apply.

| GPU | $/h | Available now | OLS µs/fit (10 terms) | Feasible µs/fit | µs per group* | $ per 1M groups |
|---|---|---|---|---|---|---|
| H200 SXM | 5.29 | HIGH | 2.67 | 15.5 | 14.9 | 0.022 |
| H100 SXM | 4.39 | HIGH | 3.09 | 20.1 | 17.5 | 0.021 |
| A100 SXM 80GB | 2.19 | MEDIUM | 6.08 | 35.0 | 33.9 | 0.021 |

\* Per group: 5 term counts, counted conservatively as 5 × the 10-term OLS cost, plus the exchange method for an assumed 10% of fits. The Feasible grid can run the exchange method at every term count, so the real cost may be higher. EPA measures it, and TASKS T5.6 has the cheaper variant if it's needed. The fit times are from the committed GPU results.

**What the table shows:**
- **Cost per fit:** it's essentially the same on every GPU type. So the choice is about availability and wall time, and a mix of GPUs costs the same.
- **More pods:** they cut wall time almost linearly, and add only a fixed overhead per pod: about 5 minutes to pull the image and compile, or about $0.44 on an H200.

**Per dataset, on H200s.** Each range runs from the ideal case (the fit kernels alone) to 2× (reading, preparing and writing not fully overlapped):

| Dataset | Groups | 1 GPU: wall | 1 GPU: cost | 8 GPUs: wall | 8 GPUs: cost |
|---|---|---|---|---|---|
| EPA | 0.5M | ~5 min | ~$0.45 | ~5 min | ~$3.50 |
| ISD | 5M | 6–8 min | $0.55–0.70 | ~5–6 min | $3.60–3.80 |
| GHCN | 100M | 30–55 min | $2.60–4.80 | 8–11 min | $5.70–7.90 |
| OISST | 360M | 1.6–3.1 h | $8.30–16.20 | 16–27 min | $11.40–19.30 |
| gridMET | 800M | 3.4–6.7 h | $17.90–35.50 | 30–55 min | $21.00–38.50 |
| **All five** | ~1.27B | **5.4–10.6 h** | **$30–58** | **~1–1.8 h** | **$45–73** |

**Other costs:**
- **The fits volume:** a network volume at $0.07/GB/month, billed hourly. 60 GB costs about $4.20/month, so delete it, or shrink to what's kept, when done.
- **The merge pod:** a CPU pod for a few minutes, under $0.10.
- **Container disk:** $0.10/GB/month while running, which is negligible.
- **Data transfer:** no ingress or egress fees.

**Recommendation:**
- **EPA and ISD:** 1 pod each (EPA's proof run uses 2, only to test the shard path).
- **GHCN:** 2–4 pods.
- **OISST and gridMET:** 8 pods each. That's about $15 more than single pods across all five, and it saves 4–9 hours of wall time.

**Caveats:**
- **Re-estimating:** EPA's run measures the real µs per group and the fallback rate. The dry run re-estimates every later dataset from those numbers.
- **Availability:** 8 pods of one type in the volume's data center may not be free at once. `--gpus H200,H100,A100` takes any mix, at about the same cost per fit.

## The report: `benchmarks/real_world/REPORT.md`

The report is comprehensive and tracked. It's regenerated after each dataset's merge, so it grows one dataset at a time, and it follows the repo's rules: no issue numbers, usernames or home paths.

**How it's made, in two halves, like the GPU benchmark's charts:**
1. **On the merge pod,** which mounts the global volume at `/data` and the fits volume at `/fits`, `report/collect.py` writes `report/<dataset>.json`. The merge pod's server serves it with `results.jsonl`. It holds:
   - **The store's description:**
     - from its attributes: the source, citation, license, provenance and inputs digest
     - from its arrays: each variable's units, filter, shape, chunks and bytes
     - the span of months, and the number of locations
   - **A data preview:** the first 10 groups of each variable, exactly as `iter_groups` loads them from the zarr: the location's coordinates and station IDs, the month as YYYY-MM, the count, and the first 12 values.
   - **Coverage:** the groups per year with at least the minimum count, and percentiles of group size.
   - **A sample group per dataset:**
     - **The location:** fixed in `plan.json` under `report.sample`, as a variable, coordinates and month. Land datasets use the location nearest Los Angeles (34.05, −118.24) in July 2024 (2023 for ISD, whose data ends in 2024); OISST uses the nearest ocean cell to (33.5, −119.5), off the California coast.
     - **If that month is short:** if it has fewer values than the minimum, the location's latest month that has enough is used, and the report says so.
     - **What's kept:** every raw value of that group; its decoded fit, read from RocksDB through `fitsdb.parse`; the fitted and empirical quantiles at 1, 5, 10, 25, 50, 75, 90, 95 and 99%; and the fitted CDF and PDF on a 200-point grid.
   - **A sample series:** the same location's fit for every month, from one `variable + location` prefix scan: its 10th, 50th and 90th percentiles, the term count, the method and the KS.
2. **On the laptop,** `scripts/report.sh <run>` downloads the bundle and results with the launcher. It then runs `uv run --with matplotlib python -m benchmarks.real_world.report.render`, which writes `REPORT.md` and its charts to `benchmarks/real_world/report/`. The charts are SVG and PNG, in light and dark, with the theming of `benchmarks/report/charts.py`.

**`REPORT.md`'s sections:**
1. **Summary:**
   - **Totals:** datasets done, groups fitted, total wall time and cost, the GPUs used, the overall fallback rate, and groups per second.
   - **One table for every dataset:** groups, skipped, fallback rate, fallback wins, the median term count, KS p50 and p95, groups per second, wall time, pods and cost.
2. **Setup and reproducibility:**
   - **Digests:** the image digest, the plan's SHA-256, and each store's inputs digest.
   - **The run:** the GPU type per pod, the pod count, the dates, and the exact commands to rerun.
   - **Cost:** from the launcher's Runpod charges, and the network volume's storage.
3. **Per dataset,** in run order:
   1. **Data:** where the data comes from and its license; variables, units and filters; shape, months, locations and size; a coverage chart (usable groups per year); and percentiles of group size.
   2. **Data preview:** the table of the first groups, as loaded from the zarr.
   3. **Sample group:**
      - **Where and when:** the location, its coordinates and station IDs, and the month.
      - **The raw values:** every value for daily data. For ISD's hourly data, the first 48 values and a summary.
      - **The fit:** the method (OLS or fallback), term count, coefficients, bounds, KS, the KS at each term count, and the term counts whose OLS fit was feasible.
      - **Quantiles:** a table of the fitted against the empirical quantiles.
      - **Charts:** the empirical CDF against the fitted CDF, and a histogram against the fitted PDF.
   4. **Sample series (drift):** a chart of that location's fitted 10th, 50th and 90th percentiles by month, over the whole record. Under it, a table of the same month in every year: each July's median and IQR.
   5. **Fit results:**
      - **Fitting:** groups fitted and skipped (by reason), the fallback rate, the share with no feasible OLS fit, and how often the fallback won.
      - **Quality:** each variable's boundedness and bound; mass on the bound (the filtered share); the sea-ice share (OISST); skip reasons; the distribution of chosen term counts; OLS feasibility per term count; KS percentiles; and Feasible iteration percentiles.
      - **Performance:** time per step (read, prepare, OLS, fallback, write), groups per second per GPU type, peak GPU memory, wall time, and cost.
4. **Comparison across datasets:** fallback rates and KS by variable type (temperature, precipitation and snow, sea-surface temperature, air quality), and throughput by GPU.
5. **Caveats and next steps:**
   - **What the metrics can't show:** KS is measured on each group's own quantiles; held-out scoring is a follow-up.
   - **Known quirks:** quantized values and short groups.
   - **Estimates vs actuals:** the estimated and actual cost and time for each dataset.
   - **What's next:** the follow-ups.

## The fits database (`fitsdb/`)

- **Where it lives:** `rocksdict`, pinned, in the `real-world` uv group. One database per dataset, at `/fits/<dataset>.rocksdb`, on a new STANDARD network volume: 10 GB for EPA, grown to about 60 GB before OISST.
- **Keys:** 7 bytes, big-endian, so byte order is time order:

  | Field | Type | Meaning |
  |---|---|---|
  | `variable` | u8 | The variable's code (the table is in the metadata) |
  | `location` | u32 | The row in the store's location table |
  | `month` | u16 | `(year − first_year) × 12 + (month − 1)` |

  A `variable + location` prefix gives one location's months in time order.
- **Values:** little-endian, about 90 to 170 bytes:
  - `num_terms`, `method` (OLS or the fallback), `boundedness`, `feasible`, and the bounds `lower` and `upper` (f64)
  - only the fit's own coefficients (f64)
  - `ks` (f32) and `n` (u32)
  - the KS at each term count (f16[5]), and a bitmask (u8) of the term counts whose OLS fit was feasible
- **Metadata,** under `meta|…` keys, which sort after every fit:
  - the value layout
  - the variable codes and `first_year`
  - every location's latitude and longitude (packed f64)
  - the station IDs per location
  - the plan's and the store's digests, and the image digest
- **Plaintext queries:** `fitsdb.parse(db, "ozone 34.05,-118.24 2020-01..2024-12")`, or `station:<id>` in place of the coordinates, with the month range optional.
  - **The nearest location:** found by haversine distance in numpy, over the coordinates stored in the metadata. The result includes the matched location's coordinates and its distance.
  - **The other helpers:** `describe(db, key)` turns a key back into text. `iter_location(...)` yields rebuilt metalogs, ready for `ppf` and `cdf`.
  - **The CLI:** `python -m benchmarks.real_world.fitsdb <db> "<query>"` prints the matches as JSON.

## Files

```
benchmarks/real_world/
  __main__.py            pod entrypoint (a unit worker, or merge)
  README.md              also added to the map in benchmarks/README.md
  Dockerfile             FROM gpu-bench@sha256:… ; copy the updated pyproject.toml and uv.lock;
                         uv sync --frozen --no-dev --extra gpu --group real-world --no-editable; USER 1000
  plan.json              per variable: boundedness, lower bound, resolution δ, minimum count; term counts, B, seed; report.sample per dataset
  scripts/               build_image.sh, run_docker.sh, run_runpod.sh, report.sh (modeled on benchmarks/gpu)
  data/    reader.py     open_store, iter_groups (a tracked copy of the needed parts of real_world_data/reader.py)
           sample.py     synthetic dense and ragged stores, for tests and Docker
  fit/     prepare.py    masks, dummy rows, quantiles
           fallback.py   the Feasible grid (OLS first, Feasible fallback), per-group selection, bisecting failed certifications
  fitsdb/  schema.py     keys, values, encode and decode
           query.py      parse, describe, iter_location
           __main__.py   the CLI
  run/     units.py      the unit plan, the shard assignment, done markers
           worker.py     the pod loop: prefetch, fit, SST, done
           merge.py      ingest, metadata, results.jsonl
  report/  collect.py    on the merge pod: store description, preview, coverage, sample group and series, as JSON
           render.py     on the laptop: REPORT.md and its light and dark SVG and PNG charts in report/
  REPORT.md              the generated report (tracked)
  launch/  __main__.py   run (--pods), status, merge, volume create;
                         reuses RunpodClient, Launcher and check_image from benchmarks/gpu/launch.py
```

**Outside the package:**
- **`pyproject.toml` and `uv.lock`:** the new `real-world` group: `zarr==3.4.2`, `numcodecs==0.17.1` and `rocksdict`.
- **The image workflow:** `.github/workflows/real-world-bench-image.yml`, modeled on `gpu-bench-image.yml`.
- **Tests:** `tests/real_world/`. They skip when zarr or rocksdict isn't installed, so `make ci` passes without the group.

## Verification

1. **The issue:** `gh issue view 60` matches the edited body.
2. **Unit tests** (`uv run --group real-world pytest tests/real_world`):
   - **The reader:** its dense and ragged paths.
   - **Padding:** masking and padding never pass NaN to the fitter.
   - **Inputs:** dequantization is deterministic, stays within ±δ/2, keeps lower-bounded values above 0, and makes the quantiles strictly ascending. Term eligibility follows the distinct-value rule, and every skip reason is counted.
   - **The fallback:** every chosen fit is feasible, `method` matches `iterations`, and a failed certification is isolated by bisection.
   - **The schema:** values round-trip, and keys sort a location's months in time order.
   - **Queries:** `parse` handles coordinates, station IDs and month ranges, and `describe` round-trips its keys.
   - **Rebuilt fits:** a rebuilt metalog's `ppf` matches the original's.
   - **Sharding:** two local workers merged give the same database as one worker, and a rerun skips the done units.
   - **The report:** on the sample stores, `collect` and then `render` produce every section. The preview matches the stores' values, the sample group's raw values are that group's exactly, the sample series is in time order, and the short-month fallback is reported. A grep of `REPORT.md` finds no issue numbers or home paths.
3. **Local:**
   - **CI:** `make ci` passes.
   - **Docker:** `scripts/run_docker.sh` on sample stores, with 2 workers and the merge, using `JAX_PLATFORMS=cpu`, produces the database and `results.jsonl`.
4. **Runpod:**
   - **The volume first:** two cheap CPU pods mount the new network volume at once, and each sees the other's renamed files. If they don't, runs use `--pods 1`.
   - **EPA:** `--dataset epa --pods 2 --run`, then `merge`, then `scripts/report.sh <run>`. Every group is fitted or counted as skipped, a CLI query returns one location's months in order, `REPORT.md` has EPA's full section, and `cleanup` shows no pods left.
   - **The next datasets,** each when you say so.
5. **Hygiene:** `git status` shows only the intended files. A grep finds no issue numbers, usernames, home paths or tokens.
