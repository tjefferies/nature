## Summary

The benchmarks in `benchmarks/gpu/` and `benchmarks/cpu/` fit synthetic data: 200 samples from one of five textbook families. That measures speed, but not how metalogs fit real data, which is skewed, bounded, quantized and seasonal, across millions of independent distributions.

This PR adds `benchmarks/real_world/`. It fits a metalog to every location-month of five real datasets, one dataset at a time, on one or more Runpod GPU pods. The fits go into a RocksDB database per dataset, for drift analysis, and a generated `REPORT.md` describes the data and the fits. The data itself stays out of the repository: separate tooling downloaded it, checksummed every file and converted it to zarr v3 stores on a Runpod volume.

| Dataset | Variables | Location-months (about) |
|---|---|---|
| EPA AQS, hourly, 1980–2025 | ozone, PM2.5 | 0.6 million |
| NOAA OISST v2.1, daily, 1982–2025 | sea-surface temperature | 365 million |
| ISD-Lite, hourly, 2000–2024 | air temperature | 2.5 million |
| GHCN-Daily, 1750–2025 | TMAX, TMIN, PRCP, SNOW, SNWD | 90 million |
| gridMET, daily, 1979–2025 | tmmx, tmmn, pr | 820 million |

**1. Fitting: `fit/`**

- **One library call:** `fit_grid` with `MetalogFitMethod.Feasible` and `num_terms=[3, 5, 7, 9, 12]`. At each term count, it fits by OLS first, keeps every feasible OLS fit, and runs the exchange method only on the rest. So every fit is a valid distribution, and `iterations > 0` marks the fits that needed the fallback. The benchmark records which one each group's chosen fit came from.
- **Choosing per group:** each group keeps its lowest-KS fit among the term counts it's eligible for, with a masked `argmin`. `find_best_config` picks one configuration across a whole array, so it can't choose per group.
- **Preparing a batch,** jitted, on the device (`fit/prepare.py`):
  - **Counts:** each group's values and distinct values, and its values at a floor (OISST's −1.8 °C under sea ice).
  - **Skips:** a group needs the variable's minimum count of values and at least 6 distinct values. Otherwise it's skipped, with the reason counted.
  - **Eligible term counts:** a term count needs 2 distinct values per term.
  - **Dequantization:** values are stored at a fixed step (0.1 °C, 0.01 °C, 1 ppb), so a month of 30 values has many ties, and ties repeat the quantiles. In a test, a heavily tied group scored a KS of 0.35. Each value gets deterministic uniform noise within ±½ step, keyed by the group, and clamped to stay strictly inside the bound.
  - **Quantiles:** each group's values become its quantiles at the 105 `DEFAULT_Y` levels, with `jnp.nanquantile`.
  - **No NaN reaches the fitter:** skipped and filler rows get a fixed valid row, and are dropped afterwards.
- **Fixed shapes, so each compiles once:**
  - **Dense batches:** exactly `batch_groups` rows.
  - **Ragged (EPA) batches:** groups are bucketed by size into power-of-two widths, with `value_budget // width` rows.
  - **Empty location-months** (a station's months outside its record) are left out before batching. GHCN's arrays are about 96% empty, so this cuts its fitting about 25 times.
- **Uncertified fits:** if the solver can't certify a fit, the grid raises for the whole batch. The failing groups are then found by bisection, at the batch's shape, and recorded as skipped.
- **Boundedness, per variable** (`plan.json`):
  - **Lower bound 0:** wet-day precipitation, snow, PM2.5 and ozone. The stores' read filters, and EPA's drop of values ≤ 0, keep these strictly positive.
  - **Unbounded:** every temperature.
  - **The rest:** none of these variables has an upper bound.

**2. A run: `run/`**

- **Units:** a dataset is cut into work units of about 5 minutes each: one variable and a range of locations, in whole zarr chunks. Pod *k* of *N* takes units *k*, *k* + *N*, and so on.
- **The worker:**
  1. **Reading:** a prefetch thread reads each unit's batches.
  2. **Fitting:** each batch is prepared and fit on the device.
  3. **Writing:** each batch's fits are sorted and appended to the unit's SST file on local disk.
  4. **Finishing:** the SST is copied to the fits network volume by a temporary name and a rename, and only then is the unit's done marker written.
  - **Resuming:** a rerun with the same run ID, and any number of pods, does only the units that aren't done.
  - **The deadline:** a pod stops between units when its deadline is near.
  - **The restart guard:** after 3 starts, a pod reports and waits instead of looping.
- **Aggregates:** fixed-bin histograms and counts that add across units: KS, term counts, the fallback rate per term count, skip reasons, group sizes, mass on the bound, and usable groups per year. So totals don't depend on how the work was split; a test checks that one pod and two pods give identical results.
- **The merge:** one CPU pod ingests every SST in a single `ingest_external_file` call. Units cover disjoint key ranges, so nothing is rewritten. It then:
  - writes the metadata, and checks the fit count against the aggregates
  - writes `results.jsonl`
  - gathers the report bundle

**3. The fits database: `fitsdb/`**

- **Keys:** 7 bytes, `variable u8 | location u32 | month u16`, big-endian. A `variable + location` prefix returns that location's months in time order: a drift series.
- **Values:** a 39-byte header, followed by only the fit's own coefficients, 63 to 135 bytes in all. The header holds:
  - the method, term count, boundedness and bounds
  - the KS and the value count
  - the KS at every term count, and which term counts' OLS fits were kept
- **Metadata:** `meta|` keys make each database self-describing: the layout, the variable codes, every location's coordinates, station IDs, and the digests of the plan, the inputs and the image.
- **Plaintext queries:** `python -m benchmarks.real_world.fitsdb DB "ozone 34.05,-118.24 2020-01..2024-12"`, or `station:<id>` in place of the coordinates.
  - **Locations:** coordinates resolve to the nearest location by great-circle distance, across the date line too.
  - **Helpers:** `describe` turns a key back into text. `iter_location` yields each month's fit rebuilt as a `Metalog`.

**4. Launching and the image: `launch/`, `Dockerfile`, `scripts/`**

- **The launcher,** `python -m benchmarks.real_world.launch`. Every command is a dry run without `--run`:
  - **`volume create|show|grow`:** the fits network volume, in the data center where the wanted GPUs are most available.
  - **`run --dataset DS --pods N`:** prints live-price estimates per GPU type, then creates the pods. If a GPU type has no capacity, it tries the next one in `--gpus` and waits up to `--wait`.
  - **`status`:** reads each pod's `status.json` through Runpod's proxy, falling back to the last one seen. It can terminate finished workers.
  - **`merge`, `fetch` and `cleanup`:** the merge pod; downloading the merge's results, with the run's charges, into `results/<run>/`; and ending this benchmark's pods.
  - **What it reuses:** `RunpodClient`, `check_image`, `fetch` and `proxy_url` from `benchmarks/gpu/launch.py`, which is unchanged.
  - **Secrets:** no volume IDs are committed. The transformed volume comes from `--data-volume` or `REAL_WORLD_DATA_VOLUME`. Tokens and the API key are never printed or saved in `launcher.json`.
- **The image:** `FROM` the last GPU run's `gpu-bench` image, pinned by digest. On top of it, `uv sync --frozen --no-dev --extra gpu --group real-world --no-editable`, then this benchmark.
  - **The workflow:** `real-world-bench-image.yml` mirrors `gpu-bench-image.yml` line for line: it builds, pushes `ghcr.io/<owner>/<repo>/real-world-bench`, and attests its provenance.
- **Scripts:**
  - **`build_image.sh`:** dispatches the workflow and prints the digest.
  - **`run_runpod.sh`:** wraps the launcher.
  - **`report.sh`:** renders the report.
  - **`run_docker.sh`:** runs the image on the sample stores, for machines with the room to.

**5. The report: `report/`**

- **Collecting, on the merge pod:** `collect.py` writes `report-<dataset>.json`. It holds:
  - the store's provenance and variables
  - a preview of each variable's first 10 groups, as the reader loads them
  - coverage and data facts, from the aggregates
  - a sample group, near Los Angeles in July 2024 (for OISST, off the California coast): every raw value, the decoded fit, fitted against empirical quantiles, and the fitted CDF and PDF
  - the same location's fit in every month
- **Rendering, on the laptop:** `render.py` writes `REPORT.md`, with sections for:
  - the summary, setup and reproducibility
  - each dataset: data, preview, sample group, sample series and fit results
  - the comparison across datasets
  - caveats, including estimated against actual cost and time
- **Charts:** coverage, the sample's CDF and PDF, and its drift, in light and dark SVG and PNG, in the theme of `benchmarks/report/charts.py`. The same bundles give byte-identical output.

**6. Repository changes outside the new folder**

- **`pyproject.toml` and `uv.lock`:** a `real-world` dependency group, with `zarr==3.4.2`, `numcodecs==0.17.1` and `rocksdict==0.3.29`, each marked `python_version >= '3.12'`. The lock adds only those and their dependencies, donfig and google-crc32c, and changes no other resolved version.
- **`Makefile`:** `make test-real-world` runs `tests/real_world/` with the group and matplotlib. `tests/real_world/conftest.py` skips those tests where the group isn't installed, as in `make lowest-deps` on Python 3.11.
- **`benchmarks/README.md`:** the new folder and its scripts, in the map.

**Known limitations**

- **Nothing has run on Runpod yet,** and the image hasn't been built. The first GitHub build checks the Dockerfile, and the EPA run checks the rest end to end.
- **Choosing by in-sample KS favors more terms.** On synthetic normal data with 31 values per group, 79% of the chosen fits were 12-term fits that needed the fallback. KS is measured against the same 105 quantiles the fit used; held-out scoring is the planned next step.
- **The Feasible grid can run the exchange method at every term count,** so a group may cost up to about 5 Feasible fits. The cost estimates assume 5 OLS fits plus the exchange method for 10% of fits. EPA measures the real cost. If it's too high, the cheaper variant is to run the OLS grid first, then the Feasible grid only at each group's best term count.
- **A library bug, worked around here:** `fit_grid` with Feasible, a batched `x` and a 1-D `y` raises `IndexError`, because `_fit_feasible` indexes `y[0]`. The benchmark broadcasts `y` to `x`'s shape. The fix belongs in the library, in its own PR.
- **Ragged units are balanced by group count, not value count,** because fitting cost follows groups.
- **The issue's minimum counts:** it says 5 wet days, but a 3-term fit needs 6 distinct values, so the plan uses 6.

Part of #60: the first version, fitting at scale. Held-out scoring, Lasso, SPT and the scipy baselines follow.

## Type of change

- [ ] Bug fix
- [ ] Regression fix (worked in an earlier release; name the version: )
- [x] New feature: the real-world benchmark
- [ ] Breaking change (public API, accepted input types, defaults, or saved JSON format)
- [ ] Numerical change (same inputs now give different outputs)
- [ ] Performance
- [ ] Documentation only
- [x] Refactor, tests, CI, or dependencies (no user-facing change): a new dependency group, a test target and an image workflow; `metalog_jax/` is unchanged

## Test plan

Environment: macOS 26.3 on an Apple M3, Python 3.13.7, jax and jaxlib 0.11.2, CPU.

- [x] New tests cover the change: `tests/real_world/`, 71 tests on synthetic dense and ragged stores built by `data/sample.py`
  - **The reader:** values unpack exactly; fill and read filters; months in order; every ragged group read once within the value budget.
  - **Preparing:** skip reasons and counts; distinct counts match numpy's; dequantized quantiles are finite, strictly ascending, deterministic, within ±½ step, and inside the bound; only the expected shapes compile.
  - **Fitting:** each chosen fit is the best eligible one; its method matches its iterations; rebuilt fits are increasing; bisection finds exactly the uncertified rows, at one shape.
  - **The database:** keys sort in time order; values and metadata round-trip; every query form, and its errors, including across the date line; a rebuilt fit's `ppf` matches normal(10, 2) within 0.02; the CLI.
  - **Runs:** units cover every location once; the aggregates add; one pod and two pods give byte-identical databases and identical aggregates; a rerun does nothing, and deleting one done marker redoes only that unit; the merge refuses an incomplete run; the deadline and the restart guard.
  - **The launcher,** against a fake Runpod client: data-center choice, pod bodies, the merge pod, estimates, the GPU-type fallback, status, `fetch` (no tokens saved) and `cleanup`.
  - **The report:** the preview equals the store's groups; the sample's values are exactly its group's; the series is in order; a month with no fit falls back, with a note; every section and chart is there; rendering is byte-identical twice; no issue numbers or home paths.
- [x] `make test-real-world`: 71 passed.
- [x] `make ci`: passed.
  - **Tests:** 1,505 passed, 1 skipped.
  - **Lowest dependencies on Python 3.11:** 1,434 passed, 1 skipped, with the real-world tests skipped.
  - **The other checks:** format, lint, ty, interrogate, pydoclint, zizmor (including the new workflow), xenon, license check, build, docs and notebooks.
- [x] Checked by hand:
  - a `rocksdict` spike: SSTs written, ingested in one call, then read back in order by prefix
  - a `fit_grid` spike on tied, constant and bimodal groups
  - an end-to-end run of both sample datasets, with two workers, the merge and the report
  - `run_runpod.sh cleanup` against the real Runpod API, read-only
- **Not run here:** the image, locally. The base image is several GB of CUDA libraries, so it's built on GitHub, and `run_docker.sh` is checked only for syntax.

## JAX compatibility (if applicable)

- [x] `prepare` is jitted with static settings, and its batch shapes are fixed. A test counts compilations: one for dense batches, plus one per ragged width bucket.
- [x] No Python control flow on traced values in `prepare` or `_select`. `fit_grid` is called eagerly, as the library intends for Feasible grids.

## Compatibility and release note

**Breaking change?** No. `metalog_jax/` is unchanged, and the new dependency group is opt-in.

```release-note
NONE
```

## Documentation

- [x] Every module, class and function in `benchmarks/real_world/` has a Google-style docstring.
- [x] `benchmarks/real_world/README.md` covers what a run does, the data, the inputs, the database and its queries, the scripts, the costs and the tests. `benchmarks/README.md` maps the new folder.
- [x] `make docs` builds (in `make ci`); the library's docs are unchanged.

## Dependencies and licensing (if applicable)

- [x] New dependencies are justified above, `uv.lock` is updated, and `make license-check` passes. The licenses are zarr, numcodecs, rocksdict and donfig, MIT; google-crc32c, Apache-2.0. They're in an opt-in group, not the library's dependencies.
- [x] No third-party code is adapted.

## AI assistance

Claude Code wrote the code, tests and docs, from a plan the author directed and revised. The author chose these:

- the scope: fitting at scale, one dataset at a time, with no train/test split
- the library's OLS-first, Feasible-fallback grid
- RocksDB, with a compact key and a plaintext query helper
- N pods sharing units
- the report's contents
- the per-variable boundedness
- building the image on GitHub only

## Notes for reviewers

- **Where to start:**
  - `plan.json`: the per-variable settings.
  - `fit/prepare.py` and `fit/fallback.py`: the numerics.
  - `run/worker.py` and `run/merge.py`: a run.
  - `fitsdb/schema.py`: the on-disk format.
- **Worth a decision before the large runs:** whether choosing by in-sample KS is good enough for the first results, given that it favors 12 terms; and whether to switch to the cheaper fallback variant if EPA shows the Feasible grid's cost per group is high.
- **Next, each with the author's go-ahead:**
  1. Build the image on GitHub: `benchmarks/real_world/scripts/build_image.sh --ref feat/real-world-benchmark`.
  2. Create the fits volume.
  3. Run EPA on 2 pods, merge it, and render the first `REPORT.md`.
  4. Re-estimate costs from EPA, then run OISST, ISD, GHCN and gridMET one at a time.
- **Separate follow-ups:** the library fix for Feasible grids with a 1-D `y`, and correcting the issue's minimum counts.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
