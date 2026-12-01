# Tasks: real-world benchmark

This breaks [PLAN.md](PLAN.md) into atomic tasks. Each task links to the part of the plan it implements.

- **Status:** `[ ]` todo, `[x]` done.
- **IDs:** `T<phase>.<n>`. "After" names the tasks that must finish first.
- **⚠ Go-ahead:** the task creates pods or volumes, spends money, pushes, or publishes, so it waits for your explicit OK.
- **Repo rules for every task:**
  - no issue numbers in code, docs or `REPORT.md`
  - no usernames, home paths or tokens in tracked files
  - no commits or pushes unless asked, and no Co-Authored-By trailer
  - match the surrounding code's style
  - tuning constants go in documented Enums or the plan file, never as magic numbers
  - `make ci` passes after each multi-file change

---

## Phase 0: checks before building

These answer questions that would otherwise change the code later.

- [x] **T0.1: Find the base image digest.** ([Files](PLAN.md#files): the `Dockerfile` line)
  - **Do:** read the `image` field from the newest committed GPU run's `manifest.json` (`benchmarks/gpu/results/*/h200-sxm/manifest.json`). It should be `ghcr.io/tjefferies/metalog_jax/gpu-bench@sha256:…`.
  - **Done when:** the digest is noted for T10.1, and `docker manifest inspect` (or `check_image` in `benchmarks/gpu/launch.py`) confirms it can be pulled.

- [x] **T0.2: Pin `rocksdict`, and test the APIs the plan uses.** ([The fits database](PLAN.md#the-fits-database-fitsdb), [Simplifications](PLAN.md#simplifications-from-the-review))
  - **Do:** choose a release at least two weeks old with Linux x86_64 cp313 wheels. In a scratchpad spike, check:
    - `SstFileWriter`: open, put sorted keys, finish
    - `Rdict.ingest_external_file` with several non-overlapping SSTs in one call
    - opening read-only
    - prefix iteration with seek
    - zstd compression options
  - **Done when:** the version is recorded, and the spike writes 3 SSTs, ingests them, and reads every key back in order.
  - **If an API is missing:** stop, and raise it with you. The plan has no other write path.

- [x] **T0.3: Learn what `fit_grid` does with tied quantiles.** ([Boundedness and inputs](PLAN.md#boundedness-and-inputs-per-variable): ties and dequantization)
  - **Do:** call `fit_grid(x, DEFAULT_Y, params, num_terms=[3, 5, 7, 9, 12], on_infeasible="flag")` on a small batch where some rows have repeated quantiles, both jitted and not. Record whether it raises (through `assert_strictly_ascending`), returns NaN, or fits.
  - **Done when:** the result is written into T5.2's notes. Dequantization is applied either way, per the plan.

- [x] **T0.4: Map the fitting API.** ([How a run works](PLAN.md#how-a-run-works), step 2)
  - **Do:** read `metalog_jax/grid_search.py` (`fit_grid`, `find_best_config`), `metalog.py` (`GridResult`) and `base/core.py`, and confirm:
    - the shapes of `GridResult.ks_dist`, `.feasible`, `.iterations` and the coefficients for B groups × 5 term counts
    - whether `find_best_config` selects **per group** or across the whole grid. If it's across the grid, per-group selection needs its own masked `argmin` that matches its semantics.
    - how to run Feasible at a single term count (`MetalogFitMethod.Feasible` and `num_terms`)
    - how to rebuild a `Metalog` from stored coefficients, boundedness and bounds, so that `ppf`, `cdf` and `pdf` work
  - **Done when:** notes with the exact calls and shapes are in T5.3–T5.6 and T6.4.

- [x] **T0.5: Record each store's metadata from the local summaries.** ([Boundedness and inputs](PLAN.md#boundedness-and-inputs-per-variable), [Context](PLAN.md#context))
  - **Do:** from `~/.cache/metalog_jax/real_world/transforms/<run>/` (the transform summaries), list for each store:
    - its variables, shapes and chunks
    - each array's `scale_factor`, `add_offset`, `units`, `source_units`, `read_filter` and `unpack_dtype`
    - the `months` table's span
    - the columns of its location and station tables
  - **Resolution δ:** take each variable's δ from its `scale_factor`.
  - **Done when:** a table of the facts T4.1 needs is in T4.1's notes. Anything that needs the data itself is listed for T11.4: EPA PM2.5's finest step, and OISST's ice floor.

- [x] **T0.6: Collect the Runpod API fields.** ([How a run works](PLAN.md#how-a-run-works), [Files](PLAN.md#files): `launch/`)
  - **Do:** from the untracked `real_world_data/runpod.py` and `pods.py`, copy the knowledge (not the code):
    - the pod-body field for a global volume and for `networkVolumeId`
    - the network-volume create call
    - the CPU-flavor choice, including the data-center catalog fallback
    - the capacity-retry wording
  - **Done when:** the field names and endpoints are noted for T8.2–T8.5.

### Phase 0 findings

- **T0.1: the base image.**
  - **Digest:** `ghcr.io/tjefferies/metalog_jax/gpu-bench@sha256:122b7deff2caadba19424a7097d1b471adc1612f28383ba9f25f54acf375a902`, built from `b54cf0a`.
  - **Checks:** it can be pulled, and `metalog_jax/`, `pyproject.toml` and `uv.lock` haven't changed since that commit.
- **T0.2: `rocksdict==0.3.29`** (2025-12-01). It has cp313 manylinux x86_64 and macOS arm64 wheels. A spike confirmed:
  - `SstFileWriter`, then `ingest_external_file` with 3 SSTs in one call
  - a `meta|` key written afterwards, sorting last
  - read-only opening (`AccessType.read_only()`), and seek plus prefix iteration
  - **Watch out:** the database and the SSTs must both use `Options(raw_mode=True)`.
- **T0.3: ties.** `fit_grid` doesn't check that precomputed quantiles are strictly ascending, so ties don't raise. But a heavily tied group (31 values at 0.1 resolution, σ = 0.05) gets a KS of 0.35, and a constant group gets a meaningless KS of 0 under Feasible. Dequantization and the distinct-value skip both stay.
- **T0.4: the fitting API.**
  - **Shapes:** `fit_grid(x[B, 105], y[B, 105], params(Feasible), num_terms=[3, 5, 7, 9, 12])` returns `metalog.a[B, 5, 12]` (zero-padded), `ks_dist[B, 5]`, `feasible[B, 5]` (all True) and `iterations[B, 5]`, where 0 means the OLS fit was kept.
  - **Selection:** `find_best_config` picks one configuration across the whole array, not per group.
  - **Rebuilding a fit:** `Metalog(metalog_params=MetalogParameters(..., num_terms=k), a=a[:k])`.
  - **The bug:** a 1-D `y` with a batched `x` makes the Feasible grid raise `IndexError`, so `y` is broadcast.
- **T0.5: the stores** (from the local transform summaries):

  | Store | Variables | Shape | Chunks | δ (from `scale_factor`) | Read filter |
  |---|---|---|---|---|---|
  | EPA (ragged, per variable) | `ozone` (ppb): 495,376 groups, 3,174 locations, 3,425 monitors; `pm25` (µg/m³): 100,918 groups, 1,196 locations, 1,901 monitors | values f32; months 1980–2025 (552) | 1,048,576 values | ozone 1 (`not_whole` = 0); pm25 not stored, provisionally 0.1, checked on the volume in T11.4 | ≤ 0 dropped when written |
  | gridMET | `tmmx`, `tmmn` (°C), `pr` (mm) | 483,879 × 564 × 31 uint16 | 512 locations | 0.1 | `pr` > 0, with `pr_wet` |
  | OISST | `sst` (°C) | 691,150 × 528 × 31 int16, `unpack_dtype` float32 | 512 | 0.01 | — |
  | GHCN | TMAX, TMIN (°C), PRCP, SNOW, SNWD (mm) | 131,424 × 3,312 × 31 int16 (1750–2025) | 64 | 0.1; SNOW and SNWD 1 | PRCP, SNOW and SNWD > 0, with `*_wet` |
  | ISD | `air_temperature` (°C) | 20,794 × 300 × 744 int16 (2000–2024) | 32 | 0.1 | — |

  - **Tables:**
    - EPA has its location and monitor tables per variable: `ozone/location/…` and `ozone/monitors/{id,location,method,datum}`.
    - GHCN and ISD have `station/{id,name,location}`.
    - gridMET and OISST have `location/{row,col}`.
    - Every store has `months/{year,month}`, `coverage/<var>`, and a `provenance` attribute (source, citation, terms, inputs digest, `first_year`).
  - **Group counts, revised:** ISD's is about 1.5B values / ~600 per month ≈ 2.5M groups, below the plan's 5M. GHCN's is about 90M.
  - **Dequantization near the bound:** values just above 0, like PM2.5 at 0.05, can't take a full −δ/2. So the noise's lower limit is clamped to −min(δ/2, (v − lower)/2), which keeps every value strictly inside the bound.
- **T0.6: the Runpod API fields.**
  - **Mounts:** `"mounts": {"global": [{"volumeId", "path"}], "network": [{"volumeId", "path"}]}`, plus `dataCenterIds: [dc]` for a network volume.
  - **Compute:** `gpu: {"id", "count"}` or `cpu: {"id", "vcpuCount"}`.
  - **The rest of the body:** `cloud: "SECURE"`, `disk`, `ports: ["<port>/http"]`, `env`, `entrypoint` and `cmd`.
  - **Creating a volume:** `POST /network-volumes` with `{name, size, dataCenter, type: "STANDARD"}`. A 403 means the key lacks `volumes:write`.
  - **Already verified by earlier runs:**
    - The copy pod mounted a network volume and a global volume together.
    - Four transform pods mounted the same network volume at once.
  - **So:** T11.3 reduces to a quick rename-visibility check during the EPA run.

---

## Phase 1: update issue #60

- [x] **T1.1: Fetch the live issue body.** ([Step 1](PLAN.md#step-1-update-issue-60))
  - **Do:** `gh issue view 60 --json body -q .body > <scratchpad>/issue60.md`.
  - **Done when:** the file exists and is newer than `ISSUE_REAL_WORLD_BENCHMARK.md`, which lacks the raw-samples and term-order updates.

- [x] **T1.2: Edit the body.** ([Step 1](PLAN.md#step-1-update-issue-60), [Boundedness and inputs](PLAN.md#boundedness-and-inputs-per-variable))
  - **Do:**
    - **Datasets:** replace the tier table with the five datasets that were fetched and transformed. Note USGS (fetched, not transformed), BTS (excluded), and ERA5 and markets (later).
    - **Grouping:** location × month-year, for drift.
    - **Boundedness:** replace the generic table with the plan's per-variable one: dequantization, the sea-ice floor, the distinct-value rule and the minimum counts.
    - **Data handling:** zarr v3 on a Runpod volume, canonical units, the read filters, and EPA's ≤ 0 drop.
    - **First version:** an OLS grid with a Feasible fallback, fits in RocksDB, and `REPORT.md`. Held-out scoring, Lasso, SPT and the baselines are follow-ups.
    - **The GPU benchmark:** move it to "done".
  - **Done when:** the edited body reads cleanly, keeping the issue's existing style: bold lead-ins, tables, references.

- [x] **T1.3: ⚠ Publish the issue.** ([Step 1](PLAN.md#step-1-update-issue-60))
  - **Do:** show the diff, then `gh issue edit 60 --body-file <scratchpad>/issue60.md`.
  - **Done when:** `gh issue view 60 --json body -q .body | diff - <scratchpad>/issue60.md` is empty.
  - **After:** T1.2.

- [x] **T1.4: Update the draft file.** ([Step 1](PLAN.md#step-1-update-issue-60))
  - **Do:** copy the published body over `ISSUE_REAL_WORLD_BENCHMARK.md` (untracked).
  - **After:** T1.3.

---

## Phase 2: dependencies and skeleton

- [x] **T2.1: Add the `real-world` dependency group.** ([Files](PLAN.md#files): outside the package)
  - **Do:** in `pyproject.toml` `[dependency-groups]`, add `real-world = ["zarr==3.4.2", "numcodecs==0.17.1", "rocksdict==<T0.2>"]`, with a comment in the style of the other groups. Run `uv lock`, respecting the repo's uv settings (cooldown and exclude-newer, if set).
  - **Done when:** the `uv.lock` diff only adds the group's packages (zarr, numcodecs, rocksdict, donfig, google-crc32c and their dependencies), and the library's own resolved versions are unchanged.
  - **After:** T0.2.

- [x] **T2.2: Create the package skeleton.** ([Files](PLAN.md#files))
  - **Do:** create `benchmarks/real_world/__init__.py`, plus `data/`, `fit/`, `fitsdb/`, `run/`, `report/` and `launch/`, each with an `__init__.py` and a one-line module docstring. Add `tests/real_world/__init__.py` if `tests/` uses packages.
  - **Done when:** `python -c "import benchmarks.real_world"` works, and `make ci` passes.

- [x] **T2.3: Add the test fixtures.** ([Files](PLAN.md#files): tests)
  - **Do:** `tests/real_world/conftest.py` skips the whole directory unless zarr and rocksdict import (`pytest.importorskip`), and provides fixtures that build the sample stores (T3.3) in `tmp_path`.
  - **Done when:** `make ci` skips them, and `uv run --group real-world pytest tests/real_world` collects them.
  - **After:** T2.1, T2.2.

---

## Phase 3: `data/`, reading the stores

- [x] **T3.1: Port the dense reader.** ([Files](PLAN.md#files): `data/reader.py`)
  - **Do:** a tracked copy of the parts of `real_world_data/reader.py` this needs:
    - `open_store`, which refuses a store whose summary isn't complete
    - `variables`, `layout`, the month table and month span, `_filter`, and the location table
    - the dense `iter_series` and `iter_groups`, which unpack with `unpack_dtype`, turn fill into NaN, and apply `read_filter`
  - **Also:** accessors for the location coordinates, station IDs, `first_year`, and each variable's attributes. Read through zarr's thread pool (`zarr.config`), as the plan's simplifications require.
  - **Done when:** T3.4's dense tests pass.
  - **After:** T2.2.

- [x] **T3.2: Add the ragged reader as CSR slices.** ([How a run works](PLAN.md#how-a-run-works), step 1: EPA's units)
  - **Do:** for ragged stores, yield batches of whole groups as `(values_flat, offsets, location, month)`, cut by a **value budget**, not a group count, and filtered. Keep `iter_groups`, padded, for the report preview.
  - **Done when:** the sizes of a group's values match `offsets`, and every group appears exactly once across batches.
  - **After:** T3.1.

- [x] **T3.3: Write the synthetic stores.** ([Files](PLAN.md#files): `data/sample.py`)
  - **Do:** write a dense store and a ragged store with the real stores' layout and attributes: `scale_factor`, `add_offset`, `_FillValue`, `read_filter`, `units`, the months and location tables, station IDs, provenance, and a complete summary. Seed them deterministically, and record the true distributions in the attributes.
  - **The dense store:**
    - a variable drawn from a normal, at 0.1 resolution
    - a gamma variable with zeros and a `> 0` read filter
    - a constant "ice floor" group
    - short groups
    - all-fill groups
    - a location near the date line
  - **The ragged store:** two parameters with group sizes from 1 to above the largest width bucket, and one location with several monitors.
  - **Done when:** both stores open with `open_store`.
  - **After:** T3.1.

- [x] **T3.4: Test the reader.** ([Verification](PLAN.md#verification), item 2: the reader)
  - **Do:** `tests/real_world/test_reader.py` checks:
    - dense values equal the generator's truth after unpacking
    - fill becomes NaN, and the read filter removes zeros
    - months come out in time order
    - an incomplete store is refused
    - ragged CSR batches cover every group once
    - the value budget is respected
  - **After:** T3.1–T3.3, T2.3.

---

## Phase 4: the plan file

- [x] **T4.1: Write `plan.json`.** ([Boundedness and inputs](PLAN.md#boundedness-and-inputs-per-variable), [How a run works](PLAN.md#how-a-run-works))
  - **Do:** fill in the schema:
    - `datasets.<ds>.variables.<var>`: `boundedness`, `lower_bound`, `resolution` (δ) and `min_count`, from the plan's table, with the values from T0.5
    - `term_counts`: `[3, 5, 7, 9, 12]`
    - `batch_groups` (B), `fallback_min_pad`, `ragged_value_budget` and `ragged_width_buckets`
    - `unit_target_s` (about 300) and `seed`
    - `estimates.us_per_group` per GPU type, and `fallback_rate` (0.10), from the [Cost](PLAN.md#cost-1-gpu-vs-8-gpus) section
    - `report.sample.<ds>`: a variable, `lat`, `lon` and `month`. Land datasets use 34.05, −118.24 in 2024-07 (2023-07 for ISD). OISST uses 33.5, −119.5 in 2024-07.
  - **Done when:** every dataset and variable in the five stores has an entry.
  - **After:** T0.5.

- [x] **T4.2: Add a plan loader and validation.** ([Files](PLAN.md#files): `plan.json`)
  - **Do:** a small `benchmarks/real_world/plan.py` (a module the plan's file list doesn't name):
    - loads the plan and computes its SHA-256
    - maps boundedness names to `MetalogBoundedness`
    - checks that every lower bound is below the variable's resolution-adjusted minimum, and that term counts are ascending
  - **Done when:** unit tests reject a bad plan with a clear message.
  - **After:** T4.1.

- [x] **T4.3: Write `plan.local.json`.** ([Verification](PLAN.md#verification), item 3: Docker)
  - **Do:** the same schema, pointing at the sample stores' variables, with a small B and a short `unit_target_s`, so that several units, and both pods, get work.
  - **After:** T3.3, T4.1.

---

## Phase 5: `fit/`, on the GPU

- [x] **T5.1: Pad to fixed shapes.** ([How a run works](PLAN.md#how-a-run-works), step 2: reading, and the fallback's padding)
  - **Do:** helpers in `fit/prepare.py`:
    - `pad_batch(values, B)`: filler groups are masked
    - `width_bucket(n)`: powers of two from 32 up to the largest bucket. Groups wider than that go into their own large-width batches, with fewer groups in each.
    - `pad_pow2(k, min_pad)`: for the fallback subsets
  - **Done when:** tests show every shape comes from the fixed set.

- [x] **T5.2: Prepare a batch, in JAX.** ([Boundedness and inputs](PLAN.md#boundedness-and-inputs-per-variable), [How a run works](PLAN.md#how-a-run-works), step 2: preparing)
  - **Do:** a jitted `prepare(values[B, S], group_ids, plan_var, seed)` that:
    1. counts the valid values and the **distinct** values (sort, then count changes, before the noise)
    2. masks groups with too few values, or with too few distinct values (6 or more are needed), recording the reason and whether it was the ice floor
    3. **dequantizes:** adds uniform noise in (−δ/2, +δ/2) to each valid value, keyed by `fold_in(key(seed), group_id)`, where the group ID is a stable function of (variable, location, month)
    4. checks that lower-bounded values stay above the bound
    5. replaces masked rows with a fixed, valid dummy row
    6. computes `jnp.nanquantile(…, DEFAULT_Y)` → x[B, 105]
    7. returns an eligibility mask per term count: distinct ≥ 2 × `num_terms`
  - **Done when:** no NaN reaches x, x is strictly ascending in every row, and the output is the same on repeated calls.
  - **After:** T0.3, T5.1.

- [x] **T5.3: The Feasible grid (OLS first, Feasible fallback).** ([How a run works](PLAN.md#how-a-run-works), step 2)
  - **Background (from T0.4):** `fit_grid` with `MetalogFitMethod.Feasible` and `num_terms=[3, 5, 7, 9, 12]` already does OLS first with a Feasible fallback, at each term count. It keeps every feasible OLS fit, and runs the exchange method only on the infeasible ones, in rounds. `iterations[g, t] == 0` means the OLS fit was kept. This replaces the plan's hand-built two-step fallback.
  - **Do:** in `fit/fallback.py`, build `MetalogParameters` per variable (its boundedness, bounds, and `Feasible`). Call `fit_grid(x, jnp.broadcast_to(DEFAULT_Y, x.shape), params, num_terms=term_counts, on_infeasible="flag")`. Return `ks[B, T]`, `iterations[B, T]` and `a[B, T, 12]`.
    - **Why `y` is broadcast:** a library bug. With a batched `x` and a 1-D `y`, the Feasible grid raises `IndexError`; see the gaps below.
  - **Certification failures:** the grid raises `checkify.JaxRuntimeError` for the whole batch if any fit can't be certified. On that error, bisect the batch to find the failing groups, record them as skipped ("not certified"), and refit the rest.
  - **After:** T0.4, T5.2.

- [x] **T5.4: Choose each group's best fit.** ([How a run works](PLAN.md#how-a-run-works), step 2: "The result")
  - **Do:** per group, `best` = argmin of KS over the **eligible** term counts. Every fit from the Feasible grid is feasible.
    - **Not `find_best_config`:** it picks one configuration across the whole array (T0.4), so it can't select per group.
    - **Method:** `method` = OLS if `iterations[g, best] == 0`, else Feasible.
  - **Done when:** a hand-built ks/eligible/iterations table gives the expected choices.
  - **After:** T5.3.

- [x] **T5.5: Build the per-group outputs.** ([The fits database](PLAN.md#the-fits-database-fitsdb): values)
  - **Do:** per group, output:
    - `method`, `num_terms`, the first `num_terms` coefficients of `a[g, best]`, `ks`, `feasible` (always 1) and `n`
    - `ks_by_terms` (f16[5])
    - `ols_feasible_bits`: term counts where `iterations == 0`, which shows how often the fallback ran
    - the skip reason, for skipped groups
  - **Aggregates:** the fallback rate per term count, how often the chosen fit came from the fallback, and iteration percentiles.
  - **After:** T5.4.

- [ ] **T5.6: Keep cost under control (only if EPA shows it's needed).** ([Cost](PLAN.md#cost-1-gpu-vs-8-gpus): caveats)
  - **The risk:** the Feasible grid can run the exchange method at all 5 term counts, so a group can cost up to about 5 Feasible fits. The plan's estimate assumed 5 OLS fits plus 10% of a Feasible fit.
  - **If EPA's µs per group is too high:** run an OLS grid first, choose the best eligible term count, and run the Feasible grid only at that count for the groups whose OLS fit there is infeasible.
  - **Done when:** this is decided from T11.6's numbers.

- [x] **T5.7: Test the fitting.** ([Verification](PLAN.md#verification), item 2: padding, inputs and the fallback)
  - **Do:**
    - **`test_prepare.py`:** dequantization is deterministic, within ±δ/2, and keeps values above 0; the quantiles are strictly ascending; the masks and skip reasons are right; no NaN; the distinct-value eligibility.
    - **`test_fallback.py`:** on a batch with infeasible OLS fits at high term counts (for example, bimodal data), every chosen fit is feasible. `method` is the fallback exactly where `iterations > 0`, and selection respects eligibility. A batch whose certification fails is bisected, and only the failing groups are skipped.
    - **Compiles:** uneven batches compile only the expected shapes, counted through jit cache misses.
  - **After:** T5.1–T5.5.

---

## Phase 6: `fitsdb/`, the fits database

- [x] **T6.1: Keys.** ([The fits database](PLAN.md#the-fits-database-fitsdb): keys)
  - **Do:** in `fitsdb/schema.py`, `encode_key(var, loc, month)` packs `>BIH` (7 bytes), and `decode_key` reverses it. Add a vectorized `encode_keys(arrays)` in numpy, and the `META = b"meta|"` prefix. Assert that variable codes sort below `ord("m")`.
  - **Done when:** sorted keys go variable → location → month.

- [x] **T6.2: Values.** ([The fits database](PLAN.md#the-fits-database-fitsdb): values)
  - **Do:**
    - **The layout (v1):** little-endian. A header of `num_terms` u8, `method` u8, `boundedness` u8, `feasible` u8, `lower` f64, `upper` f64, `ks` f32, `n` u32, `ks_by_terms` f16[5] and `ols_feasible_bits` u8, followed by `num_terms` f64 coefficients.
    - **Encoding:** `encode_values(batch)` builds one contiguous buffer, plus offsets, in numpy. `decode_value(bytes)` returns a dict.
    - **`layout_json()`:** describes the layout for the metadata.
  - **Done when:** round-trips are exact for every `num_terms`, and the sizes are between about 90 and 170 bytes.

- [x] **T6.3: The metadata keys.** ([The fits database](PLAN.md#the-fits-database-fitsdb): metadata)
  - **Do:** writers and readers for these keys:
    - `meta|layout`, `meta|variables` (code ↔ name, units and boundedness) and `meta|first_year`
    - `meta|locations` (packed f64 latitude and longitude) and `meta|stations` (station ID → location)
    - `meta|plan_sha256`, `meta|inputs_digest`, `meta|image` and `meta|created`
  - **After:** T6.1, T6.2.

- [x] **T6.4: Queries.** ([The fits database](PLAN.md#the-fits-database-fitsdb): plaintext queries)
  - **Do:** in `fitsdb/query.py`:
    - **`parse(db, query)`:** the grammar is `<variable> (<lat>,<lon> | station:<id>) [YYYY | YYYY-MM | YYYY-MM..YYYY-MM]`. The nearest location is found by haversine distance over `meta|locations`. Returns the key range, plus the matched location's coordinates and its distance in km.
    - **`describe(db, key)`:** for example, `ozone 34.0522,-118.2437 2024-03 (location 1234)`.
    - **`iter_location(db, variable, lat, lon)`:** yields `(month, record, metalog)`, with each metalog rebuilt as in T0.4.
  - **Done when:** bad queries raise clear errors: an unknown variable, an unknown station, or a month outside the store.
  - **After:** T0.4, T6.3.

- [x] **T6.5: The CLI.** ([The fits database](PLAN.md#the-fits-database-fitsdb): the CLI)
  - **Do:** `python -m benchmarks.real_world.fitsdb <db> "<query>" [--limit N]` opens the database read-only and prints one JSON line per match: the key as text, plus the decoded fit.
  - **After:** T6.4.

- [x] **T6.6: Test the database.** ([Verification](PLAN.md#verification), item 2: schema, queries and rebuilt fits)
  - **Do:** `tests/real_world/test_fitsdb.py` checks:
    - key order is time order
    - values round-trip
    - every query form parses
    - `describe(parse(q))` round-trips
    - the nearest location is right, including near the date line
    - a rebuilt metalog's `ppf` matches the original fit's to within 1e-12
    - the CLI prints valid JSON
  - **After:** T6.1–T6.5.

---

## Phase 7: `run/`, the workers and the merge

- [x] **T7.1: Plan the units.** ([How a run works](PLAN.md#how-a-run-works), step 1)
  - **Do:** in `run/units.py`:
    - **`plan_units(store, plan)`:**
      - **Dense stores:** units are whole location chunks, sized so that (locations × months × `us_per_group`) is about `unit_target_s`.
      - **Ragged stores:** units are balanced by value count, from `location/first_group` and `offsets`.
      - **Unit IDs:** stable, as `<var>-<first_loc>-<last_loc>`.
    - **`write_units`:** writes `/fits/<run>/units.json` once (a temporary name, then a rename). If the file already exists, it checks that the plan's SHA-256 matches.
    - **`assigned(units, k, N)`:** units *k*, *k* + *N*, …
  - **Done when:** the units cover every location exactly once, and the result is deterministic.
  - **After:** T3.1, T3.2, T4.2.

- [x] **T7.2: Done markers and aggregates.** ([How a run works](PLAN.md#how-a-run-works), steps 2–3; [The report](PLAN.md#the-report-benchmarksreal_worldreportmd): fit results)
  - **Do:** define `done/<unit>.json`, which must be mergeable across units:
    - **Counts:** groups fitted, and skipped by reason; fallback groups, the groups with no feasible OLS fit, and the fallback's wins
    - **Distributions:** a histogram of term counts; KS as a fixed-bin histogram, so the merge can compute percentiles; Feasible iteration percentiles
    - **Data facts:** mass on the bound (the filtered counts) per variable; values at the ice floor per year (OISST); usable groups per year; a histogram of group sizes
    - **Performance:** seconds per step (read, prepare, OLS, fallback, write), the GPU type, peak GPU memory, and start and end times
  - **Done when:** the aggregates of two halves, merged, equal the aggregates of the whole.

- [x] **T7.3: The worker loop.** ([How a run works](PLAN.md#how-a-run-works), step 2; [Simplifications](PLAN.md#simplifications-from-the-review))
  - **Do:** in `run/worker.py`, for each assigned unit without a done marker:
    1. A prefetch thread reads batches into a queue of depth 2.
    2. Each batch is prepared and fitted (T5).
    3. `encode_keys` and `encode_values` encode it, and it's appended to a local SST with `SstFileWriter`, with a check that keys always increase.
    4. The finished SST is copied to `/fits/<run>/sst/<unit>.sst.tmp`, then renamed to `.sst`.
    5. `done/<unit>.json` is written, again by a temporary name and a rename.
  - **Settings:** set JAX's compile cache to `/fits/jax-cache`.
  - **Done when:** a local run on the sample stores writes SSTs and done markers for every unit.
  - **After:** T5.5, T6.2, T7.1, T7.2.

- [x] **T7.4: The deadline and the restart guard.** ([How a run works](PLAN.md#how-a-run-works), step 3)
  - **Do:**
    - **The deadline:** the worker stops between units once the next one wouldn't finish before the deadline (`--hours`).
    - **The restart guard:** count starts in `/fits/<run>/starts-<pod>.json`. After 3 starts, report why and idle, rather than loop. This reimplements the transform pods' guard, since tracked code can't import the untracked package.
  - **After:** T7.3.

- [x] **T7.5: The merge.** ([How a run works](PLAN.md#how-a-run-works), step 4)
  - **Do:** in `run/merge.py`:
    1. Check that every unit in `units.json` is done. If not, list the missing units and exit non-zero.
    2. Call `ingest_external_file` once, with every SST, into `/fits/<dataset>.rocksdb`.
    3. Write the metadata keys (T6.3).
    4. Check that the number of fit keys equals the fitted groups in the aggregates.
    5. Write `results.jsonl` (one line per dataset, variable and GPU type) and `manifest.json` (reusing `benchmarks/gpu/environment.py`).
    6. Run the report's `collect` (T9.1).
  - **Done when:** merging the sample run gives a database that `fitsdb` can query.
  - **After:** T6.3, T7.3.

- [x] **T7.6: The entrypoint and status.** ([Files](PLAN.md#files): `__main__.py`; [How a run works](PLAN.md#how-a-run-works), step 5)
  - **Do:** `python -m benchmarks.real_world` dispatches on the environment or argv to `worker` or `merge`. Each worker serves a small status endpoint through `benchmarks/gpu/serve.py`: the counts of shared done markers, its own rate, and the units in progress.
  - **Why the endpoint:** the laptop can't read `/fits` directly, so `launch status` asks any live pod.
  - **After:** T7.3, T7.5.

- [x] **T7.7: Test the units and sharding.** ([Verification](PLAN.md#verification), item 2: sharding)
  - **Do:** `tests/real_world/test_units.py` and `test_sharding.py` check:
    - the unit plan's coverage, determinism and interleave
    - that two local workers (*k* = 0 and 1) plus the merge give a database with exactly the same keys and values as one worker plus the merge
    - that a rerun does no work
    - that deleting one done marker and rerunning redoes only that unit
  - **After:** T7.1–T7.5.

---

## Phase 8: `launch/`, Runpod from the laptop

- [x] **T8.1: Reuse the GPU launcher.** ([Files](PLAN.md#files): `launch/`)
  - **Do:** import `RunpodClient`, `Launcher`, `check_image` and the result download from `benchmarks/gpu/launch.py`. Only where a small, behavior-preserving refactor is needed, make it there, for example to let a caller extend the pod body.
  - **Done when:** the GPU launcher's tests and dry run are unchanged.

- [x] **T8.2: The `volume` commands.** ([The fits database](PLAN.md#the-fits-database-fitsdb): where it lives; [Cost](PLAN.md#cost-1-gpu-vs-8-gpus): availability)
  - **Do:**
    - **`volume create --size 10 [--data-center DC] [--gpus …]`:** picks a Secure data center where several of the GPUs are available. It's a dry run without `--run`, and it saves the volume ID to `~/.cache/metalog_jax/real_world/fits.json`.
    - **`volume show`** and **`volume grow --size N`.**
  - **After:** T0.6, T8.1.

- [x] **T8.3: The `run` command.** ([How a run works](PLAN.md#how-a-run-works); [Cost](PLAN.md#cost-1-gpu-vs-8-gpus))
  - **Do:** `run --dataset DS --pods N [--gpus H200,H100,A100] [--wait M] [--hours H] [--run]`.
    - **Pod bodies:** one per pod, with the image digest, SECURE cloud, the global volume at `/data`, `networkVolumeId` at `/fits`, a disk of 20–40 GB, and the environment (run ID, *k*, *N*, dataset, plan JSON, deadline, token).
    - **The GPU:** the first GPU type in the list that's available.
    - **Capacity:** retried each minute for up to `--wait` minutes.
    - **The dry run:** prints the units, the groups, the estimated wall time and cost per GPU type (from the live catalog and `us_per_group`), and the pod bodies, without secrets.
  - **After:** T7.1, T8.2.

- [x] **T8.4: The `status` command.** ([How a run works](PLAN.md#how-a-run-works), step 5)
  - **Do:** `status <run>` queries a live pod's status endpoint (T7.6) and prints units done of the total, each pod's rate, and an ETA. With no live pod, it prints the last saved status.
  - **After:** T7.6, T8.3.

- [x] **T8.5: The `merge` command.** ([How a run works](PLAN.md#how-a-run-works), step 4)
  - **Do:** `merge <run> [--run]` creates the cheapest CPU pod in the volume's data center, mounting both volumes. It waits for it, downloads `results.jsonl`, `manifest.json` and the report bundle, then terminates the pod.
  - **After:** T7.5, T8.3.

- [x] **T8.6: Charges and cleanup.** ([Cost](PLAN.md#cost-1-gpu-vs-8-gpus); [The report](PLAN.md#the-report-benchmarksreal_worldreportmd): setup and cost)
  - **Do:**
    - **Charges:** record each pod's Runpod record and charges in `launcher.json` without secrets, the same way the GPU launcher does.
    - **`cleanup`:** terminates every pod with this benchmark's prefix.
  - **After:** T8.3.

---

## Phase 9: `report/` and `REPORT.md`

- [x] **T9.1: Collect, on the merge pod.** ([The report](PLAN.md#the-report-benchmarksreal_worldreportmd), half 1)
  - **Do:** `report/collect.py` writes `report/<dataset>.json` with:
    - **The store's description:** source, citation, license, provenance and the inputs digest; each variable's units, filter, shape, chunks and bytes; the months covered; the location count
    - **A preview:** the first 10 groups of each variable from `iter_groups`, with coordinates, station IDs, YYYY-MM, the count, and the first 12 values
    - **Coverage and data facts:** from the aggregates, the usable groups per year, group-size percentiles, mass on the bound, and the ice-floor share
    - **The sample group:** found with `report.sample` and the nearest location. If its month is short, the latest sufficient month, with a note.
      - every raw value
      - the decoded fit, read through `fitsdb.parse`
      - fitted and empirical quantiles at 1, 5, 10, 25, 50, 75, 90, 95 and 99%
      - the CDF and PDF on 200 points
    - **The sample series:** a prefix scan giving each month's p10, p50 and p90, term count, method and KS
  - **After:** T6.4, T7.5.

- [x] **T9.2: Render, on the laptop.** ([The report](PLAN.md#the-report-benchmarksreal_worldreportmd), half 2, and `REPORT.md`'s sections)
  - **Do:** `report/render.py` reads every bundle and `results.jsonl` present, and writes `benchmarks/real_world/REPORT.md` with the plan's five sections:
    1. the summary
    2. setup and reproducibility
    3. each dataset, with data, preview, sample group, sample series and fit results
    4. the comparison across datasets
    5. caveats and next steps, including estimated against actual cost and time
  - **Charts:** coverage, ECDF against CDF, histogram against PDF, and the drift chart. Each is SVG and PNG, in light and dark, in `benchmarks/real_world/report/`, using `benchmarks/report/charts.py`'s theming.
  - **Done when:** the output is the same when the inputs are, and datasets accumulate without being lost.
  - **After:** T9.1.

- [x] **T9.3: Add `scripts/report.sh`.** ([The report](PLAN.md#the-report-benchmarksreal_worldreportmd))
  - **Do:** `scripts/report.sh <run>` downloads the bundle with the launcher (if it's missing), then runs `uv run --with matplotlib python -m benchmarks.real_world.report.render`.
  - **After:** T8.5, T9.2.

- [x] **T9.4: Test the report.** ([Verification](PLAN.md#verification), item 2: the report)
  - **Do:** on the sample stores, `collect` and then `render` produce every section. Check that:
    - the preview equals the store's values
    - the sample group's raw values are that group's exactly
    - the sample series is in time order
    - the short-month fallback is noted
    - a grep finds no issue numbers or home paths
  - **After:** T9.1, T9.2.

---

## Phase 10: image, scripts, docs and CI

- [ ] **T10.1: The `Dockerfile`.** ([Files](PLAN.md#files): `Dockerfile`)
  - **Do:** `FROM <T0.1 digest>`. As root: copy in `pyproject.toml` and `uv.lock`, then `uv sync --frozen --no-dev --extra gpu --group real-world --no-editable`, then `COPY benchmarks/real_world` (and `benchmarks/gpu`, for the shared helpers), then `USER 1000`.
    - **Environment:** `BENCH_DATA=/data`, `BENCH_FITS=/fits` and `BENCH_RESULTS=/results`.
    - **Labels:** the same OCI labels as the GPU image.
    - **Entrypoint:** `python -m benchmarks.real_world`.
  - **After:** T0.1, T2.1, T7.6.
  - **Decision (2026-11-29):** the image is built on GitHub only, never locally (not enough RAM, and a local pull filled the disk). The build in T11.1 verifies this task.

- [ ] **T10.2: `scripts/build_image.sh`.** ([Files](PLAN.md#files): scripts)
  - **Do:** modeled on `benchmarks/gpu/build_image.sh`: build for linux/amd64 with the build args, and print the digest.
  - **Done when:** a local build succeeds, and `python -c "import zarr, rocksdict, metalog_jax"` runs in the image.
  - **After:** T10.1.
  - **Decision:** its `--local` option stays for others, but isn't run here. The GitHub build in T11.1 verifies this task.

- [x] **T10.3: `scripts/run_docker.sh`.** ([Verification](PLAN.md#verification), item 3: Docker)
  - **Do:** create sample stores in a scratch `/data`, run 2 worker containers (*k* = 0 and 1) against a shared scratch `/fits` with `JAX_PLATFORMS=cpu`, then run a merge container, then the report.
  - **Done when:** the database, `results.jsonl`, `manifest.json` and the report bundle are all produced, and a `fitsdb` query returns months in order.
  - **After:** T4.3, T10.2.
  - **Decision:** not run on this machine. The script is written and its syntax checked. The Python tests already cover two workers plus the merge on the sample stores (`test_run.py`), and the first Runpod run (T11.4) checks the image end to end.

- [x] **T10.4: `scripts/run_runpod.sh`.** ([Files](PLAN.md#files): scripts)
  - **Do:** a thin wrapper around `python -m benchmarks.real_world.launch run …`. `RUNPOD_API_KEY` comes from the environment and is never printed. It's a dry run unless `--run`.
  - **After:** T8.3.

- [x] **T10.5: The image workflow.** ([Files](PLAN.md#files): outside the package)
  - **Do:** `.github/workflows/real-world-bench-image.yml`, modeled on `gpu-bench-image.yml`: pinned actions, the same triggers, attestation, and a push to `ghcr.io/tjefferies/metalog_jax/real-world-bench`.
  - **Done when:** `actionlint` passes, if the repo uses it, or else it mirrors the GPU workflow line for line.

- [x] **T10.6: The README and the map.** ([Files](PLAN.md#files): `README.md`)
  - **Do:** `benchmarks/real_world/README.md` covers what a run does, the datasets and their boundedness, the database and its queries, the commands, the costs, and how to make the report. Add the folder to `benchmarks/README.md`'s map.

- [x] **T10.7: CI and the full test run.** ([Verification](PLAN.md#verification), items 2–3)
  - **Do:** `make ci`, then `uv run --group real-world pytest tests/real_world`.
  - **Done when:** both pass.
  - **After:** everything in phases 2–10.

- [x] **T10.8: Hygiene.** ([Verification](PLAN.md#verification), item 5)
  - **Do:** `git status` shows only the intended files. Grep the new files for issue references (`#[0-9]`, "issue"), usernames, home paths and tokens.
  - **Done when:** both are clean.

---

## Phase 11: on Runpod (each step needs your go-ahead)

- [ ] **T11.1: ⚠ Publish the image.** ([Files](PLAN.md#files): the image workflow)
  - **Do:** a commit, a push to a branch, then the workflow pushes the image to GHCR. Record its digest.
  - **After:** T10.7, T10.8.

- [ ] **T11.2: ⚠ Create the fits volume.** ([The fits database](PLAN.md#the-fits-database-fitsdb))
  - **Do:** `launch volume create --size 10 --run`, in a data center with H200, H100 or A100 available. About $0.70 a month.
  - **After:** T8.2.

- [ ] **T11.3: ⚠ Check the volume with two pods.** ([Verification](PLAN.md#verification), item 4: the volume first)
  - **Do:** two cheap CPU pods each mount the global volume and the fits volume at once. Each writes files by a temporary name and a rename, and checks that it sees the other's.
  - **If it fails:** runs use `--pods 1`, and the plan is revisited.
  - **After:** T11.2.

- [ ] **T11.4: ⚠ Run EPA.** ([One dataset at a time](PLAN.md#how-a-run-works), [Verification](PLAN.md#verification), item 4: EPA)
  - **Do:** first the dry run. Then `run --dataset epa --pods 2 --run`, and `status` until it's done. Then check the facts that need data from T0.5: EPA's finest PM2.5 step, and, on a later run, OISST's ice floor.
  - **Done when:** every group is fitted or counted as skipped, and the pods are gone.
  - **After:** T11.1, T11.3.

- [ ] **T11.5: ⚠ Merge EPA and make the report.** ([Verification](PLAN.md#verification), item 4: EPA)
  - **Do:** `merge <run> --run`, then `scripts/report.sh <run>`. Check that:
    - a CLI query returns a location's months in order
    - `REPORT.md` has EPA's full section
    - `cleanup` shows no pods left
  - **After:** T11.4.

- [ ] **T11.6: Re-estimate from EPA.** ([Cost](PLAN.md#cost-1-gpu-vs-8-gpus): caveats)
  - **Do:** update `estimates.us_per_group` and `fallback_rate` in `plan.json` from EPA's results. Rerun the OISST dry run, and report its revised cost and time to you.
  - **After:** T11.5.

- [ ] **T11.7: ⚠ Grow the volume for OISST.** ([The fits database](PLAN.md#the-fits-database-fitsdb))
  - **Do:** `volume grow` to about 60 GB, adjusted by EPA's measured bytes per record.
  - **After:** T11.6.

- [ ] **T11.8: ⚠ Run OISST, merge, and report.** ([Cost](PLAN.md#cost-1-gpu-vs-8-gpus): recommendation)
  - **Do:** `--pods 8`, then the merge, then the report. Check that the ice-floor share appears in the report.
  - **After:** T11.7.

- [ ] **T11.9: ⚠ Run ISD, GHCN and gridMET.** ([One dataset at a time](PLAN.md#context))
  - **Do:** one at a time, in the order you choose, with the recommended pod counts: ISD 1, GHCN 2–4, gridMET 8. Each is followed by the merge and the report.
  - **After:** T11.8.

- [ ] **T11.10: ⚠ Clean up.** ([Cost](PLAN.md#cost-1-gpu-vs-8-gpus): other costs)
  - **Do:** once you've decided what to keep, delete the fits volume, or shrink it to what's kept.

---

## Gaps found while breaking down the plan

1. **Status needs a live pod** (T7.6, T8.4). The laptop can't read `/fits` directly, so worker pods serve their done-marker counts. The plan's [How a run works](PLAN.md#how-a-run-works), step 5, assumed a direct read.
2. **Whether `find_best_config` works per group** (T0.4, T5.4). If it selects across the whole grid, per-group selection needs its own masked `argmin`.
3. **`plan.py`** isn't in the plan's [Files](PLAN.md#files) list (T4.2). It's a small module, kept at the package root.
4. **Where SST writing lives:** in `run/worker.py` (T7.3), and ingesting in `run/merge.py` (T7.5), not in `fitsdb/`, which keeps to the schema and queries.
5. **Coverage comes from the workers' aggregates** (T7.2, T9.1), so the report doesn't make a second full pass over the store.
6. **The image has to be on GHCR** before any Runpod run (T11.1), which needs a commit and a push, with your OK.
7. **Facts that need data from the volume:** EPA PM2.5's resolution and OISST's ice floor (T0.5, T11.4) can't be read from the local summaries.
8. **The fallback already exists** (T0.4, T5.3). `fit_grid` with `MetalogFitMethod.Feasible` does OLS first with a Feasible fallback, so the plan's hand-built two-step fallback is replaced by one call. Its cost per group is measured on EPA (T5.6).
9. **A library bug** (T5.3). `fit_grid` with Feasible, a batched `x` and a 1-D `y` raises `IndexError`, because `_fit_feasible` indexes `y[0]`. The benchmark broadcasts `y`. The bug should be fixed in the library, in a separate change.
10. **Ties don't raise in `fit_grid`** (T0.3), but heavily tied groups get poor KS (0.35 in a spike), and a constant group gets a meaningless KS of 0 under Feasible. So dequantization and the distinct-value skip both stay.
11. **One pod with both volumes:** already verified, by the copy pod (both volumes) and the concurrent transform pods (one network volume) (T0.6).
12. **Wet-day and snow minimums are 6, not 5** (T4.2). A 3-term fit needs 6 distinct values (`min_distinct`), so a 5-value group could never be fit. `plan.json` and PLAN.md say 6. The published issue still says 5, and should be corrected with the next issue edit.
13. **Ragged units are balanced by group count, not value count** (T7.1). Fit cost follows groups; the values only change preparation, which is cheap.
14. **The merge runs the report's collect step** (T7.5, step 6, wired in with T9.1). It writes `report-<dataset>.json` beside `results.jsonl` and `merge.json`.
15. **Empty location-months aren't fit at all** (T5.1). `dense_rows` leaves out location-months with no values before the read filter. GHCN's dense arrays hold about 2.2 billion location-months for about 90 million groups, and ISD's 6.2 million for about 2.5 million, so this cuts their fitting about 25 times and 2.5 times. Dry months, whose values the filter removed, are still counted, for mass on the bound.
