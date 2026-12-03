"""One pod's work: fit its share of a dataset's units, one unit at a time.

For each assigned unit without a done marker:

1. **Read:** a prefetch thread reads the unit's batches from the zarr store and pads
   them to fixed-shape rows, keeping up to PREFETCH batches ahead of the device.
2. **Fit:** each row batch is prepared and fit on the device (``fit/``).
3. **Write:** each reader batch's fits are sorted by key and appended to the unit's
   SST, on local disk. Reader batches come in key order, so the SST's keys always
   increase.
4. **Finish:** the SST is copied to ``<fits>/<run>/sst/`` by a temporary name, then
   renamed, and only then is the unit's done marker written.

A pod stops between units once the next one might not finish before its deadline,
and a pod that has started MAX_STARTS times for one run (Runpod restarts a container
that exits or runs out of memory) reports why and waits instead of looping.

Settings come from the environment; see Config.
"""

import dataclasses
import json
import logging
import os
import queue
import shutil
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import jax
import numpy as np

from nature.shared import logs
from nature.shared.common import utc_now

from .. import plan as plans
from ..data import reader
from ..fit import fallback, prepare
from ..fitsdb import schema
from . import stats as stats_
from . import units as units_

# Row batches the reader may get ahead of the device
PREFETCH = 2
# A pod that has started this many times for one run stops instead of looping
MAX_STARTS = 3
# The next unit runs only if this multiple of the mean unit time is left
DEADLINE_MARGIN = 1.5
# How often a unit logs its progress
PROGRESS_S = 60.0

log = logging.getLogger("nature.worker")


@dataclasses.dataclass(frozen=True)
class Config:
    """A worker's settings, from the environment.

    Attributes:
        data: The transformed volume's mount (BENCH_DATA).
        fits: The fits volume's mount (BENCH_FITS).
        results: Where this pod's status and manifest go (BENCH_RESULTS).
        scratch: Local disk for SSTs being written (BENCH_SCRATCH).
        run: The run's ID (BENCH_RUN_ID).
        dataset: The dataset to fit (BENCH_DATASET).
        pod: This pod's index, from 0 (BENCH_POD).
        pods: How many pods share the run (BENCH_PODS).
        plan: The run's plan, as JSON (BENCH_PLAN_JSON) or a file (BENCH_PLAN).
        deadline: When this pod must stop, in epoch seconds (BENCH_DEADLINE), or None.
        gpu: The GPU type's slug, for the results (BENCH_GPU).
    """

    data: Path
    fits: Path
    results: Path
    scratch: Path
    run: str
    dataset: str
    pod: int
    pods: int
    plan: plans.Plan
    deadline: float | None
    gpu: str

    @classmethod
    def from_environment(cls, environ: dict[str, str] | None = None) -> "Config":
        """Read the settings.

        Raises:
            ValueError: If BENCH_RUN_ID or BENCH_DATASET is missing, or the dataset
                isn't in the plan.
        """
        env = os.environ if environ is None else environ
        for name in ("BENCH_RUN_ID", "BENCH_DATASET"):
            if not env.get(name):
                raise ValueError(f"{name} is required")
        if env.get("BENCH_PLAN_JSON"):
            plan = plans.loads(env["BENCH_PLAN_JSON"])
        else:
            plan = plans.load(env.get("BENCH_PLAN", plans.DEFAULT_PLAN))
        if env["BENCH_DATASET"] not in plan.datasets:
            raise ValueError(f"the plan has no dataset {env['BENCH_DATASET']!r}")
        return cls(
            data=Path(env.get("BENCH_DATA", "/data")),
            fits=Path(env.get("BENCH_FITS", "/fits")),
            results=Path(env.get("BENCH_RESULTS", "/results")),
            scratch=Path(env.get("BENCH_SCRATCH", "/tmp/nature-sst")),
            run=env["BENCH_RUN_ID"],
            dataset=env["BENCH_DATASET"],
            pod=int(env.get("BENCH_POD", "0")),
            pods=int(env.get("BENCH_PODS", "1")),
            plan=plan,
            deadline=float(env["BENCH_DEADLINE"])
            if env.get("BENCH_DEADLINE")
            else None,
            gpu=env.get("BENCH_GPU", jax.devices()[0].device_kind),
        )


def unit_document(config: Config, store) -> dict:
    """The run's unit plan for this dataset, as ``units.json`` holds it."""
    dataset = config.plan.datasets[config.dataset]
    return {
        "run": config.run,
        "dataset": config.dataset,
        "plan_sha256": config.plan.sha256,
        "inputs_digest": store.attrs.get("inputs_digest"),
        "variables": units_.variable_codes(dataset),
        "units": units_.plan_units(store, dataset, config.plan),
    }


def pod_identity() -> str:
    """This container's pod: Runpod's pod ID, or the host name, which a restart keeps."""
    return os.environ.get("RUNPOD_POD_ID") or socket.gethostname()


def count_start(config: Config) -> str | None:
    """Count this start; past MAX_STARTS starts of this pod, the reason to stop.

    Only this pod's own starts count: Runpod restarts a pod whose container exits or
    runs out of memory, and a pod that keeps doing so should stop. A resumed run's new
    pod (``launch run --run-id``) has the same index but its own count.

    Returns:
        str | None: Why the pod should stop, or None to carry on.
    """
    path = units_.run_dir(config.fits, config.run) / f"starts-{config.pod}.json"
    starts = json.loads(path.read_text())["starts"] if path.is_file() else []
    me = pod_identity()
    starts.append({"at": utc_now(), "pod_id": me})
    units_._write_atomic(path, json.dumps({"starts": starts}))
    # Before pod IDs were recorded, a start was just its time: another pod's, here
    mine = [s for s in starts if isinstance(s, dict) and s.get("pod_id") == me]
    others = [s if isinstance(s, str) else s["at"] for s in starts if s not in mine]
    if others:
        log.info(
            "pod %d of this run ran before, on other pods (the run was resumed), from "
            "%s; their lines are earlier in this pod's log on the fits volume",
            config.pod,
            ", ".join(others),
        )
    if len(mine) > 1:
        log.warning(
            "restart %d of this pod (it stops after %d starts): its last start crashed "
            "or ran out of memory; see the lines before this start in the log",
            len(mine) - 1,
            MAX_STARTS,
        )
    if len(mine) > MAX_STARTS:
        return (
            f"this pod has started {len(mine)} times for run {config.run}; the earlier "
            "starts most likely crashed or ran out of memory (see the log)"
        )
    return None


def _batches(
    store, unit: dict, variable_code: int, plan: plans.Plan, groups: dict | None
):
    """A unit's row batches, one list per reader batch, in key order."""
    name, lo, hi = unit["variable"], unit["lo"], unit["hi"]
    if reader.layout(store, name) == "dense":
        for b in reader.dense_batches(store, name, lo, hi):
            yield list(
                prepare.dense_rows(
                    b.values,
                    b.raw_counts,
                    b.first_location,
                    variable_code,
                    plan.batch_groups,
                )
            )
    else:
        for b in reader.ragged_batches(
            store, name, lo, hi, plan.value_budget, groups=groups
        ):
            rows = prepare.ragged_rows(
                b.values,
                b.offsets,
                b.location,
                b.month,
                b.raw_counts,
                variable_code,
                plan.value_budget,
            )
            yield [r for _, r in rows]


def _prefetch(source: Iterator, seconds: dict) -> Iterator:
    """Run a generator in a thread, PREFETCH items ahead, timing it as "read"."""
    items: queue.Queue = queue.Queue(maxsize=PREFETCH)
    done = object()

    def produce():
        try:
            while True:
                began = time.perf_counter()
                try:
                    item = next(source)
                except StopIteration:
                    break
                seconds["read"] += time.perf_counter() - began
                items.put(item)
        except BaseException as error:  # handed to the consumer
            items.put(error)
        items.put(done)

    threading.Thread(target=produce, daemon=True).start()
    while (item := items.get()) is not done:
        if isinstance(item, BaseException):
            raise item
        yield item


def _peak_bytes() -> int | None:
    stats = jax.devices()[0].memory_stats() or {}
    return stats.get("peak_bytes_in_use")


class _Progress:
    """A unit's progress, logged every PROGRESS_S by a thread while the unit runs.

    A thread, not the fitting loop, so that the log shows the unit is alive while one
    batch takes minutes, as it does while XLA compiles a batch shape it hasn't seen.
    The loop updates the counts; the thread only reads them.
    """

    def __init__(self, unit_id: str, every: float | None = None):
        """Count from now; ``every`` defaults to PROGRESS_S."""
        self.unit_id, self.every = unit_id, every or PROGRESS_S
        self.began = time.time()
        self.read = self.written = self.fits = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._log_until_stopped, daemon=True)

    def _log_until_stopped(self) -> None:
        while not self._stop.wait(self.every):
            log.info(
                "unit %s: %d reader batches read, %d written, %s fits so far, %s in",
                self.unit_id,
                self.read,
                self.written,
                f"{self.fits:,}",
                logs.duration(time.time() - self.began),
            )

    def __enter__(self) -> "_Progress":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()


def fit_unit(
    config: Config, store, unit: dict, codes: dict[str, int], groups: dict | None
) -> dict:
    """Fit one unit, write its SST to the fits volume, and return its done record.

    Args:
        config: The worker's settings.
        store: The dataset's open store.
        unit: The unit, from ``units.json``.
        codes: Each variable's code.
        groups: A ragged variable's group table, read once per variable.

    Returns:
        dict: The unit's done record: its aggregates, timings and GPU.
    """
    from rocksdict import SstFileWriter

    plan, name = config.plan, unit["variable"]
    variable = plan.datasets[config.dataset].variables[name]
    settings = prepare.settings_for(variable, plan, reader.slots(store, name))
    params = variable.params(plan.term_counts[0])
    dummy = prepare.dummy_quantiles(settings)
    first_year = reader.first_year(store)
    stats = stats_.VariableStats()
    seconds = dict.fromkeys(stats_.STEPS, 0.0)
    config.scratch.mkdir(parents=True, exist_ok=True)
    local = config.scratch / f"{unit['id']}.sst"
    writer, entries, began = None, 0, time.time()
    # Groups wait here across reader batches, and are fit in full fit batches
    queue = fallback.FitQueue(
        params, plan.term_counts, dummy, plan.batch_groups, plan.chunk_size
    )

    def write_ready() -> None:
        """Write each reader batch whose groups are all fit, in key order."""
        nonlocal writer, entries
        t = time.perf_counter()
        for batch, prepared, fitted_batches in queue.ready():
            records: list[tuple[bytes, bytes]] = []
            for rows, one, fits in zip(batch, prepared, fitted_batches, strict=True):
                fitted = stats.add_batch(rows, one, fits, plan.term_counts, first_year)
                if fitted.any():
                    keys = schema.encode_keys(
                        codes[name], rows.location[fitted], rows.month[fitted]
                    )
                    values = schema.encode_values(
                        num_terms=fits.num_terms[fitted],
                        method=fits.method[fitted],
                        boundedness=variable.boundedness,
                        lower=variable.lower_bound,
                        upper=variable.upper_bound,
                        ks=fits.ks[fitted],
                        n=one.n[fitted],
                        ks_by_terms=fits.ks_by_terms[fitted],
                        ols_feasible=fits.ols_feasible[fitted],
                        coefficients=fits.coefficients[fitted],
                    )
                    records += zip(keys, values, strict=True)
            records.sort()
            if records and writer is None:
                writer = SstFileWriter(options=schema.options())
                writer.open(str(local))
            for key, value in records:
                writer[key] = value
            entries += len(records)
            progress.written += 1
            progress.fits = entries
        seconds["write"] += time.perf_counter() - t

    with _Progress(unit["id"]) as progress:
        for batch in _prefetch(
            _batches(store, unit, codes[name], plan, groups), seconds
        ):
            t = time.perf_counter()
            prepared = jax.block_until_ready(
                [
                    prepare.prepare(rows.values, rows.group_id, settings)
                    for rows in batch
                ]
            )
            seconds["prepare"] += time.perf_counter() - t
            t = time.perf_counter()
            # Its rows wait for their fits without their values, which are done with
            queue.add(prepared, [rows._replace(values=None) for rows in batch])
            del prepared, batch
            seconds["fit"] += time.perf_counter() - t
            progress.read += 1
            write_ready()
        t = time.perf_counter()
        queue.finish()
        seconds["fit"] += time.perf_counter() - t
        write_ready()
    if writer is not None:
        writer.finish()
        target = units_.sst_path(config.fits, config.run, unit["id"])
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f".{target.name}.tmp")
        t = time.perf_counter()
        shutil.copyfile(local, partial)
        os.replace(partial, target)
        log.debug(
            "unit %s: copied its SST (%.1f MB) to the fits volume in %.1fs",
            unit["id"],
            local.stat().st_size / 1e6,
            time.perf_counter() - t,
        )
        local.unlink()
    return {
        "unit": unit["id"],
        "variable": name,
        "entries": entries,
        "sst": writer is not None,
        "variables": {name: stats.to_json()},
        "seconds": seconds,
        "wall_s": time.time() - began,
        "gpu": config.gpu,
        "pod": config.pod,
        "peak_gpu_bytes": _peak_bytes(),
        "started": began,
        "finished": time.time(),
    }


def write_status(config: Config, status: dict) -> None:
    """This pod's status, for the launcher to read through the results server."""
    config.results.mkdir(parents=True, exist_ok=True)
    units_._write_atomic(
        config.results / "status.json", json.dumps({**status, "updated": utc_now()})
    )


def run(config: Config) -> dict:
    """Fit this pod's undone units, until they're done or the deadline is near.

    Args:
        config: The worker's settings.

    Returns:
        dict: The final status: ``state`` is "done", "deadline" or "stopped".
    """
    status = {
        "run": config.run,
        "dataset": config.dataset,
        "pod": config.pod,
        "pods": config.pods,
        "gpu": config.gpu,
        "state": "starting",
    }
    reason = count_start(config)
    if reason:
        log.error("stopping: %s", reason)
        status |= {"state": "stopped", "reason": reason}
        write_status(config, status)
        return status
    path = config.data / config.plan.datasets[config.dataset].store
    log.info("opening %s", path)
    store = reader.open_store(path)
    document = units_.write_units(config.fits, config.run, unit_document(config, store))
    mine = units_.assigned(document["units"], config.pod, config.pods)
    already = sum(units_.is_done(config.fits, config.run, u["id"]) for u in mine)
    todo = len(mine) - already
    log.info(
        "%d units in the run, %d of them this pod's: %d already done, %d to do",
        len(document["units"]),
        len(mine),
        already,
        todo,
    )
    status |= {"state": "fitting", "assigned": len(mine), "done_here": 0}
    durations, groups_cache = [], {}
    for unit in mine:
        if units_.is_done(config.fits, config.run, unit["id"]):
            status["done_here"] += 1
            continue
        if config.deadline is not None and durations:
            mean = float(np.mean(durations))
            if time.time() + DEADLINE_MARGIN * mean > config.deadline:
                log.warning(
                    "stopping before unit %s: the deadline is in %s, and a unit takes "
                    "about %s",
                    unit["id"],
                    logs.duration(config.deadline - time.time()),
                    logs.duration(mean),
                )
                status["state"] = "deadline"
                break
        status["current"] = unit["id"]
        write_status(config, status)
        name = unit["variable"]
        if reader.layout(store, name) == "ragged" and name not in groups_cache:
            t = time.perf_counter()
            groups_cache[name] = reader.ragged_groups(store, name)
            log.info("read %s's group table in %.1fs", name, time.perf_counter() - t)
        log.info(
            "unit %s (%s, %s groups): starting, %d of %d to do here",
            unit["id"],
            name,
            f"{unit['groups']:,}",
            len(durations) + 1,
            todo,
        )
        record = fit_unit(
            config, store, unit, document["variables"], groups_cache.get(name)
        )
        units_.write_done(config.fits, config.run, unit["id"], record)
        durations.append(record["wall_s"])
        status["done_here"] += 1
        status["groups_per_s"] = unit["groups"] / max(record["wall_s"], 1e-9)
        left = todo - len(durations)
        peak = record["peak_gpu_bytes"]
        log.info(
            "unit %s: done in %s, %s fits, %s groups/s (read %.1fs, prepare %.1fs, "
            "fit %.1fs, write %.1fs), peak GPU memory %s; %d to go here%s",
            unit["id"],
            logs.duration(record["wall_s"]),
            f"{record['entries']:,}",
            f"{status['groups_per_s']:,.0f}",
            *(
                record["seconds"].get(step, 0.0)
                for step in ("read", "prepare", "fit", "write")
            ),
            f"{peak / 1e9:.1f} GB" if peak else "unknown",
            left,
            f", about {logs.duration(left * float(np.mean(durations)))}"
            if left
            else "",
        )
    else:
        status["state"] = "done"
    status.pop("current", None)
    status["done_total"] = len(units_.read_done(config.fits, config.run))
    status["units_total"] = len(document["units"])
    log.info(
        "%s: %d of %d units done here, %d of %d in all",
        status["state"],
        status["done_here"],
        status["assigned"],
        status["done_total"],
        status["units_total"],
    )
    write_status(config, status)
    return status
