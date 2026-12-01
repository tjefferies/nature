"""Running the transforms, on a pod or locally.

On a pod, the raw volume (global) and the staging volume (network) are mounted;
each dataset is read from raw/, checked against its manifest, and written to
zarr/<dataset>.zarr on staging, then its summary. Locally, two directories stand
in for the volumes, for tests.

Every dataset module provides:

    describe() -> dict            the grouping, filter and units, for provenance
    select(files, years) -> list  the raw files to read, limited to ``years``
    transform(ctx, root, manifest, files, resumed) -> None
"""

import dataclasses
import importlib
import os
import threading
import time
from pathlib import Path

from .config import LOG_EVERY_S, PORT
from .layout import Layout, count_start, find_mounts, inputs, memory_budget
from .logs import _duration, log, utc_now
from .status import Progress
from .zarrio import finish_store, open_store, provenance, summary_is_current

TRANSFORMS = ("epa", "gridmet", "oisst", "ghcn", "isd")


@dataclasses.dataclass
class Context:
    """What a transform needs: where to read and write, its limits, and progress."""

    raw: Layout
    out: Layout
    years: tuple[int, int] | None = None
    verify: bool = True
    budget: int = dataclasses.field(default_factory=memory_budget)
    workers: int = dataclasses.field(default_factory=lambda: os.cpu_count() or 4)
    progress: Progress | None = None

    def start(self, dataset: str, steps: int, nbytes: int) -> None:
        """Begin a dataset's progress: ``steps`` units of work over ``nbytes`` of input."""
        if self.progress:
            self.progress.update(
                dataset,
                state="transforming",
                files_total=steps,
                files_done=0,
                bytes_total=nbytes,
                bytes_done=0,
                bytes_before=0,
                bytes_todo=nbytes,
                bytes_streamed=0,
                errors=[],
                force=True,
            )
            self.progress.start(dataset)

    def step(self, dataset: str, nbytes: int = 0, files: int = 1) -> None:
        """``files`` units of work done, having read ``nbytes`` of input."""
        if self.progress:
            self.progress.stream(dataset, nbytes)
            self.progress.add(dataset, files, nbytes)

    def finish(self, dataset: str, state: str, **fields) -> None:
        if self.progress:
            self.progress.update(dataset, state=state, force=True, **fields)


def transform_dataset(ctx: Context, name: str) -> dict:
    """Transform one dataset, unless its store is already current; return its summary."""
    module = importlib.import_module(f"{__package__}.{name}")
    began = time.monotonic()
    manifest, files = inputs(ctx.raw, name, verify=ctx.verify)
    files = module.select(files, ctx.years)
    if not files:
        raise RuntimeError(f"{name}: no raw files in the years asked for")
    prov = provenance(name, manifest, files, years=list(ctx.years) if ctx.years else None, **module.describe())
    if summary_is_current(ctx.out, name, prov["inputs_digest"]):
        log.info("%s: the store is already complete, from the same inputs; nothing to do", name)
        ctx.finish(name, "complete")
        return {"skipped": True}
    root, resumed = open_store(ctx.out, name, prov)
    module.transform(ctx, root, manifest, files, resumed)
    summary = finish_store(ctx.out, name)
    ctx.finish(name, "complete", store_bytes=summary["bytes"], store_files=len(summary["files"]))
    log.info("%s: done in %s", name, _duration(time.monotonic() - began))
    return summary


def run(ctx: Context, names, log_every: float = LOG_EVERY_S) -> dict[str, str]:
    """Transform each dataset in turn, logging progress; a failure doesn't stop the rest."""
    stop = threading.Event()
    if ctx.progress:
        ctx.progress.update(state="transforming", datasets_requested=list(names), force=True)

        def report_every():
            while not stop.wait(log_every):
                ctx.progress.report()

        threading.Thread(target=report_every, name="progress", daemon=True).start()
    states = {}
    for name in names:
        try:
            transform_dataset(ctx, name)
            states[name] = "complete"
        except Exception as error:  # reported through status.json and the log
            log.exception("%s: FAILED: %s", name, error)
            ctx.finish(name, "failed", error=str(error)[:1000])
            states[name] = "failed"
    stop.set()
    if ctx.progress:
        done = all(s == "complete" for s in states.values())
        ctx.progress.update(state="done" if done else "failed", finished=utc_now(), force=True)
    log.info("transforms finished: %s", ", ".join(f"{n} {s}" for n, s in states.items()))
    return states


def run_local(raw: Path, out: Path, names, years=None, verify=True, log_every: float = LOG_EVERY_S) -> dict:
    """Transform from a local raw directory into a local staging directory."""
    out_layout = Layout(out)
    (out / "manifest").mkdir(parents=True, exist_ok=True)
    progress = Progress(out_layout.status("local"))
    ctx = Context(Layout(raw), out_layout, years=years, verify=verify, progress=progress)
    return run(ctx, names, log_every)


def pod_main() -> int:
    """In a transform pod: find the volumes, serve the status, transform, then wait."""
    from nature.shared.serve import ResultsServer  # shipped in the payload

    from .config import parse_years

    run_id = os.environ["POD_RUN"]
    names = os.environ["POD_DATASETS"].split(",")
    years = parse_years(os.environ.get("POD_YEARS") or None)
    log_every = float(os.environ.get("POD_LOG_EVERY") or LOG_EVERY_S)
    fallback = Path("/tmp/transform")
    try:
        mounts = find_mounts({"raw": ("/raw", None), "staging": ("/staging", os.environ["STAGING_VOLUME"])})
        out = Layout(mounts["staging"])
        error = None
    except RuntimeError as failure:
        out, error = Layout(fallback), str(failure)
    (out.root / "manifest").mkdir(parents=True, exist_ok=True)
    ResultsServer(out.root / "manifest", os.environ["POD_TOKEN"], PORT).start()
    progress = Progress(out.status(run_id))
    log.info("transform pod for run %s: %s; serving its status on port %d", run_id, ", ".join(names), PORT)
    if not error:
        error = count_start(out, run_id)
    if error:
        log.error("FAILED: %s", error)
        progress.update(state="failed", error=error, force=True)
    else:
        log.info("raw volume at %s; staging volume at %s; memory budget %.1f GB",
                 mounts["raw"], mounts["staging"], memory_budget() / 1e9)
        ctx = Context(Layout(mounts["raw"]), out, years=years, progress=progress)
        run(ctx, names, log_every)
    finished = time.monotonic()
    log.info("finished; waiting for `watch` or `cleanup --run` to terminate this pod")
    while True:
        time.sleep(3600)
        log.info("still waiting to be terminated, %s after finishing", _duration(time.monotonic() - finished))
