"""Copying finished stores from the staging volume to the transformed volume (standard library only).

A store's summary on staging lists every file with its size and SHA-256. Each file
is copied to the transformed volume, read back, and checked against that hash. The
chunks go first, then the metadata (zarr.json) files, the root's last, since it's
what says the store is complete; then the summary. A rerun skips files already
there with the right size and hash, so an interrupted copy resumes.

Global volumes don't support atomic renames, so files are written in place; a
reader that opens a store only once its root says complete, and its summary
exists, never sees a partial copy.
"""

import concurrent.futures
import hashlib
import logging
import os
import threading
import time
from pathlib import Path

from .config import LOG_EVERY_S, PORT
from .layout import Layout, find_mounts, sha256_file
from .logs import _duration, _gb, log, utc_now
from .retrying import (
    RetryError,
    Retrying,
    before_sleep_log,
    retry_if_exception_type,
    stop_after_attempt,
    wait_fixed,
)
from .status import Progress
from .volume import read_json, write_json

WORKERS = 16
CHUNK = 8 << 20
# A copied file that doesn't read back with its hash is copied again, a few times
COPY = Retrying(
    stop=stop_after_attempt(4),
    wait=wait_fixed(2),
    retry=retry_if_exception_type(OSError, ValueError),
    before_sleep=before_sleep_log(log, logging.WARNING),
)


@COPY
def copy_file(src: Path, dest: Path, size: int, digest: str) -> int:
    """Copy one file and check what's written; return the bytes copied (0 if already there)."""
    if dest.is_file() and dest.stat().st_size == size and sha256_file(dest) == digest:
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with open(src, "rb") as fin, open(dest, "wb") as fout:
        while chunk := fin.read(CHUNK):
            h.update(chunk)
            fout.write(chunk)
        fout.flush()
        os.fsync(fout.fileno())
    if h.hexdigest() != digest:
        raise ValueError(f"{src} doesn't match its summary's SHA-256; the staging store has changed")
    if dest.stat().st_size != size or sha256_file(dest) != digest:
        raise ValueError(f"{dest} didn't read back as written")
    return size


def _order(files: list[dict]) -> list[dict]:
    """Chunks first, then metadata from the deepest up, the root's last."""
    def key(f):
        is_meta = f["path"].endswith("zarr.json")
        depth = f["path"].count("/")
        return (is_meta, -depth if is_meta else 0, f["path"])

    return sorted(files, key=key)


def copy_store(staging: Layout, out: Layout, dataset: str, progress: Progress | None = None) -> dict:
    """Copy one store; return a report of what was copied."""
    began = time.monotonic()
    summary_path = staging.summary(dataset)
    if not summary_path.is_file():
        raise RuntimeError(f"no summary {summary_path}: transform {dataset} first")
    summary = read_json(summary_path)
    if not summary.get("complete"):
        raise RuntimeError(f"{dataset}'s store on staging isn't complete")
    target = out.summary(dataset)
    if target.is_file():
        existing = read_json(target)
        if existing.get("complete") and existing.get("files") == summary["files"]:
            log.info("%s: already on the transformed volume; nothing to copy", dataset)
            if progress:
                progress.update(dataset, state="complete", force=True)
            return {"dataset": dataset, "skipped": True}
        target.unlink()  # an older copy: its summary goes until the new one is whole
    files = _order(summary["files"])
    total = sum(f["bytes"] for f in files)
    if progress:
        progress.update(dataset, state="copying", files_total=len(files), files_done=0, bytes_total=total,
                        bytes_done=0, bytes_before=0, bytes_todo=total, bytes_streamed=0, errors=[], force=True)
        progress.start(dataset)
    log.info("%s: copying %s files (%s GB) to %s", dataset, f"{len(files):,}", _gb(total), out.store(dataset))
    copied = 0
    src_root, dest_root = staging.store(dataset), out.store(dataset)
    lock = threading.Lock()

    def one(f):
        nonlocal copied
        n = copy_file(src_root / f["path"], dest_root / f["path"], f["bytes"], f["sha256"])
        with lock:
            copied += n
        if progress:
            progress.stream(dataset, f["bytes"])
            progress.add(dataset, 1, f["bytes"])

    chunks = [f for f in files if not f["path"].endswith("zarr.json")]
    metadata = [f for f in files if f["path"].endswith("zarr.json")]
    with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(one, chunks))
    for f in metadata:  # in order: the root's zarr.json last
        one(f)
    stale = {str(p.relative_to(dest_root)) for p in dest_root.rglob("*") if p.is_file()} - {f["path"] for f in files}
    for rel in stale:  # left by an older copy
        (dest_root / rel).unlink()
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json(target, {**summary, "copied": utc_now()})
    took = time.monotonic() - began
    log.info("%s: copied %s GB in %s (%s GB already there); %d stale files removed",
             dataset, _gb(copied), _duration(took), _gb(total - copied), len(stale))
    if progress:
        progress.update(dataset, state="complete", force=True)
    return {"dataset": dataset, "files": len(files), "bytes": total, "copied_bytes": copied,
            "stale_removed": len(stale), "seconds": round(took), "finished": utc_now()}


def run_local(staging: Path, out: Path, names) -> dict:
    """Copy from a local staging directory into a local transformed directory, for tests."""
    reports = {}
    for name in names:
        reports[name] = copy_store(Layout(staging), Layout(out), name)
    return reports


def pod_main() -> int:
    """In a copy pod: find the volumes, serve the status, copy, then wait."""
    from nature.shared.serve import ResultsServer  # shipped in the payload

    run_id = os.environ["POD_RUN"]
    names = os.environ["POD_DATASETS"].split(",")
    log_every = float(os.environ.get("POD_LOG_EVERY") or LOG_EVERY_S)
    error = None
    try:
        mounts = find_mounts({"staging": ("/staging", os.environ["STAGING_VOLUME"]),
                              "out": ("/out", os.environ["OUT_VOLUME"])})
        staging = Layout(mounts["staging"])
    except RuntimeError as failure:
        staging, error = Layout(Path("/tmp/copy")), str(failure)
    (staging.root / "manifest").mkdir(parents=True, exist_ok=True)
    ResultsServer(staging.root / "manifest", os.environ["POD_TOKEN"], PORT).start()
    progress = Progress(staging.status(run_id))
    log.info("copy pod for run %s: %s; serving its status on port %d", run_id, ", ".join(names), PORT)
    if not error:
        from .layout import count_start

        error = count_start(staging, run_id)
    if error:
        log.error("FAILED: %s", error)
        progress.update(state="failed", error=error, force=True)
    else:
        out = Layout(mounts["out"])
        log.info("staging volume at %s; transformed volume at %s", staging.root, out.root)
        progress.update(state="copying", datasets_requested=names, force=True)
        stop = threading.Event()

        def report_every():
            while not stop.wait(log_every):
                progress.report()

        threading.Thread(target=report_every, name="progress", daemon=True).start()
        states = {}
        for name in names:
            try:
                report = copy_store(staging, out, name, progress)
                write_json(staging.manifest(f"{name}.copy"), report)
                states[name] = "complete"
            except (RuntimeError, OSError, ValueError, RetryError) as failure:
                log.exception("%s: copy FAILED: %s", name, failure)
                progress.update(name, state="failed", error=str(failure)[:1000], force=True)
                states[name] = "failed"
        stop.set()
        done = all(s == "complete" for s in states.values())
        progress.update(state="done" if done else "failed", finished=utc_now(), force=True)
        log.info("copies finished: %s", ", ".join(f"{n} {s}" for n, s in states.items()))
    finished = time.monotonic()
    log.info("finished; waiting for `watch` or `cleanup --run` to terminate this pod")
    while True:
        time.sleep(3600)
        log.info("still waiting to be terminated, %s after finishing", _duration(time.monotonic() - finished))
