"""A run's status.json, which the laptop reads through the pod's proxy."""

import threading
import time
from pathlib import Path

from .logs import _duration, _gb, log, utc_now
from .retrying import _RETRY_LOCK, RETRY_COUNTS, RetryError
from .volume import write_json


def peak_memory() -> int:
    """The most memory this process, and the largest of its finished children, has held."""
    import resource
    import sys

    unit = 1 if sys.platform == "darwin" else 1024  # ru_maxrss is bytes on macOS, KB on Linux
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return max(own, children) * unit


# A dataset in one of these states is still working, and gets progress lines
ACTIVE = ("downloading", "transforming", "copying")


class Progress:
    """status.json: each dataset's state, files and bytes, written every 10 seconds."""

    def __init__(self, path: Path):
        self.path, self.lock, self.written = path, threading.Lock(), 0.0
        self.status = {"state": "listing", "started": utc_now(), "datasets": {}}
        # For the rate: when each dataset's last progress line was, and its bytes then
        self.marks: dict[str, tuple[float, int]] = {}
        self.began = time.monotonic()

    def update(self, name: str | None = None, force: bool = False, **fields) -> None:
        with self.lock:
            if name is None:
                self.status.update(fields)
            else:
                self.status["datasets"].setdefault(name, {}).update(fields)
            if force or time.time() - self.written > 10:
                self.status["updated"] = utc_now()
                with _RETRY_LOCK:
                    self.status["retries"] = dict(RETRY_COUNTS)
                try:
                    write_json(self.path, self.status)
                except RetryError as error:
                    # The status is for watching; a lost write mustn't stop downloads
                    log.error("couldn't write %s: %s", self.path.name, error.last_attempt)
                self.written = time.time()

    def add(self, name: str, files: int, nbytes: int) -> None:
        with self.lock:
            entry = self.status["datasets"][name]
            entry["files_done"] += files
            entry["bytes_done"] += nbytes
        self.update()

    def stream(self, name: str, nbytes: int) -> None:
        """Count bytes as they arrive, before their file is done."""
        with self.lock:
            self.status["datasets"][name]["bytes_streamed"] += nbytes

    def start(self, name: str) -> None:
        self.marks[name] = (time.monotonic(), 0)

    def report(self) -> None:
        """Log a line per dataset still downloading, and one for the run."""
        now = time.monotonic()
        with self.lock:
            datasets = {k: dict(v) for k, v in self.status["datasets"].items()}
        with _RETRY_LOCK:
            retries = sum(RETRY_COUNTS.values())
        active, rate_all, got_all, total_all = 0, 0.0, 0, 0
        for name, d in sorted(datasets.items()):
            if "bytes_todo" not in d:
                continue
            got = d["bytes_before"] + min(d["bytes_streamed"], d["bytes_todo"])
            got_all, total_all = got_all + got, total_all + d["bytes_total"]
            if d.get("state") not in ACTIVE:
                continue
            then, before = self.marks.get(name, (now, 0))
            self.marks[name] = (now, d["bytes_streamed"])
            rate = (d["bytes_streamed"] - before) / max(now - then, 1e-9)
            active, rate_all = active + 1, rate_all + rate
            left = max(0, d["bytes_total"] - got)
            eta = _duration(left / rate) if rate > 0 else "unknown (no bytes this interval)"
            percent = 100 * got / d["bytes_total"] if d["bytes_total"] else 100
            log.info(
                "progress %-8s %s/%s files  %s/%s GB (%.0f%%)  %.1f MB/s  ETA %s%s",
                name,
                f"{d['files_done']:,}",
                f"{d['files_total']:,}",
                _gb(got),
                _gb(d["bytes_total"]),
                percent,
                rate / 1e6,
                eta,
                f"  {d['error_count']} failed" if d.get("error_count") else "",
            )
        if active:
            log.info(
                "progress all      %d working  %s/%s GB  %.1f MB/s  %d retries  %s elapsed  peak memory %s GB",
                active,
                _gb(got_all),
                _gb(total_all),
                rate_all / 1e6,
                retries,
                _duration(now - self.began),
                _gb(peak_memory()),
            )

