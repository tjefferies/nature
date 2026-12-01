"""The pods' logging: to stdout, which is the container log, and to the fits volume.

Runpod shows a pod's stdout as its container log, but only while the pod exists, and
``launch watch`` terminates each worker as it finishes. So each pod also appends its
log to ``<fits>/<run>/logs/`` (``worker-<k>.log``, or ``merge.log``), where it
outlives the pod and its restarts; the merge serves those files, and ``launch fetch``
downloads them.

Each line is one event: a UTC time, the level, the logger and the message. The
benchmark's loggers (``nature.*``) log at INFO, or at BENCH_LOG_LEVEL; other
libraries' (JAX's) only at WARNING and above. Python's warnings are logged too, a
SIGTERM (Runpod stopping the pod) is logged before the pod exits, and a fatal signal
in native code dumps every thread's traceback to stderr, which is the container log
too.
"""

import faulthandler
import logging
import os
import signal
import sys
import time
from pathlib import Path

FORMAT = "%(asctime)sZ %(levelname)-7s %(name)s: %(message)s"
DATE_FORMAT = "%Y-%m-%dT%H:%M:%S"

log = logging.getLogger("nature")

# What setup() changed, for close() to undo
_handlers: list[logging.Handler] = []
_saved: dict = {}


def _attach(handler: logging.Handler) -> None:
    formatter = logging.Formatter(FORMAT, DATE_FORMAT)
    formatter.converter = time.gmtime
    handler.setFormatter(formatter)
    logging.getLogger().addHandler(handler)
    _handlers.append(handler)


def _on_sigterm(signum, frame) -> None:
    log.warning("received SIGTERM (Runpod is stopping the pod); exiting")
    raise SystemExit(128 + signum)


def setup(level: str | None = None) -> None:
    """Log to stdout; call close() to undo it. A second call replaces the first.

    Args:
        level: The benchmark's log level (default: BENCH_LOG_LEVEL, or INFO).
    """
    close()
    root = logging.getLogger()
    _saved["root_level"] = root.level
    _saved["nature_level"] = log.level
    root.setLevel(logging.WARNING)
    _attach(logging.StreamHandler(sys.stdout))
    name = (level or os.environ.get("BENCH_LOG_LEVEL") or "INFO").upper()
    log.setLevel(logging.getLevelNamesMapping().get(name, logging.INFO))
    logging.captureWarnings(True)
    if not faulthandler.is_enabled():
        faulthandler.enable(file=sys.__stderr__)
    try:
        _saved["sigterm"] = signal.signal(signal.SIGTERM, _on_sigterm)
    except ValueError:  # not the main thread
        pass


def to_file(path: Path) -> Path | None:
    """Also append the log to ``path``; the path, or None if it can't be written."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(path, encoding="utf-8")
    except OSError as error:
        log.warning("can't keep a log at %s (%s); logging to stdout only", path, error)
        return None
    _attach(handler)
    return path


def close() -> None:
    """Remove and close the handlers setup() and to_file() added, and restore the rest."""
    root = logging.getLogger()
    for handler in _handlers:
        root.removeHandler(handler)
        handler.close()
    _handlers.clear()
    logging.captureWarnings(False)
    if "root_level" in _saved:
        root.setLevel(_saved.pop("root_level"))
        log.setLevel(_saved.pop("nature_level"))
    if "sigterm" in _saved:
        signal.signal(signal.SIGTERM, _saved.pop("sigterm"))


def duration(seconds: float) -> str:
    """1h02m, 3m05s or 42s."""
    seconds = int(max(0, seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    return f"{minutes}m{secs:02d}s" if minutes else f"{secs}s"
