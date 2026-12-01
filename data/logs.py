"""Logging to stdout, which is a pod's container log, in UTC; and small formatters."""

import datetime as dt
import logging
import sys
import time

# Logging: to stdout, which is the pod's container log, in UTC

log = logging.getLogger("fetch")


def setup_logging() -> None:
    """One line per event: a UTC time, the level and the message."""
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter("%(asctime)sZ %(levelname)-7s %(message)s", "%Y-%m-%dT%H:%M:%S")
    formatter.converter = time.gmtime
    handler.setFormatter(formatter)
    log.handlers[:] = [handler]
    log.setLevel(logging.INFO)
    log.propagate = False


def _gb(nbytes: float) -> str:
    return f"{nbytes / 1e9:,.2f}"


def _duration(seconds: float) -> str:
    """1h02m, 3m05s or 42s."""
    seconds = int(max(0, seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    return f"{minutes}m{secs:02d}s" if minutes else f"{secs}s"


def utc_now() -> str:
    """The current UTC time, to the second, in ISO 8601."""
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")

