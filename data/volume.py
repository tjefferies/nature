"""Files on a Runpod volume: JSON that survives torn reads, and writes where renames may not work."""

import json
import logging
import os
import secrets
from pathlib import Path

from .logs import log
from .retrying import (
    RetryError,
    Retrying,
    before_sleep_log,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    wait_fixed,
    wait_random,
)

# Whether the volume renames files; a global volume may not, or may copy instead
RENAMES = True


def renames_work(root: Path) -> bool:
    """Whether a file on root can be renamed over another, as atomic writes need."""
    first, second = root / ".rename-probe", root / ".rename-probe-2"
    try:
        first.write_bytes(b"probe")
        second.write_bytes(b"old")
        os.replace(first, second)
        works = second.read_bytes() == b"probe" and not first.exists()
    except OSError:
        works = False
    for path in (first, second):
        try:
            path.unlink()
        except OSError:
            pass
    return works


def _part(dest: Path) -> Path:
    """Where a file is written before it's complete: beside it, or in place."""
    return dest.with_name(dest.name + ".part") if RENAMES else dest


def _finish(part: Path, dest: Path) -> None:
    if part != dest:
        os.replace(part, dest)


# A write to the volume: a few quick attempts
VOLUME_WRITE = Retrying(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, max=10) + wait_random(0, 1),
    retry=retry_if_exception_type(OSError),
    before_sleep=before_sleep_log(log, logging.WARNING),
)


@VOLUME_WRITE
def write_json(path: Path, value) -> None:
    """Write JSON atomically where the volume renames, so a reader never sees a part.

    Each write gets its own temporary name: on a global volume a rename may still
    be finishing in the background, and a second write under the same temporary
    name could race it.
    """
    if RENAMES:
        tmp = path.with_name(f".{path.name}.{secrets.token_hex(6)}.tmp")
    else:
        tmp = path
    try:
        tmp.write_text(json.dumps(value, indent=1) + "\n")
        _finish(tmp, path)
    finally:
        if tmp != path:
            tmp.unlink(missing_ok=True)


# Re-reading a torn file: its writer replaces it every 10 to 20 seconds
TORN = Retrying(
    stop=stop_after_attempt(8),
    wait=wait_fixed(5) + wait_random(0, 2),
    retry=retry_if_exception_type(ValueError),
    before_sleep=before_sleep_log(log, logging.WARNING),
)
# A status not updated for this long is a run whose pod is gone
STALE_STATUS_S = 600


@TORN
def _read_json_once(path: Path):
    return json.loads(path.read_text())


def read_json(path: Path):
    """JSON from the volume, re-read while another pod is rewriting it.

    On a global volume, a pod can see a file another pod is still writing, even
    though every write here goes to a temporary file that's then renamed: the
    rename is atomic only for the pod that makes it. The writer's next write
    follows within 20 seconds, so a torn read is re-read for about 40 seconds.

    Raises:
        RuntimeError: If the file stays unreadable.
    """
    try:
        return _read_json_once(path)
    except RetryError as error:
        raise RuntimeError(
            f"{path.name} stayed unreadable for {error.state.seconds_since_start:.0f} s "
            f"({error.last_attempt}); is a pod still writing it?"
        ) from None

