"""Where things are on the volumes, which raw files a transform reads, and how much memory it may use.

A volume holds, under its root:

    raw/<dataset>/...              the downloads (the raw volume only)
    manifest/<dataset>.json        what was downloaded, with each file's SHA-256
    zarr/<dataset>.zarr            a transformed store (staging and transformed)
    manifest/<dataset>.zarr.json   that store's summary, written last
    manifest/status-<run>.json     a run's status, which the laptop reads

A pod mounts two volumes. Runpod mounts them where the pod asks, or at
/workspace, /workspace-global or /workspace-2, so ``find_mounts`` looks at all of
them: the raw volume is the one with raw/ and manifest/, and a staging or
transformed volume is marked, on first use, with the role and the volume's id.
"""

import concurrent.futures
import dataclasses
import hashlib
import json
import os
import time
from pathlib import Path

from .logs import _duration, _gb, log
from .volume import read_json, write_json

# Where a pod may find its volumes
MOUNT_CANDIDATES = ("/raw", "/staging", "/out", "/data", "/workspace", "/workspace-global", "/workspace-2")
# The file that tells a staging or transformed volume's role and id
# The package was called real_world_data when the volumes were made, and their
# markers keep that name
MARKER = ".real_world_data-volume.json"
# Of the memory available, the share a transform's buffers may use
MEMORY_SHARE = 0.5
HASH_CHUNK = 8 << 20


@dataclasses.dataclass(frozen=True)
class Layout:
    """The paths under one volume's root."""

    root: Path

    def raw(self, dataset: str) -> Path:
        return self.root / "raw" / dataset

    def manifest(self, name: str) -> Path:
        return self.root / "manifest" / f"{name}.json"

    def store(self, dataset: str) -> Path:
        return self.root / "zarr" / f"{dataset}.zarr"

    def summary(self, dataset: str) -> Path:
        return self.manifest(f"{dataset}.zarr")

    def status(self, run: str) -> Path:
        return self.manifest(f"status-{run}")


def _is_raw(path: Path) -> bool:
    return (path / "raw").is_dir() and (path / "manifest").is_dir()


def _marker(path: Path) -> dict:
    try:
        return json.loads((path / MARKER).read_text())
    except (OSError, ValueError):
        return {}


def find_mounts(roles: dict[str, tuple[str, str | None]]) -> dict[str, Path]:
    """Find each role's volume among the mounts.

    Args:
        roles: For each role ("raw", "staging" or "out"), the path the pod asked
            for and the volume's id (None for raw).

    Returns:
        dict: Each role's mount point. A staging or out volume found by
        elimination is marked with its role and id, for later runs.

    Raises:
        RuntimeError: If a role's volume isn't mounted.
    """
    mounts = [Path(p) for p in MOUNT_CANDIDATES if os.path.ismount(p)]
    found: dict[str, Path] = {}
    if "raw" in roles:
        raw = next((m for m in mounts if _is_raw(m)), None)
        if raw is None:
            raise RuntimeError(f"no raw volume (with raw/ and manifest/) among {[str(m) for m in mounts]}")
        found["raw"] = raw
    for role, (asked, volume_id) in roles.items():
        if role == "raw":
            continue
        free = [m for m in mounts if m not in found.values() and not _is_raw(m)]
        by_marker = [m for m in free if _marker(m).get("volume_id") == volume_id]
        if by_marker:
            found[role] = by_marker[0]
        elif Path(asked) in free:
            found[role] = Path(asked)
        elif len(free) == 1:
            found[role] = free[0]
        else:
            raise RuntimeError(f"can't tell which mount is the {role} volume among {[str(m) for m in free]}")
        marker = _marker(found[role])
        if marker and marker.get("volume_id") != volume_id:
            raise RuntimeError(
                f"{found[role]} is marked as volume {marker.get('volume_id')}, not {volume_id}"
            )
        if not marker:
            write_json(found[role] / MARKER, {"role": role, "volume_id": volume_id})
    return found


def _read_int(path: str) -> int | None:
    try:
        text = Path(path).read_text().strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else None


def available_memory() -> int:
    """The bytes this process can still use: the container's limit where there is one.

    /proc/meminfo shows the host's memory inside a container, so the cgroup's
    limit, less what the cgroup already uses, counts first.
    """
    candidates = []
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                candidates.append(int(line.split()[1]) * 1024)
    except OSError:
        pass
    for limit_file, usage_file in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ):
        limit, usage = _read_int(limit_file), _read_int(usage_file)
        if limit and usage is not None and limit < 1 << 60:
            candidates.append(limit - usage)
    if not candidates:  # macOS, for local runs: a third of the machine
        candidates.append(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 3)
    return max(0, min(candidates))


def memory_budget(share: float = MEMORY_SHARE) -> int:
    """The bytes a transform's buffers may take: a share of what's available."""
    return int(available_memory() * share)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


@dataclasses.dataclass(frozen=True)
class Input:
    """One raw file a transform reads."""

    rel: str
    path: Path
    bytes: int
    sha256: str


# Raw files are hashed this many at a time (hashlib releases the GIL, and a global
# volume's per-file latency dominates for small files), with progress this often
VERIFY_THREADS = 8
VERIFY_LOG_S = 60


def _verify(f: "Input") -> "Input":
    if not f.path.is_file() or f.path.stat().st_size != f.bytes:
        raise RuntimeError(f"{f.rel} is missing or not {f.bytes} bytes")
    if sha256_file(f.path) != f.sha256:
        raise RuntimeError(f"{f.rel} doesn't match its SHA-256 in the manifest")
    return f


def inputs(layout: Layout, dataset: str, verify: bool = True) -> tuple[dict, list[Input]]:
    """A dataset's raw manifest and its files, each checked against its SHA-256.

    Raises:
        RuntimeError: If the manifest is missing or incomplete, or a file is missing
            or doesn't match.
    """
    path = layout.manifest(dataset)
    if not path.is_file():
        raise RuntimeError(f"no raw manifest {path}: fetch {dataset} first")
    manifest = read_json(path)
    if not manifest.get("complete"):
        raise RuntimeError(f"{dataset}'s raw manifest isn't complete: fetch {dataset} again")
    files = [
        Input(rel, layout.root / "raw" / rel, record["bytes"], record["sha256"])
        for rel, record in sorted(manifest["files"].items())
    ]
    total = sum(f.bytes for f in files)
    if verify:
        began, done = time.monotonic(), 0
        log.info("%s: checking %d raw files (%s GB) against their SHA-256", dataset, len(files), _gb(total))
        last = began
        with concurrent.futures.ThreadPoolExecutor(VERIFY_THREADS) as pool:
            for n, f in enumerate(pool.map(_verify, files), 1):
                done += f.bytes
                if time.monotonic() - last >= VERIFY_LOG_S:
                    last = time.monotonic()
                    log.info("%s: checked %d/%d raw files (%s/%s GB)", dataset, n, len(files), _gb(done), _gb(total))
        took = time.monotonic() - began
        log.info("%s: all %d match, in %s (%.0f MB/s)", dataset, len(files), _duration(took), done / max(took, 1e-9) / 1e6)
    return manifest, files


def inputs_digest(files: list[Input]) -> str:
    """One SHA-256 for a set of inputs: of their sorted "rel sha256" lines."""
    lines = "".join(f"{f.rel} {f.sha256}\n" for f in sorted(files, key=lambda f: f.rel))
    return hashlib.sha256(lines.encode()).hexdigest()



# A pod that starts this many times for one run stops, rather than restart forever
MAX_STARTS = 3


def count_start(layout: Layout, run: str) -> str | None:
    """Count this start of a run's pod; past MAX_STARTS, the reason to stop.

    Runpod restarts a container that exits or is killed, most often for running out
    of memory. Each start is counted on the volume; once a run has started
    MAX_STARTS times, the pod reports why and waits to be terminated instead of
    looping.
    """
    path = layout.manifest(f"starts-{run}")
    starts = read_json(path).get("starts", []) if path.is_file() else []
    starts.append(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    write_json(path, {"run": run, "starts": starts})
    if len(starts) > MAX_STARTS:
        return (f"this run's pod has started {len(starts)} times; the earlier starts most likely ran out "
                "of memory (see the container log). Stopping instead of starting again")
    if len(starts) > 1:
        log.warning("this run's pod has started %d times; resuming", len(starts))
    return None
