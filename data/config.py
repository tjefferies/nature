"""Settings shared by the downloads, the transforms and the pods."""

from pathlib import Path

# The repository: this package's parent
REPO_DIR = Path(__file__).resolve().parents[1]
VOLUME_ID = "cmwyj0467000007lb2b2i4632"
# python:3.13-slim, by its multi-platform index digest (resolved 2026-11-27)
IMAGE = (
    "python:3.13-slim@sha256:"
    "7249d5587b78209a006dc4a3b5340678f84ea729239193aa559962cd8c1fce50"
)
POD_PREFIX = "metalog-fetch-"
TRANSFORM_PREFIX = "metalog-transform-"
COPY_PREFIX = "metalog-copy-"
# Every pod these tools start: status, cleanup and the overlap guard see them all
POD_PREFIXES = (POD_PREFIX, TRANSFORM_PREFIX, COPY_PREFIX)
MOUNT = "/data"
# Where the pod looks for the volume: the path asked for, then where Runpod mounts
# a global volume by default (or beside a network volume)
MOUNTS = (MOUNT, "/workspace", "/workspace-global")
PORT = 8000
VCPUS = 4
CONTAINER_DISK_GB = 10
# The most this data may take on the volume, and the room kept for prepared files
MAX_GB = 100
RESERVE_GB = 10
POLL_S = 30
# How often the pod logs each dataset's progress, and the files big enough to log
# one by one (smaller ones show only in the progress lines)
LOG_EVERY_S = 60
LOG_FILE_BYTES = 50_000_000
# The longest a fetch pod runs before `fetch` or `watch` terminates it
HOURS = 24.0
# Pod environment variables never printed or saved
SECRET_ENV = ("FETCH_TOKEN", "POD_TOKEN", "USGS_API_KEY")
CACHE_DIR = Path.home() / ".cache" / "metalog_jax" / "real_world"
RUNS_DIR = CACHE_DIR / "runs"
USER_AGENT = "metalog-jax-real-world-fetch (+https://github.com/tjefferies/metalog_jax)"
CHUNK = 1 << 20
WRITE_BUFFER = 8 << 20

# The datasets, by name; fetch.DATASETS and the transforms use the same names
DATASET_NAMES = ("ghcn", "usgs", "isd", "epa", "gridmet", "oisst")


def parse_years(text: str | None) -> tuple[int, int] | None:
    """A year range from "A-B" or "A"; None for none."""
    if not text:
        return None
    lo, _, hi = text.partition("-")
    return int(lo), int(hi or lo)
TRANSFORM_VCPUS, TRANSFORM_RAM_GB = 8, 32  # transform pods: the default fewest vCPUs and least RAM (GB)
