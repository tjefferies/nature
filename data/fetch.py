"""Downloading the public datasets onto the raw volume (standard library only)."""

import concurrent.futures
import dataclasses
import datetime as dt
import gzip
import hashlib
import io
import json
import os
import re
import secrets
import shutil
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import volume
from .config import (
    CONTAINER_DISK_GB,
    IMAGE,
    LOG_EVERY_S,
    LOG_FILE_BYTES,
    MAX_GB,
    MOUNT,
    MOUNTS,
    POD_PREFIX,
    PORT,
    RESERVE_GB,
    WRITE_BUFFER,
    parse_years,
)
from .logs import _duration, _gb, log, utc_now
from .net import _single_part_md5, read_url, remote_size, s3_list, stream_to
from .retrying import (
    _RETRY_LOCK,
    DOWNLOAD,
    RETRY_COUNTS,
    IncompleteDownload,
    stop_after_attempt,
    stop_after_delay,
    wait_exponential,
    wait_random,
    wait_retry_after,
)
from .runpod import (
    _fetch_pods,
    _listed,
    _runpod,
    bootstrap,
    choose_cpu,
    create_when_available,
    describe,
    label,
    new_run_id,
    payload_env,
    pod_datasets,
    resolve_volume,
    save_run,
    shown,
    watch,
)
from .status import ACTIVE, Progress
from .volume import STALE_STATUS_S, _finish, _part, read_json, renames_work, write_json

GHCN = "noaa-ghcn-pds"
ISD = "noaa-isd-pds"
USGS_API = "https://api.waterdata.usgs.gov/ogcapi/v1/collections"
# Daily mean discharge, in cubic feet per second
USGS_PARAMETER, USGS_STATISTIC = "00060", "00003"
USGS_RANGE = (2000, 2025)
# A gauge is kept if its record overlaps the range by at least this many years
USGS_MIN_YEARS = 10
# 5 gauges x 26 years of daily values stay under the API's 50,000 rows per page
USGS_PER_REQUEST = 5
USGS_PAGE = 50_000
# The bytes a gauge's gzipped CSV takes, measured on 2026-11-27, for estimates
USGS_BYTES_PER_GAUGE = 64_000
USGS_METADATA = "usgs/time-series-metadata.json.gz"
# The data's total, measured on 2026-11-27, for the volume's size check
EXPECTED_GB = 65

@dataclasses.dataclass(frozen=True)
class Dataset:
    """A source: its years, how hard to press its server, and its provenance."""

    name: str
    title: str
    years: tuple[int, int] | None
    workers: int
    source: str
    citation: str
    terms: str


DATASETS = {
    d.name: d
    for d in (
        Dataset(
            "ghcn",
            "GHCN-Daily, Parquet by year and element",
            None,
            16,
            "https://registry.opendata.aws/noaa-ghcn/",
            "Menne, M. J., et al. (2012). Global Historical Climatology Network - "
            "Daily (GHCN-Daily), Version 3. NOAA National Centers for Environmental "
            "Information. doi:10.7289/V5D21VHZ",
            "https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ncdc%3AC00861",
        ),
        Dataset(
            "usgs",
            "USGS daily mean discharge (00060, 00003)",
            USGS_RANGE,
            2,
            "https://api.waterdata.usgs.gov/",
            "U.S. Geological Survey, Water Data for the Nation. "
            "doi:10.5066/F7P55KJN",
            "https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits",
        ),
        Dataset(
            "isd",
            "ISD-Lite hourly, one tar per year",
            (2000, 2024),
            16,
            "https://registry.opendata.aws/noaa-isd/",
            "NOAA National Centers for Environmental Information. Integrated "
            "Surface Database (ISD), ISD-Lite.",
            "https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database",
        ),
        Dataset(
            "epa",
            "EPA AQS hourly PM2.5 (88101) and ozone (44201)",
            (1980, 2025),
            4,
            "https://aqs.epa.gov/aqsweb/airdata/download_files.html",
            "U.S. Environmental Protection Agency, Air Quality System (AQS) "
            "pre-generated data files.",
            "https://www.epa.gov/outdoor-air-quality-data",
        ),
        Dataset(
            "gridmet",
            "gridMET daily maximum and minimum temperature and precipitation",
            (1979, 2025),
            4,
            "https://www.climatologylab.org/gridmet.html",
            "Abatzoglou, J. T. (2013). Development of gridded surface meteorological "
            "data for ecological applications and modelling. International Journal "
            "of Climatology, 33, 121-131. doi:10.1002/joc.3413",
            "https://www.climatologylab.org/gridmet.html",
        ),
        Dataset(
            "oisst",
            "NOAA OISST v2.1 daily mean sea surface temperature",
            (1982, 2025),
            2,
            "https://psl.noaa.gov/data/gridded/data.noaa.oisst.v2.highres.html",
            "Huang, B., et al. (2021). Improvements of the Daily Optimum "
            "Interpolation Sea Surface Temperature (DOISST) Version 2.1. Journal of "
            "Climate, 34, 2923-2939. doi:10.1175/JCLI-D-20-0166.1. "
            "NOAA OI SST V2 High Resolution data provided by the NOAA PSL, Boulder, "
            "Colorado, USA, from their website at https://psl.noaa.gov",
            "https://psl.noaa.gov/data/data_use_policy.html",
        ),
    )
}


@dataclasses.dataclass
class Item:
    """One file to put on the volume.

    ``rel`` is its path under raw/; ``size`` is None where it's only estimated.
    ``members`` (ISD) are the S3 objects a year's tar holds; ``gauges`` (USGS) are
    the gauges a CSV holds; ``data`` is content already in hand, written as is.
    """

    rel: str
    url: str
    size: int | None
    estimate: int = 0
    members: list | None = None
    gauges: list | None = None
    data: bytes | None = None

    @property
    def expected(self) -> int:
        """The bytes this item should take."""
        return self.size if self.size is not None else self.estimate


# The USGS API: rate limited per hour, so it may ask for long waits
USGS = DOWNLOAD.copy(
    stop=stop_after_attempt(12) | stop_after_delay(6 * 3600),
    wait=wait_retry_after(wait_exponential(multiplier=2, max=600) + wait_random(0, 1)),
)


@USGS
def usgs_get(url: str) -> bytes:
    """GET from the USGS Water Data API, with the API key if there is one."""
    return read_url.__wrapped__(url, _usgs_headers(), timeout=300)


@USGS
def usgs_json(url: str) -> dict:
    """A JSON page from the USGS Water Data API; a page that isn't whole is retried."""
    try:
        return json.loads(read_url.__wrapped__(url, _usgs_headers(), timeout=300))
    except ValueError as error:
        raise IncompleteDownload(f"not whole JSON: {error}") from None


# Listing: what each dataset puts on the volume


def _in_years(year: int, years: tuple[int, int] | None) -> bool:
    return years is None or years[0] <= year <= years[1]


def _years(dataset: Dataset, years: tuple[int, int] | None) -> tuple[int, int]:
    """A dataset's default range, narrowed to ``years``."""
    lo, hi = dataset.years
    if years:
        lo, hi = max(lo, years[0]), min(hi, years[1])
    return lo, hi


def _ghcn_year(rel: str) -> int | None:
    match = re.search(r"YEAR=(\d{4})/", rel)
    return int(match.group(1)) if match else None


def _partition(rel: str) -> str:
    """A GHCN file's year and element directory; a top-level file is its own."""
    return rel.rpartition("/")[0] if _ghcn_year(rel) else rel


def list_ghcn(dataset, years, root: Path | None = None, **_) -> list[Item]:
    """The station and inventory files, and every Parquet file in the year range.

    NOAA rewrites every file daily, and a Parquet file's name changes with it. So
    for each year and element already on the volume, a rerun keeps the listing it
    was downloaded from, and only partitions not yet there come from today's.
    """
    items = []
    for obj in s3_list(GHCN, "", "/"):
        if obj["key"].endswith(".txt") and obj["key"] != "test.txt":
            items.append(_s3_item(GHCN, obj, f"ghcn/{obj['key']}"))
    for obj in s3_list(GHCN, "parquet/by_year/"):
        year = _ghcn_year(obj["key"])
        if year and _in_years(year, years) and obj["bytes"]:
            items.append(_s3_item(GHCN, obj, f"ghcn/{obj['key']}"))
    path = root / "manifest" / "ghcn.json" if root else None
    saved = read_json(path).get("listing", []) if path and path.is_file() else []
    kept = {}
    for entry in saved:
        year = _ghcn_year(entry["rel"])
        if year is None or _in_years(year, years):
            kept.setdefault(_partition(entry["rel"]), []).append(
                Item(entry["rel"], entry["url"], entry["size"])
            )
    fresh = [i for i in items if _partition(i.rel) not in kept]
    return [i for group in kept.values() for i in group] + fresh


def _s3_item(bucket: str, obj: dict, rel: str) -> Item:
    url = f"https://{bucket}.s3.amazonaws.com/{urllib.parse.quote(obj['key'])}"
    return Item(rel, url, obj["bytes"])


# ISD's station list: each station's USAF and WBAN numbers, name and coordinates.
# The ISD-Lite files name a station only by its numbers.
ISD_HISTORY = "isd-history.csv"


def list_isd(dataset, years, **_) -> list[Item]:
    """The station list, and one tar per year of that year's ISD-Lite files."""
    lo, hi = _years(dataset, years)
    history = next(o for o in s3_list(ISD, "", "/") if o["key"] == ISD_HISTORY)

    def year_item(year):
        members = [o for o in s3_list(ISD, f"isd-lite/data/{year}/") if o["bytes"]]
        size = sum(o["bytes"] for o in members)
        # tar adds a 512-byte header per member and pads each to 512 bytes
        estimate = size + len(members) * 1024 + 10240
        url = f"https://{ISD}.s3.amazonaws.com/?prefix=isd-lite/data/{year}/"
        return Item(f"isd/{year}.tar", url, None, estimate, members=members)

    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        tars = [i for i in pool.map(year_item, range(lo, hi + 1)) if i.members]
    return [_s3_item(ISD, history, f"isd/{ISD_HISTORY}"), *tars]


def _sized(urls_and_rels: list[tuple[str, str]], workers: int) -> list[Item]:
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        sizes = list(pool.map(lambda pair: remote_size(pair[0]), urls_and_rels))
    return [
        Item(rel, url, size)
        for (url, rel), size in zip(urls_and_rels, sizes, strict=True)
        if size
    ]


def list_epa(dataset, years, **_) -> list[Item]:
    """The hourly PM2.5 and ozone zips, one per parameter and year."""
    lo, hi = _years(dataset, years)
    base = "https://aqs.epa.gov/aqsweb/airdata"
    pairs = [
        (f"{base}/hourly_{code}_{year}.zip", f"epa/hourly_{code}_{year}.zip")
        for code in ("88101", "44201")
        for year in range(lo, hi + 1)
    ]
    return _sized(pairs, dataset.workers)


def list_gridmet(dataset, years, **_) -> list[Item]:
    """The daily tmmx, tmmn and pr NetCDF files, one per variable and year."""
    lo, hi = _years(dataset, years)
    base = "https://www.northwestknowledge.net/metdata/data"
    pairs = [
        (f"{base}/{var}_{year}.nc", f"gridmet/{var}_{year}.nc")
        for var in ("tmmx", "tmmn", "pr")
        for year in range(lo, hi + 1)
    ]
    return _sized(pairs, dataset.workers)


def list_oisst(dataset, years, **_) -> list[Item]:
    """NOAA PSL's yearly files of daily mean SST."""
    lo, hi = _years(dataset, years)
    base = "https://downloads.psl.noaa.gov/Datasets/noaa.oisst.v2.highres"
    pairs = [
        (f"{base}/sst.day.mean.{year}.nc", f"oisst/sst.day.mean.{year}.nc")
        for year in range(lo, hi + 1)
    ]
    return _sized(pairs, dataset.workers)


def _usgs_headers() -> dict:
    key = os.environ.get("USGS_API_KEY")
    return {"X-Api-Key": key} if key else {}


def usgs_metadata() -> bytes:
    """Every daily-mean-discharge time series' gauge and dates, as the API's JSON."""
    query = {
        "f": "json",
        "skipGeometry": "true",
        "parameter_code": USGS_PARAMETER,
        "statistic_id": USGS_STATISTIC,
        "limit": USGS_PAGE,
        "properties": "monitoring_location_id,begin,end,primary",
    }
    url = f"{USGS_API}/time-series-metadata/items?{urllib.parse.urlencode(query)}"
    features = []
    while url:
        page = usgs_json(url)
        features += page.get("features", [])
        url = next((l["href"] for l in page.get("links", []) if l["rel"] == "next"), None)
    return json.dumps({"features": features}, separators=(",", ":")).encode()


def usgs_gauges(metadata: bytes, lo: int, hi: int) -> list[str]:
    """Gauges whose primary series overlaps lo..hi by USGS_MIN_YEARS, or all of it."""
    start, end = dt.date(lo, 1, 1), dt.date(hi, 12, 31)
    needed = min(USGS_MIN_YEARS * 365, (end - start).days)
    gauges = set()
    for feature in json.loads(metadata)["features"]:
        p = feature["properties"]
        if p.get("primary") != "Primary" or not p.get("begin") or not p.get("end"):
            continue
        begin = max(start, dt.date.fromisoformat(p["begin"][:10]))
        finish = min(end, dt.date.fromisoformat(p["end"][:10]))
        if (finish - begin).days >= needed:
            gauges.add(p["monitoring_location_id"])
    return sorted(gauges)


def list_usgs(dataset, years, gauges: int | None = None, root: Path | None = None, **_):
    """The series metadata, then one gzipped CSV per USGS_PER_REQUEST gauges.

    A rerun reads the metadata already on the volume, so that its gauges, and so
    its batches, stay the same.
    """
    lo, hi = _years(dataset, years)
    if lo > hi:
        return []
    saved = root / "raw" / USGS_METADATA if root else None
    if saved and saved.is_file():
        metadata = gzip.decompress(saved.read_bytes())
    else:
        metadata = usgs_metadata()
    chosen = usgs_gauges(metadata, lo, hi)[:gauges]
    url = f"{USGS_API}/time-series-metadata/items"
    items = [Item(USGS_METADATA, url, None, len(metadata) // 8, data=metadata)]
    for i in range(0, len(chosen), USGS_PER_REQUEST):
        batch = chosen[i : i + USGS_PER_REQUEST]
        url = _usgs_daily_url(batch, lo, hi)
        estimate = USGS_BYTES_PER_GAUGE * len(batch) * (hi - lo + 1) // 26
        items.append(Item(f"usgs/daily/{batch[0]}.csv.gz", url, None, estimate, gauges=batch))
    return items


def _usgs_daily_url(batch: list[str], lo: int, hi: int) -> str:
    query = {
        "f": "csv",
        "skipGeometry": "true",
        "parameter_code": USGS_PARAMETER,
        "statistic_id": USGS_STATISTIC,
        "limit": USGS_PAGE,
        "properties": "monitoring_location_id,time,value,approval_status,qualifier",
        "monitoring_location_id": ",".join(batch),
        "datetime": f"{lo}-01-01/{hi}-12-31",
    }
    return f"{USGS_API}/daily/items?{urllib.parse.urlencode(query)}"


LISTERS = {
    "ghcn": list_ghcn,
    "usgs": list_usgs,
    "isd": list_isd,
    "epa": list_epa,
    "gridmet": list_gridmet,
    "oisst": list_oisst,
}


# Downloading


class HashingWriter:
    """A write-only file that hashes what passes through it, for tarfile."""

    def __init__(self, out):
        self.out, self.sha256, self.offset = out, hashlib.sha256(), 0

    def write(self, data) -> int:
        self.sha256.update(data)
        self.out.write(data)
        self.offset += len(data)
        return len(data)

    def tell(self) -> int:
        return self.offset


def download_file(item: Item, dest: Path, headers: dict | None = None, on_bytes=None) -> dict:
    """Download a URL to dest, through a .part file where the volume renames."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = _part(dest)
    count, digest, meta = stream_to(item.url, part, headers, {}, on_bytes)
    _finish(part, dest)
    return {"url": item.url, "bytes": count, "sha256": digest, **meta}


@DOWNLOAD
def isd_member(url: str, size: int, etag: str) -> bytes:
    """One ISD-Lite file, checked against its listed size and its S3 ETag (an MD5)."""
    data = read_url.__wrapped__(url, timeout=120)
    expected = _single_part_md5(etag)
    if len(data) != size or (expected and hashlib.md5(data).hexdigest() != expected):  # noqa: S324
        raise IncompleteDownload(f"{url}: size or MD5 doesn't match")
    return data


def download_isd_year(item: Item, dest: Path, workers: int, on_bytes=None) -> dict:
    """Write a year's ISD-Lite files into one uncompressed tar, in key order.

    Each member is checked against its S3 ETag (an MD5). The tar's members are
    listed, with their sizes and ETags, in a gzipped index beside it.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)

    def get(obj):
        url = f"https://{ISD}.s3.amazonaws.com/{urllib.parse.quote(obj['key'])}"
        return isd_member(url, obj["bytes"], obj["etag"])

    members = sorted(item.members, key=lambda o: o["key"])
    with (
        open(_part(dest), "wb", buffering=WRITE_BUFFER) as raw,
        concurrent.futures.ThreadPoolExecutor(workers) as pool,
    ):
        writer = HashingWriter(raw)
        with tarfile.open(fileobj=writer, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for obj, data in zip(members, pool.map(get, members), strict=True):
                info = tarfile.TarInfo(obj["key"].removeprefix("isd-lite/data/"))
                info.size = len(data)
                info.mtime = int(
                    dt.datetime.fromisoformat(obj["last_modified"]).timestamp()
                )
                tar.addfile(info, io.BytesIO(data))
                if on_bytes:
                    on_bytes(len(data))
    index = dest.with_name(dest.stem + ".index.json.gz")
    index.write_bytes(
        gzip.compress(json.dumps(members, separators=(",", ":")).encode(), mtime=0)
    )
    _finish(_part(dest), dest)
    return {
        "url": item.url,
        "bytes": writer.offset,
        "sha256": writer.sha256.hexdigest(),
        "members": len(members),
        "index": index.name,
    }


def _rows(csv: bytes) -> int:
    return csv.count(b"\n") - 1


def _for_gauge(url: str, gauge: str) -> str:
    """A batch's URL, asking for one gauge."""
    base, _, query = url.partition("?")
    params = dict(urllib.parse.parse_qsl(query))
    params["monitoring_location_id"] = gauge
    return f"{base}?{urllib.parse.urlencode(params)}"


def download_usgs(item: Item, dest: Path, on_bytes=None) -> dict:
    """A batch of gauges' daily values, as gzipped CSV.

    A batch that fills the API's page (some gauges report more than one daily
    series) is fetched again a gauge at a time, and the gauges' CSVs are joined
    under one header, so the file is still the whole batch.

    Raises:
        RuntimeError: If one gauge alone fills a page.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)

    data = usgs_get(item.url)
    by_gauge = False
    if _rows(data) >= USGS_PAGE:
        parts = []
        for gauge in item.gauges:
            part = usgs_get(_for_gauge(item.url, gauge))
            if _rows(part) >= USGS_PAGE:
                raise RuntimeError(f"{gauge}: {_rows(part)} rows fill a page on their own")
            parts.append(part)
        header, _, first = parts[0].partition(b"\n")
        data = header + b"\n" + first + b"".join(p.partition(b"\n")[2] for p in parts[1:])
        by_gauge = True
        log.info("usgs: %s filled a page; fetched its %d gauges one at a time (%s rows)",
                 item.rel, len(item.gauges), f"{_rows(data):,}")
    rows = _rows(data)
    packed = gzip.compress(data, mtime=0)
    dest.write_bytes(packed)
    if on_bytes:
        on_bytes(len(packed))
    return {
        "url": item.url,
        "bytes": len(packed),
        "sha256": hashlib.sha256(packed).hexdigest(),
        "gauges": item.gauges,
        "rows": rows,
        "by_gauge": by_gauge,
    }


def other_datasets(root: Path, names, run: str) -> dict[str, int]:
    """The bytes each dataset outside this run holds, or will, on the volume.

    For each, the larger of its manifest's total and what a live run (one whose
    status was updated in the last STALE_STATUS_S) plans for it: a run still
    downloading has finished only part of what it will take.
    """
    usage = {}
    for path in (root / "manifest").glob("*.json"):
        if path.stem in DATASETS and path.stem not in names:
            usage[path.stem] = sum(f["bytes"] for f in read_json(path)["files"].values())
    now = dt.datetime.now(dt.UTC)
    for path in (root / "manifest").glob("status-*.json"):
        if path.stem == f"status-{run}":
            continue
        status = read_json(path)
        updated = status.get("updated") or status.get("started")
        live = status.get("state") in ("listing", *ACTIVE) and updated and (
            (now - dt.datetime.fromisoformat(updated)).total_seconds() < STALE_STATUS_S
        )
        for name, d in (status.get("datasets") or {}).items() if live else ():
            if name in DATASETS and name not in names:
                usage[name] = max(usage.get(name, 0), d.get("bytes_total") or 0)
    return usage


def load_manifest(path: Path, dataset: Dataset) -> dict:
    if path.is_file():
        return read_json(path)
    return {
        "dataset": dataset.name,
        "title": dataset.title,
        "source": dataset.source,
        "citation": dataset.citation,
        "terms": dataset.terms,
        "created": utc_now(),
        "files": {},
    }


def fetch_dataset(dataset, items, root: Path, progress: Progress, years) -> None:
    """Download a dataset's missing items, saving its manifest as it goes."""
    raw, manifest_path = root / "raw", root / "manifest" / f"{dataset.name}.json"
    manifest = load_manifest(manifest_path, dataset)
    manifest["years"] = list(_years(dataset, years)) if dataset.years else years
    files = manifest["files"]
    if dataset.name == "ghcn":
        listing = {e["rel"]: e for e in manifest.get("listing", [])}
        listing.update({i.rel: {"rel": i.rel, "url": i.url, "size": i.size} for i in items})
        manifest["listing"] = sorted(listing.values(), key=lambda e: e["rel"])
        write_json(manifest_path, manifest)
    todo = [i for i in items if i.rel not in files or not (raw / i.rel).is_file()]
    pending = {i.rel for i in todo}
    done = [i for i in items if i.rel not in pending]
    before = sum(files[i.rel]["bytes"] for i in done)
    todo_bytes = sum(i.expected for i in todo)
    progress.update(
        dataset.name,
        state="downloading",
        files_total=len(items),
        files_done=len(done),
        bytes_total=todo_bytes + before,
        bytes_done=before,
        bytes_before=before,
        bytes_todo=todo_bytes,
        bytes_streamed=0,
        errors=[],
        force=True,
    )
    progress.start(dataset.name)
    log.info(
        "%s: %s files (%s GB) to download; %s files (%s GB) already on the volume",
        dataset.name,
        f"{len(todo):,}",
        _gb(todo_bytes),
        f"{len(done):,}",
        _gb(before),
    )
    began = time.monotonic()
    lock, saved = threading.Lock(), [time.time()]

    def on_bytes(nbytes):
        progress.stream(dataset.name, nbytes)

    def one(item):
        dest = raw / item.rel
        if dataset.name == "isd" and item.members is not None:
            record = download_isd_year(item, dest, dataset.workers, on_bytes)
        elif item.data is not None:
            packed = gzip.compress(item.data, mtime=0)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(packed)
            on_bytes(len(packed))
            record = {
                "url": item.url,
                "bytes": len(packed),
                "sha256": hashlib.sha256(packed).hexdigest(),
            }
        elif dataset.name == "usgs":
            record = download_usgs(item, dest, on_bytes)
        else:
            record = download_file(item, dest, on_bytes=on_bytes)
        record["downloaded"] = utc_now()
        if record["bytes"] >= LOG_FILE_BYTES:
            members = f", {record['members']:,} files" if "members" in record else ""
            log.info("%s: got %s (%s GB%s)", dataset.name, item.rel, _gb(record["bytes"]), members)
        with lock:
            files[item.rel] = record
            if time.time() - saved[0] > 20:
                write_json(manifest_path, manifest)
                saved[0] = time.time()
        progress.add(dataset.name, 1, record["bytes"])

    # ISD parallelizes inside each year's tar, so its years go one at a time
    workers = 1 if dataset.name == "isd" else dataset.workers
    errors = []
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(one, item): item for item in todo}
        for future in concurrent.futures.as_completed(futures):
            if future.exception():
                errors.append(f"{futures[future].rel}: {future.exception()}"[:300])
                log.error("%s: FAILED %s", dataset.name, errors[-1])
                progress.update(dataset.name, errors=errors[-20:], error_count=len(errors))
    manifest["updated"] = utc_now()
    manifest["complete"] = not errors and len(files) >= len(items)
    manifest["bytes"] = sum(f["bytes"] for f in files.values())
    write_json(manifest_path, manifest)
    progress.update(
        dataset.name,
        state="complete" if manifest["complete"] else "incomplete",
        error_count=len(errors),
        force=True,
    )
    took = time.monotonic() - began
    got = sum(files[i.rel]["bytes"] for i in todo if i.rel in files)
    (log.info if manifest["complete"] else log.error)(
        "%s: %s: %s of %s files, %s GB on the volume; downloaded %s GB in %s (%.1f MB/s)%s",
        dataset.name,
        "COMPLETE" if manifest["complete"] else "INCOMPLETE",
        f"{len(files):,}",
        f"{len(items):,}",
        _gb(manifest["bytes"]),
        _gb(got),
        _duration(took),
        got / max(took, 1e-9) / 1e6,
        f"; {len(errors)} failed (a rerun retries them)" if errors else "",
    )


def plan_items(names, years, gauges=None, root=None, workers=6) -> dict[str, list[Item]]:
    """List every dataset's items, several datasets at a time."""

    def plan(name):
        began = time.monotonic()
        log.info("%s: listing", name)
        items = LISTERS[name](DATASETS[name], years, gauges=gauges, root=root)
        log.info(
            "%s: listed %s files, %s GB, in %s",
            name,
            f"{len(items):,}",
            _gb(sum(i.expected for i in items)),
            _duration(time.monotonic() - began),
        )
        return name, items

    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        return dict(pool.map(plan, names))


def download_all(
    root: Path,
    names,
    years,
    gauges=None,
    max_gb=MAX_GB,
    kind="local",
    run="local",
    log_every=LOG_EVERY_S,
) -> dict:
    """List, check the space, then download the datasets at once (one thread each).

    ``max_gb`` limits everything on the volume, including datasets other runs
    fetched. A global volume is elastic, so its free space means nothing there.
    The status goes to manifest/status-<run>.json, so that runs on other pods
    don't overwrite each other's.
    """
    (root / "manifest").mkdir(parents=True, exist_ok=True)
    volume.RENAMES = renames_work(root)
    progress = Progress(root / "manifest" / f"status-{run}.json")
    progress.update(
        state="listing", datasets_requested=names, root=str(root), renames=volume.RENAMES, force=True
    )
    log.info(
        "run %s: %s%s, onto %s (a %s volume; renames %s)",
        run,
        ", ".join(names),
        f", years {years[0]}-{years[1]}" if years else "",
        root,
        kind,
        "work" if volume.RENAMES else "don't work, so files are written in place",
    )
    stop = threading.Event()
    try:
        plans = plan_items(names, years, gauges, root)
        others = other_datasets(root, names, run)
        existing, new = sum(others.values()), 0
        for name, items in plans.items():
            path = root / "manifest" / f"{name}.json"
            files = read_json(path)["files"] if path.is_file() else {}
            existing += sum(f["bytes"] for f in files.values())
            new += sum(i.expected for i in items if i.rel not in files)
        free = shutil.disk_usage(root).free
        limit = max_gb * 1e9 - RESERVE_GB * 1e9
        progress.update(planned_bytes=new, existing_bytes=existing, free_bytes=free)
        log.info(
            "space: %s GB on the volume or planned by other runs (%s) + %s GB to "
            "download + %d GB reserved, of the %g GB limit%s",
            _gb(existing),
            ", ".join(f"{n} {_gb(b)}" for n, b in sorted(others.items())) or "none",
            _gb(new),
            RESERVE_GB,
            max_gb,
            "" if kind == "global" else f"; {_gb(free)} GB free",
        )
        if existing + new > limit:
            raise RuntimeError(
                f"{new / 1e9:.1f} GB to download, {existing / 1e9:.1f} GB on the volume "
                f"or planned by other runs, and {RESERVE_GB} GB reserved exceed the "
                f"{max_gb:g} GB limit"
            )
        if kind != "global" and new > free:
            raise RuntimeError(
                f"{new / 1e9:.1f} GB to download exceeds the {free / 1e9:.1f} GB free"
            )
        progress.update(state="downloading", force=True)

        def report_every():
            while not stop.wait(log_every):
                progress.report()

        threading.Thread(target=report_every, name="progress", daemon=True).start()
        threads = [
            threading.Thread(
                target=fetch_dataset,
                args=(DATASETS[name], items, root, progress, years),
                name=name,
            )
            for name, items in plans.items()
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        stop.set()
        progress.update(state="done", finished=utc_now(), force=True)
        states = {n: d.get("state") for n, d in progress.status["datasets"].items()}
        with _RETRY_LOCK:
            retries = sum(RETRY_COUNTS.values())
        log.info(
            "run %s done in %s: %s; %d retries",
            run,
            _duration(time.monotonic() - progress.began),
            ", ".join(f"{n} {st}" for n, st in sorted(states.items())),
            retries,
        )
    except Exception as error:  # reported to the laptop through status.json
        stop.set()
        log.exception("run %s FAILED: %s", run, error)
        progress.update(state="failed", error=str(error)[:1000], force=True)
        raise
    return progress.status


def pod_main() -> int:
    """In the pod: serve the manifests, download, then wait to be terminated."""
    from nature.shared.serve import ResultsServer  # shipped in the payload

    mounted = next((Path(p) for p in MOUNTS if os.path.ismount(p)), None)
    # Without a volume, the status still has to reach the laptop
    root = mounted or Path("/tmp/fetch")
    (root / "manifest").mkdir(parents=True, exist_ok=True)
    ResultsServer(root / "manifest", os.environ["FETCH_TOKEN"], PORT).start()
    # An exception that ends a thread reaches the container log, not just stderr
    threading.excepthook = lambda a: log.error(
        "thread %s died", a.thread.name if a.thread else "?", exc_info=(a.exc_type, a.exc_value, a.exc_traceback)
    )
    names = os.environ["FETCH_DATASETS"].split(",")
    years = parse_years(os.environ.get("FETCH_YEARS") or None)
    gauges = int(os.environ["FETCH_GAUGES"]) if os.environ.get("FETCH_GAUGES") else None
    max_gb = float(os.environ.get("FETCH_MAX_GB") or MAX_GB)
    kind = os.environ.get("FETCH_VOLUME_KIND", "network")
    run = os.environ.get("FETCH_RUN", "pod")
    log_every = float(os.environ.get("FETCH_LOG_EVERY") or LOG_EVERY_S)
    log.info("fetch pod for run %s, serving its status on port %d", run, PORT)
    if mounted is None:
        error = f"no volume is mounted at any of {', '.join(MOUNTS)}"
        write_json(root / "manifest" / f"status-{run}.json", {"state": "failed", "error": error})
        log.error("FAILED: %s", error)
    else:
        log.info("the volume is mounted at %s", mounted)
        try:
            download_all(root, names, years, gauges, max_gb, kind, run, log_every)
        except Exception:
            pass  # download_all logged it, and reported it through status.json
    # Only the laptop can terminate the pod; exiting would restart the container,
    # which would list and check everything again
    finished = time.monotonic()
    log.info("finished; waiting for `watch` or `cleanup --run` to terminate this pod")
    while True:
        time.sleep(3600)
        log.info("still waiting to be terminated, %s after finishing", _duration(time.monotonic() - finished))


def pod_body(args, kind, volume, token, compute, run) -> dict:
    """The POST /v2/pods body: CPU (or --gpu), the volume at /data, port 8000.

    The pod's name ends with its datasets, so other runs can tell what it's doing.
    """
    env = {
        "FETCH_TOKEN": token,
        "FETCH_RUN": run,
        "FETCH_DATASETS": ",".join(args.datasets),
        "FETCH_YEARS": args.years or "",
        "FETCH_MAX_GB": str(args.max_gb),
        "FETCH_VOLUME_KIND": kind,
        "FETCH_LOG_EVERY": str(args.log_every),
        **payload_env("fetch-pod"),
    }
    if args.gauges:
        env["FETCH_GAUGES"] = str(args.gauges)
    if os.environ.get("USGS_API_KEY"):
        env["USGS_API_KEY"] = os.environ["USGS_API_KEY"]
    body = {
        "name": f"{POD_PREFIX}{run}-{'-'.join(args.datasets)}".lower(),
        "image": IMAGE,
        "cloud": "SECURE",
        "disk": CONTAINER_DISK_GB,
        "ports": [f"{PORT}/http"],
        "env": env,
        "entrypoint": ["/bin/sh", "-c"],
        "cmd": [bootstrap("fetch-pod")],
        "mounts": {kind: [{"volumeId": volume["id"], "path": MOUNT}]},
        **compute,
    }
    if kind == "network":
        body["dataCenterIds"] = [volume["dataCenter"]]
    return body


def cmd_sizes(args) -> int:
    plans = plan_items(args.datasets, parse_years(args.years), args.gauges)
    total = 0
    print(f"{'dataset':8} {'files':>9} {'GB':>8}")
    for name in args.datasets:
        items = plans[name]
        nbytes = sum(i.expected for i in items)
        total += nbytes
        estimated = " (estimated)" if any(i.size is None for i in items) else ""
        members = sum(len(i.members) for i in items if name == "isd" and i.members)
        extra = f"  ({members:,} files in {len(items) - 1} tars, plus the station list)" if name == "isd" else ""
        if name == "usgs":
            extra = f"  ({sum(len(i.gauges or []) for i in items):,} gauges)"
        print(f"{name:8} {len(items):>9,} {nbytes / 1e9:>8.2f}{estimated}{extra}")
    limit = args.max_gb - RESERVE_GB
    verdict = "fits" if total / 1e9 <= limit else "does NOT fit"
    print(f"{'total':8} {'':>9} {total / 1e9:>8.2f}  {verdict} in {args.max_gb:g} GB "
          f"with {RESERVE_GB} GB kept for prepared files")
    return 0


def cmd_volume(args) -> int:
    launch, client = _runpod()
    kind, volume = resolve_volume(launch, client, args.volume)
    print(f"{kind} volume {volume.get('id')} {volume.get('name')!r}")
    for key in ("size", "dataCenter", "type", "createdAt"):
        if key in volume:
            print(f"  {key}: {volume[key]}")
    need = EXPECTED_GB + RESERVE_GB
    size = volume.get("size")
    if size:
        verdict = "fits" if size >= need else "does NOT fit"
        print(f"  ~{need} GB (the data, measured 2026-11-27, plus the reserve) {verdict} in {size} GB")
    if kind == "global":
        print(
            "  a global volume: elastic, and mountable from a pod in any data center\n"
            f"  this data takes ~{EXPECTED_GB} GB (measured 2026-11-27); with the "
            f"{RESERVE_GB} GB reserve, ~{need} GB of the {MAX_GB} GB limit (--max-gb)"
        )
        return 0
    query = {"include": "GPU_AVAILABILITY,CPU_AVAILABILITY"}
    centers = _listed(client.request("GET", "/catalog/datacenters", query=query), "dataCenters")
    here = next((c for c in centers if c.get("id") == volume.get("dataCenter")), None)
    if not here:
        print(f"  {volume.get('dataCenter')} isn't in Runpod's data center catalog")
        return 1
    cpus = [f"{c['id']} {c['availability']}" for c in here.get("cpuAvailability", [])]
    print(f"  CPU pods there: {', '.join(cpus) or 'none'}")
    gpus = {g["id"]: g.get("availability") for g in here.get("gpuAvailability", [])}
    from nature.shared.common import GPU_TYPES

    for slug, gpu_id in GPU_TYPES.items():
        print(f"  {slug}: {gpus.get(gpu_id, 'not offered')}")
    return 0


def cmd_fetch(args) -> int:
    if args.local:
        root = Path(args.local).expanduser().resolve()
        try:
            status = download_all(
                root,
                args.datasets,
                parse_years(args.years),
                args.gauges,
                args.max_gb,
                log_every=args.log_every,
            )
        except Exception as error:
            raise SystemExit(f"failed: {error}") from None
        print(describe(status))
        return 0 if status["state"] == "done" else 1
    launch, client = _runpod()
    kind, volume = resolve_volume(launch, client, args.volume)
    data_center = volume.get("dataCenter") if kind == "network" else None
    if args.gpu:
        catalog = {g["id"]: g for g in client.gpu_catalog("SECURE", None)}
        price = (catalog.get(args.gpu) or {}).get("price", {}).get("secure")
        compute, what = {"gpu": {"id": args.gpu, "count": 1}}, f"GPU {args.gpu}"
    else:
        flavor, price, availability, vcpus = choose_cpu(client, data_center)
        compute = {"cpu": {"id": flavor, "vcpuCount": vcpus}}
        what = f"CPU {flavor} x{vcpus} ({availability})"
    taken = {name: pod["id"] for pod in _fetch_pods(client) for name in pod_datasets(pod)}
    clash = sorted(set(args.datasets) & set(taken))
    run, token = new_run_id(), secrets.token_urlsafe(24)
    body = pod_body(args, kind, volume, token, compute, run)
    print(f"volume: {kind} {volume['id']}" + (f" in {data_center}" if data_center else ""))
    print(f"pod: {what}, " + (f"${price:.3f}/hour" if price else "price unknown"))
    print(f"datasets: {', '.join(args.datasets)}" + (f"; years {args.years}" if args.years else ""))
    print(f"limit: {args.hours:g} hours, then the pod is terminated and a later fetch resumes")
    if clash:
        pods = ", ".join(f"{n} ({taken[n]})" for n in clash)
        raise SystemExit(f"already being fetched: {pods}. `watch` follows those runs")
    if not args.run:
        print(json.dumps(shown(body), indent=1))
        print("dry run: pass --run to create the pod")
        return 0
    pod_id = create_when_available(launch, client, body, args.wait)["id"]
    record = {
        "run": run,
        "pod_id": pod_id,
        "token": token,
        "datasets": args.datasets,
        "volume": volume["id"],
        "created": utc_now(),
        "hours": args.hours,
        "deadline": time.time() + args.hours * 3600,
    }
    save_run(record)
    if args.detach:
        print(f"{label(record)} created pod {pod_id}, and left it running.\n"
              f"  follow it:  python -m data watch\n"
              f"  check it:   python -m data status")
        return 0
    print(f"{label(record)} created pod {pod_id}. Ctrl-C terminates it "
          "(fetch --detach leaves a pod running instead)", flush=True)
    return watch(launch, client, [record], terminate_on_interrupt=True)





