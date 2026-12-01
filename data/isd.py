"""ISD-Lite hourly air temperature, as isd.zarr: dense by station location and local solar month.

One array, air_temperature (location, month, slot): a location is a distinct
station coordinate (from isd-history.csv; stations at the same coordinates share
it), a month is a calendar month of 2000-2024 in local solar time, a slot is an
hour of the month ((day - 1) * 24 + hour, 744). ISD-Lite's times are UTC; local
solar time is UTC + round(longitude / 15) hours, since ISD has no time-zone field.
Values stay int16 tenths of degC, with scale_factor 0.1, so they unpack to degC.

Dropped, and counted: -9999 (missing), stations without real coordinates, local
months outside 2000-2024 (the first and last hours shifted across the ends), and
clashes, where two stations at one location report the same hour (the station
with the longer record wins).
"""

import collections
import concurrent.futures
import gzip
import json
import random
import tarfile

import numpy as np
import polars as pl

from .dense import DenseVariable, scatter
from .layout import Input
from .logs import _gb, log
from .months import (
    HOUR_SLOTS,
    HOURS_PER_DAY,
    calendar,
    hours_since_epoch,
    month_index,
    month_table,
    solar_offset_hours,
)
from .stations import isd_stations, location_columns, locations
from .zarrio import SMOOTH, write_table

FIRST_YEAR, LAST_YEAR = 2000, 2024
FILL = -32768
MISSING = -9999
LINE = 62  # 61 characters and a newline
CHUNK_LOCATIONS = 32
BUFFER_SHARE = 0.6
HISTORY = "isd/isd-history.csv"
PARSERS = 8
SAMPLES = 200
SEED = 20261128
RANKS = 10_000_000


def describe() -> dict:
    return {
        "grouping": "station location (latitude, longitude) x calendar month in local solar time "
        "(UTC + round(longitude / 15) h); one value per hour (744 slots)",
        "filter": "none; -9999 dropped",
        "units": {"air_temperature": {"units": "degC", "source_units": "tenths of degC"}},
        "layout": "dense",
    }


def _tar_year(rel: str) -> int | None:
    name = rel.rsplit("/", 1)[-1]
    return int(name.removesuffix(".tar")) if name.endswith(".tar") and name[:4].isdigit() else None


def select(files: list[Input], years) -> list[Input]:
    keep = []
    for f in files:
        year = _tar_year(f.rel)
        if f.rel == HISTORY or (year and FIRST_YEAR <= year <= LAST_YEAR and (not years or years[0] <= year <= years[1])):
            keep.append(f)
    return keep


def parse(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    """An ISD-Lite file's UTC hours (since 1970) and temperatures (tenths of degC; -9999 missing)."""
    if not data:
        return np.zeros(0, np.int64), np.zeros(0, np.int16)
    if len(data) % LINE:
        raise ValueError(f"{len(data)} bytes isn't a whole number of {LINE}-byte lines")
    lines = np.frombuffer(data, np.uint8).reshape(-1, LINE)

    def field(a, b):
        return np.ascontiguousarray(lines[:, a:b]).view(f"S{b - a}").ravel().astype(np.int64)

    hours = hours_since_epoch(field(0, 4), field(5, 7), field(8, 10), field(11, 13))
    return hours, field(13, 19).astype(np.int16)


def _member_station(name: str) -> str:
    usaf, wban = name.rsplit("/", 1)[-1].split("-")[:2]  # 2024/010010-99999-2024.gz
    return f"{usaf}-{wban}"


def _read_tar(path, stations: dict) -> tuple[dict, collections.Counter]:
    """A year's observations of known stations, by station; and what was dropped."""
    counts = collections.Counter()
    found = {}

    def one(item):
        name, raw = item
        try:
            return name, parse(gzip.decompress(raw))
        except (OSError, EOFError, ValueError):  # NOAA's bucket holds a few non-ISD files, such as HTML
            return name, None

    with tarfile.open(path) as tar:
        members = [(m.name, tar.extractfile(m).read()) for m in tar.getmembers() if m.isfile()]
    with concurrent.futures.ThreadPoolExecutor(PARSERS) as pool:
        for name, parsed in pool.map(one, members):
            if parsed is None:
                counts["unreadable_files"] += 1
                log.warning("isd: %s isn't a gzipped ISD-Lite file; skipped", name)
                continue
            hours, temp = parsed
            station = _member_station(name)
            counts["read"] += len(temp)
            if station not in stations:
                counts["unknown_station"] += len(temp)
                continue
            found.setdefault(station, []).append((hours, temp))
    return found, counts


def transform(ctx, root, manifest, files: list[Input], resumed: bool) -> None:
    history = next(f for f in files if f.rel == HISTORY)
    tars = {_tar_year(f.rel): f for f in files if _tar_year(f.rel)}
    first_year, last_year = min(tars), max(tars)
    n_months = (last_year - first_year + 1) * 12
    ctx.start("isd", len(files), sum(f.bytes for f in files))
    stations, unplaceable = isd_stations(history.path)
    present = set()
    for year, f in sorted(tars.items()):
        index = f.path.with_name(f"{year}.index.json.gz")  # written by the fetch beside each tar
        if index.is_file():
            names = [m["key"] for m in json.loads(gzip.decompress(index.read_bytes()))]
        else:  # no index: list the tar itself, which reads all of it
            with tarfile.open(f.path) as tar:
                names = tar.getnames()
        present.update(_member_station(n) for n in names if n.endswith(".gz"))
        log.info("isd: %d stations listed through %d", len(present), year)
    stations = stations.filter(pl.col("id").is_in(list(present)))
    table, mapped = locations(stations)
    mapped = mapped.with_row_index("rank").with_columns(
        (pl.col("priority").cast(pl.Int64) * RANKS - pl.col("rank").cast(pl.Int64)).alias("priority")
    )
    log.info("isd: %s stations at %s locations; %s in the history without real coordinates",
             f"{mapped.height:,}", f"{table.height:,}", f"{unplaceable:,}")
    if not (resumed and "location" in root):
        write_table(root, "location", location_columns(table), "location")
        write_table(root, "station", {
            "id": mapped["id"].to_numpy().astype(object),
            "name": mapped["name"].to_numpy().astype(object),
            "location": mapped["location"].to_numpy().astype(np.int32),
        }, "station")
        write_table(root, "months", month_table(first_year, last_year), "month")
    ctx.step("isd", history.bytes)
    attrs = {
        "long_name": "air temperature", "units": "degC", "source_units": "tenths of degC",
        "scale_factor": 0.1, "add_offset": 0.0, "_FillValue": FILL,
        "slots": "hour of the month in local solar time, (day - 1) * 24 + hour",
    }
    variable = DenseVariable(root, "air_temperature", (table.height, n_months, HOUR_SLOTS), np.int16, FILL,
                             CHUNK_LOCATIONS, attrs, compressor=SMOOTH)
    if variable.done:
        log.info("isd air_temperature: already written; skipping")
        return
    info = {row[0]: row[1:] for row in mapped.select("id", "location", "priority", "longitude").iter_rows()}
    blocks = variable.blocks(int(ctx.budget * BUFFER_SHARE))
    totals = collections.Counter(unplaceable_stations=unplaceable)
    rng = random.Random(SEED)
    samples = []
    for b, (lo, hi) in enumerate(blocks):
        block = {s: v for s, v in info.items() if lo <= v[0] < hi}
        buffer = variable.buffer(lo, hi)
        log.info("isd: locations %s-%s (%s stations), a %s GB buffer", f"{lo:,}", f"{hi:,}", f"{len(block):,}", _gb(buffer.nbytes))
        for year, f in sorted(tars.items()):
            found, counts = _read_tar(f.path, info)
            if b == 0:
                totals.update(counts)
            loc, month, slot, value, priority = [], [], [], [], []
            for station, parts in found.items():
                if station not in block:
                    continue
                location, rank, longitude = block[station]
                hours = np.concatenate([p[0] for p in parts])
                temp = np.concatenate([p[1] for p in parts])
                present_ = temp != MISSING
                totals["missing"] += int((~present_).sum())
                hours, temp = hours[present_], temp[present_]
                y, m, d, h = calendar(hours + solar_offset_hours(longitude))
                inside = (y >= first_year) & (y <= last_year)
                totals["outside_months"] += int((~inside).sum())
                loc.append(np.full(inside.sum(), location - lo))
                month.append(month_index(y[inside], m[inside], first_year))
                slot.append((d[inside] - 1) * HOURS_PER_DAY + h[inside])
                value.append(temp[inside])
                priority.append(np.full(inside.sum(), rank))
            if loc:
                offered = int(sum(len(v) for v in value))
                clashes = scatter(buffer, FILL, np.concatenate(loc), np.concatenate(month), np.concatenate(slot),
                                  np.concatenate(value), np.concatenate(priority))
                totals["clashes"] += clashes
                totals["kept"] += offered - clashes
            ctx.step("isd", f.bytes // len(blocks), files=int(b == len(blocks) - 1))
            log.info("isd %d: %s observations so far", year, f"{totals['kept']:,}")
        filled = np.flatnonzero(buffer.reshape(-1) != FILL)
        for i in rng.sample(range(len(filled)), min(SAMPLES // len(blocks) + 1, len(filled))):
            location, rest = divmod(int(filled[i]), n_months * HOUR_SLOTS)
            samples.append((lo + location, *divmod(rest, HOUR_SLOTS), int(buffer.reshape(-1)[filled[i]])))
        variable.write(lo, buffer)
        del buffer
    accounted = totals["kept"] + totals["clashes"] + totals["missing"] + totals["outside_months"] + totals["unknown_station"]
    if accounted != totals["read"]:
        raise RuntimeError(f"isd: observations don't add up: {dict(totals)}")
    if totals["kept"] != int(variable.coverage.sum()):
        raise RuntimeError(f"isd: kept {totals['kept']:,}, wrote {int(variable.coverage.sum()):,}")
    variable.finish(counts=dict(totals))
    root.attrs.update({"counts": dict(totals)})
    log.info("isd air_temperature: %s", ", ".join(f"{k} {v:,}" for k, v in totals.items()))
    _check(samples, tars, mapped, first_year)


def _check(samples, tars, mapped, first_year) -> None:
    """Each sampled slot holds its highest-priority station's raw observation for that hour."""
    by_location = collections.defaultdict(list)
    for station, location, priority, longitude in mapped.select("id", "location", "priority", "longitude").iter_rows():
        by_location[location].append((priority, station, int(solar_offset_hours(longitude))))
    # For each sample, the UTC hour each of its location's stations would have reported
    wanted = collections.defaultdict(set)
    plans = []
    for location, month, slot, stored in samples:
        year, mon = first_year + month // 12, month % 12 + 1
        day, hour = divmod(slot, HOURS_PER_DAY)
        local = int(hours_since_epoch(year, mon, day + 1, hour))
        keys = [(p, s, local - offset) for p, s, offset in by_location[location]]
        for _, s, utc in keys:
            wanted[s].add(utc)
        plans.append((location, year, mon, slot, stored, keys))
    observed = {}
    for f in tars.values():
        with tarfile.open(f.path) as tar:
            for m in tar.getmembers():
                station = _member_station(m.name) if m.isfile() else None
                if station not in wanted:
                    continue
                hours, temp = parse(gzip.decompress(tar.extractfile(m).read()))
                hit = np.isin(hours, list(wanted[station])) & (temp != MISSING)
                observed.update(zip(((station, h) for h in hours[hit].tolist()), temp[hit].tolist(), strict=True))
    for location, year, mon, slot, stored, keys in plans:
        candidates = [(p, observed[(s, utc)]) for p, s, utc in keys if (s, utc) in observed]
        best = max(p for p, _ in candidates)
        if stored != next(v for p, v in candidates if p == best):
            raise RuntimeError(f"isd: location {location}, {year}-{mon:02d} slot {slot} is {stored}; raw {candidates}")
    log.info("isd air_temperature: %d random hours match their stations' raw observations", len(samples))
