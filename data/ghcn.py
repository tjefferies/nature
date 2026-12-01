"""GHCN-Daily TMAX, TMIN, PRCP, SNOW and SNWD, as ghcn.zarr: dense by station location and month.

One array per element, (location, month, slot): a location is a distinct station
coordinate (stations at the same coordinates share it), a month is a calendar
month of 1750-2025 (2026 is partial and left out), a slot is a day of the month.
Rows with a quality flag (Q_FLAG) are dropped, as is -9999, the missing value.
Values stay as GHCN reports them, int16, with the scale that unpacks them to the
canonical unit:

    TMAX, TMIN   tenths of degC -> degC (scale_factor 0.1)
    PRCP         tenths of mm -> mm (scale_factor 0.1)
    SNOW, SNWD   mm (scale_factor 1)

PRCP, SNOW and SNWD carry read_filter > 0, applied by the reader; their zeros are
stored, and <ELEMENT>_wet counts the days > 0 in each location-month. Where two
stations at one location report the same day, the one with the longer record
(from ghcnd-inventory.txt) wins, and the clash is counted.
"""

import collections
import random
import re

import numpy as np
import polars as pl

from .dense import DenseVariable, scatter
from .layout import Input
from .logs import _gb, log
from .months import DAY_SLOTS, month_index, month_table
from .stations import ghcn_stations, location_columns, locations
from .zarrio import SMOOTH, SPARSE, write_table

FIRST_YEAR, LAST_YEAR = 1750, 2025
FILL = -32768
MISSING = -9999
CHUNK_LOCATIONS = 64
BUFFER_SHARE = 0.6
ELEMENTS = {
    "TMAX": {"long_name": "daily maximum temperature", "units": "degC", "source_units": "tenths of degC", "scale": 0.1},
    "TMIN": {"long_name": "daily minimum temperature", "units": "degC", "source_units": "tenths of degC", "scale": 0.1},
    "PRCP": {"long_name": "daily precipitation", "units": "mm", "source_units": "tenths of mm", "scale": 0.1,
             "read_filter": {"op": ">", "value": 0}},
    "SNOW": {"long_name": "daily snowfall", "units": "mm", "source_units": "mm", "scale": 1.0,
             "read_filter": {"op": ">", "value": 0}},
    "SNWD": {"long_name": "snow depth", "units": "mm", "source_units": "mm", "scale": 1.0,
             "read_filter": {"op": ">", "value": 0}},
}
STATIONS, INVENTORY = "ghcn/ghcnd-stations.txt", "ghcn/ghcnd-inventory.txt"
PARTITION = re.compile(r"ghcn/parquet/by_year/YEAR=(\d{4})/ELEMENT=([A-Z0-9]+)/")
SAMPLES = 200
# Priorities are years of record x RANKS - the station's rank, so ties break by id
RANKS = 10_000_000
SEED = 20261128


def describe() -> dict:
    return {
        "grouping": "element x station location (latitude, longitude) x calendar month; one value per day (31 slots)",
        "filter": "rows with a Q_FLAG dropped; PRCP, SNOW and SNWD > 0 applied by the reader (read_filter), "
        "their zeros stored and counted in <ELEMENT>_wet",
        "units": {e: {"units": v["units"], "source_units": v["source_units"]} for e, v in ELEMENTS.items()},
        "layout": "dense",
    }


def _partition(rel: str) -> tuple[int, str] | None:
    match = PARTITION.match(rel)
    return (int(match.group(1)), match.group(2)) if match else None


def select(files: list[Input], years) -> list[Input]:
    keep = []
    for f in files:
        if f.rel in (STATIONS, INVENTORY):
            keep.append(f)
            continue
        part = _partition(f.rel)
        if part and part[1] in ELEMENTS and FIRST_YEAR <= part[0] <= LAST_YEAR and (not years or years[0] <= part[0] <= years[1]):
            keep.append(f)
    return keep


def _read_year(paths: list, ids: pl.Series | None) -> tuple[pl.DataFrame, int]:
    """One element-year's rows (optionally only some stations), and how many rows it has in all."""
    frame = pl.scan_parquet([str(p) for p in paths]).select("ID", "DATE", "DATA_VALUE", "Q_FLAG")
    total = frame.select(pl.len()).collect().item()
    if ids is not None:
        frame = frame.filter(pl.col("ID").is_in(ids.implode()))
    return frame.collect(), total


def transform(ctx, root, manifest, files: list[Input], resumed: bool) -> None:
    by_rel = {f.rel: f for f in files}
    parts: dict[str, dict[int, list[Input]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for f in files:
        part = _partition(f.rel)
        if part:
            parts[part[1]][part[0]].append(f)
    years = sorted({y for element in parts.values() for y in element})
    first_year, last_year = years[0], years[-1]
    n_months = (last_year - first_year + 1) * 12
    ctx.start("ghcn", len(files), sum(f.bytes for f in files))
    stations = ghcn_stations(by_rel[STATIONS].path, by_rel[INVENTORY].path, list(ELEMENTS))
    table, mapped = locations(stations)
    log.info("ghcn: %s stations at %s locations report these elements", f"{mapped.height:,}", f"{table.height:,}")
    if not (resumed and "location" in root):
        write_table(root, "location", location_columns(table), "location")
        write_table(root, "station", {
            "id": mapped["id"].to_numpy().astype(object),
            "name": mapped["name"].fill_null("").to_numpy().astype(object),
            "location": mapped["location"].to_numpy().astype(np.int32),
        }, "station")
        write_table(root, "months", month_table(first_year, last_year), "month")
    for f in (by_rel[STATIONS], by_rel[INVENTORY]):
        ctx.step("ghcn", f.bytes)
    counts = {}
    for element, spec in ELEMENTS.items():
        if element not in parts:
            log.info("ghcn %s: no files in the years asked for", element)
            continue
        counts[element] = _element(ctx, root, element, spec, parts[element], mapped, table.height, first_year, n_months)
    root.attrs.update({"counts": counts})


def _element(ctx, root, element, spec, by_year, mapped, n_locations, first_year, n_months) -> dict:
    attrs = {
        "long_name": spec["long_name"], "units": spec["units"], "source_units": spec["source_units"],
        "scale_factor": spec["scale"], "add_offset": 0.0, "_FillValue": FILL,
        "slots": "day of the month, 1-31 as 0-30",
    }
    if "read_filter" in spec:
        attrs["read_filter"] = spec["read_filter"]
    variable = DenseVariable(root, element, (n_locations, n_months, DAY_SLOTS), np.int16, FILL, CHUNK_LOCATIONS,
                             attrs, wet="read_filter" in spec, compressor=SPARSE if "read_filter" in spec else SMOOTH)
    year_files = sorted(by_year.items())
    if variable.done:
        log.info("ghcn %s: already written; skipping", element)
        for _, fs in year_files:
            for f in fs:
                ctx.step("ghcn", f.bytes)
        return dict(root[element].attrs.get("counts", {}))
    # The longer record wins; between equal records, the station whose id sorts first
    station_info = mapped.with_row_index("rank").select(
        "id", "location",
        (pl.col(f"priority_{element}").cast(pl.Int64) * RANKS - pl.col("rank").cast(pl.Int64)).alias("priority"),
    )
    blocks = variable.blocks(int(ctx.budget * BUFFER_SHARE))
    totals = collections.Counter()
    rng = random.Random(SEED)
    samples = []
    for b, (lo, hi) in enumerate(blocks):
        in_block = station_info.filter((pl.col("location") >= lo) & (pl.col("location") < hi))
        buffer = variable.buffer(lo, hi)
        log.info("ghcn %s: locations %s-%s (%s stations), a %s GB buffer", element, f"{lo:,}", f"{hi:,}",
                 f"{in_block.height:,}", _gb(buffer.nbytes))
        for year, fs in year_files:
            rows, total = _read_year([f.path for f in fs], in_block["id"])
            if b == 0:
                totals["read"] += total
                known = _read_year([f.path for f in fs], station_info["id"])[0].height
                totals["unknown_station"] += total - known
            totals["quality_flagged"] += rows.filter(pl.col("Q_FLAG").is_not_null()).height
            rows = rows.filter(pl.col("Q_FLAG").is_null())
            totals["missing"] += rows.filter(pl.col("DATA_VALUE") == MISSING).height
            rows = rows.filter(pl.col("DATA_VALUE") != MISSING).join(in_block, left_on="ID", right_on="id")
            if rows.height:
                value = rows["DATA_VALUE"].to_numpy()
                if value.min() < -32767 or value.max() > 32767:
                    raise RuntimeError(f"ghcn {element} {year}: values outside int16: {value.min()}..{value.max()}")
                date = rows["DATE"]
                y = date.str.slice(0, 4).cast(pl.Int32).to_numpy()
                m = date.str.slice(4, 2).cast(pl.Int32).to_numpy()
                d = date.str.slice(6, 2).cast(pl.Int32).to_numpy()
                totals["clashes"] += scatter(buffer, FILL, rows["location"].to_numpy() - lo, month_index(y, m, first_year),
                                             d - 1, value.astype(np.int16), rows["priority"].to_numpy())
                totals["kept"] += rows.height
            for f in fs:
                ctx.step("ghcn", f.bytes // len(blocks), files=int(b == len(blocks) - 1))
        filled = np.flatnonzero(buffer.reshape(-1) != FILL)
        for i in rng.sample(range(len(filled)), min(SAMPLES // len(blocks) + 1, len(filled))):
            loc, rest = divmod(int(filled[i]), n_months * DAY_SLOTS)
            samples.append((lo + loc, *divmod(rest, DAY_SLOTS), int(buffer.reshape(-1)[filled[i]])))
        variable.write(lo, buffer)
        del buffer
    kept_and_clashing = totals["kept"]
    totals["kept"] -= totals["clashes"]
    accounted = totals["kept"] + totals["clashes"] + totals["quality_flagged"] + totals["missing"] + totals["unknown_station"]
    if accounted != totals["read"]:
        raise RuntimeError(f"ghcn {element}: rows don't add up: {dict(totals)}")
    if kept_and_clashing - totals["clashes"] != int(variable.coverage.sum()):
        raise RuntimeError(f"ghcn {element}: kept {totals['kept']:,}, wrote {int(variable.coverage.sum()):,}")
    variable.finish(counts=dict(totals))
    log.info("ghcn %s: %s", element, ", ".join(f"{k} {v:,}" for k, v in totals.items()))
    _check(element, samples, by_year, station_info, first_year)
    return dict(totals)


def _check(element, samples, by_year, station_info, first_year) -> None:
    """Each sampled slot holds its highest-priority station's raw value for that day."""
    by_location = station_info.group_by("location").agg("id", "priority")
    lookup = {row[0]: dict(zip(row[1], row[2], strict=True)) for row in by_location.iter_rows()}
    wanted = collections.defaultdict(list)
    for loc, month, slot, stored in samples:
        year, mon = first_year + month // 12, month % 12 + 1
        wanted[year].append((loc, f"{year:04d}{mon:02d}{slot + 1:02d}", stored))
    for year, items in wanted.items():
        ids = pl.Series([i for loc, _, _ in items for i in lookup[loc]])
        rows, _ = _read_year([f.path for f in by_year[year]], ids)
        rows = rows.filter(pl.col("Q_FLAG").is_null() & (pl.col("DATA_VALUE") != MISSING))
        index = {(r[0], r[1]): r[2] for r in rows.select("ID", "DATE", "DATA_VALUE").iter_rows()}
        for loc, date, stored in items:
            candidates = [(p, index[(i, date)]) for i, p in lookup[loc].items() if (i, date) in index]
            best = max(p for p, _ in candidates)
            if stored not in [v for p, v in candidates if p == best]:
                raise RuntimeError(f"ghcn {element}: location {loc} on {date} is {stored}; raw {candidates}")
    log.info("ghcn %s: %d random days match their stations' raw rows", element, len(samples))
