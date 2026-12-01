"""EPA AQS hourly PM2.5 and ozone, as epa.zarr: one ragged group per location and month.

A group pools every value reported at one location (latitude, longitude) in one
local calendar month: every monitor and instrument (POC) there, and every hour.
Values of 0 or less are dropped when writing, and each group counts them in
``dropped``. Ozone is converted from ppm to ppb (x 1000); the source reports it to
0.001 ppm, so its values are whole ppb.

The store:

    pm25/, ozone/           one group per parameter, in the ragged layout (see ragged.py):
        values              float32, in the parameter's units (pm25: ug/m3, ozone: ppb)
        time                int32, hours since 1970-01-01T00 UTC (from Date GMT and Time GMT)
        monitor             int32, an index into monitors/
        offsets, group/{location, year, month, count, dropped}
        location/{latitude, longitude, monitors, first_group, groups}
        monitors/{id, location, datum, method}
    months/{year, month}    the month index's year and calendar month
"""

import collections
import random
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import polars as pl

from .layout import Input
from .logs import _gb, log
from .months import month_table
from .ragged import RaggedWriter
from .zarrio import write_table

FIRST_YEAR, LAST_YEAR = 1980, 2025
PARAMETERS = {
    "88101": {
        "name": "pm25",
        "title": "PM2.5 - Local Conditions",
        "source_units": "Micrograms/cubic meter (LC)",
        "units": "ug/m3",
        "factor": 1.0,
    },
    "44201": {
        "name": "ozone",
        "title": "Ozone",
        "source_units": "Parts per million",
        "units": "ppb",
        "factor": 1000.0,
    },
}
# The columns read, all as text but the coordinates and the measurement
COLUMNS = {
    "State Code": pl.Utf8,
    "County Code": pl.Utf8,
    "Site Num": pl.Utf8,
    "POC": pl.Utf8,
    "Latitude": pl.Float64,
    "Longitude": pl.Float64,
    "Datum": pl.Utf8,
    "Date Local": pl.Utf8,
    "Date GMT": pl.Utf8,
    "Time GMT": pl.Utf8,
    "Sample Measurement": pl.Float64,
    "Units of Measure": pl.Utf8,
    "Method Code": pl.Utf8,
}
# A converted value this close to a whole number is that number
WHOLE = 1e-6
SEED = 20261128
# Memory a value takes while its shard is read, sorted and written: 19 bytes of
# columns, several times over
BYTES_PER_ROW = 120
COPY_CHUNK = 8 << 20


def describe() -> dict:
    return {
        "grouping": "parameter x location (latitude, longitude) x local calendar month; "
        "every monitor, POC and hour at the location pooled",
        "filter": "values <= 0 dropped when writing, counted per group in `dropped`",
        "units": {p["name"]: {"units": p["units"], "source_units": p["source_units"]} for p in PARAMETERS.values()},
        "layout": "ragged",
        "first_year": FIRST_YEAR,
        "last_year": LAST_YEAR,
    }


def _code_year(rel: str) -> tuple[str, int]:
    stem = rel.rsplit("/", 1)[-1].removesuffix(".zip")  # hourly_88101_2024
    _, code, year = stem.split("_")
    return code, int(year)


def select(files: list[Input], years) -> list[Input]:
    keep = []
    for f in files:
        code, year = _code_year(f.rel)
        if code in PARAMETERS and FIRST_YEAR <= year <= LAST_YEAR and (not years or years[0] <= year <= years[1]):
            keep.append(f)
    return keep


# The columns kept from a year, once the monitor, month, hour and value are derived
KEPT = ["Latitude", "Longitude", "monitor", "year", "month", "time", "value", "whole", "Datum", "Method Code"]
PRESENT = (pl.col("Sample Measurement").is_not_null() & pl.col("Latitude").is_not_null()
           & pl.col("Longitude").is_not_null())


def read_zip(path, factor: float, where=None) -> tuple[pl.DataFrame, int, set]:
    """One of EPA's zips, as the rows with a measurement and coordinates, derived.

    The CSV (2.4 GB for a recent year) is unzipped to a temporary file and run
    through polars' streaming engine, so only the derived columns are ever whole
    in memory.

    Returns:
        tuple: The rows (KEPT's columns), how many rows the CSV has, and its units.
    """
    with zipfile.ZipFile(path) as archive, tempfile.TemporaryDirectory(prefix="epa-") as tmp:
        (member,) = archive.namelist()
        csv = Path(tmp) / "hourly.csv"
        with archive.open(member) as src, open(csv, "wb") as dest:
            shutil.copyfileobj(src, dest, COPY_CHUNK)
        scan = pl.scan_csv(csv, schema_overrides=COLUMNS, infer_schema=False).select(list(COLUMNS))
        stats = scan.select(
            pl.len().alias("rows"), pl.col("Units of Measure").drop_nulls().unique().implode().alias("units")
        ).collect(engine="streaming")
        rows = _prepare(scan.filter(PRESENT), factor)
        if where is not None:
            rows = rows.filter(where)
        rows = rows.select(KEPT).collect(engine="streaming")
    return rows, int(stats["rows"][0]), set(stats["units"][0].to_list())


def _prepare(df, factor: float):
    """Add the monitor, local year and month, UTC hour and converted value (eager or lazy)."""
    value = pl.col("Sample Measurement") * factor
    return df.with_columns(
        monitor=pl.concat_str(["State Code", "County Code", "Site Num", "POC"], separator="-"),
        year=pl.col("Date Local").str.slice(0, 4).cast(pl.Int16),
        month=pl.col("Date Local").str.slice(5, 2).cast(pl.Int8),
        time=(
            pl.concat_str(["Date GMT", "Time GMT"], separator=" ")
            .str.to_datetime("%Y-%m-%d %H:%M", time_unit="ms")
            .dt.epoch("s")
            // 3600
        ).cast(pl.Int32),
        value=pl.when((value - value.round(0)).abs() <= WHOLE).then(value.round(0)).otherwise(value),
        whole=(value - value.round(0)).abs() <= WHOLE,
    )


class _Ids:
    """Dense integer ids for keys seen across years, as a polars lookup."""

    def __init__(self):
        self.ids: dict = {}

    def lookup(self, keys: pl.DataFrame) -> pl.DataFrame:
        names = keys.columns
        # Sorted, so that the same inputs always get the same ids
        rows = keys.unique().sort(names).rows()
        for row in rows:
            self.ids.setdefault(row if len(row) > 1 else row[0], len(self.ids))
        ids = [self.ids[row if len(row) > 1 else row[0]] for row in rows]
        columns = {name: [row[i] for row in rows] for i, name in enumerate(names)}
        return pl.DataFrame({**columns, "id": ids}, schema={**keys.schema, "id": pl.Int32})


def _parameter(ctx, root, code: str, files: list[Input]) -> dict:
    spec = PARAMETERS[code]
    name = spec["name"]
    locations, monitors = _Ids(), _Ids()
    datums, methods = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    monitor_location: dict[int, int] = {}
    dropped_parts = []
    per_location = collections.Counter()
    totals = collections.Counter()
    spill = tempfile.TemporaryDirectory(prefix=f"epa-{name}-")
    parts = []
    for f in sorted(files, key=lambda f: _code_year(f.rel)[1]):
        df, n_rows, units = read_zip(f.path, spec["factor"])
        if not units <= {spec["source_units"]}:
            raise RuntimeError(f"{f.rel}: units {sorted(units)}, not {spec['source_units']!r}")
        totals["read"] += n_rows
        totals["missing"] += n_rows - df.height
        totals["not_whole"] += int((~df["whole"]).sum()) if spec["factor"] != 1.0 else 0
        df = df.join(
            locations.lookup(df.select("Latitude", "Longitude")).rename({"id": "loc"}),
            on=["Latitude", "Longitude"],
        )
        df = df.join(monitors.lookup(df.select("monitor")).rename({"id": "mon"}), on="monitor")
        for mon, loc, datum, method in df.select("mon", "loc", "Datum", "Method Code").unique().rows():
            monitor_location.setdefault(mon, loc)
            datums[mon][datum] += 1
            methods[mon][method] += 1
        positive = pl.col("value") > 0
        dropped_parts.append(
            df.filter(~positive).group_by("loc", "year", "month").agg(pl.len().cast(pl.Int32).alias("dropped"))
        )
        kept = df.filter(positive).select(
            pl.col("loc"), pl.col("mon"), "year", "month", "time", pl.col("value").cast(pl.Float32)
        )
        totals["kept"] += kept.height
        totals["dropped"] += df.height - kept.height
        # Each year goes to disk, so that only one location shard is ever whole in memory
        part = Path(spill.name) / f"{_code_year(f.rel)[1]}.parquet"
        kept.write_parquet(part, compression="zstd")
        parts.append(part)
        per_location.update(dict(kept.group_by("loc").len().iter_rows()))
        log.info(
            "epa %s %s: %s rows, %s kept, %s dropped (<= 0), %s missing",
            name, _code_year(f.rel)[1], f"{n_rows:,}", f"{kept.height:,}",
            f"{df.height - kept.height:,}", f"{n_rows - df.height:,}",
        )
        del kept, df
        ctx.step("epa", f.bytes)
    if totals["read"] != totals["missing"] + totals["kept"] + totals["dropped"]:
        raise RuntimeError(f"epa {name}: rows don't add up: {dict(totals)}")
    n_locations = len(locations.ids)
    group = root.require_group(name)
    writer = RaggedWriter(
        group, totals["kept"], {"values": np.float32, "time": np.int32, "monitor": np.int32},
        value_attributes={
            "values": {"units": spec["units"], "source_units": spec["source_units"], "factor": spec["factor"]},
            "time": {"units": "hours since 1970-01-01T00:00Z"},
        },
    )
    group_parts = []
    shards = _shards(per_location, n_locations, max(1, ctx.budget // BYTES_PER_ROW))
    for i, (lo, hi) in enumerate(shards):
        data = (
            pl.scan_parquet(parts).filter((pl.col("loc") >= lo) & (pl.col("loc") < hi)).collect()
            .sort("loc", "year", "month", "time", "mon")
        )
        writer.append({
            "values": data["value"].to_numpy(),
            "time": data["time"].to_numpy(),
            "monitor": data["mon"].to_numpy(),
        })
        group_parts.append(
            data.group_by("loc", "year", "month", maintain_order=True).agg(pl.len().cast(pl.Int32).alias("count"))
        )
        log.info("epa %s: wrote locations %s-%s (%s values), shard %d of %d",
                 name, f"{lo:,}", f"{hi:,}", f"{data.height:,}", i + 1, len(shards))
        del data
    spill.cleanup()
    groups = pl.concat(group_parts) if group_parts else pl.DataFrame(
        schema={"loc": pl.Int32, "year": pl.Int16, "month": pl.Int8, "count": pl.Int32})
    dropped = pl.concat(dropped_parts).group_by("loc", "year", "month").agg(pl.col("dropped").sum())
    groups = groups.join(dropped, on=["loc", "year", "month"], how="left", maintain_order="left").with_columns(
        pl.col("dropped").fill_null(0))
    only_dropped = dropped.join(groups, on=["loc", "year", "month"], how="anti").height
    writer.finish(
        {
            "location": groups["loc"].to_numpy(),
            "year": groups["year"].to_numpy(),
            "month": groups["month"].to_numpy().astype(np.uint8),
            "count": groups["count"].to_numpy(),
            "dropped": groups["dropped"].to_numpy(),
        },
        n_locations,
    )
    by_location = collections.Counter(monitor_location.values())
    coords = sorted(locations.ids.items(), key=lambda kv: kv[1])
    write_table(
        group,
        "location",
        {
            "latitude": np.array([k[0] for k, _ in coords], np.float64),
            "longitude": np.array([k[1] for k, _ in coords], np.float64),
            "monitors": np.array([by_location[i] for _, i in coords], np.int16),
        },
        "location",
    )
    ids = sorted(monitors.ids.items(), key=lambda kv: kv[1])
    write_table(
        group,
        "monitors",
        {
            "id": np.array([k for k, _ in ids], dtype=object),
            "location": np.array([monitor_location[i] for _, i in ids], np.int32),
            "datum": np.array([datums[i].most_common(1)[0][0] or "" for _, i in ids], dtype=object),
            "method": np.array([methods[i].most_common(1)[0][0] or "" for _, i in ids], dtype=object),
        },
        "monitors",
    )
    counts = {
        **{k: int(v) for k, v in totals.items()},
        "groups": groups.height,
        "groups_all_dropped": only_dropped,
        "locations": len(locations.ids),
        "monitors": len(monitors.ids),
    }
    group.attrs.update({
        "parameter_code": code,
        "parameter": spec["title"],
        "units": spec["units"],
        "source_units": spec["source_units"],
        "filter": "values <= 0 dropped when writing",
        "counts": counts,
        "complete": True,
    })
    log.info(
        "epa %s: %s groups at %s locations from %s monitors; %s values kept (%s GB as float32)",
        name, f"{groups.height:,}", f"{len(locations.ids):,}", f"{len(monitors.ids):,}",
        f"{totals['kept']:,}", _gb(totals["kept"] * 4),
    )
    _check(group, files, spec)
    return counts


def _shards(per_location: collections.Counter, n_locations: int, rows: int) -> list[tuple[int, int]]:
    """Runs of locations, each with at most about ``rows`` values (at least one location each)."""
    shards, lo, held = [], 0, 0
    for loc in range(n_locations):
        if held and held + per_location[loc] > rows:
            shards.append((lo, loc))
            lo, held = loc, 0
        held += per_location[loc]
    if n_locations:
        shards.append((lo, n_locations))
    return shards


def _check(group, files: list[Input], spec: dict) -> None:
    """Compare one random group with its rows, re-read from the raw zip."""
    rng = random.Random(SEED)
    g = rng.randrange(group["group/count"].shape[0])
    year, month = int(group["group/year"][g]), int(group["group/month"][g])
    loc = int(group["group/location"][g])
    lat, lon = float(group["location/latitude"][loc]), float(group["location/longitude"][loc])
    lo, hi = int(group["offsets"][g]), int(group["offsets"][g + 1])
    stored = np.sort(group["values"][lo:hi])
    f = next(f for f in files if _code_year(f.rel)[1] == year)
    rows, _, _ = read_zip(f.path, spec["factor"], where=(
        (pl.col("Latitude") == lat) & (pl.col("Longitude") == lon)
        & (pl.col("year") == year) & (pl.col("month") == month) & (pl.col("value") > 0)
    ))
    expected = np.sort(rows["value"].cast(pl.Float32).to_numpy())
    if not np.array_equal(stored, expected):
        raise RuntimeError(
            f"epa {spec['name']}: group {g} ({lat}, {lon}, {year}-{month:02d}) has {len(stored)} values; "
            f"its raw rows have {len(expected)}"
        )
    log.info("epa %s: group %d (%s, %s, %d-%02d) matches its %d raw rows", spec["name"], g, lat, lon, year, month, len(stored))


def transform(ctx, root, manifest, files: list[Input], resumed: bool) -> None:
    ctx.start("epa", len(files), sum(f.bytes for f in files))
    write_table(root, "months", month_table(FIRST_YEAR, LAST_YEAR), "month")
    counts = {}
    for code, spec in PARAMETERS.items():
        mine = [f for f in files if _code_year(f.rel)[0] == code]
        if resumed and spec["name"] in root and root[spec["name"]].attrs.get("complete"):
            log.info("epa %s: already written; skipping", spec["name"])
            counts[spec["name"]] = dict(root[spec["name"]].attrs["counts"])
            for f in mine:
                ctx.step("epa", f.bytes)
            continue
        if not mine:
            log.info("epa %s: no files in the years asked for", spec["name"])
            continue
        counts[spec["name"]] = _parameter(ctx, root, code, mine)
    root.attrs.update({"counts": counts})
