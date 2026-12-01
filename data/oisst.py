"""NOAA OISST v2.1 daily mean sea surface temperature, as oisst.zarr.

One dense array, sst (location, month, slot): a location is a 0.25 degree cell
with data (ocean), a month is a calendar month of 1982-2025, a slot is a day of
the month. NOAA PSL serves the values as float32; NCEI's originals are int16 at
0.01 degC, and PSL computed its floats as float32(k) * float32(0.01), so they're
stored as int16 again, with scale_factor 0.01 and unpack_dtype float32: unpacking
in float32 gives back PSL's values exactly. Every value is checked; if any doesn't
round-trip, the variable is stored as float32 instead.

Longitude is converted from 0-360 to -180-180, as in every other dataset; the
cells keep their order.
"""

from .grid import GridSource, GridTransform, packs_exactly
from .layout import Input
from .logs import log
from .zarrio import SMOOTH

FIRST_YEAR, LAST_YEAR = 1982, 2025
SCALE = 0.01
INT16_FILL = -32768


def describe() -> dict:
    return {
        "grouping": "ocean cell (latitude, longitude) x calendar month; one value per day (31 slots)",
        "filter": "none",
        "units": {"sst": {"units": "degC", "source_units": "degC"}},
        "layout": "dense",
        "longitude": "converted from 0-360 to -180-180",
    }


def _year(rel: str) -> int:
    return int(rel.rsplit(".", 2)[-2])  # oisst/sst.day.mean.2024.nc


def select(files: list[Input], years) -> list[Input]:
    return [
        f for f in files
        if f.rel.startswith("oisst/sst.day.mean.") and FIRST_YEAR <= _year(f.rel) <= LAST_YEAR
        and (not years or years[0] <= _year(f.rel) <= years[1])
    ]


def transform(ctx, root, manifest, files: list[Input], resumed: bool) -> None:
    by_year = {_year(f.rel): f for f in files}
    ctx.start("oisst", len(files), sum(f.bytes for f in files))
    grid = GridTransform(ctx, root, "oisst", {"sst": by_year})
    first = by_year[min(by_year)]
    # PSL computed its float32 values as float32(k) * float32(0.01) from NCEI's int16
    packed = GridSource("sst", "time", "float_to_int16", INT16_FILL, SCALE, unpack="float32")
    if resumed and "sst" in root:
        exact = root["sst"].dtype.kind == "i"
    else:
        exact = packs_exactly(first.path, packed)
    source = packed if exact else GridSource("sst", "time", "float32", float("nan"))
    if not exact:
        log.warning("oisst: values don't round-trip through int16 at %s degC; storing float32", SCALE)
    if resumed and "location" in root and "mask" in root:
        grid.load_grid()
    else:
        grid.build_grid(source, first.path, lon_to_180=True)
    attrs = {
        "long_name": "daily mean sea surface temperature",
        "units": "degC",
        "source_units": "degC",
        "slots": "day of the month, 1-31 as 0-30",
    }
    if exact:
        attrs |= {"scale_factor": SCALE, "add_offset": 0.0, "_FillValue": INT16_FILL, "unpack_dtype": "float32"}
    totals = grid.write_variable("sst", source, attrs, compressor=SMOOTH)
    if totals:
        log.info("oisst sst: %s values from %d files", f"{totals['values']:,}", len(by_year))
