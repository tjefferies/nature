"""gridMET daily maximum and minimum temperature and precipitation, as gridmet.zarr.

One dense array per variable, (location, month, slot): a location is a 4 km cell
with data (land in the contiguous US), a month is a calendar month of 1979-2025, a
slot is a day of the month (31; fill where there's no such day). Values stay as
gridMET packed them (uint16, scale 0.1); only the offset changes so that they
unpack to the canonical unit:

    tmmx, tmmn   degC: 0.1 * v + 220 K - 273.15, so add_offset -53.15 (was 220, in K)
    pr           mm:   0.1 * v; read_filter > 0, applied by the reader; zeros are stored,
                 and pr_wet counts the days > 0 in each location-month
"""

from .grid import GridSource, GridTransform
from .layout import Input
from .logs import log
from .zarrio import SMOOTH, SPARSE

FIRST_YEAR, LAST_YEAR = 1979, 2025
FILL = 32767
KELVIN = 273.15
VARIABLES = {
    "tmmx": {"h5": "air_temperature", "long_name": "daily maximum near-surface air temperature",
             "units": "degC", "source_units": "K", "source_add_offset": 220.0},
    "tmmn": {"h5": "air_temperature", "long_name": "daily minimum near-surface air temperature",
             "units": "degC", "source_units": "K", "source_add_offset": 220.0},
    "pr": {"h5": "precipitation_amount", "long_name": "daily accumulated precipitation",
           "units": "mm", "source_units": "mm", "source_add_offset": 0.0,
           "read_filter": {"op": ">", "value": 0}},
}
SCALE = 0.1


def describe() -> dict:
    return {
        "grouping": "variable x cell (latitude, longitude) x calendar month; one value per day (31 slots)",
        "filter": "pr > 0, applied by the reader (read_filter); zeros are stored and pr_wet counts days > 0",
        "units": {name: {"units": v["units"], "source_units": v["source_units"]} for name, v in VARIABLES.items()},
        "layout": "dense",
    }


def _var_year(rel: str) -> tuple[str, int]:
    var, year = rel.rsplit("/", 1)[-1].removesuffix(".nc").split("_")
    return var, int(year)


def select(files: list[Input], years) -> list[Input]:
    keep = []
    for f in files:
        var, year = _var_year(f.rel)
        if var in VARIABLES and FIRST_YEAR <= year <= LAST_YEAR and (not years or years[0] <= year <= years[1]):
            keep.append(f)
    return keep


def attributes(name: str) -> dict:
    v = VARIABLES[name]
    attrs = {
        "long_name": v["long_name"],
        "units": v["units"],
        "source_units": v["source_units"],
        "scale_factor": SCALE,
        "add_offset": round(v["source_add_offset"] - (KELVIN if v["source_units"] == "K" else 0.0), 6),
        "source_add_offset": v["source_add_offset"],
        "_FillValue": FILL,
        "slots": "day of the month, 1-31 as 0-30",
    }
    if "read_filter" in v:
        attrs["read_filter"] = v["read_filter"]
    return attrs


def transform(ctx, root, manifest, files: list[Input], resumed: bool) -> None:
    by_var: dict[str, dict[int, Input]] = {}
    for f in files:
        var, year = _var_year(f.rel)
        by_var.setdefault(var, {})[year] = f
    missing = [v for v in VARIABLES if v not in by_var]
    if missing:
        raise RuntimeError(f"gridmet: no files for {missing}")
    ctx.start("gridmet", len(files), sum(f.bytes for f in files))
    grid = GridTransform(ctx, root, "gridmet", by_var)
    first = min(by_var["tmmx"])
    if resumed and "location" in root and "mask" in root:
        grid.load_grid()
    else:
        grid.build_grid(GridSource(VARIABLES["tmmx"]["h5"], "day", "uint16", FILL), by_var["tmmx"][first].path)
    for name, v in VARIABLES.items():
        totals = grid.write_variable(name, GridSource(v["h5"], "day", "uint16", FILL), attributes(name),
                                     wet="read_filter" in v, compressor=SPARSE if "read_filter" in v else SMOOTH)
        if totals:
            log.info("gridmet %s: %s values from %d files", name, f"{totals['values']:,}", len(by_var[name]))
