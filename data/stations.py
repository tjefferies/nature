"""Station lists, and the locations they map to.

A location is a distinct (latitude, longitude). Stations with identical
coordinates share a location, which joins a station's record across changes of
ID (common in ISD). Where two stations report the same slot, the station with the
longer record wins: its ``priority`` is its record's length.

    ghcn_stations(stations_txt, inventory_txt, elements)
    isd_stations(history_csv)
    locations(stations) -> (location table, stations with their location index)
"""

import numpy as np
import polars as pl

# ghcnd-stations.txt's columns, 0-based [start, stop)
GHCN_STATION_COLUMNS = {"id": (0, 11), "latitude": (12, 20), "longitude": (21, 30), "elevation": (31, 37),
                        "state": (38, 40), "name": (41, 71)}
# ghcnd-inventory.txt's columns
GHCN_INVENTORY_COLUMNS = {"id": (0, 11), "element": (31, 35), "first": (36, 40), "last": (41, 45)}


def _fixed_width(path, columns: dict[str, tuple[int, int]]) -> pl.DataFrame:
    lines = pl.read_csv(path, has_header=False, new_columns=["line"], separator="\x1f", quote_char=None,
                        schema_overrides={"line": pl.Utf8})
    return lines.select(
        pl.col("line").str.slice(a, b - a).str.strip_chars().alias(name) for name, (a, b) in columns.items()
    )


def ghcn_stations(stations_path, inventory_path, elements) -> pl.DataFrame:
    """GHCN-Daily stations that report any of ``elements``, with each element's record length.

    Returns:
        DataFrame: id, latitude, longitude, elevation, name, and priority_<ELEMENT> (years
        of record, 0 where the station doesn't report it).
    """
    stations = _fixed_width(stations_path, GHCN_STATION_COLUMNS).with_columns(
        pl.col("latitude").cast(pl.Float64), pl.col("longitude").cast(pl.Float64),
        pl.col("elevation").cast(pl.Float64, strict=False),
    )
    inventory = _fixed_width(inventory_path, GHCN_INVENTORY_COLUMNS).filter(pl.col("element").is_in(list(elements)))
    inventory = inventory.with_columns(
        (pl.col("last").cast(pl.Int32) - pl.col("first").cast(pl.Int32) + 1).alias("years")
    )
    wide = inventory.pivot(on="element", index="id", values="years", aggregate_function="max")
    wide = wide.rename({e: f"priority_{e}" for e in elements if e in wide.columns})
    for e in elements:
        if f"priority_{e}" not in wide.columns:
            wide = wide.with_columns(pl.lit(0, pl.Int32).alias(f"priority_{e}"))
    return stations.join(wide, on="id", how="inner").with_columns(
        pl.col(f"priority_{e}").fill_null(0).cast(pl.Int32) for e in elements
    )


def isd_stations(history_path) -> tuple[pl.DataFrame, int]:
    """ISD stations with real coordinates, keyed USAF-WBAN, with their record length in days.

    Returns:
        tuple: The stations, and how many were left out for missing or placeholder
        (0, 0) coordinates.
    """
    raw = pl.read_csv(history_path, schema_overrides={c: pl.Utf8 for c in
                      ("USAF", "WBAN", "STATION NAME", "CTRY", "STATE", "ICAO", "LAT", "LON", "ELEV(M)", "BEGIN", "END")})
    df = raw.select(
        pl.concat_str(["USAF", "WBAN"], separator="-").alias("id"),
        pl.col("STATION NAME").fill_null("").alias("name"),
        pl.col("LAT").cast(pl.Float64, strict=False).alias("latitude"),
        pl.col("LON").cast(pl.Float64, strict=False).alias("longitude"),
        pl.col("ELEV(M)").cast(pl.Float64, strict=False).alias("elevation"),
        (pl.col("END").str.to_date("%Y%m%d", strict=False) - pl.col("BEGIN").str.to_date("%Y%m%d", strict=False))
        .dt.total_days().fill_null(0).cast(pl.Int32).alias("priority"),
    )
    valid = (
        pl.col("latitude").is_not_null() & pl.col("longitude").is_not_null()
        & ~((pl.col("latitude") == 0) & (pl.col("longitude") == 0))
        & (pl.col("latitude").abs() <= 90) & (pl.col("longitude").abs() <= 180)
    )
    kept = df.filter(valid).unique("id", keep="first", maintain_order=True)
    return kept, df.height - df.filter(valid).height


def locations(stations: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Distinct coordinates, sorted, and each station's location index.

    Returns:
        tuple: The locations (latitude, longitude, elevation, stations), and the
        stations with a ``location`` column.
    """
    table = (
        stations.group_by("latitude", "longitude")
        .agg(pl.col("elevation").first(), pl.len().cast(pl.Int16).alias("stations"))
        .sort("latitude", "longitude")
        .with_row_index("location")
        .with_columns(pl.col("location").cast(pl.Int32))
    )
    mapped = stations.join(table.select("latitude", "longitude", "location"), on=["latitude", "longitude"])
    return table, mapped.sort("location", "id")


def location_columns(table: pl.DataFrame) -> dict[str, np.ndarray]:
    return {
        "latitude": table["latitude"].to_numpy().astype(np.float64),
        "longitude": table["longitude"].to_numpy().astype(np.float64),
        "elevation": table["elevation"].fill_null(np.nan).to_numpy().astype(np.float64),
        "stations": table["stations"].to_numpy().astype(np.int16),
    }
