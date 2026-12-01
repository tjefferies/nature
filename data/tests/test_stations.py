"""GHCN and ISD: stations to locations, clashes, quality flags, local solar time."""

import gzip
import io
import tarfile

import numpy as np
import polars as pl

from data.reader import iter_series, open_store
from data.tests.conftest import write_raw
from data.transform import run_local


def ghcn_station(id_, lat, lon, name="X"):
    return f"{id_:<11} {lat:>8.4f} {lon:>9.4f} {100.0:>6.1f}    {name:<30}"


def ghcn_inventory(id_, lat, lon, element, first, last):
    return f"{id_:<11} {lat:>8.4f} {lon:>9.4f} {element} {first} {last}"


def parquet(rows):
    buffer = io.BytesIO()
    pl.DataFrame(rows, schema={"ID": pl.Utf8, "DATE": pl.Utf8, "DATA_VALUE": pl.Int64, "M_FLAG": pl.Utf8,
                               "Q_FLAG": pl.Utf8, "S_FLAG": pl.Utf8, "OBS_TIME": pl.Utf8}, orient="row").write_parquet(buffer)
    return buffer.getvalue()


def test_ghcn_clashes_flags_and_units(volumes):
    raw, out = volumes
    stations = "\n".join([ghcn_station("USA0000001", 40.0, -100.0), ghcn_station("USA0000002", 40.0, -100.0),
                          ghcn_station("USA0000003", 41.0, -101.0)]) + "\n"
    inventory = "\n".join([ghcn_inventory("USA0000001", 40.0, -100.0, "TMAX", 1950, 2024),  # the longer record
                           ghcn_inventory("USA0000002", 40.0, -100.0, "TMAX", 2020, 2024),
                           ghcn_inventory("USA0000003", 41.0, -101.0, "PRCP", 2000, 2024)]) + "\n"
    tmax = parquet([
        ("USA0000001", "20240229", 155, None, None, "7", None),
        ("USA0000002", "20240229", 999, None, None, "7", None),   # clashes, and loses
        ("USA0000002", "20240301", 120, None, None, "7", None),   # alone that day: kept
        ("USA0000001", "20240302", 300, None, "X", "7", None),    # quality-flagged: dropped
        ("USA0000001", "20240303", -9999, None, None, "7", None), # missing: dropped
    ])
    prcp = parquet([("USA0000003", "20240105", 0, None, None, "7", None), ("USA0000003", "20240106", 25, None, None, "7", None)])
    write_raw(raw, "ghcn", {
        "ghcn/ghcnd-stations.txt": stations.encode(), "ghcn/ghcnd-inventory.txt": inventory.encode(),
        "ghcn/parquet/by_year/YEAR=2024/ELEMENT=TMAX/a_0.snappy.parquet": tmax,
        "ghcn/parquet/by_year/YEAR=2024/ELEMENT=PRCP/b_0.snappy.parquet": prcp,
    })
    assert run_local(raw, out, ["ghcn"], log_every=3600) == {"ghcn": "complete"}
    store = open_store(out / "zarr" / "ghcn.zarr")
    assert list(store["location/stations"][:]) == [2, 1]
    (t,) = list(iter_series(store, "TMAX"))
    assert t.values.shape == (2, 12, 31)
    assert np.isclose(t.values[0, 1, 28], 15.5) and np.isclose(t.values[0, 2, 0], 12.0)
    assert np.isnan(t.values[0, 2, 1]) and np.isnan(t.values[0, 2, 2])
    counts = dict(store["TMAX"].attrs["counts"])
    assert counts["read"] == 5 and counts["kept"] == 2 and counts["clashes"] == 1
    assert counts["quality_flagged"] == 1 and counts["missing"] == 1
    (p,) = list(iter_series(store, "PRCP"))
    assert p.counts[1, 0] == 1 and np.isclose(np.nanmax(p.values[1, 0]), 2.5)
    assert int(store["PRCP_wet"][1, 0]) == 1 and store["PRCP"].attrs["units"] == "mm"


def isd_line(y, m, d, h, temp):
    return f"{y:4d} {m:02d} {d:02d} {h:02d}{temp:6d}   -59 -9999   130    40 -9999 -9999 -9999\n"


def isd_tar(members):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, lines in members.items():
            data = gzip.compress("".join(lines).encode())
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def test_isd_local_solar_time_clashes_and_drops(volumes):
    raw, out = volumes
    history = "\n".join([
        '"USAF","WBAN","STATION NAME","CTRY","STATE","ICAO","LAT","LON","ELEV(M)","BEGIN","END"',
        '"111111","99999","WEST LONG","US","","","+40.000","-120.000","+0100.0","19500101","20241231"',
        '"222222","99999","WEST SHORT","US","","","+40.000","-120.000","+0100.0","20200101","20241231"',
        '"333333","99999","DATELINE","FJ","","","-17.000","+179.900","+0010.0","19700101","20241231"',
        '"444444","99999","NOWHERE","","","","+00.000","+000.000","+0000.0","19700101","20241231"',
    ]) + "\n"
    tar = isd_tar({
        # UTC 2024-03-01 05:00 at -120 deg is local 2024-02-29 21:00 (UTC - 8)
        "2024/111111-99999-2024.gz": [isd_line(2024, 3, 1, 5, 101), isd_line(2024, 3, 1, 6, -9999)],
        "2024/222222-99999-2024.gz": [isd_line(2024, 3, 1, 5, 999), isd_line(2024, 3, 1, 7, 88)],
        # UTC 2024-12-31 15:00 at +179.9 deg is local 2025-01-01 03:00: outside 2024
        "2024/333333-99999-2024.gz": [isd_line(2024, 12, 31, 15, 250), isd_line(2024, 6, 1, 0, 260)],
        "2024/444444-99999-2024.gz": [isd_line(2024, 1, 1, 0, 5)],
        "2024/555555-99999-2024.gz": [isd_line(2024, 1, 1, 0, 5)],
    })
    write_raw(raw, "isd", {"isd/isd-history.csv": history.encode(), "isd/2024.tar": tar})
    assert run_local(raw, out, ["isd"], log_every=3600) == {"isd": "complete"}
    store = open_store(out / "zarr" / "isd.zarr")
    (s,) = list(iter_series(store, "air_temperature"))
    west = int(np.flatnonzero(store["location/longitude"][:] == -120.0)[0])
    assert s.values.shape[1:] == (12, 744)
    assert np.isclose(s.values[west, 1, 28 * 24 + 21], 10.1)          # the longer record wins
    assert np.isclose(s.values[west, 1, 28 * 24 + 23], 8.8)           # local 23:00, from the shorter one
    dateline = int(np.flatnonzero(store["location/longitude"][:] == 179.9)[0])
    assert np.isclose(s.values[dateline, 5, 12], 26.0)                # UTC 2024-06-01 00:00 is local 12:00
    counts = dict(store.attrs["counts"])
    assert counts["read"] == 8 and counts["kept"] == 3 and counts["clashes"] == 1 and counts["missing"] == 1
    assert counts["outside_months"] == 1 and counts["unknown_station"] == 2 and counts["unplaceable_stations"] == 1
