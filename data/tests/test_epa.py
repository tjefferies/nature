"""EPA: grouping by location and local month, dropping values <= 0, ozone in ppb."""

import io
import zipfile

import numpy as np
import zarr

from data.tests.conftest import write_raw
from data.transform import run_local

HEADER = (
    '"State Code","County Code","Site Num","Parameter Code","POC","Latitude","Longitude","Datum",'
    '"Parameter Name","Date Local","Time Local","Date GMT","Time GMT","Sample Measurement",'
    '"Units of Measure","MDL","Uncertainty","Qualifier","Method Type","Method Code","Method Name",'
    '"State Name","County Name","Date of Last Change"'
)
UNITS = {"44201": ("Ozone", "Parts per million"), "88101": ("PM2.5 - Local Conditions", "Micrograms/cubic meter (LC)")}


def row(code, site, poc, lat, lon, local, gmt, value, datum="WGS84", method="087"):
    state, county, num = site.split("-")
    name, units = UNITS[code]
    return (
        f'"{state}","{county}","{num}","{code}",{poc},{lat},{lon},"{datum}","{name}","{local[0]}","{local[1]}",'
        f'"{gmt[0]}","{gmt[1]}",{value},"{units}",0.005,"","","FEM","{method}","m","s","c","2025-01-01"'
    )


def zipped(code, year, rows):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"hourly_{code}_{year}.csv", "\n".join([HEADER, *rows]) + "\n")
    return buffer.getvalue()


LA, PHILLY = (34.0, -118.0), (40.0, -75.0)
OZONE = [
    row("44201", "06-037-1103", 1, *LA, ("2024-01-02", "01:00"), ("2024-01-02", "09:00"), 0.030),
    row("44201", "06-037-1103", 1, *LA, ("2024-01-02", "02:00"), ("2024-01-02", "10:00"), 0.031),
    row("44201", "06-037-1103", 1, *LA, ("2024-01-02", "03:00"), ("2024-01-02", "11:00"), 0.000),
    row("44201", "06-037-1103", 1, *LA, ("2024-01-02", "04:00"), ("2024-01-02", "12:00"), -0.001),
    # Local January, GMT February: the group is January's
    row("44201", "06-037-1103", 1, *LA, ("2024-01-31", "20:00"), ("2024-02-01", "04:00"), 0.045),
    row("44201", "06-037-1103", 1, *LA, ("2024-01-02", "05:00"), ("2024-01-02", "13:00"), ""),
    # Another instrument at the same site: the same location
    row("44201", "06-037-1103", 2, *LA, ("2024-01-02", "01:00"), ("2024-01-02", "09:00"), 0.040, datum="NAD83"),
    row("44201", "06-037-1103", 2, *LA, ("2024-02-10", "01:00"), ("2024-02-10", "09:00"), 0.050, datum="NAD83"),
    row("44201", "42-101-0004", 1, *PHILLY, ("2024-03-05", "12:00"), ("2024-03-05", "17:00"), 0.020),
    row("44201", "42-101-0004", 1, *PHILLY, ("2024-03-05", "13:00"), ("2024-03-05", "18:00"), 0.025),
]
PM25 = [
    row("88101", "06-037-1103", 3, *LA, ("2024-01-02", "01:00"), ("2024-01-02", "09:00"), 5.3, method="209"),
    row("88101", "06-037-1103", 3, *LA, ("2024-01-02", "02:00"), ("2024-01-02", "10:00"), 0.0, method="209"),
    row("88101", "06-037-1103", 3, *LA, ("2024-01-02", "03:00"), ("2024-01-02", "11:00"), 12.1, method="209"),
    row("88101", "06-037-1103", 3, *LA, ("2024-01-02", "04:00"), ("2024-01-02", "12:00"), -0.5, method="209"),
]


def transform(volumes):
    raw, out = volumes
    write_raw(raw, "epa", {
        "epa/hourly_44201_2024.zip": zipped("44201", 2024, OZONE),
        "epa/hourly_88101_2024.zip": zipped("88101", 2024, PM25),
    })
    states = run_local(raw, out, ["epa"], log_every=3600)
    assert states == {"epa": "complete"}
    return zarr.open_group(out / "zarr" / "epa.zarr", mode="r")


def groups(g):
    offsets = g["offsets"][:]
    return [
        (int(g["group/location"][i]), int(g["group/year"][i]), int(g["group/month"][i]),
         sorted(round(float(v), 3) for v in g["values"][offsets[i]:offsets[i + 1]]), int(g["group/dropped"][i]))
        for i in range(len(offsets) - 1)
    ]


def test_ozone_groups_by_location_and_local_month_in_ppb(volumes):
    root = transform(volumes)
    ozone = root["ozone"]
    assert groups(ozone) == [
        (0, 2024, 1, [30.0, 31.0, 40.0, 45.0], 2),
        (0, 2024, 2, [50.0], 0),
        (1, 2024, 3, [20.0, 25.0], 0),
    ]
    assert list(ozone["location/latitude"][:]) == [34.0, 40.0]
    assert list(ozone["location/monitors"][:]) == [2, 1]
    assert list(ozone["location/first_group"][:]) == [0, 2] and list(ozone["location/groups"][:]) == [2, 1]
    assert list(ozone["monitors/id"][:]) == ["06-037-1103-1", "06-037-1103-2", "42-101-0004-1"]
    assert list(ozone["monitors/datum"][:]) == ["WGS84", "NAD83", "WGS84"]
    assert ozone["values"].attrs["units"] == "ppb" and ozone.attrs["counts"]["missing"] == 1
    assert ozone.attrs["counts"]["read"] == 10 and ozone.attrs["counts"]["kept"] == 7
    assert ozone.attrs["counts"]["dropped"] == 2 and ozone.attrs["counts"]["not_whole"] == 0


def test_time_is_utc_hours_and_values_stay_in_time_order(volumes):
    root = transform(volumes)
    ozone = root["ozone"]
    january = ozone["time"][0:4]
    assert np.all(np.diff(january) >= 0)
    # 2024-01-02T09:00Z
    assert int(january[0]) == (np.datetime64("2024-01-02T09", "h") - np.datetime64("1970-01-01T00", "h")).astype(int)


def test_pm25_keeps_its_units_and_drops_values_at_or_below_zero(volumes):
    root = transform(volumes)
    assert groups(root["pm25"]) == [(0, 2024, 1, [5.3, 12.1], 2)]
    assert root["pm25/values"].attrs["units"] == "ug/m3"


def test_the_store_has_provenance_and_a_summary(volumes):
    import json

    root = transform(volumes)
    assert root.attrs["complete"] is True and root.attrs["layout"] == "ragged"
    assert len(root.attrs["inputs_digest"]) == 64
    summary = json.loads((volumes[1] / "manifest" / "epa.zarr.json").read_text())
    assert summary["complete"] and summary["files"] and all(len(f["sha256"]) == 64 for f in summary["files"])
    assert summary["arrays"]["ozone/values"]["dimension_names"] == ["value"]


def test_a_second_run_with_the_same_inputs_does_nothing(volumes, caplog):
    transform(volumes)
    states = run_local(*volumes, ["epa"], log_every=3600)
    assert states == {"epa": "complete"}


def test_the_reader_gives_each_locations_months_in_time_order(volumes):
    from data.reader import iter_groups, iter_series, open_store

    transform(volumes)
    store = open_store(volumes[1] / "zarr" / "epa.zarr")
    (series,) = list(iter_series(store, "ozone"))
    january = (2024 - 1980) * 12
    assert series.values.shape == (2, 552, 4)
    assert sorted(series.values[0, january].tolist()) == [30.0, 31.0, 40.0, 45.0]
    assert series.counts[0, january] == 4 and series.counts[0, january + 1] == 1 and series.counts[1, january + 2] == 2
    assert int(series.counts.sum()) == 7 and list(series.locations["latitude"]) == [34.0, 40.0]
    (only_2024,) = list(iter_series(store, "ozone", years=(2024, 2024)))
    assert only_2024.values.shape == (2, 12, 4) and list(only_2024.months["month"][:3]) == [1, 2, 3]
    (groups_,) = list(iter_groups(store, "ozone", years=(2024, 2024)))
    assert groups_.counts.tolist() == [4, 1, 2] and groups_.location.tolist() == [0, 0, 1]
    assert groups_.month.tolist() == [0, 1, 2]


def test_writing_in_location_shards_gives_the_same_store(volumes, tmp_path, monkeypatch):
    import data.epa as epa
    from data.layout import memory_budget

    one = transform(volumes)
    single = {k: one[f"ozone/{k}"][:].tolist() for k in ("values", "time", "monitor", "offsets", "group/count", "group/location")}
    raw, _ = volumes
    out = tmp_path / "sharded"
    out.mkdir()
    monkeypatch.setattr(epa, "BYTES_PER_ROW", memory_budget())  # one value a shard
    assert run_local(raw, out, ["epa"], log_every=3600) == {"epa": "complete"}
    many = zarr.open_group(out / "zarr" / "epa.zarr", mode="r")
    assert {k: many[f"ozone/{k}"][:].tolist() for k in single} == single
