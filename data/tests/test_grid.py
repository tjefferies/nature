"""gridMET and OISST: masks, leap days, packing, units, the read filter, longitudes."""

import h5py
import numpy as np

from data.reader import iter_groups, iter_series, open_store
from data.tests.conftest import write_raw
from data.transform import run_local

LAT, LON = np.array([45.0, 44.0, 43.0]), np.array([-110.0, -109.0, -108.0, -107.0])


def netcdf(path, name, time_name, base, days, data, lat=LAT, lon=LON, attrs=None):
    with h5py.File(path, "w") as f:
        f[time_name] = days.astype(np.float64)
        f[time_name].attrs["units"] = f"days since {base} 00:00:00"
        f["lat"], f["lon"] = lat, lon
        for n in (time_name, "lat", "lon"):
            f[n].make_scale(n)
        f.create_dataset(name, data=data, chunks=(min(61, len(days)), 2, 2))
        for i, n in enumerate((time_name, "lat", "lon")):
            f[name].dims[i].attach_scale(f[n])
        for k, v in (attrs or {}).items():
            f[name].attrs[k] = v
    return path.read_bytes()


def gridmet_files(tmp):
    files = {}
    for year in (2023, 2024):
        n = 366 if year == 2024 else 365
        days = (np.datetime64(f"{year}-01-01") - np.datetime64("1900-01-01")).astype(int) + np.arange(n)
        d = np.arange(n)[:, None, None]
        temp = (800 + d + np.arange(3)[None, :, None] * 10 + np.arange(4)[None, None, :]).astype(np.uint16)
        temp[:, 2, 3] = 32767  # a cell with no data: outside the mask
        rain = np.where(d % 3 == 0, 0, d % 7 + 1).repeat(3, 1).repeat(4, 2).astype(np.uint16)
        rain[:, 2, 3] = 32767
        for var, h5, values in (("tmmx", "air_temperature", temp), ("tmmn", "air_temperature", np.where(temp == 32767, temp, temp - 100).astype(np.uint16)), ("pr", "precipitation_amount", rain)):
            path = tmp / f"{var}_{year}.nc"
            files[f"gridmet/{var}_{year}.nc"] = netcdf(path, h5, "day", "1900-01-01", days, values)
    return files


def test_gridmet_months_days_units_and_filter(volumes, tmp_path):
    raw, out = volumes
    write_raw(raw, "gridmet", gridmet_files(tmp_path))
    assert run_local(raw, out, ["gridmet"], log_every=3600) == {"gridmet": "complete"}
    store = open_store(out / "zarr" / "gridmet.zarr")
    assert store["tmmx"].shape == (11, 24, 31)  # 11 cells with data, 24 months, 31 days
    (s,) = list(iter_series(store, "tmmx"))
    # Cell 0 (row 0, col 0), 2024-02-29: day 424 of the files (365 + 59) -> 800 + 59, packed
    assert np.isclose(s.values[0, 13, 28], 0.1 * (800 + 59) + 220 - 273.15, atol=1e-4)
    assert np.isnan(s.values[0, 1, 28:]).all() and np.isnan(s.values[0, 13, 29:]).all()  # no Feb 29 2023, no Feb 30
    assert s.counts[0, 1] == 28 and s.counts[0, 13] == 29 and s.counts[0, 0] == 31
    assert store["tmmx"].attrs["units"] == "degC" and store["tmmx"].attrs["source_units"] == "K"
    (p,) = list(iter_series(store, "pr"))
    (p_all,) = list(iter_series(store, "pr", apply_filter=False))
    assert np.nanmin(p.values) > 0 and np.array_equal(p.counts, store["pr_wet"][:])
    assert int(p_all.counts.sum()) == 11 * (365 + 366) and int(p.counts.sum()) < int(p_all.counts.sum())
    assert list(store["location/latitude"][:4]) == [45.0, 45.0, 45.0, 45.0] and store["mask"][2, 3] == np.False_
    (g,) = list(iter_groups(store, "tmmx", years=(2024, 2024)))
    assert g.values.shape == (11 * 12, 31) and int(g.counts.sum()) == 11 * 366


def test_oisst_is_int16_and_unpacks_to_psls_float32_exactly(volumes, tmp_path):
    raw, out = volumes
    days = (np.datetime64("2024-01-01") - np.datetime64("1800-01-01")).astype(int) + np.arange(366)
    k = (np.arange(366)[:, None, None] * 7 + np.arange(3)[None, :, None] * 113 - np.arange(4)[None, None, :] * 31 - 180)
    sst = np.float32(k).astype(np.float32) * np.float32(0.01)
    sst[:, 0, 0] = np.float32(-9.96921e36)  # land
    data = netcdf(tmp_path / "sst.nc", "sst", "time", "1800-01-01", days, sst.astype(np.float32),
                  lat=np.array([-10.0, 0.0, 10.0]), lon=np.array([10.0, 190.0, 300.0, 359.75]))
    write_raw(raw, "oisst", {"oisst/sst.day.mean.2024.nc": data})
    assert run_local(raw, out, ["oisst"], log_every=3600) == {"oisst": "complete"}
    store = open_store(out / "zarr" / "oisst.zarr")
    assert store["sst"].dtype == np.int16 and store["sst"].attrs["unpack_dtype"] == "float32"
    (s,) = list(iter_series(store, "sst"))
    cell = 0  # row 0, col 1: row 0, col 0 is land
    assert s.values[cell, 0, 0] == sst[0, 0, 1] and s.values[cell, 11, 30] == sst[365, 0, 1]
    assert sorted(set(store["location/longitude"][:].tolist())) == [-170.0, -60.0, -0.25, 10.0]
