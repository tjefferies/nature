"""What the gridded datasets (gridMET, OISST) share.

A grid's cells with data (land for gridMET, ocean for OISST) become locations, in
row-major order. For each block of locations, every year's file is read for the
block's band of rows, in a pool of processes (h5py serializes reads within one
process); each returns its year's values, which go into the block's buffer of
shape (location, month, slot); then the block is written.

A dataset describes itself with a GridSource: its variable in the files, how to
recognize missing values, and how to pack values into the stored dtype.
"""

import concurrent.futures
import dataclasses
import datetime as dt
import multiprocessing
import random
import re

import h5py
import numpy as np

from .dense import DenseVariable
from .logs import _gb, log
from .months import DAY_SLOTS, month_index, month_table
from .zarrio import SPARSE, write_table

# Locations per chunk, for a dense gridded array (about 18 MB raw)
CHUNK_CELLS = 512
# Of the memory budget, the share the block buffer takes; the rest is for the readers
BUFFER_SHARE = 0.6
POINTS = 1000
SEED = 20261128


@dataclasses.dataclass(frozen=True)
class GridSource:
    """How to read one variable from a dataset's year files."""

    variable: str  # the HDF5 dataset's name
    time: str  # the time coordinate's name
    kind: str  # "uint16" or "float32" (stored as is), or "float_to_int16" (/ scale, rounded, checked)
    fill: float  # the stored fill value
    scale: float = 1.0  # for float_to_int16: stored = round(value / scale)
    # The arithmetic that unpacks the stored integers, as the reader does it (from the
    # array's unpack_dtype attribute): "float32" reproduces values the source itself
    # computed as float32(k) * float32(scale), as NOAA PSL did for OISST
    unpack: str = "float64"


def dates(f: h5py.File, name: str) -> np.ndarray:
    """A file's time coordinate as datetime64[D], from its "days since ..." units."""
    units = f[name].attrs["units"]
    units = units.decode() if isinstance(units, bytes) else str(units)
    match = re.match(r"days since (\d{4})-(\d{1,2})-(\d{1,2})", units)
    if not match:
        raise ValueError(f"{name}'s units are {units!r}, not days since a date")
    base = np.datetime64(dt.date(*map(int, match.groups())), "D")
    return base + np.rint(f[name][:]).astype(np.int64)


def _check_dims(dataset: h5py.Dataset, time: str) -> None:
    names = [d[0].name.lstrip("/") if len(d) else "" for d in dataset.dims]
    if names[0] != time or len(names) != 3:
        raise ValueError(f"{dataset.name} has dimensions {names}, not ({time}, lat, lon)")


STORED = {"uint16": np.uint16, "float32": np.float32, "float_to_int16": np.int16}


def _missing(values: np.ndarray, source: GridSource) -> np.ndarray:
    if source.kind == "uint16":
        return values == source.fill
    return ~np.isfinite(values) | (values < -1e30)


def _pack(values: np.ndarray, source: GridSource) -> tuple[np.ndarray, int]:
    """Values in the stored dtype, and how many don't round-trip exactly."""
    if source.kind == "uint16":
        return values, 0
    if source.kind == "float32":
        return np.where(_missing(values, source), np.float32(np.nan), values).astype(np.float32), 0
    missing = _missing(values, source)
    scaled = np.rint(np.where(missing, 0, values).astype(np.float64) / source.scale)
    packed = np.where(missing, source.fill, scaled).astype(np.int16)
    kind = np.dtype(source.unpack).type
    unpacked = (packed.astype(kind) * kind(source.scale)).astype(np.float32)
    inexact = int(np.count_nonzero(~missing & (unpacked != values.astype(np.float32))))
    return packed, inexact


def read_mask(path, source: GridSource) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The cells with any value in one year's file, and the file's lat and lon."""
    with h5py.File(path, "r") as f:
        data = f[source.variable]
        _check_dims(data, source.time)
        mask = np.zeros(data.shape[1:], bool)
        for start in range(0, data.shape[0], 61):
            mask |= (~_missing(data[start : start + 61], source)).any(axis=0)
        return mask, f["lat"][:], f["lon"][:]


def packs_exactly(path, source: GridSource, days: int = 31) -> bool:
    """Whether a file's first days survive packing to int16 exactly."""
    with h5py.File(path, "r") as f:
        _, inexact = _pack(f[source.variable][:days], source)
    return inexact == 0


def _read_band(task: dict) -> dict:
    """In a worker: one year's values for the block's cells, packed, with their months and days.

    The values go back to the parent through the pool's pipe, not shared memory:
    a container's /dev/shm can be far smaller than a block (Docker's is 64 MB).
    """
    source = task["source"]
    with h5py.File(task["path"], "r") as f:
        days = dates(f, source.time)
        band = f[source.variable][:, task["r0"] : task["r1"], :]
    outside = int(np.count_nonzero(~_missing(band, source) & ~task["band_mask"][None]))
    cells = band[:, task["rows"], task["cols"]]  # (days, cells)
    del band
    packed, inexact = _pack(cells, source)
    year = days.astype("datetime64[Y]").astype(np.int64) + 1970
    month = days.astype("datetime64[M]").astype(np.int64) % 12 + 1
    day = (days - days.astype("datetime64[M]").astype("datetime64[D]")).astype(np.int64) + 1
    return {
        "month": month_index(year, month, task["first_year"]),
        "slot": day - 1,
        "packed": np.ascontiguousarray(packed.T),  # (cells, days)
        "values": int(np.count_nonzero(~_missing(cells, source))),
        "outside": outside,
        "inexact": inexact,
    }


class GridTransform:
    """Write a gridded dataset's variables into the dense layout."""

    def __init__(self, ctx, root, dataset: str, years_files: dict[str, dict[int, object]]):
        self.ctx, self.root, self.dataset = ctx, root, dataset
        self.files = years_files  # variable -> year -> Input
        years = sorted({y for files in years_files.values() for y in files})
        self.first_year, self.last_year = years[0], years[-1]
        self.n_months = (self.last_year - self.first_year + 1) * 12

    def build_grid(self, source: GridSource, path, lon_to_180: bool = False) -> None:
        """The locations: the mask's cells, in row-major order, with their coordinates."""
        mask, lat, lon = read_mask(path, source)
        self.mask = mask
        self.rows, self.cols = (a.astype(np.int32) for a in np.nonzero(mask))
        self.lat, self.lon = lat, (np.where(lon > 180, lon - 360, lon) if lon_to_180 else lon)
        log.info("%s: %s of %s cells have values", self.dataset, f"{len(self.rows):,}", f"{mask.size:,}")
        write_table(self.root, "location", {
            "latitude": self.lat[self.rows].astype(np.float64),
            "longitude": self.lon[self.cols].astype(np.float64),
            "row": self.rows, "col": self.cols,
        }, "location")
        write_table(self.root, "months", month_table(self.first_year, self.last_year), "month")
        mask_array = self.root.create_array("mask", shape=mask.shape, chunks=mask.shape, dtype=bool,
                                            fill_value=False, dimension_names=("row", "col"), overwrite=True)
        mask_array[:] = mask

    def load_grid(self) -> None:
        """The locations of a resumed store, as build_grid wrote them."""
        self.mask = self.root["mask"][:]
        self.rows, self.cols = self.root["location/row"][:], self.root["location/col"][:]
        log.info("%s: resuming with %s cells", self.dataset, f"{len(self.rows):,}")

    def write_variable(self, name: str, source: GridSource, attributes: dict, wet: bool = False,
                       compressor=SPARSE) -> dict:
        """Fill and write one variable, block by block; then check it against the raw files."""
        variable = DenseVariable(self.root, name, (len(self.rows), self.n_months, DAY_SLOTS),
                                 STORED[source.kind], source.fill, CHUNK_CELLS, attributes, wet=wet,
                                 compressor=compressor)
        files = self.files[name]
        if variable.done:
            log.info("%s %s: already written; skipping", self.dataset, name)
            for f in files.values():
                self.ctx.step(self.dataset, f.bytes)
            return {}
        blocks = variable.blocks(int(self.ctx.budget * BUFFER_SHARE))
        totals = {"values": 0, "outside": 0, "inexact": 0}
        for lo, hi in blocks:
            r0, r1 = int(self.rows[lo]), int(self.rows[hi - 1]) + 1
            shape = (hi - lo, self.n_months, DAY_SLOTS)
            buffer_bytes = int(np.prod(shape)) * variable.dtype.itemsize
            band_bytes = 366 * (r1 - r0) * self.mask.shape[1] * (2 if source.kind == "uint16" else 4)
            # A reader holds its band, a mask of it, and the cells in two dtypes; the
            # parent holds what it hasn't placed yet
            spare = max(0, self.ctx.budget - buffer_bytes)
            workers = max(1, min(self.ctx.workers, len(files), spare // max(1, 4 * band_bytes)))
            log.info("%s %s: locations %s-%s (rows %d-%d), a %s GB buffer, %d readers",
                     self.dataset, name, f"{lo:,}", f"{hi:,}", r0, r1, _gb(buffer_bytes), workers)
            self._fill_block(variable, source, files, lo, hi, r0, r1, workers, len(blocks), totals)
        if totals["values"] != int(variable.coverage.sum()):
            raise RuntimeError(f"{name}: read {totals['values']:,} values, wrote {int(variable.coverage.sum()):,}")
        if totals["inexact"]:
            raise RuntimeError(f"{name}: {totals['inexact']:,} values don't round-trip through the packing")
        variable.finish(source_values=totals["values"])
        self._check_points(name, source, variable)
        return totals

    def _fill_block(self, variable, source, files, lo, hi, r0, r1, workers, n_blocks, totals) -> None:
        last = hi == variable.shape[0]
        buffer = variable.buffer(lo, hi)
        tasks = [{
            "path": str(f.path), "source": source, "r0": r0, "r1": r1,
            "rows": self.rows[lo:hi] - r0, "cols": self.cols[lo:hi], "band_mask": self.mask[r0:r1],
            "first_year": self.first_year,
        } for _, f in sorted(files.items())]
        # spawn, not fork: this process already runs the status server and progress threads
        context = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(workers, mp_context=context) as pool:
            for (_, f), result in zip(sorted(files.items()), pool.map(_read_band, tasks), strict=True):
                if result["outside"]:
                    raise RuntimeError(f"{f.rel}: {result['outside']:,} values outside the mask of cells")
                buffer[:, result["month"], result["slot"]] = result["packed"]
                for key in totals:
                    totals[key] += result[key]
                del result
                self.ctx.step(self.dataset, f.bytes // n_blocks, files=int(last))
        variable.write(lo, buffer)
        del buffer

    def _check_points(self, name: str, source: GridSource, variable: DenseVariable) -> None:
        """Compare random points with the raw files, read again with h5py."""
        rng = random.Random(SEED)
        array = variable.array
        by_year: dict[int, list] = {}
        for _ in range(POINTS):
            year = rng.choice(sorted(self.files[name]))
            by_year.setdefault(year, []).append((rng.randrange(len(self.rows)), rng.randrange(365)))
        checked = 0
        for year, points in by_year.items():
            with h5py.File(self.files[name][year].path, "r") as f:
                days = dates(f, source.time)
                data = f[source.variable]
                for cell, d in points:
                    raw = np.asarray(data[d, int(self.rows[cell]), int(self.cols[cell])]).reshape(1)
                    expected, _ = _pack(raw, source)
                    day = days[d]
                    m = month_index(day.astype("datetime64[Y]").astype(int) + 1970,
                                    day.astype("datetime64[M]").astype(int) % 12 + 1, self.first_year)
                    slot = int((day - day.astype("datetime64[M]").astype("datetime64[D]")).astype(int))
                    stored = array[cell, int(m), slot]
                    both_nan = source.kind == "float32" and np.isnan(stored) and np.isnan(expected[0])
                    same = both_nan or stored == expected[0]
                    if not same:
                        raise RuntimeError(f"{name}: cell {cell} on {day} is {stored} in the store, {expected[0]} raw")
                    checked += 1
        log.info("%s %s: %d random points match the raw files", self.dataset, name, checked)
