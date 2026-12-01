"""The dense layout: one array of shape (location, month, slot) per variable.

Chunks hold whole locations by every month by every slot, so a batch of locations
has complete monthly series. A chunk that's all fill isn't written, so sparse
station records cost little. Beside each array:

    coverage/<variable>     int64 [month]: the values written in each month
    <variable>_wet          uint8 [location, month]: values > 0 in each location-month,
                            for variables with a read filter (precipitation, snow)

Variables are written block by block: a block is a run of whole chunks of
locations, sized to the memory budget, filled in a buffer, then written.
"""

import numpy as np
import zarr

from .logs import log
from .zarrio import SPARSE, create_array


class DenseVariable:
    """One (location, month, slot) array, written in blocks of locations."""

    def __init__(self, root: zarr.Group, name: str, shape: tuple[int, int, int], dtype, fill,
                 chunk_locations: int, attributes: dict, wet: bool = False, compressor=SPARSE):
        self.root, self.name = root, name
        self.shape, self.dtype, self.fill = shape, np.dtype(dtype), fill
        self.chunk_locations = chunk_locations
        if name in root and root[name].attrs.get("complete"):
            self.array, self.done = root[name], True
            return
        self.done = False
        self.array = create_array(
            root, name, shape=shape, chunks=(chunk_locations, shape[1], shape[2]),
            dtype=self.dtype, fill_value=fill, dims=("location", "month", "slot"), attributes=attributes,
            compressor=compressor,
        )
        self.wet = None
        if wet:
            self.wet = create_array(
                root, f"{name}_wet", shape=shape[:2], chunks=(chunk_locations * 16, shape[1]),
                dtype=np.uint8, fill_value=0, dims=("location", "month"),
                attributes={"description": f"values of {name} > 0 in each location-month"},
            )
        self.coverage = np.zeros(shape[1], np.int64)
        # The packed value of 0, for counting values > 0
        scale, offset = attributes.get("scale_factor", 1.0), attributes.get("add_offset", 0.0)
        self.zero = (0.0 - offset) / scale

    def location_bytes(self) -> int:
        return self.shape[1] * self.shape[2] * self.dtype.itemsize

    def blocks(self, budget: int) -> list[tuple[int, int]]:
        """Runs of whole chunks of locations whose buffer fits ``budget`` bytes."""
        per_chunk = self.location_bytes() * self.chunk_locations
        chunks = max(1, budget // per_chunk)
        step = chunks * self.chunk_locations
        n = self.shape[0]
        return [(lo, min(lo + step, n)) for lo in range(0, n, step)]

    def buffer(self, lo: int, hi: int) -> np.ndarray:
        return np.full((hi - lo, self.shape[1], self.shape[2]), self.fill, self.dtype)

    def write(self, lo: int, buffer: np.ndarray) -> None:
        """Write a filled block, and count its values per month (and > 0)."""
        present = ~np.isnan(buffer) if np.isnan(self.fill) else buffer != self.fill
        self.coverage += present.sum(axis=(0, 2))
        self.array[lo : lo + len(buffer)] = buffer
        if self.wet is not None:
            wet = (present & (buffer > self.zero)).sum(axis=2)
            self.wet[lo : lo + len(buffer)] = np.minimum(wet, 255).astype(np.uint8)

    def finish(self, **attributes) -> None:
        create_array(self.root, f"coverage/{self.name}", shape=self.coverage.shape,
                     chunks=self.coverage.shape, dtype=np.int64, fill_value=0, dims=("month",))[:] = self.coverage
        self.array.attrs.update({"complete": True, "values": int(self.coverage.sum()), **attributes})
        log.info("%s: %s values written", self.name, f"{int(self.coverage.sum()):,}")


def scatter(buffer: np.ndarray, fill, location, month, slot, values, priority) -> int:
    """Place values in a block's buffer; where two land in one slot, keep the higher priority.

    A slot already filled by an earlier call keeps its value. Returns how many
    values were left out because their slot was taken.
    """
    _, n_months, n_slots = buffer.shape
    flat = (np.asarray(location, np.int64) * n_months + np.asarray(month, np.int64)) * n_slots + np.asarray(slot, np.int64)
    order = np.lexsort((-np.asarray(priority), flat))
    flat, values = flat[order], np.asarray(values)[order]
    first = np.ones(len(flat), bool)
    first[1:] = flat[1:] != flat[:-1]
    flat, values = flat[first], values[first]
    view = buffer.reshape(-1)
    taken = view[flat] != fill
    view[flat[~taken]] = values[~taken]
    return int((~first).sum() + taken.sum())
