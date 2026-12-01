"""The ragged layout: groups of different sizes, as CSR.

A variable's group holds:

    values, time, ...   one entry per value, groups one after another
    offsets             int64, one per group plus one: group g is values[offsets[g]:offsets[g + 1]]
    group/...           one entry per group: location, year, month, count, ...
    location/first_group, location/groups
                        where each location's groups start, and how many there are;
                        groups are sorted by location, then by month, so each
                        location's months are contiguous and in time order
"""

import numpy as np
import zarr

from .zarrio import create_array, write_table

# Values are chunked by this many entries
VALUE_CHUNK = 1 << 20


class RaggedWriter:
    """Write CSR values slice by slice, in group order, then the offsets and tables.

    The values' total is known up front (so the arrays are made at their size); each
    ``append`` writes the next run of groups' values.
    """

    def __init__(self, group: zarr.Group, n_values: int, dtypes: dict, value_attributes: dict | None = None):
        if "values" not in dtypes:
            raise ValueError("the per-value arrays must include values")
        self.group, self.n_values, self.offset = group, n_values, 0
        self.arrays = {
            name: create_array(
                group, name, shape=(n_values,), chunks=(max(1, min(n_values, VALUE_CHUNK)),),
                dtype=dtype, fill_value=0, dims=("value",), attributes=(value_attributes or {}).get(name),
            )
            for name, dtype in dtypes.items()
        }

    def append(self, per_value: dict[str, np.ndarray]) -> None:
        n = len(per_value["values"])
        if self.offset + n > self.n_values:
            raise ValueError(f"{self.offset + n:,} values; the arrays hold {self.n_values:,}")
        for name, array in self.arrays.items():
            if n:
                array[self.offset : self.offset + n] = per_value[name]
        self.offset += n

    def finish(self, per_group: dict[str, np.ndarray], n_locations: int) -> None:
        """Write the offsets, the group table and each location's groups.

        Raises:
            ValueError: If the counts don't add up to the values written, or the
                groups aren't sorted by location.
        """
        counts = np.asarray(per_group["count"], dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        if offsets[-1] != self.offset or self.offset != self.n_values:
            raise ValueError(f"the counts sum to {offsets[-1]:,}; {self.offset:,} of {self.n_values:,} values were written")
        array = create_array(
            self.group, "offsets", shape=offsets.shape, chunks=(max(1, min(len(offsets), VALUE_CHUNK)),),
            dtype=np.int64, fill_value=0, dims=("group_edge",),
        )
        array[:] = offsets
        write_table(self.group, "group", per_group, "group")
        locations = np.asarray(per_group["location"], dtype=np.int64)
        if np.any(np.diff(locations) < 0):
            raise ValueError("groups must be sorted by location")
        first = np.searchsorted(locations, np.arange(n_locations), side="left")
        last = np.searchsorted(locations, np.arange(n_locations), side="right")
        write_table(
            self.group,
            "location",
            {"first_group": first.astype(np.int64), "groups": (last - first).astype(np.int32)},
            "location",
        )


def write_ragged(
    group: zarr.Group,
    per_value: dict[str, np.ndarray],
    per_group: dict[str, np.ndarray],
    n_locations: int,
    value_attributes: dict | None = None,
) -> None:
    """Write sorted CSR data into ``group`` in one go (see RaggedWriter)."""
    writer = RaggedWriter(group, len(per_value["values"]), {k: v.dtype for k, v in per_value.items()}, value_attributes)
    writer.append(per_value)
    writer.finish(per_group, n_locations)
