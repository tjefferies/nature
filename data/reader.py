"""Reading the transformed stores, for a pod that fits distributions location by location, month by month.

Needs only zarr and numpy (the ``reader`` dependency group). In a pod running the
metalog-jax image (which has uv, and its libraries in /opt/venv, owned by root),
as the image's own user, from the directory holding this package:

    export UV_CACHE_DIR=/tmp/uv-cache
    uv export --project data --frozen --only-group reader --no-emit-project -o /tmp/reader.txt
    uv venv /tmp/reader --system-site-packages --python /opt/venv/bin/python
    uv pip install --python /tmp/reader/bin/python --require-hashes -r /tmp/reader.txt
    /tmp/reader/bin/python ...     # jax, metalog_jax and the reader all import

The reader's numpy, packaging, pyyaml and typing-extensions are the versions the
image has (the repository's uv.lock), so the only new libraries are zarr, numcodecs,
donfig and google-crc32c. Then:

    store = open_store("/out/zarr/gridmet.zarr")
    for s in iter_series(store, "pr"):
        s.values      # float32 [locations, months, slots], unpacked; NaN where nothing is
        s.counts      # int32 [locations, months]: the values in each location-month
        s.locations   # dict: the batch's location columns (latitude, longitude, ...)
        s.months      # dict: each month index's year and month
    for g in iter_groups(store, "pr"):
        g.values      # float32 [groups, slots]: only the location-months with values

Values come back in each dataset's canonical unit (degC, mm, ug/m3 or ppb): packed
integers are unpacked with their CF scale_factor and add_offset, fill becomes NaN,
and a variable's ``read_filter`` (such as precipitation > 0) is applied unless
``apply_filter=False``. Months are in time order, so a location's distributions
can be compared month to month for drift.
"""

import dataclasses
import operator
from pathlib import Path

import numpy as np
import zarr

FILTERS = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le}
# Ragged batches hold this many locations by default
RAGGED_LOCATIONS = 64
# Dense values are unpacked in float64, then stored as float32
UNPACK = np.float64


@dataclasses.dataclass
class Series:
    """One batch of locations, every month of each."""

    values: np.ndarray
    counts: np.ndarray
    first_location: int
    locations: dict
    months: dict


@dataclasses.dataclass
class Groups:
    """One batch of location-months with values, flattened."""

    values: np.ndarray
    counts: np.ndarray
    location: np.ndarray
    month: np.ndarray


def open_store(path) -> zarr.Group:
    """Open a store for reading; refuse one that isn't complete.

    Raises:
        ValueError: If the store's root isn't marked complete.
    """
    root = zarr.open_group(str(path), mode="r")
    if root.attrs.get("complete") is not True:
        raise ValueError(f"{path} isn't complete; its transform or copy hasn't finished")
    return root


def layout(store: zarr.Group, variable: str) -> str:
    node = store[variable]
    if isinstance(node, zarr.Group):
        if "offsets" in node and "values" in node:
            return "ragged"
        raise ValueError(f"{variable} is a group of tables, not a variable")
    if tuple(node.metadata.dimension_names or ()) == ("location", "month", "slot"):
        return "dense"
    raise ValueError(f"{variable} is neither a dense (location, month, slot) array nor a ragged group")


def variables(store: zarr.Group) -> dict[str, str]:
    """Each variable and its layout."""
    found = {}
    for name, _ in store.members():
        try:
            found[name] = layout(store, name)
        except (ValueError, KeyError):
            continue
    return found


def _months(store: zarr.Group, span) -> dict:
    return {"year": store["months/year"][span], "month": store["months/month"][span]}


def _month_span(store: zarr.Group, years) -> slice:
    if not years:
        return slice(0, store["months/year"].shape[0])
    year = store["months/year"][:]
    inside = np.flatnonzero((year >= years[0]) & (year <= years[1]))
    return slice(int(inside[0]), int(inside[-1]) + 1) if len(inside) else slice(0, 0)


def _filter(values: np.ndarray, rule: dict | None) -> None:
    if rule:
        keep = FILTERS[rule["op"]](values, rule["value"])
        values[~keep] = np.nan


def _location_table(group: zarr.Group, lo: int, hi: int) -> dict:
    table = group["location"]
    return {name: array[lo:hi] for name, array in table.arrays() if name not in ("first_group", "groups")}


def _dense_series(store, variable, locations_per_batch, years, apply_filter):
    array = store[variable]
    attrs = dict(array.attrs)
    # Unpack in the arithmetic the array asks for: float32 reproduces values a source
    # computed in float32 (OISST); otherwise float64, then float32
    kind = np.dtype(attrs.get("unpack_dtype", UNPACK)).type
    scale, offset = kind(attrs.get("scale_factor", 1.0)), kind(attrs.get("add_offset", 0.0))
    fill = array.fill_value
    span = _month_span(store, years)
    months = _months(store, span)
    batch = locations_per_batch or array.chunks[0]
    rule = attrs.get("read_filter") if apply_filter else None
    for lo in range(0, array.shape[0], batch):
        hi = min(lo + batch, array.shape[0])
        raw = array[lo:hi, span, :]
        values = (raw.astype(kind) * scale + offset).astype(np.float32)
        values[raw == fill] = np.nan
        _filter(values, rule)
        counts = np.count_nonzero(~np.isnan(values), axis=2).astype(np.int32)
        yield Series(values, counts, lo, _location_table(store, lo, hi), months)


def _ragged_series(store, variable, locations_per_batch, years, apply_filter):
    g = store[variable]
    span = _month_span(store, years)
    months = _months(store, span)
    first_year = int(store["months/year"][0])
    first, n_groups = g["location/first_group"][:], g["location/groups"][:]
    rule = dict(g["values"].attrs).get("read_filter") if apply_filter else None
    batch = locations_per_batch or RAGGED_LOCATIONS
    n_months = span.stop - span.start
    for lo in range(0, len(first), batch):
        hi = min(lo + batch, len(first))
        g0, g1 = int(first[lo]), int(first[hi - 1] + n_groups[hi - 1])
        locations = _location_table(g, lo, hi)
        if g1 <= g0:
            values = np.full((hi - lo, n_months, 0), np.nan, np.float32)
            yield Series(values, np.zeros((hi - lo, n_months), np.int32), lo, locations, months)
            continue
        offsets = g["offsets"][g0 : g1 + 1]
        raw = g["values"][int(offsets[0]) : int(offsets[-1])]
        loc = g["group/location"][g0:g1].astype(np.int64) - lo
        month = (g["group/year"][g0:g1].astype(np.int64) - first_year) * 12 + g["group/month"][g0:g1] - 1 - span.start
        sizes = np.diff(offsets).astype(np.int64)
        inside = (month >= 0) & (month < n_months)
        width = int(sizes[inside].max()) if inside.any() else 0
        values = np.full((hi - lo, n_months, width), np.nan, np.float32)
        starts = offsets[:-1] - offsets[0]
        for i in np.flatnonzero(inside):
            values[loc[i], month[i], : sizes[i]] = raw[starts[i] : starts[i] + sizes[i]]
        _filter(values, rule)
        counts = np.count_nonzero(~np.isnan(values), axis=2).astype(np.int32)
        yield Series(values, counts, lo, locations, months)


def iter_series(store: zarr.Group, variable: str, locations_per_batch: int | None = None,
                years: tuple[int, int] | None = None, apply_filter: bool = True):
    """Each batch of locations with every month, in time order: for drift through time.

    Args:
        store: An open store.
        variable: A dense array (such as ``pr``) or a ragged group (such as ``ozone``).
        locations_per_batch: Locations per batch; by default a dense array's chunk,
            or RAGGED_LOCATIONS.
        years: Only the months of these years, inclusive.
        apply_filter: Apply the variable's ``read_filter``, if it has one.

    Yields:
        Series: The batch's values, counts, locations and months.
    """
    kind = layout(store, variable)
    make = _dense_series if kind == "dense" else _ragged_series
    yield from make(store, variable, locations_per_batch, years, apply_filter)


def iter_groups(store: zarr.Group, variable: str, locations_per_batch: int | None = None,
                years: tuple[int, int] | None = None, apply_filter: bool = True):
    """The location-months with values, flattened, for plain batch fitting.

    Yields:
        Groups: values [groups, slots] (NaN-padded), counts, and each group's
        location and month index.
    """
    for s in iter_series(store, variable, locations_per_batch, years, apply_filter):
        b, m = s.counts.shape
        keep = s.counts.reshape(-1) > 0
        index = np.flatnonzero(keep)
        yield Groups(
            values=s.values.reshape(b * m, -1)[index],
            counts=s.counts.reshape(-1)[index],
            location=(index // m + s.first_location).astype(np.int64),
            month=(index % m).astype(np.int64),
        )


def describe(path) -> str:
    """A store's variables, shapes, chunks, size and provenance, for `info`."""
    path = Path(path)
    root = zarr.open_group(str(path), mode="r")
    attrs = dict(root.attrs)
    lines = [
        f"{path}: {'complete' if attrs.get('complete') else 'NOT complete'}",
        f"  {attrs.get('title')}; grouping: {attrs.get('grouping')}",
        f"  filter: {attrs.get('filter')}; inputs {attrs.get('inputs', {}).get('files')} files, "
        f"{(attrs.get('inputs', {}).get('bytes') or 0) / 1e9:.2f} GB; inputs digest {str(attrs.get('inputs_digest'))[:12]}",
    ]
    months = root["months/year"][:] if "months" in root else None
    if months is not None and len(months):
        lines.append(f"  months: {len(months)}, {months[0]}-01 to {months[-1]}-12")
    for name, kind in variables(root).items():
        node = root[name]
        if kind == "dense":
            unit = node.attrs.get("units")
            lines.append(f"  {name}: dense {node.shape} {node.dtype}, chunks {node.chunks}, {unit}")
        else:
            counts = dict(node.attrs).get("counts", {})
            lines.append(
                f"  {name}: ragged, {node['offsets'].shape[0] - 1:,} groups, {node['values'].shape[0]:,} values, "
                f"{node['values'].attrs.get('units')}; counts {counts}"
            )
    summary = path.parent.parent / "manifest" / f"{path.name}.json"
    if summary.is_file():
        import json

        s = json.loads(summary.read_text())
        lines.append(f"  summary: {len(s['files']):,} files, {s['bytes'] / 1e9:.2f} GB")
    return "\n".join(lines)
