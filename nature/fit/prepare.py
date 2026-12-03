"""Turning groups of values into fit inputs: fixed shapes, then quantiles, on the device.

Every batch the fitter sees has one of a few fixed shapes, so that each compiles
once:

- **Dense variables:** each chunk's (location, month) groups are cut into rows of
  exactly ``batch_groups``, padded with filler rows, each ``slots`` wide (31 days, or
  744 hours).
- **Ragged variables:** groups are bucketed by their value count, into widths that
  are powers of two from MIN_WIDTH up. A bucket's batches have
  ``value_budget // width`` rows, at least one, so a very large group is a batch of
  its own.

``prepare`` then works on the device: it counts each group's values, distinct
values and (for dense data) days with values, records why a group can't be fit
(including, for hourly data with a coverage rule, a month too sparsely covered),
dequantizes the values, and summarizes
each row by its quantiles at DEFAULT_Y, with a fixed valid row's quantiles for unfit
and filler rows (so NaN never reaches the fitter). It also says which term counts
each group has enough distinct values for.

These shapes are for reading and preparing, where the work follows the values. The
fitter's work follows the rows instead, so ``fallback.fit_batches`` fits only the
groups marked FITTED, gathered into batches of their own.
"""

import enum
from collections.abc import Iterator
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from metalog_jax.utils import DEFAULT_Y

# The narrowest ragged bucket, so that small groups share one shape
MIN_WIDTH = 32
# Filler rows' group ID: not a real group
PADDING = -1


class Skip(enum.IntEnum):
    """Why a group isn't fit; FITTED if it is.

    TOO_LITTLE_COVERAGE is for hourly data with a coverage rule: values on too few
    days of the month, or a part of the day with none (see ``Settings``).
    """

    FITTED = 0
    TOO_FEW_VALUES = 1
    TOO_FEW_DISTINCT = 2
    PADDING = 3
    TOO_LITTLE_COVERAGE = 4


class Rows(NamedTuple):
    """A fixed-shape batch of groups on the host, before ``prepare``.

    Attributes:
        values: float32 (B, S), NaN-padded.
        group_id: int64 (B,), each row's stable group ID, PADDING for filler rows.
        location: int64 (B,), each row's location (-1 for filler).
        month: int64 (B,), each row's month index (-1 for filler).
        raw_count: int32 (B,), each row's values before the read filter.
        rows: How many rows are real groups; the rest are filler.
    """

    values: np.ndarray
    group_id: np.ndarray
    location: np.ndarray
    month: np.ndarray
    raw_count: np.ndarray
    rows: int


class Prepared(NamedTuple):
    """``prepare``'s output, on the device.

    Attributes:
        x: float64 (B, len(DEFAULT_Y)), each row's quantiles at DEFAULT_Y.
        n: int32 (B,), each group's values.
        distinct: int32 (B,), each group's distinct values, before dequantization.
        at_floor: int32 (B,), values within half a step of the variable's floor.
        skip: int32 (B,), a Skip.
        eligible: bool (B, T), the term counts each group has enough distinct
            values for.
        days: int32 (B,), the days of the month with values; -1 where values have
            no times (ragged variables).
    """

    x: jax.Array
    n: jax.Array
    distinct: jax.Array
    at_floor: jax.Array
    skip: jax.Array
    eligible: jax.Array
    days: jax.Array


def group_ids(
    variable_code: int, location: np.ndarray, month: np.ndarray
) -> np.ndarray:
    """A stable ID per group: the variable, location and month packed into an int64.

    The month takes 16 bits and the location 32, so IDs don't collide in any store.

    Args:
        variable_code: The variable's code in its dataset (0-255).
        location: Each group's location.
        month: Each group's month index.

    Returns:
        np.ndarray: int64 IDs.
    """
    location = np.asarray(location, dtype=np.int64)
    month = np.asarray(month, dtype=np.int64)
    return (np.int64(variable_code) << 48) | (location << 16) | month


def pad_rows(rows: Rows, size: int) -> Rows:
    """Pad a batch to exactly ``size`` rows with filler.

    Args:
        rows: A batch with at most ``size`` rows.
        size: The batch shape's row count.

    Returns:
        Rows: The batch, with ``rows`` unchanged.

    Raises:
        ValueError: If the batch already has more than ``size`` rows.
    """
    have = rows.values.shape[0]
    if have > size:
        raise ValueError(f"{have} rows don't fit a batch of {size}")
    extra = size - have
    if not extra:
        return rows
    return Rows(
        values=np.concatenate(
            [rows.values, np.full((extra, rows.values.shape[1]), np.nan, np.float32)]
        ),
        group_id=np.concatenate([rows.group_id, np.full(extra, PADDING, np.int64)]),
        location=np.concatenate([rows.location, np.full(extra, -1, np.int64)]),
        month=np.concatenate([rows.month, np.full(extra, -1, np.int64)]),
        raw_count=np.concatenate([rows.raw_count, np.zeros(extra, np.int32)]),
        rows=rows.rows,
    )


def dense_rows(
    values: np.ndarray,
    raw_counts: np.ndarray,
    first_location: int,
    variable_code: int,
    batch_groups: int,
) -> Iterator[Rows]:
    """A dense batch's groups as fixed-shape rows, leaving out empty location-months.

    A location-month with no values at all (before the read filter) isn't a group:
    a station's months outside its record, say. It's left out here, so it costs
    nothing to fit. One whose values the read filter removed (a dry month) is kept,
    and counted as too short, so the share of values on the bound is right.

    Args:
        values: float32 (L, M, S) from a DenseBatch.
        raw_counts: int32 (L, M) from the same batch.
        first_location: The batch's first location.
        variable_code: The variable's code, for group IDs.
        batch_groups: Rows per batch.

    Yields:
        Rows: Batches of ``batch_groups`` rows, in (location, month) order; the
        last is padded.
    """
    n_loc, n_month, slots = values.shape
    present = np.flatnonzero(raw_counts.reshape(-1) > 0)
    flat = values.reshape(n_loc * n_month, slots)[present]
    location = (present // n_month).astype(np.int64) + first_location
    month = (present % n_month).astype(np.int64)
    ids = group_ids(variable_code, location, month)
    counts = raw_counts.reshape(-1)[present].astype(np.int32)
    for start in range(0, len(present), batch_groups):
        stop = min(start + batch_groups, len(present))
        rows = Rows(
            flat[start:stop],
            ids[start:stop],
            location[start:stop],
            month[start:stop],
            counts[start:stop],
            stop - start,
        )
        yield pad_rows(rows, batch_groups)


def width_bucket(count: int) -> int:
    """The width a ragged group of ``count`` values is padded to.

    Args:
        count: The group's values.

    Returns:
        int: The next power of two at or above ``count``, and at least MIN_WIDTH.
    """
    return max(MIN_WIDTH, 1 << max(0, int(count) - 1).bit_length())


def bucket_rows(width: int, value_budget: int) -> int:
    """Rows per batch for a ragged bucket: as many as the value budget allows, at least 1."""
    return max(1, value_budget // width)


def ragged_rows(
    values: np.ndarray,
    offsets: np.ndarray,
    location: np.ndarray,
    month: np.ndarray,
    raw_counts: np.ndarray,
    variable_code: int,
    value_budget: int,
) -> Iterator[tuple[int, Rows]]:
    """A ragged batch's groups as fixed-shape rows, bucketed by width.

    Args:
        values: float32, the groups' values one after another.
        offsets: int64, CSR offsets into ``values``.
        location: int64, each group's location.
        month: int64, each group's month index.
        raw_counts: int32, each group's values before the read filter.
        variable_code: The variable's code, for group IDs.
        value_budget: Values per batch, which sets each bucket's rows.

    Yields:
        tuple: Each bucket's width and a padded batch of its groups. Within a
        bucket, groups stay in (location, month) order.
    """
    sizes = np.diff(offsets)
    widths = np.array([width_bucket(n) for n in sizes], dtype=np.int64)
    ids = group_ids(variable_code, location, month)
    for width in np.unique(widths):
        members = np.flatnonzero(widths == width)
        per_batch = bucket_rows(int(width), value_budget)
        for start in range(0, len(members), per_batch):
            chosen = members[start : start + per_batch]
            block = np.full((len(chosen), int(width)), np.nan, np.float32)
            for row, g in enumerate(chosen):
                block[row, : sizes[g]] = values[offsets[g] : offsets[g + 1]]
            rows = Rows(
                block,
                ids[chosen],
                location[chosen],
                month[chosen],
                raw_counts[chosen].astype(np.int32),
                len(chosen),
            )
            yield int(width), pad_rows(rows, per_batch)


class Settings(NamedTuple):
    """A variable's preparation settings, static under jit.

    Attributes:
        lower: The lower bound, or None.
        upper: The upper bound, or None.
        resolution: The values' step (δ); noise is uniform within ±δ/2.
        floor: A point-mass value to count, or None.
        min_count: The fewest values a fit group needs.
        min_distinct: The fewest distinct values a fit group needs.
        distinct_per_term: Distinct values needed per term for a term count.
        term_counts: The term counts, ascending.
        seed: The noise seed.
        day_slots: A dense month's slots per day (24 for hourly data, 1 for daily),
            whose slot is (day - 1) * day_slots + hour; None for ragged variables,
            whose values have no times.
        min_days: The fewest days with values a fit group needs, or None.
        max_gap_hours: The longest stretch of the day with no values on any day of
            the month that a fit group may have, or None. Hours wrap at midnight.
    """

    lower: float | None
    upper: float | None
    resolution: float
    floor: float | None
    min_count: int
    min_distinct: int
    distinct_per_term: int
    term_counts: tuple[int, ...]
    seed: int
    day_slots: int | None = None
    min_days: int | None = None
    max_gap_hours: int | None = None


def settings_for(variable, plan, slots: int | None = None) -> Settings:
    """A variable's Settings, from its VariablePlan, the run's Plan and its layout.

    Args:
        variable: The VariablePlan.
        plan: The run's Plan.
        slots: A dense variable's slots per month (31 or 744), from
            ``reader.slots``; None for ragged.

    Returns:
        Settings: The variable's settings.

    Raises:
        ValueError: If a dense month isn't 31 days of slots, or the variable has a
            coverage rule but isn't hourly.
    """
    if slots is not None and slots % 31:
        raise ValueError(f"{variable.name}: {slots} slots isn't 31 days of slots")
    day_slots = None if slots is None else slots // 31
    if variable.coverage and day_slots != 24:
        raise ValueError(
            f"{variable.name}: a coverage rule needs hourly data (744 slots), not "
            f"{'a ragged variable' if slots is None else f'{slots} slots'}"
        )
    return Settings(
        lower=variable.lower_bound if variable.lower_bounded else None,
        upper=variable.upper_bound if variable.upper_bounded else None,
        resolution=variable.resolution,
        floor=variable.floor,
        min_count=variable.min_count,
        min_distinct=plan.min_distinct,
        distinct_per_term=plan.distinct_per_term,
        term_counts=plan.term_counts,
        seed=plan.seed,
        day_slots=day_slots,
        min_days=variable.min_days,
        max_gap_hours=variable.max_gap_hours,
    )


def _longest_gap(present: jax.Array) -> jax.Array:
    """Each row's longest run of False in a day of hours, wrapping at midnight.

    Args:
        present: bool (B, 24), the hours of the day with any value.

    Returns:
        jax.Array: int32 (B,), from 0 (every hour has values) to 24 (none has).
    """
    empty = jnp.concatenate([~present, ~present], axis=1)
    run = longest = jnp.zeros(present.shape[0], dtype=jnp.int32)
    for hour in range(empty.shape[1]):
        run = jnp.where(empty[:, hour], run + 1, 0)
        longest = jnp.maximum(longest, run)
    return jnp.minimum(longest, present.shape[1])


def dummy_quantiles(settings: Settings) -> jax.Array:
    """The fixed row's quantiles at DEFAULT_Y: what padding and swapped-out rows hold.

    They're a standard logistic distribution's quantiles, carried inside the
    variable's bounds by the inverse of the metalog's own transform (log, -log or
    logit). On the metalog's scale they're exactly a 2-term metalog, so OLS fits
    them exactly at every term count and the fit is feasible: the solver keeps it
    without the exchange method, and a fit batch's padding costs little.

    Args:
        settings: The variable's Settings, for its bounds.

    Returns:
        jax.Array: float64 (len(DEFAULT_Y),), strictly inside the bounds.
    """
    y = jnp.asarray(DEFAULT_Y, dtype=jnp.float64)
    z = jnp.log(y / (1 - y))
    if settings.lower is not None and settings.upper is not None:
        return settings.lower + (settings.upper - settings.lower) * jax.nn.sigmoid(z)
    if settings.lower is not None:
        return settings.lower + jnp.exp(z)
    if settings.upper is not None:
        return settings.upper - jnp.exp(-z)
    return z


def _noise(group_id: jax.Array, slots: int, seed: int) -> jax.Array:
    """Uniform noise in [-1/2, 1/2) for one group, keyed by its ID alone."""
    key = jax.random.key(seed)
    key = jax.random.fold_in(key, (group_id >> 32).astype(jnp.uint32))
    key = jax.random.fold_in(key, (group_id & 0xFFFFFFFF).astype(jnp.uint32))
    return jax.random.uniform(key, (slots,), dtype=jnp.float64) - 0.5


@partial(jax.jit, static_argnames="settings")
def prepare(values: jax.Array, group_id: jax.Array, settings: Settings) -> Prepared:
    """Count, check, dequantize and summarize a batch of groups.

    Args:
        values: float32 (B, S), NaN where there's no value.
        group_id: int64 (B,), PADDING for filler rows.
        settings: The variable's Settings.

    Returns:
        Prepared: Quantiles at DEFAULT_Y for every row (a fixed row where a group
        isn't fit), with each group's counts, skip reason and eligible term counts.
    """
    v = values.astype(jnp.float64)
    valid = jnp.isfinite(v)
    n = valid.sum(axis=1).astype(jnp.int32)
    # Distinct values: changes between consecutive sorted values (NaN sorts last)
    ordered = jnp.sort(v, axis=1)
    pairs = valid.sum(axis=1)[:, None] > jnp.arange(1, v.shape[1])[None, :]
    changes = (jnp.diff(ordered, axis=1) > 0) & pairs
    distinct = jnp.where(n > 0, 1 + changes.sum(axis=1), 0).astype(jnp.int32)
    if settings.floor is None:
        at_floor = jnp.zeros_like(n)
    else:
        near = jnp.abs(v - settings.floor) <= settings.resolution / 2
        at_floor = (near & valid).sum(axis=1).astype(jnp.int32)
    sparse = jnp.zeros(v.shape[0], dtype=bool)
    if settings.day_slots is None:
        days = jnp.full_like(n, -1)
    else:
        # A dense month's slot is (day - 1) * day_slots + hour
        by_day = valid.reshape(v.shape[0], -1, settings.day_slots)
        days = by_day.any(axis=2).sum(axis=1).astype(jnp.int32)
        if settings.min_days is not None:
            sparse |= days < settings.min_days
        if settings.max_gap_hours is not None:
            sparse |= _longest_gap(by_day.any(axis=1)) > settings.max_gap_hours
    skip = jnp.select(
        [
            group_id == PADDING,
            n < settings.min_count,
            sparse,
            distinct < settings.min_distinct,
        ],
        [
            Skip.PADDING,
            Skip.TOO_FEW_VALUES,
            Skip.TOO_LITTLE_COVERAGE,
            Skip.TOO_FEW_DISTINCT,
        ],
        Skip.FITTED,
    ).astype(jnp.int32)
    noise = (
        jax.vmap(lambda g: _noise(g, v.shape[1], settings.seed))(group_id)
        * settings.resolution
    )
    if settings.lower is not None:
        noise = jnp.maximum(noise, -(v - settings.lower) / 2)
    if settings.upper is not None:
        noise = jnp.minimum(noise, (settings.upper - v) / 2)
    fitted = (skip == Skip.FITTED)[:, None]
    rows = jnp.where(fitted & valid, v + noise, jnp.nan)
    # A row that isn't fit has no values left, and takes the fixed row's quantiles
    x = jnp.where(
        fitted,
        jnp.nanquantile(rows, jnp.asarray(DEFAULT_Y), axis=1).T,
        dummy_quantiles(settings)[None, :],
    )
    terms = jnp.asarray(settings.term_counts)
    eligible = distinct[:, None] >= settings.distinct_per_term * terms[None, :]
    # A row that isn't fit still needs one eligible term count, so selection is defined
    eligible = eligible.at[:, 0].set(eligible[:, 0] | ~fitted[:, 0])
    return Prepared(x, n, distinct, at_floor, skip, eligible, days)
