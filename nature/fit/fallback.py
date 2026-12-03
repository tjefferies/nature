"""Fitting: the library's OLS-first, Feasible-fallback grid, then per-group selection.

``fit_grid`` with ``MetalogFitMethod.Feasible`` and a ``num_terms`` grid fits every
group at every term count by OLS first, keeps each fit that's already feasible, and
runs the exchange method only on the rest. Its ``iterations`` are 0 where the OLS
fit was kept. So every fit it returns is a valid distribution, and a fit "used the
fallback" exactly when its iterations are above 0.

Only the groups ``prepare`` marked FITTED are fit. ``fit_batches`` gathers them from
all of a reader batch's prepared batches into fit batches of a few fixed sizes (see
``fit_sizes``). Prepared batches are shaped by their values, so a ragged bucket of
short groups can have 524,288 rows and only a handful of groups to fit, or none;
the fitter's work follows rows, so fitting those shapes would mostly fit padding.
A fit batch's own padding is the fixed row from ``prepare.dummy_quantiles``, which
OLS fits exactly, so the solver keeps it without the exchange method.

Each group then keeps its lowest-KS fit among the term counts it has enough distinct
values for. That's a masked argmin per row: ``find_best_config`` picks one
configuration across a whole array, so it can't choose per group.

If the solver can't certify some fit, the grid raises for the whole fit batch. The
failing groups are then found by bisection, refitting with the others swapped for
the fixed row, so the batch keeps its shape and nothing compiles again. They're
reported as not certified, and the batch is fit without them.
"""

import enum
from collections.abc import Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify
from metalog_jax.feasibility.a_star import DEFAULT_CHUNK_SIZE
from metalog_jax.grid_search import fit_grid
from metalog_jax.utils import DEFAULT_Y

from .prepare import Prepared, Skip

# Coefficients are stored zero-padded to the largest term count
METHOD_OLS, METHOD_FALLBACK = 0, 1
# The smallest fit batch (unless the plan's batch_groups is smaller): a reader
# batch's last fit batch is padded up to a power of two of at least this many rows
MIN_FIT_ROWS = 1024


class Certification(enum.IntEnum):
    """An extra skip reason, after Skip's: the solver couldn't certify a fit."""

    NOT_CERTIFIED = len(Skip)


class Fits(NamedTuple):
    """One prepared batch's chosen fits, on the host, one row per input row.

    Rows that weren't fit (skipped, filler, or not certified) hold filler: the
    smallest term count, METHOD_OLS, zero coefficients and iterations, NaN KS, and
    no OLS fit kept. Their ``skip`` says why.

    Attributes:
        num_terms: int32 (B,), the chosen term count.
        method: uint8 (B,), METHOD_OLS or METHOD_FALLBACK.
        coefficients: float64 (B, max terms), zero-padded past ``num_terms``.
        ks: float64 (B,), the chosen fit's KS distance at DEFAULT_Y.
        ks_by_terms: float64 (B, T), the KS at every term count.
        ols_feasible: bool (B, T), the term counts whose OLS fit was kept.
        iterations: int32 (B, T), the exchange iterations at every term count.
        skip: int32 (B,), a Skip, or Certification.NOT_CERTIFIED.
    """

    num_terms: np.ndarray
    method: np.ndarray
    coefficients: np.ndarray
    ks: np.ndarray
    ks_by_terms: np.ndarray
    ols_feasible: np.ndarray
    iterations: np.ndarray
    skip: np.ndarray


def fit_sizes(count: int, most: int) -> list[int]:
    """The fit batches for ``count`` groups, each size from a small fixed set.

    As many batches of ``most`` rows as fill, then one for the rest, padded up to a
    power of two of at least min(MIN_FIT_ROWS, most) rows, and at most ``most``. So
    each size compiles once, and only the last batch is padded.

    Args:
        count: The groups to fit.
        most: The most rows in a fit batch: the plan's ``batch_groups``.

    Returns:
        list[int]: Each fit batch's rows, in order; empty for no groups.
    """
    sizes = [most] * (count // most)
    rest = count - most * len(sizes)
    if rest:
        smallest = min(MIN_FIT_ROWS, most)
        sizes.append(min(most, max(smallest, 1 << (rest - 1).bit_length())))
    return sizes


def _grid(
    x: jax.Array, params, term_counts: tuple[int, ...], chunk_size: int | None = None
):
    """The Feasible grid on a batch.

    y is broadcast to x's shape: with a 1-D y and a batched x, the Feasible grid
    can't index y's rows. ``chunk_size`` None is metalog-jax's default.
    """
    y = jnp.broadcast_to(jnp.asarray(DEFAULT_Y, dtype=x.dtype), x.shape)
    return fit_grid(
        x,
        y,
        params,
        num_terms=list(term_counts),
        on_infeasible="flag",
        chunk_size=chunk_size or DEFAULT_CHUNK_SIZE,
    )


@jax.jit
def _select(
    ks: jax.Array,
    eligible: jax.Array,
    iterations: jax.Array,
    a: jax.Array,
    terms: jax.Array,
):
    """Each row's lowest-KS eligible term count, and that fit's values."""
    best = jnp.argmin(jnp.where(eligible, ks, jnp.inf), axis=1)
    rows = jnp.arange(ks.shape[0])
    return terms[best], iterations[rows, best], a[rows, best], ks[rows, best]


def _without(x: jax.Array, rows: np.ndarray, dummy: jax.Array) -> jax.Array:
    """The batch, with the given rows swapped for the fixed row."""
    mask = np.zeros(x.shape[0], dtype=bool)
    mask[rows] = True
    return jnp.where(jnp.asarray(mask)[:, None], dummy[None, :], x)


def _uncertified(
    x: jax.Array, candidates: np.ndarray, others: np.ndarray, dummy: jax.Array, fit
) -> list[int]:
    """The rows among ``candidates`` whose fits can't be certified, by bisection.

    Every call keeps x's shape: rows outside the half being tested, and rows
    already found, are swapped for the fixed row.
    """
    try:
        fit(_without(x, others, dummy))
        return []
    except checkify.JaxRuntimeError:
        if len(candidates) == 1:
            return [int(candidates[0])]
    half = len(candidates) // 2
    left, right = candidates[:half], candidates[half:]
    found = _uncertified(x, left, np.concatenate([others, right]), dummy, fit)
    return found + _uncertified(
        x,
        right,
        np.concatenate([others, left, np.array(found, dtype=np.int64)]),
        dummy,
        fit,
    )


def _unfit(rows: int, term_counts: tuple[int, ...]) -> dict[str, np.ndarray]:
    """The filler Fits fields for ``rows`` rows that aren't fit."""
    terms = len(term_counts)
    return {
        "num_terms": np.full(rows, term_counts[0], dtype=np.int32),
        "method": np.full(rows, METHOD_OLS, dtype=np.uint8),
        "coefficients": np.zeros((rows, max(term_counts))),
        "ks": np.full(rows, np.nan),
        "ks_by_terms": np.full((rows, terms), np.nan),
        "ols_feasible": np.zeros((rows, terms), dtype=bool),
        "iterations": np.zeros((rows, terms), dtype=np.int32),
    }


def _fit_rows(
    x: np.ndarray,
    eligible: np.ndarray,
    size: int,
    params,
    term_counts: tuple[int, ...],
    dummy_x: jax.Array,
    chunk_size: int | None,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Fit groups' quantiles as one batch of ``size`` rows, padded with the fixed row.

    Returns:
        tuple: Each group's chosen fit, as Fits fields, and whether it was certified.
    """
    count, pad = len(x), size - len(x)
    batch = jnp.asarray(
        np.concatenate([x, np.broadcast_to(np.asarray(dummy_x), (pad, x.shape[1]))])
    )
    # Padding is never chosen from; every row just needs one eligible term count
    eligible = np.concatenate([eligible, np.ones((pad, eligible.shape[1]), bool)])

    def fit(rows: jax.Array):
        result = _grid(rows, params, term_counts, chunk_size)
        jax.block_until_ready(result.ks_dist)
        return result

    certified = np.ones(count, dtype=bool)
    try:
        result = fit(batch)
    except checkify.JaxRuntimeError:
        bad = _uncertified(
            batch, np.arange(count), np.arange(count, size), dummy_x, fit
        )
        certified[bad] = False
        result = fit(_without(batch, np.array(bad, dtype=np.int64), dummy_x))
    iterations = result.iterations.astype(jnp.int32)
    chosen, chosen_iterations, a, ks = _select(
        result.ks_dist, eligible, iterations, result.metalog.a, jnp.asarray(term_counts)
    )
    fields = {
        "num_terms": np.asarray(chosen, dtype=np.int32),
        "method": np.where(
            np.asarray(chosen_iterations) > 0, METHOD_FALLBACK, METHOD_OLS
        ).astype(np.uint8),
        "coefficients": np.asarray(a, dtype=np.float64),
        "ks": np.asarray(ks, dtype=np.float64),
        "ks_by_terms": np.asarray(result.ks_dist, dtype=np.float64),
        "ols_feasible": np.asarray(iterations) == 0,
        "iterations": np.asarray(iterations),
    }
    return {name: values[:count] for name, values in fields.items()}, certified


def fit_batches(
    batches: Sequence[Prepared],
    params,
    term_counts: tuple[int, ...],
    dummy_x: jax.Array,
    most: int,
    chunk_size: int | None = None,
) -> list[Fits]:
    """Fit the groups of several prepared batches, and choose each group's fit.

    The groups marked FITTED are gathered on the host, from every batch that has
    any, into fit batches of ``fit_sizes`` rows; the other rows aren't fit. Gathering
    on the host costs one copy of those batches' quantiles, and keeps every device
    shape fixed, so nothing compiles as the data changes.

    Args:
        batches: Prepared batches, from ``prepare``, such as one reader batch's.
        params: The variable's MetalogParameters (Feasible).
        term_counts: The grid's term counts.
        dummy_x: The fixed row's quantiles, from ``prepare.dummy_quantiles``.
        most: The most rows in a fit batch: the plan's ``batch_groups``.
        chunk_size: The plan's ``chunk_size``: the most fits the solver runs in one
            call. None is metalog-jax's default.

    Returns:
        list[Fits]: One per batch, row for row. Groups the solver couldn't certify
        are marked Certification.NOT_CERTIFIED.
    """
    skips = [np.asarray(p.skip).copy() for p in batches]
    fields = [_unfit(len(skip), term_counts) for skip in skips]
    found = [(i, np.flatnonzero(skip == Skip.FITTED)) for i, skip in enumerate(skips)]
    found = [(i, rows) for i, rows in found if rows.size]
    if found:
        x = np.concatenate([np.asarray(batches[i].x)[rows] for i, rows in found])
        eligible = np.concatenate(
            [np.asarray(batches[i].eligible)[rows] for i, rows in found]
        )
        owner = np.concatenate([np.full(rows.size, i) for i, rows in found])
        row = np.concatenate([rows for _, rows in found])
        start = 0
        for size in fit_sizes(len(x), most):
            part = slice(start, min(start + size, len(x)))
            done, certified = _fit_rows(
                x[part], eligible[part], size, params, term_counts, dummy_x, chunk_size
            )
            for i in np.unique(owner[part]):
                mine = owner[part] == i
                good = mine & certified
                for name, values in done.items():
                    fields[i][name][row[part][good]] = values[good]
                skips[i][row[part][mine & ~certified]] = Certification.NOT_CERTIFIED
            start = part.stop
    return [
        Fits(**f, skip=skip.astype(np.int32))
        for f, skip in zip(fields, skips, strict=True)
    ]
