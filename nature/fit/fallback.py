"""Fitting: the library's OLS-first, Feasible-fallback grid, then per-group selection.

``fit_grid`` with ``MetalogFitMethod.Feasible`` and a ``num_terms`` grid fits every
group at every term count by OLS first, keeps each fit that's already feasible, and
runs the exchange method only on the rest. Its ``iterations`` are 0 where the OLS
fit was kept. So every fit it returns is a valid distribution, and a fit "used the
fallback" exactly when its iterations are above 0.

Only the groups ``prepare`` marked FITTED are fit. ``FitQueue`` gathers them from
every prepared batch of successive reader batches into fit batches of ``batch_groups``
rows, and the last into one of a few fixed sizes (see ``fit_sizes``). Prepared
batches are shaped by their values, so a ragged bucket of short groups can have
524,288 rows and only a handful of groups to fit, or none, and a reader batch of
long groups may hold a fifth of a fit batch; the fitter's work follows rows, so
fitting the prepared shapes would mostly fit padding, in small calls. A fit
batch's own padding is the fixed row from ``prepare.dummy_quantiles``, which OLS
fits exactly, so the solver keeps it without the exchange method.

Each group then keeps its lowest-KS fit among the term counts it has enough distinct
values for. That's a masked argmin per row: ``find_best_config`` picks one
configuration across a whole array, so it can't choose per group.

If the solver can't certify some fit, the grid raises for the whole fit batch. The
failing groups are then found by bisection, refitting with the others swapped for
the fixed row, so the batch keeps its shape and nothing compiles again. They're
reported as not certified, and the batch is fit without them.
"""

import collections
import dataclasses
import enum
from collections.abc import Iterator, Sequence
from typing import Any, NamedTuple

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


def on_host(prepared: Prepared) -> Prepared:
    """A prepared batch's per-row arrays on the host, without its quantiles (x None)."""
    return prepared._replace(
        x=None, **{f: np.asarray(getattr(prepared, f)) for f in Prepared._fields[1:]}
    )


@dataclasses.dataclass
class _Waiting:
    """A reader batch whose groups are being fit: what ``ready`` returns, so far."""

    tag: Any
    prepared: list[Prepared]
    fields: list[dict[str, np.ndarray]]
    skips: list[np.ndarray]
    left: int = 0


class _Groups(NamedTuple):
    """Some of one prepared batch's groups, waiting to be fit."""

    waiting: _Waiting
    batch: int
    rows: np.ndarray
    x: np.ndarray
    eligible: np.ndarray

    def split(self, n: int) -> tuple["_Groups", "_Groups"]:
        """The first n groups, and the rest."""
        head, tail = (
            self._replace(rows=self.rows[s], x=self.x[s], eligible=self.eligible[s])
            for s in (slice(None, n), slice(n, None))
        )
        return head, tail


class FitQueue:
    """Groups from successive reader batches, fit together in fit batches of ``most``.

    Only the groups ``prepare`` marked FITTED are fit; the other rows aren't. A
    reader batch can hold far fewer groups than a fit batch, so its groups wait
    here, on the host, until ``most`` have gathered from as many reader batches as
    it takes; ``finish`` fits the rest, padded to one of ``fit_sizes``. So nearly
    every fit batch is full, at one shape, and each size compiles once.

    Reader batches come back from ``ready`` in the order they were added, each once
    all its groups are fit. While one waits, the queue keeps only its groups'
    quantiles and its per-row arrays (``on_host``): not its values, nor the
    quantiles of rows that aren't fit, so waiting costs little memory, and nothing
    on the device. Gathering on the host costs one copy of each prepared batch
    that has groups to fit, and keeps every device shape fixed as the data changes.

    Attributes:
        fit_batches: How many fit batches have run.
    """

    def __init__(
        self,
        params,
        term_counts: tuple[int, ...],
        dummy_x: jax.Array,
        most: int,
        chunk_size: int | None = None,
    ):
        """A queue for one variable's groups.

        Args:
            params: The variable's MetalogParameters (Feasible).
            term_counts: The grid's term counts.
            dummy_x: The fixed row's quantiles, from ``prepare.dummy_quantiles``.
            most: The most rows in a fit batch: the plan's ``batch_groups``.
            chunk_size: The plan's ``chunk_size``: the most fits the solver runs in
                one call. None is metalog-jax's default.
        """
        self.params, self.term_counts, self.dummy_x = params, term_counts, dummy_x
        self.most, self.chunk_size = most, chunk_size
        self.fit_batches = 0
        self._waiting: collections.deque[_Waiting] = collections.deque()
        self._groups: collections.deque[_Groups] = collections.deque()
        self._count = 0

    def add(self, batches: Sequence[Prepared], tag: Any = None) -> None:
        """Queue a reader batch's prepared batches, and fit every full fit batch.

        Args:
            batches: The reader batch's prepared batches, from ``prepare``.
            tag: Anything, returned with the reader batch's fits, such as its rows.
        """
        prepared = [on_host(p) for p in batches]
        waiting = _Waiting(
            tag,
            prepared,
            [_unfit(len(p.skip), self.term_counts) for p in prepared],
            [p.skip.copy() for p in prepared],
        )
        for i, (device, host) in enumerate(zip(batches, prepared, strict=True)):
            rows = np.flatnonzero(host.skip == Skip.FITTED)
            if rows.size:
                x = np.asarray(device.x)[rows]
                self._groups.append(_Groups(waiting, i, rows, x, host.eligible[rows]))
                waiting.left += rows.size
                self._count += rows.size
        self._waiting.append(waiting)
        while self._count >= self.most:
            self._fit(self.most)

    def finish(self) -> None:
        """Fit every group still waiting."""
        for size in fit_sizes(self._count, self.most):
            self._fit(size)

    def ready(self) -> Iterator[tuple[Any, list[Prepared], list[Fits]]]:
        """The reader batches whose groups are all fit, in the order they were added.

        Yields:
            tuple: Each one's tag, its prepared batches (``on_host``), and one Fits
            per prepared batch, row for row. Groups the solver couldn't certify are
            marked Certification.NOT_CERTIFIED.
        """
        while self._waiting and self._waiting[0].left == 0:
            w = self._waiting.popleft()
            fits = [
                Fits(**f, skip=skip.astype(np.int32))
                for f, skip in zip(w.fields, w.skips, strict=True)
            ]
            yield w.tag, w.prepared, fits

    def _fit(self, size: int) -> None:
        """Fit the first ``size`` waiting groups (or all, padded, if fewer)."""
        parts, count = [], 0
        while self._groups and count < size:
            groups = self._groups.popleft()
            if count + len(groups.rows) > size:
                groups, rest = groups.split(size - count)
                self._groups.appendleft(rest)
            parts.append(groups)
            count += len(groups.rows)
        self._count -= count
        done, certified = _fit_rows(
            np.concatenate([g.x for g in parts]),
            np.concatenate([g.eligible for g in parts]),
            size,
            self.params,
            self.term_counts,
            self.dummy_x,
            self.chunk_size,
        )
        self.fit_batches += 1
        start = 0
        for g in parts:
            part = slice(start, start + len(g.rows))
            ok = certified[part]
            fields = g.waiting.fields[g.batch]
            for name, values in done.items():
                fields[name][g.rows[ok]] = values[part][ok]
            g.waiting.skips[g.batch][g.rows[~ok]] = Certification.NOT_CERTIFIED
            g.waiting.left -= len(g.rows)
            start = part.stop


def fit_batches(
    batches: Sequence[Prepared],
    params,
    term_counts: tuple[int, ...],
    dummy_x: jax.Array,
    most: int,
    chunk_size: int | None = None,
) -> list[Fits]:
    """Fit the groups of several prepared batches at once: a FitQueue of one.

    Args:
        batches: Prepared batches, from ``prepare``.
        params: The variable's MetalogParameters (Feasible).
        term_counts: The grid's term counts.
        dummy_x: The fixed row's quantiles, from ``prepare.dummy_quantiles``.
        most: The most rows in a fit batch: the plan's ``batch_groups``.
        chunk_size: The plan's ``chunk_size``; None is metalog-jax's default.

    Returns:
        list[Fits]: One per batch, row for row, as FitQueue.ready returns them.
    """
    queue = FitQueue(params, term_counts, dummy_x, most, chunk_size)
    queue.add(batches)
    queue.finish()
    ((_, _, fits),) = queue.ready()
    return fits
