# Copyright: Travis Jefferies 2026
"""Tests for the Feasible grid, per-group selection, and isolating uncertified fits."""

import dataclasses
from types import SimpleNamespace
from unittest import mock

import jax.numpy as jnp
import numpy as np
from absl.testing import absltest
from jax.experimental import checkify
from metalog_jax.feasibility.a_star import DEFAULT_CHUNK_SIZE
from metalog_jax.metalog import Metalog
from metalog_jax.utils import DEFAULT_Y

from nature import plan as plans
from nature.data import reader, sample
from nature.fit import fallback, prepare
from tests.stores import SampleStores

LOCAL = plans.load(plans.DEFAULT_PLAN.with_name("plan.local.json"))
RAIN = LOCAL.datasets["dense_sample"].variables["rain"]
SETTINGS = prepare.settings_for(RAIN, LOCAL)
FITTED, SKIPPED = prepare.Skip.FITTED, prepare.Skip.TOO_FEW_VALUES
TERMS, WIDTH, UNFIT, PADDING = (3, 5), len(DEFAULT_Y), -1.0, -2.0


def _marked(skip: list, b: int) -> prepare.Prepared:
    """A prepared batch whose fitted rows hold their marker, 100 * b + row."""
    skip = np.asarray(skip, dtype=np.int32)
    x = np.full((len(skip), WIDTH), UNFIT)
    x[skip == FITTED] = (100.0 * b + np.flatnonzero(skip == FITTED))[:, None]
    zeros = jnp.zeros(len(skip), dtype=jnp.int32)
    return prepare.Prepared(
        x=jnp.asarray(x),
        n=zeros,
        distinct=zeros,
        at_floor=zeros,
        skip=jnp.asarray(skip),
        eligible=jnp.ones((len(skip), len(TERMS)), dtype=bool),
        days=zeros - 1,
    )


def _fake_grid(calls: list, bad=()):
    """A stand-in for fit_grid that records each batch's rows.

    Each fit's KS and first coefficient are its row's marker, and a batch holding a
    marker in ``bad`` can't be certified.
    """

    def grid(batch, params, term_counts, chunk_size):
        x = np.asarray(batch)
        calls.append(x)
        v = x[:, 0]
        if np.isin(v, bad).any():
            raise checkify.JaxRuntimeError("not certified")
        a = np.zeros((len(v), len(term_counts), max(term_counts)))
        a[:, :, 0] = v[:, None]
        return SimpleNamespace(
            ks_dist=jnp.asarray(v[:, None] + np.array([0.0, 0.5])),
            iterations=jnp.zeros((len(v), len(term_counts)), dtype=jnp.int32),
            metalog=SimpleNamespace(a=jnp.asarray(a)),
        )

    return grid


class FitBatchesTest(SampleStores):
    """A real reader batch of wet-day rain: few values, so the fallback runs often."""

    @classmethod
    def setUpClass(cls):
        """Prepare the first reader batch's batches and fit them together, once."""
        super().setUpClass()
        b = next(reader.dense_batches(cls.dense, "rain", 0, sample.DENSE_CHUNK))
        rows = list(
            prepare.dense_rows(
                b.values, b.raw_counts, b.first_location, 1, LOCAL.batch_groups
            )
        )
        cls.prepared = [prepare.prepare(r.values, r.group_id, SETTINGS) for r in rows]
        cls.dummy = prepare.dummy_quantiles(SETTINGS)
        cls.fits = cls._fit(cls.prepared)

    @classmethod
    def _fit(cls, prepared):
        return fallback.fit_batches(
            prepared,
            RAIN.params(5),
            LOCAL.term_counts,
            cls.dummy,
            LOCAL.batch_groups,
            LOCAL.chunk_size,
        )

    def _each(self):
        """Each batch's prepared output, fits, and fitted rows."""
        self.assertGreater(len(self.prepared), 1)
        for p, f in zip(self.prepared, self.fits, strict=True):
            yield p, f, f.skip == prepare.Skip.FITTED

    def test_chosen_fit_is_the_best_eligible(self):
        """Each group's term count is eligible, with the lowest KS among those."""
        for p, f, fitted in self._each():
            eligible = np.asarray(p.eligible)[fitted]
            index = np.searchsorted(LOCAL.term_counts, f.num_terms[fitted])
            self.assertTrue(np.all(eligible[np.arange(len(index)), index]))
            best = np.where(eligible, f.ks_by_terms[fitted], np.inf).min(axis=1)
            np.testing.assert_array_equal(f.ks[fitted], best)

    def test_method_matches_iterations(self):
        """A fit is the fallback's exactly where the exchange method ran for it."""
        fallbacks = 0
        for _, f, fitted in self._each():
            index = np.searchsorted(LOCAL.term_counts, f.num_terms[fitted])
            iterations = f.iterations[fitted]
            ran = iterations[np.arange(len(index)), index] > 0
            np.testing.assert_array_equal(
                f.method[fitted] == fallback.METHOD_FALLBACK, ran
            )
            np.testing.assert_array_equal(f.ols_feasible[fitted], iterations == 0)
            fallbacks += int(ran.sum())
        self.assertGreater(fallbacks, 0)

    def test_chosen_fits_are_valid_and_zero_padded(self):
        """A rebuilt fit is increasing at DEFAULT_Y, and its padding is zero."""
        for _, f, fitted in self._each():
            for i in np.flatnonzero(fitted)[:8]:
                k = int(f.num_terms[i])
                metalog = Metalog(
                    metalog_params=RAIN.params(k), a=f.coefficients[i, :k]
                )
                q = np.asarray(metalog.ppf(np.asarray(DEFAULT_Y)))
                self.assertTrue(np.all(np.diff(q) > 0))
                self.assertTrue(np.all(np.abs(f.coefficients[i, k:]) == 0))

    def test_rows_that_are_not_fit_hold_filler(self):
        """Skips pass through; unfit rows hold filler, and the fixed row's quantiles."""
        for p, f, fitted in self._each():
            np.testing.assert_array_equal(f.skip, np.asarray(p.skip))
            self.assertTrue(np.all(f.num_terms[~fitted] == LOCAL.term_counts[0]))
            self.assertTrue(np.all(np.isnan(f.ks[~fitted])))
            self.assertTrue(np.all(f.coefficients[~fitted] == 0))
            self.assertTrue(np.all(f.iterations[~fitted] == 0))
            np.testing.assert_allclose(
                np.asarray(p.x)[~fitted],
                np.broadcast_to(self.dummy, ((~fitted).sum(), len(DEFAULT_Y))),
                rtol=1e-12,
            )

    def test_fitting_together_matches_fitting_alone(self):
        """A batch's fits don't depend on the batches it's gathered with.

        The solver's coefficients vary in about the ninth digit with a batch's
        makeup, so they're compared to a tolerance; the choices are exact.
        """
        for p, f, fitted in self._each():
            alone = self._fit([p])[0]
            np.testing.assert_array_equal(alone.skip, f.skip)
            for name in ("num_terms", "method", "iterations", "ols_feasible"):
                np.testing.assert_array_equal(
                    getattr(alone, name)[fitted], getattr(f, name)[fitted], name
                )
            np.testing.assert_allclose(alone.ks[fitted], f.ks[fitted], rtol=1e-6)
            np.testing.assert_allclose(
                alone.coefficients[fitted],
                f.coefficients[fitted],
                rtol=1e-6,
                atol=1e-9,
            )


class DummyRowTest(absltest.TestCase):
    """The fixed row is inside the bounds, and OLS fits it at every term count."""

    def test_the_fixed_row_needs_no_exchange_method(self):
        """For each boundedness, the solver keeps the fixed row's OLS fits."""
        variants = {
            "lower": RAIN,
            "unbounded": dataclasses.replace(RAIN, boundedness="UNBOUNDED"),
            "upper": dataclasses.replace(
                RAIN, boundedness="STRICTLY_UPPER_BOUND", upper_bound=40.0
            ),
            "bounded": dataclasses.replace(
                RAIN, boundedness="BOUNDED", lower_bound=2.0, upper_bound=7.0
            ),
        }
        for label, variable in variants.items():
            with self.subTest(label):
                settings = prepare.settings_for(variable, LOCAL)
                dummy = np.asarray(prepare.dummy_quantiles(settings))
                if settings.lower is not None:
                    self.assertGreater(dummy.min(), settings.lower)
                if settings.upper is not None:
                    self.assertLess(dummy.max(), settings.upper)
                self.assertTrue(np.all(np.diff(dummy) > 0))
                result = fallback._grid(
                    jnp.tile(dummy, (LOCAL.batch_groups, 1)),
                    variable.params(3),
                    LOCAL.term_counts,
                    LOCAL.chunk_size,
                )
                self.assertTrue(np.all(np.asarray(result.iterations) == 0))
                self.assertTrue(np.all(np.asarray(result.feasible)))


class GatherTest(absltest.TestCase):
    """Only fitted rows are fit, in fixed sizes, and results go back to their rows."""

    def test_fit_sizes(self):
        """Full batches, then the rest padded to a power of two in range."""
        self.assertEqual(fallback.fit_sizes(0, 131072), [])
        self.assertEqual(fallback.fit_sizes(10, 131072), [1024])
        self.assertEqual(fallback.fit_sizes(25195, 131072), [32768])
        self.assertEqual(fallback.fit_sizes(131072, 131072), [131072])
        self.assertEqual(fallback.fit_sizes(300000, 131072), [131072, 131072, 65536])
        self.assertEqual(fallback.fit_sizes(95, 64), [64, 64])
        self.assertEqual(fallback.fit_sizes(3, 64), [64])

    def _check(self, skips, fits, first: int = 0, bad=()):
        """Each fitted row got its own marker back; every other row holds filler."""
        for b, (skip, f) in enumerate(zip(skips, fits, strict=True), start=first):
            for r, reason in enumerate(skip):
                marker = 100.0 * b + r
                if reason == FITTED and marker not in bad:
                    self.assertEqual(f.skip[r], FITTED)
                    self.assertEqual(f.ks[r], marker)
                    self.assertEqual(f.coefficients[r, 0], marker)
                    self.assertEqual(f.num_terms[r], 3)
                else:
                    expected = (
                        fallback.Certification.NOT_CERTIFIED
                        if reason == FITTED
                        else reason
                    )
                    self.assertEqual(f.skip[r], expected)
                    self.assertTrue(np.isnan(f.ks[r]))

    def test_results_return_to_their_rows(self):
        """Rows from several batches are fit together; each gets its own fit back."""
        skips = [
            [FITTED, SKIPPED, FITTED, FITTED, prepare.Skip.PADDING],
            [SKIPPED, SKIPPED],
            [FITTED, FITTED, SKIPPED, FITTED],
        ]
        bad, calls = (2.0, 203.0), []
        with mock.patch.object(fallback, "_grid", _fake_grid(calls, bad)):
            fits = fallback.fit_batches(
                [_marked(s, b) for b, s in enumerate(skips)],
                None,
                TERMS,
                jnp.full(WIDTH, PADDING),
                most=4,
            )
        self.assertNotIn(UNFIT, np.concatenate(calls))
        self.assertEqual({len(c) for c in calls}, {4})
        self._check(skips, fits, bad=bad)

    def test_groups_wait_across_reader_batches(self):
        """Fit batches fill from successive reader batches, which return in order."""
        readers = [
            [[FITTED, SKIPPED, FITTED, FITTED]],
            [[SKIPPED, SKIPPED]],
            [[FITTED], [SKIPPED, FITTED, FITTED]],
        ]
        calls, first, b = [], {}, 0
        with mock.patch.object(fallback, "_grid", _fake_grid(calls)):
            queue = fallback.FitQueue(None, TERMS, jnp.full(WIDTH, PADDING), most=4)
            for tag, skips in enumerate(readers):
                first[tag] = b
                queue.add([_marked(s, b + i) for i, s in enumerate(skips)], tag)
                b += len(skips)
                if tag < 2:
                    # Three groups so far: no full fit batch, so nothing is ready
                    self.assertEqual((calls, list(queue.ready())), ([], []))
            # The first fit batch took reader batch 0's groups and one of 2's
            self.assertEqual(sorted(calls[0][:, 0].tolist()), [0.0, 2.0, 3.0, 200.0])
            ready = list(queue.ready())
            self.assertEqual([tag for tag, _, _ in ready], [0, 1])
            queue.finish()
            ready += list(queue.ready())
        self.assertEqual([len(c) for c in calls], [4, 4])
        self.assertEqual([tag for tag, _, _ in ready], [0, 1, 2])
        for tag, prepared, fits in ready:
            self.assertIsNone(prepared[0].x)
            self.assertIsInstance(prepared[0].n, np.ndarray)
            self._check(readers[tag], fits, first=first[tag])

    def test_a_batch_with_nothing_to_fit_is_not_fit(self):
        """No fitted rows: no fit at all, and every row holds filler."""
        skip = jnp.full(3, prepare.Skip.TOO_FEW_VALUES, dtype=jnp.int32)
        zeros = jnp.zeros(3, dtype=jnp.int32)
        empty = prepare.Prepared(
            jnp.zeros((3, len(DEFAULT_Y))),
            zeros,
            zeros,
            zeros,
            skip,
            jnp.ones((3, 2), dtype=bool),
            zeros - 1,
        )
        with mock.patch.object(fallback, "_grid") as grid:
            (fits,) = fallback.fit_batches(
                [empty], None, (3, 5), jnp.zeros(len(DEFAULT_Y)), most=4
            )
        grid.assert_not_called()
        np.testing.assert_array_equal(fits.skip, np.asarray(skip))


class ChunkSizeTest(absltest.TestCase):
    """The plan's chunk size reaches the solver."""

    def test_chunk_size_reaches_fit_grid(self):
        """A plan's chunk size is passed on; None means metalog-jax's default."""
        x = np.zeros((4, len(DEFAULT_Y)))
        for given, passed in ((1024, 1024), (None, DEFAULT_CHUNK_SIZE)):
            with mock.patch.object(fallback, "fit_grid") as fit_grid:
                fallback._grid(x, RAIN.params(5), LOCAL.term_counts, given)
            self.assertEqual(fit_grid.call_args.kwargs["chunk_size"], passed)


class BisectionTest(absltest.TestCase):
    """Uncertified rows are found by bisection, at the batch's shape."""

    def test_finds_exactly_the_failing_rows(self):
        """Only rows carrying the marker are reported, and shapes never change."""
        rows, width, bad = 64, 4, {5, 6, 41}
        x = (
            np.tile(np.arange(width, dtype=np.float64), (rows, 1))
            + np.arange(rows)[:, None]
        )
        marker = -1.0
        x[list(bad), 0] = marker
        dummy = np.zeros(width)
        shapes = set()

        def fit(batch):
            batch = np.asarray(batch)
            shapes.add(batch.shape)
            if np.any(batch[:, 0] == marker):
                raise checkify.JaxRuntimeError("not certified")

        found = fallback._uncertified(
            x, np.arange(rows), np.array([], dtype=np.int64), dummy, fit
        )
        self.assertEqual(set(found), bad)
        self.assertEqual(shapes, {(rows, width)})


if __name__ == "__main__":
    absltest.main()
