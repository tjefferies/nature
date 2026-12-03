# Copyright: Travis Jefferies 2026
"""Tests for fixed-shape batches and preparing groups on the device."""

import dataclasses

import numpy as np
from absl.testing import absltest

from nature import plan as plans
from nature.data import reader, sample
from nature.fit import prepare
from tests.stores import SampleStores

LOCAL = plans.load(plans.DEFAULT_PLAN.with_name("plan.local.json"))
TEMP = prepare.settings_for(LOCAL.datasets["dense_sample"].variables["temp"], LOCAL)
RAIN = prepare.settings_for(LOCAL.datasets["dense_sample"].variables["rain"], LOCAL)
B = LOCAL.batch_groups


def _dense(store, variable: str) -> list[prepare.Rows]:
    rows = []
    for b in reader.dense_batches(store, variable, 0, sample.DENSE_LOCATIONS):
        rows += list(prepare.dense_rows(b.values, b.raw_counts, b.first_location, 0, B))
    return rows


class ShapesTest(SampleStores):
    """Every batch has one of a few fixed shapes, and every group is in one."""

    def test_dense_rows(self):
        """Dense groups fill rows of exactly B, in order, with filler at the end.

        The all-fill location-month isn't a group, so it isn't a row.
        """
        rows = _dense(self.dense, "temp")
        self.assertEqual({r.values.shape for r in rows}, {(B, sample.DAYS)})
        for r in rows:
            self.assertTrue(np.all(r.group_id[r.rows :] == prepare.PADDING))
            self.assertTrue(np.all(r.group_id[: r.rows] >= 0))
        months = np.concatenate([r.month[: r.rows] for r in rows])
        locations = np.concatenate([r.location[: r.rows] for r in rows])
        grid = [
            (loc, m)
            for loc in range(sample.DENSE_LOCATIONS)
            for m in range(sample.MONTHS)
            if (loc, m) != sample.EMPTY_GROUP
        ]
        self.assertEqual(list(zip(locations, months, strict=True)), grid)

    def test_width_bucket(self):
        """Widths are powers of two from MIN_WIDTH, at least the group's size."""
        self.assertEqual(
            [prepare.width_bucket(n) for n in (0, 1, 32, 33, 744, 3000)],
            [32, 32, 32, 64, 1024, 4096],
        )

    def test_ragged_rows(self):
        """Ragged groups land in power-of-two buckets, once each, values intact."""
        truth = sample.ragged_truth()
        seen, values = [], {}
        for batch in reader.ragged_batches(
            self.ragged, "ozone", 0, sample.RAGGED_LOCATIONS, LOCAL.value_budget
        ):
            for width, rows in prepare.ragged_rows(
                batch.values,
                batch.offsets,
                batch.location,
                batch.month,
                batch.raw_counts,
                0,
                LOCAL.value_budget,
            ):
                self.assertEqual(width & (width - 1), 0)
                self.assertEqual(
                    rows.values.shape,
                    (prepare.bucket_rows(width, LOCAL.value_budget), width),
                )
                for i in range(rows.rows):
                    key = (int(rows.location[i]), int(rows.month[i]))
                    seen.append(key)
                    row = rows.values[i]
                    values[key] = row[np.isfinite(row)]
        self.assertEqual(
            sorted(seen), list(zip(truth["location"], truth["month"], strict=True))
        )
        offsets = np.concatenate([[0], np.cumsum(truth["count"])])
        for g, key in enumerate(zip(truth["location"], truth["month"], strict=True)):
            np.testing.assert_array_equal(
                values[key], truth["values"][offsets[g] : offsets[g + 1]]
            )

    def test_pad_rows_refuses_overflow(self):
        """A batch with more rows than its shape raises."""
        rows = _dense(self.dense, "temp")[0]
        with self.assertRaisesRegex(ValueError, "don't fit"):
            prepare.pad_rows(rows, B - 1)


class PrepareTest(SampleStores):
    """Counts, skip reasons, dequantization and quantiles."""

    def _prepared(self, variable: str, settings):
        rows = _dense(self.dense, variable)
        return rows, [prepare.prepare(r.values, r.group_id, settings) for r in rows]

    def _group(self, rows, prepared, location: int, month: int):
        for r, p in zip(rows, prepared, strict=True):
            hit = np.flatnonzero((r.location == location) & (r.month == month))
            if len(hit):
                return r, p, int(hit[0])
        raise AssertionError("no such group")

    def test_skip_reasons_and_counts(self):
        """Edge groups are skipped for the right reason; padding is marked."""
        rows, prepared = self._prepared("temp", TEMP)
        _, p, i = self._group(rows, prepared, *sample.CONSTANT_GROUP)
        self.assertEqual(int(p.skip[i]), prepare.Skip.TOO_FEW_DISTINCT)
        self.assertEqual(int(p.distinct[i]), 1)
        self.assertEqual(int(p.at_floor[i]), int(p.n[i]))
        _, p, i = self._group(rows, prepared, *sample.SHORT_GROUP)
        self.assertEqual(
            (int(p.skip[i]), int(p.n[i])),
            (prepare.Skip.TOO_FEW_VALUES, sample.SHORT_DAYS),
        )
        with self.assertRaises(AssertionError):  # not a group: no values at all
            self._group(rows, prepared, *sample.EMPTY_GROUP)
        last_r, last_p = rows[-1], prepared[-1]
        self.assertTrue(
            np.all(np.asarray(last_p.skip)[last_r.rows :] == prepare.Skip.PADDING)
        )

    def test_distinct_counts(self):
        """Distinct counts match numpy's, before any noise."""
        rows, prepared = self._prepared("temp", TEMP)
        for r, p in zip(rows, prepared, strict=True):
            for i in range(r.rows):
                row = r.values[i]
                self.assertEqual(
                    int(p.distinct[i]), len(np.unique(row[np.isfinite(row)]))
                )

    def test_quantiles_are_finite_ascending_and_deterministic(self):
        """No NaN reaches x; fit rows are strictly ascending; reruns are identical."""
        rows, prepared = self._prepared("temp", TEMP)
        for _r, p in zip(rows, prepared, strict=True):
            x = np.asarray(p.x)
            self.assertTrue(np.all(np.isfinite(x)))
            fitted = np.asarray(p.skip) == prepare.Skip.FITTED
            self.assertTrue(np.all(np.diff(x[fitted], axis=1) > 0))
        again = prepare.prepare(rows[0].values, rows[0].group_id, TEMP)
        np.testing.assert_array_equal(np.asarray(again.x), np.asarray(prepared[0].x))

    def test_noise_stays_within_half_a_step(self):
        """Dequantized quantiles stay within ±δ/2 of each group's values."""
        rows, prepared = self._prepared("temp", TEMP)
        half = TEMP.resolution / 2 + 1e-6
        for r, p in zip(rows, prepared, strict=True):
            for i in np.flatnonzero(np.asarray(p.skip) == prepare.Skip.FITTED):
                row = r.values[i][np.isfinite(r.values[i])]
                self.assertGreaterEqual(float(p.x[i].min()), row.min() - half)
                self.assertLessEqual(float(p.x[i].max()), row.max() + half)

    def test_lower_bound_is_kept(self):
        """Wet-day rain stays strictly above 0 after dequantization."""
        _rows, prepared = self._prepared("rain", RAIN)
        for p in prepared:
            self.assertTrue(np.all(np.asarray(p.x) > 0))

    def test_eligible_term_counts(self):
        """A term count is eligible with 2 distinct values per term."""
        _rows, prepared = self._prepared("rain", RAIN)
        terms = np.asarray(LOCAL.term_counts)
        for p in prepared:
            fitted = np.asarray(p.skip) == prepare.Skip.FITTED
            expected = np.asarray(p.distinct)[:, None] >= 2 * terms[None, :]
            np.testing.assert_array_equal(
                np.asarray(p.eligible)[fitted], expected[fitted]
            )
            self.assertTrue(np.all(np.asarray(p.eligible)[:, 0]))


class CompileTest(SampleStores):
    """Uneven batches still compile prepare once per shape."""

    def test_one_compile_per_shape(self):
        """Dense batches share one shape; each ragged bucket adds one."""
        prepare.prepare.clear_cache()
        for r in _dense(self.dense, "temp"):
            prepare.prepare(r.values, r.group_id, TEMP)
        self.assertEqual(prepare.prepare._cache_size(), 1)
        ozone = prepare.settings_for(
            LOCAL.datasets["ragged_sample"].variables["ozone"], LOCAL
        )
        widths = set()
        batches = reader.ragged_batches(
            self.ragged, "ozone", 0, sample.RAGGED_LOCATIONS, LOCAL.value_budget
        )
        for b in batches:
            for width, rows in prepare.ragged_rows(
                b.values,
                b.offsets,
                b.location,
                b.month,
                b.raw_counts,
                0,
                LOCAL.value_budget,
            ):
                widths.add(width)
                prepare.prepare(rows.values, rows.group_id, ozone)
        self.assertEqual(prepare.prepare._cache_size(), 1 + len(widths))


class CoverageTest(absltest.TestCase):
    """Hourly months are fit when they cover the month, whatever their value count."""

    HOURLY = dataclasses.replace(
        LOCAL.datasets["dense_sample"].variables["temp"],
        min_count=80,
        min_days=20,
        max_gap_hours=6,
    )

    @staticmethod
    def _month(days: int, hours) -> np.ndarray:
        """744 hourly slots, with values at ``hours`` on each of the first ``days``."""
        row = np.full(744, np.nan, np.float32)
        rng = np.random.default_rng(days * 100 + len(hours))
        for day in range(days):
            for hour in hours:
                row[day * 24 + hour] = np.float32(round(rng.normal(15, 5), 1))
        return row

    def test_coverage_decides_not_the_count(self):
        """Hourly, 3- and 6-hourly months are fit; sparse or daytime-only ones aren't."""
        cases = {
            "hourly": (30, range(24), prepare.Skip.FITTED),
            "every 3 hours": (30, range(0, 24, 3), prepare.Skip.FITTED),
            "every 6 hours": (25, range(0, 24, 6), prepare.Skip.FITTED),
            "daytime only": (30, range(6, 18), prepare.Skip.TOO_LITTLE_COVERAGE),
            "half the month": (15, range(24), prepare.Skip.TOO_LITTLE_COVERAGE),
            # 6 empty hours across midnight (21 to 2) is allowed; 7 (21 to 3) isn't
            "6-hour night gap": (30, range(3, 21), prepare.Skip.FITTED),
            "7-hour night gap": (30, range(4, 21), prepare.Skip.TOO_LITTLE_COVERAGE),
            # The count is checked first: 19 days every 6 hours is 76 values
            "too few values": (19, range(0, 24, 6), prepare.Skip.TOO_FEW_VALUES),
        }
        settings = prepare.settings_for(self.HOURLY, LOCAL, slots=744)
        rows = np.stack([self._month(d, h) for d, h, _ in cases.values()])
        p = prepare.prepare(rows, np.arange(len(cases), dtype=np.int64), settings)
        for i, (label, (days, _, expected)) in enumerate(cases.items()):
            with self.subTest(label):
                self.assertEqual(int(p.skip[i]), expected)
                self.assertEqual(int(p.days[i]), days)

    def test_days_by_layout(self):
        """Daily data counts a day per value; ragged values have no days (-1)."""
        temp = LOCAL.datasets["dense_sample"].variables["temp"]
        daily = prepare.settings_for(temp, LOCAL, slots=31)
        values = np.full((2, 31), np.nan, np.float32)
        values[0, :10], values[1, ::2] = 1.0, 2.0
        p = prepare.prepare(values, np.arange(2, dtype=np.int64), daily)
        np.testing.assert_array_equal(p.days, [10, 16])
        np.testing.assert_array_equal(p.days, p.n)
        p = prepare.prepare(values, np.arange(2, dtype=np.int64), TEMP)
        np.testing.assert_array_equal(p.days, [-1, -1])

    def test_coverage_needs_hourly_data(self):
        """A coverage rule on daily or ragged data, or an odd slot count, is refused."""
        for slots, message in ((31, "31 slots"), (None, "ragged"), (100, "31 days")):
            with self.assertRaisesRegex(ValueError, message):
                prepare.settings_for(self.HOURLY, LOCAL, slots=slots)


class GroupIdTest(absltest.TestCase):
    """Group IDs are unique and stable."""

    def test_ids(self):
        """Different variables, locations and months never share an ID."""
        loc, month = np.meshgrid(np.arange(1000), np.arange(3312))
        a = prepare.group_ids(0, loc.ravel(), month.ravel())
        b = prepare.group_ids(1, loc.ravel(), month.ravel())
        self.assertEqual(len(np.unique(np.concatenate([a, b]))), 2 * a.size)


if __name__ == "__main__":
    absltest.main()
