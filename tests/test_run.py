# Copyright: Travis Jefferies 2026
"""Tests for work units, aggregates, the worker loop and the merge."""

import contextlib
import io
import itertools
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from unittest import mock

import numpy as np
from absl.testing import absltest

from nature import __main__ as entry
from nature import plan as plans
from nature.data import reader, sample
from nature.fit import fallback, prepare
from nature.fitsdb import query, schema
from nature.run import merge, stats, units, worker
from tests.stores import SampleStores

LOCAL_PLAN = plans.DEFAULT_PLAN.with_name("plan.local.json")
LOCAL = plans.load(LOCAL_PLAN)


def _env(
    root: Path, run: str, dataset: str, pod: int, pods: int, **extra
) -> dict[str, str]:
    return {
        "BENCH_RUN_ID": run,
        "BENCH_DATASET": dataset,
        "BENCH_POD": str(pod),
        "BENCH_PODS": str(pods),
        "BENCH_PLAN": str(LOCAL_PLAN),
        "BENCH_DATA": str(root),
        "BENCH_FITS": str(root / "fits"),
        "BENCH_RESULTS": str(root / "results" / f"{run}-{pod}"),
        "BENCH_SCRATCH": str(root / "scratch" / f"{run}-{pod}"),
        "BENCH_GPU": "cpu",
        **extra,
    }


def _contents(path: Path) -> dict[bytes, bytes]:
    db = query.open_fits(path)
    try:
        return {k: v for k, v in db.items() if not k.startswith(schema.META)}
    finally:
        db.close()


class UnitsTest(SampleStores):
    """Unit plans cover every location once, the same way every time."""

    def test_units_cover_every_location_once(self):
        """Dense units are whole chunks; ragged units split by group count."""
        for store, name in (
            (self.dense, "dense_sample"),
            (self.ragged, "ragged_sample"),
        ):
            planned = units.plan_units(store, LOCAL.datasets[name], LOCAL)
            self.assertEqual(
                planned, units.plan_units(store, LOCAL.datasets[name], LOCAL)
            )
            for variable in LOCAL.datasets[name].variables:
                ranges = [
                    (u["lo"], u["hi"]) for u in planned if u["variable"] == variable
                ]
                self.assertEqual(ranges[0][0], 0)
                self.assertEqual(ranges[-1][1], reader.n_locations(store, variable))
                self.assertTrue(
                    all(a[1] == b[0] for a, b in itertools.pairwise(ranges))
                )
            self.assertLen({u["id"] for u in planned}, len(planned))
        dense = units.plan_units(self.dense, LOCAL.datasets["dense_sample"], LOCAL)
        self.assertTrue(all(u["lo"] % sample.DENSE_CHUNK == 0 for u in dense))

    def test_assignment_interleaves(self):
        """Pod k takes every N-th unit from k, and the pods' shares cover all."""
        planned = units.plan_units(self.dense, LOCAL.datasets["dense_sample"], LOCAL)
        shares = [units.assigned(planned, k, 3) for k in range(3)]
        self.assertEqual(
            sorted(u["id"] for s in shares for u in s), sorted(u["id"] for u in planned)
        )
        self.assertEqual(shares[1], planned[1::3])
        with self.assertRaisesRegex(ValueError, "isn't in"):
            units.assigned(planned, 3, 3)

    def test_a_second_plan_must_agree(self):
        """units.json is written once; a different plan for the same run is refused."""
        with tempfile.TemporaryDirectory() as fits:
            doc = {"dataset": "d", "plan_sha256": "a", "units": [{"id": "x"}]}
            self.assertEqual(units.write_units(fits, "r", doc), doc)
            self.assertEqual(units.write_units(fits, "r", dict(doc)), doc)
            with self.assertRaisesRegex(ValueError, "different plan_sha256"):
                units.write_units(fits, "r", {**doc, "plan_sha256": "b"})


class StatsTest(absltest.TestCase):
    """Aggregates add, and percentiles read from histograms."""

    def test_merge_adds_every_field(self):
        """Two stats merge field by field, lists and dicts included."""
        a, b = stats.VariableStats(), stats.VariableStats()
        a.groups, b.groups = 3, 4
        a.terms, b.terms = {"3": 1}, {"3": 2, "5": 1}
        a.fallback_by_terms = [1, 2]
        a.ks[10], b.ks[10], b.ks[20] = 1, 2, 3
        a.usable, b.usable = {"2023": 1}, {"2024": 2}
        merged = a.merge(b)
        self.assertEqual(merged.groups, 7)
        self.assertEqual(merged.terms, {"3": 3, "5": 1})
        self.assertEqual(merged.fallback_by_terms, [1, 2])
        self.assertEqual((merged.ks[10], merged.ks[20]), (3, 3))
        self.assertEqual(merged.usable, {"2023": 1, "2024": 2})
        again = stats.VariableStats.from_json(json.loads(json.dumps(merged.to_json())))
        self.assertEqual(again, merged)

    def test_outcome_histograms(self):
        """Sizes, days and values per day are counted by outcome, and merge.

        A unit record from before these histograms merges with a new one.
        """
        fitted, few, sparse = (
            prepare.Skip.FITTED,
            prepare.Skip.TOO_FEW_VALUES,
            prepare.Skip.TOO_LITTLE_COVERAGE,
        )
        skip = np.array([fitted, few, sparse, fitted, prepare.Skip.PADDING], np.int32)
        n = np.array([720, 50, 240, 200, 0], np.int32)
        days = np.array([30, 10, 15, 25, 0], np.int32)
        count = len(skip)
        rows = prepare.Rows(
            np.zeros((count, 1)),
            np.arange(count),
            np.zeros(count, np.int64),
            np.zeros(count, np.int64),
            n,
            count - 1,
        )
        zeros = np.zeros(count, np.int32)
        prepared = prepare.Prepared(
            None, n, zeros, zeros, skip, np.ones((count, 2), bool), days
        )
        fits = fallback.Fits(
            num_terms=np.full(count, 3, np.int32),
            method=np.zeros(count, np.uint8),
            coefficients=np.zeros((count, 5)),
            ks=np.zeros(count),
            ks_by_terms=np.zeros((count, 2)),
            ols_feasible=np.ones((count, 2), bool),
            iterations=np.zeros((count, 2), np.int32),
            skip=skip,
        )
        s = stats.VariableStats()
        s.add_batch(rows, prepared, fits, (3, 5), 2000)
        self.assertEqual(s.sizes_skipped["too_few_values"][6], 1)  # 50: 33 to 64
        self.assertEqual(s.sizes_skipped["too_little_coverage"][8], 1)  # 240
        self.assertEqual((s.days["fitted"][30], s.days["fitted"][25]), (1, 1))
        self.assertEqual(s.days["too_little_coverage"][15], 1)
        self.assertEqual((s.per_day["fitted"][24], s.per_day["fitted"][8]), (1, 1))
        self.assertEqual(s.per_day["too_few_values"][5], 1)
        self.assertEqual(sum(map(sum, s.days.values())), 4)  # padding isn't counted
        old = s.to_json()
        for key in ("sizes_skipped", "days", "per_day"):
            del old[key]
        del old["skipped"]["too_little_coverage"]
        merged = s.merge(stats.VariableStats.from_json(old))
        self.assertEqual(merged.days["fitted"][30], 1)
        self.assertEqual(merged.skipped["too_little_coverage"], 1)

    def test_percentile(self):
        """A percentile is its bin's upper edge; an empty histogram has none."""
        histogram = [0] * 10
        histogram[2], histogram[7] = 5, 5
        self.assertAlmostEqual(stats.percentile(histogram, 50), 0.3)
        self.assertAlmostEqual(stats.percentile(histogram, 90), 0.8)
        self.assertIsNone(stats.percentile([0] * 10, 50))


class ShardingTest(absltest.TestCase):
    """Two pods and a merge give the same database as one pod and a merge."""

    @classmethod
    def setUpClass(cls):
        """Fit dense_sample with one pod, and again with two, and merge both."""
        super().setUpClass()
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        sample.write_dense_sample(cls.root)
        cls.statuses = {}
        for run, pods in (("one", 1), ("two", 2)):
            for pod in range(pods):
                config = worker.Config.from_environment(
                    _env(cls.root, run, "dense_sample", pod, pods)
                )
                cls.statuses[run, pod] = worker.run(config)
            summary = merge.merge(config)
            shutil.move(summary["database"], cls.root / f"{run}.rocksdb")
            cls.statuses[run, "merge"] = summary

    @classmethod
    def tearDownClass(cls):
        """Remove everything the runs wrote."""
        cls._tmp.cleanup()
        super().tearDownClass()

    def test_same_fits_however_many_pods(self):
        """The two databases hold exactly the same keys and values."""
        one, two = (
            _contents(self.root / "one.rocksdb"),
            _contents(self.root / "two.rocksdb"),
        )
        self.assertGreater(len(one), 0)
        self.assertEqual(one, two)

    def test_pods_split_the_units(self):
        """Each of two pods did its own half; together they did every unit."""
        for pod in (0, 1):
            status = self.statuses["two", pod]
            self.assertEqual(status["state"], "done")
            self.assertEqual(status["done_here"], status["assigned"])
        self.assertEqual(
            self.statuses["two", 1]["done_total"],
            self.statuses["two", 1]["units_total"],
        )

    def test_results_match_the_database(self):
        """results.jsonl's fitted groups equal the database's fits."""
        lines = [
            json.loads(line)
            for line in (self.root / "fits" / "two" / "results.jsonl")
            .read_text()
            .splitlines()
        ]
        self.assertEqual(
            sum(line["fitted"] for line in lines),
            len(_contents(self.root / "two.rocksdb")),
        )
        self.assertEqual({line["variable"] for line in lines}, {"rain", "temp"})

    def test_aggregates_dont_depend_on_the_split(self):
        """Every count and histogram is the same from one pod as from two."""
        timing = {
            "seconds",
            "wall_s",
            "groups_per_s",
            "fits_per_s",
            "pods",
            "peak_gpu_bytes",
        }

        def read(run):
            path = self.root / "fits" / run / "results.jsonl"
            lines = [json.loads(line) for line in path.read_text().splitlines()]
            return [
                {k: v for k, v in line.items() if k not in timing} for line in lines
            ]

        self.assertEqual(read("one"), read("two"))

    def test_a_rerun_does_only_what_isnt_done(self):
        """A rerun does nothing; deleting one done marker redoes only that unit."""
        config = worker.Config.from_environment(
            _env(self.root, "one", "dense_sample", 0, 1)
        )
        with mock.patch.object(worker, "fit_unit", wraps=worker.fit_unit) as fitted:
            worker.run(config)
            self.assertEqual(fitted.call_count, 0)
            first = json.loads((self.root / "fits" / "one" / "units.json").read_text())[
                "units"
            ][0]["id"]
            os.remove(units.done_path(config.fits, "one", first))
            worker.run(config)
            self.assertEqual([c.args[2]["id"] for c in fitted.call_args_list], [first])

    def test_merge_refuses_an_incomplete_run(self):
        """A run with a unit not done can't be merged."""
        config = worker.Config.from_environment(
            _env(self.root, "one", "dense_sample", 0, 1)
        )
        done = units.done_path(config.fits, "one", "temp-0000000-0000004")
        saved = done.read_text()
        done.unlink()
        try:
            with self.assertRaisesRegex(merge.Incomplete, "1 of 6 units"):
                merge.merge(config)
        finally:
            done.write_text(saved)

    def test_restart_guard_and_deadline(self):
        """Past MAX_STARTS a pod stops; near its deadline it doesn't start a unit."""
        env = _env(self.root, "guarded", "dense_sample", 0, 1)
        config = worker.Config.from_environment(env)
        with self.assertLogs("nature.worker", "WARNING") as logged:
            for _ in range(worker.MAX_STARTS):
                self.assertIsNone(worker.count_start(config))
            status = worker.run(config)
        self.assertEqual(status["state"], "stopped")
        self.assertIn("started 4 times", status["reason"])
        text = "\n".join(logged.output)
        self.assertIn("restart 1 of this pod", text)
        self.assertIn(
            "ERROR:nature.worker:stopping: this pod has started 4 times", text
        )
        # With the deadline already here, the first unit still runs (no unit time is
        # known yet), and the pod stops before the second
        late = worker.Config.from_environment(
            _env(
                self.root, "late", "dense_sample", 0, 1, BENCH_DEADLINE=str(time.time())
            )
        )
        with self.assertLogs("nature.worker", "INFO") as logged:
            status = worker.run(late)
        self.assertEqual((status["state"], status["done_here"]), ("deadline", 1))
        text = "\n".join(logged.output)
        self.assertRegex(text, r"unit \S+ \(\w+, [\d,]+ groups\): starting, 1 of \d+")
        self.assertRegex(text, r"unit \S+: done in \w+, [\d,]+ fits")
        self.assertIn("stopping before unit", text)

    def test_a_resumed_runs_new_pod_counts_only_its_own_starts(self):
        """Starts on other pods (a resumed run) are reported, not counted."""
        config = worker.Config.from_environment(
            _env(self.root, "resumed", "dense_sample", 0, 1)
        )
        path = units.run_dir(config.fits, "resumed") / "starts-0.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        earlier = [
            "2026-12-01T02:25:51+00:00",  # recorded before pod IDs were
            {"at": "2026-12-01T03:00:00+00:00", "pod_id": "old1"},
            {"at": "2026-12-01T04:00:00+00:00", "pod_id": "old2"},
        ]
        path.write_text(json.dumps({"starts": earlier}))
        with (
            mock.patch.dict(os.environ, {"RUNPOD_POD_ID": "new"}),
            self.assertLogs("nature.worker", "INFO") as logged,
        ):
            self.assertIsNone(worker.count_start(config))
            text = "\n".join(logged.output)
            self.assertIn("ran before, on other pods", text)
            self.assertIn("2026-12-01T02:25:51+00:00", text)
            self.assertNotIn("restart", text)
            # Its own restarts still count
            for _ in range(worker.MAX_STARTS - 1):
                self.assertIsNone(worker.count_start(config))
            self.assertIn("started 4 times", worker.count_start(config))
        self.assertIn("restart 3 of this pod", "\n".join(logged.output))

    def test_progress_is_logged_while_a_batch_takes_long(self):
        """The progress thread logs on a clock, not between batches."""
        progress = worker._Progress("u1", every=0.01)
        progress.read, progress.written, progress.fits = 3, 2, 1234
        with self.assertLogs("nature.worker", "INFO") as logged:
            with progress:
                time.sleep(0.1)
        self.assertIn(
            "unit u1: 3 reader batches read, 2 written, 1,234 fits so far",
            "\n".join(logged.output),
        )


class EntryTest(absltest.TestCase):
    """The entrypoint's roles and exit codes."""

    def test_unknown_role(self):
        """An unknown role is refused."""
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(entry.main(["fit"]), 2)

    def test_incomplete_merge_exit_code(self):
        """Merging a run with a unit not done exits INCOMPLETE and says so in status.json."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample.write_dense_sample(root)
            env = _env(root, "r", "dense_sample", 0, 1)
            units.write_units(
                root / "fits",
                "r",
                {
                    "dataset": "dense_sample",
                    "plan_sha256": LOCAL.sha256,
                    "units": [{"id": "temp-0000000-0000004"}],
                    "variables": {},
                },
            )
            out = io.StringIO()
            with (
                mock.patch.dict(os.environ, env, clear=False),
                contextlib.redirect_stdout(out),
            ):
                self.assertEqual(entry.main(["merge"]), entry.INCOMPLETE)
            results = root / "results" / "r-0"
            status = json.loads((results / "status.json").read_text())
            self.assertEqual(status["state"], "incomplete")
            self.assertTrue((results / "manifest.json").is_file())
            # The container log, the copy on the fits volume, and the one fetch gets
            kept = (
                units.run_dir(root / "fits", "r") / "logs" / "merge.log"
            ).read_text()
            for text in (out.getvalue(), kept, (results / "merge.log").read_text()):
                self.assertIn("merge for run r: dataset dense_sample", text)
                self.assertIn("can't merge: 1 of 1 units aren't done", text)
            self.assertIn("exiting with code 3", kept)

    def test_a_failure_is_logged_and_recorded(self):
        """A crash is logged with its traceback, and status.json says what failed."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)  # no store: opening it fails
            out = io.StringIO()
            with (
                mock.patch.dict(os.environ, _env(root, "f", "dense_sample", 0, 1)),
                contextlib.redirect_stdout(out),
                self.assertRaises(FileNotFoundError),
            ):
                entry.main(["worker"])
            status = json.loads((root / "results" / "f-0" / "status.json").read_text())
            self.assertEqual((status["state"], status["role"]), ("failed", "worker"))
            self.assertTrue(status["error"])
            kept = (
                units.run_dir(root / "fits", "f") / "logs" / "worker-0.log"
            ).read_text()
            for text in (out.getvalue(), kept):
                self.assertIn("ERROR   nature.pod: the worker failed", text)
                self.assertIn("Traceback (most recent call last)", text)


if __name__ == "__main__":
    absltest.main()
