# Copyright: Travis Jefferies 2026
"""Tests for the Runpod launcher, against a fake Runpod client: nothing reaches Runpod."""

import contextlib
import io
import json
import tempfile
from pathlib import Path
from unittest import mock

from absl.testing import absltest

from nature import plan as plans
from nature.launch import __main__ as cli
from nature.launch import runs
from nature.shared.common import GPU_TYPES
from nature.shared.runpod import RunpodError

IMAGE = "ghcr.io/example/nature@sha256:" + "0" * 64
PLAN = plans.load()


class FakeClient:
    """Records requests, and answers from canned catalogs."""

    def __init__(self, capacity: set[str] | None = None):
        """Pods can be created only on the GPU IDs in ``capacity`` (all if None)."""
        self.capacity, self.requests, self.created, self.deleted = capacity, [], [], []

    def request(self, method, path, body=None, query=None):
        """Answer the catalog and volume requests the launcher makes."""
        self.requests.append((method, path, body))
        if path == "/catalog/datacenters":
            return {
                "dataCenters": [
                    {
                        "id": "EU-X-1",
                        "region": "EUROPE",
                        "networkVolumeTypes": ["STANDARD"],
                        "gpuAvailability": [
                            {"id": GPU_TYPES["h200-sxm"], "availability": "HIGH"}
                        ],
                    },
                    {
                        "id": "US-A-1",
                        "region": "NORTH_AMERICA",
                        "networkVolumeTypes": ["STANDARD"],
                        "gpuAvailability": [
                            {"id": GPU_TYPES["h100-sxm"], "availability": "LOW"}
                        ],
                    },
                    {
                        "id": "US-B-1",
                        "region": "NORTH_AMERICA",
                        "networkVolumeTypes": [],
                        "gpuAvailability": [
                            {"id": GPU_TYPES["h200-sxm"], "availability": "HIGH"}
                        ],
                    },
                ]
            }
        if path == "/catalog/cpus":
            return {
                "cpus": [
                    {
                        "id": "cpu3c",
                        "ramGbPerVcpu": 2,
                        "price": {"securePerVcpu": 0.02},
                        "dataCenters": [{"id": "US-A-1", "availability": "HIGH"}],
                    },
                    {
                        "id": "cpu3g",
                        "ramGbPerVcpu": 4,
                        "price": {"securePerVcpu": 0.04},
                        "dataCenters": [{"id": "US-A-1", "availability": "HIGH"}],
                    },
                    {
                        "id": "cpu3m",
                        "ramGbPerVcpu": 8,
                        "price": {"securePerVcpu": 0.08},
                        "dataCenters": [{"id": "US-A-1", "availability": "HIGH"}],
                    },
                ]
            }
        if path == "/network-volumes" and method == "POST":
            return {"id": "vol123"}
        return {}

    def gpu_catalog(self, cloud, min_cuda):
        """Secure prices for every GPU type."""
        return [
            {"id": gid, "price": {"secure": 2.0 + i}}
            for i, gid in enumerate(GPU_TYPES.values())
        ]

    def create_pod(self, body):
        """Create a pod, or refuse for lack of capacity."""
        gpu = body.get("gpu", {}).get("id")
        if self.capacity is not None and gpu and gpu not in self.capacity:
            raise RunpodError(
                400,
                "There are no longer any instances available with the requested specifications.",
            )
        self.created.append(body)
        return {"id": f"pod{len(self.created)}"}

    def delete_pod(self, pod_id):
        """Record a termination."""
        self.deleted.append(pod_id)
        return True

    def list_pods(self):
        """Two of this benchmark's pods and one other."""
        return [
            {"id": "a", "name": f"{runs.POD_PREFIX}x-0"},
            {"id": "b", "name": "metalog-bench-y"},
            {"id": "c", "name": f"{runs.POD_PREFIX}x-merge"},
        ]


class LaunchTest(absltest.TestCase):
    """Pod bodies, choices and commands."""

    def setUp(self):
        """Keep the launcher's laptop records in a temporary directory."""
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory()
        cache = Path(self._tmp.name)
        for name, value in (
            ("CACHE", cache),
            ("VOLUME_RECORD", cache / "fits.json"),
            ("RUNS", cache / "runs"),
            ("RESULTS", cache / "results"),
        ):
            patcher = mock.patch.object(runs, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(self._tmp.cleanup)

    def _cli(self, argv, client):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(argv, client)
        return code, out.getvalue()

    def test_data_center_prefers_north_america_with_volumes(self):
        """Only data centers with network volumes count; North America comes first."""
        client = FakeClient()
        self.assertEqual(
            runs.pick_data_center(client, ["h200-sxm", "h100-sxm"]), "US-A-1"
        )
        self.assertEqual(runs.pick_data_center(client, ["h200-sxm"]), "EU-X-1")
        with self.assertRaises(SystemExit):
            runs.pick_data_center(client, ["a100-sxm"])

    def test_worker_body(self):
        """A worker mounts both volumes, in the volume's data center, with its settings."""
        body = runs.worker_body(
            run="r",
            dataset="epa",
            pod=1,
            pods=2,
            gpu="h100-sxm",
            image=IMAGE,
            plan=PLAN,
            deadline=1e9,
            token="t",
            data_center="US-A-1",
            fits_volume="f",
            data_volume="d",
        )
        self.assertEqual(body["gpu"]["id"], GPU_TYPES["h100-sxm"])
        self.assertEqual(body["dataCenterIds"], ["US-A-1"])
        self.assertEqual(
            body["mounts"],
            {
                "global": [{"volumeId": "d", "path": "/data"}],
                "network": [{"volumeId": "f", "path": "/fits"}],
            },
        )
        self.assertEqual(
            (body["env"]["BENCH_POD"], body["env"]["BENCH_PODS"]), ("1", "2")
        )
        self.assertEqual(
            plans.loads(body["env"]["BENCH_PLAN_JSON"]).sha256, PLAN.sha256
        )
        shown = runs.shown(body)
        self.assertEqual(shown["env"]["BENCH_TOKEN"], "<secret>")
        self.assertNotIn("datasets", shown["env"]["BENCH_PLAN_JSON"])

    def test_merge_body_is_a_cpu_pod(self):
        """The merge has no GPU, runs JAX on the CPU, and mounts both volumes."""
        body = runs.merge_body(
            run="r",
            dataset="epa",
            image=IMAGE,
            plan=PLAN,
            deadline=1e9,
            token="t",
            data_center="US-A-1",
            fits_volume="f",
            data_volume="d",
            cpu=runs.cheapest_cpu(FakeClient(), "US-A-1"),
        )
        self.assertNotIn("gpu", body)
        self.assertEqual(body["cpu"], {"id": "cpu3g", "vcpuCount": runs.MERGE_VCPUS})
        self.assertEqual(
            (body["env"]["BENCH_ROLE"], body["env"]["JAX_PLATFORMS"]), ("merge", "cpu")
        )
        self.assertIn("network", body["mounts"])

    def test_estimate(self):
        """More pods: less wall time, about the same cost plus each pod's start-up."""
        price = {"h200-sxm": 5.29}
        one = runs.estimate(PLAN, "oisst", 1, price)["h200-sxm"]
        eight = runs.estimate(PLAN, "oisst", 8, price)["h200-sxm"]
        overhead = PLAN.estimates["pod_overhead_s"] / 3600
        self.assertAlmostEqual(eight["hours"] - overhead, (one["hours"] - overhead) / 8)
        self.assertAlmostEqual(eight["usd"] - one["usd"], 7 * overhead * 5.29)

    def test_create_falls_back_through_gpu_types(self):
        """With no capacity for one GPU type, the next is tried, then it waits."""
        client = FakeClient(capacity={GPU_TYPES["a100-sxm"]})
        bodies = [
            {"gpu": {"id": GPU_TYPES[g]}} for g in ("h200-sxm", "h100-sxm", "a100-sxm")
        ]
        created = runs.create(client, bodies, wait_minutes=0)
        self.assertEqual(created["body"]["gpu"]["id"], GPU_TYPES["a100-sxm"])
        nothing = FakeClient(capacity=set())
        with self.assertRaisesRegex(RunpodError, "no longer any instances"):
            runs.create(nothing, bodies, wait_minutes=0)
        waits = []
        with self.assertRaises(RunpodError):
            runs.create(nothing, bodies, wait_minutes=1.5, sleep=waits.append)
        self.assertNotEmpty(waits)

    def test_volume_and_run_commands(self):
        """A dry run creates nothing; --run creates the volume, then the pods."""
        client = FakeClient()
        code, out = self._cli(["volume", "create"], client)
        self.assertEqual(code, 0)
        self.assertIn("would create", out)
        self.assertFalse(runs.VOLUME_RECORD.exists())
        self._cli(["volume", "create", "--run"], client)
        self.assertEqual(runs.load_volume()["id"], "vol123")
        args = [
            "run",
            "--dataset",
            "epa",
            "--pods",
            "2",
            "--image",
            IMAGE,
            "--data-volume",
            "d",
            "--run-id",
            "r1",
        ]
        code, out = self._cli(args, client)
        self.assertIn("dry run", out)
        self.assertNotIn('"t', out.split("BENCH_TOKEN")[1][:12])
        self.assertEqual(client.created, [])
        code, _ = self._cli([*args, "--run"], client)
        self.assertEqual(code, 0)
        self.assertLen(client.created, 2)
        record = runs.run_record("r1")
        self.assertEqual([p["pod"] for p in record["pods"]], [0, 1])
        self.assertNotEqual(record["pods"][0]["token"], record["pods"][1]["token"])

    def test_run_needs_a_pinned_image_and_a_volume(self):
        """A tag instead of a digest, or no fits volume, stops the run."""
        client = FakeClient()
        with self.assertRaises(SystemExit):
            self._cli(
                [
                    "run",
                    "--dataset",
                    "epa",
                    "--image",
                    "ghcr.io/x:latest",
                    "--data-volume",
                    "d",
                ],
                client,
            )
        with self.assertRaisesRegex(SystemExit, "no fits volume"):
            self._cli(
                ["run", "--dataset", "epa", "--image", IMAGE, "--data-volume", "d"],
                client,
            )

    def test_status_falls_back_to_the_last_seen(self):
        """A pod that isn't serving shows its last status; finished workers can be ended."""
        client = FakeClient()
        runs.save_run(
            {
                "run": "r3",
                "dataset": "epa",
                "pods": [
                    {"pod": 0, "pod_id": "p0", "gpu": "h200-sxm", "token": "t0"},
                    {"pod": 1, "pod_id": "p1", "gpu": "h100-sxm", "token": "t1"},
                ],
            }
        )
        live = {
            "p0": {
                "state": "done",
                "assigned": 2,
                "done_here": 2,
                "done_total": 3,
                "units_total": 4,
            },
            "p1": {"state": "fitting", "assigned": 2, "done_here": 1},
        }
        with (
            mock.patch.object(runs, "pod_status", lambda pod: live.get(pod["pod_id"])),
            mock.patch.object(runs, "acknowledge"),
        ):
            _, out = self._cli(["status", "r3", "--terminate-finished"], client)
        self.assertIn("2/2 units here, 3/4 in all", out)
        self.assertEqual(client.deleted, ["p0"])
        with mock.patch.object(runs, "pod_status", return_value=None):
            _, out = self._cli(["status", "r3"], client)
        self.assertIn("fitting (last seen)", out)
        self.assertIn("done (terminated)", out)

    def test_merge_reads_its_run_and_flag_apart(self):
        """The merge command keeps the run ID, and only --run makes a pod.

        Both were once stored as ``run``, so --run replaced the ID with True, and
        without it the ID made a dry run create the pod.
        """
        for argv, expected in (
            (["merge", "r1"], ("r1", False)),
            (["merge", "r1", "--run"], ("r1", True)),
        ):
            args = cli.parser().parse_args(argv)
            self.assertEqual((args.run_id, args.run), expected)
        sub = next(a for a in cli.parser()._actions if a.dest == "command")
        for name, command in sub.choices.items():
            dests = [a.dest for a in command._actions]
            self.assertEqual(len(dests), len(set(dests)), f"{name} reuses a dest")

    def test_status_shows_why_a_pod_failed(self):
        """A failed pod's error is shown, and it isn't ended: Runpod restarts it."""
        client = FakeClient()
        runs.save_run(
            {
                "run": "r8",
                "dataset": "epa",
                "pods": [{"pod": 0, "pod_id": "p0", "gpu": "h200-sxm", "token": "t0"}],
            }
        )
        live = {"p0": {"state": "failed", "error": "FileNotFoundError: /data/x.zarr"}}
        with mock.patch.object(runs, "pod_status", lambda pod: live.get(pod["pod_id"])):
            _, out = self._cli(["status", "r8", "--terminate-finished"], client)
        self.assertIn("failed", out)
        self.assertIn("\n    FileNotFoundError: /data/x.zarr", out)
        self.assertEqual(client.deleted, [])

    def _watch_run(self, run, merge=None):
        record = {
            "run": run,
            "dataset": "epa",
            "pods": [
                {"pod": 0, "pod_id": "p0", "gpu": "h200-sxm", "token": "t0"},
                {"pod": 1, "pod_id": "p1", "gpu": "h100-sxm", "token": "t1"},
            ],
        }
        if merge:
            record["merge"] = merge
        runs.save_run(record)

    def test_watch_ends_workers_as_they_finish(self):
        """Watch terminates each worker once, stops asking it, and ends when all are done."""
        client = FakeClient()
        self._watch_run("r4")
        ticks = iter(
            [
                {"p0": {"state": "done"}, "p1": {"state": "fitting"}},
                {"p1": {"state": "done"}},
            ]
        )
        asked = []
        live = {}

        def pod_status(pod):
            asked.append(pod["pod_id"])
            return live.get(pod["pod_id"])

        def sleep(_):
            live.clear()
            live.update(next(ticks))

        live.update(next(ticks))
        with (
            mock.patch.object(runs, "pod_status", pod_status),
            mock.patch.object(runs, "acknowledge"),
            mock.patch.object(cli.time, "sleep", sleep),
        ):
            code, out = self._cli(["watch", "r4", "--every", "1"], client)
        self.assertEqual(code, 0)
        self.assertEqual(client.deleted, ["p0", "p1"])
        # p0 is asked in the first pass only: after that it's terminated
        self.assertEqual(asked, ["p0", "p1", "p1"])
        self.assertIn("next: merge r4 --run", out)
        record = runs.run_record("r4")
        self.assertTrue(all(p.get("terminated") for p in record["pods"]))

    def test_watch_points_to_resuming_when_units_remain(self):
        """Workers that stopped at their deadline end the watch, with how to resume."""
        client = FakeClient()
        self._watch_run("r5")
        live = {"p0": {"state": "done"}, "p1": {"state": "deadline"}}
        with (
            mock.patch.object(runs, "pod_status", lambda pod: live.get(pod["pod_id"])),
            mock.patch.object(runs, "acknowledge"),
        ):
            code, out = self._cli(["watch", "r5"], client)
        self.assertEqual(code, 0)
        self.assertEqual(client.deleted, ["p0", "p1"])
        self.assertIn("--run-id r5", out)

    def test_watch_waits_for_the_merge_and_never_ends_it(self):
        """The merge pod is followed until it finishes, but left up for fetch."""
        client = FakeClient()
        merge = {"pod_id": "m", "gpu": "cpu", "token": "tm"}
        self._watch_run("r6", merge=merge)
        live = {
            "p0": {"state": "done"},
            "p1": {"state": "done"},
            "m": {"state": "merging"},
        }
        slept = []

        def sleep(seconds):
            slept.append(seconds)
            live["m"] = {"state": "merged"}

        with (
            mock.patch.object(runs, "pod_status", lambda pod: live.get(pod["pod_id"])),
            mock.patch.object(runs, "acknowledge"),
            mock.patch.object(cli.time, "sleep", sleep),
        ):
            code, out = self._cli(["watch", "r6", "--every", "5"], client)
        self.assertEqual(code, 0)
        self.assertEqual(slept, [5.0])
        self.assertEqual(client.deleted, ["p0", "p1"])
        self.assertIn("next: fetch r6", out)

    def test_watch_keeps_going_when_a_termination_fails(self):
        """A refused termination is reported and tried again on the next pass."""
        client = FakeClient()
        self._watch_run("r7")
        refusals = [RunpodError(500, "try later")]
        real_delete = client.delete_pod

        def delete_pod(pod_id):
            if refusals:
                raise refusals.pop()
            return real_delete(pod_id)

        client.delete_pod = delete_pod
        live = {"p0": {"state": "done"}, "p1": {"state": "done"}}
        with (
            mock.patch.object(runs, "pod_status", lambda pod: live.get(pod["pod_id"])),
            mock.patch.object(runs, "acknowledge"),
            mock.patch.object(cli.time, "sleep", lambda _: None),
        ):
            code, out = self._cli(["watch", "r7"], client)
        self.assertEqual(code, 0)
        self.assertIn("couldn't terminate p0", out)
        self.assertEqual(sorted(client.deleted), ["p0", "p1"])

    def test_cleanup_only_touches_this_benchmarks_pods(self):
        """Cleanup lists this benchmark's pods, and terminates them only with --run."""
        client = FakeClient()
        _, out = self._cli(["cleanup"], client)
        self.assertIn("2 pod(s)", out)
        self.assertEqual(client.deleted, [])
        self._cli(["cleanup", "--run"], client)
        self.assertEqual(client.deleted, ["a", "c"])

    def test_fetch_downloads_and_records_charges(self):
        """Fetch saves the merge's files and launcher.json without tokens, then ends the pod."""
        client = FakeClient()
        runs.save_run(
            {
                "run": "r2",
                "dataset": "epa",
                "pods": [
                    {
                        "pod": 0,
                        "pod_id": "p0",
                        "gpu": "h200-sxm",
                        "token": "secret0",
                        "created": "2026-11-29T00:00:00Z",
                    }
                ],
                "merge": {
                    "pod_id": "m",
                    "gpu": "cpu",
                    "token": "secret1",
                    "created": "2026-11-29T01:00:00Z",
                },
                "volume": {"id": "f", "dataCenter": "US-A-1"},
                "data_volume": "d",
                "image": IMAGE,
            }
        )
        files = {
            "status.json": json.dumps({"state": "merged"}).encode(),
            "results.jsonl": b"{}\n",
            "worker-0.log": b"worker log\n",
            "merge.log": b"merge log\n",
        }

        def fetch(url, timeout=90.0):
            name = url.rsplit("/", 1)[1]
            if name in files:
                return files[name]
            if name == "ack":
                return b"ok"
            raise OSError("404")

        with (
            mock.patch.object(runs, "fetch", fetch),
            mock.patch.object(runs, "charges", return_value={"p0": 1.5}),
        ):
            code, _ = self._cli(["fetch", "r2"], client)
        self.assertEqual(code, 0)
        out_dir = runs.RESULTS / "r2"
        self.assertEqual((out_dir / "results.jsonl").read_bytes(), b"{}\n")
        self.assertEqual((out_dir / "worker-0.log").read_bytes(), b"worker log\n")
        self.assertEqual((out_dir / "merge.log").read_bytes(), b"merge log\n")
        launcher = (out_dir / "launcher.json").read_text()
        self.assertNotIn("secret", launcher)
        self.assertEqual(json.loads(launcher)["charges_usd"], {"p0": 1.5})
        self.assertEqual(client.deleted, ["m"])


if __name__ == "__main__":
    absltest.main()
