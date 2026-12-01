"""The laptop side of the transform and copy pods, and of the staging volume.

    staging create [--data-center US-GA-2] [--size 50] [--run]
    staging delete [--run] [--yes]
    transform DATASETS [--years A-B] [--hours 24] [--detach] [--run]
    copy DATASETS [--hours 24] [--detach] [--run]

A transform pod mounts the raw volume (global) at /raw and the staging volume (a
network volume, in its data center) at /staging, and writes zarr there. A copy pod
mounts staging and the transformed volume (global) at /out, and copies the
finished stores across. Both are CPU pods in the staging volume's data center,
followed like fetch pods with watch, stop, status and cleanup.
"""

import json
import os
import secrets
import time

from .config import CACHE_DIR, COPY_PREFIX, IMAGE, PORT, TRANSFORM_PREFIX, TRANSFORM_RAM_GB, TRANSFORM_VCPUS, VOLUME_ID
from .logs import utc_now
from .runpod import (
    _fetch_pods,
    _listed,
    _runpod,
    bootstrap,
    choose_cpu,
    create_when_available,
    label,
    new_run_id,
    payload_env,
    pod_datasets,
    resolve_volume,
    save_run,
    shown,
    watch,
)

TRANSFORMED_VOLUME_ID = "cmwznxit6000007led9v448hw"
STAGING_FILE = CACHE_DIR / "staging.json"
STAGING_NAME = "metalog-jax-staging"
# Data centers are tried in this region first, for the staging volume
STAGING_REGION = "NORTH_AMERICA"
RANK = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}
STAGING_GB = 50
# A transform pod: enough memory for a block buffer and the readers
COPY_VCPUS, COPY_RAM_GB = 4, 8
# The container disk holds the venv and uv's cache
TRANSFORM_DISK_GB = 20


def staging() -> dict | None:
    """The staging volume this machine created, if any."""
    try:
        return json.loads(STAGING_FILE.read_text())
    except (OSError, ValueError):
        return None


def pick_data_center(client) -> str:
    """A data center with STANDARD network volumes where a transform pod is available now.

    The staging volume only needs CPU pods: the GPU runs mount the transformed
    volume, which is global. North America first, then the best availability.

    Raises:
        SystemExit: If there's none.
    """
    query = {"include": "AVAILABILITY", "product": "POD", "vcpuCount": TRANSFORM_VCPUS}
    best: dict[str, int] = {}
    for cpu in _listed(client.request("GET", "/catalog/cpus", query=query), "cpus"):
        if float(cpu.get("ramGbPerVcpu") or 0) * TRANSFORM_VCPUS < TRANSFORM_RAM_GB:
            continue
        for d in cpu.get("dataCenters", []):
            best[d["id"]] = max(best.get(d["id"], 0), RANK.get(d.get("availability"), 0))
    centers = _listed(client.request("GET", "/catalog/datacenters"), "dataCenters")
    candidates = [
        (c.get("region") == STAGING_REGION, best.get(c["id"], 0), c["id"])
        for c in centers if "STANDARD" in (c.get("networkVolumeTypes") or []) and best.get(c["id"], 0)
    ]
    if not candidates:
        raise SystemExit(f"no data center has STANDARD network volumes and a {TRANSFORM_VCPUS}-vCPU, "
                         f"{TRANSFORM_RAM_GB} GB CPU pod available now; try again later")
    return max(candidates)[2]


def cmd_staging(args) -> int:
    launch, client = _runpod()
    current = staging()
    if args.action == "show":
        print(json.dumps(current, indent=1) if current else "no staging volume recorded here")
        return 0
    if args.action == "create":
        if current:
            print(f"a staging volume is already recorded: {current['id']} in {current['dataCenter']}")
            return 0
        data_center = args.data_center or pick_data_center(client)
        body = {"name": STAGING_NAME, "size": args.size, "dataCenter": data_center, "type": "STANDARD"}
        print(f"would create a {args.size} GB STANDARD network volume {STAGING_NAME!r} in {data_center}"
              if not args.run else f"creating {body}")
        if not args.run:
            print("dry run: pass --run to create it")
            return 0
        try:
            volume = client.request("POST", "/network-volumes", body=body)
        except launch.RunpodError as error:
            if error.status == 403:
                raise SystemExit("your key can't create volumes (volumes:write); create a network volume in the "
                                 f"console in {data_center}, then pass --staging ID to transform and copy") from None
            raise
        STAGING_FILE.parent.mkdir(parents=True, exist_ok=True)
        STAGING_FILE.write_text(json.dumps({**volume, "created": utc_now()}, indent=1))
        print(f"created staging volume {volume['id']} in {volume.get('dataCenter')}; recorded in {STAGING_FILE}")
        return 0
    if not current:
        print("no staging volume recorded here")
        return 0
    busy = [p for p in _fetch_pods(client) if str(p.get("name", "")).startswith((TRANSFORM_PREFIX, COPY_PREFIX))]
    if busy:
        raise SystemExit(f"transform or copy pods are still running: {[p.get('id') for p in busy]}")
    print(f"would delete staging volume {current['id']} ({current.get('size')} GB, {current.get('dataCenter')})")
    if not args.run:
        print("dry run: pass --run to delete it")
        return 0
    if not args.yes and input(f"delete {current['id']}, and everything on it? type yes: ").strip() != "yes":
        print("not deleted")
        return 1
    client.request("DELETE", f"/network-volumes/{current['id']}")
    STAGING_FILE.unlink()
    print(f"deleted staging volume {current['id']}")
    return 0


def _staging_volume(launch, client, staging_id: str | None, dry_run: bool = False) -> dict:
    volume_id = staging_id or (staging() or {}).get("id")
    if not volume_id:
        if dry_run:  # show the pod anyway, as it would be where `staging create` would put the volume
            data_center = pick_data_center(client)
            print(f"(no staging volume yet: showing the pod as it would be in {data_center})")
            return {"id": "<staging>", "dataCenter": data_center}
        raise SystemExit("no staging volume: run `staging create --run`, or pass --staging ID")
    kind, volume = resolve_volume(launch, client, volume_id)
    if kind != "network":
        raise SystemExit(f"{volume_id} is a {kind} volume; staging must be a network volume")
    return volume


def _launch(args, kind: str) -> int:
    """Create a transform or copy pod (or print it), then follow it unless --detach."""
    launch, client = _runpod()
    stage = _staging_volume(launch, client, args.staging, dry_run=not args.run)
    data_center = stage["dataCenter"]
    vcpus, ram = (args.vcpus, args.ram_gb) if kind == "transform" else (COPY_VCPUS, COPY_RAM_GB)
    flavor, price, availability, vcpus = choose_cpu(client, data_center, vcpus, ram)
    taken = {name: pod["id"] for pod in _fetch_pods(client) for name in pod_datasets(pod)}
    clash = sorted(set(args.datasets) & set(taken))
    run, token = new_run_id(), secrets.token_urlsafe(24)
    env = {
        "POD_TOKEN": token,
        "POD_RUN": run,
        "POD_DATASETS": ",".join(args.datasets),
        "POD_LOG_EVERY": str(args.log_every),
        "STAGING_VOLUME": stage["id"],
    }
    if kind == "transform":
        env["POD_YEARS"] = args.years or ""
        mounts = {"global": [{"volumeId": VOLUME_ID, "path": "/raw"}],
                  "network": [{"volumeId": stage["id"], "path": "/staging"}]}
        command = bootstrap("transform-pod")
        env |= payload_env("transform-pod")
        prefix, copy, copy_dir = TRANSFORM_PREFIX, [f"{d}.zarr" for d in args.datasets], "transforms"
    else:
        env["OUT_VOLUME"] = TRANSFORMED_VOLUME_ID
        mounts = {"network": [{"volumeId": stage["id"], "path": "/staging"}],
                  "global": [{"volumeId": TRANSFORMED_VOLUME_ID, "path": "/out"}]}
        command = bootstrap("copy-pod")
        env |= payload_env("copy-pod")
        prefix, copy, copy_dir = COPY_PREFIX, [f"{d}.copy" for d in args.datasets], "copies"
    body = {
        "name": f"{prefix}{run}-{'-'.join(args.datasets)}".lower(),
        "image": IMAGE,
        "cloud": "SECURE",
        "disk": TRANSFORM_DISK_GB,
        "ports": [f"{PORT}/http"],
        "env": env,
        "entrypoint": ["/bin/sh", "-c"],
        "cmd": [command],
        "mounts": mounts,
        "dataCenterIds": [data_center],
        "cpu": {"id": flavor, "vcpuCount": vcpus},
    }
    print(f"{kind} pod: CPU {flavor} x{vcpus} ({availability}), ${price:.3f}/hour, in {data_center}")
    print(f"datasets: {', '.join(args.datasets)}" + (f"; years {args.years}" if getattr(args, "years", None) else ""))
    print(f"staging: {stage['id']}; limit {args.hours:g} hours, then the pod is terminated and a rerun resumes")
    if clash:
        raise SystemExit(f"already being worked on: {', '.join(f'{n} ({taken[n]})' for n in clash)}. `watch` follows those runs")
    if not args.run:
        print(json.dumps(shown(body), indent=1))
        print("dry run: pass --run to create the pod")
        return 0
    pod_id = create_when_available(launch, client, body, args.wait)["id"]
    record = {
        "run": run, "pod_id": pod_id, "token": token, "datasets": args.datasets, "kind": kind,
        "copy": copy, "copy_dir": copy_dir, "volume": stage["id"], "created": utc_now(),
        "hours": args.hours, "deadline": time.time() + args.hours * 3600,
    }
    save_run(record)
    if args.detach:
        print(f"{label(record)} created {kind} pod {pod_id}, and left it running.\n"
              "  follow it:  python -m data watch\n"
              "  check it:   python -m data status")
        return 0
    print(f"{label(record)} created {kind} pod {pod_id}. Ctrl-C terminates it (--detach leaves it running)", flush=True)
    return watch(launch, client, [record], terminate_on_interrupt=True)


def cmd_transform(args) -> int:
    return _launch(args, "transform")


def cmd_copy(args) -> int:
    return _launch(args, "copy")


def cmd_info(args) -> int:
    """Describe a local store, or summarize a summary file (such as a copy in ~/.cache)."""
    path = os.path.expanduser(args.path)
    if path.endswith(".json"):
        s = json.loads(open(path).read())
        prov = s.get("provenance", {})
        print(f"{s['dataset']}: {'complete' if s.get('complete') else 'NOT complete'}, {len(s['files']):,} files, "
              f"{s['bytes'] / 1e9:.2f} GB; {prov.get('grouping')}")
        for name, a in sorted(s.get("arrays", {}).items()):
            if len(a["shape"]) == 3 or name.endswith("/values"):
                print(f"  {name}: {a['shape']} {a['dtype']}, chunks {a['chunks']}, {a['attributes'].get('units')}")
        return 0
    from .reader import describe

    print(describe(path))
    return 0
