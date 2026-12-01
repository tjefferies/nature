"""The laptop side of every pod: Runpod's API, payloads, run records, watching and stopping."""

import base64
import datetime as dt
import io
import json
import os
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .config import (
    CACHE_DIR,
    DATASET_NAMES,
    POD_PREFIXES,
    POLL_S,
    REPO_DIR,
    RUNS_DIR,
    SECRET_ENV,
    VCPUS,
)
from .retrying import (
    DOWNLOAD,
    IncompleteDownload,
    RetryError,
    stop_after_attempt,
    wait_exponential,
    wait_random,
)
from .status import ACTIVE

# On this machine: Runpod


DOTENV_KEYS = ("RUNPOD_API_KEY", "USGS_API_KEY")


def load_dotenv(path: Path = REPO_DIR / ".env") -> None:
    """Set DOTENV_KEYS from .env's KEY=VALUE lines, unless already set.

    The file is read as text, never run, and nothing else in it is used.
    """
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        key, sep, value = line.strip().removeprefix("export ").partition("=")
        key = key.strip()
        if sep and key in DOTENV_KEYS and not os.environ.get(key):
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
                value = value[1:-1]
            if value:
                os.environ[key] = value


def _runpod():
    from nature.shared import runpod as launch

    key = os.environ.get("RUNPOD_API_KEY")
    if not key:
        raise SystemExit("set RUNPOD_API_KEY, in the environment or in .env")
    return launch, launch.RunpodClient(key)


def _listed(response, *keys) -> list:
    if isinstance(response, dict):
        for key in keys:
            if isinstance(response.get(key), list):
                return response[key]
        return []
    return response or []


VOLUME_KINDS = (("global", "global-volumes"), ("network", "network-volumes"))


def resolve_volume(launch, client, volume_id: str) -> tuple[str, dict]:
    """The volume's kind, global or network, and its Runpod record."""
    for kind, path in VOLUME_KINDS:
        try:
            return kind, client.request("GET", f"/{path}/{volume_id}")
        except launch.RunpodError as error:
            if error.status not in (400, 404):
                raise
    found = []
    for kind, path in VOLUME_KINDS:
        try:
            for v in _listed(client.request("GET", f"/{path}"), "networkVolumes", "globalVolumes", "data"):
                found.append(f"  {kind}: {v.get('id')} {v.get('name')!r} {v.get('size', '')} {v.get('dataCenter', '')}")
        except launch.RunpodError as error:
            found.append(f"  {kind}: couldn't list ({error})")
    raise SystemExit(
        f"no network or global volume has the id {volume_id}. Your volumes:\n"
        + ("\n".join(found) or "  none")
    )


def _choose_by_data_center(client, data_center: str, vcpus: int, min_ram_gb: float) -> list:
    """Flavors the data-center catalog says are available there, when the CPU catalog
    doesn't list the data center at all (the two disagree at times)."""
    centers = _listed(client.request("GET", "/catalog/datacenters", query={"include": "CPU_AVAILABILITY"}), "dataCenters")
    here = next((c for c in centers if c.get("id") == data_center), {})
    offered = {c["id"]: c.get("availability") for c in here.get("cpuAvailability", []) if c.get("availability") not in (None, "NONE")}
    query = {"include": "AVAILABILITY", "product": "POD", "vcpuCount": vcpus}
    choices = []
    for cpu in _listed(client.request("GET", "/catalog/cpus", query=query), "cpus"):
        if cpu["id"] not in offered:
            continue
        per_vcpu = (cpu.get("price") or {}).get("securePerVcpu")
        span = cpu.get("vcpu") or {}
        for count in (vcpus, vcpus * 2, vcpus * 4):
            ram = float(cpu.get("ramGbPerVcpu") or 0) * count
            if per_vcpu is not None and ram >= min_ram_gb and span.get("min", 0) <= count <= span.get("max", count):
                choices.append((float(per_vcpu) * count, cpu["id"], f"{offered[cpu['id']]} (data-center catalog)", count))
                break
    return choices


def create_when_available(launch, client, body: dict, wait_minutes: float) -> dict:
    """Create a pod; while Runpod has no capacity for it, try again each minute for up to
    ``wait_minutes``.

    Raises:
        RunpodError: For any other refusal, or once the wait is over.
    """
    deadline = time.time() + wait_minutes * 60
    while True:
        try:
            return client.create_pod(body)
        except launch.RunpodError as error:
            detail = str(error).lower()
            no_capacity = any(word in detail for word in ("no longer any instances", "not available", "no instances",
                                                          "insufficient", "capacity", "unavailable"))
            if not no_capacity or time.time() + 60 > deadline:
                raise
            print(f"no capacity for the pod yet ({str(error)[:120]}); trying again in a minute", flush=True)
            time.sleep(60)


def choose_cpu(client, data_center: str | None, vcpus: int = VCPUS, min_ram_gb: float = 0) -> tuple[str, float, str, int]:
    """The cheapest CPU pod available where the volume is, with at least ``vcpus``
    vCPUs and ``min_ram_gb`` of RAM (trying 2x and 4x the vCPUs to reach the RAM).

    Returns:
        tuple: The flavor, its price per hour, its availability, and the vCPUs.

    Raises:
        SystemExit: If none is available.
    """
    choices = []
    for count in (vcpus, vcpus * 2, vcpus * 4):
        query = {"include": "AVAILABILITY", "product": "POD", "vcpuCount": count}
        for cpu in _listed(client.request("GET", "/catalog/cpus", query=query), "cpus"):
            if data_center:
                here = {d["id"]: d.get("availability") for d in cpu.get("dataCenters", [])}
                availability = here.get(data_center, "NONE")
            else:
                availability = cpu.get("availability", "NONE")
            per_vcpu = (cpu.get("price") or {}).get("securePerVcpu")
            span = cpu.get("vcpu") or {}
            ram = float(cpu.get("ramGbPerVcpu") or 0) * count
            if availability in (None, "NONE") or per_vcpu is None or ram < min_ram_gb:
                continue
            if not span.get("min", 0) <= count <= span.get("max", count):
                continue
            choices.append((float(per_vcpu) * count, cpu["id"], availability, count))
        if choices:
            break
    if not choices and data_center:
        choices = _choose_by_data_center(client, data_center, vcpus, min_ram_gb)
    if not choices:
        where = f"in {data_center}" if data_center else "anywhere"
        raise SystemExit(
            f"no CPU pod with {vcpus}+ vCPUs and {min_ram_gb:g}+ GB is available {where}; "
            "rerun with --gpu <GPU type id> to use the cheapest GPU there instead"
        )
    price, flavor, availability, count = min(choices)
    return flavor, price, availability, count


# A pod's payload: the modules its command imports (found by following the
# package's relative imports), the results server, and, for a transform pod, the
# requirements it installs. Runpod refuses a pod request over 100 KB, so the
# payload is an xz tar in base85, split across environment variables.
PAYLOAD_PART = 8000
# Runpod allows 50 environment variables a pod; the payload may use this many
MAX_PAYLOAD_PARTS = 36
# Runpod's limit on a request's body, and the room kept for the rest of the pod's body
BODY_LIMIT, BODY_MARGIN = 102_400, 8_000
# Where a pod unpacks the payload, and so the directory it runs from
POD_ROOT = "/opt/rwd"
# Each pod's command, and the modules it starts from
ENTRIES = {
    "fetch-pod": ("fetch",),
    "copy-pod": ("copying",),
    "transform-pod": ("transform", "epa", "gridmet", "oisst", "ghcn", "isd"),
}
TRANSFORM_REQUIREMENTS = "data/transform-requirements.txt"
# The wheels a transform pod (Linux, CPython 3.13) can install: x86_64 for the pods,
# aarch64 for local Docker tests
WHEEL_PLATFORMS = ("manylinux", "linux")
WHEEL_ARCHES = ("x86_64", "aarch64")
PYTHON_TAGS = ("cp313", "abi3", "py3", "py2.py3")


def module_closure(entries) -> list[str]:
    """The package's modules that ``entries`` import, directly or not, with __main__."""
    import ast

    package = REPO_DIR / "data"
    seen, todo = set(), ["__main__", "__init__", *entries]
    while todo:
        name = todo.pop()
        if name in seen or not (package / f"{name}.py").is_file():
            continue
        seen.add(name)
        tree = ast.parse((package / f"{name}.py").read_text())
        # __main__ imports each command's module only when that command runs, so only
        # its module-level imports count; elsewhere, every import does
        nodes = tree.body if name == "__main__" else ast.walk(tree)
        for node in nodes:
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                todo.extend([node.module] if node.module else [a.name for a in node.names])
    return sorted(seen)


def _wheel_fits(filename: str) -> bool:
    """Whether a wheel installs on Linux CPython 3.13 (x86_64 or aarch64)."""
    parts = filename.removesuffix(".whl").split("-")
    python, abi, platform = parts[-3], parts[-2], parts[-1]
    if "musllinux" in platform:
        return False
    platform_ok = platform == "any" or (platform.startswith(WHEEL_PLATFORMS) and platform.endswith(WHEEL_ARCHES))
    python_ok = any(tag in python.split(".") for tag in PYTHON_TAGS) or python.startswith("cp3") and abi == "abi3"
    return platform_ok and python_ok


def transform_requirements() -> str:
    """The transform group's locked packages, with only the hashes of wheels a pod can use.

    The versions come from ``uv export`` of the package's uv.lock, and the hashes
    from uv.lock itself, so the pod installs exactly what's locked.
    """
    import subprocess
    import tomllib

    project = REPO_DIR / "data"
    exported = subprocess.run(
        ["uv", "export", "--project", str(project), "--frozen", "--only-group", "transform",
         "--no-emit-project", "--no-hashes", "--no-header", "--no-annotate"],
        capture_output=True, text=True, check=True,
    ).stdout
    pins = {}
    for line in exported.splitlines():
        line = line.split(";")[0].strip()
        if "==" in line:
            name, version = line.split("==")
            pins[name.strip().lower().replace("_", "-")] = version.strip()
    lock = tomllib.loads((project / "uv.lock").read_text())
    lines = ["# Generated from uv.lock for this pod: the transform group, Linux wheels for CPython 3.13"]
    for package in lock["package"]:
        name = package["name"].lower().replace("_", "-")
        if pins.get(name) != package.get("version"):
            continue
        hashes = [w["hash"] for w in package.get("wheels", []) if _wheel_fits(w["url"].rsplit("/", 1)[-1])]
        if not hashes:
            raise SystemExit(f"uv.lock has no Linux CPython 3.13 wheel for {name} {package['version']}")
        lines.append(f"{name}=={package['version']} " + " ".join(f"--hash={h}" for h in hashes))
    missing = sorted(set(pins) - {line.split("==")[0] for line in lines[1:]})
    if missing:
        raise SystemExit(f"uv.lock doesn't list {missing} at their exported versions")
    return "\n".join(lines) + "\n"


def payload_files(command: str) -> dict[str, bytes]:
    """What a pod running ``command`` needs, by its path in the repository."""
    package = REPO_DIR / "data"
    files = {f"data/{m}.py": (package / f"{m}.py").read_bytes() for m in module_closure(ENTRIES[command])}
    for rel in ("nature/__init__.py", "nature/shared/__init__.py", "nature/shared/serve.py"):
        files[rel] = (REPO_DIR / rel).read_bytes()
    if command == "transform-pod":
        files["data/bootstrap-requirements.txt"] = (package / "bootstrap-requirements.txt").read_bytes()
        files[TRANSFORM_REQUIREMENTS] = transform_requirements().encode()
    return files


def payload_env(command: str) -> dict:
    """A pod's payload as an xz tar in base85, split across environment variables.

    Raises:
        SystemExit: If it needs more variables, or a bigger request, than Runpod allows.
    """
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:xz", preset=9) as tar:
        for rel, data in sorted(payload_files(command).items()):
            info = tarfile.TarInfo(rel)
            info.size, info.mode = len(data), 0o644
            tar.addfile(info, io.BytesIO(data))
    text = base64.b85encode(buffer.getvalue()).decode()
    parts = [text[i : i + PAYLOAD_PART] for i in range(0, len(text), PAYLOAD_PART)]
    if len(parts) > MAX_PAYLOAD_PARTS or len(text) > BODY_LIMIT - BODY_MARGIN:
        raise SystemExit(
            f"the {command} payload is {len(text):,} characters in {len(parts)} variables; Runpod takes "
            f"{BODY_LIMIT:,} bytes a request and 50 variables a pod"
        )
    env = {f"PAYLOAD_{i}": part for i, part in enumerate(parts)}
    env["PAYLOAD_PARTS"] = str(len(parts))
    return env


def check_body(body: dict) -> None:
    """Refuse a pod request Runpod would refuse for its size.

    Raises:
        SystemExit: If the body is over Runpod's limit.
    """
    import json

    size = len(json.dumps(body).encode())
    if size > BODY_LIMIT:
        raise SystemExit(f"the pod request is {size:,} bytes; Runpod takes at most {BODY_LIMIT:,}")


def bootstrap(command: str) -> str:
    """The pod's start command: unpack the payload, then run ``command``.

    A transform pod first installs uv (pinned by hash in bootstrap-requirements.txt),
    makes a venv, and installs the transform group's locked wheels with
    --require-hashes, so its libraries are exactly the locked ones.
    """
    unpack = (
        "python - <<'EOF'\n"
        "import base64, io, os, tarfile\n"
        "parts = int(os.environ['PAYLOAD_PARTS'])\n"
        "text = ''.join(os.environ[f'PAYLOAD_{i}'] for i in range(parts))\n"
        "with tarfile.open(fileobj=io.BytesIO(base64.b85decode(text)), mode='r:xz') as tar:\n"
        f"    tar.extractall('{POD_ROOT}', filter='data')\n"
        "EOF\n"
        f"cd {POD_ROOT}\n"
    )
    if command != "transform-pod":
        return unpack + f"exec python -u -m data {command}"
    return unpack + (
        "set -e\n"
        "python -m pip install --no-cache-dir --disable-pip-version-check --root-user-action=ignore "
        "--require-hashes -r data/bootstrap-requirements.txt\n"
        "export UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy UV_CACHE_DIR=/tmp/uv-cache\n"
        f"uv venv --python python3 {POD_ROOT}/venv\n"
        f"uv pip install --python {POD_ROOT}/venv/bin/python --require-hashes --no-deps -r {TRANSFORM_REQUIREMENTS}\n"
        f"exec {POD_ROOT}/venv/bin/python -u -m data {command}"
    )


def _shown_value(key: str, value: str) -> str:
    if key in SECRET_ENV:
        return "<secret>"
    if key.startswith("PAYLOAD_") and key != "PAYLOAD_PARTS":
        return f"<{len(value)} characters>"
    return value


def shown(body: dict) -> dict:
    """A pod body without its secrets or payload, for printing."""
    env = {k: _shown_value(k, v) for k, v in (body.get("env") or {}).items()}
    return {**body, "env": env, "cmd": ["<unpack the payload, run this file's pod command>"]}


def tilde(path: Path) -> str:
    text, home = str(path), str(Path.home())
    return "~" + text[len(home) :] if text.startswith(home) else text


def describe(status: dict) -> str:
    lines = [f"state: {status.get('state')}"]
    for name, d in sorted(status.get("datasets", {}).items()):
        total = d.get("bytes_total") or 0
        lines.append(
            f"  {name:8} {d.get('state', ''):12} {d.get('files_done', 0):>7,}/"
            f"{d.get('files_total', 0):,} files  {d.get('bytes_done', 0) / 1e9:6.2f}/"
            f"{total / 1e9:.2f} GB" + (f"  {d['error_count']} errors" if d.get("error_count") else "")
        )
    if status.get("retries"):
        counts = ", ".join(f"{k} {v:,}" for k, v in sorted(status["retries"].items()))
        lines.append(f"  retried: {counts}")
    if status.get("error"):
        lines.append(f"  error: {status['error']}")
    return "\n".join(lines)


# Runs: a fetch pod's id and token, kept on this machine so `watch` can reattach


def new_run_id() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")


def save_run(record: dict) -> None:
    """Save a run's record, readable only by you: its token is the pod's secret path."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = RUNS_DIR / f"{record['run']}.json"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w") as out:
        json.dump(record, out, indent=1)


def saved_runs() -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(RUNS_DIR.glob("*.json"))]


def forget_run(record: dict) -> None:
    (RUNS_DIR / f"{record['run']}.json").unlink(missing_ok=True)


def label(record: dict) -> str:
    return f"[{record['run']} {','.join(record['datasets'])}]"


def _prefix(name: str) -> str | None:
    return next((p for p in POD_PREFIXES if name.startswith(p)), None)


def _fetch_pods(client) -> list[dict]:
    """Every pod these tools started: fetch, transform and copy pods."""
    return [p for p in client.list_pods() if _prefix(str(p.get("name", "")))]


def pod_datasets(pod: dict) -> list[str]:
    """The datasets a pod is working on, from its name's ending."""
    name = str(pod.get("name", ""))
    parts = name.removeprefix(_prefix(name) or "").split("-")
    return [p for p in parts[1:] if p in DATASET_NAMES]


def pod_exists(launch, client, pod_id: str) -> bool:
    try:
        client.get_pod(pod_id)
    except launch.RunpodError as error:
        if error.status == 404:
            return False
        raise
    return True


# The proxy, from this machine: a few quick attempts
PROXY = DOWNLOAD.copy(
    stop=stop_after_attempt(5), wait=wait_exponential(multiplier=2, max=30) + wait_random(0, 1)
)


@PROXY
def proxy_json(url: str) -> bytes:
    """A JSON file the pod serves, retried until it's whole."""
    from nature.shared import runpod as launch

    data = launch.fetch(url, 300)
    try:
        json.loads(data)
    except ValueError as error:
        raise IncompleteDownload(f"not whole JSON: {error}") from None
    return data


def record_files(record: dict) -> list[str]:
    """The files a run's pod serves for the laptop to keep, without ``.json``.

    A fetch run's are its datasets' manifests; a transform or copy run names its
    own in ``copy``. The run's status is always among them.
    """
    return [*record.get("copy", record["datasets"]), f"status-{record['run']}"]


def finish(launch, client, record: dict, state: str | None) -> str:
    """Copy a run's files, acknowledge, terminate its pod and forget it."""
    url = f"{launch.proxy_url(record['pod_id'])}/{record['token']}"
    out = CACHE_DIR / record.get("copy_dir", "manifests") / record["run"]
    out.mkdir(parents=True, exist_ok=True)
    copied = 0
    for name in record_files(record):
        try:
            (out / f"{name}.json").write_bytes(proxy_json(f"{url}/{name}.json"))
            copied += 1
        except urllib.error.HTTPError as error:
            if error.code != 404:
                print(f"{label(record)} couldn't copy {name}.json: {error}")
            elif not name.startswith("status-"):
                print(f"{label(record)} no {name}.json: the run stopped before writing it")
        except (RetryError, OSError, ValueError) as error:
            print(f"{label(record)} couldn't copy {name}.json: {error}")
    if copied:
        print(f"{label(record)} {copied} manifest file(s) copied to {tilde(out)}")
    try:
        PROXY.call(launch.fetch, f"{url}/ack", 30)
    except (RetryError, OSError, ValueError):
        pass  # the pod is terminated either way
    terminate(client, record)
    return state or "stopped"


def terminate(client, record: dict) -> None:
    client.delete_pod(record["pod_id"])
    forget_run(record)
    print(f"{label(record)} terminated pod {record['pod_id']}", flush=True)


# A dataset in one of these states has finished, one way or the other
FINISHED = ("complete", "incomplete", "failed")


def datasets_finished(status: dict, names) -> bool:
    """Whether every dataset of a run has finished, complete or not."""
    datasets = status.get("datasets") or {}
    return all((datasets.get(n) or {}).get("state") in FINISHED for n in names)


def all_complete(status: dict, names) -> bool:
    return all((status.get("datasets") or {}).get(n, {}).get("state") == "complete" for n in names)


def watch(launch, client, records: list[dict], terminate_on_interrupt: bool) -> int:
    """Follow runs until each is done, failed or past its deadline, then finish it.

    Ctrl-C terminates the pods if ``terminate_on_interrupt``; otherwise it only
    stops watching, and the pods keep running.
    """
    active = {r["run"]: {**r, "last": None, "waiting": False} for r in records}
    states = {}
    try:
        while active:
            for run, r in list(active.items()):
                url = f"{launch.proxy_url(r['pod_id'])}/{r['token']}"
                try:
                    status = json.loads(launch.fetch(f"{url}/status-{run}.json", 30))
                except (urllib.error.URLError, TimeoutError, ValueError, OSError):
                    status = None
                    if not pod_exists(launch, client, r["pod_id"]):
                        print(f"{label(r)} pod {r['pod_id']} is gone; forgetting the run")
                        forget_run(r)
                        states[run] = "gone"
                        del active[run]
                        continue
                    if not r["waiting"]:
                        print(f"{label(r)} waiting for the pod to serve its status", flush=True)
                        r["waiting"] = True
                state = (status or {}).get("state")
                if state in ACTIVE and datasets_finished(status, r["datasets"]):
                    # Its datasets are done and their manifests written; only the
                    # run's final status write is missing, which a volume can lose
                    print(f"{label(r)} every dataset has finished; finishing the run")
                    state = "done" if all_complete(status, r["datasets"]) else "failed"
                if status:
                    text = describe(status)
                    if text != r["last"]:
                        print(f"{time.strftime('%H:%M:%S')} {label(r)} {text}", flush=True)
                        r["last"] = text
                if state in ("done", "failed"):
                    states[run] = finish(launch, client, r, state)
                    del active[run]
                elif time.time() > r["deadline"]:
                    print(f"{label(r)} past its {r['hours']:g}-hour limit; fetch again to resume")
                    states[run] = finish(launch, client, r, None)
                    del active[run]
            if active:
                time.sleep(POLL_S)
    except KeyboardInterrupt:
        if terminate_on_interrupt:
            for r in active.values():
                terminate(client, r)
        else:
            print("\nstopped watching; the pods keep running. `watch` reattaches")
        return 130
    return 0 if all(s == "done" for s in states.values()) else 1



def cmd_stop(args) -> int:
    """Finish one run now: copy its manifests, then terminate its pod."""
    launch, client = _runpod()
    record = next((r for r in saved_runs() if r["run"] == args.run_id), None)
    if record is None:
        known = ", ".join(f"{r['run']} ({','.join(r['datasets'])})" for r in saved_runs()) or "none"
        raise SystemExit(f"no run {args.run_id} was started here; runs: {known}")
    if not pod_exists(launch, client, record["pod_id"]):
        forget_run(record)
        print(f"{label(record)} pod {record['pod_id']} is already gone; forgot the run")
        return 0
    url = f"{launch.proxy_url(record['pod_id'])}/{record['token']}"
    try:
        status = json.loads(proxy_json(f"{url}/status-{record['run']}.json"))
        print(f"{label(record)} {describe(status)}")
        finished = datasets_finished(status, record["datasets"])
    except (RetryError, OSError, ValueError) as error:
        print(f"{label(record)} its status is unavailable: {error}")
        finished = False
    if not finished:
        print(f"{label(record)} NOT every dataset has finished: stopping now leaves the rest "
              "for a later fetch, which resumes")
    if not args.run:
        print(f"dry run: pass --run to copy its manifests and terminate pod {record['pod_id']}")
        return 0
    finish(launch, client, record, "done" if finished else None)
    return 0


def cmd_watch(args) -> int:
    launch, client = _runpod()
    records = [r for r in saved_runs() if not args.run_id or r["run"] == args.run_id]
    live = []
    for record in records:
        if pod_exists(launch, client, record["pod_id"]):
            live.append(record)
        else:
            print(f"{label(record)} pod {record['pod_id']} is gone; forgetting the run")
            forget_run(record)
    if not live:
        print("no runs to watch" + (f" with the id {args.run_id}" if args.run_id else ""))
        return 0
    print(f"watching {len(live)} run(s); Ctrl-C stops watching and leaves the pods running")
    return watch(launch, client, live, terminate_on_interrupt=False)


def cmd_status(args) -> int:
    if os.environ.get("RUNPOD_API_KEY"):
        launch, client = _runpod()
        kind, volume = resolve_volume(launch, client, args.volume)
        print(f"{kind} volume {volume.get('id')} {volume.get('name')!r} "
              f"{volume.get('size', '')} {volume.get('dataCenter', '')}".rstrip())
        runs = {r["pod_id"]: r for r in saved_runs()}
        for pod in _fetch_pods(client):
            record = runs.get(pod.get("id"))
            if record:
                late = time.time() > record["deadline"]
                print(f"  running: {label(record)} pod {pod['id']}, started {record['created']}"
                      + ("; PAST ITS LIMIT: `watch` finishes it" if late else "; `watch` follows it"))
            else:
                print(f"  running: pod {pod.get('id')} {pod.get('name')}, not started here; "
                      "`cleanup --run` terminates it")
    for kind in ("transforms", "copies"):
        found = {}
        for run in sorted((CACHE_DIR / kind).glob("*/")):
            for path in run.glob("*.json"):
                if not path.name.startswith("status"):
                    found[path.name.split(".")[0]] = path
        if found:
            what = {"transforms": "transform summary", "copies": "copy report"}[kind]
            print(f"latest {what} of each dataset, in {tilde(CACHE_DIR / kind)}:")
            for name, path in sorted(found.items()):
                s = json.loads(path.read_text())
                if kind == "transforms":
                    print(f"  {name:8} {'complete' if s.get('complete') else 'INCOMPLETE':10} {len(s.get('files', [])):>7,} files "
                          f"{s.get('bytes', 0) / 1e9:7.2f} GB  ({path.parent.name})")
                else:
                    print(f"  {name:8} copied {s.get('bytes', 0) / 1e9:7.2f} GB, finished {s.get('finished')}  ({path.parent.name})")
    latest = {}
    for copy in sorted((CACHE_DIR / "manifests").glob("*/")):
        for path in copy.glob("*.json"):
            if not path.name.startswith("status"):
                latest[path.stem] = path
    if not latest:
        print("no manifest copies yet")
        return 0
    print(f"latest manifest of each dataset, in {tilde(CACHE_DIR / 'manifests')}:")
    for name in DATASET_NAMES:
        if name not in latest:
            print(f"  {name:8} not fetched")
            continue
        m = json.loads(latest[name].read_text())
        print(f"  {name:8} {'complete' if m.get('complete') else 'INCOMPLETE':10} "
              f"{len(m['files']):>7,} files {m.get('bytes', 0) / 1e9:7.2f} GB  "
              f"updated {m.get('updated')}  ({latest[name].parent.name})")
    return 0


def cmd_cleanup(args) -> int:
    _, client = _runpod()
    pods = _fetch_pods(client)
    runs = {r["pod_id"]: r for r in saved_runs()}
    for pod in pods:
        print(f"{'terminating' if args.run else 'would terminate'} {pod.get('id')} {pod.get('name')}")
        if args.run:
            client.delete_pod(pod["id"])
            if pod.get("id") in runs:
                forget_run(runs[pod["id"]])
    if not pods:
        print("no fetch pods")
    elif not args.run:
        print("dry run: pass --run to terminate them")
    return 0


