"""The pod entrypoint: a worker that fits units, or the merge.

Usage (settings come from the environment; see run/worker.py's Config)::

    python -m nature            # BENCH_ROLE, or "worker"
    python -m nature worker
    python -m nature merge      # BENCH_REPLACE=1 replaces a database

With BENCH_TOKEN set, the pod serves its results directory (status.json, and after
the merge results.jsonl, merge.json and the report bundle) through
nature/shared/serve.py, and keeps serving after it finishes, until the launcher
acknowledges or the deadline passes. Without it (a local or Docker run), it exits
when done.

Logging (nature/shared/logs.py) goes to stdout, the container log, and to
``<fits>/<run>/logs/``, which outlives the pod; the merge copies those logs into its
results, for ``launch fetch``. BENCH_LOG_LEVEL=DEBUG logs more; JAX's compilations
are logged too, unless BENCH_LOG_COMPILES=0.
"""

import json
import logging
import os
import shutil
import sys
import time
from importlib import metadata
from pathlib import Path

import jax

from nature.shared import environment, logs
from nature.shared.serve import ResultsServer

from .run import merge, units, worker

# How often a finished pod checks for the launcher's acknowledgement
ACK_POLL_S = 30
# Exit codes
INCOMPLETE, STOPPED = 3, 4

log = logging.getLogger("nature.pod")


def _manifest(config: worker.Config, role: str) -> None:
    config.results.mkdir(parents=True, exist_ok=True)
    manifest = environment.capture(config.results, config.plan.raw, config.plan.sha256)
    manifest |= {
        "role": role,
        "run": config.run,
        "dataset": config.dataset,
        "pod": config.pod,
        "pods": config.pods,
    }
    (config.results / "manifest.json").write_text(
        json.dumps(manifest, indent=1, default=str)
    )


def _serve_until_acknowledged(server: ResultsServer, deadline: float | None) -> bool:
    """Wait for the launcher's acknowledgement; whether it came before the deadline."""
    while not server.acknowledged.wait(ACK_POLL_S):
        if deadline is not None and time.time() > deadline:
            return False
    return True


def _utc(epoch: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch))


def log_path(config: worker.Config, role: str) -> Path:
    """Where a pod keeps its log on the fits volume."""
    name = "merge.log" if role == "merge" else f"worker-{config.pod}.log"
    return units.run_dir(config.fits, config.run) / "logs" / name


def _log_start(config: worker.Config, role: str) -> None:
    build = environment.build()
    log.info(
        "%s for run %s: dataset %s, pod %d of %d, GPU %s",
        role,
        config.run,
        config.dataset,
        config.pod,
        config.pods,
        config.gpu,
    )
    log.info(
        "%s (commit %s); JAX %s, metalog-jax %s on %s; plan %s, solver chunks of %s",
        f"image {build['version']}" if build.get("version") else "no image",
        (build.get("git_sha") or "unknown")[:12],
        jax.__version__,
        metadata.version("metalog-jax"),
        ", ".join(f"{d.platform}:{d.device_kind}" for d in jax.devices()),
        config.plan.sha256[:12],
        config.plan.chunk_size or "metalog-jax's default",
    )
    if config.deadline is not None:
        log.info(
            "deadline %s, in %s",
            _utc(config.deadline),
            logs.duration(config.deadline - time.time()),
        )
    for label, path in (("data", config.data), ("fits", config.fits)):
        if not path.is_dir():
            log.error("the %s volume isn't mounted at %s", label, path)


def _publish_logs(config: worker.Config) -> None:
    """Copy the run's logs from the fits volume to the results, for fetch."""
    copied = []
    for path in sorted((log_path(config, "merge").parent).glob("*.log")):
        try:
            shutil.copyfile(path, config.results / path.name)
            copied.append(path.name)
        except OSError as error:
            log.warning("couldn't copy %s to the results: %s", path.name, error)
    log.info("the results include the run's logs: %s", ", ".join(copied) or "none")


def _merge(config: worker.Config) -> int:
    """Merge the run; the exit code.

    The logs are published before the final status, since the launcher downloads
    them once it sees that status.
    """
    try:
        summary = merge.merge(config, replace=os.environ.get("BENCH_REPLACE") == "1")
    except merge.Incomplete as error:
        log.error("can't merge: %s", error)
        _publish_logs(config)
        worker.write_status(config, {"state": "incomplete", "reason": str(error)})
        return INCOMPLETE
    log.info("merged: %s", json.dumps(summary))
    _publish_logs(config)
    worker.write_status(config, {"state": "merged", **summary})
    return 0


def _run(role: str) -> int:
    began = time.time()
    config, server = None, None
    try:
        config = worker.Config.from_environment()
        kept = logs.to_file(log_path(config, role))
        # Pods share one compilation cache on the fits volume, so a later pod (or a
        # restarted one) reuses the first one's compilations. Set here, not in the
        # worker, so that tests calling the worker leave JAX's settings alone.
        jax.config.update("jax_compilation_cache_dir", str(config.fits / "jax-cache"))
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
        _log_start(config, role)
        if kept:
            log.info("this log is also kept at %s", kept)
        _manifest(config, role)
        token = os.environ.get("BENCH_TOKEN")
        if token:
            port = int(os.environ.get("BENCH_PORT", "8000"))
            server = ResultsServer(config.results, token, port).start()
            log.info("serving the results on port %d", port)
        if role == "worker":
            status = worker.run(config)
            log.info("worker finished: %s", json.dumps(status))
            code = STOPPED if status["state"] == "stopped" else 0
        else:
            code = _merge(config)
        if server is not None:
            log.info("waiting for the launcher to collect the results")
            if _serve_until_acknowledged(server, config.deadline):
                log.info("the launcher has the results")
            else:
                log.warning("the deadline passed before the launcher had the results")
        log.info(
            "exiting with code %d after %s", code, logs.duration(time.time() - began)
        )
        return code
    except Exception as error:
        log.exception(
            "the %s failed after %s", role, logs.duration(time.time() - began)
        )
        if config is not None:
            try:
                worker.write_status(
                    config,
                    {
                        "state": "failed",
                        "role": role,
                        "error": f"{type(error).__name__}: {error}"[:1000],
                    },
                )
            except Exception:
                log.exception("couldn't record the failure in status.json")
        raise
    finally:
        if server is not None:
            server.stop()


def main(argv: list[str] | None = None) -> int:
    """Run the role named on the command line or in BENCH_ROLE."""
    args = sys.argv[1:] if argv is None else argv
    role = args[0] if args else os.environ.get("BENCH_ROLE", "worker")
    logs.setup()
    # Each compilation, its time, and each cache hit or write, at WARNING: while XLA
    # compiles a new shape the GPU sits idle, which is otherwise a mystery
    compiles = os.environ.get("BENCH_LOG_COMPILES", "1") != "0"
    try:
        if role not in ("worker", "merge"):
            log.error("unknown role %r: expected worker or merge", role)
            return 2
        with jax.log_compiles(compiles):
            return _run(role)
    finally:
        logs.close()


if __name__ == "__main__":
    raise SystemExit(main())
