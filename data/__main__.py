"""The command line: ``python -m data <command>``, from the repository root.

Downloading, onto the raw volume (standard library only):
    sizes [--datasets ...] [--years A-B]         total what a fetch would download
    volume [--volume ID]                         a volume's Runpod record
    fetch [--datasets ...] [--years A-B] [--hours 24] [--detach] [--run]
    fetch --local DIR [--datasets ...] [--years A-B] [--gauges N]

Transforming to zarr v3 (the transform group: uv run --project data --group transform ...):
    staging create [--data-center ID] [--size 50] [--run] | staging delete [--run] | staging show
    transform DATASETS [--years A-B] [--hours 24] [--detach] [--run]     on a pod: raw -> staging
    copy DATASETS [--hours 24] [--detach] [--run]                         on a pod: staging -> transformed
    transform DATASETS --local RAW OUT [--years A-B]                      on this machine, for tests
    copy DATASETS --local STAGING OUT
    info PATH                                    a store, or a summary (<dataset>.zarr.json)

Following any pod these tools start (fetch, transform or copy):
    watch [RUN_ID]                               follow runs; finish each when it's done
    stop RUN_ID [--run]                          finish one run now
    status                                       the volume, running pods, latest manifests
    cleanup [--run]                              terminate every pod these tools started

RUNPOD_API_KEY (volumes, catalog and pods) and the optional USGS_API_KEY come from
the environment, or else from the repository's .env, which is read as text, never
run. Nothing changes on Runpod without --run.
"""

import argparse
import sys
from pathlib import Path

from .config import HOURS, LOG_EVERY_S, MAX_GB, REPO_DIR, TRANSFORM_RAM_GB, TRANSFORM_VCPUS, VOLUME_ID
from .logs import setup_logging

TRANSFORMS = ("epa", "gridmet", "oisst", "ghcn", "isd")


def _datasets(names):
    def parse(text):
        chosen = text.split(",")
        unknown = sorted(set(chosen) - set(names))
        if unknown:
            raise argparse.ArgumentTypeError(f"unknown {unknown}; choose from {','.join(names)}")
        return chosen

    return parse


def _common(s: argparse.ArgumentParser, names) -> None:
    s.add_argument("--datasets", type=_datasets(names), default=list(names),
                   help=f"comma-separated, from {','.join(names)} (default: all)")
    s.add_argument("--years", help="limit every dataset to these years, as A-B or A")
    s.add_argument("--gauges", type=int, help="fetch only the first N USGS gauges (for a test)")
    s.add_argument("--max-gb", type=float, default=MAX_GB, help="the most the data may take")


def _pod_options(s: argparse.ArgumentParser) -> None:
    s.add_argument("--hours", type=float, default=HOURS,
                   help=f"the longest the pod may run; a later run resumes (default {HOURS:g})")
    s.add_argument("--log-every", type=float, default=LOG_EVERY_S, metavar="SECONDS",
                   help=f"how often the pod logs progress (default {LOG_EVERY_S})")
    s.add_argument("--detach", action="store_true",
                   help="create the pod and return; `watch` follows it later")
    s.add_argument("--run", action="store_true", help="create the pod (otherwise print it)")
    s.add_argument("--wait", type=float, default=0, metavar="MINUTES",
                   help="while Runpod has no capacity for the pod, keep trying this long (default 0)")


def parser() -> argparse.ArgumentParser:
    from .config import DATASET_NAMES

    p = argparse.ArgumentParser(
        prog="python -m data",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="command", required=True)
    _common(sub.add_parser("sizes", help="total what a fetch would download"), DATASET_NAMES)
    for name, help_text in (
        ("volume", "a volume's record and data center"),
        ("status", "the volume, running pods and the latest manifests"),
    ):
        s = sub.add_parser(name, help=help_text)
        s.add_argument("--volume", default=VOLUME_ID)
    f = sub.add_parser("fetch", help="download onto the raw volume, through a pod")
    _common(f, DATASET_NAMES)
    f.add_argument("--volume", default=VOLUME_ID)
    f.add_argument("--local", metavar="DIR", help="download into DIR on this machine instead")
    f.add_argument("--gpu", help="a Runpod GPU type id, where no CPU pod is available")
    _pod_options(f)

    st = sub.add_parser("staging", help="the temporary network volume the transforms write to")
    st.add_argument("action", choices=("create", "delete", "show"))
    st.add_argument("--data-center", help="where to create it (default: a US data center with a transform pod available now)")
    st.add_argument("--size", type=int, default=50, help="its size in GB (default 50; it can grow, not shrink)")
    st.add_argument("--yes", action="store_true", help="delete without asking")
    st.add_argument("--run", action="store_true", help="do it (otherwise say what it would do)")
    x = sub.add_parser("transform", help="transform raw datasets into zarr, on a pod (or --local)")
    x.add_argument("datasets", type=_datasets(TRANSFORMS), help=f"comma-separated, from {','.join(TRANSFORMS)}")
    x.add_argument("--years", help="limit every dataset to these years, as A-B or A (for tests)")
    x.add_argument("--local", nargs=2, metavar=("RAW", "OUT"),
                   help="read RAW (a raw volume's directory) and write OUT, on this machine")
    x.add_argument("--no-verify", action="store_true", help="locally, skip checking the raw files' SHA-256")
    x.add_argument("--staging", metavar="ID", help="the staging volume (default: the one `staging create` made)")
    x.add_argument("--vcpus", type=int, default=TRANSFORM_VCPUS, help=f"the fewest vCPUs (default {TRANSFORM_VCPUS})")
    x.add_argument("--ram-gb", type=float, default=TRANSFORM_RAM_GB,
                   help=f"the least RAM, in GB (default {TRANSFORM_RAM_GB}; less means more passes over the raw files)")
    _pod_options(x)
    c = sub.add_parser("copy", help="copy finished stores from staging to the transformed volume (or --local)")
    c.add_argument("datasets", type=_datasets(TRANSFORMS), help=f"comma-separated, from {','.join(TRANSFORMS)}")
    c.add_argument("--local", nargs=2, metavar=("STAGING", "OUT"), help="copy between directories on this machine")
    c.add_argument("--staging", metavar="ID", help="the staging volume (default: the one `staging create` made)")
    _pod_options(c)
    i = sub.add_parser("info", help="describe a store, or a store's summary file")
    i.add_argument("path")

    w = sub.add_parser("watch", help="follow detached runs; finish and terminate them when done")
    w.add_argument("run_id", nargs="?", help="one run's id (default: every run started here)")
    t = sub.add_parser("stop", help="finish one run now: copy its files, terminate its pod")
    t.add_argument("run_id", help="the run's id, as status and watch print it")
    t.add_argument("--run", action="store_true", help="do it (otherwise say what it would do)")
    k = sub.add_parser("cleanup", help="terminate every pod these tools started")
    k.add_argument("--run", action="store_true", help="terminate them (otherwise list them)")
    for hidden in ("fetch-pod", "transform-pod", "copy-pod"):
        sub.add_parser(hidden, help=argparse.SUPPRESS)
    return p


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    setup_logging()
    if args.command == "fetch-pod":
        from .fetch import pod_main

        return pod_main()
    if args.command == "transform-pod":
        from .transform import pod_main

        return pod_main()
    if args.command == "copy-pod":
        from .copying import pod_main

        return pod_main()
    if REPO_DIR not in map(Path, sys.path):
        sys.path.insert(0, str(REPO_DIR))
    from . import runpod

    runpod.load_dotenv()
    if args.command == "transform" and args.local:
        from .config import parse_years
        from .transform import run_local

        raw, out = (Path(p).expanduser().resolve() for p in args.local)
        states = run_local(raw, out, args.datasets, parse_years(args.years), verify=not args.no_verify,
                           log_every=args.log_every)
        return 0 if all(s == "complete" for s in states.values()) else 1
    if args.command == "copy" and args.local:
        from .copying import run_local

        staging, out = (Path(p).expanduser().resolve() for p in args.local)
        for report in run_local(staging, out, args.datasets).values():
            print(report)
        return 0
    from . import fetch, pods

    return {
        "sizes": fetch.cmd_sizes,
        "volume": fetch.cmd_volume,
        "fetch": fetch.cmd_fetch,
        "staging": pods.cmd_staging,
        "transform": pods.cmd_transform,
        "copy": pods.cmd_copy,
        "info": pods.cmd_info,
        "status": runpod.cmd_status,
        "watch": runpod.cmd_watch,
        "stop": runpod.cmd_stop,
        "cleanup": runpod.cmd_cleanup,
    }[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
