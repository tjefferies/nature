#!/usr/bin/env bash
# Transform raw datasets into zarr, on a pod or --local (a dry run without --run).
# Example: scripts/transform.sh isd --vcpus 4 --ram-gb 16 --detach --run --wait 60
exec "$(dirname "${BASH_SOURCE[0]}")/_run.sh" transform "$@"
