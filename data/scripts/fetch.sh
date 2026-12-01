#!/usr/bin/env bash
# Download onto the raw volume, through a pod (a dry run without --run).
# Example: scripts/fetch.sh --datasets isd --run
exec "$(dirname "${BASH_SOURCE[0]}")/_run.sh" fetch "$@"
