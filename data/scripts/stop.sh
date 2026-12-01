#!/usr/bin/env bash
# Finish one run now: copy its files, terminate its pod (a dry run without --run).
# Example: scripts/stop.sh 20261129T003731Z --run
exec "$(dirname "${BASH_SOURCE[0]}")/_run.sh" stop "$@"
