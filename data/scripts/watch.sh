#!/usr/bin/env bash
# Follow detached runs; finish and terminate them when done.
# Example: scripts/watch.sh 20261129T003731Z
exec "$(dirname "${BASH_SOURCE[0]}")/_run.sh" watch "$@"
