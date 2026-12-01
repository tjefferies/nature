#!/usr/bin/env bash
# The temporary network volume the transforms write to (create, delete or show).
# Example: scripts/staging.sh show
exec "$(dirname "${BASH_SOURCE[0]}")/_run.sh" staging "$@"
