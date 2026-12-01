#!/usr/bin/env bash
# Terminate every pod these tools started (lists them without --run).
# Example: scripts/cleanup.sh --run
exec "$(dirname "${BASH_SOURCE[0]}")/_run.sh" cleanup "$@"
