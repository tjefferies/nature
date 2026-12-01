#!/usr/bin/env bash
# Copy finished stores from staging to the transformed volume (a dry run without --run).
# Example: scripts/copy.sh epa,gridmet,oisst,ghcn,isd --run
exec "$(dirname "${BASH_SOURCE[0]}")/_run.sh" copy "$@"
