#!/usr/bin/env bash
# Describe a store, or a store's summary file.
# Example: scripts/info.sh /out/zarr/isd.zarr
exec "$(dirname "${BASH_SOURCE[0]}")/_run.sh" info "$@"
