#!/usr/bin/env bash
# Total what a fetch would download.
# Example: scripts/sizes.sh --datasets ghcn,isd
exec "$(dirname "${BASH_SOURCE[0]}")/_run.sh" sizes "$@"
