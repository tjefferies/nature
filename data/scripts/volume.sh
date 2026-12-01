#!/usr/bin/env bash
# A volume's record and data center.
# Example: scripts/volume.sh
exec "$(dirname "${BASH_SOURCE[0]}")/_run.sh" volume "$@"
