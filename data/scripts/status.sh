#!/usr/bin/env bash
# The volume, running pods and the latest manifests.
# Example: scripts/status.sh
exec "$(dirname "${BASH_SOURCE[0]}")/_run.sh" status "$@"
