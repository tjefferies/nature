#!/usr/bin/env bash
# Run nature on Runpod: a thin wrapper around its launcher.
#
# Usage:
#   scripts/run_runpod.sh COMMAND [ARGS...]
#
# Commands (each is a dry run without --run):
#   volume create|show|grow   the fits network volume
#   run --dataset DS --pods N --image IMAGE@sha256:...   start (or resume) a dataset
#   status RUN [--terminate-finished]                    follow a run
#   watch RUN [--every 60]                               follow it until every pod has
#                                                        finished, terminating workers as
#                                                        they finish (needs no --run)
#   merge RUN [--run]                                    build the database
#   fetch RUN                                            download results, end the merge pod
#   cleanup [--run]                                      list or end this benchmark's pods
#
#   python -m nature.launch --help has every option.
#
# Requires:
#   RUNPOD_API_KEY in the environment (it's never printed), and for `run`,
#   REAL_WORLD_DATA_VOLUME (or --data-volume): the transformed volume's ID.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [ $# -eq 0 ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
	awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "${BASH_SOURCE[0]}"
	exit 0
fi
[ -n "${RUNPOD_API_KEY:-}" ] || { echo "run_runpod.sh: set RUNPOD_API_KEY" >&2; exit 64; }
exec uv run python -m nature.launch "$@"
