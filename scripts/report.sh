#!/usr/bin/env bash
# Render REPORT.md from the fetched runs.
#
# Usage:
#   scripts/report.sh [RUN]
#
# What it does:
#   - With RUN, first fetches that run's results, if they aren't here yet
#     (python -m nature.launch fetch RUN, which needs RUNPOD_API_KEY).
#   - Then renders REPORT.md and its charts from every fetched run in
#     results/, keeping each dataset's latest run.
#
# Rendering uses matplotlib, from the dev group. It costs nothing.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/.." && pwd)"
cd "$repo"

if [[ $# -gt 1 ]]; then
  echo "usage: $0 [RUN]" >&2
  exit 2
fi
if [[ $# -eq 1 ]]; then
  run="$1"
  if ! compgen -G "results/$run/report-*.json" > /dev/null; then
    uv run python -m nature.launch fetch "$run"
  fi
fi
uv run python -m nature.report.render
