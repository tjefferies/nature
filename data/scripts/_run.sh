#!/usr/bin/env bash
# Shared by the wrappers: run one `data` command from the repository root,
# with the package's own uv project, passing every other argument through.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
package="$(dirname "$here")"
cd "$(dirname "$package")"
exec uv run --project "$package" -m data "$@"
