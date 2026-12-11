#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
uv run --locked --extra dev pytest -v tests/test_smoke.py "$@"
