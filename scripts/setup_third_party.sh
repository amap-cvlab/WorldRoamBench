#!/usr/bin/env bash
set -euo pipefail
WRB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WRB_PYTHON="${WRB_PYTHON:-python3}"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then echo 'setup_third_party.sh [--python PYTHON]'; exit 0; fi
if [[ "${1:-}" == --python ]]; then WRB_PYTHON="$2"; shift 2; fi
if (($#)); then echo 'Unknown option' >&2; exit 2; fi
exec "$WRB_PYTHON" "$WRB_ROOT/scripts/check_third_party.py"
