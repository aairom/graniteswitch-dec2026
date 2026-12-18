#!/usr/bin/env bash
# Run the pytest suite from the project root's tests/ folder. Used by the test-gate skill.
# The explicit file list and -c /dev/null keep pytest from scanning the project root, which also
# makes it work in sandboxes that block reading `.env*` files.
set -uo pipefail
cd "$(dirname "$0")"
if [ -x ../.venv/bin/python ]; then PY=../.venv/bin/python; else PY=python3; fi
exec "$PY" -m pytest -q -c /dev/null --rootdir="$PWD" --confcutdir="$PWD" -p no:cacheprovider \
  -W ignore::DeprecationWarning test_*.py
