#!/bin/bash
# The lint gate (ruff check + the ratchet): see scripts/lint.py.
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/.." && pwd)
PY=${ROPLAY_PY:-}
if [ -z "$PY" ]; then
  for c in "$REPO/.venv/bin/python" "$REPO/../../../.venv/bin/python" "$HOME/roplay/.venv/bin/python"; do
    [ -x "$c" ] && { PY=$c; break; }; done
fi
PY=${PY:-python3}
cd "$REPO" && exec "$PY" "$HERE/lint.py" "$@"
