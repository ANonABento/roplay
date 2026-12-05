#!/bin/bash
# Fast feedback: the tests related to a change (minus slow) + the smoke set; --pre-deploy adds the slow
# related ones. See scripts/quick_test.py for how files map to tests.
#   scripts/quick_test.sh [changed files...] [--pre-deploy] [--list] [--all] [pytest args...]
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/.." && pwd)
PY=${ROPLAY_PY:-}
if [ -z "$PY" ]; then
  for c in "$REPO/.venv/bin/python" "$REPO/../../../.venv/bin/python" "$HOME/roplay/.venv/bin/python"; do
    [ -x "$c" ] && { PY=$c; break; }; done
fi
PY=${PY:-python3}
cd "$REPO" && exec "$PY" "$HERE/quick_test.py" "$@"
