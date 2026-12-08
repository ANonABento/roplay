#!/bin/bash
# Console v3 on the Mac with fake live data (no robot): a real saved look + the real pick made from it (12-05),
# the fake feed playing that look's head colour, depth, wrists and the run's measured arm, the fake arm status and
# voice lines. Open http://127.0.0.1:${PORT}/v3 (v2 stays at /).
#   bash scripts/console_v3_fake.sh [port] [workdir]          # Ctrl-C stops both
# The look comes from ~/roplay_data/thor_1205/roplay (fake_live --v3-src to change it); without it only the
# synthetic look is there. Its own gate dir and arm-status file: never another console's.
set -e
PORT=${1:-8799}
W=${2:-$(mktemp -d /tmp/console_v3.XXXX)}
PY=${PY:-$(cd "$(dirname "$0")/.." && pwd)/.venv/bin/python}
[ -x "$PY" ] || PY=python3
cd "$(dirname "$0")/.."
mkdir -p "$W/data" "$W/gate"
export ROPLAY_GATE_DIR="$W/gate" ROPLAY_ARM_STATUS="$W/arm_live.json"
OUT=$("$PY" -m roplay.runtime.g2.console.fake_live --log "$W/live.log" --data "$W/data" --v3 --once)
echo "$OUT"
SNAP=$(echo "$OUT" | sed -n 's/.*ROPLAY_FAKE_SNAP=\([^ ]*\).*/\1/p')
TRAJ=$(echo "$OUT" | sed -n 's/.*ROPLAY_FAKE_TRAJ=\([^ ]*\).*/\1/p')
"$PY" -m roplay.runtime.g2.console.fake_live --log "$W/live.log" --data "$W/data" --v3 > "$W/fake_live.out" 2>&1 &
FL=$!
trap 'kill $FL 2>/dev/null' EXIT
echo "console v3: http://127.0.0.1:$PORT/v3   (v2: http://127.0.0.1:$PORT/)   work dir $W"
ROPLAY_FAKE_SNAP="$SNAP" ROPLAY_FAKE_TRAJ="$TRAJ" "$PY" -m roplay.runtime.g2.console.server --port "$PORT" --fake-feed \
  --log "$W/live.log" --data "$W/data"
