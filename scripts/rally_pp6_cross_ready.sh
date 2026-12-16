#!/usr/bin/env bash
# pp6 (12-16, twin only): ready poses for the user's crosswise grip (the handle across the fingers, the face normal =
# the pinch axis: mount +-90 90 0, "in_hand", blade centre $XOUT past the TCP along the handle), run 8's recipe
# (natural_ready.py, natural stance, stand-back 0.764, measured handle). Xp = tilt +90, Xm = tilt -90 (the blade on
# either side of the fingers; which one is toward the robot's midline is read from the pose: grip_cross_side.py).
# Usage: MUJOCO_GL=egl PYTHONPATH=. bash scripts/rally_pp6_cross_ready.sh OUT/ready
set -u
OUT=$1
PY=${PY:-.venv/bin/python}
XOUT=${XOUT:-0.14}
mkdir -p "$OUT"
run() {
  set -- $1
  local s=$1 cap=$2 f="$OUT/X$1_c$2.json" t=90
  [ "$s" = m ] && t=-90
  [ -f "$f" ] && { echo "skip $f"; return; }
  $PY scripts/analysis/natural_ready.py --cap $cap --mount $t 90 0 --paddle-grip in_hand --paddle-out $XOUT \
      --standoff 0.764 --handle measured --out "$f" > "${f%.json}.log" 2>&1
  echo "$(date +%T) $f: $(grep -o '"pick_reach_in_time": [0-9.]*' "${f%.json}.log") $(grep -o '"pick_U": [0-9.]*' "${f%.json}.log")"
}
export -f run; export OUT PY XOUT
printf '%s\n' "p 1.0" "p 1.5" "m 1.0" "m 1.5" | xargs -P 4 -I{} bash -c 'run "$@"' _ {}
