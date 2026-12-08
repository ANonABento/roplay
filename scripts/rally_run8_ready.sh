#!/usr/bin/env bash
# Run 8 (twin only): ready poses per grip and cap (scripts/analysis/natural_ready.py), natural stance (stand-back 0.764,
# IK prior, the pick keeps U <= library seed + 0.25: run 5's rule). Twin caps 1.0 / 1.5 / 2.0 rad/s (labelled twin
# parameters; the robot's profile stays 0.3).
#   grips: A        today's grip: pads on the handle's thin edges (mount 0 0 0, "handle")
#          B        pads on the handle's flat faces (mount 0 90 0, "in_hand": the face normal = the pads' normal)
#          Bsleeve  B in run 7's clamp-on sleeve (V-matched TPU faces + fingertip pocket)
#          Btube    B in the plain TPU tube as printed 12-08
#   suffix _hold: grip-aware ready pose (--hold-frac $HOLD, default 0.8: the paddle's gravity torque about every
#          friction axis of the grip under 80 % of its capacity, V-tip contact)
# Usage: MUJOCO_GL=egl PYTHONPATH=. bash scripts/rally_run8_ready.sh OUT A_hold B B_hold Bsleeve Btube_hold
set -u
OUT=$1; shift
PY=${PY:-$HOME/roplay_agents/.venv/bin/python}
mkdir -p "$OUT"
jobs=()
for g in "$@"; do for cap in ${CAPS:-1.0 1.5 2.0}; do jobs+=("$g $cap"); done; done
run() {
  set -- $1
  local g=$1 cap=$2 f="$OUT/${1}_c$2.json" x=""
  [ -f "$f" ] && { echo "skip $f"; return; }
  case ${g%_hold} in
    A) x="--mount 0 0 0 --paddle-grip handle" ;;
    B) x="--mount 0 90 0 --paddle-grip in_hand" ;;
    Bsleeve) x="--mount 0 90 0 --paddle-grip sleeve" ;;
    Btube) x="--mount 0 90 0 --paddle-grip tube" ;;
    *) echo "unknown grip $g"; return ;;
  esac
  [ "$g" != "${g%_hold}" ] && x="$x --hold-frac ${HOLD:-0.8} --grip-contact vtip"
  local t0=$(date +%s)
  $PY scripts/analysis/natural_ready.py --cap $cap $x --standoff 0.764 --handle measured --out "$f" > "${f%.json}.log" 2>&1
  echo "$(date +%T) $f ($(( $(date +%s) - t0 )) s): $(grep -o '"pick_reach_in_time": [0-9.]*' "${f%.json}.log") $(grep -o '"pick_U": [0-9.]*' "${f%.json}.log")"
}
export -f run; export OUT PY HOLD
printf '%s\n' "${jobs[@]}" | xargs -P ${PAR:-15} -I{} bash -c 'run "$@"' _ {}
