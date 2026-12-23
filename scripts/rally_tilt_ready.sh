#!/usr/bin/env bash
# Run 6 (twin only): ready poses per paddle mount and cap (scripts/analysis/natural_ready.py --mount).
#   natural: run 5's stance + stand-back 0.764 + IK prior; the pick keeps U <= library seed + 0.25 (run 5's rule)
#   upright: run 4's stance, no prior, the venue's standoff; the pick = best reach-in-time (run 4's per-cap rule)
# Usage: MUJOCO_GL=egl PYTHONPATH=. bash scripts/rally_tilt_ready.sh OUT "natural|upright TILT TWIST OFFSET" ...
set -u
OUT=$1; shift
PY=${PY:-$HOME/roplay_agents/.venv/bin/python}
mkdir -p "$OUT"
jobs=()
for spec in "$@"; do for cap in ${CAPS:-1.0 2.0}; do jobs+=("$spec $cap"); done; done
run() {
  set -- $1
  local st=$1 t=$2 w=$3 o=$4 cap=$5 f="$OUT/${1:0:1}_${2}_${3}_${4}_c$5.json"
  [ -f "$f" ] && { echo "skip $f"; return; }
  if [ $st = natural ]; then x="--standoff 0.764"; else x="--upright --u-max 99"; fi
  $PY scripts/analysis/natural_ready.py --cap $cap --mount $t $w $o $x --out "$f" > "${f%.json}.log" 2>&1
  echo "$(date +%T) $f: $(grep -o '"pick_reach_in_time": [0-9.]*' "${f%.json}.log") $(grep -o '"pick_U": [0-9.]*' "${f%.json}.log")"
}
export -f run; export OUT PY
printf '%s\n' "${jobs[@]}" | xargs -P ${PAR:-18} -I{} bash -c 'run "$@"' _ {}
