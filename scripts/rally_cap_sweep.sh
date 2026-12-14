#!/usr/bin/env bash
# Run 4 (twin only): today's stack (the P2 configuration: low-cap stroke, ready pose, `dm` spin prior, published
# contact, spin-aware predictor) at twin caps 0.3 ... 3.0 rad/s, gentle feed + DeepMind shots, with --diag (arm
# speed / accel / torque vs the URDF, lag, braking, why each miss). 0.3 = the robot's own profile (no override);
# every other cap is a twin parameter. 1.0 and 2.0 run 10 seeds (the 3-seed rows are their seeds 2 / 7 / 11:
# runs are deterministic per seed). Usage:
#   MUJOCO_GL=egl PYTHONPATH=. bash scripts/rally_cap_sweep.sh out/ping_pong/cap_1207 [extra rally_eval args...]
set -u
OUT=${1:-out/ping_pong/cap_1207}
shift || true
EXTRA="$*"
PY=${PY:-$HOME/roplay_agents/.venv/bin/python}
READY=${READY:-docs/research/ping_pong_run2_1206/ready_p2_c1.0.json}
mkdir -p "$OUT"
common="--mode lowcap --spread 0.15 --contact published --predictor spin --spin-prior dm --ready $READY --dm data/pingpong/rallies.json --diag"
jobs=()
for cap in 0.3 0.5 0.75 1.5 3.0; do
  for shots in gentle dm; do jobs+=("${shots}_c$cap|--cap $cap --shots $shots --seeds 2 7 11 --workers 3"); done
done
for cap in 1.0 2.0; do
  for shots in gentle dm; do jobs+=("${shots}_c${cap}_s10|--cap $cap --shots $shots --seeds 2 7 11 3 5 13 17 19 23 29 --workers 5"); done
done
run() {
  local name=${1%%|*} args=${1#*|}
  [ -f "$OUT/$name.json" ] && { echo "skip $name"; return; }
  $PY scripts/rally_eval.py $common $args $EXTRA --out "$OUT/$name.json" > "$OUT/$name.log" 2>&1
  echo "$(date +%T) $name: $(grep -o '"return_rate": [0-9.]*' "$OUT/$name.log" | head -1)"
}
export -f run
export OUT PY common EXTRA
printf '%s\n' "${jobs[@]}" | xargs -P "${PAR:-5}" -I{} bash -c 'run "$@"' _ {}
echo done
