#!/usr/bin/env bash
# Judge learned stroke residuals in the CPU RallyTwin (the reference): run 5's natural_chain config (stance, stand back
# 0.764 m, IK prior, natural ready pose, kinetic chain) at twin caps 1.0 / 2.0 rad/s (the robot's profile stays 0.3),
# gentle feed + DeepMind shots, eval seeds 2 7 11 x 30 balls, --diag --natural (same as scripts/rally_natural_matrix.sh).
#   MUJOCO_GL=egl PYTHONPATH=. bash scripts/warp/stroke_eval.sh <out dir> <name>=<residual|none> [...]
#   residual: a policy .npz from scripts/warp/stroke_train.py ({cap} is replaced by the cap), or 7 comma-separated
#   constants, or none (the planner alone)
#   env: CAPS (default "1.0 2.0"), SHOTS ("gentle dm"), SEEDS ("2 7 11"), WORKERS per job (3), PAR jobs at once (4)
set -u
OUT=${1:?out dir}
shift
PY=${PY:-$HOME/roplay_agents/.venv-warp/bin/python}
NAT=docs/research/ping_pong_natural_1207
mkdir -p "$OUT"
common="--mode lowcap --spread 0.15 --contact published --predictor spin --spin-prior dm --dm data/pingpong/rallies.json --diag --natural --seeds ${SEEDS:-2 7 11} --workers ${WORKERS:-3}"
jobs=()
for spec in "$@"; do
  name=${spec%%=*}; res=${spec#*=}
  for cap in ${CAPS:-1.0 2.0}; do
    x="--stance --standoff 0.764 --prior --ready $NAT/ready_c$cap.json --lib-ready $NAT/lib_ready.json --chain"
    r=${res//\{cap\}/$cap}
    [ "$r" = none ] || x="$x --residual $r"
    for shots in ${SHOTS:-gentle dm}; do jobs+=("${name}_${shots}_c$cap|--cap $cap --shots $shots $x"); done
  done
done
run() {
  local name=${1%%|*} args=${1#*|}
  [ -f "$OUT/$name.json" ] && { echo "skip $name"; return; }
  $PY scripts/rally_eval.py $common $args --out "$OUT/$name.json" > "$OUT/$name.log" 2>&1
  echo "$(date +%T) $name: $(grep -o '"return_rate": [0-9.]*' "$OUT/$name.log" | head -1)"
}
export -f run
export OUT PY common
printf '%s\n' "${jobs[@]}" | xargs -P ${PAR:-4} -I{} bash -c 'run "$@"' _ {}
