#!/usr/bin/env bash
# Run 3 stage 5: returns with human-shaped strokes (roplay.rally.stroke_shape) vs the straight low-cap stroke, the
# P2 configuration (ready pose + dm spin prior), 3 seeds x 30, gentle + DeepMind shots, caps 0.3 (the robot's
# profile) and 1.0 (a twin parameter). Usage:
#   MUJOCO_GL=egl PYTHONPATH=. bash scripts/rally_shape_matrix.sh out/ping_pong/simv2/shape
set -u
OUT=${1:-out/ping_pong/simv2/shape}
PY=${PY:-$HOME/roplay_agents/.venv/bin/python}
READY=docs/research/ping_pong_run2_1206/ready_p2_c1.0.json
mkdir -p "$OUT"
common="--mode lowcap --spread 0.15 --contact published --predictor spin --spin-prior dm --ready $READY --dm data/pingpong/rallies.json"
run() {  # name cap shots extra...
  local name=$1 cap=$2 shots=$3
  shift 3
  $PY scripts/rally_eval.py $common --cap "$cap" --shots "$shots" --out "$OUT/$name.json" "$@" > "$OUT/$name.log" 2>&1
}
for cap in 0.3 1.0; do
  for shots in gentle dm; do
    run "straight_${shots}_c$cap" "$cap" "$shots" &
    run "human_${shots}_c$cap" "$cap" "$shots" --shape human &
  done
done
wait
