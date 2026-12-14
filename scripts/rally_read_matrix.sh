#!/usr/bin/env bash
# Run 3 stage 4: returns with vs without swing reading (the P2 configuration: ready pose + dm spin prior), 3 seeds x 30,
# gentle + DeepMind shots, caps 0.3 (the robot's profile) / 0.6 / 1.0 (twin parameters). Usage:
#   MUJOCO_GL=egl PYTHONPATH=. bash scripts/rally_read_matrix.sh out/ping_pong/simv2/read  [view] [extra args...]
set -u
OUT=${1:-out/ping_pong/simv2/read}
VIEW=${2:-stereo_up}
shift 2 || true
PY=${PY:-$HOME/roplay_agents/.venv/bin/python}
READY=docs/research/ping_pong_run2_1206/ready_p2_c1.0.json
mkdir -p "$OUT"
common="--mode lowcap --spread 0.15 --contact published --predictor spin --spin-prior dm --ready $READY --dm data/pingpong/rallies.json"
run() {  # name cap shots extra...
  local name=$1 cap=$2 shots=$3
  shift 3
  $PY scripts/rally_eval.py $common --cap "$cap" --shots "$shots" --out "$OUT/$name.json" "$@" > "$OUT/$name.log" 2>&1
}
for cap in 0.3 0.6 1.0; do
  for shots in gentle dm; do
    [ -f "$OUT/base_${shots}_c$cap.json" ] || run "base_${shots}_c$cap" "$cap" "$shots" &
    run "read_${VIEW}_${shots}_c$cap" "$cap" "$shots" --swing-read model --read-view "$VIEW" "$@" &
  done
  wait
done
for shots in gentle dm; do
  run "oracle_${shots}_c1.0" 1.0 "$shots" --swing-read oracle &
done
run "oracle_gentle_c0.6" 0.6 gentle --swing-read oracle &
wait
