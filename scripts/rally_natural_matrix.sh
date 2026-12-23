#!/usr/bin/env bash
# Run 5 (twin only): before (run 4's best per cap) vs the natural stance / prior / strokes, at twin caps 1.0 and 2.0
# rad/s (the robot's profile stays 0.3), gentle feed + DeepMind shots, 3 seeds x 30, with --diag (why each miss,
# arm use) and --natural (naturalness of the ready pose and every stroke). Usage:
#   MUJOCO_GL=egl PYTHONPATH=. bash scripts/rally_natural_matrix.sh out/ping_pong/natural_1207 <config> [<config> ...]
# configs: before | natural | natural_reach | natural_chain | natural_waist (see the case below)
set -u
OUT=${1:-out/ping_pong/natural_1207}
shift || true
PY=${PY:-$HOME/roplay_agents/.venv/bin/python}
P2=docs/research/ping_pong_run2_1206/ready_p2_c1.0.json
NAT=${NAT:-docs/research/ping_pong_natural_1207}
mkdir -p "$OUT"
common="--mode lowcap --spread 0.15 --contact published --predictor spin --spin-prior dm --dm data/pingpong/rallies.json --diag --natural --seeds 2 7 11 --workers 3"
jobs=()
for cfg in "$@"; do
  for cap in ${CAPS:-1.0 2.0}; do
    case $cfg in
      before)  # run 4's best: 1.0 the P2 pose; 2.0 the per-cap ready pose (library from P2)
        if [ $cap = 1.0 ]; then x="--ready $P2"; else x="--ready docs/research/ping_pong_natural_1207/run4_ready_c2.0.json --lib-ready $P2"; fi ;;
      natural)  # stand back 16.4 cm (the lean moves the shoulder forward by that) + the player's stance + the IK posture prior + the natural ready pose (library from the natural seed)
        x="--stance --standoff 0.764 --prior --ready $NAT/ready_c$cap.json --lib-ready $NAT/lib_ready.json" ;;
      natural_reach)  # 1.0 only: the stance + prior, but the ready arm picked for reach-in-time (U <= 1.7, elbow high)
        [ $cap = 1.0 ] || continue
        x="--stance --standoff 0.764 --prior --ready $NAT/ready_reach_c$cap.json --lib-ready $NAT/lib_ready.json" ;;
      natural_chain)  # + the kinetic chain stroke timing
        x="--stance --standoff 0.764 --prior --ready $NAT/ready_c$cap.json --lib-ready $NAT/lib_ready.json --chain" ;;
      natural_waist)  # + the waist turn (twin-only)
        x="--stance --standoff 0.764 --prior --ready $NAT/ready_c$cap.json --lib-ready $NAT/lib_ready.json --chain --waist 0.8" ;;
      *) echo "unknown config $cfg"; exit 1 ;;
    esac
    for shots in gentle dm; do jobs+=("${cfg}_${shots}_c$cap|--cap $cap --shots $shots $x"); done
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
