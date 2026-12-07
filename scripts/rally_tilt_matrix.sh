#!/usr/bin/env bash
# Run 6 (twin only): rallies per paddle mount, stance and twin cap (1.0 / 2.0 rad/s; the robot's profile stays 0.3),
# gentle feed + DeepMind shots, 3 seeds x 30, --diag --natural --grip-load. Configs:
#   before | natural_chain                 run 4's best / run 5's best, today's code path (the reproduction)
#   before_body | natural_chain_body       the same with the rigid paddle model (mass + self-body check), no tilt
#   {n|u}_TILT_TWIST_OFFSET                a mount; n = natural (run 5 stance + prior + chain, ready from
#                                          rally_tilt_ready.sh), u = upright (run 4 stance, no prior)
#   ...+X                                  extra rally_eval args from $EXTRA_<suffix> (stage 3 variants), e.g.
#                                          n_-45_-30_0.05+split with EXTRA_split="--split-step {READY}";
#                                          +noprior drops the IK prior (stance + natural ready kept); +noprior_X
#                                          drops it and adds $EXTRA_noprior_X
# Usage: MUJOCO_GL=egl PYTHONPATH=. bash scripts/rally_tilt_matrix.sh OUT READY_DIR config ...
set -u
OUT=$1; READY=$2; shift 2
PY=${PY:-$HOME/roplay_agents/.venv/bin/python}
P2=docs/research/ping_pong_run2_1206/ready_p2_c1.0.json
NAT=docs/research/ping_pong_natural_1207
mkdir -p "$OUT" "$OUT/lib"
common="--mode lowcap --spread 0.15 --contact published --predictor spin --spin-prior dm --dm data/pingpong/rallies.json --diag --natural --seeds 2 7 11 --workers 3"
jobs=()
for cfg in "$@"; do
  base=${cfg%%+*}; var=""; [ "$base" != "$cfg" ] && var=${cfg#*+}
  for cap in ${CAPS:-1.0 2.0}; do
    case $base in
      before) if [ $cap = 1.0 ]; then x="--ready $P2"; else x="--ready $NAT/run4_ready_c2.0.json --lib-ready $P2"; fi ;;
      before_body) if [ $cap = 1.0 ]; then x="--ready $P2"; else x="--ready $NAT/run4_ready_c2.0.json --lib-ready $P2"; fi
        x="$x --paddle-model body --grip-load" ;;
      natural_chain) x="--stance --standoff 0.764 --prior --ready $NAT/ready_c$cap.json --lib-ready $NAT/lib_ready.json --chain" ;;
      natural_chain_body) x="--stance --standoff 0.764 --prior --ready $NAT/ready_c$cap.json --lib-ready $NAT/lib_ready.json --chain --paddle-model body --grip-load" ;;
      n_*|u_*)
        IFS=_ read -r st t w o <<< "$base"
        rj=$READY/${st}_${t}_${w}_${o}_c$cap.json
        [ -f "$rj" ] || { echo "no ready $rj"; continue; }
        lib=$OUT/lib/${st}_${t}_${w}_${o}.json
        [ -f "$lib" ] || $PY -c "import json,sys; d=json.load(open(sys.argv[1])); json.dump({'q': d['q_lib']}, open(sys.argv[2],'w'))" "$rj" "$lib"
        x="--mount $t $w $o --grip-load --ready $rj --lib-ready $lib"
        [ $st = n ] && x="$x --stance --standoff 0.764 --prior --chain" ;;
      *) echo "unknown config $cfg"; exit 1 ;;
    esac
    case $var in noprior*) x=${x/--prior /} ;; esac  # stage 3: no prior at contact (the ready pose keeps it)
    if [ -n "$var" ] && [ "$var" != noprior ]; then ev="EXTRA_$var"; e=${!ev:-}; x="$x ${e//\{READY\}/${rj:-}}"; fi
    for shots in ${SHOTS:-gentle dm}; do jobs+=("${cfg}_${shots}_c$cap|--cap $cap --shots $shots $x"); done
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
printf '%s\n' "${jobs[@]}" | xargs -P ${PAR:-6} -I{} bash -c 'run "$@"' _ {}
