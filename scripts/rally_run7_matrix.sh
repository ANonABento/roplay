#!/usr/bin/env bash
# Run 7 (twin only): rally_tilt_matrix.sh's configs and protocol (3 seeds x 30, gentle feed + DeepMind shots, twin caps
# 1.0 / 2.0 rad/s; the robot's profile stays 0.3) under run 7's judge (the clean return rule, dead balls end the point),
# with the predictor log on (rally_eval --pred-log OUT/predlog/NAME, read-only) for the contact-prediction study.
#   configs: as rally_tilt_matrix.sh (before | natural_chain | {n|u}_TILT_TWIST_OFFSET[+variant]), plus
#            i_TILT_TWIST_0 (run 7: the in-hand grip, natural stance; ready poses in $READY7), variants from
#            $EXTRA_<suffix> (e.g. EXTRA_reach="--reach-margin 0.05", EXTRA_noprior_reach="--reach-margin 0.05")
#   $ARGS:   extra rally_eval args for every job (e.g. "--judge loose" to reproduce runs 4-6's judge)
#   $SEEDS:  default "2 7 11"; $CAPS default "1.0 2.0"; $SHOTS default "gentle dm"; $PAR parallel jobs (default 6)
# Usage: MUJOCO_GL=egl PYTHONPATH=. bash scripts/rally_run7_matrix.sh OUT config ...
set -u
OUT=$1; shift
READY=${READY:-docs/research/ping_pong_tilt_1208/ready}
PY=${PY:-$HOME/roplay_agents/.venv/bin/python}
P2=docs/research/ping_pong_run2_1206/ready_p2_c1.0.json
NAT=docs/research/ping_pong_natural_1207
mkdir -p "$OUT" "$OUT/lib"
common="--mode lowcap --spread 0.15 --contact published --predictor spin --spin-prior dm --dm data/pingpong/rallies.json --diag --natural --seeds ${SEEDS:-2 7 11} --workers 3 ${ARGS:-}"
jobs=()
for cfg in "$@"; do
  base=${cfg%%+*}; var=""; [ "$base" != "$cfg" ] && var=${cfg#*+}
  for cap in ${CAPS:-1.0 2.0}; do
    rj=""
    case $base in
      before) if [ $cap = 1.0 ]; then x="--ready $P2"; else x="--ready $NAT/run4_ready_c2.0.json --lib-ready $P2"; fi ;;
      before_body) if [ $cap = 1.0 ]; then x="--ready $P2"; else x="--ready $NAT/run4_ready_c2.0.json --lib-ready $P2"; fi
        x="$x --paddle-model body --grip-load" ;;
      natural_chain) x="--stance --standoff 0.764 --prior --ready $NAT/ready_c$cap.json --lib-ready $NAT/lib_ready.json --chain" ;;
      natural_chain_body) x="--stance --standoff 0.764 --prior --ready $NAT/ready_c$cap.json --lib-ready $NAT/lib_ready.json --chain --paddle-model body --grip-load" ;;
      n_*|u_*|i_*)
        IFS=_ read -r st t w o <<< "$base"
        rd=$READY; [ $st = i ] && rd=${READY7:-docs/research/ping_pong_run7_1208/ready}
        rj=$rd/${st}_${t}_${w}_${o}_c$cap.json
        [ -f "$rj" ] || { echo "no ready $rj"; continue; }
        lib=$OUT/lib/${st}_${t}_${w}_${o}.json
        [ -f "$lib" ] || $PY -c "import json,sys; d=json.load(open(sys.argv[1])); json.dump({'q': d['q_lib']}, open(sys.argv[2],'w'))" "$rj" "$lib"
        x="--mount $t $w $o --grip-load --ready $rj --lib-ready $lib"
        [ $st = i ] && x="$x --paddle-grip in_hand"  # run 7: the paddle's own handle held at the angle (natural stance)
        [ $st != u ] && x="$x --stance --standoff 0.764 --prior --chain" ;;
      *) echo "unknown config $cfg"; exit 1 ;;
    esac
    case $var in noprior*) x=${x/--prior /} ;; esac  # no prior at contact (the ready pose keeps it)
    if [ -n "$var" ] && [ "$var" != noprior ]; then ev="EXTRA_${var//-/_}"; e=${!ev:-}; x="$x ${e//\{READY\}/${rj}}"; fi
    for shots in ${SHOTS:-gentle dm}; do jobs+=("${cfg}_${shots}_c$cap|--cap $cap --shots $shots $x"); done
  done
done
run() {
  local name=${1%%|*} args=${1#*|}
  [ -f "$OUT/$name.json" ] && { echo "skip $name"; return; }
  local pl=""
  [ -n "${NOPRED:-}" ] || pl="--pred-log $OUT/predlog/$name"
  $PY scripts/rally_eval.py $common $args $pl --out "$OUT/$name.json" > "$OUT/$name.log" 2>&1
  echo "$(date +%T) $name: $(grep -o '"return_rate": [0-9.]*' "$OUT/$name.log" | head -1) $(grep -o '"return_rate_loose": [0-9.]*' "$OUT/$name.log" | head -1)"
}
export -f run
export OUT PY common NOPRED
printf '%s\n' "${jobs[@]}" | xargs -P ${PAR:-6} -I{} bash -c 'run "$@"' _ {}
