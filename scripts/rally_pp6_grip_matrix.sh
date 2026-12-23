#!/usr/bin/env bash
# pp6 (12-16, twin only): the grip holds calibrated to robot 1 (roplay.rally.grip_cal) on the robot settings -- the
# scorecard's protocol (rally_run8_matrix.sh: gentle + DeepMind shots, natural stance, chain, 5 cm reach margin,
# measured handle, slip from the first ball) + --acc 22 --link-limit 1.5, twin caps 1.0 / 1.5, paired seeds.
# Every grip B cell waits in the same ready pose (run 8's Bsleeve_c<cap>.json; ready_follows_mount adapts it), so the
# cells differ only in the hold.
#   config:
#     Bsleeve_twin     run 8's twin sleeve (pocket stop, V tips): the scorecard's model
#     Bsleeve_weld     the paddle welded (no slip; the ceiling)
#     Bsleeve_now      the 12-15 sleeve as it behaved (friction on the pinch axis, passive tip hinges), force 0.85
#     Bsleeve_now_f1   ... force 1.0
#     Bsleeve_crept    ... the crept squeeze (~8 N: the fingers reached their target after ~1 h)
#     Bbare / Bbare_f1           the bare handle on the V tips, force 0.85 / 1.0
#     Bflatcaps / Bflatcaps_f1   Route A: flat TPU fingertip caps on the robot, bare handle
#     Blipcaps / Blipcaps_f1     Route A+: PETG fingertip caps with lips on the handle's edges, bare handle
#     Block            Route B: the PETG clamshell sleeve with deep fingertip slots, force 0.85
#     X<sign>bare / X<sign>weld  the user's crosswise grip (mount <sign>90 90 0, paddle out $XOUT), bare V tips /
#                      welded; its own ready pose $XREADY/X<sign>_c<cap>.json (rally_pp6_cross_ready.sh)
# Usage: MUJOCO_GL=egl PYTHONPATH=. bash scripts/rally_pp6_grip_matrix.sh OUT config ...
set -u
OUT=$1; shift
READY8=${READY8:-docs/research/ping_pong_run8_1208/ready}
XREADY=${XREADY:-$OUT/ready}
XOUT=${XOUT:-0.14}
PY=${PY:-.venv/bin/python}
mkdir -p "$OUT" "$OUT/lib"
common="--mode lowcap --spread 0.15 --contact published --predictor spin --spin-prior dm --dm data/pingpong/rallies.json --diag --natural --seeds ${SEEDS:-2 7 11 13 17 19} --workers ${WORKERS:-3} --stance --standoff 0.764 --chain --reach-margin 0.05 --handle measured --grip-slip-from serve --acc 22 --link-limit 1.5 --grip-load ${ARGS:-}"
jobs=()
for cfg in "$@"; do
  hold() { echo "--grip-slip --grip-hold $1 ${2:+--grip-force $2}"; }
  ready=Bsleeve
  case $cfg in
    Bsleeve_twin) x="--mount 0 90 0 --paddle-grip sleeve --grip-slip --grip-contact vtip" ;;
    Bsleeve_weld) x="--mount 0 90 0 --paddle-grip sleeve" ;;
    Bsleeve_now) x="--mount 0 90 0 --paddle-grip sleeve $(hold sleeve_now)" ;;
    Bsleeve_now_f1) x="--mount 0 90 0 --paddle-grip sleeve $(hold sleeve_now 1.0)" ;;
    Bsleeve_crept) x="--mount 0 90 0 --paddle-grip sleeve $(hold sleeve_now) --grip-squeeze 8.0" ;;
    Bbare) x="--mount 0 90 0 --paddle-grip in_hand $(hold bare)" ;;
    Bbare_f1) x="--mount 0 90 0 --paddle-grip in_hand $(hold bare 1.0)" ;;
    Bflatcaps) x="--mount 0 90 0 --paddle-grip in_hand $(hold flatcaps)" ;;
    Bflatcaps_f1) x="--mount 0 90 0 --paddle-grip in_hand $(hold flatcaps 1.0)" ;;
    Blipcaps) x="--mount 0 90 0 --paddle-grip in_hand $(hold lipcaps)" ;;
    Blipcaps_f1) x="--mount 0 90 0 --paddle-grip in_hand $(hold lipcaps 1.0)" ;;
    Block) x="--mount 0 90 0 --paddle-grip sleeve $(hold lock)" ;;
    X*bare|X*weld)
      s=${cfg:1:1}; [ "$s" = m ] && t=-90 || t=90; ready=X$s
      x="--mount $t 90 0 --paddle-grip in_hand --paddle-out $XOUT"
      case $cfg in *bare) x="$x $(hold bare)" ;; esac ;;
    *) echo "unknown $cfg"; exit 1 ;;
  esac
  for cap in ${CAPS:-1.0 1.5}; do
    case $ready in Bsleeve) rj=$READY8/Bsleeve_c$cap.json ;; *) rj=$XREADY/${ready}_c$cap.json ;; esac
    [ -f "$rj" ] || { echo "no ready $rj"; continue; }
    lib=$OUT/lib/${ready}_c$cap.json
    [ -f "$lib" ] || $PY -c "import json,sys; d=json.load(open(sys.argv[1])); json.dump({'q': d['q_lib']}, open(sys.argv[2],'w'))" "$rj" "$lib"
    for shots in ${SHOTS:-gentle dm}; do
      jobs+=("${cfg}_${shots}_c$cap|--cap $cap --shots $shots $x --ready $rj --lib-ready $lib")
    done
  done
done
run() {
  local name=${1%%|*} args=${1#*|}
  [ -f "$OUT/$name.json" ] && { echo "skip $name"; return; }
  local t0=$(date +%s)
  $PY scripts/rally_eval.py $common $args --out "$OUT/$name.json" > "$OUT/$name.log" 2>&1
  echo "$(date +%T) $name ($(( $(date +%s) - t0 )) s): $(grep -o '"return_rate": [0-9.]*' "$OUT/$name.log" | head -1)"
}
export -f run
export OUT PY common
printf '%s\n' "${jobs[@]}" | xargs -P ${PAR:-4} -I{} bash -c 'run "$@"' _ {}
