#!/usr/bin/env bash
# Run 8 (twin only): grip A vs grip B vs B + sleeve / tube, run 7's protocol (3 seeds x 30, gentle feed + DeepMind shots,
# clean return rule, published contact, spin predictor + DM prior) at twin caps 1.0 / 1.5 / 2.0 rad/s (labelled twin
# parameters; the robot's profile stays 0.3), run 6/7's best natural config (stance, stand-back 0.764, kinetic chain, no
# IK prior at contact, 5 cm reach margin), each grip's own ready pose ($READY8/<grip>_c<cap>.json, rally_run8_ready.sh).
#   config: GRIP[+variant]
#     GRIP     A | B | B_hold | Bsleeve | Btube_hold (as rally_run8_ready.sh; the ready pose file's name)
#     variant  noslip       the welded paddle (--grip-load only)
#              pad          run 7's flat-pad contact instead of the V tips
#              mt<X>        --grip-mu-t X (m): the torsional-friction sweep
#              start        slip from the twin's first tick (run 7's protocol: the walk-up to the ready pose included);
#                           every other slip cell slips from the first ball ($SLIP_FROM, default serve)
# Every slip cell: --grip-slip --grip-contact vtip --grip-trace (offline friction thresholds: grip_threshold.py).
# Usage: MUJOCO_GL=egl PYTHONPATH=. bash scripts/rally_run8_matrix.sh OUT config ...
set -u
OUT=$1; shift
READY8=${READY8:-docs/research/ping_pong_run8_1208/ready}
PY=${PY:-$HOME/roplay_agents/.venv/bin/python}
mkdir -p "$OUT" "$OUT/lib" "$OUT/trace"
common="--mode lowcap --spread 0.15 --contact published --predictor spin --spin-prior dm --dm data/pingpong/rallies.json --diag --natural --seeds ${SEEDS:-2 7 11} --workers 3 --stance --standoff 0.764 --chain --reach-margin 0.05 --handle measured --grip-slip-from ${SLIP_FROM:-serve} ${ARGS:-}"
jobs=()
for cfg in "$@"; do
  g=${cfg%%+*}; var=""; [ "$g" != "$cfg" ] && var=${cfg#*+}
  case ${g%_hold} in
    A) x="--mount 0 0 0 --paddle-grip handle" ;;
    B) x="--mount 0 90 0 --paddle-grip in_hand" ;;
    Bsleeve) x="--mount 0 90 0 --paddle-grip sleeve" ;;
    Btube) x="--mount 0 90 0 --paddle-grip tube" ;;
    *) echo "unknown grip $cfg"; exit 1 ;;
  esac
  for cap in ${CAPS:-1.0 1.5 2.0}; do
    rj=${READY_ONE:-$READY8/${g}_c$cap.json}  # READY_ONE (12-13): one ready pose file for every cap (the P1/P2 bases)
    [ -f "$rj" ] || { echo "no ready $rj"; continue; }
    lib=$OUT/lib/${g}.json
    [ -f "$lib" ] || $PY -c "import json,sys; d=json.load(open(sys.argv[1])); json.dump({'q': d['q_lib']}, open(sys.argv[2],'w'))" "$rj" "$lib"
    y="$x --grip-load --ready $rj --lib-ready $lib"
    case $var in
      noslip) ;;
      pad) y="$y --grip-slip --grip-contact pad" ;;
      start) y="$y --grip-slip --grip-contact vtip --grip-slip-from start" ;;
      mt*) y="$y --grip-slip --grip-contact vtip --grip-mu-t ${var#mt}" ;;
      "") y="$y --grip-slip --grip-contact vtip" ;;
      *) echo "unknown variant $var"; exit 1 ;;
    esac
    for shots in ${SHOTS:-gentle dm}; do
      n="${cfg}_${shots}_c$cap"
      case $y in *grip-slip*) y2="$y --grip-trace $OUT/trace/$n" ;; *) y2="$y" ;; esac
      jobs+=("$n|--cap $cap --shots $shots $y2")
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
printf '%s\n' "${jobs[@]}" | xargs -P ${PAR:-5} -I{} bash -c 'run "$@"' _ {}
