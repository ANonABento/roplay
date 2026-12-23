#!/usr/bin/env bash
# The robot-realistic twin vs today's base (pp6-twinreal, 12-16): the frozen P2 base (scripts/rally_scorecard_base.sh)
# at the robot settings R1 (--acc 22, link limit 1.5, plan budget 45 ms; docs/ping_pong_mvp_plan.md returns step),
# caps 1.0 / 1.5, gentle + DM, 10 seeds x 30, with the 12-15 measurements switched in (roplay/rally/twin_real.py):
#   eye    --real-eye today: the 12-15 tracker, 76 ms camera -> observation, 17.8 % of pairs dropped (today_live: + 83 %
#          of flights unseen); --real-eye fixed --eye-noise real_1216: after pp6-sensing / pp6-compute, 54 ms, 16 % of
#          in-flight frames missed, 19 % of flights unseen, the real scatter (~2.5-3x the twin's)
#   view   --head fixed --head-yaw -0.21 --head-lens vendor: the head stereo's field of view at the setup's head pick
#   plan   --plan-latency: the Thor's plan time is unmeasured; rows 45 / 60 / 90 ms (the brief), 120 ms (pp6-compute's
#          3-core container + 2 widened cores, pool 2: plan p90 120 ms) and 300 ms (its 3 pinned cores as today: plan p90
#          300-430 ms, tracker p90 53-71 ms under planning -> eye 24 + ~61 = 85 ms)
#   place  --place-err 0.028 2.2: where the setup leaves the robot; --belief-err: its table fit's error (12-15 single
#          looks 0.012 1.0; pp6-sensing's fused 9-look fit 0.0065 0.6)
# Usage: MUJOCO_GL=egl PYTHONPATH=. bash scripts/rally_scorecard_real.sh [config ...]   (default: all, in this order)
#   -> out/ping_pong/scorecard/pp6_<config>/, each gated paired vs pp6_base (BASE)
set -u
export CAPS=${CAPS:-"1.0 1.5"}
R1="--acc 22 --link-limit 1.5"
VIEW="--head fixed --head-yaw -0.21 --head-lens vendor"
PLACE="--place-err 0.028 2.2 --belief-err 0.012 1.0"
FX="--real-eye fixed --eye-noise real_1216"
FPLACE="--place-err 0.028 2.2 --belief-err 0.0065 0.6"
declare -A CFG=(
  [base]="$R1 --plan-latency 0.045"
  [real45]="$R1 --plan-latency 0.045 --real-eye today $VIEW $PLACE"
  [live]="$R1 --plan-latency 0.045 --real-eye today_live $VIEW $PLACE"
  [fx45]="$R1 --plan-latency 0.045 $FX $VIEW $FPLACE"
  [fx60]="$R1 --plan-latency 0.060 $FX $VIEW $FPLACE"
  [fx90]="$R1 --plan-latency 0.090 $FX $VIEW $FPLACE"
  [fx120]="$R1 --plan-latency 0.120 $FX $VIEW $FPLACE"
  [fx200]="$R1 --plan-latency 0.200 $FX $VIEW $FPLACE"
  [fx300]="$R1 --plan-latency 0.300 $FX --eye-latency 0.085 $VIEW $FPLACE"
  [fx_latency]="$R1 --plan-latency 0.045 $FX --eye-latency 0.05 $VIEW $FPLACE"
  [fx_noise]="$R1 --plan-latency 0.045 --real-eye fixed $VIEW $FPLACE"
  [fx_drop]="$R1 --plan-latency 0.045 $FX --frame-drop 0 $VIEW $FPLACE"
  [fx_miss]="$R1 --plan-latency 0.045 $FX --flight-miss 0 $VIEW $FPLACE"
  [fx_view]="$R1 --plan-latency 0.045 $FX $FPLACE"
  [fx_place]="$R1 --plan-latency 0.045 $FX $VIEW"
)
ORDER="base real45 fx45 fx120 fx300 fx90 fx60 fx_miss fx_noise fx_view fx_drop fx_place fx_latency live"
for c in ${*:-$ORDER}; do
  [ -n "${CFG[$c]:-}" ] || { echo "unknown config $c"; exit 1; }
  echo "$(date +%T) === pp6_$c: ${CFG[$c]}"
  if [ "$c" = base ]; then
    BASE= bash scripts/rally_scorecard_base.sh pp6_base ${CFG[$c]}
  else
    BASE=out/ping_pong/scorecard/pp6_base bash scripts/rally_scorecard_base.sh pp6_$c ${CFG[$c]}
  fi
done
