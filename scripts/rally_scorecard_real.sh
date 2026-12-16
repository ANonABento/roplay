#!/usr/bin/env bash
# The robot-realistic twin vs today's base (pp6-twinreal, 12-16): the frozen P2 base (scripts/rally_scorecard_base.sh)
# at the robot settings R1 (--acc 22, link limit 1.5, plan budget 45 ms; docs/ping_pong_mvp_plan.md returns step),
# caps 1.0 / 1.5, gentle + DM, 10 seeds x 30, with the 12-15 measurements switched in (roplay/rally/twin_real.py):
#   eye    --real-eye today: 76 ms camera -> observation, 17.8 % of pairs dropped (today_live: + 83 % of flights unseen)
#   view   --head fixed --head-yaw -0.21 --head-lens vendor: the head stereo's field of view at the setup's head pick
#   place  --place-err 0.028 2.2 --belief-err 0.012 1.0: where the setup leaves the robot, and its table fit's error
# Usage: MUJOCO_GL=egl PYTHONPATH=. bash scripts/rally_scorecard_real.sh [config ...]   (default: all, in this order)
#   -> out/ping_pong/scorecard/pp6_<config>/, each gated paired vs pp6_base (BASE)
set -u
export CAPS=${CAPS:-"1.0 1.5"}
R1="--acc 22 --link-limit 1.5"
EYE="--real-eye today"
VIEW="--head fixed --head-yaw -0.21 --head-lens vendor"
PLACE="--place-err 0.028 2.2 --belief-err 0.012 1.0"
declare -A CFG=(
  [base]="$R1 --plan-latency 0.045"
  [real45]="$R1 --plan-latency 0.045 $EYE $VIEW $PLACE"
  [real60]="$R1 --plan-latency 0.060 $EYE $VIEW $PLACE"
  [real90]="$R1 --plan-latency 0.090 $EYE $VIEW $PLACE"
  [fix_latency]="$R1 --plan-latency 0.045 $EYE --eye-latency 0.05 $VIEW $PLACE"
  [fix_drop]="$R1 --plan-latency 0.045 $EYE --frame-drop 0 $VIEW $PLACE"
  [fix_view]="$R1 --plan-latency 0.045 $EYE $PLACE"
  [fix_place]="$R1 --plan-latency 0.045 $EYE $VIEW"
  [eye_p90]="$R1 --plan-latency 0.045 --real-eye today_p90 $VIEW $PLACE"
  [live]="$R1 --plan-latency 0.045 --real-eye today_live $VIEW $PLACE"
)
ORDER="base real45 real60 real90 fix_latency fix_drop fix_view fix_place eye_p90 live"
for c in ${*:-$ORDER}; do
  [ -n "${CFG[$c]:-}" ] || { echo "unknown config $c"; exit 1; }
  echo "$(date +%T) === pp6_$c: ${CFG[$c]}"
  if [ "$c" = base ]; then
    BASE= bash scripts/rally_scorecard_base.sh pp6_base ${CFG[$c]}
  else
    BASE=out/ping_pong/scorecard/pp6_base bash scripts/rally_scorecard_base.sh pp6_$c ${CFG[$c]}
  fi
done
