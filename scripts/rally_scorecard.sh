#!/usr/bin/env bash
# Ping pong scorecard (docs/ping_pong_mvp_plan.md P0): ONE frozen protocol every change is compared against.
#   run 8's pick (grip B in the V-matched TPU sleeve, its own ready pose per cap), run 7's protocol (gentle feed +
#   DeepMind shots, clean return rule, published contact, spin predictor + DM prior, natural stance, stand-back
#   0.764, kinetic chain, 5 cm reach margin, measured handle, V-tip slip from the first ball),
#   10 seeds x 16 rallies, twin caps 1.0 / 1.5 / 2.0 rad/s (twin parameters; the robot profile is untouched).
# Merge rule: no cell drops by more than one binomial SE (~2.3 points at 50 % over 10 seeds); the mean does not drop.
# Usage: MUJOCO_GL=egl PYTHONPATH=. bash scripts/rally_scorecard.sh LABEL [extra rally_eval args...]
#   -> out/ping_pong/scorecard/LABEL/*.json, summary in out/ping_pong/scorecard/LABEL/scorecard.md
set -eu
LABEL=$1; shift
OUT=out/ping_pong/scorecard/$LABEL
export SEEDS=${SEEDS:-"2 7 11 13 17 19 23 29 31 37"}
export CAPS=${CAPS:-"1.0 1.5 2.0"}
export PAR=${PAR:-2}
export ARGS="--workers ${WORKERS:-7} $*"
bash scripts/rally_run8_matrix.sh "$OUT" Bsleeve
${PY:-$HOME/roplay_agents/.venv/bin/python} scripts/analysis/rally_scorecard.py "$OUT" ${BASE:+--base "$BASE"} | tee "$OUT/scorecard.md"
