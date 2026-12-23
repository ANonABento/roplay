#!/usr/bin/env bash
# The P2 twin base, frozen (12-13): H3 = H2 (real-lag arm "fast", vendor accel 17.4, RealG2-style 85 ms lead, the
# lag-compensated table watch "window") + N (partial late re-aims 0.6 / 0.35), grip B in the TPU sleeve (the profile's
# paddle since 12-13), one ready pose for every cap (run 8's cap-1.5 pick), caps 1.5 / 2.0 / 3.0 / 3.6, 10 seeds x 30.
# Every step compares against a run of this on the same seeds (paired gate, docs/ping_pong_mvp_plan.md P2).
# Usage: MUJOCO_GL=egl PYTHONPATH=. bash scripts/rally_scorecard_base.sh LABEL [extra rally_eval args...]
#   e.g. a candidate: BASE=out/ping_pong/scorecard/s1_base_H3 bash scripts/rally_scorecard_base.sh s1_head --head-track lead
set -eu
export READY_ONE=${READY_ONE:-docs/research/ping_pong_run8_1208/ready/Bsleeve_c1.5.json}
export CAPS=${CAPS:-"1.5 2.0 3.0 3.6"}
LABEL=$1; shift
exec bash scripts/rally_scorecard.sh "$LABEL" --acc 17.4 --arm-response fast --lag-comp lead --table-watch window \
  --correct-partial 0.6 0.35 "$@"
