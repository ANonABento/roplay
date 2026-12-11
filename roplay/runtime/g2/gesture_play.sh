#!/bin/bash
# The console's robot skill player ($ROPLAY_SKILL_CMD, roplay/runtime/g2/console/bench.py): plays a rehearsed gesture
# on the robot (roplay/runtime/g2/gesture_player.py). Runs ON the Thor, from the checkout it sits in, with the vendor GDK
# (~/app/env.sh) and the console + voice venv ($ROPLAY_DATA/venv: MuJoCo since 12-04, agibot_gdk from the system).
#   ROPLAY_SKILL_CMD="bash ~/roplay_git/roplay/runtime/g2/gesture_play.sh"     (set when the console starts)
#   bash gesture_play.sh <manifest.yaml> <skill name> <rehearsal record.json>  (what the console runs; RESULT {json} last)
# The console sets ROPLAY_OPERATOR_ONLY=1 for it when its speed setting is "operator" (RealG2 then prints the loud line).
SRC=$(cd "$(dirname "$0")/../../.." && pwd)
export ROPLAY_DATA=${ROPLAY_DATA:-/data/roplay}
source ~/app/env.sh ~/app >/dev/null 2>&1
cd "$SRC" || { echo "RESULT {\"ok\": false, \"why\": \"no checkout at $SRC\", \"fatal\": false}"; exit 1; }
exec "${ROPLAY_PLAYER_PYTHON:-$ROPLAY_DATA/venv/bin/python}" -u -m roplay.runtime.g2.gesture_player "$@"
