#!/bin/bash
# On the Thor: make sure the voice board's audio front-end (front_board.py: mics, beam, echo, VAD) is
# running; start it over adb if not. live.sh calls this before a --front board loop. Idempotent.
#   bash roplay/runtime/g2/voice/front_board_ensure.sh
# The board's code is its own copy (/agibot/data/roplay/src, see front_board.sh); this only starts it.
BOARD=${ROPLAY_VOICE_BOARD:-10.42.0.111:5555}
DIR=/agibot/data/roplay
adb connect "$BOARD" >/dev/null 2>&1
a() { timeout 15 adb -s "$BOARD" shell "$@"; }
running() { a "cd $DIR && [ -f front.pid ] && kill -0 \$(cat front.pid) 2>/dev/null && grep -q front_board /proc/\$(cat front.pid)/cmdline && echo yes" 2>/dev/null | grep -q yes; }
if running; then echo "voice board front-end running"; exit 0; fi
echo "voice board front-end not running: starting it"
a "bash $DIR/src/roplay/runtime/g2/voice/front_board.sh start" >/dev/null 2>&1
for _ in 1 2 3 4 5; do running && { echo "voice board front-end started"; exit 0; }; sleep 1; done
echo "voice board front-end failed to start; last lines:"; a "tail -n 5 $DIR/front.out" 2>/dev/null
exit 1
