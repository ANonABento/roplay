#!/bin/bash
# On the Thor: start | stop | status the live voice loop in the background (and the mic bridge
# on the voice board). Extra args go to `run`, e.g.  live.sh start loop --brain echo
#   bash roplay/runtime/g2/voice/live.sh start               # loop --brain echo, turns saved
#   bash roplay/runtime/g2/voice/live.sh status              # [voice] lines so far
#   bash roplay/runtime/g2/voice/live.sh stop
HERE=$(cd "$(dirname "$0")" && pwd); SRC=$(cd "$HERE/../../../.." && pwd)
source "$HERE/env.sh"
LOG=$ROPLAY_DATA/live.log PID=$ROPLAY_DATA/live.pid BOARD=10.42.0.111:5555
stop() { [ -f "$PID" ] && kill "$(cat "$PID")" 2>/dev/null; rm -f "$PID"; }
case "${1:-start}" in
  start)
    stop; sleep 1
    adb connect $BOARD >/dev/null
    adb -s $BOARD shell mkdir -p /agibot/data/roplay
    adb -s $BOARD push "$HERE/wire.py" "$HERE/bridge_voiceboard.py" "$HERE/bridge_voiceboard.sh" /agibot/data/roplay/ >/dev/null
    args=("${@:2}"); [ ${#args[@]} -eq 0 ] && args=(loop --brain echo --save-dir "$ROPLAY_DATA/turns")
    cd "$SRC" || exit 1
    nohup python -u -m roplay.runtime.g2.voice.run "${args[@]}" > "$LOG" 2>&1 < /dev/null &
    echo $! > "$PID"
    adb -s $BOARD shell bash /agibot/data/roplay/bridge_voiceboard.sh start > /dev/null 2>&1 < /dev/null
    echo "started pid $(cat "$PID"), log $LOG" ;;
  stop) stop; adb -s $BOARD shell bash /agibot/data/roplay/bridge_voiceboard.sh stop ;;
  status)
    [ -f "$PID" ] && ps -p "$(cat "$PID")" -o pid,etime,cmd
    grep -E "\[voice\]|Traceback|Error" "$LOG" | tail -${2:-25}
    adb -s $BOARD shell bash /agibot/data/roplay/bridge_voiceboard.sh status | tail -2 ;;
esac
