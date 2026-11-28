#!/bin/bash
# On the Thor: start | stop | status the live voice loop in the background.
# Default I/O is the voice board's audio HAL straight from the Thor (no vendor agent, no bridge).
#   bash roplay/runtime/g2/voice/live.sh start               # loop --brain llm --persona rookie (starts the LLM)
#   bash roplay/runtime/g2/voice/live.sh start loop --brain echo
#   bash roplay/runtime/g2/voice/live.sh status [N]          # last N [voice] lines
#   bash roplay/runtime/g2/voice/live.sh stop
HERE=$(cd "$(dirname "$0")" && pwd); SRC=$(cd "$HERE/../../../.." && pwd)
source "$HERE/env.sh"
LOG=$ROPLAY_DATA/live.log PID=$ROPLAY_DATA/live.pid
# also any untracked copy (one started by hand): two loops would both hear and both answer
stop() { [ -f "$PID" ] && kill "$(cat "$PID")" 2>/dev/null; rm -f "$PID"
         pkill -f "roplay.runtime.g2.voice.run" 2>/dev/null; sleep 1; pkill -9 -f "roplay.runtime.g2.voice.run" 2>/dev/null; true; }
case "${1:-start}" in
  start)
    stop; sleep 1
    args=("${@:2}"); [ ${#args[@]} -eq 0 ] && args=(loop --brain llm --persona rookie --save-dir "$ROPLAY_DATA/turns")
    if [[ " ${args[*]} " == *" --brain llm "* ]]; then bash "$HERE/llm.sh" start || exit 1; fi
    cd "$SRC" || exit 1
    # setsid: own session, so a dropped ssh connection (SIGHUP to the group) cannot kill it
    setsid nohup python -u -m roplay.runtime.g2.voice.run "${args[@]}" > "$LOG" 2>&1 < /dev/null &
    echo $! > "$PID"
    echo "started pid $(cat "$PID"), log $LOG" ;;
  stop) stop ;;
  status)
    [ -f "$PID" ] && ps -p "$(cat "$PID")" -o pid,etime,rss,pcpu,cmd
    grep -E "\[voice\]|Traceback|Error" "$LOG" | tail -${2:-25} ;;
esac
