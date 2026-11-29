#!/bin/bash
# On the Thor: start | stop | status the live voice loop in the background.
# Default I/O is the voice board's audio HAL straight from the Thor (no vendor agent, no bridge).
#   bash roplay/runtime/g2/voice/live.sh start               # loop --brain llm --persona rookie (starts the LLM)
#   bash roplay/runtime/g2/voice/live.sh start loop --brain echo
#   bash roplay/runtime/g2/voice/live.sh status [N]          # last N [voice] lines
#   bash roplay/runtime/g2/voice/live.sh stop
# NICE: the voice stack yields the CPU to motion on the shared cores (our processes all run on
# cpus 11-13 with gdk_service); voice needs ~5% of a core while talking, so it never waits long.
NICE=${ROPLAY_VOICE_NICE:-5}
HERE=$(cd "$(dirname "$0")" && pwd); SRC=$(cd "$HERE/../../../.." && pwd)
source "$HERE/env.sh"
LOG=$ROPLAY_DATA/live.log PID=$ROPLAY_DATA/live.pid
# also any untracked copy (one started by hand): two loops would both hear and both answer
stop() { [ -f "$PID" ] && kill "$(cat "$PID")" 2>/dev/null; rm -f "$PID"
         pkill -f "python.* -m roplay\.runtime\.g2\.voice\.run" 2>/dev/null; sleep 1; pkill -9 -f "python.* -m roplay\.runtime\.g2\.voice\.run" 2>/dev/null; true; }
case "${1:-start}" in
  start)
    stop; sleep 1
    args=("${@:2}"); [ ${#args[@]} -eq 0 ] && args=(loop --brain llm --persona rookie --save-dir "$ROPLAY_DATA/turns")
    if [[ " ${args[*]} " == *" --brain llm "* ]]; then bash "$HERE/llm.sh" start || exit 1; fi
    if [[ " ${args[*]} " == *" --tts qwen3fast "* ]]; then bash "$HERE/tts_sidecar.sh" start || echo "sidecar down: Kokoro speaks"; fi
    cd "$SRC" || exit 1
    # setsid: own session, so a dropped ssh connection (SIGHUP to the group) cannot kill it
    # the log rotates itself (20 MB x 4); stdout/stderr (crash tracebacks) go to live.out
    [ -f "$LOG" ] && mv -f "$LOG" "$LOG.prev"  # keep the last run's log to look back at
    ROPLAY_LOG_FILE=$LOG setsid nohup nice -n "$NICE" python -u -m roplay.runtime.g2.voice.run "${args[@]}" > "${LOG%.log}.out" 2>&1 < /dev/null &
    echo $! > "$PID"
    echo "started pid $(cat "$PID"), log $LOG" ;;
  stop) stop ;;
  status)
    [ -f "$PID" ] && ps -p "$(cat "$PID")" -o pid,etime,rss,pcpu,cmd
    grep -hE "\[voice\]|Traceback|Error" "$LOG" "${LOG%.log}.out" 2>/dev/null | tail -${2:-25} ;;
esac
