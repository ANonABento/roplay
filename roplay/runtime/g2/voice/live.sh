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
# also any untracked copy (one started by hand): two loops would both hear and both answer.
# SIGTERM ends the session cleanly (roplay.voice.system_state: reply cut, arm home, session log, exit;
# the loop gives itself 20 s); SIGKILL only after STOP_S. Until 12-04 it was SIGKILL after 1 s, before
# the session log was written.
STOP_S=${ROPLAY_VOICE_STOP_S:-25}
RUNPAT="python.* -m roplay\.runtime\.g2\.voice\.run"
stop() { [ -f "$PID" ] && kill "$(cat "$PID")" 2>/dev/null; rm -f "$PID"
         pkill -f "$RUNPAT" 2>/dev/null
         for _ in $(seq $((STOP_S * 5))); do pgrep -f "$RUNPAT" >/dev/null || break; sleep 0.2; done
         pgrep -f "$RUNPAT" >/dev/null && { echo "voice loop still running after ${STOP_S} s: SIGKILL"; pkill -9 -f "$RUNPAT"; }
         true; }
case "${1:-start}" in
  start)
    stop; sleep 1
    args=("${@:2}"); [ ${#args[@]} -eq 0 ] && args=(loop --brain llm --persona rookie --save-dir "$ROPLAY_DATA/turns")
    # the local llama.cpp server only when the loop uses it (no --llm-url, or one on its port)
    if [[ " ${args[*]} " == *" --brain llm "* ]] && { [[ " ${args[*]} " != *" --llm-url "* ]] || [[ " ${args[*]} " == *":${LLM_PORT:-18080}/"* ]]; }; then
      bash "$HERE/llm.sh" start || exit 1; fi
    if [[ " ${args[*]} " == *" --tts qwen3fast "* ]]; then bash "$HERE/tts_sidecar.sh" start || echo "sidecar down: Kokoro speaks"; fi
    # the mics live on the voice board: its front-end is not a boot service, so a power cycle leaves it
    # off (12-02: the loop said "ready" and heard nothing). Start it if it isn't running.
    if [[ " ${args[*]} " == *" --front board "* ]]; then bash "$HERE/front_board_ensure.sh" || echo "voice board front-end not started: the loop will hear nothing"; fi
    cd "$SRC" || exit 1
    # setsid: own session, so a dropped ssh connection (SIGHUP to the group) cannot kill it
    # the log rotates itself (20 MB x 4); stdout/stderr (crash tracebacks) go to live.out
    # keep the last 20 runs' logs to look back at ($ROPLAY_DATA/logs/live_<last write>.log; 11-30 a
    # restart rotated away a whole session's turns when only one .prev was kept)
    if [ -f "$LOG" ]; then
      mkdir -p "$(dirname "$LOG")/logs"
      mv -f "$LOG" "$(dirname "$LOG")/logs/live_$(date -r "$LOG" +%Y%m%d_%H%M%S).log"
      ln -sfn "$(ls -1t "$(dirname "$LOG")"/logs/live_*.log | head -1)" "$LOG.prev"
      ls -1t "$(dirname "$LOG")"/logs/live_*.log | tail -n +21 | xargs -r rm -f
    fi
    ROPLAY_REPLY_WAV=${ROPLAY_REPLY_WAV-$ROPLAY_DATA/replies} ROPLAY_LOG_FILE=$LOG setsid nohup nice -n "$NICE" python -u -m roplay.runtime.g2.voice.run "${args[@]}" > "${LOG%.log}.out" 2>&1 < /dev/null &
    echo $! > "$PID"
    echo "started pid $(cat "$PID"), log $LOG" ;;
  stop) stop ;;
  status)
    [ -f "$PID" ] && ps -p "$(cat "$PID")" -o pid,etime,rss,pcpu,cmd
    grep -hE "\[voice\]|Traceback|Error" "$LOG" "${LOG%.log}.out" 2>/dev/null | tail -${2:-25} ;;
esac
