#!/bin/bash
# On the Thor: start | stop | status the Qwen3-TTS sidecar (tts_sidecar.py). It runs in its own venv
# (ROPLAY_TTS_ENV, built by bench/setup_qwentts.sh) and serves the voice loop's --tts qwen3fast over
# a unix socket; only if it is down (not running) does the loop load Kokoro and speak with it. Loading + warming takes ~15 s.
# NICE: the voice stack yields the CPU to motion on the shared cores (our processes all run on
# cpus 11-13 with gdk_service); voice needs ~5% of a core while talking, so it never waits long.
NICE=${ROPLAY_VOICE_NICE:-5}
HERE=$(cd "$(dirname "$0")" && pwd); SRC=$(cd "$HERE/../../../.." && pwd)
source "$HERE/env.sh"
ENV=${ROPLAY_TTS_ENV:-$ROPLAY_DATA/bench/env6}
SOCK=${ROPLAY_TTS_SOCK:-/tmp/roplay-tts.sock}
LOG=$ROPLAY_DATA/tts_sidecar.log PID=$ROPLAY_DATA/tts_sidecar.pid
# clone model size, chosen in the console's Setup (1.7b | 0.6b); a running sidecar of the other size restarts
SIZE=$(cat "$ROPLAY_DATA/tts_size" 2>/dev/null); [ "$SIZE" = 0.6b ] || SIZE=1.7b
LOADED=$ROPLAY_DATA/tts_sidecar.size
up() { [ -S "$SOCK" ] && [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; }
stop() { [ -f "$PID" ] && kill "$(cat "$PID")" 2>/dev/null; rm -f "$PID"
         pkill -f "python.* -m roplay\.runtime\.g2\.voice\.tts_sidecar" 2>/dev/null; rm -f "$SOCK"; true; }
case "${1:-start}" in
  start)
    up && [ "$(cat "$LOADED" 2>/dev/null || echo 1.7b)" = "$SIZE" ] && { echo "TTS sidecar already up ($SIZE, pid $(cat "$PID"))"; exit 0; }
    up && echo "TTS sidecar: switching to $SIZE"
    stop; sleep 1
    cd "$SRC" || exit 1
    rm -f "$LOG"  # the log rotates itself; crash output goes to tts_sidecar.out
    PYTHONPATH=$SRC ROPLAY_LOG_FILE=$LOG setsid nohup nice -n "$NICE" "$ENV/bin/python" -u -m roplay.runtime.g2.voice.tts_sidecar \
      > "${LOG%.log}.out" 2>&1 < /dev/null &
    echo $! > "$PID"
    for i in $(seq 1 120); do
      grep -q "\[tts\] ready" "$LOG" 2>/dev/null && { echo "$SIZE" > "$LOADED"; echo "TTS sidecar up ($SIZE, pid $(cat "$PID"))"; exit 0; }
      kill -0 "$(cat "$PID")" 2>/dev/null || break; sleep 1
    done
    echo "TTS sidecar did not come up; see $LOG"; tail -5 "$LOG" "${LOG%.log}.out"; exit 1 ;;
  stop) stop ;;
  status)
    up && echo "up ($(cat "$LOADED" 2>/dev/null || echo 1.7b), pid $(cat "$PID"))" || echo "down"
    grep "\[tts\]" "$LOG" 2>/dev/null | tail -${2:-10} ;;
esac
