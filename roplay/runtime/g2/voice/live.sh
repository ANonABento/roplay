#!/bin/bash
# On the Thor: start | stop | status the live voice loop in the background.
# Default I/O is the voice board's audio HAL straight from the Thor (no vendor agent, no bridge).
#   bash roplay/runtime/g2/voice/live.sh start               # loop --brain llm --persona rookie (starts the LLM)
#   bash roplay/runtime/g2/voice/live.sh start loop --brain echo
#   bash roplay/runtime/g2/voice/live.sh status [N]          # last N [voice] lines
#   bash roplay/runtime/g2/voice/live.sh stop
#   bash roplay/runtime/g2/voice/live.sh reuse loop ...         # a parked (warm) loop takes the session (exit 3: none)
#   bash roplay/runtime/g2/voice/live.sh end                    # END SESSION: let it park (warm), else stop it
# Warm hold (roplay/runtime/g2/voice/warm.py): after a session the loop stays up, muted, deaf and released
# from the robot, for ROPLAY_VOICE_WARM_S (600 s); `reuse` with the same settings skips the ~30 s model load.
# NICE: the voice stack yields the CPU to motion on the shared cores (our processes all run on
# cpus 11-13 with gdk_service); voice needs ~5% of a core while talking, so it never waits long.
NICE=${ROPLAY_VOICE_NICE:-5}
# ...but the arm's servo stream runs in this process too (demo 1's real arm, roplay.voice.table_live), and it
# must not wait behind voice: the process starts at MOTION_NICE, its motion thread keeps that, and every other
# thread (STT, TTS, brain, eyes) goes to NICE first thing (roplay.runtime.g2.servo_rt.boot: a thread may raise
# its nice, never lower it). ROPLAY_SERVO_RT=off: the whole process at NICE, as before 12-06.
MOTION_NICE=${ROPLAY_MOTION_NICE:-0}
[ "${ROPLAY_SERVO_RT:-auto}" = off ] && MOTION_NICE=$NICE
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
# what the loop needs running beside it (both start and reuse)
prestart() {
    # the local llama.cpp server only when the loop uses it (no --llm-url, or one on its port)
    if [[ " ${args[*]} " == *" --brain llm "* ]] && { [[ " ${args[*]} " != *" --llm-url "* ]] || [[ " ${args[*]} " == *":${LLM_PORT:-18080}/"* ]]; }; then
      bash "$HERE/llm.sh" start || return 1; fi
    if [[ " ${args[*]} " == *" --tts qwen3fast "* ]]; then bash "$HERE/tts_sidecar.sh" start || echo "sidecar down: Kokoro speaks"; fi
    # the mics live on the voice board: its front-end is not a boot service, so a power cycle leaves it
    # off (12-02: the loop said "ready" and heard nothing). Start it if it isn't running.
    if [[ " ${args[*]} " == *" --front board "* ]]; then bash "$HERE/front_board_ensure.sh" || echo "voice board front-end not started: the loop will hear nothing"; fi
    true; }
case "${1:-start}" in
  reuse)
    args=("${@:2}"); cd "$SRC" || exit 1
    python -m roplay.runtime.g2.voice.warm check -- "${args[@]}" || exit 3
    prestart || exit 1
    source "$HERE/session_log.sh"
    read -r SLOG SOUT < <(new_session_log "$LOG" 30) || exit 1
    python -m roplay.runtime.g2.voice.warm request --log "$SLOG" --out "$SOUT" -- "${args[@]}" || exit 3
    echo "reused the warm voice loop, log $SLOG" ;;
  end)
    # the loop ends its session itself on the gate's STOP (the console closes it first); a warm one parks
    cd "$SRC" || exit 1
    python -m roplay.runtime.g2.voice.warm wait --timeout "$STOP_S" --pid "$(cat "$PID" 2>/dev/null)" && exit 0
    echo "voice loop neither parked nor gone after ${STOP_S} s: stopping it"; stop ;;
  start)
    stop; sleep 1
    args=("${@:2}"); [ ${#args[@]} -eq 0 ] && args=(loop --brain llm --persona rookie --save-dir "$ROPLAY_DATA/turns")
    prestart || exit 1
    cd "$SRC" || exit 1
    # setsid: own session, so a dropped ssh connection (SIGHUP to the group) cannot kill it
    # one log per session, kept (session_log.sh): $ROPLAY_DATA/logs/live_<start>.log (rotates itself,
    # 20 MB x 4) and live_<start>.out (stdout/stderr: crash tracebacks); live.log / live.out link to
    # the current session's, live.log.prev to the one before; the newest 30 sessions are kept
    source "$HERE/session_log.sh"
    read -r SLOG SOUT < <(new_session_log "$LOG" 30) || exit 1
    # GPU offscreen rendering for the twin (roplay/runtime/g2/gpu_shim, 12-08): preload the shim when it's built and
    # not turned off (ROPLAY_GPU_SHIM=0). roplay.sim.gl still probes and falls back to the CPU if the GPU doesn't render.
    SHIM=${ROPLAY_DATA:-/data/roplay}/lib/socshim.so; PRELOAD=${LD_PRELOAD-}
    if [ "${ROPLAY_GPU_SHIM:-1}" != "0" ] && [ -f "$SHIM" ]; then PRELOAD="$SHIM${PRELOAD:+:$PRELOAD}"; fi
    LD_PRELOAD=$PRELOAD ROPLAY_REPLY_WAV=${ROPLAY_REPLY_WAV-$ROPLAY_DATA/replies} ROPLAY_LOG_FILE=$SLOG ROPLAY_VOICE_NICE=$NICE setsid nohup nice -n "$MOTION_NICE" python -u -m roplay.runtime.g2.voice.run "${args[@]}" > "$SOUT" 2>&1 < /dev/null &
    echo $! > "$PID"
    echo "started pid $(cat "$PID"), log $SLOG" ;;
  stop) stop ;;
  status)
    [ -f "$PID" ] && ps -p "$(cat "$PID")" -o pid,etime,rss,pcpu,cmd
    (cd "$SRC" && python -m roplay.runtime.g2.voice.warm status)
    grep -hE "\[voice\]|Traceback|Error" "$LOG" "${LOG%.log}.out" 2>/dev/null | tail -${2:-25} ;;
esac
