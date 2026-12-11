#!/bin/bash
# On the Thor: serve one bake-off candidate (llama.cpp, OpenAI API on 127.0.0.1:18090; voice keeps :18080).
#   bash bakeoff_llm.sh start <model.gguf> [draft.gguf] | stop | status | loopwarn
# A draft model turns on speculative decoding (the small model guesses, the big one checks).
# From the Mac: ssh -N -L 18090:127.0.0.1:18090 agi@10.42.1.101, then
#   scripts/bakeoff.py --url http://127.0.0.1:18090/v1/chat/completions --model local --extra '{}'
# Thinking is off at the server (--reasoning-budget 0) so every model answers the same way.
# loopwarn: the robot's control-loop warning counters (:8080 metrics); read before and after a run
# to see whether the LLM on the GPU disturbs motion.
# BAKEOFF_PORT=18091: a second port with its own pid/log files (bakeoff_llm-18091.*), so a candidate
# never stops what serves :18090. LLAMA_DIR: another llama.cpp build (e.g. a newer one for a new
# architecture, built in its own dir); LLAMA_ARGS: extra llama-server options.
NICE=${ROPLAY_LLM_NICE:-5}
D=${ROPLAY_DATA:-/data/roplay}
M=$D/bakeoff_models
PORT=${BAKEOFF_PORT:-18090}; SFX=; [ "$PORT" = 18090 ] || SFX=-$PORT
PID=$D/bakeoff_llm$SFX.pid LOG=$D/bakeoff_llm$SFX.log LLAMA=${LLAMA_DIR:-$D/llama.cpp}
stop() { [ -f "$PID" ] && kill "$(cat "$PID")" 2>/dev/null; rm -f "$PID"; sleep 2; }
health() { env -u LD_LIBRARY_PATH /usr/bin/curl -s "127.0.0.1:$PORT/health"; }
case "${1:-status}" in
  start)
    f=$2; [ -f "$f" ] || f=$M/$2
    [ -f "$f" ] || { echo "no model $2"; exit 1; }
    SPEC=()
    if [ -n "$3" ]; then d=$3; [ -f "$d" ] || d=$M/$3; [ -f "$d" ] || { echo "no draft $3"; exit 1; }
      SPEC=(-md "$d" -ngld 99 --spec-draft-n-max 8); fi
    stop
    LD_LIBRARY_PATH=/usr/local/cuda/lib64 nohup nice -n "$NICE" "$LLAMA/build/bin/llama-server" -m "$f" \
      --host 127.0.0.1 --port "$PORT" -ngl 99 -c 16384 -np 1 --flash-attn on --cache-reuse 256 -t 2 \
      --jinja --reasoning-budget 0 --alias local "${SPEC[@]}" ${LLAMA_ARGS:-} > "$LOG" 2>&1 < /dev/null &
    echo $! > "$PID"
    for i in $(seq 1 300); do health | grep -q ok && { echo "up on :$PORT: $(basename "$f")${3:+ + draft $3} (pid $(cat "$PID"))"; exit 0; }; sleep 1; done
    echo "did not come up; see $LOG"; tail -20 "$LOG"; exit 1 ;;
  stop) stop; echo stopped ;;
  status) health; echo; [ -f "$PID" ] && ps -p "$(cat "$PID")" -o pid,etime,rss,cmd | cut -c1-200 ;;
  loopwarn) env -u LD_LIBRARY_PATH /usr/bin/curl -s 127.0.0.1:8080 2>/dev/null | grep -E "^(loop_interval_warn_count|joint_cmd_latency_warn_count|miss_joint_cmd_count) " ;;
esac
