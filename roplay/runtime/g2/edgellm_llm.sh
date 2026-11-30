#!/bin/bash
# On the Thor: serve one decider candidate with TensorRT Edge-LLM (NVFP4 + speculative decoding),
# OpenAI API on 127.0.0.1:18090 -- the same port as bakeoff_llm.sh, so scripts/bakeoff.py runs unchanged.
#   bash edgellm_llm.sh start <model dir> ['<speculative json>'] | stop | status
#   e.g. start Qwen3.8-27B-NVFP4 '{"method":"eagle3","model":"/data/roplay/edgellm/models/Qwen3.8-27B-EAGLE4"}'
# The first start of a model builds its TensorRT engines (cached in $E/cache; can take a long time).
# Setup (no sudo; done 2026-11-29): uv venv in $E/venv with tensorrt-edgellm[runtime]==0.12.0; the
# Thor image has no TensorRT Python bindings / ONNX parser, so the JetPack 7.1 (r38.4) debs
# python3-libnvinfer, libnvonnxparsers10, libnvinfer-{plugin,vc-plugin,lean,dispatch}10 10.13.3.9
# from repo.download.nvidia.com/jetson/common are unpacked (dpkg -x) into $E/x and put on LD_LIBRARY_PATH.
NICE=${ROPLAY_LLM_NICE:-5}
E=${EDGELLM_DIR:-/data/roplay/edgellm}
PID=$E/serve.pid LOG=$E/serve.log PORT=${BAKEOFF_PORT:-18090}
stop() { [ -f "$PID" ] && kill "$(cat "$PID")" 2>/dev/null; rm -f "$PID"; sleep 3; }
health() { env -u LD_LIBRARY_PATH /usr/bin/curl -s "127.0.0.1:$PORT/v1/models"; }
case "${1:-status}" in
  start)
    m=$2; [ -d "$m" ] || m=$E/models/$2
    [ -d "$m" ] || { echo "no model $2"; exit 1; }
    SPEC=(); [ -n "$3" ] && SPEC=(--speculative-config "$3")
    stop
    LD_LIBRARY_PATH=$E/x/usr/lib/aarch64-linux-gnu:/usr/local/cuda/lib64 HF_HOME=$E/hf nohup nice -n "$NICE" \
      "$E/venv/bin/trtedge" serve "$m" --host 127.0.0.1 --port "$PORT" --cache-dir "$E/cache" \
      --served-model-name local --max-input-len 8192 --max-kv-cache-capacity 16384 \
      --enable-auto-tool-choice --tool-call-parser "${EDGELLM_TOOL_PARSER:-auto}" \
      --reasoning-parser "${EDGELLM_REASONING_PARSER:-auto}" "${SPEC[@]}" > "$LOG" 2>&1 < /dev/null &
    echo $! > "$PID"
    for i in $(seq 1 ${EDGELLM_WAIT_S:-5400}); do
      health | grep -q local && { echo "up on :$PORT: $(basename "$m")${3:+ + spec} (pid $(cat "$PID"))"; exit 0; }
      kill -0 "$(cat "$PID")" 2>/dev/null || break; sleep 1; done
    echo "did not come up; see $LOG"; tail -30 "$LOG"; exit 1 ;;
  stop) stop; echo stopped ;;
  status) health; echo; [ -f "$PID" ] && ps -p "$(cat "$PID")" -o pid,etime,rss,cmd | cut -c1-200 ;;
esac
