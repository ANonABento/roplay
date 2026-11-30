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
# TRT=16: TensorRT 10.16.1 + CUDA 13.2 libs (CUDA network repo, ubuntu2404/sbsa) in $E/x16 with its own
# venv $E/venv16 -- needed for Qwen3.5/3.6/3.8 (TRT 10.13 crashes building their gated-delta-net plugin
# layers: Edge-LLM issue #192, fixed in 10.16.1). The system TensorRT is never touched.
# The server (and its engine build: ~88 GB peak for a dense 27B) runs in a memory-capped scope
# (EDGELLM_MEM_MAX, default 60G, no swap), so a build that runs out is killed alone, never the robot stack.
NICE=${ROPLAY_LLM_NICE:-5}
E=${EDGELLM_DIR:-/data/roplay/edgellm}
if [ "${TRT:-13}" = 16 ]; then V=$E/venv16 X=$E/x16/usr; LIB=$X/lib/aarch64-linux-gnu:$X/local/cuda-13.2/targets/sbsa-linux/lib
else V=$E/venv X=$E/x/usr; LIB=$X/lib/aarch64-linux-gnu:/usr/local/cuda/lib64; fi
PID=$E/serve.pid LOG=$E/serve.log PORT=${BAKEOFF_PORT:-18090}
stop() { [ -f "$PID" ] && kill "$(cat "$PID")" 2>/dev/null; rm -f "$PID"; sleep 3; }
health() { env -u LD_LIBRARY_PATH /usr/bin/curl -s "127.0.0.1:$PORT/v1/models"; }
case "${1:-status}" in
  start)
    m=$2; [ -d "$m" ] || m=$E/models/$2
    [ -d "$m" ] || { echo "no model $2"; exit 1; }
    SPEC=(); [ -n "$3" ] && SPEC=(--speculative-config "$3")
    stop
    # On Jetson cudaMemGetInfo counts page cache as used: after big downloads it said 8.8 GB free (of
    # ~80 GB available) and the TensorRT autotuner ran out. Drop our own big files from the page cache
    # first (fadvise, no sudo): 8.8 -> 70.8 GB.
    "$V/bin/python" - "$E/models" "$E/hf" "$E/cache" "$E/debs16" "${ROPLAY_DATA:-/data/roplay}/bakeoff_models" <<'PY'
import os, sys
for root in sys.argv[1:]:
    for d, _, fs in os.walk(root):
        for x in fs:
            p = os.path.join(d, x)
            try:
                if os.path.getsize(p) >= 50_000_000:
                    fd = os.open(p, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
            except OSError:
                pass
PY
    LD_LIBRARY_PATH=$LIB HF_HOME=$E/hf nohup systemd-run --user --scope -q -p MemoryMax="${EDGELLM_MEM_MAX:-60G}" \
      -p MemorySwapMax=0 nice -n "$NICE" "$V/bin/trtedge" serve "$m" --host 127.0.0.1 --port "$PORT" --cache-dir "$E/cache" \
      --served-model-name local --max-input-len 8192 --max-kv-cache-capacity 16384 \
      --enable-context-reuse --context-cache-max-records 1024 \
      --enable-auto-tool-choice --tool-call-parser "${EDGELLM_TOOL_PARSER:-auto}" \
      --reasoning-parser "${EDGELLM_REASONING_PARSER:-auto}" "${SPEC[@]}" > "$LOG" 2>&1 < /dev/null &
    echo $! > "$PID"
    for i in $(seq 1 ${EDGELLM_WAIT_S:-5400}); do
      health | grep -q local && {
        # warm-up: the first request after start is ~1 s slower (first-run setup), so it isn't a customer's
        # (greedy: a tree-drafting server -- draft_top_k > 1 -- refuses sampled requests)
        t=$(date +%s%N); env -u LD_LIBRARY_PATH /usr/bin/curl -s -m 60 "127.0.0.1:$PORT/v1/chat/completions" \
          -H 'Content-Type: application/json' -d '{"model":"local","max_tokens":8,"temperature":0,"reuse_context":false,
          "messages":[{"role":"user","content":"Say ready."}],"chat_template_kwargs":{"enable_thinking":false}}' >/dev/null
        echo "up on :$PORT: $(basename "$m")${3:+ + spec} (pid $(cat "$PID"), warm-up $(( ($(date +%s%N) - t) / 1000000 )) ms)"; exit 0; }
      kill -0 "$(cat "$PID")" 2>/dev/null || break; sleep 1; done
    echo "did not come up; see $LOG"; tail -30 "$LOG"; exit 1 ;;
  stop) stop; echo stopped ;;
  status) health; echo; [ -f "$PID" ] && ps -p "$(cat "$PID")" -o pid,etime,rss,cmd | cut -c1-200 ;;
esac
