#!/bin/bash
# On the Thor: start | stop | status the local LLM (llama.cpp server, OpenAI API on :18080).
# :8080 is taken by a robot service (joint-control metrics). Model: Qwen3-4B-Instruct-2507 Q4_K_M,
# all layers on the GPU, prompt cache reuse; first spoken clause ~100-140 ms, ~34 tok/s.
#   bash roplay/runtime/g2/voice/llm.sh start [model.gguf]
# Build once (CUDA 13 on Thor has no static cudart, hence the shared-runtime flags):
#   git clone --depth 1 https://github.com/ggml-org/llama.cpp $ROPLAY_DATA/llama.cpp && cd $_
#   CUDAFLAGS=--cudart=shared cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=110 \
#     -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared -DLLAMA_CURL=OFF && cmake --build build --target llama-server -j 3
# NICE: the voice stack yields the CPU to motion on the shared cores (our processes all run on
# cpus 11-13 with gdk_service); voice needs ~5% of a core while talking, so it never waits long.
NICE=${ROPLAY_VOICE_NICE:-5}
D=${ROPLAY_DATA:-/data/roplay}
PID=$D/llama_server.pid LOG=$D/llama_server.log PORT=${LLM_PORT:-18080}
MODEL=${2:-$(ls $D/hf/hub/models--unsloth--Qwen3-4B-Instruct-2507-GGUF/snapshots/*/Qwen3-4B-Instruct-2507-Q4_K_M.gguf 2>/dev/null | head -1)}
stop() { [ -f "$PID" ] && kill "$(cat "$PID")" 2>/dev/null; rm -f "$PID"; }
health() { env -u LD_LIBRARY_PATH /usr/bin/curl -s "127.0.0.1:$PORT/health"; }
case "${1:-start}" in
  start)
    health | grep -q ok && { echo "already up on :$PORT"; exit 0; }
    stop
    LD_LIBRARY_PATH=/usr/local/cuda/lib64 nohup nice -n "$NICE" "$D/llama.cpp/build/bin/llama-server" -m "$MODEL" \
      --host 127.0.0.1 --port "$PORT" -ngl 99 -c 4096 -np 1 --flash-attn on --cache-reuse 256 -t 2 \
      --alias local > "$LOG" 2>&1 < /dev/null &
    echo $! > "$PID"
    for i in $(seq 1 60); do health | grep -q ok && { echo "LLM up on :$PORT (pid $(cat "$PID"))"; exit 0; }; sleep 1; done
    echo "LLM did not come up; see $LOG"; exit 1 ;;
  stop) stop ;;
  status) health; echo; [ -f "$PID" ] && ps -p "$(cat "$PID")" -o pid,etime,rss,pcpu,cmd ;;
esac
