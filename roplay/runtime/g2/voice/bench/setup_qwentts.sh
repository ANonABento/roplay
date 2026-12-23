#!/usr/bin/env bash
# Fast Qwen3-TTS on the Thor: faster-qwen3-tts + qwentts.cpp (GGML) compiled for sm_110, 8/4-bit GGUF.
# Run on the Thor. Builds an overlay venv next to the live one; the live voice loop is untouched.
#
#   bash setup_qwentts.sh            # env + native build (~75 min, mostly CUDA kernels) + weights
#   bash setup_qwentts.sh weights    # only fetch the GGUF weights (slow on the robot's link: see below)
#
# Why each step (2026-11-28, see docs/voice_models.md):
#  * the prebuilt qwentts-cpp wheels carry kernels for sm_75/80/86/90/121 -- not the Thor's sm_110
#    ("CUDA kernel flash_attn_ext_f16 has no device code compatible with CUDA arch 750")
#  * the Thor's CUDA 13 has no static cudart: --cudart=shared, as for our llama.cpp build
#  * the binding checks the native git revision, so the source must keep its .git
#  * faster-qwen3-tts 0.5.4 needs transformers 5.15.x (5.24 breaks the codec: "property 'upsample'
#    ... has no setter"), tokenizers <=0.23.0 and huggingface-hub <2
set -euo pipefail
B=${ROPLAY_BENCH:-/data/roplay/bench}
LIVE=/data/roplay/venv
QREV=6fae92914045cd83364d2845ceaa0f7969727319   # qwentts.cpp revision qwentts-cpp-python 0.5.0 pins
GGUF_REPO=Serveurperso/Qwen3-TTS-GGUF
GGUF=(qwen-talker-1.7b-voicedesign-Q8_0.gguf qwen-talker-1.7b-voicedesign-Q4_K_M.gguf
      qwen-talker-0.6b-customvoice-Q8_0.gguf qwen-tokenizer-12hz-Q8_0.gguf qwen-tokenizer-12hz-Q4_K_M.gguf)
mkdir -p "$B" && cd "$B"

weights() {
  # ~5 GB. The robot's own link is ~2 MB/s; downloading on a laptop and rsyncing to $B/gguf is ~15x faster.
  mkdir -p gguf
  for f in "${GGUF[@]}"; do
    [ -s "gguf/$f" ] || curl -fL -o "gguf/$f" "https://huggingface.co/$GGUF_REPO/resolve/main/$f"
  done
}

env_overlay() {
  # env6 = transformers 5.15 + faster-qwen3-tts on top of the live venv's torch (cu130, aarch64)
  [ -d env6 ] || uv venv -q --python "$LIVE/bin/python" env6
  echo "$LIVE/lib/python3.12/site-packages" > env6/lib/python3.12/site-packages/_live.pth
  VIRTUAL_ENV=$B/env6 uv pip install -q --no-deps faster-qwen3-tts==0.5.4 qwen-tts-hf qwentts-cpp-python==0.5.0 \
    "transformers==5.15.1" "tokenizers==0.22.2" "huggingface-hub>=1.5,<2"
}

native() {
  [ -d qwentts-cpp-python ] || git clone -q --depth 1 --branch v0.5.0 https://github.com/andimarafioti/qwentts-cpp-python
  cd qwentts-cpp-python
  [ -d third_party/qwentts.cpp/.git ] || { rm -rf third_party/qwentts.cpp
    git clone -q https://github.com/ServeurpersoCom/qwentts.cpp third_party/qwentts.cpp; }
  git -C third_party/qwentts.cpp checkout -q "$QREV"
  git -C third_party/qwentts.cpp submodule update -q --init --recursive
  "$LIVE/bin/python" scripts/build_native.py --source third_party/qwentts.cpp --backend cuda --clean \
    --cmake-arg=-DCMAKE_CUDA_ARCHITECTURES=110 \
    --cmake-arg=-DCMAKE_CUDA_FLAGS=--cudart=shared --cmake-arg=-DCMAKE_CUDA_RUNTIME_LIBRARY=Shared \
    --jobs "$(nproc)"
  cp src/qwentts_cpp/lib/*.so* "$B/env6/lib/python3.12/site-packages/qwentts_cpp/lib/"
  strings "$B/env6/lib/python3.12/site-packages/qwentts_cpp/lib/libqwen.so" | grep -m1 "${QREV:0:7}" \
    || { echo "libqwen.so has no revision stamp: the binding will refuse it"; exit 1; }
  cd "$B"
}

case "${1:-all}" in
  weights) weights ;;
  all) env_overlay; native; weights
       echo "ready: source $B/env6/bin/activate; python tts_bench.py gg17design-Q8_0" ;;
  *) echo "usage: $0 [all|weights]"; exit 2 ;;
esac
