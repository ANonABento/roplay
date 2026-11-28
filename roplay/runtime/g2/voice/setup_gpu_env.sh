#!/usr/bin/env bash
# GPU Python env for the voice stack on the G2's Jetson Thor (aarch64, L4T R38.4, CUDA 13, py3.12).
# Run once on the Thor as agi. Needs internet (robot Wi-Fi). Not yet run -- verify each step.
#
#   ROPLAY_DATA=/data/roplay bash setup_gpu_env.sh      # preferred, after:
#       sudo install -d -o agi -g agi /data/roplay       # (needs the robot password, once)
#   ROPLAY_DATA=~/roplay_data bash setup_gpu_env.sh     # fallback: / has ~24 GB free
set -euo pipefail
ROPLAY_DATA=${ROPLAY_DATA:-/data/roplay}
VENV=$ROPLAY_DATA/venv
export HF_HOME=$ROPLAY_DATA/hf PIP_CACHE_DIR=$ROPLAY_DATA/pip-cache TMPDIR=$ROPLAY_DATA/tmp
mkdir -p "$HF_HOME" "$PIP_CACHE_DIR" "$TMPDIR"

# The Thor's python3 has no ensurepip (python3.12-venv not installed), so use uv: one static
# binary, no root. --system-site-packages keeps the system numpy/cv2; agibot_gdk comes from
# ~/app/env.sh's PYTHONPATH.
export UV_CACHE_DIR=$ROPLAY_DATA/uv-cache PATH=$ROPLAY_DATA/bin:$PATH
if ! command -v uv >/dev/null; then
  mkdir -p "$ROPLAY_DATA/bin"
  curl -LsSf https://github.com/astral-sh/uv/releases/latest/download/uv-aarch64-unknown-linux-gnu.tar.gz \
    | tar xz --strip-components=1 -C "$ROPLAY_DATA/bin"
fi
[ -x "$VENV/bin/python" ] || { rm -rf "$VENV"; uv venv --python /usr/bin/python3 --system-site-packages "$VENV"; }
source "$VENV/bin/activate"
CONSTRAINTS=$ROPLAY_DATA/torch-constraints.txt
TORCH_INDEX=https://download.pytorch.org/whl/cu130
pip() {  # 'pip install X' -> uv; once torch is in, pin it so no later package swaps in a CPU build
  if [ -s "$CONSTRAINTS" ]; then
    uv pip install --python "$VENV/bin/python" -c "$CONSTRAINTS" --extra-index-url "$TORCH_INDEX" \
      --index-strategy unsafe-best-match "${@:2}"
  else
    uv pip install --python "$VENV/bin/python" "${@:2}"
  fi
}

# 1. PyTorch with CUDA 13 for aarch64 (Thor = SBSA-style on JetPack 7).
#    If this index has no aarch64 wheel, use NVIDIA's: --index-url https://pypi.jetson-ai-lab.io/sbsa/cu130
pip install torch torchaudio --index-url "$TORCH_INDEX"
python - <<'EOF'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
assert torch.cuda.is_available(), "no GPU torch -- stop here"
EOF
uv pip freeze --python "$VENV/bin/python" | grep -E '^(torch|torchaudio)==' > "$CONSTRAINTS"
cat "$CONSTRAINTS"

# 2. Models' libraries. NeMo is large; [asr] pulls only the speech parts.
pip install pyyaml soundfile "transformers>=4.48" accelerate   # whisper fallback
pip install "nemo_toolkit[asr]"                               # parakeet (main STT)
pip install qwen-tts                                          # Qwen3-TTS (main TTS)
pip install kokoro                                            # Kokoro (fallback TTS)
# Fixes found on the robot (2026-11-27):
#  - newest `datasets` (via NeMo) needs huggingface_hub>=1, transformers 4.57 needs <1 -> pin datasets;
#  - --system-site-packages leaks the system matplotlib built for numpy 1.x -> install our own.
pip install "datasets<4.2" "huggingface_hub<1.0" matplotlib
# Kokoro's English G2P falls back to espeak-ng for unknown words:  sudo apt install espeak-ng

# 3. Pre-download weights so the first conversation doesn't stall.
python - <<'EOF'
from huggingface_hub import snapshot_download
for repo in ["nvidia/nemotron-speech-streaming-en-0.6b", "nvidia/parakeet-tdt-0.6b-v3", "openai/whisper-large-v3-turbo",
             "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "hexgrad/Kokoro-82M"]:
    print("fetching", repo, flush=True)
    snapshot_download(repo)
EOF
python -c "import torch; assert torch.cuda.is_available(); print('final torch', torch.__version__, 'GPU ok')"
echo "done. Use:  source roplay/runtime/g2/voice/env.sh"
