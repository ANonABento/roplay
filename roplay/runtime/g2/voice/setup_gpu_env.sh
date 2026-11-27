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

# --system-site-packages keeps the system numpy/cv2; agibot_gdk comes from ~/app/env.sh's PYTHONPATH.
[ -d "$VENV" ] || python3 -m venv --system-site-packages "$VENV"
source "$VENV/bin/activate"
pip install -U pip wheel

# 1. PyTorch with CUDA 13 for aarch64 (Thor = SBSA-style on JetPack 7).
#    If this index has no aarch64 wheel, use NVIDIA's: --index-url https://pypi.jetson-ai-lab.io/sbsa/cu130
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu130
python - <<'EOF'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
assert torch.cuda.is_available(), "no GPU torch -- stop here"
EOF

# 2. Models' libraries. NeMo is large; [asr] pulls only the speech parts.
pip install pyyaml soundfile "transformers>=4.48" accelerate   # whisper fallback
pip install "nemo_toolkit[asr]"                               # parakeet (main STT)
pip install qwen-tts                                          # Qwen3-TTS (main TTS)
pip install kokoro                                            # Kokoro (fallback TTS)
# Kokoro's English G2P falls back to espeak-ng for unknown words:  sudo apt install espeak-ng

# 3. Pre-download weights so the first conversation doesn't stall.
python - <<'EOF'
from huggingface_hub import snapshot_download
for repo in ["nvidia/parakeet-tdt-0.6b-v3", "openai/whisper-large-v3-turbo",
             "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "hexgrad/Kokoro-82M"]:
    print("fetching", repo, flush=True)
    snapshot_download(repo)
EOF
echo "done. Use:  source ~/app/env.sh && export HF_HOME=$HF_HOME && source $VENV/bin/activate"
