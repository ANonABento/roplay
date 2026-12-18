#!/usr/bin/env bash
# Speech-data generation environment on the DGX Spark (GB10, aarch64, CUDA 13). Run on the Spark:
#
#   bash ~/roplay-cb/speech/code/scripts/speech/spark_setup.sh
#
# Makes ~/roplay-cb/speech/venv (uv, Python 3.12) with torch cu130, qwen-tts (Qwen3-TTS, Apache-2.0),
# pyroomacoustics (MIT), soundfile, and fetches the Qwen3-TTS weights (VoiceDesign 1.7B + Base 1.7B) into the
# Hugging Face cache. Only model weights and pip packages are downloaded: no speech or noise datasets.
set -euo pipefail
R=${ROPLAY_SPEECH:-$HOME/roplay-cb/speech}
mkdir -p "$R" && cd "$R"
export PATH=$HOME/.local/bin:$PATH
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
# managed Python: it ships Python.h (triton compiles a helper at run time; the system python3-dev is absent)
[ -d venv ] || uv venv -q --python 3.12 --python-preference only-managed venv
export VIRTUAL_ENV=$R/venv
uv pip install -q torch torchaudio --index-url https://download.pytorch.org/whl/cu130
uv pip install -q qwen-tts pyroomacoustics soundfile scipy numpy pyyaml jiwer "huggingface-hub[cli]"
"$R/venv/bin/python" - <<'EOF'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
from huggingface_hub import snapshot_download
for repo in ("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", "Qwen/Qwen3-TTS-12Hz-1.7B-Base", "Qwen/Qwen3-TTS-Tokenizer-12Hz"):
    try:
        print(repo, snapshot_download(repo))
    except Exception as e:  # the tokenizer may live inside the model repos
        print(repo, "skip:", e)
EOF
echo ready
