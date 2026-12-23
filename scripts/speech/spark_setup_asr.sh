#!/usr/bin/env bash
# ASR environment on the Spark for the baseline (and later the fine-tune): NeMo (Nemotron streaming 0.6B, Parakeet) +
# Whisper via transformers. Separate venv from the TTS one (different transformers pins).
#
#   bash ~/roplay-cb/speech/code/scripts/speech/spark_setup_asr.sh
set -euo pipefail
R=${ROPLAY_SPEECH:-$HOME/roplay-cb/speech}
cd "$R"
export PATH=$HOME/.local/bin:$PATH
[ -d venv_asr ] || uv venv -q --python 3.12 --python-preference only-managed venv_asr
export VIRTUAL_ENV=$R/venv_asr
uv pip install -q torch torchaudio --index-url https://download.pytorch.org/whl/cu130
uv pip install -q "nemo_toolkit[asr]" soundfile scipy numpy pyyaml jiwer
"$R/venv_asr/bin/python" - <<'EOF'
import torch, nemo
print("torch", torch.__version__, torch.cuda.is_available(), "nemo", nemo.__version__)
import nemo.collections.asr as nemo_asr
m = nemo_asr.models.ASRModel.from_pretrained("nvidia/nemotron-speech-streaming-en-0.6b")
print("nemotron ok", type(m).__name__)
EOF
echo ready
