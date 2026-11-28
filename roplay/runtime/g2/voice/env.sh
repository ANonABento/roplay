# Source on the Thor before running the voice stack:  source roplay/runtime/g2/voice/env.sh
source ~/app/env.sh ~/app >/dev/null 2>&1  # agibot_gdk; pass the dir: it reads $1, which a sourcing script would leak in
export ROPLAY_DATA=${ROPLAY_DATA:-/data/roplay}
export HF_HOME=$ROPLAY_DATA/hf HF_HUB_OFFLINE=1         # weights are pre-downloaded
export CRYPTOGRAPHY_OPENSSL_NO_LEGACY=1                 # ~/app/lib's OpenSSL lacks the legacy provider
export PATH=$ROPLAY_DATA/bin:$PATH UV_CACHE_DIR=$ROPLAY_DATA/uv-cache
source $ROPLAY_DATA/venv/bin/activate
