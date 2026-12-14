#!/bin/bash
# Image-to-3D for the asset benchmark's crops, on the GPU desktop, sharing the GPU politely.
#   [WAIT_FOR=<file>] [OTHERS_MAX_MIB=8000] asset_gen_guarded.sh <bench out dir>
#   (crops in <out>/crops/*.png -> meshes in <out>/trellis/<sample>/)
# Runs ~/roplay_agents/factory/gen_mesh.py (TRELLIS + mesh repair only; none of EmbodiedGen's language-model
# steps) in small batches, and before each batch waits until other jobs hold less than OTHERS_MAX_MIB of GPU
# memory: the generator needs ~12 GB of the 32, so it must not start next to a training run.
OUT=$1
F=$HOME/roplay_agents/factory
BATCH=10            # crops per model load (~40 s to load, ~12 s per crop)
OTHERS_MAX_MIB=${OTHERS_MAX_MIB:-8000}  # start a batch only if everything else on the GPU is under this
WAIT_FOR=${WAIT_FOR:-}                  # optional: a file another job writes when it is done; nothing starts before it exists
export TMPDIR=$F/tmp HF_HOME=$F/cache/hf TORCH_HOME=$F/cache/torch XDG_CACHE_HOME=$F/cache/xdg
export HF_HUB_OFFLINE=1  # weights are cached; nothing is fetched and no token is read
source $F/miniforge/etc/profile.d/conda.sh; conda activate embodiedgen
mkdir -p "$OUT/trellis"; cd $F/EmbodiedGen
todo=()
for c in "$OUT"/crops/*.png; do n=$(basename "$c" .png); [ -s "$OUT/trellis/$n/$n.obj" ] || todo+=("$c"); done
echo "${#todo[@]} crops to do"
for ((i = 0; i < ${#todo[@]}; i += BATCH)); do
  while [ -n "$WAIT_FOR" ] && [ ! -e "$WAIT_FOR" ]; do echo "$(date +%T) waiting for $WAIT_FOR"; sleep 60; done
  while :; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt "$OTHERS_MAX_MIB" ] && break
    echo "$(date +%T) GPU busy (${used} MiB used by others): waiting"; sleep 30
  done
  python $F/gen_mesh.py "$OUT/trellis" "${todo[@]:i:BATCH}" 2>&1 | grep -E "^hot3d__|^dexycb__|Error|error" | cut -c1-400
done
echo "gen done"
