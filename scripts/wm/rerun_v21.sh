#!/usr/bin/env bash
# Rerun the raw-shard (LeRobot v2.1) clips of the overnight batch after the action-frame fix.
# Same clips (same episodes and start frames) as overnight_g2.sh; piggy clips (v3) are kept.
set -euo pipefail
cd ~/roplay_wm
export PATH=$HOME/.local/bin:$PATH PYTHONPATH=$HOME/roplay_wm/GE-Sim-V2/src
. .venv/bin/activate
OUT=wo_v21
rm -rf "$OUT" pred/v21 cmp_v21
for ep in wo_overnight/task_*/ep*; do
  m=$ep/metadata.json
  src=$(python -c "import json;print(json.load(open('$m'))['source'])")
  e=$(python -c "import json;print(json.load(open('$m'))['episode'])")
  s=$(python -c "import json;print(json.load(open('$m'))['start'])")
  python g2_lerobot_to_gesim.py "$src" "$OUT" --episode "$e" --start "$s" --task "$(basename $(dirname $ep))"
done
python GE-Sim-V2/scripts/infer_worldoracle.py --config GE-Sim-V2/configs/worldoracle_g02.yaml \
  --release-root release --base-model release/checkpoints/gesim_community_v2.0.1_g01op_distill_2B \
  --asset-root "$OUT" --out-root pred/v21 --vae-slicing 2>&1 | grep -E "chunk .*/|Complete|rror" || true
python compare_gesim.py "$OUT" pred/v21 cmp_v21
echo V21_DONE
