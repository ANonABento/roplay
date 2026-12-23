#!/usr/bin/env bash
# Overnight GE-Sim 2.0 G02 check on AgiBot's public G2 data (run on the 5090 laptop, ~/roplay_wm).
# Downloads a few task shards, converts ~4 busy 5 s clips per task (+ one 10 s clip), predicts them
# all, then writes real-vs-predicted grids and PSNR (vs a "scene froze" baseline) to cmp_overnight/.
set -euo pipefail
cd ~/roplay_wm
export PATH=$HOME/.local/bin:$PATH PYTHONPATH=$HOME/roplay_wm/GE-Sim-V2/src HF_HUB_ENABLE_HF_TRANSFER=1
. .venv/bin/activate
OUT=wo_overnight
rm -rf "$OUT" pred/overnight cmp_overnight
SHARDS=(
  "ImitationLearning/CommercialSpaces/task_4542/553049_553079.tar.gz"
  "ImitationLearning/Home/task_4713/509995_510027.tar.gz"
  "RichInteraction/CommercialSpaces/task_4952/570811_571756.tar.gz"
)
for s in "${SHARDS[@]}"; do
  d=g2_raw/$(dirname "$s")
  if [ ! -f "$d/data/meta/info.json" ]; then
    echo "== download $s"
    hf download agibot-world/AgiBotWorld2026 "$s" --repo-type dataset --local-dir g2_raw | tail -1
    tar xzf "g2_raw/$s" -C "$d"
    rm -f "g2_raw/$s"
  fi
done
convert() { python g2_lerobot_to_gesim.py "$@" || echo "convert failed: $*"; }
# piggy bank (the sample, v3): episodes 1-4 at their busiest 5 s, plus a 10 s clip from episode 5
for e in 1 2 3 4; do convert g2_sample "$OUT" --episode "$e" --task piggy; done
convert g2_sample "$OUT" --episode 5 --frames 300 --task piggy_10s
# one-episode contact task: its busiest window and an early one
convert g2_raw/RichInteraction/CommercialSpaces/task_4439/data "$OUT" --task task_4439
convert g2_raw/RichInteraction/CommercialSpaces/task_4439/data "$OUT" --start 600 --task task_4439
for t in ImitationLearning/CommercialSpaces/task_4542 ImitationLearning/Home/task_4713 RichInteraction/CommercialSpaces/task_4952; do
  root=g2_raw/$t/data
  n=$(python -c "import json;print(json.load(open('$root/meta/info.json'))['total_episodes'])")
  for e in $(seq 0 $(( n < 4 ? n - 1 : 3 ))); do convert "$root" "$OUT" --episode "$e" --task "$(basename $t)"; done
done
echo "== clips: $(python -c "import json;print(len(json.load(open('$OUT/manifest.json'))['episodes']))")"
python GE-Sim-V2/scripts/infer_worldoracle.py --config GE-Sim-V2/configs/worldoracle_g02.yaml \
  --release-root release --base-model release/checkpoints/gesim_community_v2.0.1_g01op_distill_2B \
  --asset-root "$OUT" --out-root pred/overnight --vae-slicing 2>&1 | grep -E "chunk .*/|Complete|rror" || true
python compare_gesim.py "$OUT" pred/overnight cmp_overnight
echo OVERNIGHT_DONE
