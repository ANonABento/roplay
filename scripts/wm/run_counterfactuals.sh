#!/usr/bin/env bash
# Does GE-Sim react to a failed grasp? 6 real grasp-and-lift moments from AgiBot's public G2 data,
# each predicted 3 ways (real commands / gripper kept open / hand drifts 6 cm off the item).
# 125 frames each, the close at frame 30. Run on the 5090 in ~/roplay_wm.
set -euo pipefail
cd ~/roplay_wm
export PATH=$HOME/.local/bin:$PATH PYTHONPATH=$HOME/roplay_wm/GE-Sim-V2/src
. .venv/bin/activate
SRC=wo_cf_src OUT=wo_cf
rm -rf "$SRC" "$OUT" pred/cf cmp_cf
R=g2_raw/RichInteraction/CommercialSpaces
H=g2_raw/ImitationLearning/Home
# name  root  episode  side  close-frame (in the episode)
while read -r name root ep side close; do
  start=$((close - 30))
  python g2_lerobot_to_gesim.py "$root" "$SRC" --episode "$ep" --start "$start" --frames 125 --task "$name"
  python make_counterfactuals.py "$SRC" "$OUT" "$name/ep$(printf %03d "$ep")_$start" --side "$side" --close 30
done <<LIST
brush_l   $R/task_4952/data 2 left  791
green_r   $R/task_4952/data 5 right 244
yellow_r  $R/task_4952/data 0 right 1677
cloth_r   $H/task_4713/data 2 right 1696
sink_r    $H/task_4713/data 3 right 2670
sponge_r  $R/task_4439/data 0 right 1045
LIST
python GE-Sim-V2/scripts/infer_worldoracle.py --config GE-Sim-V2/configs/worldoracle_g02.yaml \
  --release-root release --base-model release/checkpoints/gesim_community_v2.0.1_g01op_distill_2B \
  --asset-root "$OUT" --out-root pred/cf --vae-slicing 2>&1 | grep -E "chunk .*/|Complete|rror" || true
python compare_gesim.py "$OUT" pred/cf cmp_cf
python compare_cf.py "$OUT" pred/cf cmp_cf/cf
echo CF_DONE
