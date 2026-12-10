#!/bin/bash
# The fine-tune script as it is on the GPU desktop (~/roplay_agents/factory/rldx/code/run_train_d.sh), kept here so
# the command the factory writes (roplay/factory/teleop/stages.py: train_command) can be read against it.
# ALWAYS give BASE: without it this script falls back to the RLDX-1 base, which has no runtime for the Thor.
#   BASE=~/roplay_agents/factory/rldx/base/RLDX-1.1-PT-IMG run_train_d.sh NAME DATA_DIR STEPS BATCH [extra args]
# RLDX fine-tune on the desktop from its existing install (read-only); everything written under ~/roplay_agents/factory/rldx.
# Usage: run_train_d.sh NAME DATA_DIR STEPS BATCH [extra launch_train args]
set -uo pipefail
NAME=$1; DATA=$2; STEPS=$3; BATCH=$4; shift 4
F=$HOME/roplay_agents/factory/rldx; RLDX=$HOME/Workspace/RLDX-1.1; ENVBIN=$RLDX/.pixi/envs/default/bin; C=$F/cache
mkdir -p $F/runs/$NAME $F/logs $C/tmp $C/inductor $C/triton $C/mpl $C/wandb $C/nv
export PYTHONDONTWRITEBYTECODE=1 NO_ALBUMENTATIONS_UPDATE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export WANDB_MODE=disabled WANDB_DIR=$C/wandb TMPDIR=$C/tmp TORCHINDUCTOR_CACHE_DIR=$C/inductor TRITON_CACHE_DIR=$C/triton MPLCONFIGDIR=$C/mpl CUDA_CACHE_PATH=$C/nv
export LD_LIBRARY_PATH=$F/ffmpeg7/lib CUDA_VISIBLE_DEVICES=0 MASTER_PORT=29533
L=$F/logs/$NAME; cd $F/runs/$NAME; START=$(date +%s)
$ENVBIN/torchrun --nproc_per_node=1 --master_port=$MASTER_PORT $RLDX/rldx/experiment/launch_train.py \
    --base-model-path ${BASE:-RLWRLD/RLDX-1-PT-IMG} \
    data:paths --data.paths $DATA \
    --data.embodiment-tag GENERAL_EMBODIMENT \
    --modality-config-path $F/code/roplay/factory/rldx/g2_config.py \
    --video-length 1 \
    action-model-lora:on backbone-lora:on \
    --num-gpus 1 --global-batch-size $BATCH --max-steps $STEPS \
    --dataloader-num-workers 2 \
    --save-only-model --no-resume-from-checkpoint \
    --output-dir $F/runs/$NAME --experiment-name $NAME "$@" > $L.log 2>&1
echo "rc=$? wall=$(( $(date +%s) - START ))s" > $L.done
