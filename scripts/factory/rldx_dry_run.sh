#!/bin/bash
# RLDX-1.1 dry run on the G2 teacher dataset. Usage: run_dry.sh NAME MAX_STEPS BATCH [extra launch_train args...]
# STOP_AFTER_LOSS_LINES=N stops the run after N logged loss lines (logging is every 10 steps): the end-of-run
# save copies the whole model to host RAM (~14 GB), too much next to another job on this 30 GB machine.
# Writes only under ~/roplay_agents/factory; RLDX's repo and the HF cache are read only.
set -uo pipefail
NAME=$1; STEPS=$2; BATCH=$3; shift 3
F=$HOME/roplay_agents/factory
RLDX=$HOME/Workspace/RLDX-v1.1.0
ENVBIN=$RLDX/.pixi/envs/default/bin
C=$F/cache
mkdir -p $F/runs/$NAME $F/logs $C/tmp $C/inductor $C/triton $C/mpl $C/wandb $C/nv
export PYTHONDONTWRITEBYTECODE=1 NO_ALBUMENTATIONS_UPDATE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export WANDB_MODE=disabled WANDB_DIR=$C/wandb
export TMPDIR=$C/tmp TORCHINDUCTOR_CACHE_DIR=$C/inductor TRITON_CACHE_DIR=$C/triton MPLCONFIGDIR=$C/mpl CUDA_CACHE_PATH=$C/nv
export LD_LIBRARY_PATH=$F/code/ffmpeg7   # FFmpeg 7 libs for torchcodec (RLDX's env has none; system FFmpeg 6 lacks libavdevice/libavfilter)
export CUDA_VISIBLE_DEVICES=0 MASTER_PORT=29533
L=$F/logs/$NAME
( while true; do echo "$(date +%s) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits) $(free -m | awk '/Mem:/{print $3, $7}')"; a=$(free -m | awk "/Mem:/{print \$7}"); if [ "$a" -lt 2500 ]; then echo "LOW RAM $a: stopping our run"; pkill -f "experiment-name $NAME"; fi; if [ -n "${STOP_AFTER_LOSS_LINES:-}" ] && [ "$(tr "\r" "\n" < $L.log 2>/dev/null | grep -c "'loss'")" -ge "$STOP_AFTER_LOSS_LINES" ]; then echo "enough loss lines: stopping our run before the final save"; pkill -f "experiment-name $NAME"; sleep 5; fi; sleep 1; done ) > $L.gpu.log 2>&1 &
POLL=$!
cd $F/runs/$NAME
START=$(date +%s)
/usr/bin/time -v $ENVBIN/torchrun --nproc_per_node=1 --master_port=$MASTER_PORT \
    $RLDX/rldx/experiment/launch_train.py \
    --base-model-path RLWRLD/RLDX-1.1-PT-IMG \
    data:paths --data.paths $F/data/pick_smoke_30hz_lr21 \
    --data.embodiment-tag GENERAL_EMBODIMENT \
    --modality-config-path $F/code/roplay/factory/rldx/g2_config.py \
    --video-length 1 \
    action-model-lora:on backbone-lora:on \
    --num-gpus 1 --global-batch-size $BATCH --max-steps $STEPS \
    --dataloader-num-workers 1 \
    --save-only-model --no-resume-from-checkpoint \
    --output-dir $F/runs/$NAME --experiment-name $NAME "$@" > $L.log 2>&1
RC=$?
kill $POLL
echo "rc=$RC wall=$(( $(date +%s) - START ))s peak_gpu_mib=$(awk '{if ($2+0>m) m=$2+0} END{print m}' $L.gpu.log) peak_ram_used_mb=$(awk '{if ($4+0>m) m=$4+0} END{print m}' $L.gpu.log)" > $L.done
