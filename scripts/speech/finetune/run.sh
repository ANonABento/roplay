#!/usr/bin/env bash
# The fine-tune job on the Spark, start to RESULTS.md. Idempotent and resumable: run it again (by hand, or the
# @reboot crontab line below after a power cut) and it resumes training from the last checkpoint and evaluation
# from the last evaluated checkpoint. One copy at a time (flock).
#
#   setsid nohup bash ~/roplay-cb/speech/code/scripts/speech/finetune/run.sh >/dev/null 2>&1 &
#   crontab:  @reboot sleep 120; setsid bash $HOME/roplay-cb/speech/code/scripts/speech/finetune/run.sh >/dev/null 2>&1
# Settings via env: FT_STEPS (max steps), FT_ARGS (extra train.py args).
set -uo pipefail
R=${ROPLAY_SPEECH:-$HOME/roplay-cb/speech}
F=$R/finetune
C=$R/code/scripts/speech/finetune
mkdir -p "$F" "$R/logs"
exec 9>"$F/.run.lock"
flock -n 9 || { echo "already running"; exit 0; }
exec >>"$R/logs/finetune.log" 2>&1
echo "=== run.sh $(date '+%F %T')"
[ -f "$F/RESULTS.md" ] && grep -q "results$" <(head -1 "$F/RESULTS.md") && { echo "finished already"; exit 0; }
cd "$F"
export OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Hold the job to the claim's 8 cores (training + loader workers + evaluator).
CORES=${FT_CORES:-0-7}

# Data: wait for fetch_data.sh (at most 6 h, then go on with what is there), build the manifests (skips existing).
for i in $(seq 360); do
  [ -f "$R/ext/musan.done" ] && [ -f "$R/ext/ls_train-clean-100.done" ] && [ -f "$R/ext/ls_test-clean.done" ] && break
  [ $i = 1 ] && echo "waiting for downloads"
  sleep 60
done
taskset -c "$CORES" "$R/venv_asr/bin/python" -I "$C/prep_data.py" --workers 6 || echo "prep failed (going on)"
nice -n 5 taskset -c "$CORES" "$R/venv_asr/bin/python" -I "$C/eval_watch.py" >>"$R/logs/eval_watch.log" 2>&1 &
W=$!
tries=0
while [ ! -f "$F/exp/TRAIN_DONE" ] && [ ! -f "$F/exp/STOPPED_NAN" ] && [ $tries -lt 5 ]; do
  tries=$((tries + 1))
  echo "train attempt $tries $(date '+%F %T')"
  taskset -c "$CORES" "$R/venv_asr/bin/python" -I "$C/train.py" --exp "$F/exp" --max-steps "${FT_STEPS:-5000}" ${FT_ARGS:-} \
    >>"$R/logs/train.log" 2>&1
  echo "train exited $? $(date '+%F %T')"
  [ -f "$F/exp/TRAIN_DONE" ] || sleep 60
done
[ -f "$F/exp/TRAIN_DONE" ] || [ -f "$F/exp/STOPPED_NAN" ] || date > "$F/exp/TRAIN_FAILED"  # gave up (see logs/train.log): the evaluator finishes
wait $W
echo "=== done $(date '+%F %T')"
