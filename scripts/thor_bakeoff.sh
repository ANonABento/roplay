#!/bin/bash
# Run the bake-off (main + hard set) against every candidate on the Thor, one model at a time:
# start it on :18090, run, read the robot's control-loop counters before/after, stop it.
# Waits for each model file to land (downloaded on the Thor, or copied from the Mac).
#   scripts/thor_bakeoff.sh [model.gguf ...]
# ENGINE=edgellm: TensorRT Edge-LLM instead (roplay/runtime/g2/edgellm_llm.sh); models are checkpoint
# dirs on the Thor ($E/models), "base+draft" adds speculative decoding (SPEC_METHOD, default eagle3;
# Gemma 4 assistant drafts: mtp; "base+mtp" = MTP layers inside the base checkpoint). TRT=16 uses TensorRT 10.16.1 (Qwen3.5+ needs it).
# BAKEOFF_ARGS: extra scripts/bakeoff.py options for both runs (e.g. --stream).
# BAKEOFF_PORT=18091: run beside the demo brain (its boot service keeps :18090): own tunnel, own pid/log
# files on the Thor, and the final stop only stops this port's server.
# BAKEOFF_EXTRA: the request's extra JSON instead of the engine default (e.g. for a chat template that
# rejects reasoning_effort=0.0). LLAMA_DIR / LLAMA_ARGS / EDGELLM_VENV pass through to the launchers.
# SETS="jobs rush tools": after main + hard2, the held-out sets, two passes each
# (labels thor-<set>-<NAME>-p<n>; NAME defaults to the run label without "thor-").
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH}  # this checkout's harness (a worktree too), not the venv's
K="-i $HOME/.ssh/id_ed25519_personal -o BatchMode=yes"
T=agi@10.42.1.101
L=/data/roplay/bakeoff_models
E=/data/roplay/edgellm
MODELS=("$@")
[ ${#MODELS[@]} -eq 0 ] && MODELS=(gemma-4-12b-it-Q4_K_M.gguf gemma-4-26B-A4B-it-UD-Q4_K_M.gguf
  Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf Qwen3.6-27B-Q4_K_M.gguf Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf)
P=${BAKEOFF_PORT:-18090}
URL=http://127.0.0.1:$P/v1/chat/completions
RENV="BAKEOFF_PORT=$P"  # what the Thor-side launchers get
[ -n "${LLAMA_DIR:-}" ] && RENV="$RENV LLAMA_DIR=$LLAMA_DIR"
[ -n "${LLAMA_ARGS:-}" ] && RENV="$RENV LLAMA_ARGS='$LLAMA_ARGS'"
[ -n "${EDGELLM_VENV:-}" ] && RENV="$RENV EDGELLM_VENV=$EDGELLM_VENV"
# off :18090 Edge-LLM goes through the candidate copy of the launcher (this repo's edgellm_llm.sh, copied
# to $E/edgellm_cand.sh): the boot service's own $E/edgellm_llm.sh is never edited, and its stop would
# stop the service
ESH=$E/edgellm_llm.sh; [ "$P" != 18090 ] && ESH=$E/edgellm_cand.sh
pgrep -f "$P:127.0.0.1:$P" >/dev/null || ssh $K -o ExitOnForwardFailure=yes -f -N -L $P:127.0.0.1:$P $T
EXTRA='{"chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": 0.0}}'
# Edge-LLM rejects unknown fields (cache_prompt is llama.cpp's) and wants reasoning_effort as a string;
# its stop strings also match text in the prompt (0.12: "Customer:" ends every reply after one token),
# so no stop strings there -- the brain's own "<Who>:" cut covers it
[ "$ENGINE" = edgellm ] && EXTRA='{"cache_prompt": null, "stop": null, "chat_template_kwargs": {"enable_thinking": false}}'
[ -n "${BAKEOFF_EXTRA:-}" ] && EXTRA=$BAKEOFF_EXTRA
for m in "${MODELS[@]}"; do
  draft=""; case "$m" in *+*) draft=${m#*+}; m=${m%%+*};; esac  # main.gguf+draft.gguf: speculative decoding
  label=thor-$(echo "${m%.gguf}" | tr 'A-Z' 'a-z' | sed 's/-q4_k_m//; s/-ud//; s/-kquant-17gb//; s/^nvidia_//; s/-0*1-of-0*[0-9]*$//')${draft:+-spec}${SUFFIX:-}
  if [ "$ENGINE" = edgellm ]; then
    label=$label-trt${TRT:-13}
    until ssh $K $T "[ -f $E/models/$m/config.json ]"; do sleep 30; done
    spec=""; [ -n "$draft" ] && spec="{\\\"method\\\":\\\"${SPEC_METHOD:-eagle3}\\\",\\\"model\\\":\\\"$E/models/$draft\\\"}"
    [ "$draft" = mtp ] && spec="{\\\"method\\\":\\\"mtp\\\"}"  # base+mtp: the checkpoint's own MTP layers
    echo "$(date +%T) $label: start (first start builds the engines)"
    ssh $K $T "$RENV TRT=${TRT:-13} EDGELLM_MEM_MAX=${EDGELLM_MEM_MAX:-60G} bash $ESH start $m ${spec:+\"$spec\"}" || { echo "$label: server failed"; continue; }
  else
  until ssh $K $T "[ -f $L/$m ] && [ -f $L/$m.done ]"; do sleep 30; done
  echo "$(date +%T) $label: start"
  ssh $K $T "$RENV bash $L/bakeoff_llm.sh start $m $draft" || { echo "$label: server failed"; continue; }
  fi
  ssh $K $T "bash $L/bakeoff_llm.sh loopwarn; free -m | sed -n 2p" > out/bakeoff/$label.loop_before
  .venv/bin/python scripts/bakeoff.py --url $URL --model local --extra "$EXTRA" \
    --label "$label" ${BAKEOFF_ARGS:-} > out/bakeoff/$label.log 2>&1
  .venv/bin/python scripts/bakeoff.py --url $URL --model local --extra "$EXTRA" \
    --set hard --label "$label-hard2" ${BAKEOFF_ARGS:-} > out/bakeoff/$label-hard2.log 2>&1  # a second hard pass: sampling noise
  ssh $K $T "bash $L/bakeoff_llm.sh loopwarn; free -m | sed -n 2p; $RENV bash $L/bakeoff_llm.sh status" > out/bakeoff/$label.loop_after
  python3 -c "
import json; s=json.load(open('out/bakeoff/$label.json'))['summary']
h=json.load(open('out/bakeoff/$label-hard2.json'))['summary']['hard_episode_ok']
print('$label', {k: s.get(k) for k in ['call_ok', 'episode_ok', 'hard_episode_ok', 'latency_median_s', 'latency_p90_s']}, 'hard2', h)"
  for st in ${SETS:-}; do for pass in 1 2; do  # the held-out sets (round 7)
    sl=thor-$st-${NAME:-${label#thor-}}-p$pass
    ssh $K $T "bash $L/bakeoff_llm.sh loopwarn; free -m | sed -n 2p" > out/bakeoff/$sl.loop_before
    .venv/bin/python scripts/bakeoff.py --url $URL --model local --extra "$EXTRA" --set $st --label "$sl" \
      ${BAKEOFF_ARGS:-} > out/bakeoff/$sl.log 2>&1
    ssh $K $T "bash $L/bakeoff_llm.sh loopwarn; free -m | sed -n 2p" > out/bakeoff/$sl.loop_after
    python3 -c "
import json; s=json.load(open('out/bakeoff/$sl.json'))['summary']
print('$sl', s.get('${st}_episode_ok'), s.get('jobs_clean_ok'), s.get('jobs_messy_ok'))"
  done; done
done
if [ "$ENGINE" = edgellm ]; then ssh $K $T "$RENV bash $ESH stop"; else ssh $K $T "$RENV bash $L/bakeoff_llm.sh stop"; fi
echo ALL DONE
