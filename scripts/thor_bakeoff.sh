#!/bin/bash
# Run the bake-off (main + hard set) against every candidate on the Thor, one model at a time:
# start it on :18090, run, read the robot's control-loop counters before/after, stop it.
# Waits for each model file to land (downloaded on the Thor, or copied from the Mac).
#   scripts/thor_bakeoff.sh [model.gguf ...]
# ENGINE=edgellm: TensorRT Edge-LLM instead (roplay/runtime/g2/edgellm_llm.sh); models are checkpoint
# dirs on the Thor ($E/models), "base+draft" adds speculative decoding (SPEC_METHOD, default eagle3;
# Gemma 4 assistant drafts: mtp; "base+mtp" = MTP layers inside the base checkpoint). TRT=16 uses TensorRT 10.16.1 (Qwen3.5+ needs it).
# BAKEOFF_ARGS: extra scripts/bakeoff.py options for both runs (e.g. --stream).
cd "$(dirname "$0")/.."
K="-i $HOME/.ssh/id_ed25519_personal -o BatchMode=yes"
T=agi@10.42.1.101
L=/data/roplay/bakeoff_models
E=/data/roplay/edgellm
MODELS=("$@")
[ ${#MODELS[@]} -eq 0 ] && MODELS=(gemma-4-12b-it-Q4_K_M.gguf gemma-4-26B-A4B-it-UD-Q4_K_M.gguf
  Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf Qwen3.6-27B-Q4_K_M.gguf Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf)
pgrep -f "18090:127.0.0.1:18090" >/dev/null || ssh $K -o ExitOnForwardFailure=yes -f -N -L 18090:127.0.0.1:18090 $T
EXTRA='{"chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": 0.0}}'
# Edge-LLM rejects unknown fields (cache_prompt is llama.cpp's) and wants reasoning_effort as a string;
# its stop strings also match text in the prompt (0.12: "Customer:" ends every reply after one token),
# so no stop strings there -- the brain's own "<Who>:" cut covers it
[ "$ENGINE" = edgellm ] && EXTRA='{"cache_prompt": null, "stop": null, "chat_template_kwargs": {"enable_thinking": false}}'
for m in "${MODELS[@]}"; do
  draft=""; case "$m" in *+*) draft=${m#*+}; m=${m%%+*};; esac  # main.gguf+draft.gguf: speculative decoding
  label=thor-$(echo "${m%.gguf}" | tr 'A-Z' 'a-z' | sed 's/-q4_k_m//; s/-ud//; s/-kquant-17gb//; s/^nvidia_//')${draft:+-spec}${SUFFIX:-}
  if [ "$ENGINE" = edgellm ]; then
    label=$label-trt${TRT:-13}
    until ssh $K $T "[ -f $E/models/$m/config.json ]"; do sleep 30; done
    spec=""; [ -n "$draft" ] && spec="{\\\"method\\\":\\\"${SPEC_METHOD:-eagle3}\\\",\\\"model\\\":\\\"$E/models/$draft\\\"}"
    [ "$draft" = mtp ] && spec="{\\\"method\\\":\\\"mtp\\\"}"  # base+mtp: the checkpoint's own MTP layers
    echo "$(date +%T) $label: start (first start builds the engines)"
    ssh $K $T "TRT=${TRT:-13} EDGELLM_MEM_MAX=${EDGELLM_MEM_MAX:-60G} bash $E/edgellm_llm.sh start $m ${spec:+\"$spec\"}" || { echo "$label: server failed"; continue; }
  else
  until ssh $K $T "[ -f $L/$m ] && [ -f $L/$m.done ]"; do sleep 30; done
  echo "$(date +%T) $label: start"
  ssh $K $T "bash $L/bakeoff_llm.sh start $m $draft" || { echo "$label: server failed"; continue; }
  fi
  ssh $K $T "bash $L/bakeoff_llm.sh loopwarn; free -m | sed -n 2p" > out/bakeoff/$label.loop_before
  .venv/bin/python scripts/bakeoff.py --url http://127.0.0.1:18090/v1/chat/completions --model local --extra "$EXTRA" \
    --label "$label" ${BAKEOFF_ARGS:-} > out/bakeoff/$label.log 2>&1
  .venv/bin/python scripts/bakeoff.py --url http://127.0.0.1:18090/v1/chat/completions --model local --extra "$EXTRA" \
    --set hard --label "$label-hard2" ${BAKEOFF_ARGS:-} > out/bakeoff/$label-hard2.log 2>&1  # a second hard pass: sampling noise
  ssh $K $T "bash $L/bakeoff_llm.sh loopwarn; free -m | sed -n 2p; bash $L/bakeoff_llm.sh status" > out/bakeoff/$label.loop_after
  python3 -c "
import json; s=json.load(open('out/bakeoff/$label.json'))['summary']
h=json.load(open('out/bakeoff/$label-hard2.json'))['summary']['hard_episode_ok']
print('$label', {k: s.get(k) for k in ['call_ok', 'episode_ok', 'hard_episode_ok', 'latency_median_s', 'latency_p90_s']}, 'hard2', h)"
done
if [ "$ENGINE" = edgellm ]; then ssh $K $T "bash $E/edgellm_llm.sh stop"; else ssh $K $T "bash $L/bakeoff_llm.sh stop"; fi
echo ALL DONE
