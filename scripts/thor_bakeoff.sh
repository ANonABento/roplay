#!/bin/bash
# Run the bake-off (main + hard set) against every candidate on the Thor, one model at a time:
# start it on :18090, run, read the robot's control-loop counters before/after, stop it.
# Waits for each model file to land (downloaded on the Thor, or copied from the Mac).
#   scripts/thor_bakeoff.sh [model.gguf ...]
cd "$(dirname "$0")/.."
K="-i $HOME/.ssh/id_ed25519_personal -o BatchMode=yes"
T=agi@10.42.1.101
L=/data/roplay/bakeoff_models
MODELS=("$@")
[ ${#MODELS[@]} -eq 0 ] && MODELS=(gemma-4-12b-it-Q4_K_M.gguf gemma-4-26B-A4B-it-UD-Q4_K_M.gguf
  Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf Qwen3.6-27B-Q4_K_M.gguf Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf)
pgrep -f "18090:127.0.0.1:18090" >/dev/null || ssh $K -o ExitOnForwardFailure=yes -f -N -L 18090:127.0.0.1:18090 $T
for m in "${MODELS[@]}"; do
  draft=""; case "$m" in *+*) draft=${m#*+}; m=${m%%+*};; esac  # main.gguf+draft.gguf: speculative decoding
  label=thor-$(echo "${m%.gguf}" | tr 'A-Z' 'a-z' | sed 's/-q4_k_m//; s/-ud//; s/-kquant-17gb//; s/^nvidia_//')${draft:+-spec}${SUFFIX:-}
  until ssh $K $T "[ -f $L/$m ] && [ -f $L/$m.done ]"; do sleep 30; done
  echo "$(date +%T) $label: start"
  ssh $K $T "bash $L/bakeoff_llm.sh start $m $draft" || { echo "$label: server failed"; continue; }
  ssh $K $T "bash $L/bakeoff_llm.sh loopwarn; free -m | sed -n 2p" > out/bakeoff/$label.loop_before
  .venv/bin/python scripts/bakeoff.py --url http://127.0.0.1:18090/v1/chat/completions --model local --extra '{"chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": 0.0}}' \
    --label "$label" > out/bakeoff/$label.log 2>&1
  .venv/bin/python scripts/bakeoff.py --url http://127.0.0.1:18090/v1/chat/completions --model local --extra '{"chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": 0.0}}' \
    --set hard --label "$label-hard2" > out/bakeoff/$label-hard2.log 2>&1  # a second hard pass: sampling noise
  ssh $K $T "bash $L/bakeoff_llm.sh loopwarn; free -m | sed -n 2p; bash $L/bakeoff_llm.sh status" > out/bakeoff/$label.loop_after
  python3 -c "
import json; s=json.load(open('out/bakeoff/$label.json'))['summary']
h=json.load(open('out/bakeoff/$label-hard2.json'))['summary']['hard_episode_ok']
print('$label', {k: s.get(k) for k in ['call_ok', 'episode_ok', 'hard_episode_ok', 'latency_median_s', 'latency_p90_s']}, 'hard2', h)"
done
ssh $K $T "bash $L/bakeoff_llm.sh stop"
echo ALL DONE
