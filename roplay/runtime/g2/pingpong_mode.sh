#!/bin/bash
# On the Thor (12-16): ping pong mode -- free our three cores (11-13: user.slice AllowedCPUs, vendor perfguard) for the
# ball tracker, the person watch, the control loop and the planner pool. Opt-in; nothing here needs sudo.
#   bash roplay/runtime/g2/pingpong_mode.sh on [--keep-llm]   # stop what play doesn't use; note what was running
#   bash roplay/runtime/g2/pingpong_mode.sh off               # bring back what `on` stopped
#   bash roplay/runtime/g2/pingpong_mode.sh status            # what runs now + a 10 s CPU snapshot of cores 11-13
# `on` stops: the voice loop (live.sh stop: also a warm parked one; play takes `stop` typed, not spoken), the local
# llama.cpp server (llm.sh) and the TTS sidecar, and the Edge-LLM user unit roplay-edgellm (the tool brain's LLM: it
# reloads in ~10 min after `off`, so --keep-llm leaves it up when voice is needed again soon). Each is snapshotted
# before / after (python -m roplay.rally.cpu_budget) into $ROPLAY_DATA/pingpong_mode.log: what it freed.
# Never touched: the console (its page is the dead-man), gdk_service and every vendor process, the motion gate.
# Console extras: the feed streams only what a console page shows (console/feed.py); keep camera tiles closed.
HERE=$(cd "$(dirname "$0")" && pwd); SRC=$(cd "$HERE/../../.." && pwd)
ROPLAY_DATA=${ROPLAY_DATA:-/data/roplay}
STATE=$ROPLAY_DATA/pingpong_mode.state LOG=$ROPLAY_DATA/pingpong_mode.log
PY=${ROPLAY_PY:-/data/roplay/venv/bin/python}; [ -x "$PY" ] || PY=python3
RUNPAT="python.* -m roplay\.runtime\.g2\.voice\.run"
snap() { (cd "$SRC" && "$PY" -m roplay.rally.cpu_budget --secs "${1:-10}" --cores 11-13) 2>&1; }
running() {
  pgrep -f "$RUNPAT" >/dev/null && echo voice
  pgrep -f "llama-server" >/dev/null && echo llm
  pgrep -f "tts_sidecar.py" >/dev/null && echo tts
  systemctl --user is-active -q roplay-edgellm 2>/dev/null && echo edgellm
  true
}
case "${1:-status}" in
  on)
    keep=; [ "$2" = --keep-llm ] && keep=1
    [ -f "$STATE" ] && { echo "ping pong mode already on (since $(stat -c %y "$STATE" | cut -c1-19)): $(cat "$STATE" | xargs)"; exit 0; }
    was=$(running | xargs); echo "$was" >"$STATE"
    { echo "== on $(date +%F_%T): running before: ${was:-nothing}"; snap 10; } | tee -a "$LOG"
    [[ " $was " == *" voice "* ]] && bash "$HERE/voice/live.sh" stop
    [[ " $was " == *" llm "* ]] && bash "$HERE/voice/llm.sh" stop
    [[ " $was " == *" tts "* ]] && bash "$HERE/voice/tts_sidecar.sh" stop
    if [[ " $was " == *" edgellm "* ]] && [ -z "$keep" ]; then systemctl --user stop roplay-edgellm; fi
    [ -n "$keep" ] && sed -i 's/\bedgellm\b//' "$STATE"  # left running: `off` has nothing to restart
    sleep 3
    { echo "-- after: running $(running | xargs)"; snap 10; } | tee -a "$LOG"
    echo "ping pong mode ON. Back: bash $0 off" ;;
  off)
    [ -f "$STATE" ] || { echo "ping pong mode is off"; exit 0; }
    was=$(cat "$STATE")
    [[ " $was " == *" edgellm "* ]] && systemctl --user start roplay-edgellm && echo "Edge-LLM starting (~10 min to load: systemctl --user status roplay-edgellm)"
    [[ " $was " == *" llm "* ]] && bash "$HERE/voice/llm.sh" start
    [[ " $was " == *" tts "* ]] && bash "$HERE/voice/tts_sidecar.sh" start
    [[ " $was " == *" voice "* ]] && echo "the voice loop was running: the console's Start session starts it again"
    rm -f "$STATE"; echo "== off $(date +%F_%T): restarted ${was:-nothing}" >>"$LOG"
    echo "ping pong mode OFF" ;;
  status)
    [ -f "$STATE" ] && echo "ping pong mode ON (stopped: $(xargs <"$STATE"))" || echo "ping pong mode off"
    echo "running: $(running | xargs)"
    snap 10 ;;
  *) sed -n 2,6p "$0"; exit 2 ;;
esac
