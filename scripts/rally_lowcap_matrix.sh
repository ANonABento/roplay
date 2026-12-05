#!/bin/bash
# Stage R3 prep (twin only): the low-cap stroke vs the current planner at exact twin caps 0.3 / 0.6 / 1.0 rad/s,
# published contact, spin-aware predictor, 3 seeds x 30 incoming balls. Two runs at a time (3 seeds each: 6 procs).
#   scripts/rally_lowcap_matrix.sh [out_dir]
cd "$(dirname "$0")/.."
O=${1:-out/ping_pong/lowcap}
mkdir -p "$O"
DM=data/pingpong/rallies.json
run() {  # name, extra args
  local name=$1; shift
  [ -f "$O/$name.json" ] && { echo "skip $name"; return; }
  MUJOCO_GL=egl PYTHONPATH=. .venv_py scripts/rally_eval.py --mode lowcap --contact published --predictor spin \
    --balls 30 --seeds 2 7 11 --workers 3 --out "$O/$name.json" "$@" > "$O/$name.log" 2>&1
  echo "$(date +%T) $name: $(head -1 "$O/$name.log" | cut -c1-200)"
}
.venv_py() { ~/roplay_agents/.venv/bin/python "$@"; }
export -f .venv_py 2>/dev/null
pairs=(
  "lc_gentle_c1.0 --cap 1.0 --spread 0.15" "lc_gentle_c0.6 --cap 0.6 --spread 0.15"
  "lc_gentle_c0.3 --cap 0.3 --spread 0.15" "lc_dm_c1.0 --cap 1.0 --spread 0.15 --shots dm --dm $DM"
  "lc_dm_c0.6 --cap 0.6 --spread 0.15 --shots dm --dm $DM" "lc_dm_c0.3 --cap 0.3 --spread 0.15 --shots dm --dm $DM"
  "cur_gentle_c1.0 --planner current --lever 1.6 --cap 1.0 --spread 0.15" "cur_gentle_c0.6 --planner current --lever 1.6 --cap 0.6 --spread 0.15"
  "cur_gentle_c0.3 --planner current --lever 1.6 --cap 0.3 --spread 0.15" "lc_wide_c1.0 --cap 1.0 --spread 0.45"
  "cur_dm_c1.0 --planner current --lever 1.6 --cap 1.0 --spread 0.15 --shots dm --dm $DM" "lc_gentle_c1.0_norep --cap 1.0 --spread 0.15 --no-replan"
)
for ((i = 0; i < ${#pairs[@]}; i += 2)); do
  run ${pairs[i]} &
  [ -n "${pairs[i+1]}" ] && run ${pairs[i+1]} &
  wait
done
echo done
