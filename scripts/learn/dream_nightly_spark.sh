#!/bin/bash
# ON THE SPARK (roplay-cb share only): one night's grip dream from the robot's saved looks. Started detached by the
# Mac's scripts/learn/dream_nightly.sh (copied here as ~/roplay-cb/grip/nightly/dream_nightly_spark.sh each run).
#
#   dream_nightly_spark.sh start <look_since|-> <hours> <workers> <tasks> <stamp>   # detached by the Mac
#   dream_nightly_spark.sh status <stamp>                                           # DONE + JSON | RUNNING | NONE
#
# Layout (all under ~/roplay-cb/grip/nightly, never ~/roplay-4d, no sudo, no crontab):
#   repo/            a clone of ../repo at the Mac's bundle (incoming.bundle) -- data/twin + data/reach copied once
#   looks/           the Mac's copy of the Thor's eyes looks (scene.yaml + the look's joints only)
#   current          the job folder being dreamt (removed when it ends: a job cut short by a reboot is resumed first)
#   done_<stamp>.json  the night's result, which the Mac reads before it fetches the library
# The library is the M1 one, appended to: ~/roplay-cb/grip/data_out/grip_library/library.jsonl (+ .index.json).
set -u
G=~/roplay-cb/grip
N=$G/nightly
CL=~/claims/roplay-cb.txt
LIB=$G/data_out/grip_library/library.jsonl
mkdir -p "$N/logs" "$N/looks" "$G/data_out/grip_library" "$G/data_out/factory" "$G/tmp"

claim() {  # claim <line>: our one dream-nightly line in the roplay-cb claim file
  [ -f "$CL" ] && sed -i '/^dream-nightly:/d' "$CL"
  echo "dream-nightly: $1" >> "$CL"
}

case "${1:-}" in
status)  # status <stamp>: DONE (then the night's JSON) | RUNNING | NONE
  if [ -f "$N/lock" ] && ! flock -n "$N/lock" true; then echo RUNNING
  elif [ -f "$N/done_${2:-x}.json" ]; then echo DONE; cat "$N/done_$2.json"
  else echo NONE; fi
  exit 0 ;;
start) ;;
*) sed -n 2,14p "$0"; exit 2 ;;
esac

SINCE=$2; HOURS=$3; WORKERS=$4; TASKS=$5; STAMP=$6
exec 9>"$N/lock"
flock -n 9 || { echo "another nightly dream is running"; exit 0; }
if pgrep -u "$(id -u)" -f "roplay.factory.grip_dream" > /dev/null; then
  echo "{\"stamp\": \"$STAMP\", \"status\": \"skipped\", \"why\": \"a grip dream of ours is already running\"}" > "$N/done_$STAMP.json"
  exit 0
fi

# the code: the Mac's bundle, checked out in our own clone
if [ ! -d "$N/repo/.git" ]; then git clone -q --shared "$G/repo" "$N/repo" || exit 1; fi
cd "$N/repo" || exit 1
if [ -f "$N/incoming.bundle" ]; then
  git fetch -q -f "$N/incoming.bundle" "+refs/heads/*:refs/remotes/bundle/*" || { echo "bundle fetch failed"; exit 1; }
  REF=$(git bundle list-heads "$N/incoming.bundle" | head -n 1 | awk '{print $1}')
  git checkout -q -f -B nightly "$REF" || exit 1
fi
for d in data/twin data/reach; do  # a copy of our own: a rebuild here never changes the cycle-time checkout's
  [ -e "$d" ] || cp -a ~/roplay-cb/cyc/repo/$d "$d"
done
[ -e third_party ] || ln -s ~/roplay-cb/cyc/repo/third_party third_party
SHA=$(git rev-parse --short HEAD)

export ROPLAY_DATA=$G/data_out TMPDIR=$G/tmp MUJOCO_GL=egl \
  __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
  LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= \
  ROPLAY_REHEARSAL_PAR=off
PY=~/roplay-cb/cyc/venv/bin/python
LOG=$N/logs/dream_$STAMP.log
BEFORE=$( [ -f "$LIB" ] && wc -l < "$LIB" || echo 0)
MIN=$(awk "BEGIN{print int($HOURS * 60 + 5)}")  # (date -d takes whole minutes, not "0.25 hours")
claim "nightly grip dream from the robot's looks ($SHA) running, $WORKERS cores, 0 GB GPU, until ~$(date -d "+$MIN minutes" '+%H:%M %m-%d')"
CAP=$(awk "BEGIN{print int(($HOURS + 0.5) * 3600)}")  # a hard stop half an hour after the tasks stop being handed out
rc=0
if [ -f "$N/current" ] && [ -d "$(cat "$N/current")" ]; then  # last night's job, cut short: finish it first
  JOB=$(cat "$N/current")
  echo "resuming $JOB" >> "$LOG"
  timeout "$CAP" nice -n 5 $PY -m roplay.factory.grip_dream run "$JOB" --workers "$WORKERS" --hours "$HOURS" >> "$LOG" 2>&1 || rc=$?
else
  args=(new --tables look --looks-root "$N/looks" --tasks "$TASKS" --library "$LIB" --root "$G/data_out/factory" --no-run)
  [ "$SINCE" != "-" ] && args+=(--look-since "$SINCE")
  out=$($PY -m roplay.factory.grip_dream "${args[@]}" 2>> "$LOG"); nrc=$?
  echo "$out" >> "$LOG"
  if [ $nrc -eq 3 ]; then
    echo "{\"stamp\": \"$STAMP\", \"status\": \"no_looks\", \"since\": \"$SINCE\", \"code\": \"$SHA\"}" > "$N/done_$STAMP.json"
    claim "idle (0 cores); last night $STAMP: no new looks"
    exit 0
  fi
  JOB=$(echo "$out" | tail -n 1)
  [ -d "$JOB" ] || { claim "idle (0 cores); last night $STAMP failed to start (see $LOG)"; exit 1; }
  echo "$JOB" > "$N/current"
  timeout "$CAP" nice -n 5 $PY -m roplay.factory.grip_dream run "$JOB" --workers "$WORKERS" --hours "$HOURS" >> "$LOG" 2>&1 || rc=$?
fi
AFTER=$( [ -f "$LIB" ] && wc -l < "$LIB" || echo 0)
# the night's numbers: tasks, grips, look-seeded grips, the newest look dreamt (the Mac's next --look-since)
$PY - "$JOB" "$STAMP" "$rc" "$BEFORE" "$AFTER" "$SHA" > "$N/done_$STAMP.json" <<'EOF'
import json, sys
from pathlib import Path
job, stamp, rc, before, after, sha = sys.argv[1:7]
from roplay.factory.grip_dream import status, look_stamp
spec = json.loads((Path(job) / "spec.json").read_text())
st = status(job)
ev = [json.loads(l) for l in (Path(job) / "log.jsonl").read_text().splitlines() if l.strip()]
ends = [e for e in ev if e.get("event") == "task_end"]
looks = spec.get("looks") or []
done_all = st["tasks"].split("/")[0] == st["tasks"].split("/")[1]
print(json.dumps({"stamp": stamp, "status": "done" if done_all else "partial", "rc": int(rc), "job": job, "code": sha,
                  **st, "look_tables": sum(str(e.get("scene", "")).startswith("look:") for e in ends),
                  "looks": len(looks), "looks_dreamt": len({str(e.get("scene", "")).split(":")[1] for e in ends
                                                            if str(e.get("scene", "")).startswith("look:")}),
                  "newest_look": max((look_stamp(r) for r in looks), default=None),
                  "library_lines_before": int(before), "library_lines_after": int(after)}, indent=1))
EOF
rm -f "$N/current"  # (a job cut short by a reboot keeps `current`: the next night resumes it)
claim "idle (0 cores); last night $STAMP done $(date +%H:%M) (job $(basename "$JOB"), $((AFTER - BEFORE)) grips added)"
echo finished >> "$LOG"
