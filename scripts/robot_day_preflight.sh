#!/bin/bash
# Robot day preflight: READ-ONLY checks of the Mac and the Thor before the first real step.
# Nothing here moves the robot, writes on the Thor, starts or stops a service, or touches the gate.
#
#   scripts/robot_day_preflight.sh                # Mac + Thor, one PASS/FAIL/WARN/INFO line each
#   scripts/robot_day_preflight.sh --dry-run      # print the Thor-side script instead of running it
#   scripts/robot_day_preflight.sh --mac-only     # only the Mac-side lines (no ssh)
#   scripts/robot_day_preflight.sh --no-gdk       # skip the GDK read (cameras, battery, health, e-stop)
#   scripts/robot_day_preflight.sh --src ~/roplay_src   # check the old copy instead of ~/roplay_git (fallback)
#
# Exit 0 when nothing FAILs. WARN = look at it, not a blocker by itself. See docs/robot_day_runbook.md
# (step 0 and the preflight section) for what to do about each FAIL.
# Env: ROPLAY_THOR (agi@10.42.1.101), ROPLAY_KEY (~/.ssh/id_ed25519_personal), ROPLAY_BRANCH (g2-runtime).

T=${ROPLAY_THOR:-agi@10.42.1.101}
KEY=${ROPLAY_KEY:-$HOME/.ssh/id_ed25519_personal}
BRANCH=${ROPLAY_BRANCH:-g2-runtime}
SRC='~/roplay_git'
DRY=0 MAC_ONLY=0 GDK=1
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --mac-only) MAC_ONLY=1 ;;
    --no-gdk) GDK=0 ;;
    --src) SRC=$2; shift ;;
    -h|--help) sed -n 2,14p "$0"; exit 0 ;;
    *) echo "unknown option $1"; sed -n 2,14p "$0"; exit 2 ;;
  esac
  shift
done
SSH=(ssh -i "$KEY" -o BatchMode=yes -o ConnectTimeout=8 -o IdentitiesOnly=yes "$T")
REPO=$(cd "$(dirname "$0")/.." && pwd)
FAILS=0 WARNS=0
say() {  # say PASS|FAIL|WARN|INFO text
  printf '%-4s  %s\n' "$1" "$2"
  case "$1" in FAIL) FAILS=$((FAILS + 1)) ;; WARN) WARNS=$((WARNS + 1)) ;; esac
}

# ---------------------------------------------------------------- Mac side
echo "== Mac ($REPO)"
cd "$REPO" || exit 2
MAC_HEAD=$(git rev-parse HEAD)
MAC_BRANCH=$(git rev-parse --abbrev-ref HEAD)
[ "$MAC_BRANCH" = "$BRANCH" ] && say PASS "Mac on branch $BRANCH" || say FAIL "Mac on branch $MAC_BRANCH, expected $BRANCH"
say INFO "Mac HEAD $(git log --oneline -1 | cut -c1-100)"
DIRTY=$(GIT_OPTIONAL_LOCKS=0 git status --porcelain --untracked-files=no -- roplay configs scripts | wc -l | tr -d ' ')
[ "$DIRTY" = 0 ] && say PASS "Mac: no uncommitted edits in roplay/ configs/ scripts/" \
  || say WARN "Mac: $DIRTY uncommitted tracked edits in roplay/ configs/ scripts/ (they won't reach the Thor; commit or park them)"
PY="$REPO/.venv/bin/python"
if [ -x "$PY" ]; then
  TW=$("$PY" scripts/robot_day_twin_check.py 2>&1); rc=$?
  echo "$TW" | sed -E 's/^(PASS|FAIL)  /\1  mac twin: /'
  [ $rc = 0 ] || { FAILS=$((FAILS + 1)); echo "      (Mac twin not ready: python -m roplay.sim.g2_model rebuilds g2.xml; a pick rehearsal rebuilds the maps)"; }
else
  say FAIL "Mac venv missing: $PY"
fi
EYES=$HOME/.venvs/roplay-eyes/bin/python
if [ -x "$EYES" ]; then
  "$EYES" -c "import mlx_vlm.models.sam3.generate, mujoco, scipy" >/dev/null 2>&1 && say PASS "Mac eyes venv imports SAM 3 (mlx-vlm) + mujoco" \
    || say WARN "Mac eyes venv: 'import mlx_vlm.models.sam3.generate, mujoco, scipy' failed ($EYES)"
  EV=$("$EYES" -c "import mujoco; print(mujoco.__version__)" 2>/dev/null)
  say INFO "Mac eyes venv MuJoCo $EV: its twin build is data/twin/g2/mj$EV/ (separate from the main venv's since 0746f49)"
else
  say WARN "Mac eyes venv missing ($EYES): eyes_scene.py --grab can't run from this Mac"
fi
[ -r "$KEY" ] && say PASS "ssh key $KEY readable" || say FAIL "ssh key $KEY missing"

[ "$MAC_ONLY" = 1 ] && { echo "== $FAILS FAIL, $WARNS WARN (Mac only)"; [ "$FAILS" = 0 ]; exit $?; }

# ---------------------------------------------------------------- Thor side (one ssh, read-only)
# Everything below runs on the Thor as one function (stdin /dev/null, so no command can eat the script).
# It writes nothing: git with optional locks off, the twin check fed to python on stdin.
read -r -d '' REMOTE <<'EOF'
SRC=$1 BRANCH=$2 MAC_HEAD=$3 GDK=$4
eval SRC="$SRC"
say() { printf '%-4s  %s\n' "$1" "$2"; }
D=/data/roplay
export GIT_OPTIONAL_LOCKS=0
echo "== Thor ($(hostname), $(date '+%F %T'), $(uptime -p 2>/dev/null))"

# -- code
if git -C "$SRC" rev-parse --git-dir >/dev/null 2>&1; then
  H=$(git -C "$SRC" rev-parse HEAD); B=$(git -C "$SRC" rev-parse --abbrev-ref HEAD)
  [ "$B" = "$BRANCH" ] && say PASS "$SRC on branch $B" || say FAIL "$SRC on branch $B, expected $BRANCH"
  BARE=$(git -C $D/roplay.git rev-parse "refs/heads/$BRANCH" 2>/dev/null)
  [ "$BARE" = "$MAC_HEAD" ] && say PASS "bare repo $BRANCH = Mac HEAD (pushed)" \
    || say FAIL "bare repo $BRANCH is ${BARE:0:9}, Mac HEAD ${MAC_HEAD:0:9}: push from the Mac"
  [ "$H" = "$MAC_HEAD" ] && say PASS "$SRC HEAD = Mac HEAD (${H:0:9})" \
    || say FAIL "$SRC HEAD ${H:0:9} != Mac HEAD ${MAC_HEAD:0:9}: git -C $SRC pull --ff-only"
  N=$(git -C "$SRC" status --porcelain --untracked-files=no | wc -l)
  [ "$N" = 0 ] && say PASS "$SRC: no local edits to tracked files" \
    || say WARN "$SRC: $N local edits to tracked files (robot-only changes? commit them back first)"
elif [ -d "$SRC" ]; then
  say WARN "$SRC is a plain copy, not a git checkout (fallback mode): can't compare with the Mac"
else
  say FAIL "$SRC missing"
fi
for old in ~/roplay_src ~/roplay_g2; do
  [ -d "$old" ] && say INFO "fallback copy $old present (modified $(date -r "$old" '+%F %T'))" || say WARN "fallback copy $old missing"
done
if [ -d ~/roplay_src/roplay ] && [ -d "$SRC/roplay" ] && [ "$SRC" != "$(eval echo ~/roplay_src)" ]; then
  n=$(diff -rq -x __pycache__ -x '*.pyc' ~/roplay_src/roplay "$SRC/roplay" 2>/dev/null | wc -l)
  say INFO "roplay_src/roplay vs $SRC/roplay: $n files differ (step 0: check none are robot-only edits)"
fi
for p in "python -m roplay.runtime.g2.console.server" "roplay.runtime.g2.voice.run"; do
  pid=$(pgrep -f "$p" | head -1)
  [ -n "$pid" ] && say INFO "${p##*.} pid $pid runs from $(readlink /proc/$pid/cwd)"
done

# -- venvs and key imports (nice 19, the arm loop shares these cores)
chk() {  # chk <venv> <imports...>
  local v=$D/$1; shift
  if [ ! -x "$v/bin/python" ]; then say FAIL "venv $v missing"; return; fi
  if out=$(cd "$SRC" 2>/dev/null && source ~/app/env.sh ~/app >/dev/null 2>&1; timeout 120 nice -n 19 "$v/bin/python" -c "import $*" 2>&1); then
    say PASS "venv $1 imports $*"
  else
    say FAIL "venv $1: import $* failed: $(echo "$out" | tail -1 | cut -c1-160)"
  fi
}
chk venv "numpy, aiohttp, yaml, pydantic, agibot_gdk, roplay.runtime.g2.console.server, roplay.runtime.g2.voice.run"
chk venv "mujoco, mink, roplay.voice.table_live"   # table_live / RallyLive run the twin or RealG2 inside the voice process
chk brain-venv "numpy, mujoco, mink, agibot_gdk, roplay.runtime.g2.real_g2, roplay.runtime.g2.pick_place, roplay.sim.skills, roplay.rally.live"
for v in venv brain-venv; do  # TOPP-RA timing (roplay/motion/timing.py): the voice process times demo 1's moves too
  [ -x $D/$v/bin/python ] || continue
  if timeout 60 nice -n 19 $D/$v/bin/python -c "import toppra" >/dev/null 2>&1; then say PASS "venv $v imports toppra"
  else say WARN "venv $v has no toppra: moves are timed by the numpy fallback (same caps); pip install toppra==0.6.3 (user's OK)"; fi
done
[ -x $D/llm-venv/bin/python ] && say PASS "venv llm-venv present" || say WARN "venv llm-venv missing"

# -- twin model + reach maps (read-only check script; piped in, so it works before the pull too)
if [ ! -x $D/brain-venv/bin/python ]; then
  say FAIL "thor twin: no brain-venv, g2.xml / reach maps not checked"
else
  ( cd "$SRC" && twin_check timeout 300 nice -n 19 $D/brain-venv/bin/python - --repo "$SRC" 2>&1 ) \
    | sed -E 's/^(PASS|FAIL)  /\1  thor twin: /'
fi

# -- services
if systemctl --user is-active -q roplay-edgellm 2>/dev/null; then say PASS "Edge-LLM boot service active"; else say FAIL "Edge-LLM service roplay-edgellm not active (systemctl --user status roplay-edgellm)"; fi
env -u LD_LIBRARY_PATH curl -s --max-time 5 127.0.0.1:18090/v1/models | grep -q '"id"' \
  && say PASS "Edge-LLM answers on :18090" || say FAIL "Edge-LLM not answering on 127.0.0.1:18090 (still loading? tail $D/edgellm/serve.log)"
if pgrep -f "python -m roplay\.runtime\.g2\.console\.server" >/dev/null; then
  env -u LD_LIBRARY_PATH curl -s -o /dev/null --max-time 3 127.0.0.1:8790/ && say PASS "console up on :8790" || say FAIL "console process up but :8790 silent"
else
  say WARN "console not running (start it with scripts/console.sh from the Mac)"
fi
pgrep -f gdk_service >/dev/null && say PASS "gdk_service running" || say WARN "no process matching gdk_service (check the vendor stack)"
pgrep -f "roplay\.runtime\.g2\.voice\.run" >/dev/null && say INFO "voice loop running: $(pgrep -af 'roplay\.runtime\.g2\.voice\.run' | head -1 | cut -c1-160)" \
  || say INFO "voice loop not running"

# -- gate
G=$(cd "$SRC" 2>/dev/null && python3 roplay/runtime/g2/motion_gate.py status 2>&1 | tail -1)
case "$G" in
  OPEN*) say FAIL "motion gate is OPEN ($G): after a reboot /dev/shm is empty = OPEN; start the console (it comes up in START)" ;;
  STOP*|START*|PAUSE*) say PASS "motion gate closed: $G" ;;
  *) say WARN "motion gate state unreadable: $G" ;;
esac
[ -f $D/poses.json ] && python3 -c "import json,sys; d=json.load(open('$D/poses.json')); sys.exit(0 if 'default' in d else 1)" 2>/dev/null \
  && say PASS "start pose 'default' saved ($D/poses.json)" || say WARN "no 'default' start pose in $D/poses.json: START stays locked (home.py save default right after boot)"

# -- stray processes (anything that moves the robot or eats its cores)
STRAY=$(pgrep -af "pick_place|talk_table|go_station|drive\.py|home\.py|sim_calib_bench|stop_test|gpu_burn|gpu_gate|ee_nudge|grasp_bench|play_rally|play_rung0|shelf_reach|grade_twin|/data/roplay/jobs/" | grep -v -e pgrep -e "bash -s" | cut -c1-140)
[ -z "$STRAY" ] && say PASS "no stray motion / bench / agent-compute processes" \
  || { say FAIL "stray processes (stop them, or ask whose they are):"; echo "$STRAY" | sed 's/^/        /'; }
W=$(who | wc -l); say INFO "$W login sessions: $(who | awk '{print $1"@"$5}' | tr '\n' ' ')"

# -- resources
for m in / /data; do
  a=$(df -BG --output=avail "$m" | tail -1 | tr -dc 0-9)
  lim=$([ "$m" = / ] && echo 3 || echo 50)
  [ "${a:-0}" -ge "$lim" ] && say PASS "disk $m: ${a} GB free" || say FAIL "disk $m: ${a} GB free (< $lim GB)"
done
ma=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
[ "${ma:-0}" -ge 20 ] && say PASS "RAM: ${ma} GB available" || say WARN "RAM: only ${ma} GB available (Edge-LLM takes ~50 GB; SAM 3 + voice need room)"
if command -v nvidia-smi >/dev/null; then
  u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9)
  [ -n "$u" ] && { [ "$u" -le 30 ] && say PASS "GPU ${u}% busy" || say WARN "GPU ${u}% busy at idle (someone's job? see the stray line)"; }
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | sed 's/^/        gpu app: /'
fi
say INFO "load $(cut -d' ' -f1-3 /proc/loadavg)"
for d in a1 a3 a4 b2 calib eyes; do
  [ -d $D/$d ] && [ -w $D/$d ] && say PASS "$D/$d writable" || say WARN "$D/$d missing or not writable (scripts mkdir it; check ownership)"
done

# -- GDK read: cameras publishing, health, e-stops, battery (read-only calls, ~5 s)
if [ "$GDK" = 1 ]; then
  GO=$( source ~/app/env.sh ~/app >/dev/null 2>&1; cd "$SRC/roplay/runtime/g2" 2>/dev/null || cd ~/roplay_src/roplay/runtime/g2
    timeout 40 nice -n 10 python3 - <<'PY' 2>&1
import time
from g2common import gdk, health
def say(k, s): print(f"{k:<4}  {s}", flush=True)
with gdk() as g:
    cam, robot = g.Camera(), g.Robot()
    for name in ("kHeadColor", "kHeadDepth", "kHeadStereoLeft", "kHeadStereoRight", "kHandRightColor"):
        t = getattr(g.CameraType, name, None)
        if t is None:
            say("WARN", f"camera {name}: not in this GDK"); continue
        try:
            a = cam.get_latest_image(t, 2000); time.sleep(0.25); b = cam.get_latest_image(t, 2000)
            ok = a is not None and b is not None and b.timestamp_ns > a.timestamp_ns
            say("PASS" if ok else "FAIL", f"camera {name} publishing" + ("" if ok else " (no new frame in 0.25 s)"))
        except Exception as e:
            say("FAIL", f"camera {name}: {e!r}"[:160])
    bad = health(robot)
    say("PASS" if not bad else "FAIL", "robot health OK" if not bad else f"robot health: {'; '.join(bad)[:200]}")
    p = robot.get_chassis_power_state()
    bats = [x for x in getattr(p, "battery_states", ()) if hasattr(x, "battery_soc")]
    if bats:
        soc = sum(x.battery_soc for x in bats) / len(bats)
        say("PASS" if soc >= 40 else "WARN", f"battery {soc:.0f} %" + ("" if soc >= 40 else " (charge before driving; < 0 % cuts out)"))
    plug = int(getattr(p, "charge_plug_insert_state", -1))
    say("INFO", f"charger plugged: {plug} (must be 0 before B2 driving)")
    pedal = int(getattr(p, "emergency_stop_pedal_state", -1))
    say("INFO", f"e-stop pedal state: {pedal} (check by hand: the user presses and releases the e-stop once)")
PY
  ); rc=$?
  echo "$GO" | grep -E "^(PASS|FAIL|WARN|INFO) "
  [ $rc = 0 ] || say FAIL "GDK read failed or timed out, rc $rc (gdk_service up? another GDK client stuck?): $(echo "$GO" | grep -v -E "^(PASS|FAIL|WARN|INFO) " | tail -2 | tr '\n' ' ' | cut -c1-200)"
else
  say INFO "GDK read skipped (--no-gdk): cameras, health, battery not checked"
fi
EOF

stream() {  # the whole Thor-side script: the twin check as a here-doc function, then main
  echo "twin_check() { \"\$@\" <<'ROPLAY_PY_EOF'"
  cat "$REPO/scripts/robot_day_twin_check.py"
  echo "ROPLAY_PY_EOF"
  echo "}"
  echo "main() {"
  echo "$REMOTE"
  echo "}"
  printf 'main %q %q %q %q < /dev/null\n' "$SRC" "$BRANCH" "$MAC_HEAD" "$GDK"
}

if [ "$DRY" = 1 ]; then
  echo "== dry run: this is what 'ssh $T bash -s' would get (nothing sent)"
  stream
  echo "== $FAILS FAIL, $WARNS WARN (Mac only; Thor not contacted)"
  exit 0
fi

if ! "${SSH[@]}" true 2>/dev/null; then
  say FAIL "ssh to $T failed (cable / static IP 10.42.1.x on the Mac / key)"
  echo "== $FAILS FAIL, $WARNS WARN"; exit 1
fi
say PASS "ssh to $T"
OUT=$(stream | "${SSH[@]}" bash -s 2>&1)
echo "$OUT"
F=$(echo "$OUT" | grep -c '^FAIL'); Wn=$(echo "$OUT" | grep -c '^WARN')
FAILS=$((FAILS + F)) WARNS=$((WARNS + Wn))
echo "== $FAILS FAIL, $WARNS WARN"
[ "$FAILS" = 0 ]
