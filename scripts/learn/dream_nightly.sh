#!/bin/bash
# The nightly grip dream (docs/research/conveyor_saved_grips_1221.md section 9), run on THIS MAC by launchd:
# the day's robot looks Thor -> Mac -> Spark, a grip dream on them there overnight, the library back to the Mac.
#
#   dream_nightly.sh auto        # what launchd runs (01:30, 04:30, 06:45, 09:30): fetch a finished night, else start one
#   dream_nightly.sh pull        # only: copy the Thor's looks to the Mac (skipped while a robot session is on)
#   dream_nightly.sh start       # only: push looks + code to the Spark and start the dream there (ignores the window)
#   dream_nightly.sh fetch       # only: a finished night's library back to the Mac
#   dream_nightly.sh status      # the last nights, what is pending
#   dream_nightly.sh install     # copy these scripts to ~/roplay_data/dream_nightly/bin + load the launchd agent
#   dream_nightly.sh uninstall   # unload and remove the launchd agent (the data stays)
#
# OFF SWITCH: `touch ~/roplay_data/dream_nightly/OFF` (every run then only logs "OFF" and exits); rm it to turn back on.
# Or unload: launchctl bootout gui/$(id -u)/com.roplay.dream-nightly
#
# Rules it keeps (12-21): the Thor is read-only (one ssh for a busy check, then rsync of scene.yaml + the look's
# joints/result JSON only, niced, ionice idle, --bwlimit; never logs, keys, askpass, audio or sessions); skipped when a
# session looks active (console heartbeat or motion within 15 min, the gate open, a look running, a motion / eyes
# process, load > 2). The Spark: only ~/roplay-cb/grip/nightly + the roplay-cb library, 8 workers, claim file kept,
# no sudo, no crontab, never ~/roplay-4d; code goes by git bundle (never a push). The library lands in
# ~/roplay_data/grip_library/library.jsonl on the Mac only (syncing it to the Thor is the user's call).
# Overrides: ~/roplay_data/dream_nightly/config.env (REF, HOURS, WORKERS, TASKS, WINDOW_START/END, BWLIMIT, ...).
set -u
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin
H=$HOME/roplay_data/dream_nightly
[ -f "$H/config.env" ] && . "$H/config.env"
REPO=${REPO:-$HOME/roplay}                # the bundle's source checkout (read only: git bundle create)
REF=${REF:-dream-nightly}                 # the branch the Spark dreams with (g2-runtime once this is merged)
KEY=${KEY:-$HOME/.ssh/id_ed25519_personal}
THOR=${THOR:-agi@10.42.1.101}
THOR_EYES=${THOR_EYES:-/data/roplay/eyes}
SPARK=${SPARK:-rlwrld-us-spark01@100.126.216.113}
SN=${SN:-roplay-cb/grip/nightly}          # the Spark's folder (under ~)
SPARK_LIB=${SPARK_LIB:-roplay-cb/grip/data_out/grip_library/library.jsonl}
SPARK_BASE=${SPARK_BASE:-21d4e439}        # a commit the Spark's grip clone has (the first bundle's basis)
HOURS=${HOURS:-2.5}; WORKERS=${WORKERS:-8}; TASKS=${TASKS:-6000}
WINDOW_START=${WINDOW_START:-0}; WINDOW_END=${WINDOW_END:-7}   # local hours [start, end) a night may start in
BWLIMIT=${BWLIMIT:-4000}                  # KB/s off the Thor
LIBDIR=${LIBDIR:-$HOME/roplay_data/grip_library}
LABEL=com.roplay.dream-nightly
PLIST=$HOME/Library/LaunchAgents/$LABEL.plist
STATE=$H/state; LOGS=$H/logs; LOOKS=$H/looks
mkdir -p "$STATE" "$LOGS" "$LOOKS/thor" "$H/nights" "$H/tmp" "$LIBDIR"
SSH=(ssh -i "$KEY" -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=4)
LOG=$LOGS/$(date +%Y%m%d).log

log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

night() { date -v-8H +%Y%m%d; }  # the robot day a night belongs to (01:30 on the 22nd dreams the 21st's looks)

in_window() { local h; h=$((10#$(date +%H))); [ "$h" -ge "$WINDOW_START" ] && [ "$h" -lt "$WINDOW_END" ]; }

lock() {  # one run at a time; a lock older than 6 h is a dead run's
  if ! mkdir "$H/lock.d" 2>/dev/null; then
    if [ -n "$(find "$H/lock.d" -maxdepth 0 -mmin +360 2>/dev/null)" ]; then
      rm -f "$H/lock.d/pid"; rmdir "$H/lock.d" && mkdir "$H/lock.d" || exit 0
    else log "another run holds the lock: exit"; exit 0; fi
  fi
  echo $$ > "$H/lock.d/pid"
  trap 'rm -f "$H/lock.d/pid"; rmdir "$H/lock.d" 2>/dev/null' EXIT
}

# --- Thor -> Mac --------------------------------------------------------------------------------------------------
BUSY_CHECK='now=$(date +%s); b=""
for f in /dev/shm/roplay_motion_heartbeat /dev/shm/roplay_motion_active; do
  if [ -e "$f" ]; then a=$((now - $(stat -c %Y "$f"))); [ "$a" -lt 900 ] && b="$b $(basename "$f")=${a}s"; fi; done
[ -e /dev/shm/roplay_motion_heartbeat ] && [ ! -e /dev/shm/roplay_motion_stop ] && b="$b gate_open"
[ -e '"$THOR_EYES"'/looking.json ] && b="$b look_running"
p=$(pgrep -f "[p]ick_place|[h]ome\.py|[g]esture_player|[b]ase_move|[t]eleop|[r]ally|[p]ing_pong|[e]yes_scene\.py --local|[t]alk_table|[s]corecard|[r]eal_nav" | head -3 | tr "\n" " ")
[ -n "$p" ] && b="$b procs:$p"
l=$(cut -d" " -f1 /proc/loadavg); awk "BEGIN{exit !($l > 2.0)}" && b="$b load=$l"
echo "BUSY:$b"'

pull() {
  if ! "${SSH[@]}" -o ConnectTimeout=8 "$THOR" true 2>/dev/null; then
    log "pull: Thor $THOR not reachable (robot LAN?): skipped, dreaming on the looks already here"; return 1; fi
  local busy
  busy=$("${SSH[@]}" "$THOR" "$BUSY_CHECK" 2>/dev/null | grep '^BUSY:' | cut -c6-)
  if [ -n "${busy// /}" ]; then log "pull: a robot session looks active ($busy): skipped"; return 1; fi
  local f=(-a --timeout=120 --bwlimit="$BWLIMIT" --include='*/' --include='scene.yaml' --include='**/raw/look.json'
           --include='**/*_look/look.json' --include='**/*_look/result.json' --include='**/*_look/pose_tf.json'
           --exclude='*')
  local n0; n0=$(find "$LOOKS/thor" -name scene.yaml | wc -l | tr -d ' ')
  if ! rsync "${f[@]}" -e "${SSH[*]}" --rsync-path="ionice -c3 nice -n 19 rsync" "$THOR:$THOR_EYES/" "$LOOKS/thor/eyes/" >> "$LOG" 2>&1; then
    rsync "${f[@]}" -e "${SSH[*]}" --rsync-path="nice -n 19 rsync" "$THOR:$THOR_EYES/" "$LOOKS/thor/eyes/" >> "$LOG" 2>&1 \
      || { log "pull: rsync failed"; return 1; }
  fi
  log "pull: looks on the Mac $n0 -> $(find "$LOOKS/thor" -name scene.yaml | wc -l | tr -d ' ') (scene.yaml + joints only)"
}

# --- Mac -> Spark, start --------------------------------------------------------------------------------------------
spark_up() { "${SSH[@]}" "$SPARK" true 2>/dev/null; }

start() {
  spark_up || { log "start: Spark not reachable: skipped (retried at the next run)"; return 1; }
  local stamp since sha base
  stamp=$(night)_$(date +%H%M)
  since=$(cat "$STATE/last_look" 2>/dev/null || echo -)
  sha=$(git -C "$REPO" rev-parse --verify -q "$REF^{commit}") || { log "start: no $REF in $REPO"; return 1; }
  base=$(cat "$STATE/spark_has" 2>/dev/null || echo "$SPARK_BASE")
  "${SSH[@]}" "$SPARK" "mkdir -p ~/$SN/looks ~/$SN/logs" || return 1
  if [ "$sha" != "$(git -C "$REPO" rev-parse -q --verify "$base^{commit}")" ]; then
    rm -f "$H/tmp/nightly.bundle"
    if git -C "$REPO" merge-base --is-ancestor "$base" "$sha" 2>/dev/null; then
      git -C "$REPO" bundle create "$H/tmp/nightly.bundle" "$REF" "^$base" >> "$LOG" 2>&1
    else
      git -C "$REPO" bundle create "$H/tmp/nightly.bundle" "$REF" >> "$LOG" 2>&1
    fi || { log "start: bundle failed"; return 1; }
    rsync -a -e "${SSH[*]}" "$H/tmp/nightly.bundle" "$SPARK:$SN/incoming.bundle" >> "$LOG" 2>&1 || return 1
  fi
  rsync -a -e "${SSH[*]}" "$LOOKS/" "$SPARK:$SN/looks/" >> "$LOG" 2>&1 || { log "start: looks push failed"; return 1; }
  rsync -a -e "${SSH[*]}" "$(dirname "$0")/dream_nightly_spark.sh" "$SPARK:$SN/dream_nightly_spark.sh" >> "$LOG" 2>&1 || return 1
  # (only the detached command in the background, its fds all redirected: ssh returns at once)
  "${SSH[@]}" -n "$SPARK" "cd ~/$SN || exit 1; setsid nohup bash dream_nightly_spark.sh start '$since' '$HOURS' '$WORKERS' \
    '$TASKS' '$stamp' > logs/start_$stamp.out 2>&1 < /dev/null & exit 0" || { log "start: launch failed"; return 1; }
  echo "$stamp $(date +%s)" > "$STATE/pending"
  echo "$sha" > "$STATE/spark_has"
  touch "$STATE/started_$(night)"
  log "start: night $stamp on the Spark ($REF ${sha:0:8}, looks after ${since}, $WORKERS workers, ${HOURS} h cap)"
}

# --- Spark -> Mac ---------------------------------------------------------------------------------------------------
fetch() {
  [ -f "$STATE/pending" ] || return 0
  local stamp t0 st age
  read -r stamp t0 < "$STATE/pending"
  spark_up || { log "fetch: Spark not reachable: night $stamp left pending"; return 1; }
  st=$("${SSH[@]}" "$SPARK" "bash ~/$SN/dream_nightly_spark.sh status '$stamp'" 2>/dev/null)
  case "$(echo "$st" | head -n 1)" in
  RUNNING) log "fetch: night $stamp still dreaming"; return 0 ;;
  DONE)
    echo "$st" | tail -n +2 > "$H/nights/$stamp.json"
    rsync -a -e "${SSH[*]}" "$SPARK:$SPARK_LIB" "$SPARK:$SPARK_LIB.index.json" "$LIBDIR/" >> "$LOG" 2>&1 \
      || { log "fetch: library copy failed (retried at the next run)"; return 1; }
    local newest
    newest=$(/usr/bin/python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("newest_look") or "")' \
      "$H/nights/$stamp.json" 2>/dev/null)
    [ -n "$newest" ] && echo "$newest" > "$STATE/last_look"
    rm -f "$STATE/pending"
    log "fetch: night $stamp: $(tr -d '\n' < "$H/nights/$stamp.json" | cut -c1-600)"
    log "fetch: library -> $LIBDIR/$(basename "$SPARK_LIB") ($(wc -l < "$LIBDIR/$(basename "$SPARK_LIB")" | tr -d ' ') records)" ;;
  *)
    age=$(( $(date +%s) - t0 ))
    if [ "$age" -gt "$(awk "BEGIN{print int(($HOURS + 1.5) * 3600)}")" ]; then
      log "fetch: night $stamp never finished (Spark rebooted?): dropped; the Spark resumes its job at the next start"
      rm -f "$STATE/pending"
    else log "fetch: night $stamp not started yet on the Spark"; fi ;;
  esac
}

status() {
  [ -f "$H/OFF" ] && echo "OFF (rm $H/OFF to turn back on)"
  launchctl print "gui/$(id -u)/$LABEL" > /dev/null 2>&1 && echo "launchd: $LABEL loaded ($PLIST)" || echo "launchd: not loaded"
  echo "pending: $(cat "$STATE/pending" 2>/dev/null || echo none); last look dreamt: $(cat "$STATE/last_look" 2>/dev/null || echo none)"
  echo "looks on the Mac: $(find "$LOOKS" -name scene.yaml | wc -l | tr -d ' ')"
  ls -1t "$H/nights" 2>/dev/null | head -n 5 | while read -r f; do echo "night $f: $(tr -d '\n ' < "$H/nights/$f" | cut -c1-300)"; done
  tail -n 5 "$LOG" 2>/dev/null
}

install() {
  mkdir -p "$H/bin" "$(dirname "$PLIST")"
  cp "$(dirname "$0")/dream_nightly.sh" "$(dirname "$0")/dream_nightly_spark.sh" "$H/bin/"
  chmod +x "$H/bin/"*.sh
  cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array><string>/bin/bash</string><string>$H/bin/dream_nightly.sh</string><string>auto</string></array>
  <key>StartCalendarInterval</key>
  <array>
    <dict><key>Hour</key><integer>1</integer><key>Minute</key><integer>30</integer></dict>
    <dict><key>Hour</key><integer>4</integer><key>Minute</key><integer>30</integer></dict>
    <dict><key>Hour</key><integer>6</integer><key>Minute</key><integer>45</integer></dict>
    <dict><key>Hour</key><integer>9</integer><key>Minute</key><integer>30</integer></dict>
  </array>
  <key>StandardOutPath</key><string>$LOGS/launchd.out</string>
  <key>StandardErrorPath</key><string>$LOGS/launchd.out</string>
  <key>LowPriorityIO</key><true/>
  <key>Nice</key><integer>10</integer>
</dict>
</plist>
EOF
  launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null
  launchctl bootstrap "gui/$(id -u)" "$PLIST" && echo "installed: $PLIST (runs $H/bin/dream_nightly.sh auto)"
}

uninstall() {
  launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null
  rm -f "$PLIST"
  echo "unloaded and removed $PLIST (data in $H kept)"
}

case "${1:-}" in
auto)
  if [ -f "$H/OFF" ]; then log "OFF ($H/OFF): nothing done"; exit 0; fi
  lock
  fetch
  if [ ! -f "$STATE/pending" ] && in_window && [ ! -f "$STATE/started_$(night)" ]; then
    pull
    start
  fi ;;
pull) lock; pull ;;
thor-busy) "${SSH[@]}" "$THOR" "$BUSY_CHECK" ;;  # (read only: what the pull's busy check sees now)
start) lock; fetch; if [ -f "$STATE/pending" ]; then log "start: night $(cut -d' ' -f1 "$STATE/pending") still pending"; else start; fi ;;
fetch) lock; fetch ;;
status) status ;;
install) install ;;
uninstall) uninstall ;;
*) sed -n 2,23p "$0"; exit 2 ;;
esac
