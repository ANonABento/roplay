#!/bin/bash
# From the laptop: bring up the operator console on the Thor and open it.
#   scripts/console.sh            # (re)start it on the Thor, open the ssh tunnel if needed, open the page
#   scripts/console.sh stop | status | log | beater   (beater: (re)start only the heartbeat helper)
#   scripts/console.sh install | uninstall | service-test [--crash]   # the Thor's boot service roplay-console (12-16)
# NO_OPEN=1 skips opening the browser. The Thor side is roplay/runtime/g2/console/console.sh; it runs
# the code already in $ROPLAY_THOR_ROOT there (default ~/roplay_git, the git checkout: update it with
# `git push` to the Thor's bare repo + `git -C ~/roplay_git pull --ff-only`; this doesn't copy code over.
# ~/roplay_src is the old 12-02 plain copy, kept only as a fallback: ROPLAY_THOR_ROOT=~/roplay_src).
T=${ROPLAY_THOR:-agi@10.42.1.101} PORT=${ROPLAY_CONSOLE_PORT:-8790}
K=(-i "$HOME/.ssh/id_ed25519_personal" -o BatchMode=yes -o ConnectTimeout=8)
ROOT=${ROPLAY_THOR_ROOT:-"~/roplay_git"}; ROOT=${ROOT/#$HOME/\~}  # "~" stays for the Thor (a Mac-expanded home is mapped back)
R="bash $ROOT/roplay/runtime/g2/console/console.sh"
# the Library's Play on robot needs a robot skill player on the console (console/bench.py): set it here, e.g.
#   ROPLAY_SKILL_CMD='bash ~/roplay_git/roplay/runtime/g2/gesture_play.sh' scripts/console.sh
[ -n "$ROPLAY_SKILL_CMD" ] && R="ROPLAY_SKILL_CMD=$(printf %q "$ROPLAY_SKILL_CMD") $R"
URL=http://127.0.0.1:$PORT/
# the heartbeat helper (scripts/console_beater.py, user 12-15): beats the dead-man whatever the browser does to a
# hidden tab; the robot counts it only while a console page was heard in the last 3 s
BDIR="$HOME/.cache/roplay"; BPID="$BDIR/console_beater.pid"; BLOG="$BDIR/console_beater.log"
BPY="$(cd "$(dirname "$0")/.." && pwd)/.venv/bin/python"; [ -x "$BPY" ] || BPY=python3
beater_up() {
  mkdir -p "$BDIR"
  if [ -f "$BPID" ] && kill -0 "$(cat "$BPID")" 2>/dev/null; then echo "heartbeat helper running (pid $(cat "$BPID"))"; return; fi
  # caffeinate -i: macOS doesn't nap the process (App Nap / Low Power Mode timer coalescing)
  nohup caffeinate -i "$BPY" "$(dirname "$0")/console_beater.py" --url "ws://127.0.0.1:$PORT/hb" >>"$BLOG" 2>&1 &
  echo $! >"$BPID"; echo "heartbeat helper started (pid $!, log $BLOG)"
}
beater_stop() { [ -f "$BPID" ] && kill "$(cat "$BPID")" 2>/dev/null && echo "heartbeat helper stopped"; rm -f "$BPID"; }
case "${1:-up}" in
  up)
    ssh "${K[@]}" "$T" "$R restart ${*:2}" || exit 1
    # the warm voice process (one process, a session after another: voice/warm.py) outlives a console restart and keeps
    # the code it started with (robot 12-12: a fix deployed at 12:50 never ran in the 12:40 process). Older than the
    # checkout's last commit: stop it, so the next Start session loads the deployed code.
    ssh "${K[@]}" "$T" "cd $ROOT && head=\$(git log -1 --format=%ct) && for p in \$(pgrep -f 'roplay.runtime.g2.voice.run loop'); do
      if [ \$(stat -c %Y /proc/\$p) -lt \$head ]; then echo \"voice process \$p is older than the deployed code: stopping it (Start session loads the new code)\";
      bash $ROOT/roplay/runtime/g2/voice/live.sh stop >/dev/null 2>&1; break; fi; done" || true
    if ! curl -s -o /dev/null --max-time 2 "$URL"; then  # no tunnel yet (one may already ride an open ssh connection)
      # aes128-gcm: the Thor's ARM crypto does it in hardware (0.9 % of a core at 5 MB/s of camera frames vs 1.5 % chacha20)
      ssh "${K[@]}" -c aes128-gcm@openssh.com,chacha20-poly1305@openssh.com -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 \
        -f -N -L "$PORT:127.0.0.1:$PORT" "$T" || exit 1
    fi
    curl -s -o /dev/null --max-time 3 "$URL" || { echo "tunnel up but no answer on $URL"; exit 1; }
    echo "console at $URL"
    beater_up
    # Chrome, not the default browser (12-15: Firefox, the Mac's default, throttled the console's heartbeat worker in a
    # background tab -- 3.2 s gaps, two runs stopped by the 0.5 s dead-man). ROPLAY_BROWSER picks another app.
    [ -n "$NO_OPEN" ] || open -a "${ROPLAY_BROWSER:-Google Chrome}" "$URL" 2>/dev/null || open "$URL" ;;
  stop) beater_stop; ssh "${K[@]}" "$T" "$R stop" ;;
  beater) beater_up ;;
  status)
    ssh "${K[@]}" "$T" "$R status ${2:-}"
    curl -s -o /dev/null --max-time 2 "$URL" && echo "tunnel: $URL answers" || echo "tunnel: no answer on $URL"
    { [ -f "$BPID" ] && kill -0 "$(cat "$BPID")" 2>/dev/null && echo "heartbeat helper: pid $(cat "$BPID"); $(tail -n 1 "$BLOG")"; } || echo "heartbeat helper: not running" ;;
  log) ssh "${K[@]}" "$T" "tail -n 50 -f /data/roplay/console.log" ;;
  # the boot service (roplay/runtime/g2/console/roplay-console.service): once installed, `up` restarts the console
  # through it (so it loads the deployed code); after a Thor reboot the console is already up, the gate in START
  install|uninstall|service-test) ssh "${K[@]}" "$T" "$R $*" ;;
  *) sed -n 2,7p "$0"; exit 2 ;;
esac
