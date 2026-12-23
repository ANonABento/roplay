#!/bin/bash
# On the Thor: start | stop | restart | status the operator console in the background.
#   bash roplay/runtime/g2/console/console.sh restart     # extra args go to server.py (--start-pose ...)
#   bash roplay/runtime/g2/console/console.sh install | uninstall | service-test [--crash]   # the boot service
# From the laptop, scripts/console.sh does this over ssh, opens the tunnel and the page.
# Boot service (12-16): the user unit roplay-console.service runs `serve` from ~/roplay_git at boot. Once it is
# installed, start / stop / restart go through it (systemctl --user), so a hand start and the service never fight
# over the port. A start with extra args or ROPLAY_SKILL_CMD from this copy is still a hand start (the service is
# stopped until the next plain restart or the next boot), and so is any start from another copy (~/roplay_src).
# nice 5 on the ssh cores (11-13) like the voice stack: motion gets the CPU first. Output appends to
# $ROPLAY_DATA/console.log. setsid: a dropped ssh connection can't take a hand-started console down.
SRC=$(cd "$(dirname "$0")/../../../.." && pwd)
DATA=${ROPLAY_DATA:-/data/roplay} PORT=${ROPLAY_CONSOLE_PORT:-8790}
LOG=$DATA/console.log PAT="python -m roplay\.runtime\.g2\.console\.server"
UNIT=roplay-console UDIR=$HOME/.config/systemd/user UNIT_SRC=$SRC/roplay/runtime/g2/console/roplay-console.service
SERVICE_ROOT=$HOME/roplay_git  # the unit's WorkingDirectory / ExecStart (%h/roplay_git)
running() { pgrep -f "$PAT" >/dev/null; }
pid() { pgrep -f "$PAT" | head -1; }
unit_on() { systemctl --user is-enabled -q "$UNIT" 2>/dev/null; }
unit_active() { systemctl --user is-active -q "$UNIT" 2>/dev/null; }
from_service_root() { [ "$SRC" = "$(cd "$SERVICE_ROOT" 2>/dev/null && pwd -P)" ] || [ "$SRC" = "$SERVICE_ROOT" ]; }
wait_up() {  # up when it answers (~1 s; the service's first start can take a little longer)
  for _ in $(seq 80); do
    curl -s -o /dev/null --max-time 1 "http://127.0.0.1:$PORT/" && { echo "console up on 127.0.0.1:$PORT (pid $(pid)$1), log $LOG"; return 0; }
    sleep 0.1
  done
  echo "console failed to start; last log lines:"; tail -n 15 "$LOG"
  unit_active || unit_on && systemctl --user status "$UNIT" --no-pager 2>/dev/null | head -5
  return 1
}
stop() { unit_active && systemctl --user stop "$UNIT"
         pkill -f "$PAT" 2>/dev/null
         for _ in $(seq 30); do running || return 0; sleep 0.1; done
         pkill -9 -f "$PAT" 2>/dev/null; true; }
start() {
  if running; then echo "console already running (pid $(pid))"; return 0; fi
  if unit_on && from_service_root && [ $# = 0 ] && [ -z "$ROPLAY_SKILL_CMD" ]; then
    systemctl --user start "$UNIT" || return 1
    wait_up ", boot service $UNIT"; return
  fi
  if unit_on; then
    echo "note: a hand start ($([ $# -gt 0 ] && echo "args: $*" || { [ -n "$ROPLAY_SKILL_CMD" ] && echo "ROPLAY_SKILL_CMD set" || echo "from $SRC, not $SERVICE_ROOT"; })):" \
         "the boot service stays stopped until the next plain restart or boot"
  fi
  cd "$SRC" || exit 1
  setsid nohup nice -n 5 "$DATA/venv/bin/python" -m roplay.runtime.g2.console.server "$@" >> "$LOG" 2>&1 < /dev/null &
  wait_up
}
serve() {  # foreground: what the boot service runs (exec: the unit's main pid is the server itself)
  cd "$SRC" || exit 1
  echo "== $(date '+%F %T') console started by the boot service $UNIT ($(git -C "$SRC" log -1 --format=%h 2>/dev/null))" >> "$LOG"
  exec "$DATA/venv/bin/python" -m roplay.runtime.g2.console.server "$@" >> "$LOG" 2>&1 < /dev/null
}
linger() { loginctl show-user "$(id -un)" -p Linger --value 2>/dev/null; }
install_unit() {
  from_service_root || { echo "install from $SERVICE_ROOT (the unit runs that checkout), not $SRC"; return 2; }
  [ "$(linger)" = yes ] || echo "WARNING: linger is '$(linger)': user services won't start at boot (sudo loginctl enable-linger $(id -un))"
  mkdir -p "$UDIR" && cp "$UNIT_SRC" "$UDIR/$UNIT.service" || return 1
  systemctl --user daemon-reload && systemctl --user enable "$UNIT" || return 1
  stop; start || return 1
  service_test
}
uninstall_unit() {
  systemctl --user disable --now "$UNIT" 2>/dev/null; rm -f "$UDIR/$UNIT.service"; systemctl --user daemon-reload
  echo "boot service removed; starting the console by hand"; start
}
service_test() {  # read-only, plus --crash: kill -9 the server and expect the service to bring it back
  local f=0 p m g
  ok() { echo "PASS  $*"; }; no() { echo "FAIL  $*"; f=$((f + 1)); }
  [ -f "$UDIR/$UNIT.service" ] && { cmp -s "$UDIR/$UNIT.service" "$UNIT_SRC" && ok "unit file installed, same as the repo's" \
    || no "installed unit differs from $UNIT_SRC: bash $0 install"; } || no "unit file not installed: bash $0 install"
  unit_on && ok "enabled (starts at boot)" || no "not enabled: bash $0 install"
  [ "$(linger)" = yes ] && ok "linger on (user services start at boot, no login needed)" || no "linger '$(linger)': sudo loginctl enable-linger $(id -un)"
  m=$(systemctl --user show -p MainPID --value "$UNIT" 2>/dev/null); p=$(pid)
  unit_active && [ -n "$p" ] && [ "$m" = "$p" ] && ok "active, main pid $m is the console server" \
    || no "service $(systemctl --user is-active "$UNIT" 2>/dev/null), main pid '$m', console pid '${p:-none}' (a hand start? bash $0 restart)"
  curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$PORT/" && ok "answers on 127.0.0.1:$PORT" || no "no answer on :$PORT"
  g=$(python3 "$SRC/roplay/runtime/g2/motion_gate.py" status 2>&1 | tail -1)
  case "$g" in START*|STOP*|PAUSE*) ok "motion gate closed: $g" ;; *) no "motion gate: $g" ;; esac
  if [ "$1" = --crash ]; then
    case "$g" in START*|STOP*) ;; *) no "crash test refused: the gate is '$g' (only with nothing running)"; echo "== $f FAIL"; return 1 ;; esac
    kill -9 "$m" 2>/dev/null && echo "      killed $m (SIGKILL); Restart=on-failure brings it back after RestartSec=5"
    for _ in $(seq 200); do p=$(pid); [ -n "$p" ] && [ "$p" != "$m" ] && curl -s -o /dev/null --max-time 1 "http://127.0.0.1:$PORT/" && break; sleep 0.1; done
    [ -n "$p" ] && [ "$p" != "$m" ] && ok "came back as pid $p" || no "did not come back in 20 s (journalctl --user -u $UNIT)"
  fi
  echo "== $f FAIL"; [ $f = 0 ]
}
case "${1:-start}" in
  start) start "${@:2}" ;;
  stop) stop; echo "console stopped$(unit_on && echo " (boot service enabled: it starts again at boot or on start)")" ;;
  restart) stop; start "${@:2}" ;;
  serve) serve "${@:2}" ;;
  install) install_unit ;;
  uninstall) uninstall_unit ;;
  service-test) service_test "$2" ;;
  status)
    if running; then ps -o pid,etime,ni,rss,pcpu,cmd -p "$(pid)"; else echo "console not running"; fi
    if unit_on; then echo "boot service $UNIT: enabled, $(systemctl --user is-active "$UNIT" 2>/dev/null) (main pid $(systemctl --user show -p MainPID --value "$UNIT" 2>/dev/null))"
    else echo "boot service $UNIT: not installed (bash $0 install)"; fi
    python3 "$SRC/roplay/runtime/g2/motion_gate.py" status | tail -1
    tail -n "${2:-5}" "$LOG" ;;
  *) sed -n 2,4p "$0"; exit 2 ;;
esac
