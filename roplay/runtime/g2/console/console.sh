#!/bin/bash
# On the Thor: start | stop | restart | status the operator console in the background.
#   bash roplay/runtime/g2/console/console.sh restart     # extra args go to server.py (--start-pose ...)
# From the laptop, scripts/console.sh does this over ssh, opens the tunnel and the page.
# nice 5 on the ssh cores (11-13) like the voice stack: motion gets the CPU first. Output appends to
# $ROPLAY_DATA/console.log. setsid: a dropped ssh connection can't take it down.
SRC=$(cd "$(dirname "$0")/../../../.." && pwd)
DATA=${ROPLAY_DATA:-/data/roplay} PORT=${ROPLAY_CONSOLE_PORT:-8790}
LOG=$DATA/console.log PAT="python -m roplay\.runtime\.g2\.console\.server"
running() { pgrep -f "$PAT" >/dev/null; }
stop() { pkill -f "$PAT" 2>/dev/null
         for _ in $(seq 30); do running || return 0; sleep 0.1; done
         pkill -9 -f "$PAT" 2>/dev/null; true; }
start() {
  if running; then echo "console already running (pid $(pgrep -f "$PAT" | head -1))"; return 0; fi
  cd "$SRC" || exit 1
  setsid nohup nice -n 5 "$DATA/venv/bin/python" -m roplay.runtime.g2.console.server "$@" >> "$LOG" 2>&1 < /dev/null &
  for _ in $(seq 50); do  # up when it answers (~1 s)
    curl -s -o /dev/null --max-time 1 "http://127.0.0.1:$PORT/" && { echo "console up on 127.0.0.1:$PORT (pid $(pgrep -f "$PAT" | head -1)), log $LOG"; return 0; }
    running || break; sleep 0.1
  done
  echo "console failed to start; last log lines:"; tail -n 15 "$LOG"; return 1
}
case "${1:-start}" in
  start) start "${@:2}" ;;
  stop) stop; echo "console stopped" ;;
  restart) stop; start "${@:2}" ;;
  status)
    if running; then ps -o pid,etime,ni,rss,pcpu,cmd -p "$(pgrep -f "$PAT" | head -1)"; else echo "console not running"; fi
    python3 "$SRC/roplay/runtime/g2/motion_gate.py" status | tail -1
    tail -n "${2:-5}" "$LOG" ;;
  *) sed -n 2,6p "$0"; exit 2 ;;
esac
