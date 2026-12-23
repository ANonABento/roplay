#!/bin/bash
# One log per voice session, kept (sourced by live.sh; tests run it on its own):
#   new_session_log <live.log path> [keep]
# makes $DIR/logs/live_<start>.log and live_<start>.out (stdout/stderr: crash tracebacks), points
# <live.log> and <live.out> at them (links: the console tails live.log and reads live.out for a crash
# line), <live.log>.prev at the session before, keeps the newest [keep] (30) sessions, and prints the
# two paths: "<log> <out>". Until 12-05 live.out was overwritten at every start, so a failed
# session's error was lost on the next try.
new_session_log() {
  local log=$1 keep=${2:-30}
  local dir logs out stamp slog sout n=0
  dir=$(dirname "$log"); logs=$dir/logs; out=${log%.log}.out
  mkdir -p "$logs" || return 1
  # the old layout (plain files overwritten at each start): keep them as a session of their own
  if [ -f "$log" ] && [ ! -L "$log" ]; then mv -f "$log" "$logs/live_$(date -r "$log" +%Y%m%d_%H%M%S).log"; fi
  if [ -f "$out" ] && [ ! -L "$out" ]; then mv -f "$out" "$logs/live_$(date -r "$out" +%Y%m%d_%H%M%S).out"; fi
  [ -L "$log" ] && ln -sfn "$(readlink "$log")" "$log.prev"
  stamp=$(date +%Y%m%d_%H%M%S)
  while [ -e "$logs/live_$stamp.log" ]; do n=$((n + 1)); stamp=$(date +%Y%m%d_%H%M%S)_$n; done  # two starts in a second
  slog=$logs/live_$stamp.log; sout=$logs/live_$stamp.out
  : > "$slog"; : > "$sout"
  ln -sfn "$slog" "$log"; ln -sfn "$sout" "$out"
  # the newest $keep sessions: each one's log, its rotated parts (.log.1 ...) and its .out
  ls -1 "$logs"/live_*.log 2>/dev/null | sort -r | tail -n +$((keep + 1)) | while read -r f; do  # names: start times
    rm -f "$f" "$f".[0-9] "${f%.log}.out"; done
  echo "$slog $sout"
}
