#!/usr/bin/env bash
# The headset side of a Quest capture session, over adb (USB or `adb connect <quest-ip>:5555`).
#
#   scripts/capture/quest_adb.sh install path/to/RoPlayQuestRecorder.apk
#   scripts/capture/quest_adb.sh label "soup can" "pick and place" [operator] [notes]   # before each take
#   scripts/capture/quest_adb.sh config my_roplay_capture.json   # optional override of the defaults
#   scripts/capture/quest_adb.sh list                            # sessions on the headset
#   scripts/capture/quest_adb.sh pull data/quest_raw             # copy every session here (skips ones already pulled)
#   scripts/capture/quest_adb.sh convert data/quest_raw data/takes   # quest_to_v2s on each pulled session
#   scripts/capture/quest_adb.sh clean                           # delete sessions on the headset (asks first)
#   scripts/capture/quest_adb.sh log                             # follow the app's log lines
set -euo pipefail

PKG="${ROPLAY_QUEST_PKG:-com.roplay.questrecorder}"
DIR="/sdcard/Android/data/$PKG/files"
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-$HERE/../../.venv/bin/python}"
[ -x "$PY" ] || PY=python3

json_escape() { printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'; }

cmd="${1:-help}"
shift || true
case "$cmd" in
  install)
    adb install -r "$1"
    # permissions the app would otherwise ask for in the headset
    adb shell pm grant "$PKG" horizonos.permission.HEADSET_CAMERA 2>/dev/null || true
    adb shell pm grant "$PKG" android.permission.CAMERA 2>/dev/null || true
    adb shell pm grant "$PKG" com.oculus.permission.HAND_TRACKING 2>/dev/null || true
    adb shell pm grant "$PKG" com.oculus.permission.USE_SCENE 2>/dev/null || true
    ;;
  label)
    item="${1:?item}"; task="${2:?task}"; op="${3:-}"; notes="${4:-}"
    tmp="$(mktemp)"
    printf '{"item": "%s", "task": "%s", "operator_id": "%s", "notes": "%s"}\n' \
      "$(json_escape "$item")" "$(json_escape "$task")" "$(json_escape "$op")" "$(json_escape "$notes")" > "$tmp"
    adb push "$tmp" "$DIR/roplay_take.json" >/dev/null && rm -f "$tmp"
    echo "next take: $item / $task"
    ;;
  config)
    adb push "${1:?json file}" "$DIR/roplay_capture.json"
    ;;
  list)
    adb shell "ls -1 $DIR" | grep -E '^[0-9]{8}_[0-9]{6}$' || echo "(no sessions)"
    ;;
  pull)
    dest="${1:-data/quest_raw}"
    mkdir -p "$dest"
    for s in $(adb shell "ls -1 $DIR" | tr -d '\r' | grep -E '^[0-9]{8}_[0-9]{6}$'); do
      if [ -f "$dest/$s/roplay_session.json" ] && grep -q stopped_utc "$dest/$s/roplay_session.json" \
         && ! grep -q '"stopped_utc": ""' "$dest/$s/roplay_session.json"; then
        echo "have $s"; continue
      fi
      echo "pulling $s"
      adb pull "$DIR/$s" "$dest/" >/dev/null
    done
    ;;
  convert)
    src="${1:?raw dir}"; out="${2:?takes dir}"
    for s in "$src"/*/; do
      s="${s%/}"; n="$(basename "$s")"
      [ -f "$out/$n/take.json" ] && { echo "have $n"; continue; }
      "$PY" "$HERE/quest_to_v2s.py" "$s" --out "$out/$n" | tail -n 3
    done
    ;;
  clean)
    read -r -p "delete every session on the headset? [y/N] " a
    [ "$a" = y ] && adb shell "cd $DIR && rm -rf [0-9]*_[0-9]*"
    ;;
  log)
    adb logcat -s Unity:V RoPlayH264Encoder:V | grep --line-buffered -E 'RoPlay|RealityLog|RoPlayH264'
    ;;
  *)
    sed -n '2,13p' "$0"
    ;;
esac
