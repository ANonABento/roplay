#!/usr/bin/env bash
# Install / start / stop the procedural eyes (eyes.py) on the G2 voice board. Run on the Thor.
#
#   face.sh install   push eyes.py + roplay-face.service to the voice board
#   face.sh start     stop the vendor boot video (looping clip, ~0.9 core) and show our eyes
#   face.sh stop      stop our eyes and give the screen back to the vendor boot video
#   face.sh status    services + CPU of whatever drives the screen
#   face.sh test      cycle through the expressions (eyes must be running)
set -euo pipefail
VB=${VB:-10.42.0.111:5555}
DIR=/agibot/data/roplay
HERE=$(cd "$(dirname "$0")" && pwd)
adbs() { adb -s "$VB" shell "$@"; }

case "${1:-status}" in
  install)
    adb -s "$VB" push "$HERE/eyes.py" "$DIR/eyes.py" >/dev/null
    unit=$(mktemp)
    cat > "$unit" <<'EOF'
[Unit]
Description=RoPlay face (procedural eyes on the head screen, UDP 47800)
After=display-manager.service
Wants=display-manager.service
Conflicts=boot_video.service

[Service]
Environment=DISPLAY=:0
Environment=XAUTHORITY=/var/run/lightdm/root/:0
Environment=XDG_RUNTIME_DIR=/run/user/0
ExecStart=/usr/bin/python3 -u /agibot/data/roplay/eyes.py
Restart=always
RestartSec=2
User=root

[Install]
WantedBy=graphical.target
EOF
    adb -s "$VB" push "$unit" /etc/systemd/system/roplay-face.service >/dev/null  # adb shell + stdin never sees EOF
    rm -f "$unit"
    adbs "chmod 644 /etc/systemd/system/roplay-face.service; systemctl daemon-reload"
    echo "installed $DIR/eyes.py + roplay-face.service"
    ;;
  start)
    adbs "systemctl disable --now boot_video.service 2>/dev/null; systemctl enable --now roplay-face.service"
    echo "eyes on (vendor boot video disabled; 'face.sh stop' restores it)"
    ;;
  stop)
    adbs "systemctl disable --now roplay-face.service 2>/dev/null; systemctl enable --now boot_video.service"
    echo "eyes off, vendor boot video back"
    ;;
  status)
    adbs "systemctl is-active roplay-face.service boot_video.service | paste - - | sed 's/^/roplay-face, boot_video: /'; ps -eo pid,pcpu,rss,args | grep -E '[e]yes.py|[g]st-mpp|[X]org' | cut -c1-110"
    ;;
  test)
    python3 - <<'EOF'
import json, socket, time
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
send = lambda **m: s.sendto(json.dumps(m).encode(), ("10.42.0.111", 47800))
for st in ["listening", "thinking", "speaking", "idle"]:
    send(state=st); print(st)
    for k in range(30):
        if st in ("listening", "speaking"):
            send(level=abs(((k * 7) % 10) - 5) / 5)
        time.sleep(0.1)
for e in ["happy", "smile", "sorry", "surprised", "confused", "neutral"]:
    send(emotion=e, hold=3); print(e); time.sleep(2.5)
send(wink=True); print("wink")
EOF
    ;;
  *) echo "usage: $0 install|start|stop|status|test"; exit 2 ;;
esac
