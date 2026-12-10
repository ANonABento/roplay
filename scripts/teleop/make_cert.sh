#!/bin/sh
# A self-signed TLS certificate for the teleop page (WebXR only runs in a secure context: https, or localhost).
#
#   scripts/teleop/make_cert.sh [address ...]     # default: this machine's address on the local network
#
# Writes ~/roplay_data/teleop/tls/cert.pem and key.pem (outside the repo: a private key is never committed),
# valid 30 days, for the addresses given (the ones the headset will type) plus localhost. The headset's browser
# shows a warning once ("Your connection is not private"): Advanced -> Proceed. The traffic stays on the local
# network; the certificate only gives the page its secure context.
set -eu
DIR="${ROPLAY_TELEOP_TLS:-$HOME/roplay_data/teleop/tls}"
DAYS=30
mkdir -p "$DIR"
if [ "$#" -eq 0 ]; then
  ADDR="$(ipconfig getifaddr en0 2>/dev/null || hostname -I 2>/dev/null | awk '{print $1}' || true)"
  [ -n "$ADDR" ] || { echo "could not find this machine's address: pass it (make_cert.sh 192.168.1.20)"; exit 1; }
  set -- "$ADDR"
fi
SAN="DNS:localhost,IP:127.0.0.1"
for a in "$@"; do
  case "$a" in
    *[!0-9.]*) SAN="$SAN,DNS:$a" ;;
    *) SAN="$SAN,IP:$a" ;;
  esac
done
openssl req -x509 -newkey rsa:2048 -nodes -days "$DAYS" -subj "/CN=roplay-teleop" \
  -addext "subjectAltName=$SAN" -keyout "$DIR/key.pem" -out "$DIR/cert.pem" 2>/dev/null
chmod 600 "$DIR/key.pem"
echo "wrote $DIR/cert.pem and key.pem for: $SAN ($DAYS days)"
echo "run:  python scripts/teleop/teleop_session.py --source webxr --cert $DIR/cert.pem --key $DIR/key.pem --out <folder>"
echo "open: https://$1:8443/ in the headset's browser"
