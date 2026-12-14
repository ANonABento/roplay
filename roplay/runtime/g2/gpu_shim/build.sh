#!/bin/bash
# Build the Thor GPU-render shim (12-08): AgiBot's DT disables the display engine, so the driver reports the GPU as
# "iGPU only" and NVIDIA EGL lists no devices (MuJoCo falls back to Mesa llvmpipe on the CPU). socshim.c rewrites that
# one RM reply (SOC_TYPE iGPU -> display+iGPU) inside the process it is preloaded into. Only offscreen EGL is used.
# Proper fix: AgiBot enables display@8808c00000 in the DTB (then delete this). Output: $ROPLAY_DATA/lib/socshim.so
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${ROPLAY_DATA:-/data/roplay}/lib
mkdir -p "$OUT"
gcc -O2 -shared -fPIC -o "$OUT/socshim.so.tmp" "$HERE/socshim.c" -ldl
mv "$OUT/socshim.so.tmp" "$OUT/socshim.so"
echo "built $OUT/socshim.so"
