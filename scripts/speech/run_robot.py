"""Play the playback set from this Mac's speakers while the G2 records (audio only; nothing on the robot moves).

    python scripts/speech/run_robot.py --pb ~/roplay_data/speech/playback --plan pilot --levels 100 80 60 45 30
    python scripts/speech/run_robot.py --pb ~/roplay_data/speech/playback --plan full --levels 80 60 30

Output: the Mac's default output device (12-18: a Beats Pill on Bluetooth, which adds 100-300 ms latency; alignment
comes from the chirps, never from the play start). Each block refuses to start if the device is not --device.

Per block: a busy check on the Thor (any roplay voice / nav / rally / console process -> stop), then the Thor
recorder (thor_rec.py in ~/speech_rec_1218, started over ssh), 3 s for its subscription to come up, the Mac's output
volume set (osascript), afplay the block, wait for the recorder. The Mac's volume is put back at the end.
Recordings stay on the Thor in ~/speech_rec_1218/rec/ until fetched (--fetch DIR rsyncs them here).
Plans:
  pilot  pilot at each --levels volume (the level ladder check)
  full   s4_silence, s1_levels at each level, s2_babble, s3_overlap (+ robot talking), s4_robot (robot only),
         s5_test, s5_test_noisy
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

SSH = ["ssh", "-i", str(Path.home() / ".ssh/id_ed25519_personal"), "-o", "BatchMode=yes", "agi@10.42.1.101"]
ENV = "source ~/roplay_git/roplay/runtime/g2/voice/env.sh >/dev/null 2>&1"
BUSY = r"pgrep -af 'roplay|run\.py|console\.py|rally|nav_|voice' | grep -v -e pgrep -e speech_rec -e thor_rec -e trtedge -e 'bash -c' || true"


def sh(cmd, **kw):
    return subprocess.run(SSH + [cmd], capture_output=True, text=True, **kw)


def busy() -> str:
    return sh(BUSY, timeout=30).stdout.strip()


def output_device() -> str:
    """The Mac's default output device name (system_profiler)."""
    out = subprocess.run(["system_profiler", "SPAudioDataType", "-json"], capture_output=True, text=True).stdout
    for it in json.loads(out or "{}").get("SPAudioDataType", []):
        for x in it.get("_items", []):
            if x.get("coreaudio_default_audio_output_device") == "spaudio_yes":
                return x.get("_name", "?")
    return "?"


def volume(v=None):
    if v is None:
        return int(subprocess.run(["osascript", "-e", "output volume of (get volume settings)"],
                                  capture_output=True, text=True).stdout.strip() or 50)
    subprocess.run(["osascript", "-e", f"set volume output volume {int(v)}"], check=True)
    return v


def play_block(pb: Path, block: str, tag: str, vol: int, robot: bool, log: list, want_device: str = ""):
    meta = json.load(open(pb / f"{block}.json"))
    dev = output_device()
    if want_device and want_device.lower() not in dev.lower():
        raise SystemExit(f"output device is {dev!r}, not {want_device!r}: stopping before {tag} (never record through "
                         "the built-in speakers)")
    b = busy()
    if b:
        raise SystemExit(f"robot busy, stopping before {tag}:\n{b}")
    secs = meta["seconds"] + 6
    cmd = f"cd ~/speech_rec_1218 && {ENV} && nice -n 5 python3 thor_rec.py --seconds {secs:.1f} --out rec/{tag}"
    if robot:
        cmd += " --robot-lines robot"
    print(f"[{time.strftime('%H:%M:%S')}] {tag}: {block} at volume {vol}, {meta['seconds'] / 60:.1f} min"
          f"{' + robot talking' if robot else ''}", flush=True)
    t_rec = time.time()
    p = subprocess.Popen(SSH + [cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    time.sleep(3.0)
    volume(vol)
    t_play = time.time()
    subprocess.run(["afplay", str(pb / f"{block}.wav")], check=True)
    out, err = p.communicate(timeout=120)
    res = json.loads(out.strip().splitlines()[-1]) if out.strip() else {"error": err[-500:]}
    entry = dict(tag=tag, block=block, volume=vol, robot=robot, device=dev, t_rec_start=t_rec, t_play=t_play, thor=res)
    log.append(entry)
    print("   ", res, flush=True)
    return entry


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pb", default=str(Path.home() / "roplay_data/speech/playback"))
    ap.add_argument("--plan", default="pilot")
    ap.add_argument("--levels", type=int, nargs="+", default=[100, 70, 45])
    ap.add_argument("--blocks", nargs="*", help="only these tags (full plan)")
    ap.add_argument("--device", default="Beats Pill", help="refuse to play unless the default output matches ('' = any)")
    a = ap.parse_args()
    pb = Path(a.pb)
    v0 = volume()
    log = []
    hi = a.levels[0]
    mid = a.levels[len(a.levels) // 2]
    if a.plan == "pilot":
        plan = [("pilot", f"pilot_v{v}", v, False) for v in a.levels]
    else:
        plan = [("s4_silence", "s4_silence", hi, False)]
        plan += [("s1_levels", f"s1_l{i + 1}_v{v}", v, False) for i, v in enumerate(a.levels)]
        plan += [("s2_babble", f"s2_babble_v{hi}", hi, False), ("s3_overlap", f"s3_overlap_v{hi}", hi, True),
                 ("s4_robot", "s4_robot", hi, True), ("s5_test", f"s5_test_v{hi}", hi, False),
                 ("s5_test_noisy", f"s5_test_noisy_v{hi}", hi, False)]
        if (pb / "s6_mixed.wav").exists():  # playback.py --extra
            plan.append(("s6_mixed", f"s6_mixed_v{hi}", hi, False))
        if a.blocks:
            plan = [x for x in plan if x[1] in a.blocks or x[0] in a.blocks]
    logp = pb / f"runlog_{a.plan}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    try:
        for block, tag, vol, robot in plan:
            play_block(pb, block, tag, vol, robot, log, a.device)
            json.dump(log, open(logp, "w"), indent=1)
    finally:
        volume(v0)
        json.dump(log, open(logp, "w"), indent=1)
    print("log:", logp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
