"""S0 -- speak: our TTS on the Thor -> WAV -> voice board -> G2 speaker.

The vendor play_tts needs AgiBot's cloud (dead on our robot); play_audio works for files that sit
on the voice board under /agibot/data/var/hal_audio/file/, which we reach with adb.

    python3 say.py "Hi! I'm ready to take your order."
"""

import argparse
import os
import subprocess
import time
import wave

import numpy as np

VOICE_DIR = os.path.expanduser("~/roplay_data/voice")
PIPER = os.path.join(VOICE_DIR, "piper", "piper")
BOARD = "10.42.0.111:5555"
BOARD_DIR = "/agibot/data/var/hal_audio/file"
RATE = 16000  # what the voice board's player is verified with


def log(stage, t0, **kw):
    print(f"[voice] {stage:8s} {1e3 * (time.perf_counter() - t0):7.0f} ms  " +
          " ".join(f"{k}={v!r}" for k, v in kw.items()), flush=True)


def synth(text, out, model):
    raw = out + ".raw.wav"
    subprocess.run([PIPER, "--model", model, "--output_file", raw], input=text.encode(),
                   check=True, capture_output=True)
    with wave.open(raw) as w:
        sr, x = w.getframerate(), np.frombuffer(w.readframes(w.getnframes()), np.int16)
    if sr != RATE:  # linear resample is fine for speech
        n = int(len(x) * RATE / sr)
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.int16)
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(x.tobytes())
    os.remove(raw)
    return len(x) / RATE


def push(local, name):
    subprocess.run(["adb", "connect", BOARD], check=True, capture_output=True)
    subprocess.run(["adb", "-s", BOARD, "push", local, f"{BOARD_DIR}/{name}"], check=True, capture_output=True)
    return f"{BOARD_DIR}/{name}"


def play(g, path):
    g.Interaction().play_audio(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--model", default=os.path.join(VOICE_DIR, "en_US-lessac-medium.onnx"))
    args = ap.parse_args()

    import agibot_gdk as g

    g.gdk_init()
    time.sleep(1.5)
    out = os.path.join(VOICE_DIR, "say.wav")
    t0 = time.perf_counter()
    dur = synth(args.text, out, args.model)
    log("synth", t0, audio_s=round(dur, 2), text=args.text)
    t1 = time.perf_counter()
    path = push(out, "roplay_say.wav")
    log("push", t1)
    t2 = time.perf_counter()
    play(g, path)
    log("play", t2, total_ms=round(1e3 * (time.perf_counter() - t0)))
    time.sleep(dur + 0.5)
    print("done", flush=True)
    os._exit(0)  # skip gdk_release (known to abort after work is done)
