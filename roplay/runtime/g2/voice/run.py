"""Voice stack on the G2 -- one entry point per test stage. Run on the Thor inside the GPU venv:

    source ~/app/env.sh && source $ROPLAY_DATA/venv/bin/activate && cd ~/roplay_src
    python -m roplay.runtime.g2.voice.run say "Hi! What can I get you?" --persona burnout
    python -m roplay.runtime.g2.voice.run say "..." --tts kokoro --no-fallback   # force one backend
    python -m roplay.runtime.g2.voice.run transcribe clip.wav --stt whisper
    python -m roplay.runtime.g2.voice.run listen --save-dir /tmp/turns        # mic -> text only
    python -m roplay.runtime.g2.voice.run loop --brain echo                   # full loop
    python -m roplay.runtime.g2.voice.run loop --brain llm --llm-url http://127.0.0.1:8080/v1/chat/completions
    python -m roplay.runtime.g2.voice.run bench --persona rookie               # timing table

Every stage logs one '[voice] <stage> <ms> ...' line.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time

from roplay.voice import load_voices, make_stt, make_tts
from roplay.voice.audio import read_wav, write_wav
from roplay.voice.loop import OpenAICompatBrain, echo, run, speak, stage

LINES = [  # bench: short, medium, long
    "Hi! What can I get you?",
    "One cheeseburger with no pickles, and a large Coke. Anything else?",
    "Sorry about the wait, the fryer is acting up again, but your fries will be ready in about two "
    "minutes. Want me to start your drink while you wait?",
]


def gdk_interaction():
    import agibot_gdk as g

    g.gdk_init()
    time.sleep(1.5)
    return g.Interaction()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["say", "transcribe", "listen", "loop", "bench"])
    ap.add_argument("arg", nargs="?", help="text for say, wav path for transcribe")
    ap.add_argument("--stt", default="parakeet")
    ap.add_argument("--stt-fallback", default="whisper")
    ap.add_argument("--tts", default="qwen3")
    ap.add_argument("--tts-fallback", default="kokoro")
    ap.add_argument("--no-fallback", action="store_true", help="test one backend in isolation")
    ap.add_argument("--persona", default="default")
    ap.add_argument("--voices", default="configs/voices.yaml")
    ap.add_argument("--language", default=None, help="STT hint, e.g. English / Chinese")
    ap.add_argument("--brain", choices=["echo", "llm"], default="echo")
    ap.add_argument("--llm-url", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--save-dir", default=None, help="listen/loop: keep each turn as a WAV")
    ap.add_argument("--out", default=None, help="say/bench: also write the audio to this WAV")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
    voice = load_voices(args.voices).get(args.persona)
    if voice is None:
        ap.error(f"unknown persona {args.persona!r}")

    def stt():
        return make_stt(args.stt, None if args.no_fallback else args.stt_fallback)

    def tts():
        return make_tts(args.tts, None if args.no_fallback else args.tts_fallback)

    if args.cmd == "transcribe":
        s, a = stt(), read_wav(args.arg)
        t0 = time.perf_counter()
        tr = s.transcribe(a, args.language)
        stage("stt", t0, backend=tr.backend, audio_s=round(a.seconds, 2), text=tr.text)
        return

    from roplay.runtime.g2.voice.audio_out import G2Speaker

    if args.cmd in ("say", "bench"):
        t, out = tts(), G2Speaker(gdk_interaction())
        lines = [args.arg] if args.cmd == "say" else LINES
        for i, line in enumerate(lines):
            if args.out:  # keep a copy for listening/debugging
                import numpy as np

                from roplay.voice.types import Audio
                chunks = list(t.stream(line, voice))
                write_wav(args.out if len(lines) == 1 else f"{args.out}.{i}.wav",
                          Audio(np.concatenate([c.samples for c in chunks]), chunks[0].rate))
                for c in chunks:
                    out.play(c)
                out.wait()
            else:
                speak(line, t, out, voice)
        os._exit(0)  # skip gdk_release (aborts after work on GDK 4.1.5)

    from roplay.runtime.g2.voice.audio_in import G2AudioIn

    mic = G2AudioIn()
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
    if args.cmd == "listen":
        s = stt()
        for i, utt in enumerate(mic.utterances()):
            if args.save_dir:
                write_wav(os.path.join(args.save_dir, f"turn_{i:03d}.wav"), utt.audio)
            t0 = time.perf_counter()
            tr = s.transcribe(utt.audio, args.language)
            stage("stt", t0, backend=tr.backend, audio_s=round(utt.audio.seconds, 2),
                  lag_s=round(time.time() - utt.t_end, 3), text=tr.text)
        return

    respond = echo if args.brain == "echo" else OpenAICompatBrain(args.llm_url)
    out = G2Speaker(gdk_interaction())
    for _ in run(mic, stt(), respond, tts(), out, voice, args.language):
        pass


if __name__ == "__main__":
    main()
