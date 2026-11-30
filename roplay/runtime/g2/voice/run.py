"""Voice stack on the G2 -- one entry point per test stage. Run on the Thor inside the GPU venv:

    source ~/app/env.sh && source $ROPLAY_DATA/venv/bin/activate && cd ~/roplay_src
    python -m roplay.runtime.g2.voice.run say "Hi! What can I get you?" --persona burnout
    python -m roplay.runtime.g2.voice.run say "..." --tts kokoro --no-fallback   # force one backend
    python -m roplay.runtime.g2.voice.run say "Testing" --volume 40             # speaker 0-100
    python -m roplay.runtime.g2.voice.run transcribe clip.wav --stt whisper
    python -m roplay.runtime.g2.voice.run listen --save-dir /tmp/turns        # mic -> text only
    python -m roplay.runtime.g2.voice.run listen --stt parakeet               # whole-utterance STT
    python -m roplay.runtime.g2.voice.run loop --brain echo                   # full loop
    python -m roplay.runtime.g2.voice.run loop --brain llm      # needs llm.sh start (llama.cpp on :18080)
    python -m roplay.runtime.g2.voice.run bench --persona rookie               # timing table
    python -m roplay.runtime.g2.voice.run bench-stt                            # STT race, no robot I/O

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
from roplay.voice.loop import (MOOD_STYLE, Interrupt, OpenAICompatBrain, compose_system, echo, is_backchannel, is_stop,
                               recited, run, run_streaming, sounds_like_echo, speak, stage, worth_cutting)

LINES = [  # bench: short, medium, long
    "Hi! What can I get you?",
    "One cheeseburger with no pickles, and a large Coke. Anything else?",
    "Sorry about the wait, the fryer is acting up again, but your fries will be ready in about two "
    "minutes. Want me to start your drink while you wait?",
]


def gdk_interaction(volume=50):
    import agibot_gdk as g

    g.gdk_init()
    time.sleep(1.5)
    ia = g.Interaction()
    if volume is not None and volume >= 0:  # 0-100, speaker amp on the voice board; there is no getter
        ia.set_volume(int(volume))
    return ia


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["say", "transcribe", "listen", "loop", "bench", "bench-stt"])
    ap.add_argument("arg", nargs="?", help="text for say, wav path for transcribe")
    ap.add_argument("--stt", default="nemotron")
    ap.add_argument("--stt-fallback", default="parakeet")
    ap.add_argument("--endpoint", choices=["smart", "silence"], default="smart",
                    help="end of turn: Smart Turn v3.2 model (answer ~250 ms after a finished "
                         "sentence) or a fixed 700 ms silence")
    ap.add_argument("--llm-model", default="local", help="model name sent to the LLM server")
    ap.add_argument("--final-stt", default="whisper",
                    help="second STT that re-checks a finished turn, prompted with the role's hotwords and "
                         "the robot's last reply -- only turns over the robot, short turns and near misses of a "
                         "hotword (roplay.voice.recheck); '' = keep the streaming text")
    ap.add_argument("--recheck", choices=["selective", "all"], default="selective",
                    help="which turns --final-stt re-checks")
    ap.add_argument("--beam", choices=["mvdr", "mean"], default="mvdr",
                    help="how the 4 head mics become one: adaptive MVDR (default) or plain average")
    ap.add_argument("--front", choices=["thor", "board"], default="thor",
                    help="where the mic front-end runs: thor = beam/echo/VAD here (HAL capture); board = "
                         "front_board.py on the voice board sends finished turns (frees the Thor's CPU)")
    ap.add_argument("--dtln", default="",
                    help="thor front: DTLN-aec prefix for the barge-in detector (e.g. $ROPLAY_DATA/models/"
                         "dtln_aec_128); '' = off")
    ap.add_argument("--bench-stts", default="nemotron,parakeet", help="bench-stt: backends to race")
    ap.add_argument("--tts", default="kokoro")  # qwen3fast = Qwen3-TTS sidecar (tts_sidecar.sh), Kokoro fallback
    ap.add_argument("--tts-fallback", default="", help="'' = none")
    ap.add_argument("--no-fallback", action="store_true", help="test one backend in isolation")
    ap.add_argument("--persona", default="default")
    ap.add_argument("--vocab", default="", help="extra boosted word lists for the task, e.g. drinks,desserts "
                    "(configs/vocab); the role's and persona's lists are always on")
    ap.add_argument("--role", default="fast_food_counter",
                    help="the job: configs/roles/<name>.yaml or a path (MVP: fast_food_counter)")
    ap.add_argument("--voices", default="configs/voices.yaml")
    ap.add_argument("--language", default="en", help="STT language (e.g. en, zh); unset, Whisper guesses "
                    "and once wrote a Russian subtitle credit over an English \"Uh.\" (11-30)")
    ap.add_argument("--brain", choices=["echo", "llm"], default="echo")
    ap.add_argument("--face", choices=["eyes", "none"], default="eyes",
                    help="drive the head-screen eyes (face/eyes.py on the voice board) over UDP")
    ap.add_argument("--llm-url", default="http://127.0.0.1:18080/v1/chat/completions")
    ap.add_argument("--io", choices=["hal", "vendor"], default="hal",
                    help="hal = mic + speaker straight from the voice board's audio HAL on the Thor "
                         "(vendor agent not needed); vendor = bridge + GDK play_audio (needs the agent)")
    ap.add_argument("--mic", choices=["processed", "raw"], default="processed",
                    help="processed = vendor AEC/denoised VAD-cut stream (needs agent run_mode only_voice, "
                         "see agent_mode.py); raw = experimental: our VAD on the raw 4-mic stream")
    ap.add_argument("--save-dir", default=None, help="listen/loop: keep each turn as a WAV")
    ap.add_argument("--volume", type=int, default=50, help="speaker volume 0-100 (say/bench/loop); -1 = leave as is")
    ap.add_argument("--out", default=None, help="say/bench: also write the audio to this WAV")
    args = ap.parse_args(argv)
    t_start = time.time()

    setup_logging(os.environ.get("ROPLAY_LOG_FILE"))
    voice = load_voices(args.voices).get(args.persona)
    if voice is None:
        ap.error(f"unknown persona {args.persona!r}")

    def stt():
        return make_stt(args.stt, None if args.no_fallback else args.stt_fallback)

    def tts():
        fb = None if args.no_fallback else (args.tts_fallback or ("kokoro" if args.tts == "qwen3fast" else None))
        if args.tts != "qwen3fast":
            return make_tts(args.tts, fb)
        # one voice: Kokoro is not even loaded unless the sidecar process is gone (then at once,
        # and the sidecar is retried 30 s later); a slow or failed piece just drops that reply
        from roplay.voice.backends.tts_sidecar import SidecarDown

        return make_tts(args.tts, fb, recover_s=30.0, fallback_on=(SidecarDown,), max_failures=1)

    if args.cmd == "transcribe":
        s, a = stt(), read_wav(args.arg)
        t0 = time.perf_counter()
        tr = s.transcribe(a, args.language)
        stage("stt", t0, backend=tr.backend, audio_s=round(a.seconds, 2), text=tr.text)
        return

    if args.cmd == "bench-stt":
        bench_stt(args)
        return

    from roplay.runtime.g2.voice.audio_out import G2Speaker

    face = None
    if args.face == "eyes" and args.io == "hal":
        from roplay.runtime.g2.face.client import FaceLink

        face = FaceLink()

    def speaker():
        if args.io == "hal":
            from roplay.runtime.g2.voice.hal_audio import HalSpeaker

            return HalSpeaker(volume=args.volume, on_chunk=face.on_chunk if face is not None else None)
        return G2Speaker(gdk_interaction(args.volume))

    if args.cmd in ("say", "bench"):
        t, out = tts(), speaker()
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

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
    out = speaker() if args.cmd == "loop" else None
    if args.brain == "echo":
        respond = echo
    else:
        from roplay.role import load_role

        role = load_role(args.role)
        addon = ""
        try:  # the character, if this persona has a behaviour profile (configs/personas)
            from roplay.persona import load_persona

            addon = load_persona(args.persona).orchestrator.system_prompt_addon
        except Exception:  # noqa: BLE001 -- voice-only personas have none
            pass
        respond = OpenAICompatBrain(args.llm_url, model=args.llm_model,
                                    system=compose_system(role.system_prompt, addon)
                                    + (MOOD_STYLE if face is not None else ""))
        logging.getLogger("roplay.voice").info("[voice] brain   role=%s persona=%s", role.role_id, args.persona)
    tts_ = tts() if args.cmd == "loop" else None
    if tts_ is not None:  # load + warm the TTS now (silently: "ready" is said once the mics are live)
        for _ in tts_.stream(READY_LINE, voice):
            pass
        main = getattr(tts_, "_get_main", lambda: tts_)()
        if hasattr(main, "warm"):  # opener audio for a locked voice: instant first words
            t0 = time.time()
            try:
                n = main.warm(voice)
                n_ph = len(getattr(main, "phrases", {}))
                logging.getLogger("roplay.voice").info("[voice] openers %d + phrases %d ready in %.1f s", n, n_ph,
                                                       time.time() - t0)
            except Exception as e:  # noqa: BLE001 -- a cache, never a reason not to start
                logging.getLogger("roplay.voice").warning("[voice] openers not cached: %r", e)

    if args.io == "hal":  # raw HAL mic -> our VAD -> streaming STT, all on the Thor
        from roplay.runtime.g2.voice.hal_audio import HalMic
        from roplay.runtime.g2.voice.segment import Segmenter
        from roplay.voice.registry import STT_BACKENDS, _load
        from roplay.voice.streaming import StreamingListener

        from roplay.runtime.g2.voice.segment import Mvdr

        fb = None if args.no_fallback else make_stt(args.stt_fallback, None)
        from roplay.role import load_role
        from roplay.voice import recheck

        from roplay.voice.vocab import Vocab

        # boosted words (configs/vocab): core + the role's lists + the persona's + the task's
        vocab = Vocab.for_session(load_role(args.role), args.persona, (args.vocab or "").split(","))
        hot = vocab.words()
        logging.getLogger("roplay.voice").info("[voice] vocab   %s (%d words)", vocab.describe(), len(hot))
        main_stt = _load(STT_BACKENDS, args.stt, **({"boost": hot} if hot and args.stt == "nemotron" else {}))
        final = _load(STT_BACKENDS, args.final_stt) if args.final_stt and args.final_stt != args.stt else None
        hot_now = {"words": hot, "set": recheck.hot_tokens(hot)}
        barge_ids = set()

        def on_vocab(words):  # a layer changed while running (e.g. a new task): re-boost, re-prompt
            hot_now["words"], hot_now["set"] = words, recheck.hot_tokens(words)
            if hasattr(main_stt, "set_boost"):
                main_stt.set_boost(words)

        vocab.on_change(on_vocab)
        beam = None
        if args.beam == "mvdr" and args.front == "thor":
            beam = Mvdr(state_path=os.path.join(os.environ.get("ROPLAY_DATA", "/tmp"), "mvdr_state.npz"))
        save_beam = (lambda: beam.save()) if beam is not None else None
        if streaming_backend(args.stt):
            listener = StreamingListener(
                main_stt, fb, args.language, final=final, on_end=save_beam,
                final_when=None if args.recheck == "all" else
                (lambda utt, text: recheck.reason(text, hot_now["set"], barge=utt.stream_id in barge_ids)),
                final_prompt=lambda: (", ".join(hot_now["words"]) + ". " + interrupt.speaking[-300:]).strip(" ."),
                recites=lambda text, _prompt: recited(text, interrupt.speaking[-300:]))
        else:  # utterance STT: wrap it so the same sink/turns interface works
            listener = StreamingListener(_WholeTurn(main_stt), None, args.language, on_end=save_beam)
        endpoint = None
        if args.endpoint == "smart":
            from roplay.voice.turn import SmartTurn

            endpoint = SmartTurn()
        interrupt = Interrupt()
        if hasattr(out, "cancel"):
            interrupt.on("cancel", out.cancel)
            # no "pause" hook: a possible barge-in changes nothing audible (ducking the voice felt
            # wrong live); the reply stops outright once a real word is heard (hold)
            interrupt.on("hold", out.pause)  # a real word: stop
            interrupt.on("resume", out.resume)
        if face is not None:
            interrupt.on("pause", lambda: face("listening"))
        barge_turn = {"id": None}

        def barge_sink(kind, *a):
            # a turn over the robot's voice (barge), or a new turn while a reply is still being
            # generated: pause the reply until we know what was said
            if kind == "barge":
                barge_ids.add(a[0])
                if len(barge_ids) > 200:
                    barge_ids.discard(min(barge_ids))
            if kind == "barge" or (kind == "begin" and interrupt.busy):
                # a barge opened on loudness alone may be noise: listen, change nothing audible
                quiet = kind == "barge" and len(a) > 2 and a[2] == "loud"
                if interrupt.pause(kind if not quiet else "loud over the robot", quiet=quiet):
                    barge_turn["id"] = a[0]
            sink(kind, *a)

        def ignorable(text, t0):
            """Nothing, a backchannel, or our own voice leaking back: the words that played from
            ~1.5 s before the barge-in until now (not the whole reply: a question that reuses the
            reply's words, "what's your most popular item?", is not echo)."""
            if is_stop(text):
                return False
            return (not text.strip() or is_backchannel(text)
                    or sounds_like_echo(text, interrupt.recent(t0 - 1.5, time.time())))

        def decide(text, final):
            """Customer words while the reply is ducked: carry on for a backchannel or our own
            echo; any real word stops the audio (hold); a stop phrase, the final transcript or 3+
            words cancel the reply. Returns True when the turn must not get a reply."""
            if not interrupt.paused:
                return False
            if ignorable(text, interrupt.t) or (final and not worth_cutting(text, hot_now["set"])):
                if final:
                    interrupt.resume(f"{text!r} is a backchannel / our echo / nothing / one stray word")
                return True
            interrupt.hold()
            if final or (len(text.split()) >= 3 and not is_stop(text)):
                interrupt.confirm(f"customer said {text!r}")
            return False

        def on_partial(text):
            decide(text, False)

        def on_final(utt, tr):
            if barge_turn["id"] == utt.stream_id:  # the turn a reply was ducked for
                barge_turn["id"] = None
                if interrupt.paused and decide(tr.text, True):
                    interrupt.skip.add(utt.stream_id)
            elif interrupt.busy and not interrupt.paused:
                # a turn that began before this reply did ("No." ... "Stop."): it must not wait
                # behind the reply -- cancel it, and the brain gets both lines in a row
                if ignorable(tr.text, utt.t_end - 2.0) or not worth_cutting(tr.text, hot_now["set"]):
                    interrupt.skip.add(utt.stream_id)
                else:
                    interrupt.confirm(f"new turn {tr.text!r} during the reply")

        listener.on_partial, listener.on_final = on_partial, on_final
        sink = face.tap(listener) if face is not None else listener

        if args.front == "board":  # the voice board cuts the turns; we answer its end-of-turn questions
            from roplay.runtime.g2.voice.front_link import BoardFront

            board = BoardFront(barge_sink, endpoint=endpoint, quick=lambda: interrupt.paused)
            t_wait = time.time()
            while board.conn is None and time.time() - t_wait < 30:
                time.sleep(0.1)
            if board.conn is None:
                logging.getLogger("roplay.voice").warning("[voice] front   no voice board after 30 s; "
                                                          "ready anyway, it connects when it can")
        else:
            residual = None
            if args.dtln:
                from roplay.runtime.g2.voice.dtln_aec import DtlnAec

                residual = DtlnAec(args.dtln)
            seg = Segmenter(barge_sink, beam=beam, endpoint=endpoint, residual=residual)
            seg.quick_end = lambda: interrupt.paused  # the reply waits on this turn: end it at first pause
            HalMic(seg)
        announce_ready(tts_, out, voice, t_start)
        turns = save_turns(listener.turns(), args.save_dir)
        if args.cmd == "listen":
            for _ in turns:
                pass
        for _ in run_streaming(turns, respond, tts_, out, voice, face=face, interrupt=interrupt):
            pass
        return

    if streaming_backend(args.stt):  # vendor bridge path (needs the vendor agent)
        from roplay.voice.registry import STT_BACKENDS, _load
        from roplay.voice.streaming import StreamingListener

        fb = None if args.no_fallback else make_stt(args.stt_fallback, None)
        listener = StreamingListener(_load(STT_BACKENDS, args.stt), fb, args.language)
        if args.mic == "raw":
            from roplay.runtime.g2.voice.segment import Segmenter

            G2AudioIn(segmenter=Segmenter(listener))
        else:
            G2AudioIn(sink=listener)
        turns = save_turns(listener.turns(), args.save_dir)
        if args.cmd == "listen":
            for _ in turns:
                pass
        for _ in run_streaming(turns, respond, tts_, out, voice):
            pass
        return

    mic = G2AudioIn()
    if args.cmd == "listen":
        s = stt()
        stamp = time.strftime("%Y%m%d_%H%M%S")
        for i, utt in enumerate(mic.utterances()):
            if args.save_dir:
                write_wav(os.path.join(args.save_dir, f"turn_{stamp}_{i:03d}.wav"), utt.audio)
            t0 = time.perf_counter()
            tr = s.transcribe(utt.audio, args.language)
            stage("stt", t0, backend=tr.backend, audio_s=round(utt.audio.seconds, 2),
                  wall_s=round(utt.t_end - utt.t_begin, 2), lag_s=round(time.time() - utt.t_end, 3),
                  text=tr.text)
        return
    for _ in run(mic, stt(), respond, tts_, out, voice, args.language):
        pass


class _WholeTurn:
    """Give an utterance STT the session interface: buffer the turn, transcribe at the end."""

    def __init__(self, stt):
        self.stt = stt

    def session(self):
        stt, chunks = self.stt, []

        class S:
            def feed(self, audio):
                chunks.append(audio)
                return ""

            def finish(self, language=None):
                import numpy as np

                from roplay.voice.types import Audio
                return stt.transcribe(Audio(np.concatenate([c.samples for c in chunks]), chunks[0].rate), language)
        return S()


def streaming_backend(name: str) -> bool:
    from roplay.voice.registry import STT_BACKENDS

    return name in STT_BACKENDS and STT_BACKENDS[name].endswith("NemotronStreamingSTT")


def setup_logging(path=None, max_mb: int = 20, keep: int = 3) -> None:
    """stdout, or a size-capped rotating file (``path``, max_mb x (1 + keep)) for long runs."""
    if path:
        from logging.handlers import RotatingFileHandler

        h = RotatingFileHandler(path, maxBytes=max_mb << 20, backupCount=keep)
    else:
        h = logging.StreamHandler(sys.stdout)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[h])


def prune_turns(save_dir, keep: int = 500) -> None:
    """Keep only the newest ``keep`` saved turns (~64 KB each)."""
    import glob

    old = sorted(glob.glob(os.path.join(save_dir, "turn_*.wav")), key=os.path.getmtime)[:-keep]
    for f in old:
        try:
            os.remove(f)
        except OSError:
            pass


READY_LINE = "Voice loop ready."


def announce_ready(tts_, out, voice, t_start: float) -> None:
    """Models loaded and the mics live: log it (the console turns STARTING into LIVE on this
    line) and tell the room. Before 11-30 "ready" was said at TTS load, ~30 s before the STT
    models finished loading and the voice board connected, and the robot ignored the first words."""
    logging.getLogger("roplay.voice").info("[voice] ready   listening, %.1f s after start", time.time() - t_start)
    if tts_ is not None and out is not None:
        speak(READY_LINE, tts_, out, voice)


def save_turns(turns, save_dir, keep: int = 500):
    """Pass (utt, transcript) through, keeping each turn's audio as a WAV when asked (the
    newest ``keep``). audio_s vs wall_s in the stt log line checks the bridge's rate/channel stamp."""
    stamp = time.strftime("%Y%m%d_%H%M%S")  # per run: a restart must not overwrite earlier turns
    for i, (utt, tr) in enumerate(turns):
        if save_dir:
            write_wav(os.path.join(save_dir, f"turn_{stamp}_{i:03d}.wav"), utt.audio)
            if i % 50 == 0:
                prune_turns(save_dir, keep)
        yield utt, tr


def bench_stt(args):
    """Speak LINES with Kokoro, then transcribe each with every STT backend. For the streaming
    backend, audio is fed chunk by chunk as it would arrive live; what the listener waits for is
    the time from end of speech to final text (finish), plus the chunk's own delay."""
    from roplay.voice.registry import STT_BACKENDS, TTS_BACKENDS, _load
    from roplay.voice.types import Audio
    import numpy as np

    kok = _load(TTS_BACKENDS, "kokoro")
    voice = load_voices(args.voices)["default"]
    clips = []
    for line in LINES:
        ch = list(kok.stream(line, voice))
        clips.append((line, Audio(np.concatenate([c.samples for c in ch]), ch[0].rate)))
    for name in args.bench_stts.split(","):
        t0 = time.perf_counter()
        s = _load(STT_BACKENDS, name)
        print(f"== {name}: loaded+warm in {time.perf_counter() - t0:.1f} s", flush=True)
        for rep in range(2):  # second pass is the warm number
            for line, a in clips:
                if hasattr(s, "session"):
                    sess, steps = s.session(), []
                    from roplay.voice.audio import resample
                    x = resample(a, 16000).samples
                    first_partial = None
                    for i in range(0, len(x), s.chunk_samples):
                        t1 = time.perf_counter()
                        txt = sess.feed(Audio(x[i:i + s.chunk_samples], 16000))
                        steps.append(time.perf_counter() - t1)
                        if txt and first_partial is None:
                            first_partial = (i + s.chunk_samples) / 16000
                    t1 = time.perf_counter()
                    tr = sess.finish()
                    after = time.perf_counter() - t1
                    extra = (f"chunk {s.latency_ms} ms, step max {max(steps) * 1e3:.0f} ms "
                             f"mean {np.mean(steps) * 1e3:.0f} ms, first words at {first_partial} s")
                else:
                    t1 = time.perf_counter()
                    tr = s.transcribe(a)
                    after, extra = time.perf_counter() - t1, "whole utterance after end"
                if rep:
                    print(f"{name:9s} audio {a.seconds:4.1f} s | after end-of-speech {after * 1e3:4.0f} ms | "
                          f"{extra}\n          {tr.text!r}", flush=True)
                    print(f"          ref {line!r}", flush=True)
        del s
        import gc, torch
        gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
