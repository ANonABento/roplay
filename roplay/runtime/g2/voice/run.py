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
from typing import Optional

from roplay.voice import load_voices, make_stt, make_tts
from roplay.voice.audio import read_wav, write_wav
from roplay.voice.loop import MOOD_STYLE, Interrupt, compose_system, echo, recited, run, run_streaming, speak, stage

# The decider's HTTP timeout (s): urllib's, per blocking socket step (connect, each read) -- a stream that keeps sending
# never hits it; an LLM that goes quiet does. Was 60 s of silence on a stuck Edge-LLM; now the turn fails after this
# and the robot says brain_link.TIMEOUT_LINE (12-11 profiling pass).
DECIDER_TIMEOUT_S = float(os.environ.get("ROPLAY_DECIDER_TIMEOUT_S", "15"))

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


def build_parser() -> argparse.ArgumentParser:
    """run.py's options; the model defaults are configs/models.yaml's (roplay.models)."""
    from roplay.models import default, spec

    dec, chat = spec("decider"), spec("llm_chat")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["say", "transcribe", "listen", "loop", "bench", "bench-stt"])
    ap.add_argument("arg", nargs="?", help="text for say, wav path for transcribe")
    ap.add_argument("--stt", default=default("stt"))
    ap.add_argument("--stt-fallback", default=spec("stt").fallback or "")
    ap.add_argument("--endpoint", choices=["smart", "silence"], default=default("turn"),
                    help="end of turn: Smart Turn v3.2 model (answer ~250 ms after a finished "
                         "sentence) or a fixed 700 ms silence")
    ap.add_argument("--llm-model", default=chat["served_name"], help="model name sent to the LLM server")
    ap.add_argument("--final-stt", default=default("stt_final"),
                    help="second STT that re-checks a finished turn, prompted with the role's hotwords and "
                         "the robot's last reply -- only turns over the robot, short turns and near misses of a "
                         "hotword (roplay.voice.recheck); '' = keep the streaming text")
    ap.add_argument("--recheck", choices=["selective", "all"], default="selective",
                    help="which turns --final-stt re-checks")
    ap.add_argument("--recheck-slow", action="store_true",
                    help="also re-check turns with too few words for their speech (recheck.MIN_WORDS_PER_S; "
                         "12-12: 1 word fixed in 60 turns for 5 more re-checks)")
    ap.add_argument("--beam", choices=["mvdr", "mean"], default="mvdr",
                    help="how the 4 head mics become one: adaptive MVDR (default) or plain average")
    ap.add_argument("--front", choices=["thor", "board"], default="thor",
                    help="where the mic front-end runs: thor = beam/echo/VAD here (HAL capture); board = "
                         "front_board.py on the voice board sends finished turns (frees the Thor's CPU)")
    ap.add_argument("--dtln", default=spec("aec").get("path") or "",
                    help="thor front: DTLN-aec prefix for the barge-in detector (e.g. $ROPLAY_DATA/models/"
                         "dtln_aec_128); '' = off")
    from roplay.runtime.g2.voice.agc import add_agc_arg

    add_agc_arg(ap)  # thor front: gain on the turn audio to STT (the board front has its own --agc)
    ap.add_argument("--bench-stts", default="nemotron,parakeet", help="bench-stt: backends to race")
    ap.add_argument("--tts", default=default("tts"))  # qwen3fast = Qwen3-TTS sidecar (tts_sidecar.sh), Kokoro fallback
    ap.add_argument("--tts-fallback", default="", help="'' = the --tts model's own (configs/models.yaml: qwen3fast -> kokoro, else none)")
    ap.add_argument("--no-fallback", action="store_true", help="test one backend in isolation")
    ap.add_argument("--persona", default="default")
    ap.add_argument("--vocab", default="", help="extra boosted word lists for the task, e.g. drinks,desserts "
                    "(configs/vocab); the role's and persona's lists are always on")
    ap.add_argument("--role", default=None,
                    help="deprecated: an old role name, mapped to its scenario (fast_food_counter -> fast_food, "
                         "table_clear -> cleanup); use --scenario")
    ap.add_argument("--voices", default="configs/voices.yaml")
    ap.add_argument("--persona-prompt", default=None,
                    help="a file with the persona's prompt, in place of its profile's (older consoles)")
    ap.add_argument("--skill-set", default=None,
                    help="the persona x scenario skill set the console computed at Start session (JSON, roplay.skillsets); "
                         "without it the session reads the configs and $ROPLAY_DATA's edits itself")
    ap.add_argument("--persona-file", default=None,
                    help="the persona with the console's edits (personas_live/<id>.yaml); default: "
                         "configs/personas/<persona>.yaml")
    ap.add_argument("--scenario", default=None, help="what the robot does: configs/scenarios/<id>.yaml (default, "
                    "fast_food, cleanup, ping_pong; old names map with a deprecation line). Its job is the brain's; "
                    "its run options come as the flags here (default: fast_food)")
    ap.add_argument("--greet", choices=["auto", "on", "off"], default="auto",
                    help="loop: say the persona's greeting once listening (auto: the persona's greets_first)")
    ap.add_argument("--language", default="en", help="STT language (e.g. en, zh); unset, Whisper guesses "
                    "and once wrote a Russian subtitle credit over an English \"Uh.\" (11-30)")
    ap.add_argument("--brain", choices=["echo", "llm", "tools"], default="echo",
                    help="echo; llm = chat-only LLM on --llm-url (no tools); tools = the robot's Brain (the "
                         "decider on --decider-url, Gemma on Edge-LLM) on the instant stand-in backend until "
                         "the robot's skills are plugged in (roplay.voice.brain_link)")
    ap.add_argument("--filler-after", type=float, default=1.5,
                    help="loop: play a cached non-committal filler ('Mm-hm.', 'One sec.') when the brain has "
                         "written no words this many seconds after the end of speech (and 0.9 s after the "
                         "transcript), at most one per 15 s; 0 = never (0.8 until 12-02: it fired on every turn)")
    ap.add_argument("--decider-url", default=dec.chat_url,
                    help="--brain tools: the decider's server (edgellm_llm.sh)")
    ap.add_argument("--arm", choices=["twin", "real"], default="twin",
                    help="--brain tools, cleanup / ping_pong (demo 1): the table job on a simulated robot, or the "
                         "real arm (motion gate open; each pick rehearsed first) -- roplay.voice.table_live")
    ap.add_argument("--arms", choices=["right", "left", "both"], default="right",
                    help="cleanup: the arms each pick is planned with (right: the left only as the fallback when the right is "
                         "refused; both: the better arm per item; console Settings 'Arms (cleanup)', user 12-15)")
    ap.add_argument("--ready-plans", choices=["on", "off"], default=None,
                    help="cleanup: keep a look fresh and every item's pick rehearsed in the background while idle "
                         "(roplay.runtime.g2.ready_plans; $ROPLAY_READY_PLANS; default off)")
    ap.add_argument("--speed", choices=["near", "operator"], default="near",
                    help="--arm real: near = the NEAR caps (0.3 rad/s, link points 0.25 m/s); operator = the class "
                         "speeds with only the operator at the e-stop near the robot (ROPLAY_OPERATOR_ONLY=1, loud; "
                         "the console's default for supervised sessions since 12-10, safety review D1)")
    ap.add_argument("--table-scene", default="data/robot/a4/demo_table.yaml",
                    help="--arm: what's on the table (a measured scene.yaml; re-capture before a real run)")
    ap.add_argument("--eyes", default="auto",
                    help="cleanup: a fresh eyes look per pick, for the person's words (roplay.runtime.g2.eyes_look): "
                         "local = eyes_scene.py --local here (the Thor), twin = the twin's table rendered, off = "
                         "the --table-scene as opened, cmd:<command> = a stand-in; auto = local with --arm real, "
                         "else off")
    ap.add_argument("--face", choices=["eyes", "none"], default="eyes",
                    help="drive the head-screen eyes (face/eyes.py on the voice board) over UDP")
    ap.add_argument("--llm-url", default=chat.chat_url)
    ap.add_argument("--io", choices=["hal", "vendor"], default="hal",
                    help="hal = mic + speaker straight from the voice board's audio HAL on the Thor "
                         "(vendor agent not needed); vendor = bridge + GDK play_audio (needs the agent)")
    ap.add_argument("--mic", choices=["processed", "raw"], default="processed",
                    help="processed = vendor AEC/denoised VAD-cut stream (needs agent run_mode only_voice, "
                         "see agent_mode.py); raw = experimental: our VAD on the raw 4-mic stream")
    ap.add_argument("--save-dir", default=None, help="listen/loop: keep each turn as a WAV")
    ap.add_argument("--hold-file", default=None,
                    help="loop: muted while this file exists (the console's Ready: models loaded, nothing "
                         "answered or said until the operator presses Go, which removes it and the greeting "
                         "plays); unset: never muted")
    ap.add_argument("--warm-s", type=float, default=None,
                    help="loop (HAL): after a session ends, keep the process (models loaded) parked this long -- "
                         "muted, deaf, released from the robot -- for the console's next Start session "
                         "(roplay.runtime.g2.voice.warm; default $ROPLAY_VOICE_WARM_S or 600; 0 = exit at once)")
    ap.add_argument("--volume", type=int, default=50, help="speaker volume 0-100 (say/bench/loop); -1 = leave as is")
    ap.add_argument("--out", default=None, help="say/bench: also write the audio to this WAV")
    return ap


def anchor_file_opts(a: argparse.Namespace) -> argparse.Namespace:
    """Relative file options (--voices, --table-scene, --persona-prompt, a --persona-file path) are the checkout's
    files whatever the cwd. live.sh runs us from the checkout's root and warm.py digests them so; read relative to the
    cwd, a run from elsewhere got another file or none -- load_voices then falls back to its defaults silently
    (roplay.paths). On the Thor: the same files as before."""
    from roplay.paths import repo_path

    a.voices, a.table_scene, a.persona_prompt = repo_path(a.voices), repo_path(a.table_scene), repo_path(a.persona_prompt)
    if a.persona_file and os.path.splitext(a.persona_file)[1]:  # a path (a bare name is a persona id)
        a.persona_file = repo_path(a.persona_file)
    return a


def main(argv=None):
    # first: the arm's motion thread keeps the nice the process started with, every other thread goes to the
    # voice nice ($ROPLAY_VOICE_NICE, set by live.sh) -- roplay.runtime.g2.servo_rt; $ROPLAY_SERVO_RT=off: none
    from roplay.runtime.g2 import servo_rt

    rt = servo_rt.boot()
    ap = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = ap.parse_args(raw_argv)
    t_start = time.time()

    setup_logging(os.environ.get("ROPLAY_LOG_FILE"))
    logging.getLogger("roplay.voice").info("[voice] servo   %s", " ".join(f"{k}={v}" for k, v in rt.items()))
    if args.cmd == "loop":
        # whether (and how) this process may render the twin -- the drop check's frames, the ready pose's view --
        # decided once in the background before the first render (roplay.sim.gl: on the Thor, Mesa's software
        # EGL device; with no backend a render is skipped and said, never tried: a second failed GL try aborts)
        from roplay.sim import gl

        gl.configure(background=True)
    from roplay.scenario import resolve

    m = _Main(ap, raw_argv, t_start, resolve)
    m.args = m.parse(raw_argv)
    m.load_persona()
    from roplay.models import fallback_of

    m.fallback_of = fallback_of
    if m.one_shot():  # transcribe, bench-stt: no robot I/O
        return

    from roplay.runtime.g2.voice.audio_out import G2Speaker

    m.G2Speaker = G2Speaker
    m.open_face()
    if m.args.cmd in ("say", "bench"):
        m.say()

    from roplay.runtime.g2.voice.audio_in import G2AudioIn

    if m.args.save_dir:
        os.makedirs(m.args.save_dir, exist_ok=True)
    m.out = m.speaker() if m.args.cmd == "loop" else None
    m.open_session()
    m.load_tts()

    if m.args.io == "hal":  # raw HAL mic -> our VAD -> streaming STT, all on the Thor
        _HalLoop(m).run()
        return

    if streaming_backend(m.args.stt):  # vendor bridge path (needs the vendor agent)
        m.vendor_streaming(G2AudioIn)
        return

    m.vendor_utterances(G2AudioIn)


class _Main:
    """main()'s state and its parts, in main()'s order (the 12-22 split of main(): the same statements, moved). One per
    process. `args` is this session's options: a warm process's next session replaces them (`build`), so a part that
    runs after that reads them here when it runs, as main()'s closures read its local."""

    def __init__(self, ap, raw_argv, t_start, resolve):
        self.ap, self.raw_argv, self.t_start, self.resolve = ap, raw_argv, t_start, resolve
        self.args = None
        self.voice = self.prof = self.face = self.out = self.tts_ = None
        self.fallback_of = self.G2Speaker = None  # (imported by main() where it always was)
        self.sessions = None  # the warm hold (HAL loop): one process, a session after another (warm.py)
        self.system = self.ending = self.respond = self.table = None
        self.greeting = [None]

    def parse(self, av):
        a = self.ap.parse_args(av)
        try:  # the scenario names the job; old --role / --scenario names map to it (logged)
            a.scenario = a.role = self.resolve(a.scenario, a.role)
        except ValueError as e:
            self.ap.error(str(e))
        return anchor_file_opts(a)

    def load_persona(self):
        args = self.args
        voice = self.voice = load_voices(args.voices).get(args.persona)
        if voice is None:
            self.ap.error(f"unknown persona {args.persona!r}")
        prof = None  # the whole persona (character, behaviour, voice, body): docs/persona_role_scenario.md
        try:
            from roplay.persona import load_persona

            prof = load_persona(args.persona_file or args.persona)
        except Exception as e:  # noqa: BLE001 -- the voice still works; the live persona settings don't
            logging.getLogger("roplay.voice").warning("[voice] persona %s: no profile (%r)", args.persona, e)
        self.prof = prof

    def stt(self):
        args = self.args
        return make_stt(args.stt, None if args.no_fallback else args.stt_fallback)

    def tts(self):
        args = self.args
        fb = None if args.no_fallback else (args.tts_fallback or self.fallback_of("tts", args.tts))
        if args.tts != "qwen3fast":
            return make_tts(args.tts, fb)
        # one voice: Kokoro is not even loaded unless the sidecar process is gone (then at once,
        # and the sidecar is retried 30 s later); a slow or failed piece just drops that reply
        from roplay.voice.backends.tts_sidecar import SidecarDown

        return make_tts(args.tts, fb, recover_s=30.0, fallback_on=(SidecarDown,), max_failures=1)

    def one_shot(self) -> bool:
        """transcribe / bench-stt: done here (True: main() returns)."""
        args = self.args
        if args.cmd == "transcribe":
            s, a = self.stt(), read_wav(args.arg)
            t0 = time.perf_counter()
            tr = s.transcribe(a, args.language)
            stage("stt", t0, backend=tr.backend, audio_s=round(a.seconds, 2), text=tr.text)
            return True

        if args.cmd == "bench-stt":
            bench_stt(args)
            return True
        return False

    def open_face(self):
        args = self.args
        face = None
        if args.face == "eyes" and args.io == "hal":
            from roplay.runtime.g2.face.client import FaceLink

            face = FaceLink()
        self.face = face

    def speaker(self):
        args, face = self.args, self.face
        if args.io == "hal":
            from roplay.runtime.g2.voice.hal_audio import HalSpeaker

            return HalSpeaker(volume=args.volume, on_chunk=face.on_chunk if face is not None else None)
        return self.G2Speaker(gdk_interaction(args.volume))

    def say(self):
        """say / bench: speak the line(s), then leave the process."""
        args, voice = self.args, self.voice
        t, out = self.tts(), self.speaker()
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

    def build(self, av):
        from roplay.runtime.g2.voice.warm import SessionFailed

        self.args = self.parse(av)
        try:
            return _build_brain(self.args, self.prof, self.face)
        except SystemExit as e:  # its step's fail line is logged
            raise SessionFailed(str(e)) from None

    def open_session(self):
        """The first session's brain (and table job), its system state and its end."""
        args = self.args
        # the one system state (the motion gate: console PAUSE / RESUME / STOP) and the session's end; SIGTERM
        # ends it like STOP from here on (roplay.voice.system_state)
        if args.cmd == "loop" and args.io == "hal":
            from roplay.runtime.g2.voice.warm import WARM_S, SessionFailed, Sessions

            sessions = self.sessions = Sessions(self.raw_argv, self.build, hold_of=lambda av: self.parse(av).hold_file,
                                                warm_s=WARM_S if args.warm_s is None else args.warm_s)
            sessions.install_signals()  # SIGTERM ends the session, then the process (parked: at once)
            import atexit

            atexit.register(lambda: sessions.table is not None and sessions.table.close(sessions.respond))
            try:
                self.respond, self.table = sessions.open()
            except SessionFailed:
                sys.exit(1)
            self.system, self.ending = sessions.system, sessions.ending
        else:
            self.system, self.ending = _session(args.hold_file)
            self.respond, self.table = _build_brain(args, self.prof, self.face, self.ending)

    def live_table(self):  # this session's table (a warm process's next session has its own); defined before anything
        return self.sessions.table if self.sessions is not None else self.table  # that reads it (hear_table runs at load, 12-12)

    def live_respond(self):
        return self.sessions.respond if self.sessions is not None else self.respond

    def load_tts(self):
        args, voice = self.args, self.voice
        # the opening line, written by the session's LLM while the models load (roplay.voice.greeting)
        self.greeting = [start_greeting(args, self.prof) if args.cmd == "loop" else None]
        tts_ = self.tts_ = self.tts() if args.cmd == "loop" else None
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

    def vendor_streaming(self, G2AudioIn):
        args, system, respond = self.args, self.system, self.respond
        from roplay.voice.registry import STT_BACKENDS, _load
        from roplay.voice.streaming import StreamingListener
        from roplay.voice.system_state import follow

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
        follow(system, out=self.out, respond=respond, ending=self.ending)
        system.start()
        for _ in run_streaming(turns, respond, self.tts_, self.out, self.voice, system=system):
            pass
        system.end("the loop returned")
        self.ending.begin(system.why).join()

    def vendor_utterances(self, G2AudioIn):
        args = self.args
        mic = G2AudioIn()
        if args.cmd == "listen":
            s = self.stt()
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
        for _ in run(mic, self.stt(), self.respond, self.tts_, self.out, self.voice, args.language):
            pass


class _HalLoop:
    """main()'s HAL path (raw HAL mic -> our VAD -> streaming STT, all on the Thor): what main() set up there as
    locals and closures, and its session loop, in main()'s order (`run`). The modules main() imported along the way
    are imported at the same points and kept here for the parts that use them later."""

    def __init__(self, m: _Main):
        self.m = m
        self.HalMic = self.Segmenter = self.StreamingListener = self.Mvdr = self._load = self.STT_BACKENDS = None
        self.load_role = self.recheck = self.LAYERS = self.Vocab = self.RoleProfile = None
        self.follow = self.resume_line = None
        self.fb = self.edits = self.main_stt = self.final = self.beam = self.listener = None
        self.hot_now = self.cur_vocab = self.interrupt = self.judge = self.sink = self.models = None
        self.deaf = [False]  # this utterance is dropped (heard while the process was parked)

    def run(self):
        m = self.m
        vocab, hot = self.load_vocab()
        f_turn = self.load_models(vocab, hot)
        vocab.on_change(self.on_vocab)
        self.hear_table(vocab)
        self.make_listener()
        endpoint = self.make_endpoint(f_turn)
        self.wire_interrupt()
        self.wire_barge()
        self.start_mics(endpoint)
        while True:  # one session; a warm process (sessions) parks after it and may serve the next
            self.session()
            if m.sessions is None:
                m.system.end("the loop returned")
                m.ending.begin(m.system.why).join()
                return
            if not self.next_session():
                return

    # -- the words and the models
    def load_vocab(self):
        args = self.m.args
        from roplay.runtime.g2.voice.hal_audio import HalMic
        from roplay.runtime.g2.voice.segment import Segmenter
        from roplay.voice.registry import STT_BACKENDS, _load
        from roplay.voice.streaming import StreamingListener

        from roplay.runtime.g2.voice.segment import Mvdr

        self.HalMic, self.Segmenter, self.StreamingListener, self.Mvdr = HalMic, Segmenter, StreamingListener, Mvdr
        self.STT_BACKENDS, self._load = STT_BACKENDS, _load
        self.fb = None if args.no_fallback else make_stt(args.stt_fallback, None)
        from roplay.role import load_role
        from roplay.voice import recheck

        from roplay.voice.vocab import LAYERS, Vocab, load_edits

        self.load_role, self.recheck, self.LAYERS, self.Vocab = load_role, recheck, LAYERS, Vocab
        # boosted words (configs/vocab): core + the role's lists + the persona's + the task's,
        # then the operator's edits from the console's Setup ($ROPLAY_DATA/words.json)
        self.edits = load_edits(os.path.join(os.environ.get("ROPLAY_DATA", "/data/roplay"), "words.json")).get(args.role)
        # the live brain's role when there is one: the table job's menu is what's on the table (the scene)
        from roplay.role import RoleProfile

        self.RoleProfile = RoleProfile
        vocab = self.session_vocab(self.m.respond)
        hot = vocab.words()
        logging.getLogger("roplay.voice").info("[voice] vocab   %s (%d words)", vocab.describe(), len(hot))
        return vocab, hot

    def session_vocab(self, respond):
        args = self.m.args
        brain = getattr(respond, "brain", None)
        live_role = getattr(brain, "role", None)
        # (the gestures offered to the brain, `act`'s clips: boosted and in the re-check prompt, vocab BOOST_ONLY)
        clips = list(getattr(getattr(brain, "tb", None), "clips", None) or [])
        return self.Vocab.for_session(live_role if isinstance(live_role, self.RoleProfile) else self.load_role(args.role),
                                      args.persona, (args.vocab or "").split(","), edits=self.edits, gestures=clips)

    def load_models(self, vocab, hot):
        """The STTs (and the end-of-turn model: its future is returned) -> self.main_stt, self.final."""
        args, recheck, _load, STT_BACKENDS = self.m.args, self.recheck, self._load, self.STT_BACKENDS
        # the models load side by side (one after another took ~27 of the ~31 s to "ready", 11-30)
        from concurrent.futures import ThreadPoolExecutor

        # transformers' lazy importer isn't thread-safe: with the loaders importing from it side by
        # side, Whisper's `from transformers import pipeline` failed ("cannot import name") on every
        # start from 11-30 12:03. Resolve the names here first (~6 s; total load time unchanged).
        from transformers import WhisperFeatureExtractor, pipeline  # noqa: F401

        pool =ThreadPoolExecutor(max_workers=2, thread_name_prefix="load")
        f_final = (pool.submit(timed_load, args.final_stt, lambda: _load(STT_BACKENDS, args.final_stt))
                   if args.final_stt and args.final_stt != args.stt else None)
        f_turn = None
        if args.endpoint == "smart":
            from roplay.models.registry import registry

            f_turn = pool.submit(timed_load, "smart-turn", registry("turn").factory("smart"))
        self.main_stt = timed_load(args.stt, lambda: _load(STT_BACKENDS, args.stt,
                                                           **({"boost": hot} if hot and args.stt == "nemotron" else {})))
        self.final = f_final.result() if f_final is not None else None
        pool.shutdown(wait=False)
        # words: boosted and the re-check prompt; set: what a re-check / barge looks for; known: never a near miss
        self.hot_now = {"words": hot, "set": recheck.hot_tokens(vocab.targets()), "known": recheck.known_tokens(vocab.known())}
        self.cur_vocab = [vocab]  # (the session's Vocab: a warm process's next session makes its own)
        return f_turn

    def on_vocab(self, words):  # a layer changed while running (e.g. a new task): re-boost, re-prompt
        hot_now, recheck, main_stt = self.hot_now, self.recheck, self.main_stt
        v = self.cur_vocab[0]
        hot_now["words"], hot_now["set"] = words, recheck.hot_tokens(v.targets())
        hot_now["known"] = recheck.known_tokens(v.known())
        if hasattr(main_stt, "set_boost"):
            main_stt.set_boost(words)

    def hear_table(self, vocab_now):  # S10 (audit VO-09): each look's item names -> the STT boost and the recheck
        LAYERS = self.LAYERS
        t = self.m.live_table()
        if t is not None and hasattr(t, "known_words"):  # the job's own words are never re-heard as an item
            t.known_words = lambda v=vocab_now: v.words([k for k in LAYERS if k != "scene"])
        if t is not None and hasattr(t, "on_words"):
            t.on_words = lambda words, v=vocab_now: v.add_words("scene", words)
            if getattr(t, "seen_words", None):
                t.on_words(list(t.seen_words))

    # -- the listener and the end of a turn
    def make_listener(self):
        m, recheck = self.m, self.recheck
        args = m.args
        beam = None
        if args.beam == "mvdr" and args.front == "thor":
            beam = self.Mvdr(state_path=os.path.join(os.environ.get("ROPLAY_DATA", "/tmp"), "mvdr_state.npz"))
        self.beam = beam
        save_beam = (lambda: beam.save()) if beam is not None else None
        if streaming_backend(args.stt):
            self.listener = self.StreamingListener(
                self.main_stt, self.fb, args.language, final=self.final, on_end=save_beam,
                final_when=None if args.recheck == "all" else
                (lambda utt, text: recheck.reason(
                    text, self.hot_now["set"], barge=self.judge.is_barge(utt.stream_id), known=self.hot_now["known"],
                    speech_s=recheck.speech_seconds(utt.audio.seconds, utt.silence_ms),
                    slow_wps=recheck.MIN_WORDS_PER_S if m.args.recheck_slow else 0.0)),
                final_prompt=lambda: (", ".join(self.hot_now["words"]) + ". " + self.interrupt.speaking[-300:]).strip(" ."),
                recites=lambda text, _prompt: recited(text, self.interrupt.speaking[-300:]))
        else:  # utterance STT: wrap it so the same sink/turns interface works
            self.listener = self.StreamingListener(_WholeTurn(self.main_stt), None, args.language, on_end=save_beam)

    def make_endpoint(self, f_turn):
        m, listener = self.m, self.listener
        face, respond, sessions = m.face, m.respond, m.sessions
        endpoint = f_turn.result() if f_turn is not None else None
        if endpoint is not None and face is not None:
            # eyes to thinking at the first end-of-turn check, not once the turn is confirmed
            # (a motion "I heard you" cue -- a nod -- would hang off the same moment)
            smart_f = endpoint

            def endpoint(audio, _smart=smart_f):
                face.heard()
                return _smart(audio)
        if endpoint is not None and hasattr(respond, "prepare"):
            # speculative start: each end-of-turn check (the speaker has been quiet 250 ms) also
            # finishes a copy of the transcript and starts the brain's first decision on it; the
            # brain takes it over if the final transcript has the same words (brain_link)
            # (this session's brain: a warm process's next session has its own)
            listener.on_peek = (lambda words: getattr(sessions.respond, "prepare", lambda w: None)(words)) \
                if sessions is not None else respond.prepare
            smart = endpoint

            def endpoint(audio, _smart=smart):
                listener.peek()
                return _smart(audio)
        return endpoint

    # -- who may cut in, and what it stops
    def wire_interrupt(self):
        m = self.m
        out, prof, face, live_table, live_respond = m.out, m.prof, m.face, m.live_table, m.live_respond
        interrupt = self.interrupt = Interrupt()
        if hasattr(out, "cancel"):
            interrupt.on("cancel", out.cancel)
            # no "pause" hook: a possible barge-in changes nothing audible (ducking the voice felt
            # wrong live); the reply stops outright once a real word is heard (hold)
            from roplay.voice.persona_live import hold_hook

            on_hold = hold_hook(out, prof)  # a real word: stop (the Hothead finishes its words first)
            interrupt.on("hold", on_hold)
            interrupt.on("resume", getattr(on_hold, "cancel_pending", lambda: None))
            interrupt.on("cancel", getattr(on_hold, "cancel_pending", lambda: None))
            interrupt.on("resume", out.resume)
        # a real word over the robot holds the arm too (while it moves): with the words that held it (S8)
        interrupt.on("hold", lambda: live_table() is not None and live_table().reflex.trip(interrupt.hold_why))
        # speech (a possible barge-in or a real word): the ready-plan loop starts no new background work for a moment
        for ev in ("pause", "hold"):
            interrupt.on(ev, lambda: live_table() is not None and hasattr(live_table(), "ready_hold")
                         and live_table().ready_hold("the person is speaking"))
        # the job in progress (a tool that may move the arm): while it runs, only a stop word, a correction or
        # words naming an item / the bin stop it; other speech is answered after it (12-08 decision, VO-01/02)
        interrupt.job = lambda: getattr(live_respond(), "tool_running", lambda: None)()
        from roplay.voice.sight_live import set_voice

        set_voice(interrupt, live_respond)  # sight turns' gate ($ROPLAY_SIGHT=1 only): listening / deciding / speaking
        if face is not None:
            from roplay.voice.persona_live import wire_face

            interrupt.on("pause", lambda: face("listening"))
            wire_face(face, prof, interrupt)

    def item_words(self):  # what the job is about: the table's items as the eyes saw them, the order's words (not
        # the whole hot set: "hello" / "thanks" / "table" from a bystander must not stop the arm); no table job:
        # the hot words
        t = self.m.live_table()
        return set(t.item_words()) if t is not None and hasattr(t, "item_words") else set(self.hot_now["set"])

    def say_back(self):  # RESUME: the persona's "I'm back" line, if it has one
        m = self.m
        tts_, out = m.tts_, m.out
        line = self.resume_line(m.prof)
        if line and tts_ is not None and out is not None:
            logging.getLogger("roplay.voice").info("[voice] resume  %r", line)
            speak(line, tts_, out, m.voice, wait=False, memory=self.interrupt.memory)

    def barge_sink(self, kind, *a):
        sessions, deaf = self.m.sessions, self.deaf
        if sessions is not None:  # parked: nothing heard reaches the STT (whole utterances, from a begin)
            if kind == "begin":
                deaf[0] = sessions.deaf.is_set()
            if deaf[0]:
                return
        if kind in ("barge", "begin"):
            self.judge.on_event(kind, *a)
        self.sink(kind, *a)

    def wire_barge(self):
        m, interrupt, listener = self.m, self.interrupt, self.listener
        tts_, out, voice, face = m.tts_, m.out, m.voice, m.face
        from roplay.voice.barge import BargeJudge

        judge = self.judge = BargeJudge(interrupt, hot=lambda: self.hot_now["set"], items=self.item_words)
        from roplay.voice.system_state import follow, resume_line

        self.follow, self.resume_line = follow, resume_line
        if tts_ is not None and out is not None:  # a line with no reply being spoken (a gesture's apology after
            from roplay.voice.brain_link import set_off_turn_speaker  # the turn: roplay.social.gesture_runner)

            set_off_turn_speaker(lambda line: speak(line, tts_, out, voice, wait=False, memory=interrupt.memory))

        listener.on_partial, listener.on_final = judge.on_partial, judge.on_final
        self.sink = face.tap(listener) if face is not None else listener

    # -- the mics
    def start_mics(self, endpoint):
        m, interrupt = self.m, self.interrupt
        args = m.args
        seg = None  # (the Thor's own segmenter, below; the board cuts the turns itself)
        if args.front == "board":  # the voice board cuts the turns; we answer its end-of-turn questions
            from roplay.runtime.g2.voice.front_link import BoardFront

            board = BoardFront(self.barge_sink, endpoint=endpoint, quick=lambda: interrupt.paused)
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
            from roplay.runtime.g2.voice.agc import maybe_agc

            seg = self.Segmenter(maybe_agc(self.barge_sink, args.agc), beam=self.beam, endpoint=endpoint, residual=residual)
            seg.quick_end = lambda: interrupt.paused  # the reply waits on this turn: end it at first pause
            self.HalMic(seg)
        _record_voice(seg=seg, out=m.out, listener=self.listener)  # $ROPLAY_RECORD=1 only (roplay.recording)
        self.models = (f"stt {args.stt}{' + ' + args.final_stt if self.final is not None else ''}, tts {args.tts}, "
                       f"brain {args.brain}")

    # -- one session after another
    def session(self):
        """One session, from its system state joined to the loop until its turns end."""
        m, interrupt, listener = self.m, self.interrupt, self.listener
        sessions, tts_, out, voice, face, prof = m.sessions, m.tts_, m.out, m.voice, m.face, m.prof
        if sessions is not None:
            m.system, m.ending, m.respond = sessions.system, sessions.ending, sessions.respond
        system, ending, respond, args = m.system, m.ending, m.respond, m.args
        self.follow(system, interrupt=interrupt, out=out, respond=respond, face=face, say=self.say_back, ending=ending,
                    go=lambda r=respond: greet(m.args, prof, r, tts_, out, voice, face, m.greeting[0], interrupt.memory))
        _record_watch(system, interrupt)  # (the recorder's writer reads them: nothing on their paths)
        system.start()  # (paused or muted already: listening, but nothing said until RESUME / Go)
        from roplay.models.provenance import line

        loaded = f"{self.models} | {line(session_models(args))}"  # slot=model@version: the console's Starting list
        step("models", None, loaded if sessions is None or sessions.served <= 1 else f"warm (reused): {loaded}")
        announce_ready(None if system.blocked() else tts_, out, voice, m.t_start)
        if not system.blocked():
            greet(args, prof, respond, tts_, out, voice, face, m.greeting[0], interrupt.memory)
        if sessions is None:
            turns = save_turns(listener.turns(), args.save_dir)
        else:
            turns = save_turns(sessions.turns(listener.out), args.save_dir)
        if args.cmd == "listen":
            for _ in turns:
                pass
        filler = make_filler(tts_, voice) if args.filler_after > 0 and tts_ is not None else None
        for _ in run_streaming(turns, respond, tts_, out, voice, face=face, interrupt=interrupt, filler=filler,
                               filler_after_s=args.filler_after, system=system):
            pass

    def next_session(self) -> bool:
        """The warm hold after a session: park, then open the next request's session (False: no request, it returned)."""
        m, interrupt, listener = self.m, self.interrupt, self.listener
        sessions = m.sessions
        sessions.finish()  # the session's finishers ran (the arm home, its record); exits unless it parks
        req = sessions.park()  # muted, deaf, robot released; the next session's request, or it exits
        if req is None:  # (only when exit returns: tests)
            return False
        from roplay.runtime.g2.voice.warm import SessionFailed, switch_log

        switch_log(req.get("log"), req.get("out"))
        m.t_start = time.time()
        interrupt.speaking = ""
        dropped = sessions.drain(listener.out)
        try:
            sessions.open(req["argv"])  # a new brain, table job, SystemState and Ending; its steps logged
        except SessionFailed:
            sys.exit(1)
        m.greeting[0] = start_greeting(m.args, m.prof)  # this session's scenario (args: the new request's)
        logging.getLogger("roplay.voice").info("[voice] warm    session %d: %s (%d old turns dropped)",
                                               sessions.served, " ".join(req["argv"])[:300], dropped)
        vocab = self.session_vocab(sessions.respond)  # this table's words
        self.cur_vocab[0] = vocab
        self.on_vocab(vocab.words())
        vocab.on_change(self.on_vocab)
        self.hear_table(vocab)
        return True


def _build_brain(args, prof, face, ending=None):
    """One session's brain (and table job: None for talk only) -> (respond, table). Its Starting steps
    (the arm, the eyes) are logged here; a failing one exits (SystemExit). `ending`: where the table
    job's close goes (None: the caller adds it -- warm.Sessions)."""
    table = None  # demo 1's table job (--brain tools, scenario cleanup)
    if args.brain == "tools" and not getattr(args, "_switch_inner", False):
        from roplay import switch

        if switch.mode() != "off":  # $ROPLAY_SCENARIO_SWITCH=auto: the brain swaps scenarios by voice; =<id>: pinned
            from roplay.switch.live import build_switching

            return build_switching(args, prof, face, ending, _build_brain, _close_on_exit)
    if args.brain == "echo":
        respond = echo
    elif args.brain == "tools":
        from roplay.voice.brain_link import BrainVoice, stub_brain

        if args.scenario == "cleanup":  # demo 1: the table job, the twin's or the real arm
            respond, table = _cleanup_session(args, prof, ending)
        elif args.scenario == "social":  # checkpoint 1.5: chat, sight, gestures, no table (roplay.social.session_live)
            respond, table = _social_session(args, prof, ending)
        elif args.scenario == "ping_pong":  # ping pong (roplay/rally/live.py): the twin; the real arm after robot day
            respond, table = _ping_pong_session(args, prof, ending)
        else:
            respond = BrainVoice(stub_brain(args.role, prof or args.persona, args.decider_url))
        if face is not None:
            from roplay.voice.persona_live import receipt_face

            respond.brain.on_receipt = receipt_face(face, respond.brain.persona, respond.brain.tb.world)
        logging.getLogger("roplay.voice").info("[voice] brain   tools role=%s persona=%s scenario=%s decider=%s",
                                               args.role, args.persona, args.scenario, args.decider_url)
    else:
        respond = _chat_brain(args, prof, face)
    return respond, table


def _cleanup_session(args, prof, ending):
    """_build_brain's cleanup session -> (respond, table); a failing Starting step exits (SystemExit)."""
    from roplay.voice.brain_link import BrainVoice

    from roplay.models.registry import make
    from roplay.orchestrator.decider import PrefetchDecider
    from roplay.voice.table_live import TableLive

    dec = PrefetchDecider(make("decider", url=args.decider_url, timeout=DECIDER_TIMEOUT_S))  # Gemma on Edge-LLM (models.yaml)
    try:
        eyes = args.eyes if args.eyes != "auto" else ("local" if args.arm == "real" else "off")
        if getattr(args, "ready_plans", None) is not None:  # (TableLive.open reads it)
            os.environ["ROPLAY_READY_PLANS"] = "1" if args.ready_plans == "on" else "0"
        if args.speed == "operator":  # read once when the arm is made (speed_policy.operator_only: loud)
            os.environ["ROPLAY_OPERATOR_ONLY"] = "1"
        from roplay import skillsets

        # (the persona x scenario skill set: on the real arm `act` offers the cleared gestures it allows --
        # configs/scenarios/cleanup.yaml wave, nod, bow -- played by the real gesture player)
        ss = skillsets.for_session(args.persona, "cleanup", os.environ.get("ROPLAY_DATA", "/data/roplay"),
                                   args.skill_set)
        table = TableLive.open(args.table_scene, prof or args.persona, dec, arm=args.arm,
                               arms=("left", "right") if args.arms == "both" else (args.arms,),
                               eyes=None if eyes == "off" else eyes, skill_set=ss)
    except Exception as e:  # noqa: BLE001 -- gate closed, no GDK, bad scene: don't start talking
        logging.getLogger("roplay.voice").error("[voice] arm     not started: %s", e)
        step("arm", f"{type(e).__name__}: {e}")
        sys.exit(1)
    table.models = session_models(args)  # into its session record (a4/*_live_*.json)
    g = (getattr(table, "out", None) or {}).get("gestures")
    step("arm", None, f"{args.arm} arm up" + (" (GDK connected)" if args.arm == "real" else "")
         + (f"; gestures ({g['kind']}): {', '.join(g['names']) or 'none: ' + g['why']}" if g else ""))
    pf = (getattr(table, "out", None) or {}).get("preflight")
    if pf is not None:  # B3's motion preflight (S6), run as the real arm came up: its warnings, shown
        w = pf.get("warnings") or []
        step("preflight", None, f"{len(w)} warning(s): " + "; ".join(w)[:280] if w else "no warnings")
    if table.eyes is not None:
        why = eyes_check(table.eyes)
        step("eyes", why, type(table.eyes).__name__)
        if why:
            sys.exit(1)
    respond = BrainVoice(table.brain)
    respond.job_items = table.item_words  # a stop / item word reaches a job with no reply attached too
    respond.hear_as = table.hear_items  # "The canon." -> "The can." (a misheard name of a seen thing)
    _observe(table, "cleanup")
    _record(table, "cleanup", args)
    if ending is not None:
        _close_on_exit(table, respond, ending)
    return respond, table


def _social_session(args, prof, ending):
    """_build_brain's social session -> (respond, table); a failing Starting step exits (SystemExit)."""
    from roplay.voice.brain_link import BrainVoice

    from roplay.models.registry import make
    from roplay.orchestrator.decider import PrefetchDecider
    from roplay.social.session_live import SocialLive

    dec = PrefetchDecider(make("decider", url=args.decider_url, timeout=DECIDER_TIMEOUT_S))
    try:
        if args.speed == "operator":  # the console's speed setting, as the table session (speed_policy D1)
            os.environ["ROPLAY_OPERATOR_ONLY"] = "1"
        from roplay import skillsets

        ss = skillsets.for_session(args.persona, "social", os.environ.get("ROPLAY_DATA", "/data/roplay"), args.skill_set)
        table = SocialLive.open(prof or args.persona, dec, arm=args.arm, scene_path=args.table_scene, skill_set=ss)
    except Exception as e:  # noqa: BLE001 -- no GDK, gate closed: don't start talking
        logging.getLogger("roplay.voice").error("[voice] arm     not started: %s", e)
        step("arm", f"{type(e).__name__}: {e}")
        sys.exit(1)
    g = table.gestures
    step("arm", None, f"{args.arm} arm up" + (" (GDK connected)" if args.arm == "real" else "")
         + f"; gestures ({g.kind}): {', '.join(g.names) or 'none: ' + g.why}"
         + f"; sight {'on' if table.sight is not None else 'off'}, speech turns "
         + ("see" if table.seeing is not None else "text only"))
    respond = BrainVoice(table.brain)
    respond.job_items = table.item_words
    _observe(table, "social")
    _record(table, "social", args)
    if ending is not None:
        _close_on_exit(table, respond, ending)
    return respond, table


def _ping_pong_session(args, prof, ending):
    """_build_brain's ping_pong session -> (respond, table); a failing Starting step exits (SystemExit)."""
    from roplay.models.registry import make
    from roplay.orchestrator.decider import PrefetchDecider
    from roplay.rally.live import RallyLive

    dec = PrefetchDecider(make("decider", url=args.decider_url, timeout=DECIDER_TIMEOUT_S))
    try:
        table = RallyLive.open(prof or args.persona, dec, arm=args.arm)  # `table`: run.py's live-arm hooks
    except Exception as e:  # noqa: BLE001 -- the real arm isn't cleared yet, no twin: don't start talking
        logging.getLogger("roplay.voice").error("[voice] arm     not started: %s", e)
        step("arm", f"{type(e).__name__}: {e}")
        sys.exit(1)
    table.models = session_models(args)  # into its session record (ping_pong/*_live_*.json)
    step("arm", None, f"{args.arm} arm up")
    respond = table.voice  # stop words (partial or final) reach the arm mid-point; chatter doesn't
    _observe(table, "ping_pong")
    _record(table, "ping_pong", args)
    if ending is not None:
        _close_on_exit(table, respond, ending)
    return respond, table


def _chat_brain(args, prof, face):
    """_build_brain's chat-only LLM (--brain llm) -> respond."""
    from roplay.role import load_role

    role = load_role(args.role)
    from roplay.voice.persona_live import reply_style

    addon = prof.character.prompt if prof is not None else ""
    if args.persona_prompt:  # edited in an older console's Setup
        with open(args.persona_prompt) as f:
            addon = f.read().strip()
    style, soft = reply_style(prof)
    from roplay.models.registry import make

    respond = make("llm_chat", url=args.llm_url, model=args.llm_model, soft_chars=soft,  # llama.cpp Qwen3-4B
                   system=compose_system(role.system_prompt, addon, style=style)
                   + (MOOD_STYLE if face is not None else ""))
    logging.getLogger("roplay.voice").info("[voice] brain   role=%s persona=%s scenario=%s", role.role_id,
                                           args.persona, args.scenario)
    return respond


_SESSION = None


def session_models(args) -> list:
    """The models this session uses, slot by slot with a cheap version (roplay.models.provenance): for
    its record and the console's `models` step."""
    try:
        from roplay.models.provenance import voice_models

        return voice_models(lambda k: getattr(args, k, None))
    except Exception as e:  # noqa: BLE001 -- provenance is a record, never a reason not to start
        return [{"error": f"{type(e).__name__}: {e}"}]


def step(name: str, fail: Optional[str], detail: str = "") -> None:
    """One start-up step for the console's Starting list: ``[voice] step    <name> ok: <detail>`` or
    ``... <name> fail: <why>`` (roplay.runtime.g2.console.voicelog reads it)."""
    lg = logging.getLogger("roplay.voice")
    if fail:
        lg.error("[voice] step    %s fail: %s", name, " ".join(str(fail).split())[:300])
    else:
        lg.info("[voice] step    %s ok: %s", name, detail)


def eyes_check(eyes) -> Optional[str]:
    """Why the eyes can't look (None: they can): the looker's own check, if it has one."""
    fn = getattr(eyes, "check", None)
    try:
        return fn() if callable(fn) else None
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"


def _session(hold: Optional[str] = None):
    """(SystemState, Ending) for this process, made once; SIGTERM ends the session from then on.
    Before 12-04 SIGTERM went straight to table.close() inside the signal handler: it ran on the
    main thread wherever that was (an exception from it was swallowed by the turn's handler, and
    the loop talked on), and live.sh SIGKILLed it 1 s later, before the session log was written."""
    global _SESSION
    if _SESSION is None:
        from roplay.voice.system_state import Ending, SystemState

        system, ending = SystemState(hold=hold), Ending()
        ending.on_signals(system)
        _SESSION = system, ending
    return _SESSION


def _observe(table, scenario: str) -> None:
    """The session's process manager (roplay.processes, M0: observe only; $ROPLAY_PROCESSES=0 turns it off). Before
    _close_on_exit: the session's close then also closes the manager."""
    try:
        from roplay.processes import observe_session

        observe_session(table, scenario)
    except Exception:  # noqa: BLE001 -- the manager never stops a session starting
        logging.getLogger("roplay.voice").exception("[voice] process manager not attached")


def _record(table, scenario: str, args) -> None:
    """The session recorder (roplay.recording; off unless $ROPLAY_RECORD=1): the brain's requests, tools, the robot's
    state, the head frames, on one clock. Before _close_on_exit: the session's close then also closes the recorder.
    Never stops a session starting. On: a `recording` step on the console's Starting list (people are recorded)."""
    try:
        from roplay import recording

        if not recording.enabled():
            return
        rec = recording.record_session(table, scenario, models=getattr(table, "models", None) or session_models(args),
                                       persona=args.persona)
        if rec is not None:
            from roplay.recording.retention import DEFAULT_KEEP_DAYS, KEEP_DAYS_ENV

            days = os.environ.get(KEEP_DAYS_ENV, str(DEFAULT_KEEP_DAYS)).rstrip("0").rstrip(".")
            step("recording", None, f"ON: voices, faces and the robot are recorded on this machine only "
                                    f"(session {rec.id}, kept {days} days)")
    except Exception:  # noqa: BLE001 -- the recorder never stops a session starting
        logging.getLogger("roplay.voice").exception("[voice] record  not attached")


def _record_voice(seg=None, out=None, listener=None) -> None:
    """The mic (raw + beamformed), the speaker as played and the STT, tapped once per process for the recorder."""
    try:
        from roplay import recording

        if recording.enabled():
            recording.attach_voice(seg=seg, out=out, listener=listener)
    except Exception:  # noqa: BLE001
        logging.getLogger("roplay.voice").exception("[voice] record  voice not tapped")


def _record_watch(system, interrupt) -> None:
    try:
        from roplay import recording

        if recording.enabled():
            recording.watch_system(system, interrupt)
    except Exception:  # noqa: BLE001
        logging.getLogger("roplay.voice").exception("[voice] record  system not watched")


def _close_on_exit(table, respond, ending) -> None:
    """The arm goes home and the session log is written however the session ends: system STOP
    (the console), SIGTERM, the loop returning (all through the Ending), or Ctrl-C (atexit)."""
    import atexit

    atexit.register(table.close, respond)
    ending.add("arm", lambda: table.close(respond, join_s=5.0))


def make_filler(tts_, voice):
    """The persona's fillers (qwen3.fillers, else loop.FILLERS) that can play at once: on the Qwen3
    sidecar only lines in this voice's phrase cache; on another TTS (Kokoro, ~100 ms) any."""
    from roplay.voice.loop import FILLERS, filler_picker

    main = getattr(tts_, "_get_main", lambda: tts_)()
    lines = tuple(voice.for_backend("qwen3").get("fillers") or FILLERS) if hasattr(voice, "for_backend") else FILLERS
    if hasattr(main, "_phrase") and hasattr(main, "_locked"):
        name = main._locked(voice)
        return filler_picker(lines, (lambda t: main._phrase(name, t) is not None) if name else (lambda t: False))
    return filler_picker(lines)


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


def timed_load(name: str, load):
    """Load one model, logging how long it took (startup: what the ~30 s to "ready" is made of)."""
    t0 = time.time()
    model = load()
    logging.getLogger("roplay.voice").info("[voice] load    %s in %.1f s", name, time.time() - t0)
    return model


def announce_ready(tts_, out, voice, t_start: float) -> None:
    """Models loaded and the mics live: log it (the console turns STARTING into LIVE on this
    line) and tell the room. Before 11-30 "ready" was said at TTS load, ~30 s before the STT
    models finished loading and the voice board connected, and the robot ignored the first words."""
    logging.getLogger("roplay.voice").info("[voice] ready   listening, %.1f s after start", time.time() - t_start)
    if tts_ is not None and out is not None:
        speak(READY_LINE, tts_, out, voice)


def start_greeting(args, prof):
    """This session's greeting job (roplay.voice.greeting), started: its LLM line, written from the
    scenario x the persona while the session warms up; None when it won't greet (--greet off)."""
    if args.greet == "off":
        return None
    from roplay.voice.greeting import start_greeting as start

    return start(args.scenario or args.role, prof, args.brain, decider_url=args.decider_url, llm_url=args.llm_url,
                 llm_model=args.llm_model, always=args.greet == "on")


def greet(args, prof, respond, tts_, out, voice, face=None, job=None, memory=None) -> None:
    """The greeting once listening (--greet; auto = the persona's greets_first): the line the session's
    LLM wrote (``job``, roplay.voice.greeting) or its fallbacks. The brain is told it was said, so its
    first reply follows on from it; ``memory`` (the echo checks') hears it as the robot's own words."""
    if args.greet == "off" or tts_ is None or out is None:
        return
    from roplay.voice.greeting import fallback_line, greet_log
    from roplay.voice.persona_live import emotion

    if job is not None:
        line, source = job.line()
    else:
        from roplay.role import load_role

        line, source = fallback_line(prof, load_role(args.role), always=args.greet == "on")
    if not line:
        return
    greet_log(line, source)
    if face is not None and emotion(prof, "greet"):
        face.send(emotion=emotion(prof, "greet"), hold=3.0)
    speak(line, tts_, out, voice, memory=memory)
    if hasattr(respond, "greeted"):
        respond.greeted(line)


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
