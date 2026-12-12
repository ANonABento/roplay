"""Voice stack logic that needs no robot, GPU or models."""

import numpy as np
import pytest

from roplay.runtime.g2.voice.audio_in import Assembler
from roplay.runtime.g2.voice.wire import VAD_BEGIN, VAD_END, VAD_NONE, VAD_PROC, pack, read_frame
from roplay.voice.audio import from_pcm16, resample, split_sentences, to_pcm16
from roplay.voice.registry import FallbackSTT, FallbackTTS
from roplay.voice.types import Audio, Transcript
from roplay.voice.voices import load_voices



@pytest.fixture(autouse=True)
def _own_cache_dir(tmp_path, monkeypatch):
    """The TTS client keeps opener / phrase audio under $ROPLAY_DATA: never a shared folder in tests."""
    monkeypatch.setenv("ROPLAY_DATA", str(tmp_path))

def pcm(n, v=1000):
    return np.full(n, v, dtype="<i2").tobytes()


def test_pcm_roundtrip_and_resample():
    a = Audio(np.sin(np.linspace(0, 20, 24000)).astype(np.float32) * 0.5, 24000)
    b = from_pcm16(to_pcm16(a), 24000)
    assert np.max(np.abs(a.samples - b.samples)) < 1e-3
    r = resample(a, 16000)
    assert r.rate == 16000 and len(r.samples) == 16000 and abs(r.seconds - a.seconds) < 1e-3


def test_stereo_pcm_is_downmixed():
    stereo = np.array([1000, 3000] * 10, dtype="<i2").tobytes()
    a = from_pcm16(stereo, 16000, channels=2)
    assert len(a.samples) == 10 and np.allclose(a.samples, 2000 / 32768)


def test_split_sentences():
    assert split_sentences("Hi! What can I get you? One burger.") == ["Hi!", "What can I get you?", "One burger."]
    assert split_sentences("你好。要什么？") == ["你好。", "要什么？"]
    long = "word " * 100
    parts = split_sentences(long, max_chars=50)
    assert all(len(p) <= 51 for p in parts) and " ".join(parts).split() == long.split()


def test_wire_roundtrip():
    frame = pack(VAD_PROC, 16000, 1, 7, 123.5, pcm(320))
    buf = memoryview(frame)
    pos = [0]

    def recv_exact(n):
        out = bytes(buf[pos[0]:pos[0] + n])
        pos[0] += n
        return out

    vad, rate, ch, sid, t, data = read_frame(recv_exact)
    assert (vad, rate, ch, sid, t, len(data)) == (VAD_PROC, 16000, 1, 7, 123.5, 640)


def test_assembler_cuts_turns_on_vad_flags():
    asm = Assembler()
    assert asm.feed(VAD_NONE, 16000, 1, 1, 0.0, pcm(160)) is None  # outside a turn: dropped
    assert asm.feed(VAD_BEGIN, 16000, 1, 1, 1.0, pcm(1600)) is None
    assert asm.feed(VAD_PROC, 16000, 1, 1, 1.1, pcm(1600)) is None
    utt = asm.feed(VAD_END, 16000, 1, 1, 1.2, pcm(1600))
    assert utt is not None and abs(utt.audio.seconds - 0.3) < 1e-6 and utt.t_begin == 1.0 and utt.t_end == 1.2
    # BEGIN while a turn is open closes the previous turn
    asm.feed(VAD_BEGIN, 16000, 1, 2, 2.0, pcm(1600))
    prev = asm.feed(VAD_BEGIN, 16000, 1, 3, 3.0, pcm(800))
    assert prev is not None and prev.stream_id == 2
    assert asm.flush(4.0).stream_id == 3 and asm.flush(5.0) is None


def test_assembler_max_length():
    asm = Assembler(max_s=0.2)
    asm.feed(VAD_BEGIN, 16000, 1, 1, 0.0, pcm(1600))
    assert asm.feed(VAD_PROC, 16000, 1, 1, 0.1, pcm(1600)) is not None


class Boom:
    name = "boom"

    def transcribe(self, audio, language=None):
        raise RuntimeError("cuda oom")

    def stream(self, text, voice):
        raise RuntimeError("cuda oom")
        yield  # pragma: no cover


class Ok:
    name = "ok"

    def transcribe(self, audio, language=None):
        return Transcript("hello")

    def stream(self, text, voice):
        yield Audio(np.zeros(10, np.float32), 16000)


def test_stt_fallback_and_permanent_switch():
    loaded = []
    stt = FallbackSTT(lambda: Boom(), lambda: (loaded.append(1), Ok())[1], max_failures=2)
    assert stt.transcribe(Audio(np.zeros(10, np.float32), 16000)).backend == "ok"
    assert not stt.switched
    stt.transcribe(Audio(np.zeros(10, np.float32), 16000))
    assert stt.switched and loaded == [1]  # fallback loaded once, lazily


def test_tts_fallback_and_no_fallback():
    voice = load_voices()["default"]
    assert len(list(FallbackTTS(lambda: Boom(), lambda: Ok()).stream("hi", voice))) == 1
    with pytest.raises(RuntimeError):
        list(FallbackTTS(lambda: Boom(), None).stream("hi", voice))


def test_voices_yaml(tmp_path):
    p = tmp_path / "v.yaml"
    p.write_text("hothead:\n  kokoro: {speed: 0.7}\nnewbie:\n  language: Chinese\n")
    v = load_voices(str(p))
    assert v["hothead"].kokoro == {"voice": "am_fenrir", "speed": 0.7}  # merged, not replaced
    assert v["newbie"].language == "Chinese" and v["newbie"].qwen3["speaker"] == "ryan"
    assert set(load_voices("configs/voices.yaml")) >= {"default", "rookie", "burnout", "hothead"}


def test_assembler_sink_sees_turn_as_it_arrives():
    events = []
    asm = Assembler(sink=lambda kind, *a: events.append(kind))
    asm.feed(VAD_NONE, 16000, 1, 1, 0.0, pcm(160))
    asm.feed(VAD_BEGIN, 16000, 1, 1, 1.0, pcm(1600))
    asm.feed(VAD_PROC, 16000, 1, 1, 1.1, pcm(1600))
    asm.feed(VAD_END, 16000, 1, 1, 1.2, pcm(1600))
    assert events == ["begin", "audio", "audio", "audio", "end"]


class FakeSession:
    def __init__(self, boom=False):
        self.n, self.boom = 0, boom

    def feed(self, audio):
        if self.boom:
            raise RuntimeError("gpu")
        self.n += len(audio.samples)
        return f"{self.n} samples"

    def finish(self, language=None):
        return Transcript(f"final {self.n}", language, "fake")


class FakeStreamer:
    def __init__(self, boom=False):
        self.boom = boom

    def session(self):
        return FakeSession(self.boom)


def _one_turn(listener):
    asm = Assembler(sink=listener)
    asm.feed(VAD_BEGIN, 16000, 1, 1, 1.0, pcm(1600))
    asm.feed(VAD_END, 16000, 1, 1, 1.1, pcm(1600))
    return next(listener.turns())


def test_streaming_listener_and_fallback():
    from roplay.voice.streaming import StreamingListener

    utt, tr = _one_turn(StreamingListener(FakeStreamer()))
    assert tr.text == "final 3200" and tr.backend == "fake" and abs(utt.audio.seconds - 0.2) < 1e-6
    utt, tr = _one_turn(StreamingListener(FakeStreamer(boom=True), fallback=Ok()))
    assert tr.text == "hello"  # streaming failed mid-turn -> whole turn to the fallback


def test_segmenter_turns_and_speaker_mute():
    from roplay.runtime.g2.voice.segment import WIN, Segmenter

    events = []
    loud = lambda w: 1.0 if np.abs(w).max() > 0.05 else 0.0  # stand-in for Silero
    seg = Segmenter(lambda k, *a: events.append((k, a)), prob=loud, end_silence_ms=96, start_ms=64)

    def frame(mic, ref, n=WIN):  # 6 ch: 4 mics then 2 reference
        x = np.zeros((n, 6), dtype="<i2")
        x[:, :4], x[:, 4:] = mic, ref
        return x.tobytes()

    t = 0.0
    for mic, ref, k in [(0, 0, 3), (8000, 0, 6), (0, 0, 4)]:  # silence, speech, silence
        for _ in range(k):
            seg.feed(16000, 6, t, frame(mic, ref))
            t += WIN / 16000
    kinds = [k for k, _ in events]
    assert kinds[0] == "begin" and kinds[-1] == "end" and kinds.count("end") == 1
    utt = events[-1][1][0]
    assert 0.2 < utt.audio.seconds < 0.5  # speech + preroll + end silence
    events.clear()
    for _ in range(8):  # speech while the speaker plays: muted, no turn
        seg.feed(16000, 6, t, frame(8000, 8000))
        t += WIN / 16000
    assert not events and seg.stats["muted"] == 8


def test_mvdr_passthrough_then_nulls_directional_noise():
    from roplay.runtime.g2.voice.segment import Mvdr

    rng = np.random.default_rng(0)
    bf = Mvdr()
    x = rng.standard_normal((16000, 4)).astype(np.float32) * 0.1
    y = bf(x)  # before any speech is learned: reference mic, delayed by N-HOP
    lag = Mvdr.N - Mvdr.HOP
    assert np.allclose(y[lag:], x[: len(y) - lag, 0], atol=1e-4)
    # noise: one directional source (same signal, different gains per mic); speech: another
    def mixdown(src, gains):
        return src[:, None] * np.asarray(gains, np.float32)[None, :]
    n_g, s_g = [1.0, -0.8, 0.6, 0.9], [1.0, 1.0, 1.0, 1.0]
    for _ in range(40):  # alternate noise-only and speech+noise blocks, labelled
        noise = rng.standard_normal(2048).astype(np.float32)
        bf(mixdown(noise, n_g)); bf.label(0.0)
        sp, noise = rng.standard_normal(2048).astype(np.float32), rng.standard_normal(2048).astype(np.float32)
        bf(mixdown(sp, s_g) + mixdown(noise, n_g)); bf.label(1.0)
    noise = rng.standard_normal(8192).astype(np.float32)
    out = bf(mixdown(noise, n_g))
    assert np.std(out[2048:]) < 0.1 * np.std(noise)  # directional noise suppressed > 20 dB


def test_clauses_first_piece_early_then_sentences():
    from roplay.voice.loop import clauses

    toks = ["Sure", ", one", " cheese", "burger coming", " right up. Want", " fries with that?", " Great"]
    assert list(clauses(iter(toks))) == ["Sure, one cheeseburger coming right up.", "Want fries with that?", "Great"]
    toks = ["Hi there, welcome in", "! What can I get you", "?"]
    assert list(clauses(iter(toks))) == ["Hi there, welcome in!", "What can I get you?"]
    # one long first sentence: break in front of "on" instead of waiting for the full stop
    toks = ["We", " don't", " have", " a", " fish", " sandwich", " on", " the", " menu.", " Want", " a burger?"]
    assert list(clauses(iter(toks))) == ["We don't have a fish sandwich", "on the menu.", "Want a burger?"]
    # no break word: hard cut after 6 words
    toks = [w + " " for w in "I can totally get you a large cola".split()]
    assert list(clauses(iter(toks)))[0] == "I can totally get you"


def test_segmenter_endpoint_model_ends_turn_early():
    from roplay.runtime.g2.voice.segment import WIN, Segmenter

    loud = lambda w: 1.0 if np.abs(w).max() > 0.05 else 0.0

    def run(endpoint):
        ev = []
        seg = Segmenter(lambda k, *a: ev.append((k, a)), prob=loud, start_ms=64, endpoint=endpoint,
                        quick_end_ms=96, recheck_ms=64, hard_end_ms=960)
        t = 0.0
        for mic, k in [(8000, 8), (0, 40)]:
            for _ in range(k):
                x = np.zeros((WIN, 6), dtype="<i2")
                x[:, :4] = mic
                seg.feed(16000, 6, t, x.tobytes())
                t += WIN / 16000
        return [a[0] for k, a in ev if k == "end"]

    fast = run(lambda audio: 0.9)[0]
    slow = run(lambda audio: 0.1)[0]
    assert fast.t_end < slow.t_end  # complete -> ends at ~96 ms silence; incomplete -> waits to hard end
    assert abs((slow.t_end - fast.t_end) - (960 - 96) / 1000) < 0.07


def _fake_hal_speaker(monkeypatch):
    """A HalSpeaker over a fake HAL node: returns (speaker, published chunks)."""
    import sys
    import types

    from roplay.runtime.g2.voice import hal_audio

    published = []

    class Msg:
        def __init__(self):
            self.info = types.SimpleNamespace()
            self.data = types.SimpleNamespace()

    class Srv:
        class Request:
            def __init__(self):
                self.focus_requester = types.SimpleNamespace()
                self.audio_volume = 0

    fake_msgs = types.SimpleNamespace(AudioPlayback=Msg, FocusResponse=object)
    fake_srvs = types.SimpleNamespace(AbandonAudioFocus=Srv, RequestAudioFocus=Srv, SetVolume=Srv)
    monkeypatch.setitem(sys.modules, "aimdk_msgs", types.SimpleNamespace(msg=fake_msgs, srv=fake_srvs))
    monkeypatch.setitem(sys.modules, "aimdk_msgs.msg", fake_msgs)
    monkeypatch.setitem(sys.modules, "aimdk_msgs.srv", fake_srvs)
    qos = types.SimpleNamespace(QoSProfile=lambda **k: None, ReliabilityPolicy=types.SimpleNamespace(RELIABLE=1),
                                HistoryPolicy=types.SimpleNamespace(KEEP_LAST=1))
    monkeypatch.setitem(sys.modules, "rclpy", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "rclpy.qos", qos)

    class Node:
        node = types.SimpleNamespace(
            create_publisher=lambda *a: types.SimpleNamespace(publish=lambda m: published.append(m.data.data)),
            create_subscription=lambda *a: None,
            get_clock=lambda: types.SimpleNamespace(now=lambda: types.SimpleNamespace(to_msg=lambda: 0)))

        def call(self, *a, **k):
            return types.SimpleNamespace(focus_response=types.SimpleNamespace(focus_gain=True), audio_volume=50)

        def call_nowait(self, *a, **k):
            pass

    return hal_audio.HalSpeaker(volume=None, node=Node()), published


def test_hal_speaker_plays_twice_with_focus_held(monkeypatch):
    """Regression: the second reply (focus already held) crashed with UnboundLocalError."""
    sp, published = _fake_hal_speaker(monkeypatch)
    for _ in range(2):
        sp.play(Audio(np.zeros(1600, np.float32), 16000))
        sp.wait()
    assert len(published) == 2  # 100 ms each, both replies played


def test_hal_speaker_no_fade_between_chunks_that_arrive_in_time(monkeypatch):
    """11-30 "stutter": a 10 ms ramp to zero was slipped between two TTS chunks whenever our
    queue sat empty 50 ms, though the HAL still had ~250 ms buffered. Only a real end ramps."""
    import time as _t

    sp, published = _fake_hal_speaker(monkeypatch)
    tone = Audio((0.5 * np.ones(5120)).astype(np.float32), 16000)  # 0.32 s, like one TTS chunk
    for _ in range(3):
        sp.play(tone)
        _t.sleep(0.15)  # the next chunk comes 150 ms later: well before the buffer runs out
    sp.wait()
    sizes = [len(b) for b in published]
    ramp = 2 * (16000 // 100)
    assert sizes.count(ramp) == 1 and sizes[-1] == ramp  # one ramp, at the very end


def test_mvdr_rerender_reproduces_output_with_same_weights():
    from roplay.runtime.g2.voice.segment import Mvdr

    rng = np.random.default_rng(3)
    bf = Mvdr()
    bf.w = (rng.standard_normal(bf.w.shape) + 1j * rng.standard_normal(bf.w.shape)).astype(np.complex64)
    y = bf(rng.standard_normal((8000, 4)).astype(np.float32))
    r = bf.rerender(3000)
    assert np.allclose(r, y[-3000:], atol=1e-5)
    # the overlap-add tail is rebuilt too: output continues exactly as if never re-rendered
    twin = Mvdr(); twin.w = bf.w.copy()
    rng = np.random.default_rng(3); rng.standard_normal(bf.w.shape); rng.standard_normal(bf.w.shape)
    twin(rng.standard_normal((8000, 4)).astype(np.float32))
    more = rng.standard_normal((1024, 4)).astype(np.float32)
    assert np.allclose(bf(more), twin(more), atol=1e-5)


def test_segmenter_aims_each_turn_at_its_talker():
    """Beam trained on a front talker; a side talker's turn comes out clean, first words too."""
    from roplay.runtime.g2.voice.segment import WIN, Mvdr, Segmenter

    rng = np.random.default_rng(1)
    n_g = np.array([1.0, -0.8, 0.6, 0.9]); front = np.ones(4); side = np.array([1.0, 0.2, -0.7, 0.5])
    vad = lambda w: 1.0 if np.sqrt(np.mean(w * w)) > 0.03 else 0.0

    def run(reaim):
        ev, t = [], [0.0]
        seg = Segmenter(lambda k, *a: ev.append((k, a)), prob=vad, beam=Mvdr(), reaim=reaim, start_ms=64,
                        end_silence_ms=200, preroll_ms=128)

        def feed(src, gains):
            x = src[:, None] * gains[None, :] + rng.standard_normal(WIN)[:, None] * 0.03 * n_g[None, :]
            out = np.zeros((WIN, 6), "<i2"); out[:, :4] = np.clip(x * 32767, -32768, 32767)
            seg.feed(16000, 6, t[0], out.tobytes()); t[0] += WIN / 16000

        for _ in range(12):  # the usual customer, in front
            for _ in range(20): feed(np.zeros(WIN), front)
            for _ in range(40): feed(rng.standard_normal(WIN) * 0.2, front)
        for _ in range(20): feed(np.zeros(WIN), front)
        ev.clear()
        src = rng.standard_normal(40 * WIN) * 0.2
        for i in range(40): feed(src[i * WIN:(i + 1) * WIN], side)
        for _ in range(20): feed(np.zeros(WIN), front)
        y = [a[0] for k, a in ev if k == "end"][0].audio.samples
        assert np.allclose(np.concatenate([a[0].samples for k, a in ev if k == "audio"]), y)
        lag = max(range(3000), key=lambda L: abs(np.dot(y[L:L + 8000], src[:8000])))
        y, s = y[lag:lag + 4000], src[:4000]  # the first 250 ms of speech
        g = np.dot(y, s) / np.dot(s, s)
        return g, 10 * np.log10(np.sum((g * s) ** 2) / np.sum((y - g * s) ** 2))

    g0, sdr0 = run(False)
    g1, sdr1 = run(True)
    assert abs(g1 - 1) < 0.05 and sdr1 > 20 and sdr1 > sdr0 + 10


def test_mood_tag_goes_to_face_not_tts():
    from roplay.voice.loop import answer, take_mood
    from roplay.voice.types import Audio, Transcript, Utterance

    assert take_mood("[happy] Sure thing!") == ("happy", "Sure thing!")
    assert take_mood("[grumpy] Fine.") == (None, "Fine.")
    assert take_mood("No tag here.") == (None, "No tag here.")
    assert take_mood("happy Yeah, sure!") == ("happy", "Yeah, sure!")  # brackets dropped by the model
    assert take_mood("Happy to help!") == (None, "Happy to help!")

    class Brain:
        def stream(self, text):
            yield from ["[sorry]", " We don't", " have that.", " Want fries?"]

    spoken, played, events = [], [], []

    class Tts:
        def stream(self, text, voice):
            spoken.append(text)
            yield Audio(np.zeros(160, np.float32), 16000)

    class Out:
        def play(self, a): played.append(a)
        def wait(self): pass

    utt = Utterance(Audio(np.zeros(16000, np.float32), 16000), 1, 0.0, 1.0)
    reply = answer(utt, Transcript("got fish?", None, "x"), Brain(), Tts(), Out(), None,
                   face=lambda kind, **kw: events.append((kind, kw)))
    assert spoken == ["We don't have that.", "Want fries?"] and "sorry" not in reply
    assert events[0] == ("mood", {"name": "sorry"}) and events[-1] == ("idle", {})


def test_face_link_tap_and_speaker_levels():
    import json
    import socket

    from roplay.runtime.g2.face.client import FaceLink
    from roplay.voice.types import Audio

    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0)); rx.settimeout(1.0)
    face = FaceLink("127.0.0.1", rx.getsockname()[1])
    got = lambda: json.loads(rx.recv(4096))
    assert got() == {"state": "idle", "emotion": "neutral"}
    sink_calls = []
    tap = face.tap(lambda k, *a: sink_calls.append(k))
    tap("begin", 1, 0.0); assert got() == {"state": "listening"}
    tap("audio", Audio(np.full(512, 0.05, np.float32), 16000)); assert 0.5 < got()["level"] <= 1
    tap("end", None); assert got() == {"state": "thinking", "level": 0.0}
    assert sink_calls == ["begin", "audio", "end"]
    import time
    face.on_chunk(time.time(), 0.075)  # plays after the HAL latency
    m = got(); assert m["state"] == "speaking" and abs(m["level"] - 0.5) < 1e-6
    face("idle"); assert got() == {"state": "idle", "level": 0.0}


def test_echo_canceller_removes_robot_voice():
    from roplay.runtime.g2.voice.segment import Mvdr

    rng = np.random.default_rng(5)
    ref = rng.standard_normal(16000 * 12).astype(np.float32) * 0.1
    h = [np.array([0.0] * d + [g], np.float32) for d, g in ((30, 0.8), (45, -0.5), (33, 0.6), (60, 0.4))]
    echo = np.stack([np.convolve(ref, k)[: len(ref)] for k in h], 1)  # a fixed path per mic
    bf = Mvdr()
    bf.w[:] = 0; bf.w[:, 0] = 1  # plain mic 0 out, no beamforming
    step = 512
    for i in range(0, len(ref) - step, step):  # robot talking alone: learn
        bf(echo[i:i + step], ref[i:i + step]); bf.echo_learn(True)
    assert bf.echo_ready()
    tail = slice(len(ref) - 16000 * 2, len(ref))
    y = np.concatenate([bf(echo[i:i + step], ref[i:i + step]) for i in range(tail.start, tail.stop - step, step)])
    assert np.std(y[2048:]) < 0.05 * np.std(echo[tail, 0])  # > 26 dB of echo gone


def test_heard_text_and_interrupted_answer():
    from roplay.voice.loop import Interrupt, answer, heard_text
    from roplay.voice.types import Audio, Transcript, Utterance

    spans = [("Sure thing!", 1.0), ("One cheeseburger coming right up.", 2.0)]
    assert heard_text(spans, 0.4) == ""
    assert heard_text(spans, 0.5) == "Sure-"
    assert heard_text(spans, 1.0) == "Sure thing!"
    assert heard_text(spans, 2.0) == "Sure thing! One cheeseburger-"
    assert heard_text(spans, 9.0) == "Sure thing! One cheeseburger coming right up."

    intr, notes, cancelled = Interrupt(), [], []
    intr.on_fire(lambda: cancelled.append(True))

    class Brain:
        def stream(self, text):
            yield "Sure thing!"
            intr.fire("test")  # the customer barges in while the next piece is generated
            yield " One cheeseburger coming right up."

        def interrupted(self, heard):
            notes.append(heard)

    class Tts:
        def stream(self, text, voice):
            yield Audio(np.zeros(16000, np.float32), 16000)

    played = []

    class Out:
        def play(self, a): played.append(a)
        def wait(self): pass
        def heard_s(self, t): return 0.5

    utt = Utterance(Audio(np.zeros(16000, np.float32), 16000), 1, 0.0, 1.0)
    r = answer(utt, Transcript("burger", None, "x"), Brain(), Tts(), Out(), None, interrupt=intr)
    assert cancelled and len(played) == 1 and notes == ["Sure-"] and r == "Sure-" and not intr.busy


def test_brain_history_keeps_only_what_was_heard():
    from roplay.voice.loop import OpenAICompatBrain

    b = OpenAICompatBrain()
    b.history.append({"role": "user", "content": "burger"})
    b.interrupted("Sure thing! One cheese-")
    assert b.history[-1] == {"role": "assistant", "content": "Sure thing! One cheese —"}
    # cut before a word was heard: no assistant message, the next customer words merge in
    b.history.append({"role": "user", "content": "actually"})
    b.interrupted("")
    b._add_user("make it two")
    assert b.history[-1] == {"role": "user", "content": "actually make it two"}
    assert not any("[" in m["content"] for m in b.history[1:])  # no bracket marker to copy


def test_backchannel_and_echo_recognition():
    from roplay.voice.loop import is_backchannel, sounds_like_echo

    for t in ["Uh huh.", "uh-huh", "Yeah.", "Okay", "got it", "Mm-hmm", "I see"]:
        assert is_backchannel(t), t
    for t in ["Actually, wait", "No, make it a large", "Yeah, add fries", ""]:
        assert not is_backchannel(t), t
    said = "Hey there! Everything's good, thanks for asking. How can I help you with your order today?"
    assert sounds_like_echo("See you there.", said)
    assert sounds_like_echo("Not sure I understand.", "I'm not sure I understand. Can you tell me more?")
    assert not sounds_like_echo("Can I get a cheeseburger?", said)


def test_interrupt_pause_then_resume_or_confirm():
    from roplay.voice.loop import Interrupt

    calls = []
    i = Interrupt(max_pause_s=0.2)
    for k in ("pause", "resume", "cancel"):
        i.on(k, lambda k=k: calls.append(k))
    assert not i.pause("idle")  # nothing to pause while no reply is running
    i.busy = True
    assert i.pause("barge") and i.paused
    i.resume("uh-huh")
    assert calls == ["pause", "resume"] and i.gen == 0
    i.pause("barge"); i.confirm("real words")
    assert calls[-1] == "cancel" and i.gen == 1 and not i.paused
    i.pause("barge")
    import time
    time.sleep(0.35)  # undecided: confirms itself
    assert i.gen == 2 and not i.paused


def test_roles_are_config_not_code():
    import inspect

    import roplay.voice.loop as loop
    from roplay.role import load_role
    from roplay.voice.loop import compose_system

    r = load_role()  # the MVP's job (the fast_food scenario's)
    assert r.role_id == "fast_food" and "fast-food" in r.system_prompt
    s = compose_system(r.system_prompt, "You are eager.", name="Rookie")
    assert s.startswith("Your name is Rookie.") and s.endswith("You are eager.")
    src = inspect.getsource(loop).lower()
    assert "fast-food" not in src and "burger" not in src.replace("i want a burger", "")  # the voice stack stays generic


def test_stop_phrases_and_recent_echo_window():
    from roplay.voice.loop import is_stop, sounds_like_echo

    for t in ["Stop.", "No, stop.", "Wait.", "Hold on.", "hang on a sec", "Okay, stop please"]:
        assert is_stop(t), t
    for t in ["Wait, wait just a couple of weeks.", "No.", "Actually make that two.", "Can I stop by later?", ""]:
        assert not is_stop(t), t
    # only the words played around the barge-in count as echo, not the whole reply
    assert not sounds_like_echo("What's your most popular item?", "always a hit!")
    assert sounds_like_echo("See you there.", "Hey there! What can I")
    assert not sounds_like_echo("Coke.", "I don't have a code menu")  # 1-2 words never count
    assert not sounds_like_echo("Wait.", "great with fries")


def test_interrupt_ducks_then_holds():
    from roplay.voice.loop import Interrupt

    i, ev = Interrupt(max_pause_s=5), []
    for k in ("pause", "hold", "resume", "cancel"):
        i.on(k, lambda k=k: ev.append(k))
    i.busy = True
    assert i.pause("barge") and ev == ["pause"]
    i.resume("echo")
    assert ev == ["pause", "resume"] and not i.held
    i.pause("barge"); i.hold(); i.hold()
    assert ev[-2:] == ["pause", "hold"] and i.held
    i.confirm("words")
    assert ev[-1] == "cancel" and not i.paused and not i.held and i.gen == 1


def test_recent_words_of_a_reply():
    import time as _t

    from roplay.voice.loop import Interrupt, answer
    from roplay.voice.types import Audio, Transcript, Utterance
    import numpy as np

    class Out:
        def __init__(self): self.t0 = None
        def mark(self): self.t0 = _t.time()
        def play(self, a): pass
        def wait(self): pass
        def heard_s(self, t): return max(0.0, t - self.t0) * 10  # 10x: 1 s of wall = 10 s of audio

    class Tts:
        def stream(self, text, voice):
            yield Audio(np.zeros(16000 * len(text.split()), np.float32), 16000)  # 1 s per word

    i, got = Interrupt(), {}
    respond = lambda text: "One two three four five six."
    utt = Utterance(Audio(np.zeros(16000, np.float32), 16000), t_end=_t.time())
    orig = Out.wait
    def wait(self):
        got["r"] = i.recent(self.t0 + 0.2, self.t0 + 0.4)  # audio seconds 2..4
    Out.wait = wait
    answer(utt, Transcript("hi"), respond, Tts(), Out(), None, interrupt=i)
    Out.wait = orig
    w = got["r"].split()  # the word in progress at t0 is kept: better too much than too little
    assert "three" in w and "four" in w and "One" not in w and "five" not in w, got


def _sock_path():
    """Short: AF_UNIX paths are capped at ~104 bytes, pytest's tmp_path on macOS is longer."""
    import os as _os
    import tempfile as _tempfile

    return _os.path.join(_tempfile.mkdtemp(prefix="rp", dir="/tmp"), "t.sock")


def _fake_sidecar(path, replies):
    """A unix-socket server that answers each connection with the next item of ``replies``:
    a list of float arrays (streamed as frames) or a dict (sent as the header, e.g. an error)."""
    import json as _json
    import socket as _socket
    import struct as _struct
    import threading as _threading

    srv = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
    srv.bind(path)
    srv.listen(2)
    got = []

    def run():
        for rep in replies:
            conn, _ = srv.accept()
            with conn:
                got.append(_json.loads(conn.makefile("rb").readline()))
                if isinstance(rep, dict):
                    conn.sendall(_json.dumps(rep).encode() + b"\n")
                    continue
                try:
                    conn.sendall(b'{"ok": true, "sr": 24000}\n')
                    for a in rep:
                        b = np.asarray(a, np.float32).tobytes()
                        conn.sendall(_struct.pack("<I", len(b)) + b)
                    conn.sendall(_struct.pack("<I", 0))
                except (BrokenPipeError, ConnectionResetError):
                    pass  # the client hung up mid-line (a barge-in): go on to the next connection
        srv.close()

    _threading.Thread(target=run, daemon=True).start()
    return got


def test_sidecar_tts_streams_and_sends_persona_voice(tmp_path):
    from roplay.voice import load_voices
    from roplay.voice.backends.tts_sidecar import SidecarTTS

    path = _sock_path()
    got = _fake_sidecar(path, [[np.ones(2400), np.zeros(1200)], [np.ones(10)]])
    voices = load_voices(None)
    tts = SidecarTTS(sock=path)
    chunks = list(tts.stream("Hi there!", voices["rookie"]))
    assert [len(c.samples) for c in chunks] == [2400, 1200] and chunks[0].rate == 24000
    assert got[0]["clone"] == "rookie" and got[0]["text"] == "Hi there!"  # locked voice (configs/voices/refs)
    list(tts.stream("Beep.", voices["synthetic"]))
    assert got[1]["clone"] == "synthetic"


def test_sidecar_down_falls_back_to_kokoro_and_recovers(tmp_path):
    import time as _time

    from roplay.voice import load_voices
    from roplay.voice.backends.tts_sidecar import SidecarDown, SidecarTTS
    from roplay.voice.registry import FallbackTTS
    from roplay.voice.types import Audio

    loaded = []

    class Kokoro:
        name = "kokoro"

        def __init__(self):
            loaded.append(1)

        def stream(self, text, voice):
            yield Audio(np.full(5, 0.5, np.float32), 24000)

    path = _sock_path()
    voice = load_voices(None)["rookie"]
    tts = FallbackTTS(lambda: SidecarTTS(sock=path), Kokoro, recover_s=0.2, fallback_on=(SidecarDown,),
                      max_failures=1)
    assert not loaded  # Kokoro is not loaded while the sidecar is fine
    for _ in range(2):  # no sidecar process: Kokoro, loaded on first need
        assert [len(c.samples) for c in tts.stream("Hi.", voice)] == [5]
    assert tts.switched and len(loaded) == 1
    _fake_sidecar(path, [[np.ones(7)]])  # the sidecar comes back
    _time.sleep(0.25)
    assert [len(c.samples) for c in tts.stream("Hi.", voice)] == [7] and not tts.switched


def test_sidecar_error_keeps_the_voice():
    """A sidecar that is up but fails a piece must not switch voices: the piece fails."""
    from roplay.voice import load_voices
    from roplay.voice.backends.tts_sidecar import SidecarDown, SidecarTTS
    from roplay.voice.registry import FallbackTTS

    def kokoro():
        raise AssertionError("Kokoro must not be loaded")

    path = _sock_path()
    _fake_sidecar(path, [{"ok": False, "error": "boom"}])
    tts = FallbackTTS(lambda: SidecarTTS(sock=path), kokoro, fallback_on=(SidecarDown,), max_failures=1)
    with pytest.raises(RuntimeError, match="boom"):
        list(tts.stream("Hi.", load_voices(None)["rookie"]))
    assert not tts.switched


def test_segmenter_loud_barge_over_the_robot():
    """Over the robot the speech model can miss a short word; energy well above the echo
    residual opens a barge turn anyway, flagged "loud" (listen only)."""
    from roplay.runtime.g2.voice.segment import WIN, Segmenter

    class Beam:  # echo canceller already trained; output = mic average
        N, HOP = 512, 128

        def __call__(self, mics, ref):
            return mics.mean(axis=1)

        def label(self, p, robot):
            pass

        def echo_ready(self):
            return True

    ev = []
    seg = Segmenter(lambda k, *a: ev.append((k, a)), prob=lambda w: 0.1, beam=Beam(), reaim=False, loud_ms=96)

    def frame(mic, ref):
        x = np.zeros((WIN, 6), dtype="<i2")
        x[:, :4], x[:, 4:] = mic, ref
        return x.tobytes()

    t = 0.0
    for _ in range(60):  # robot talking, residual ~0.003 in the beam
        seg.feed(16000, 6, t, frame(100, 8000))
        t += WIN / 16000
    assert not ev and seg.echo_floor < 0.006
    for _ in range(4):  # a short word: ~0.025, p still 0.1
        seg.feed(16000, 6, t, frame(800, 8000))
        t += WIN / 16000
    assert ev[0][0] == "barge" and ev[0][1][2] == "loud" and ev[1][0] == "begin"
    # off by default (the robot's own leak tripped it live): the same audio opens nothing
    ev2 = []
    seg2 = Segmenter(lambda k, *a: ev2.append((k, a)), prob=lambda w: 0.1, beam=Beam(), reaim=False)
    t = 0.0
    for mic, n in ((100, 60), (800, 8)):
        for _ in range(n):
            seg2.feed(16000, 6, t, frame(mic, 8000))
            t += WIN / 16000
    assert ev2 == []


def test_interrupt_quiet_pause_listens_only():
    import time as _t

    from roplay.voice.loop import Interrupt

    i, ev = Interrupt(max_pause_s=0.05), []
    for k in ("pause", "hold", "resume", "cancel"):
        i.on(k, lambda k=k: ev.append(k))
    i.busy = True
    assert i.pause("loud", quiet=True) and i.paused and ev == []  # nothing audible
    _t.sleep(0.15)
    assert not i.paused and ev == ["resume"] and i.gen == 0  # no words: the reply carries on
    i.pause("loud", quiet=True)
    i.hold()
    _t.sleep(0.15)
    assert ev[-2:] == ["hold", "cancel"] and i.gen == 1  # a word stopped it, then nothing more


def test_segmenter_residual_confirms_speech_over_the_robot():
    """With a residual echo suppressor (DTLN on the G2) the speech detector hears its output
    while the robot talks: a loud turn is upgraded to speech (audible pause), and the turn audio
    stays the beam's output, delayed to line up."""
    from roplay.runtime.g2.voice.segment import WIN, Segmenter

    class Beam:
        N, HOP = 512, 128

        def __call__(self, mics, ref):
            return mics.mean(axis=1)

        def label(self, p, robot):
            pass

        def echo_ready(self):
            return True

    class Residual:  # removes the robot entirely, lags 384 samples like DTLN
        def __init__(self):
            self.buf = np.zeros(384, np.float32)

        def __call__(self, y, r):
            z = np.where(np.abs(y) > 0.01, y, 0.0).astype(np.float32)  # the word survives, echo doesn't
            self.buf = np.concatenate([self.buf, z])
            out, self.buf = self.buf[:len(y)], self.buf[len(y):]
            return out

    ev = []
    rms = lambda w: float(np.sqrt(np.mean(w * w)))  # noqa: E731
    seg = Segmenter(lambda k, *a: ev.append((k, a)), prob=lambda w: 0.1, beam=Beam(), reaim=False, loud_ms=96,
                    residual=Residual(), res_prob=lambda w: 0.95 if rms(w) > 0.01 else 0.05)

    def frame(mic, ref):
        x = np.zeros((WIN, 6), dtype="<i2")
        x[:, :4], x[:, 4:] = mic, ref
        return x.tobytes()

    t = 0.0
    for _ in range(60):  # robot talking, residual echo ~0.003 in the beam
        seg.feed(16000, 6, t, frame(100, 8000))
        t += WIN / 16000
    assert not ev
    for _ in range(12):  # the customer talks over it
        seg.feed(16000, 6, t, frame(800, 8000))
        t += WIN / 16000
    kinds = [(k, a[2] if k == "barge" else None) for k, a in ev if k in ("barge", "begin")]
    assert kinds[0] == ("barge", "loud") and ("barge", "speech") in kinds
    audio = np.concatenate([a[0].samples for k, a in ev if k == "audio"])
    assert np.isclose(audio[-1], 800 / 32768, atol=1e-6)  # turn audio is the beam's (not the residual's)


def test_interrupt_quiet_listen_upgrades_to_pause():
    import time as _t

    from roplay.voice.loop import Interrupt

    i, ev = Interrupt(max_pause_s=0.1), []
    for k in ("pause", "hold", "resume", "cancel"):
        i.on(k, lambda k=k: ev.append(k))
    i.busy = True
    assert i.pause("loud", quiet=True) and ev == []
    assert i.pause("speech") and ev == ["pause"] and i.paused and not i.quiet
    assert not i.pause("speech")  # already pausing audibly
    _t.sleep(0.2)
    assert ev[-1] == "cancel" and not i.paused  # an audible pause left undecided confirms itself


def test_board_front_link_roundtrip():
    """Voice-board front-end -> Thor: turn events arrive as Segmenter sink calls, the Thor
    answers end-of-turn questions and pushes the 'reply paused' flag back."""
    import time as _t

    from roplay.runtime.g2.voice.front_board import Link
    from roplay.runtime.g2.voice.front_link import BoardFront

    got, paused = [], {"on": False}
    front = BoardFront(lambda k, *a: got.append((k, a)), endpoint=lambda x: 0.75 if len(x) >= 1024 else 0.0,
                       quick=lambda: paused["on"], bind="127.0.0.1", port=0)
    link = Link("127.0.0.1", front.port)
    try:
        for _ in range(100):
            if link.up and front.conn is not None:
                break
            _t.sleep(0.02)
        x = np.linspace(-0.5, 0.5, 512).astype("<f4")
        link.send({"k": "barge", "sid": 3, "t": _t.time(), "how": "loud"})
        link.send({"k": "begin", "sid": 3, "t": _t.time()})
        link.send({"k": "audio", "sid": 3}, x.tobytes())
        link.send({"k": "audio", "sid": 3}, x.tobytes())
        assert link.ask_endpoint(3, timeout=2.0) == 0.75
        paused["on"] = True
        for _ in range(100):
            if link.quick:
                break
            _t.sleep(0.02)
        assert link.quick
        link.send({"k": "end", "sid": 3, "t0": 1.0, "t1": 2.0}, np.concatenate([x, x]).tobytes())
        for _ in range(100):
            if got and got[-1][0] == "end":
                break
            _t.sleep(0.02)
        kinds = [k for k, _ in got]
        assert kinds == ["barge", "begin", "audio", "audio", "end"]
        assert got[0][1][2] == "loud" and got[0][1][0] == got[1][1][0] == got[-1][1][0].stream_id
        assert len(got[-1][1][0].audio.samples) == 1024
        # an event that fails -- a field missing, the loop's own handler raising -- isn't the end of hearing
        # (the serve thread died on it: nothing said afterwards arrived, "stop" included)
        sink = front.sink

        def flaky(k, *a):
            if k == "barge" and a[-1] == "boom":
                raise RuntimeError("the loop's handler failed")
            sink(k, *a)

        front.sink = flaky
        link.send({"k": "begin"})  # no sid
        link.send({"k": "barge", "sid": 4, "t": _t.time(), "how": "boom"})  # the handler raises
        link.send({"k": "barge", "sid": 5, "t": _t.time(), "how": "speech"})
        for _ in range(100):
            if got[-1][0] == "barge" and len(got) > 5:
                break
            _t.sleep(0.02)
        assert [k for k, _ in got][5:] == ["barge"] and front.conn is not None
    finally:  # their threads poll time.sleep: left running they would step a later test's fake clock
        link.close()
        front.close()
        assert not any(t.is_alive() for t in front._threads + [link._thread])


# A simulated voice board for the clock-mapping tests. Its numbers come from the robot log of 12-12.
BOARD_RATE = 0.92  # board seconds per true second: wall_s / audio_s was ~0.92 on every turn
BOARD_STEP_S = 3.3  # how far its time sync steps the clock forward...
BOARD_STEP_EVERY_S = 37.0  # ...and about how often
BOARD_CHUNK_S = 512 / 16000  # one segmenter window (WIN samples at 16 kHz) per audio event
BOARD_PRE_S = 0.3  # pre-roll a turn's start is backdated by (counted in samples, so true seconds)
BOARD_PROC_S = 0.005  # stamp -> send on the board (the segmenter and the link's queue)
BOARD_NET_S = 0.002  # send -> arrival on the Thor (wired LAN)
CLOCK_TOL_S = 0.02  # mapped times must land this close to the truth (well under a felt-lag reading)


class _SimBoard:
    """The board's events for turns at given true times, as (message, arrival time on our clock)."""

    def __init__(self, offset=0.0, rate=1.0, step_s=0.0, step_every_s=BOARD_STEP_EVERY_S, tw=True):
        self.offset, self.rate, self.step_s, self.step_every_s, self.tw = offset, rate, step_s, step_every_s, tw

    def clock(self, T):
        return self.offset + self.rate * T + self.step_s * (T // self.step_every_s)

    def _ev(self, T, **m):
        if self.tw:
            m["tw"] = self.clock(T + BOARD_PROC_S)
        return m, T + BOARD_PROC_S + BOARD_NET_S

    def turn(self, sid, t_start, t_end):
        """A turn whose speech truly spans [t_start, t_end]; the segmenter opens it a pre-roll in."""
        t_open = t_start + BOARD_PRE_S
        t0 = self.clock(t_open) - BOARD_PRE_S
        yield self._ev(t_open, k="begin", sid=sid, t=t0)
        T = t_open
        while T < t_end:
            yield self._ev(T, k="audio", sid=sid)
            T += BOARD_CHUNK_S
        yield self._ev(t_end, k="end", sid=sid, t0=t0, t1=self.clock(t_end))


def _map_turns(board, turns):
    """Feed the simulated turns through a BoardFront; returns [(true start, true end, Utterance)]."""
    from roplay.runtime.g2.voice.front_link import BoardFront

    got = []
    front = BoardFront(lambda k, *a: got.append(a[0]) if k == "end" else None, bind="127.0.0.1", port=0)
    pcm = np.zeros(512, "<f4").tobytes()
    try:
        for sid, (a, b) in enumerate(turns):
            for m, rx in board.turn(sid, a, b):
                front._heard(m, pcm if m["k"] != "begin" else b"", rx)
    finally:
        front.close()
    return [(a, b, u) for (a, b), u in zip(turns, got, strict=True)]


def _turns_over(span_s, length_s, gap_s):
    t, out = 1.0, []
    while t + length_s < span_s:
        out.append((t, t + length_s))
        t += length_s + gap_s
    return out


def test_board_clock_drift_and_steps_dont_skew_turn_times():
    """The board's clock runs 8 % slow and is stepped 3.3 s forward every ~37 s (robot 12-12):
    a turn's start and end still land on the true times, before, across and after a step."""
    board = _SimBoard(offset=-5000.0, rate=BOARD_RATE, step_s=BOARD_STEP_S)
    turns = _turns_over(5 * BOARD_STEP_EVERY_S, length_s=5.0, gap_s=2.3)
    straddle = [(a, b) for a, b in turns if a // BOARD_STEP_EVERY_S != b // BOARD_STEP_EVERY_S]
    assert straddle  # some turns have a clock step inside them
    for a, b, u in _map_turns(board, turns):
        assert abs(u.t_begin - a) < CLOCK_TOL_S, (a, u.t_begin - a)
        assert abs(u.t_end - b) < CLOCK_TOL_S, (b, u.t_end - b)


@pytest.mark.parametrize("offset", [0.0, 1234.5, -86400.0])
def test_board_clock_plain_offset(offset):
    """A board clock that keeps time but is set off from ours (or not at all) maps exactly."""
    for a, b, u in _map_turns(_SimBoard(offset=offset), _turns_over(60.0, length_s=3.0, gap_s=1.0)):
        assert abs(u.t_begin - a) < CLOCK_TOL_S and abs(u.t_end - b) < CLOCK_TOL_S


def test_board_clock_events_without_send_stamp():
    """An older board sends no ``tw``: its times are taken as ours (as before), and an event
    without one after events with one keeps the last offset seen."""
    for a, b, u in _map_turns(_SimBoard(tw=False), _turns_over(20.0, length_s=3.0, gap_s=1.0)):
        assert abs(u.t_begin - a) < CLOCK_TOL_S and abs(u.t_end - b) < CLOCK_TOL_S
    from roplay.runtime.g2.voice.front_link import BoardFront

    got = []
    front = BoardFront(lambda k, *a: got.append(a), bind="127.0.0.1", port=0)
    try:
        front._heard({"k": "barge", "sid": 1, "t": 100.0, "how": "speech", "tw": 100.0}, b"", 150.0)
        front._heard({"k": "barge", "sid": 1, "t": 101.0, "how": "speech"}, b"", 151.0)
    finally:
        front.close()
    assert [a[1] for a in got] == [150.0, 151.0]


def test_sidecar_request_uses_a_locked_voice_only_when_its_reference_exists(tmp_path, monkeypatch):
    from roplay.voice import voice_lock
    from roplay.voice.backends.tts_sidecar import SidecarTTS
    from roplay.voice.voices import load_voices

    v = load_voices(None)["rookie"]
    assert v.for_backend("qwen3").get("clone") == "rookie"
    monkeypatch.setattr(voice_lock, "REFS", str(tmp_path))
    monkeypatch.setattr(voice_lock.has_ref, "__defaults__", (str(tmp_path),))
    req = SidecarTTS().request("Hi.", v)
    assert "clone" not in req and req["design"]  # no reference files: the designed voice
    for p in voice_lock.ref_paths("rookie", str(tmp_path)):
        open(p, "w").write("x")
    req = SidecarTTS().request("Hi.", v)
    assert req["clone"] == "rookie" and "design" not in req


def test_shipped_voice_references_are_complete():
    from roplay.voice.voice_lock import has_ref
    from roplay.voice.voices import load_voices

    for name, v in load_voices(None).items():
        c = v.for_backend("qwen3").get("clone")
        assert not c or has_ref(c), f"{name}: qwen3.clone={c!r} but configs/voices/refs/{c}.* missing"


def test_opener_cache_plays_first_words_instantly(tmp_path, monkeypatch):
    """A locked voice's common openers are rendered once (kept on disk); a reply starting with
    one plays the cached audio and only the rest is generated."""
    from roplay.voice import load_voices
    from roplay.voice.backends import tts_sidecar as ts

    monkeypatch.setattr(ts, "OPENERS", ("Sure!", "Okay,"))
    monkeypatch.setattr(ts, "PHRASES", ())
    path = _sock_path()
    got = _fake_sidecar(path, [[np.full(100, 0.1)], [np.full(200, 0.2)], [np.full(50, 0.3)], [np.full(60, 0.4)]])
    v = load_voices(None)["rookie"]
    v.qwen3.pop("phrases", None)  # the persona's own lines (fillers, greeting) are tested elsewhere
    tts = ts.SidecarTTS(sock=path, cache_dir=str(tmp_path))
    assert tts.warm(v) == 2 and [r["text"] for r in got] == ["Sure!", "Okay,"]
    out = [len(c.samples) for c in tts.stream("Okay, one coke.", v)]
    assert out == [200, 50] and got[-1]["text"] == "one coke."  # cached "Okay," then the rest
    assert [len(c.samples) for c in tts.stream("Okay then.", v)] == [60]  # "Okay" without the comma: not it
    again = ts.SidecarTTS(sock=path, cache_dir=str(tmp_path))
    assert again.warm(v) == 2 and len(got) == 4  # from disk: no new renders
    assert ts.SidecarTTS(sock=path, cache_dir=str(tmp_path)).warm(load_voices(None)["default"]) == 0  # not locked


def test_phrase_cache_whole_lines_and_learning(tmp_path, monkeypatch):
    """11-30: seeded whole lines and any line rendered in full play from cache the next time (no
    GPU); a line with digits or one cut short by a barge-in is not kept."""
    from roplay.voice import load_voices
    from roplay.voice.backends import tts_sidecar as ts

    monkeypatch.setattr(ts, "OPENERS", ("Sure!",))
    monkeypatch.setattr(ts, "PHRASES", ("Anything else?",))
    path = _sock_path()
    got = _fake_sidecar(path, [[np.full(100, 0.1)], [np.full(70, 0.2)], [np.full(40, 0.3)], [np.full(30, 0.4)],
                               [np.full(30, 0.4)], [np.full(10, 0.5), np.full(10, 0.5)], [np.full(25, 0.6)]])
    v = load_voices(None)["rookie"]
    v.qwen3.pop("phrases", None)  # only the seeded list here (the persona's own lines: test_personas_skills)
    tts = ts.SidecarTTS(sock=path, cache_dir=str(tmp_path))
    tts.warm(v)
    assert [r["text"] for r in got] == ["Sure!", "Anything else?"]
    assert [len(c.samples) for c in tts.stream("anything  else?", v)] == [70] and len(got) == 2  # seeded
    assert [len(c.samples) for c in tts.stream("Sure! One coke.", v)] == [100, 40]  # opener + rendered rest
    assert [len(c.samples) for c in tts.stream("Sure! One coke.", v)] == [100, 40] and len(got) == 3  # learned
    assert [len(c.samples) for c in tts.stream("We have 2 burgers.", v)] == [30]
    assert [len(c.samples) for c in tts.stream("We have 2 burgers.", v)] == [30] and len(got) == 5  # digits: not kept
    g = tts.stream("Let me grab that for you.", v)
    next(g)
    g.close()  # cut by a barge-in after the first chunk
    assert [len(c.samples) for c in tts.stream("Let me grab that for you.", v)] == [25] and len(got) == 7
    assert ts.SidecarTTS(sock=path, cache_dir=str(tmp_path))._phrase("rookie", "One coke.") is not None  # on disk


def test_voice_model_size_picks_its_own_refs(tmp_path, monkeypatch):
    """1.7B and 0.6B clone the same voices from different speaker embeddings: each size has its
    own refs folder (both complete), chosen by $ROPLAY_DATA/tts_size; anything else means 1.7B."""
    from roplay.voice import voice_lock as vl

    monkeypatch.delenv("ROPLAY_TTS_SIZE", raising=False)
    monkeypatch.setenv("ROPLAY_DATA", str(tmp_path))
    assert vl.tts_size() == "1.7b" and vl.ref_paths("rookie")[0].startswith(vl.REFS)
    (tmp_path / "tts_size").write_text("0.6b\n")
    assert vl.tts_size() == "0.6b" and "refs06" in vl.ref_paths("rookie")[0]
    (tmp_path / "tts_size").write_text("huge")
    assert vl.tts_size() == "1.7b"
    for size, folder in vl.REFS_BY_SIZE.items():
        for name in ("rookie", "burnout", "hothead", "synthetic"):
            assert vl.has_ref(name, folder), (size, name)


def test_recheck_reasons():
    from roplay.role import load_role
    from roplay.voice import recheck

    from roplay.voice.vocab import Vocab

    hot = recheck.hot_tokens(Vocab.for_session(load_role("fast_food")).words())
    assert recheck.reason("Stop.", hot, barge=True) is None  # over the robot alone: no re-check (11-30)
    assert recheck.reason("Okay yeah, can I get a cheeseburger?", hot, barge=True) is None
    assert recheck.reason("Hey, can I get a", hot, barge=True).startswith("cut off")
    assert recheck.reason("", hot) == "nothing heard"
    assert recheck.reason("", hot, barge=True) is None  # over the robot: nothing heard = nothing said (11-30)
    assert recheck.reason("Just a cop, please.", hot).startswith("near miss cop~co")  # coca/coke/cola tie
    assert recheck.reason("One colour.", hot).startswith("near miss colour~col")
    for fine in ("Can I get a combo meal?", "Tell me everything on the menu.", "What drinks do you have?",
                 "Let's make that two.", "I want to know about your menu.", "Wait."):
        assert recheck.reason(fine, hot) is None, fine


def test_listener_rechecks_only_when_asked():
    import time as _t

    from roplay.voice.streaming import StreamingListener
    from roplay.voice.types import Utterance

    class Sess:
        def __init__(self, text):
            self.text = text

        def feed(self, a):
            return self.text

        def finish(self, lang=None):
            return Transcript(self.text, lang, "stream")

    class Stream:
        text = ""

        def session(self):
            return Sess(self.text)

    class Final:
        calls = []

        def transcribe(self, audio, language=None, prompt=None):
            self.calls.append(prompt)
            return Transcript("" if "empty" in prompt else "Just a Coke please", language, "whisper+prompt")

    st, fin, prompt = Stream(), Final(), {"p": "Coke, cola"}
    lis = StreamingListener(st, final=fin, final_when=lambda u, t: "near miss" if "cop" in t else None,
                            final_prompt=lambda: prompt["p"])
    turns = lis.turns()

    def say(text, i):
        st.text = text
        lis("begin", i, 0.0)
        lis("audio", Audio(np.zeros(1600, np.float32), 16000))
        lis("end", Utterance(Audio(np.zeros(1600, np.float32), 16000), i, 0.0, _t.time()))
        return next(turns)[1].text

    assert say("Two burgers.", 1) == "Two burgers." and fin.calls == []  # no reason: no re-check
    assert say("Just a cop, please.", 2) == "Just a Coke please" and fin.calls == ["Coke, cola"]
    prompt["p"] = "empty"
    assert say("Just a cop, please.", 3) == "Just a cop, please."  # empty re-check keeps the stream


def test_recheck_on_nothing_heard_drops_the_robots_own_words():
    """Live G2 11-30 11:13: a barge-in on a clip at the noise floor (Nemotron heard nothing);
    Whisper, prompted with the reply, returned "One order." while the robot said "One order of
    fifty tacos and fifty nachos", and the reply was cancelled and restarted from the top."""
    import time as _t

    from roplay.voice.loop import recited
    from roplay.voice.streaming import StreamingListener
    from roplay.voice.types import Utterance

    said = "One order of fifty tacos and fifty nachos"
    assert recited("One order.", said) and recited("fifty nachos", said) and recited("Order of fifty tacos.", said)
    assert not recited("No.", said) and not recited("Make that two.", said) and not recited("", said)
    assert not recited("One Coke.", said) and not recited("Order fifty.", said)  # not a run of its words

    class Sess:
        def feed(self, a):
            return ""

        def finish(self, lang=None):
            return Transcript("", lang, "stream")

    class Stream:
        def session(self):
            return Sess()

    class Final:
        text = ""

        def transcribe(self, audio, language=None, prompt=None):
            return Transcript(self.text, language, "whisper+prompt")

    fin = Final()
    lis = StreamingListener(Stream(), final=fin, final_when=lambda u, t: "nothing heard",
                            final_prompt=lambda: "Coke, tacos. " + said,
                            recites=lambda text, _p: recited(text, said))
    turns = lis.turns()

    def heard(text, i):
        fin.text = text
        lis("begin", i, 0.0)
        # 1 s of audio: a real turn's length (a re-check reading more words than 1 s holds is dropped: recheck.too_fast)
        lis("end", Utterance(Audio(np.zeros(16000, np.float32), 16000), i, 0.0, _t.time()))
        return next(turns)[1].text

    assert heard("One order.", 1) == ""  # the robot's words: the turn stays empty (the barge resumes)
    assert heard("No.", 2) == "No."  # Nemotron drops "No.": still Whisper's
    assert heard("Make that two.", 3) == "Make that two."


def test_loud_turn_is_the_customer_even_when_it_matches_the_robot():
    """Live G2 11-30 11:30: "A double burger, please." right after the robot's "...or double burger
    instead?" fuzzy-matched as echo and was dropped (the robot went quiet). Echo leaks after the
    canceller sit near the floor (peak/floor 1.5-1.8x); real turns rise 2.9-4.7x."""
    from roplay.voice.loop import loud, sounds_like_echo

    rng = np.random.default_rng(0)
    floor = 0.003 * rng.standard_normal(16000).astype(np.float32)
    speech = floor.copy()
    speech[4000:12000] *= 4.0  # the customer: ~4x the floor for half a second
    leak = floor.copy()
    leak[4000:12000] *= 1.5  # residual echo: barely above it
    assert loud(speech) and not loud(leak) and not loud(floor) and not loud(floor[:1000])
    assert sounds_like_echo("A double burger, please.", "How about a regular or double burger instead?")


def test_recheck_cut_off_and_keep_streamed():
    """Live G2 11-30: Nemotron dropped "Coke" from "Hey, can I get a Coke?" (re-check it), and
    Whisper turned a heard "Stop." into "Thank you." (keep the stop)."""
    from roplay.voice.loop import is_stop
    from roplay.voice.recheck import keep_streamed, reason

    hot = {"coke", "burger"}
    assert reason("Hey, can I get a", hot).startswith("cut off")
    assert reason("Tell me a bit more about.", hot).startswith("cut off")
    assert reason("Can you tell me about the menu?", hot) is None
    assert keep_streamed("Stop.", "Thank you.", is_stop)
    assert keep_streamed("Two burgers.", "Thank you.", is_stop)  # Whisper filler over real words
    assert not keep_streamed("Hey, can I get a", "Hey, can I get a Coke?", is_stop)
    assert keep_streamed("", "Thank you.", is_stop)  # nothing streamed + filler: drop the turn
    assert keep_streamed("", "I hear you.", is_stop)
    assert keep_streamed("", ".", is_stop)
    assert keep_streamed("Uh.", "Субтитры создавал DimaTorzok", is_stop)  # live 11-30
    assert keep_streamed("I want uh", "not a lot, oh, it's cold, a little, a few, a bigger, no fries.", is_stop)
    assert not keep_streamed("No by just a couple.", "no, but just a Coke.", is_stop)
    assert not keep_streamed("", "No.", is_stop)  # Nemotron drops "No.": take Whisper's
    assert not keep_streamed("", "Make that two.", is_stop)
    # robot 12-12: 0.67 s of the robot's own voice tail, nothing streamed, Whisper made up a goodbye (9 words/s)
    assert keep_streamed("", "and I'll see you next time.", is_stop, 0.67)
    assert keep_streamed("", "Could you tell me what the weather is like?", is_stop, 0.8)  # too many words for 0.8 s
    assert not keep_streamed("", "Make that two.", is_stop, 0.9)  # a real short line still goes through


def test_recheck_slow_turn():
    """12-12 set: too few words for the speech = dropped words. Off unless asked; one-word turns have no rate."""
    from roplay.voice.recheck import MIN_WORDS_PER_S, SLOW, reason, speech_seconds

    hot = {"coke", "burger"}
    sp = speech_seconds(1.02, 224)  # 1 m: "Can you" for "Can you bow?" (2.5 words/s)
    assert reason("Can you", hot, speech_s=sp) is None  # off by default
    assert reason("Can you", hot, speech_s=sp, slow_wps=MIN_WORDS_PER_S) == SLOW
    assert reason("What the human.", hot, speech_s=speech_seconds(1.76, 224), slow_wps=MIN_WORDS_PER_S) == SLOW
    assert reason("Can you dance", hot, speech_s=speech_seconds(1.02, 224), slow_wps=MIN_WORDS_PER_S) is None
    assert reason("Stop.", hot, speech_s=speech_seconds(0.74, 224), slow_wps=MIN_WORDS_PER_S) is None  # one word
    assert reason("Can you", hot, barge=True, speech_s=sp, slow_wps=MIN_WORDS_PER_S) is None  # over the robot


def test_recheck_keep_rules_1212():
    """12-12 set: what a re-check may change on a turn Nemotron heard words in."""
    from roplay.voice.loop import is_stop
    from roplay.voice.recheck import SLOW, keep_streamed

    # Whisper (prompted) changed only function words, and was wrong both times at 1 m
    assert keep_streamed("How many fingers am I holding up?", "How many fingers are they holding out?", is_stop)
    assert keep_streamed("What color is my shirt", "and what color is my shirt?", is_stop)
    assert keep_streamed("Wait never mind.", "wait, nevermind", is_stop)  # same letters
    assert not keep_streamed("Make that too.", "Make that two.", is_stop)  # quantities are not function words
    # content changes still go through
    assert not keep_streamed("How many feet is in that hotel?", "How many fingers am I holding up?", is_stop)
    assert not keep_streamed("Tell me that you're dinking.", "Show me that you're dating.", is_stop)
    # a slow-turn re-check may only fill the gap
    assert not keep_streamed("Can you", "can you bow?", is_stop, why=SLOW)
    assert keep_streamed("What the human.", "I like that, a human, a bit", is_stop, why=SLOW)
    assert keep_streamed("Where you come.", "Why don't you come?", is_stop, why=SLOW)
    # stop: one either side wins
    assert keep_streamed("Stop.", "What's up?", is_stop)
    assert not keep_streamed("Soph.", "Stop.", is_stop)


def test_vocab_layers(tmp_path):
    """Boosted words stack: core, the role's lists + inline words, the persona's, the task's;
    a task swap re-runs the hooks, a typo changes nothing."""
    import pytest

    from roplay.role import load_role
    from roplay.voice.vocab import Vocab

    (tmp_path / "core.yaml").write_text("words: [stop, wait]\n")
    (tmp_path / "food.yaml").write_text("words: [burger, Coke]\n")
    (tmp_path / "drinks.yaml").write_text("include: [food]\nwords: [Sprite, coke]\n")
    (tmp_path / "persona_rookie.yaml").write_text("words: [Riley]\n")

    class Role:
        vocab, hotwords = ["food"], ["fries"]

    v = Vocab.for_session(Role(), "rookie", folder=tmp_path)
    assert v.words() == ["stop", "wait", "burger", "Coke", "fries", "Riley"]
    seen = []
    v.on_change(seen.append)
    v.set_layer("task", ["drinks"])
    assert seen[-1] == ["stop", "wait", "burger", "Coke", "fries", "Riley", "Sprite"]  # no 2nd coke
    with pytest.raises(FileNotFoundError):
        v.set_layer("task", ["nope"])
    assert v.describe()["task"] == ["drinks"] and len(seen) == 1
    real = Vocab.for_session(load_role("fast_food"), "rookie").words()
    assert "stop" in real and "Coke" in real


def test_reply_sentence_cap():
    """11-30: the LLM's reply stops at the 3rd sentence, or the first sentence ending past 160
    characters (each spoken second costs ~0.36 s of TTS GPU); "$3.50" is not a sentence end."""
    from roplay.voice.loop import reply_cut

    def run(tokens, n=3, c=160):
        out = ""
        for d in tokens:
            k = reply_cut(out, d, n, c)
            out += d[:k]
            if k < len(d):
                break
        return out

    assert run(["Hi! ", "Sure. ", "What can", " I get you? ", "We have", " burgers."]) == "Hi! Sure. What can I get you?"
    assert run(["It costs $3", ".50 today. ", "Anything else?"]) == "It costs $3.50 today. Anything else?"
    assert run(["One. Two. Three. Four."]) == "One. Two. Three."
    assert run(["A" * 170 + ".", " More."]) == "A" * 170 + "."
    assert run(["A" * 170 + " for $1", ".", "99. More."]) == "A" * 170 + " for $1.99."  # live 11-30
    assert run(["Wait… okay. Sure."]) == "Wait… okay. Sure."  # an ellipsis is not an end


def test_lag_breakdown_includes_board_silence():
    """11-30: "end-of-speech -> first audio" starts when the board calls the turn over; the silence
    it waited first (Smart Turn after 250 ms, cap 1.2 s) is part of the felt lag and is logged too."""
    from roplay.voice.loop import lag_breakdown
    from roplay.voice.types import Audio, Transcript, Utterance

    utt = Utterance(Audio(np.zeros(1600, np.float32), 16000), silence_ms=410.0, end_reason="model")
    line = lag_breakdown(utt, Transcript("Hi.", backend="nemotron", latency_s=0.115), 0.2, 0.225, 0.6)
    assert line.startswith("felt 1010 ms = silence  410 (model) + stt 115 + llm 200 + tts 225 + other  60")


def test_worth_cutting_the_reply_for():
    """11-30: one stray word over the robot ("Clear." for "Where", "for here." from echo) no longer
    cancels its reply; a stop phrase, 2+ real words, a word-list word or "No." still do."""
    from roplay.voice.loop import worth_cutting

    hot = {"coke", "burger", "fries"}
    for keep_talking in ("Clear.", "Okay.", "Uh.", "Um, yeah", "October."):
        assert not worth_cutting(keep_talking, hot), keep_talking
    for cut in ("Wait.", "Stop.", "Coke.", "No.", "for here.", "I want a Coke.", "Uh, fries"):
        assert worth_cutting(cut, hot), cut


def test_cancelled_reply_does_not_wait_for_the_next_phrase():
    """11-30: a barge-in during a piece's audio cut it, but the reply then waited for the LLM's next
    phrase before noticing -- turns queued behind it for 1.7-2.6 s. Now it returns at once and the
    piece's TTS stream is closed (the sidecar stops generating)."""
    import time as _time

    from roplay.voice.loop import Interrupt, answer
    from roplay.voice.types import Audio, Transcript, Utterance

    intr, closed = Interrupt(), []

    class Brain:
        def stream(self, text):
            yield "Sure thing!"
            _time.sleep(2.0)  # the LLM is slow with its next phrase
            yield " One cheeseburger coming right up."

    class Tts:
        def stream(self, text, voice):
            try:
                yield Audio(np.zeros(1600, np.float32), 16000)
                intr.fire("test")  # the customer talks over the first chunk
                yield Audio(np.zeros(1600, np.float32), 16000)
            finally:
                closed.append(text)

    class Out:
        def play(self, a): pass
        def wait(self): pass
        def heard_s(self, t): return 0.1

    utt = Utterance(Audio(np.zeros(16000, np.float32), 16000), 1, 0.0, 1.0)
    t0 = _time.perf_counter()
    answer(utt, Transcript("burger", None, "x"), Brain(), Tts(), Out(), None, interrupt=intr)
    assert _time.perf_counter() - t0 < 0.5 and closed == ["Sure thing!"]


def test_vocab_operator_edits(tmp_path):
    from roplay.role import load_role
    from roplay.voice.vocab import Vocab, edit_words, load_edits

    path = tmp_path / "words.json"
    edit_words(path, "fast_food", add=["Frosty", "frosty"], remove=["Burger"])
    e = load_edits(path)["fast_food"]
    assert e == {"add": ["Frosty"], "remove": ["Burger"]}
    old = tmp_path / "old.json"  # written before 12-04, per role: read as the scenario's
    old.write_text('{"fast_food_counter": {"add": ["Shake"]}, "table_clear": {"remove": ["can"]}}')
    assert load_edits(old) == {"fast_food": {"add": ["Shake"], "remove": []}, "cleanup": {"add": [], "remove": ["can"]}}
    v = Vocab.for_session(load_role("fast_food"), "rookie", edits=e)
    w = v.words()
    assert w[-1] == "Frosty" and "burger" not in [x.lower() for x in w] and "cheeseburger" in [x.lower() for x in w]
    assert v.describe()["operator"] == ["+Frosty", "-Burger"]
    assert load_edits(tmp_path / "missing.json") == {}


def test_history_window_jumps_so_the_prompt_prefix_stays_cached():
    """The history sent to the LLM must not slide one turn at a time: each request should share
    the previous request's whole prefix except right after a jump (server prefix caching)."""
    from roplay.voice.loop import OpenAICompatBrain

    b = OpenAICompatBrain(max_turns=3)
    prev, misses = None, 0
    for i in range(20):
        b._add_user(f"line {i}")
        msgs = b._window()
        assert msgs[0]["role"] == "system" and msgs[1]["role"] == "user"
        assert len(msgs) - 1 <= 2 * b.max_turns + 1
        if prev is not None and msgs[:len(prev)] != prev:
            misses += 1
        prev = msgs
        b.history.append({"role": "assistant", "content": f"reply {i}"})
    assert misses <= 10  # 20 turns, window 3: sliding missed on 17 (every turn past the 3rd)


def test_brain_window_starts_on_a_customer_line_and_jumps():
    from roplay.voice.loop import stable_start

    class H:
        pass

    h = H()
    msgs = []
    starts = []
    for i in range(30):
        msgs += [{"role": "user"}, {"role": "assistant"}, {"role": "tool"}]
        s = stable_start(msgs, h, 24, 0)
        assert msgs[s]["role"] == "user" and len(msgs) - s <= 24
        starts.append(s)
    assert len(set(starts)) < 12  # moves in jumps, not every step


def test_markup_is_never_spoken():
    from roplay.voice.loop import speakable

    assert speakable("Seriously? Fine. <br> There.") == "Seriously? Fine. There."
    assert speakable(" <br>") == "" and speakable("<b>Two</b> fries") == "Two fries"
    assert speakable("3 < 5 and 7 > 2") == "3 5 and 7 2"  # not a tag: the symbols go as before


def test_the_jobs_own_words_are_boosted():
    """12-04: table_clear boosted nothing but the core list; "put the can in the bin" was heard as
    "...on the table" / "...into the booth". The table's items, the bin and the table now are."""
    from roplay.orchestrator.table_job import table_menu
    from roplay.role import load_role
    from roplay.sim.tabletop import load
    from roplay.voice.vocab import Vocab

    role = load_role("cleanup").model_copy(update={"menu": table_menu(load("data/robot/a4/demo_table.yaml"))})
    w = Vocab.for_session(role, "rookie").words()
    assert {"sock roll", "can", "bin", "table", "put"} <= set(w) and "stop" in w
    ff = Vocab.for_session(load_role("fast_food"), "rookie").words()
    assert "soda" in ff and "tray" not in ff and "counter" not in ff  # curated list + menu words only


def test_a_reply_that_ends_during_a_hold_unpauses_the_speaker():
    """The person says "Wait." over a silent move: the hold pauses the speaker and trips the arm, the
    tool returns "stopped" and the turn ends before the final transcript. The open pause is over then,
    and what it did is undone -- the speaker stayed paused and the next reply was never heard."""
    from roplay.voice.loop import Interrupt

    class Speaker:
        paused = False

        def pause(self): self.paused = True
        def resume(self): self.paused = False

    i, out = Interrupt(max_pause_s=5), Speaker()
    i.on("hold", out.pause)
    i.on("resume", out.resume)
    i.busy = True
    assert i.pause("barge")
    i.hold()
    assert out.paused
    i.reply_over()
    assert not i.paused and not i.held and not out.paused
    i.reply_over()  # no pause open: nothing to undo, nothing breaks
    assert not out.paused
