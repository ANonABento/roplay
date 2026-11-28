"""Voice stack logic that needs no robot, GPU or models."""

import numpy as np
import pytest

from roplay.runtime.g2.voice.audio_in import Assembler
from roplay.runtime.g2.voice.wire import VAD_BEGIN, VAD_END, VAD_NONE, VAD_PROC, pack, read_frame
from roplay.voice.audio import from_pcm16, resample, split_sentences, to_pcm16
from roplay.voice.registry import FallbackSTT, FallbackTTS
from roplay.voice.types import Audio, Transcript
from roplay.voice.voices import load_voices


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
