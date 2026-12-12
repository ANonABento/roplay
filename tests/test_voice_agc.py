"""Turn-audio AGC (roplay/runtime/g2/voice/agc.py) on synthetic turns at the 12-12 recorded levels."""

import time

import numpy as np

from roplay.runtime.g2.voice.agc import (KNEE, MAX_GAIN_DB, TARGET_DBFS, TurnGain, db, maybe_agc, soft_limit,
                                         speech_level)
from roplay.runtime.g2.voice.segment import WIN, Mvdr, Segmenter
from roplay.voice.types import Audio, Utterance

RATE = 16000
# 12-12 set, through the live front-end: whole-turn RMS and noise floor (dBFS)
LEVELS = {"1m": (-46.5, -51.0), "2m": (-50.0, -52.6)}


def lin(d):
    return 10 ** (d / 20)


def rms_db(x):
    return db(float(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2))))


def synth_turn(turn_db, floor_db, rng, pre_s=0.32, speech_s=0.9, post_s=0.4):
    """Preroll noise, a syllabic (4 Hz AM) noise 'voice', trailing noise; scaled so the whole
    turn's RMS is ``turn_db``."""
    n_pre, n_sp, n_post = (int(s * RATE) for s in (pre_s, speech_s, post_s))
    t = np.arange(n_sp) / RATE
    voice = rng.standard_normal(n_sp) * (0.2 + 0.8 * np.abs(np.sin(2 * np.pi * 4 * t)))
    x = np.concatenate([np.zeros(n_pre), voice, np.zeros(n_post)])
    noise = rng.standard_normal(len(x)) * lin(floor_db)
    # scale the voice so voice + noise has the wanted RMS
    want, nz = lin(turn_db) ** 2, np.mean(noise ** 2)
    x *= np.sqrt(max(want - nz, 1e-12) / np.mean(x ** 2))
    return (x + noise).astype(np.float32), n_pre


def run_turn(x, first_n, chunk=WIN):
    """Feed a turn to a TurnGain as begin / first chunk / live chunks / end; returns (gain, chunks, end pcm)."""
    got = []
    g = TurnGain(lambda k, *a: got.append((k, a)))
    g("begin", 1, 0.0)
    g("audio", Audio(x[:first_n], RATE))
    for i in range(first_n, len(x), chunk):
        g("audio", Audio(x[i:i + chunk], RATE))
    g("end", Utterance(Audio(x, RATE), 1, 0.0, 1.0))
    chunks = [a[0].samples for k, a in got if k == "audio"]
    end = [a[0] for k, a in got if k == "end"][0]
    return g, chunks, end


def test_turn_reaches_target_at_recorded_levels():
    rng = np.random.default_rng(0)
    for name, (turn_db, floor_db) in LEVELS.items():
        for _ in range(5):
            x, n_pre = synth_turn(turn_db, floor_db, rng)
            g, chunks, end = run_turn(x, n_pre + 96 * 16)  # shortest first chunk: preroll + 96 ms start
            out = rms_db(end.audio.samples)
            assert abs(out - TARGET_DBFS) < 3.0, (name, out, g.gain_db)
            assert g.gain_db <= MAX_GAIN_DB


def test_gain_constant_within_turn_and_end_matches_stream():
    rng = np.random.default_rng(1)
    x, n_pre = synth_turn(*LEVELS["2m"], rng)
    g, chunks, end = run_turn(x, n_pre + 200 * 16)
    streamed = np.concatenate(chunks)
    assert np.array_equal(streamed, end.audio.samples)  # memoryless: the end PCM is the chunks
    lo = np.abs(x * g.gain) < KNEE  # below the knee: exactly the one turn gain
    assert np.allclose(streamed[lo], (x * np.float32(g.gain))[lo], rtol=1e-6, atol=1e-9)
    assert end.stream_id == 1 and end.t_end == 1.0  # the rest of the utterance untouched


def test_never_clips_and_clamps_gain():
    rng = np.random.default_rng(2)
    loud = np.clip(rng.standard_normal(RATE) * 0.6, -1.5, 1.5).astype(np.float32)
    g, chunks, end = run_turn(loud, 4 * WIN)
    assert g.gain_db == 0.0  # loud talker: no attenuation below today's level...
    assert np.max(np.abs(end.audio.samples)) < 1.0  # ...and the limiter keeps it off full scale
    assert np.max(np.abs(soft_limit(np.array([-10.0, 10.0], np.float32)))) <= 1.0
    quiet = (rng.standard_normal(RATE) * lin(-80)).astype(np.float32)  # near-silent: capped gain
    g, _, end = run_turn(quiet, 4 * WIN)
    assert g.gain_db == MAX_GAIN_DB


def test_new_turn_new_gain():
    rng = np.random.default_rng(3)
    near, n1 = synth_turn(*LEVELS["1m"], rng)
    far, n2 = synth_turn(*LEVELS["2m"], rng)
    g = TurnGain(lambda *a: None)
    gains = []
    for x, n in ((near, n1), (far, n2)):
        g("begin", 1, 0.0)
        g("audio", Audio(x[:n + 1536], RATE))
        g("end", Utterance(Audio(x, RATE)))
        gains.append(g.gain_db)
    assert gains[1] > gains[0] + 2  # farther talker: more gain, decided on its own turn


def test_off_switch():
    sink = lambda *a: None
    assert maybe_agc(sink, "off") is sink and maybe_agc(sink, False) is sink
    assert isinstance(maybe_agc(sink, "on"), TurnGain)


def _segment_events(agc_on, beam):
    """A segmenter run over quiet synthetic 6-ch turns at the 2 m level; events as recorded."""
    rng = np.random.default_rng(4)
    ev = []
    vad = lambda w: 1.0 if np.sqrt(np.mean(w * w)) > 0.004 else 0.0  # deterministic Silero stand-in
    seg = Segmenter(maybe_agc(lambda k, *a: ev.append((k, a)), agc_on), prob=vad, beam=beam, start_ms=64,
                    end_silence_ms=300, preroll_ms=320)
    t = 0.0
    for turn in range(3):
        x, _ = synth_turn(*LEVELS["2m"], rng, pre_s=0.6, post_s=0.6)
        x = np.concatenate([x, np.zeros(RATE // 2, np.float32)])  # gap between turns
        for i in range(0, len(x) - WIN + 1, WIN):
            fr = np.zeros((WIN, 6), "<i2")
            fr[:, :4] = np.clip(x[i:i + WIN, None] * 32767, -32768, 32767)
            seg.feed(RATE, 6, t, fr.tobytes())
            t += WIN / RATE
    return ev, seg


def test_segment_decisions_unchanged_with_agc():
    for beam in (None, "mvdr"):
        ev0, s0 = _segment_events("off", Mvdr(echo=False) if beam else None)
        ev1, s1 = _segment_events("on", Mvdr(echo=False) if beam else None)
        assert s0.stats == s1.stats and s0.stats["turns"] >= 2

        def shape(ev):  # every decision: event kinds, ids, times, sizes
            out = []
            for k, a in ev:
                if k == "audio":
                    out.append((k, len(a[0].samples)))
                elif k == "end":
                    u = a[0]
                    out.append((k, u.stream_id, u.t_begin, u.t_end, u.silence_ms, len(u.audio.samples)))
                else:
                    out.append((k,) + tuple(a))
            return out

        assert shape(ev0) == shape(ev1)
        ends0 = [a[0].audio.samples for k, a in ev0 if k == "end"]
        ends1 = [a[0].audio.samples for k, a in ev1 if k == "end"]
        for r, y in zip(ends0, ends1):  # the AGC'd turn is the raw turn scaled (and louder)
            assert rms_db(y) > rms_db(r) + 10
            assert abs(rms_db(y) - TARGET_DBFS) < 4.0


def test_agc_is_cheap():
    rng = np.random.default_rng(5)
    g = TurnGain(lambda *a: None)
    g("begin", 1, 0.0)
    w = (rng.standard_normal(WIN) * 0.003).astype(np.float32)
    g("audio", Audio(w, RATE))
    n = 2000
    t0 = time.perf_counter()
    for _ in range(n):
        g("audio", Audio(w, RATE))
    per = (time.perf_counter() - t0) / n
    assert per < 0.032 * 0.01  # < 1% of real time per 32 ms chunk (typically ~3 us)
    assert speech_level(w) > 0
