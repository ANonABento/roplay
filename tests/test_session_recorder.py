"""The synchronized session recorder (roplay.recording, docs/research/session_recorder.md): sync accuracy on a fake
session with known ground truth, the brain's input byte-identical with the recorder on and off (and rebuilt exactly
from the files), the off switch, a crashing recorder never stopping a session, the LeRobot v3 export read back, the
dreaming export, retention / delete, and a live twin social session recorded end to end (slow)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

from roplay import recording
from roplay.orchestrator.decider import Decision, ScriptedDecider
from roplay.recording import dream, lerobot3, retention, taps
from roplay.recording.fake_session import FakeHalSpeaker, FakeLane, FakeSegmenter
from roplay.recording.reader import SessionReader
from roplay.recording.session import SessionRecorder


@pytest.fixture
def on(monkeypatch, tmp_path):
    monkeypatch.setenv("ROPLAY_RECORD", "1")
    monkeypatch.setenv("ROPLAY_RECORD_DIR", str(tmp_path / "sessions"))
    monkeypatch.setenv("ROPLAY_RECORD_ENCODER", "jpeg")  # (no encoder probe in unit tests)
    monkeypatch.setattr(recording, "_current", None)
    monkeypatch.setattr(recording, "_VOICE", {"attached": False})
    yield tmp_path / "sessions"
    r = recording._current
    if r is not None and not r.closed:
        r.close()


class Capture(ScriptedDecider):
    """A scripted decider that keeps every request exactly as the model would get it (json, as OpenAIDecider sends)."""

    def __init__(self, script):
        super().__init__(script)
        self.sent = []

    def open_chunks(self, messages, tools):
        self.sent.append(json.dumps([messages, tools]))
        return super().open_chunks(messages, tools)


def _script():
    return [Decision("Fine. One burger.", "order", {"items": "burger"}),
            Decision("Getting it.", "fetch", {"item": "burger"}),
            Decision("Here, one burger."),
            Decision("You're welcome!")]


def _brain_session(record: bool, root=None):
    from roplay.voice.brain_link import BrainVoice, stub_brain

    dec = Capture(_script())
    brain = stub_brain("fast_food_counter", "hothead", decider=dec)

    class Table:  # what run.py hands record_session: a live session's brain (no robot here)
        pass
    t = Table()
    t.brain, t.closed = brain, False
    t.close = lambda *a, **k: setattr(t, "closed", True)
    rec = recording.record_session(t, "talk", models=["decider=scripted@test"]) if record else None
    bv = BrainVoice(brain)
    said = ["".join(bv.stream("A burger please")), "".join(bv.stream("Thanks"))]
    out = (brain.system, json.dumps(brain.tb.schemas()), brain._state(), list(dec.sent), said)
    t.close()
    return out, rec


# --- the off switch ----------------------------------------------------------------------------------------------
def test_off_switch_wraps_nothing(monkeypatch, tmp_path):
    monkeypatch.delenv("ROPLAY_RECORD", raising=False)
    monkeypatch.setenv("ROPLAY_RECORD_DIR", str(tmp_path / "s"))
    assert not recording.enabled()
    from roplay.voice.brain_link import stub_brain

    dec = Capture(_script())
    brain = stub_brain("fast_food_counter", "hothead", decider=dec)

    class T:
        pass
    t = T()
    t.brain = brain
    close = t.close = lambda *a, **k: None
    seg, spk = FakeSegmenter(), FakeHalSpeaker()
    assert recording.record_session(t, "talk") is None and recording.attach_voice(seg=seg, out=spk) == []
    assert recording.start("x") is None and recording.current() is None
    assert t.close is close and "open_chunks" not in vars(dec) and "decide" not in vars(dec)
    assert "hear" not in vars(brain) and "call" not in vars(brain.tb) and "feed" not in vars(seg)
    assert "_publish" not in vars(spk) and not (tmp_path / "s").exists()


# --- hooks: microseconds, never blocking ------------------------------------------------------------------------
def test_hooks_cost_microseconds(tmp_path):
    """Per-call cost, the best of 5 rounds (the Mac is shared: one slow round is the machine, not the hook)."""
    pcm = bytes(640 * 6)

    def per_call(fn, n):
        best = 1e9
        for _ in range(5):
            t0 = time.perf_counter()
            for i in range(n):
                fn(i)
            best = min(best, 1e6 * (time.perf_counter() - t0) / n)
        return best
    r = SessionRecorder(tmp_path, "cost", writer=False)
    audio_us = per_call(lambda i: r.audio("mic_raw", 0.0, 16000, 6, pcm), 4000)
    r._q.clear()
    event_us = per_call(lambda i: r.event("x", a=i), 4000)
    r._q.clear()
    seg, seg2 = FakeSegmenter(), FakeSegmenter()
    taps.tap_segmenter(seg, r)
    tapped = per_call(lambda i: seg.feed(16000, 6, time.time(), pcm), 1000)
    bare = per_call(lambda i: seg2.feed(16000, 6, time.time(), pcm), 1000)
    print(f"hook cost: audio {audio_us:.2f} us, event {event_us:.2f} us, mic feed tap +{tapped - bare:.2f} us")
    assert audio_us < 10 and event_us < 10 and tapped - bare < 30
    r._q.clear()
    r.close()


def test_queue_is_bounded_when_the_writer_stalls(tmp_path, monkeypatch):
    from roplay.recording import session as S

    monkeypatch.setattr(S, "MAX_QUEUE", 100)
    r = SessionRecorder(tmp_path, "full", writer=False)
    for i in range(500):
        r.event("x", i=i)
    for i in range(200):
        r.frame("head", 0.0, np.zeros((4, 4, 3), np.uint8))
    assert len(r._q) <= 100 and r.dropped["event"] == 400 and r.dropped.get("frame", 0) > 0
    r.close()


# --- sync on one clock: a fake session with known ground truth ---------------------------------------------------
def test_sync_accuracy_fake_session(tmp_path):
    from roplay.recording import fake_session

    out = fake_session.run(tmp_path, seconds=2.5, hz=50.0, encoder="jpeg")
    e = out["errors"]
    print("sync errors (s):", json.dumps({k: None if v is None else round(v, 5) for k, v in e.items()}))
    assert abs(e["tts_s"]) < 0.001  # the speaker's own play schedule, moved onto the session clock
    assert abs(e["mic_raw_s"]) < 0.010 and abs(e["mic_beamformed_s"]) < 0.010  # arrival jitter 0-5 ms + sleep overshoot
    assert 0.0 <= e["joint_step_s"] <= 1 / 50.0 + 0.005  # one sample period at most
    assert abs(e["camera_vs_its_read_s"]) < 0.002  # the frame is timed at its read
    assert 0.0 <= e["camera_vs_flash_s"] <= 1 / 15.0 + 0.02  # + the camera's own read period
    assert abs(e["llm_request_s"]) < 0.005
    assert out["summary"]["hook_errors"] == 0 and not out["summary"]["broken"]


# --- the brain: byte-identical input, rebuilt exactly from the files ---------------------------------------------
def test_brain_input_byte_identical_on_and_off_and_rebuilt_exactly(on):
    off, _ = _brain_session(False)
    got, rec = _brain_session(True)
    assert got[0] == off[0] and got[1] == off[1] and got[2] == off[2]  # system prompt, tools, state block
    assert got[3] == off[3] and len(got[3]) >= 4  # every request the model got, byte for byte
    assert got[4] == off[4]  # what was said
    assert rec is not None and rec.closed
    s = SessionReader(rec.dir)
    reqs = s.requests()
    assert [json.dumps([r["messages"], r["tools"]]) for r in reqs] == got[3]  # the recorded input == the sent one
    assert [r["reply"]["tool_calls"][0]["function"]["name"] if r["reply"]["tool_calls"] else None for r in reqs] == \
        ["order", "fetch", None, None, None, None][:len(reqs)]
    assert all(r["reply"]["complete"] for r in reqs) and reqs[0]["params"]["decider"] == "Capture"
    turns = [e for e in s.events("brain.turn") if e["phase"] == "start"]
    assert [t["text"] for t in turns] == ["A burger please", "Thanks"] and reqs[0]["turn"] == turns[0]["turn"]
    tools = [e["tool"] for e in s.events("tool.call")]
    assert tools[:2] == ["order", "fetch"] and [e["status"] for e in s.events("tool.result")][:2] == ["done", "done"]
    assert s.meta["models"] == ["decider=scripted@test"] and s.meta["persona"]["id"]
    # the dreaming export: inputs exactly as the brain sent them, a body to replay through a teacher
    out = dream.export([rec.dir], rec.dir.parent / "dream.jsonl")
    cases = [json.loads(x) for x in Path(out["out"]).read_text().splitlines()]
    assert out["cases"] == len(reqs) and [json.dumps([c["messages"], c["tools"]]) for c in cases] == got[3]
    assert cases[0]["context"]["turn_text"] == "A burger please" and cases[0]["context"]["receipts"]
    body = dream.replay_body(cases[0], model="teacher")
    assert body["model"] == "teacher" and body["messages"] == cases[0]["messages"]


def test_images_in_requests_stored_once_and_rebuilt_byte_identical(tmp_path):
    import base64

    jpg = bytes(range(256)) * 8
    url = "data:image/jpeg;base64," + base64.b64encode(jpg).decode()
    msgs = [{"role": "system", "content": "be kind"},
            {"role": "user", "content": [{"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": url}},
                                         {"type": "text", "text": "Person: hi"}]}]
    r = SessionRecorder(tmp_path, "img", writer=False)
    dec = Capture([Decision("Hi!"), Decision("Hi again!")])
    taps.tap_decider(dec, r)
    for _ in range(2):
        for _c in dec.open_chunks(msgs, [{"type": "function", "function": {"name": "act"}}])[0]:
            pass
    r.close()
    s = SessionReader(r.dir)
    assert [json.dumps([q["messages"], q["tools"]]) for q in s.requests()] == dec.sent
    assert len(list((r.dir / "brain" / "frames").iterdir())) == 1 and len(list((r.dir / "brain" / "prompts").iterdir())) == 1
    assert url not in (r.dir / "events.jsonl").read_text()  # the picture is a file, not inline


# --- a crash in the recorder never stops a session ---------------------------------------------------------------
def test_writer_crash_marks_broken_and_the_session_goes_on(on, monkeypatch):
    from roplay.recording import session as S

    def boom(self, item):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(S.SessionRecorder, "_write", boom)
    from roplay.voice.brain_link import BrainVoice, stub_brain

    dec = Capture(_script())
    brain = stub_brain("fast_food_counter", "hothead", decider=dec)

    class T:
        pass
    t = T()
    t.brain = brain
    t.close = lambda *a, **k: "closed"
    rec = recording.record_session(t, "talk")
    rec.event("x")
    rec.drain()
    assert rec.broken.startswith("OSError") and recording.current() is None
    said = "".join(BrainVoice(brain).stream("A burger please"))  # the turn runs as if nothing happened
    assert "Fine. One burger." in said and len(dec.sent) >= 3
    assert t.close() == "closed" and rec.closed


def test_a_raising_recorder_inside_every_tap_passes_the_original_through(tmp_path):
    class Bad:
        def __getattr__(self, name):
            raise RuntimeError("recorder bug")
    bad = Bad()
    seg, spk, lane = FakeSegmenter(), FakeHalSpeaker(), FakeLane()
    taps.tap_segmenter(seg, bad)
    taps.tap_speaker(spk, bad)
    taps.tap_lane(lane, bad)
    seg.feed(16000, 6, time.time(), bytes(640 * 6))
    spk._publish(bytes(3200))
    assert seg.fed == 1 and len(spk.played) == 1 and lane.frames() is not None
    dec = Capture([Decision("Hi")])
    taps.tap_decider(dec, bad)
    assert [c for c in dec.open_chunks([{"role": "user", "content": "x"}], [])[0]] and len(dec.sent) == 1

    class L:
        on_partial, on_final = None, None
    lst = L()
    got = []
    lst.on_final = lambda u, tr: got.append(tr.text)
    taps.tap_listener(lst, bad)

    class U:
        t_begin = t_end = time.time()
        stream_id, silence_ms, end_reason = 1, 0.0, ""

        class audio:
            seconds = 1.0

    class Tr:
        text, backend, latency_s = "hello", "fake", 0.1
    lst.on_final(U(), Tr())
    lst.on_partial("hel")
    assert got == ["hello"]


def test_session_close_raising_still_closes_the_recorder(on):
    class T:
        brain = None

        def close(self, *a, **k):
            raise RuntimeError("arm home failed")
    t = T()
    rec = recording.record_session(t, "x")
    with pytest.raises(RuntimeError):
        t.close()
    assert rec.closed and json.loads((rec.dir / "meta.json").read_text())["summary"]["duration_s"] >= 0


# --- voice taps, logs, operator, barge ---------------------------------------------------------------------------
def test_voice_taps_logs_operator_and_barge(on, caplog):
    import logging

    caplog.set_level(logging.INFO)  # (the voice process logs at INFO: run.setup_logging)

    class T:
        brain = None

        def close(self, *a, **k):
            return None
    t = T()
    rec = recording.record_session(t, "social")
    seg, spk = FakeSegmenter(), FakeHalSpeaker()

    class L:
        def __init__(self):
            self.on_partial, self.on_final, self.got = (lambda text: self.got.append(text)), None, []
    lst = L()
    assert recording.attach_voice(seg=seg, out=spk, listener=lst) == ["mic", "speaker", "stt"]
    seg.feed(16000, 6, time.time(), np.ones((320, 6), "<i2").tobytes() * 1)
    spk._publish(np.full(1600, 1000, "<i2").tobytes())
    lst.on_partial("a bur")

    class Sys:
        mode, why, changed_at = "run", "", time.time()
    sysm = Sys()

    class Intr:
        cuts = []
    intr = Intr()
    recording.watch_system(sysm, intr)
    rec.drain()
    sysm.mode, sysm.why, sysm.changed_at = "pause", "console PAUSE", time.time()
    intr.cuts = intr.cuts + [{"t": time.time(), "why": "stop word", "source": "speech", "text": "stop", "job": "fetch"}]
    logging.getLogger("roplay.voice").info("[voice] arm     rehearsal can_0 PASS plan=0.2 rehearse=0.1 total=0.3")
    rec.drain()
    t.close()
    s = SessionReader(rec.dir)
    assert lst.got == ["a bur"] and set(s.audio_streams()) == {"mic", "mic_raw", "tts"}
    assert s.audio("mic_raw")[0].shape == (320, 6) and s.audio("tts")[0].shape == (1600, 1)
    assert [e["mode"] for e in s.events("operator.system")] == ["run", "pause"]
    assert s.events("barge.cut")[0]["text"] == "stop" and s.events("stt.partial")[0]["text"] == "a bur"
    assert any("rehearsal can_0 PASS" in e["msg"] for e in s.events("log"))


# --- exports -----------------------------------------------------------------------------------------------------
def test_lerobot_v3_export_reads_back_as_one_episode_with_its_sidecar(tmp_path):
    from roplay.recording import fake_session

    out = fake_session.run(tmp_path / "s", seconds=2.0, hz=50.0, encoder="jpeg")
    ds = tmp_path / "ds"
    res = lerobot3.export(out["dir"], ds, fps=30, task="say hello")
    ep = lerobot3.read_episode(ds)
    n = res["frames"]
    assert ep["info"]["codebase_version"] == "v3.0" and ep["info"]["total_frames"] == n and ep["task"] == "say hello"
    assert ep["table"]["observation.state"].shape == (n, 21) and ep["table"]["action"].shape == (n, 21)
    assert np.allclose(ep["table"]["timestamp"], np.arange(n) / 30.0, atol=1e-6)
    assert set(ep["videos"]) == {"observation.images.head"} and ep["videos"]["observation.images.head"].is_file()
    import cv2

    cap = cv2.VideoCapture(str(ep["videos"]["observation.images.head"]))
    frames = 0
    while cap.read()[0]:
        frames += 1
    assert frames == n
    assert any(e["k"] == "llm.request" for e in ep["sidecar"]) and all(e["t"] >= 0 for e in ep["sidecar"])
    j = [c for c in ep["info"]["features"]["observation.state"]["names"]]
    k = int(np.argmax(np.ptp(ep["table"]["observation.state"], axis=0)))
    assert len(j) == 21 and np.ptp(ep["table"]["observation.state"][:, k]) == pytest.approx(0.3, abs=1e-4)


# --- retention ---------------------------------------------------------------------------------------------------
def test_retention_delete_and_prune(tmp_path):
    root = tmp_path / "sessions"
    a = SessionRecorder(root, "old", writer=False)
    a.close()
    b = SessionRecorder(root, "new", writer=False)
    b.close()
    meta = json.loads((a.dir / "meta.json").read_text())
    meta["clock"]["wall0"] -= 30 * 86400
    (a.dir / "meta.json").write_text(json.dumps(meta))
    assert retention.prune(root, keep_days=14, max_gb=50) == [a.id] and not a.dir.exists() and b.dir.exists()
    with pytest.raises(ValueError):
        retention.delete(root, "..")
    with pytest.raises(ValueError):
        retention.delete(root, "nope")
    (b.dir / "keep").write_text("x")
    assert retention.prune(root, keep_days=0, max_gb=0) == []  # kept
    retention.delete(root, b.id)
    assert not b.dir.exists()


# --- a live twin social session, end to end (slow: the twin opens twice) -----------------------------------------
def _social(record: bool, monkeypatch, tmp_path):
    import roplay.social.session_live as sl
    from roplay.social.session_live import SocialLive

    monkeypatch.setenv("ROPLAY_SIGHT", "0")
    monkeypatch.setenv("ROPLAY_SPEECH_SIGHT", "0")
    monkeypatch.setattr(sl, "DATA", tmp_path)
    from roplay.factory.episodes.adapter import G2Adapter
    from roplay.storage.schemas import Receipt

    def player(brain, robot, skills):  # `act` = a small arm move at the speed cap (the twin refuses the real clips'
        def act(clip):                 # 1.5 rad/s: speed_cap_decisions, all caps 0.3), in real time
            j = G2Adapter(robot.profile).arm_joints[3]
            q = robot.joint_positions([j])[0]
            robot.move_joints([j], [q - 0.15], 0.25)
            robot.move_joints([j], [q], 0.25)
            return Receipt(tool="act", args={"clip": clip}, status="done", say="ok")
        brain.tb.skills.act = act
        return ["wave", "nod"]
    asked = []
    dec = ScriptedDecider(lambda msgs: asked.append(json.dumps(msgs)) or Decision("Hello there!", "act", {"clip": "wave"}))
    s = SocialLive.open("default", dec, arm="twin", player=player, frames=None)
    s.robot.realtime = True  # (the twin at the robot's pace: physics steps wait for the wall clock)
    spk = FakeHalSpeaker()
    rec = recording.record_session(s, "social", models=["decider=scripted@test"]) if record else None
    if record:
        recording.attach_voice(out=spk)

    def speech(piece):  # the live voice: 0.3 s of tone per spoken piece, published in 100 ms chunks
        for _ in range(3):
            spk._publish((np.sin(np.arange(1600) / 4.0) * 8000).astype("<i2").tobytes())
    s.brain.speech = speech
    try:
        t0 = time.time()
        s.brain.hear("hi")
        assert s.brain.runner.wait_idle(60.0)
        time.sleep(0.5)
        t_end = time.time() + 60  # the wave plays on the body lane after the turn: let it finish
        while time.time() < t_end and (s.gestures.playing() or s.brain.runner.playing() is not None):
            time.sleep(0.1)
        time.sleep(0.3)
        return s.brain.system, json.dumps(s.brain.tb.schemas()), s.brain._state(), asked, rec, time.time() - t0
    finally:
        s.close()


@pytest.mark.slow
def test_twin_social_session_recorded_byte_identical_and_exported(on, monkeypatch, tmp_path):
    off = _social(False, monkeypatch, tmp_path / "off")
    got = _social(True, monkeypatch, tmp_path / "on")
    assert got[0] == off[0] and got[1] == off[1] and got[2] == off[2] and got[3] == off[3]
    rec = got[4]
    assert rec.closed
    from roplay.recording import sync

    rep = sync.report(rec.dir)
    print("\n".join(sync.lines(rep)))
    c = rep["chains"][0]
    assert c["tool"] == "act" and c["first_move_after_s"] is not None and c["tts_onset_after_s"] is not None
    assert rep["streams"]["robot/state"]["hz"] > 20
    ds = tmp_path / "ds"
    lerobot3.export(rec.dir, ds, fps=30)
    ep = lerobot3.read_episode(ds)
    assert ep["table"]["observation.state"].shape[1] == 21 and len(ep["table"]["observation.state"]) > 20
