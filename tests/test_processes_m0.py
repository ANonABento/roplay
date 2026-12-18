"""Processes M0 (docs/research/processes_design_1216.md section 6): the Process interface and the per-session manager,
observe only, and the adapters over today's running things. For each adapter: the wrapped thing behaves the same with
the manager on and off, and the manager sees its start, status and end. No model, no robot."""

from __future__ import annotations

import statistics
import threading
import time

import pytest

from roplay import processes
from roplay.processes import adapters as A
from roplay.processes.manager import ProcessManager
from roplay.processes.process import CONTROL, WATCH, Budget, Event, Process
from roplay.storage.schemas import Receipt
from tests.test_real_g2 import g2  # noqa: F401  (the stubbed GDK and its fixture, for vrig)
from tests.test_vendor_safety import vrig  # noqa: F401


class FakeProc:
    """A process the manager starts itself (the interface's full path, no live caller in M0)."""
    name, kind, parts, budget = "wipe", CONTROL, frozenset(("l_arm",)), Budget(cpu_cores=0.5, note="test")

    def __init__(self):
        self.outcome, self.stopped, self._ev = None, None, [Event(1.0, "started wiping")]

    def start(self, args):
        return Receipt(tool=self.name, args={k: str(v) for k, v in args.items()}, status="done", say="Started wipe.")

    def stop(self, reason):
        self.stopped = reason

    def status(self):
        return "wiping, 2 passes"

    def events(self):
        out, self._ev = self._ev, []
        return out


def _m(**kw):
    return ProcessManager("test", writer=False, **kw)


# --- the interface and the manager -----------------------------------------------------------------------------------
def test_adapters_and_fake_satisfy_the_process_interface():
    assert isinstance(FakeProc(), Process)
    for p in (A.GestureProc(object(), "wave"), A.RallyProc(object(), "play_point")):
        assert isinstance(p, Process) and p.outcome is None
        assert p.start({}).status == "refused" and "observed only" in p.start({}).say  # M0: never started by us


def test_manager_table_parts_events_receipts_and_lines():
    m = _m()
    g = A.GestureProc(type("R", (), {"_queue": [], "_halt": None, "_thread": None})(), "wave")
    rid = m.began(g, {"clip": "wave"})
    i = m.began(A.IdleProc(type("I", (), {"breaths": 3, "playing": False, "refused": None, "log": [],
                                         "spec": None, "nice": 10, "thread": None})()))
    m.note(rid, "layered nod", wake=False)
    snap = m.snapshot()
    names = [r["name"] for r in snap["running"]]
    assert names == ["gesture", "idle"] and snap["parts"]["head"] == "idle" and snap["parts"]["l_arm"] == "gesture"
    assert snap["overlaps"] == {"torso: idle over gesture": 1, "head: idle over gesture": 1}
    assert snap["running"][0]["events"][0]["text"] == "layered nod"
    lines = m.lines()
    assert lines[0].startswith("- gesture (control, 0 s): playing wave") and "3 breaths" in lines[1]
    m.ended(rid, "done", "Played wave.")
    snap = m.snapshot()
    assert [r["name"] for r in snap["running"]] == ["idle"] and snap["parts"] == {"torso": "idle", "head": "idle"}
    assert snap["ended"][-1]["status"] == "done" and snap["ended"][-1]["say"] == "Played wave."
    assert g.outcome is not None and g.outcome.status == "done"  # the one receipt at the end
    out = m.close()
    assert out["running"] == [] and out["ended"][-1]["name"] == "idle" and out["ended"][-1]["status"] == "stopped"
    assert out["counts"] == {"started": 2, "ended": 2, "events": 1} and i


def test_manager_started_process_ends_on_its_outcome_and_observed_ones_cannot_be_stopped_by_it():
    m = _m()
    p = FakeProc()
    assert m.start(p, {"until": "clean"}).status == "done"
    m._poll()
    snap = m.snapshot()
    assert snap["running"][0]["status"] == "wiping, 2 passes" and snap["running"][0]["events"][0]["text"] == \
        "started wiping"
    assert m.stop("wipe", "test").status == "done" and p.stopped == "test"
    p.outcome = Receipt(tool="wipe", status="stopped", say="stopped after 2 passes")
    m._poll()
    assert m.snapshot()["running"] == [] and m.snapshot()["ended"][-1]["status"] == "stopped"
    m.began(A.RallyProc(type("R", (), {"points": 1, "score": {}})(), "play_point"))
    r = m.stop("rally", "test")
    assert r.status == "refused" and "observed only" in r.say
    assert m.stop("nothing", "x").status == "refused"


def test_hooks_never_wait_for_the_manager():
    """A hook while the writer holds the manager's lock (a slow log handler, a snapshot): returns at once."""
    m = _m()
    with m._lock:
        t0 = time.perf_counter()
        rid = m.began(FakeProc())
        m.note(rid, "x")
        m.ended(rid, "done")
        took = time.perf_counter() - t0
    assert took < 0.005
    assert m.snapshot()["counts"]["ended"] == 1


def hook_cost_us(n: int = 20000):
    """Median microseconds of one began + one ended (the pair every observed start / end adds)."""
    m = _m()
    p = FakeProc()
    samples = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(n):
            m.ended(m.began(p), "done")
        samples.append((time.perf_counter() - t0) / n * 1e6)
        m._q.clear()
    return statistics.median(samples)


def test_hook_cost_is_microseconds():
    us = hook_cost_us()
    print(f"\nbegan + ended: {us:.2f} us per pair")
    assert us < 20.0


def test_writer_thread_logs_start_status_and_end(caplog):
    import logging

    caplog.set_level(logging.INFO, logger="roplay.voice")
    m = ProcessManager("t", period_s=0.02, status_every_s=0.0)
    rid = m.began(FakeProc(), {"x": 1})
    time.sleep(0.15)
    m.ended(rid, "done", "ok")
    m.close()
    text = caplog.text
    assert "[voice] process start wipe#1 (control: l_arm) x=1; budget cpu 0.5 (test)" in text
    assert "[voice] process status wipe#1: wiping, 2 passes" in text and "event wipe#1: started wiping" in text
    assert "[voice] process end wipe#1: done after" in text and "session t: 1 started, 1 ended" in text


def test_off_switch(monkeypatch):
    class S:
        def close(self):
            return "closed"
    s = S()
    monkeypatch.setenv(processes.ENV, "0")
    assert processes.observe_session(s) is None and "close" not in vars(s)
    monkeypatch.setenv(processes.ENV, "1")
    m = processes.observe_session(s, writer=False)
    assert m is not None and s.processes is m and s.close() == "closed" and m.closed


# --- gesture runner -------------------------------------------------------------------------------------------------
def _runner_run(on: bool):
    from roplay.orchestrator.next.body_lane import load_body_policy
    from roplay.social.gesture_runner import GestureRunner

    ends = []
    hold = threading.Event()

    def play(clip):
        if clip == "wave":
            hold.wait(2.0)
        time.sleep(0.05)
        return Receipt(tool="act", args={"clip": clip}, status="refused" if clip == "bow" else "done", say=f"{clip}.")
    r = GestureRunner(play, load_body_policy(), on_end=lambda c, rc, h: ends.append((c, rc.status, h)))
    m = _m() if on else None
    if on:
        A.observe_gestures(m, r)
    t0 = time.monotonic()
    verdicts = [r.submit(c)[0] for c in ("wave", "bow", "nod")]
    while r.playing() != "wave":
        time.sleep(0.001)
    r.stop("the person said stop")  # the wave held, bow and nod dropped
    r.submit("nod")
    hold.set()
    assert r.wait_idle(5.0)
    took = time.monotonic() - t0
    # (the runner's own thread start races the submits: "queued nod after bow / after wave", and where "start wave"
    # falls, differ run to run with or without the manager; what happened, gesture by gesture, does not)
    log = sorted(repr(sorted((k, v) for k, v in e.items() if k not in ("t", "waited_s", "why"))) for e in r.log)
    return verdicts, ends, log, took, m


def test_gesture_runner_same_with_the_manager_on_and_off():
    off = _runner_run(False)
    on = _runner_run(True)
    assert on[:3] == off[:3]
    assert abs(on[3] - off[3]) < 0.05
    snap = on[4].snapshot()
    ended = [(e["args"]["clip"], e["status"]) for e in snap["ended"]]
    assert ended == [("wave", "done"), ("nod", "done")] and snap["running"] == []
    assert snap["counts"]["started"] == 2


def test_gesture_status_line_while_playing():
    from roplay.orchestrator.next.body_lane import load_body_policy
    from roplay.social.gesture_runner import GestureRunner

    go = threading.Event()
    r = GestureRunner(lambda c: go.wait(2.0) and Receipt(tool="act", status="done", say="ok"), load_body_policy())
    m = _m()
    A.observe_gestures(m, r)
    r.submit("wave")
    r.submit("bow")
    time.sleep(0.05)
    assert m.lines() == ["- gesture (control, 0 s): playing wave, 1 waiting"]
    go.set()
    assert r.wait_idle(3.0)
    assert len(m.snapshot()["ended"]) == 2


# --- nav jobs -------------------------------------------------------------------------------------------------------
def _nav_run(on: bool):
    from tests.test_nav_session import _brain, _decide  # noqa: F401
    from roplay.orchestrator.decider import Decision

    b, tools, driver = _brain(lambda t: Decision("On it.", "go_to", {"place": "shelf"},
                                                 calls=[("go_to", {"place": "shelf"})]), speedup=20.0)
    said = []
    b.speech = said.append
    m = _m() if on else None
    if on:
        A.observe_nav(m, tools)
    t0 = time.monotonic()
    turn = b.hear("go to the shelf")
    turn_s = time.monotonic() - t0
    res = tools.wait(30.0)
    done_s = time.monotonic() - t0
    r = tools.call("go_to", {"place": "shelf"})  # there already: a second trip
    time.sleep(0.05)
    tools.stop("the person said stop")
    res2 = tools.wait(10.0)
    return (turn.calls, res.status, res2.status, r.say, list(tools.log), [s.strip() for s in said]), turn_s, done_s, m


def test_nav_jobs_same_with_the_manager_on_and_off():
    off = _nav_run(False)
    on = _nav_run(True)
    assert on[0] == off[0]
    assert on[1] < 0.5 and abs(on[2] - off[2]) < max(0.3, 0.2 * off[2])  # the receipt at once; the drive the same
    snap = on[3].snapshot()
    assert [(e["args"]["job"], e["status"]) for e in snap["ended"]][:1] == [("go_to:shelf", "done")]
    assert snap["running"] == [] and snap["counts"]["started"] == 2


def test_nav_status_line_and_stop_seen_as_stopped():
    from roplay.orchestrator.decider import Decision
    from tests.test_nav_session import _brain

    b, tools, driver = _brain(lambda t: Decision(""), speedup=1.0)
    m = _m()
    A.observe_nav(m, tools)
    assert tools.call("go_to", {"place": "shelf"}).status == "done"
    time.sleep(0.2)
    assert m.lines() == ["- nav (control, 0 s): go_to:shelf: under way"]
    assert m.snapshot()["parts"] == {"base": "nav"}
    tools.stop("stop")
    tools.wait(5.0)
    e = m.snapshot()["ended"][-1]
    assert e["status"] == "stopped" and m.snapshot()["parts"] == {}


# --- the glance -----------------------------------------------------------------------------------------------------
class _Lane:
    rate = 50.0

    def __init__(self):
        from roplay.orchestrator.sight import SightResult

        self.SR, self.results, self.ticks, self.closed = SightResult, [], 0, False
        self.brain = type("B", (), {"hear": lambda self, text: f"heard {text}"})()

    def tick(self, now):
        self.ticks += 1
        if self.ticks % 5 == 0:
            self.results.append(self.SR(now, "acted", said="Hi!", calls=["act(clip=wave)"], latency_s=0.01))

    def turn_over(self, now):
        pass

    def close(self):
        self.closed = True


def _sight_run(on: bool):
    from roplay.voice.sight_live import SightLive

    lane = _Lane()
    live = SightLive(lane, lane.rate)
    m = ProcessManager("t", period_s=0.02) if on else None
    live.start()
    if on:
        A.observe_sight(m, live)
    time.sleep(0.3)
    heard = lane.brain.hear("hello")
    live.stop()
    return lane, heard, m


def test_glance_same_with_the_manager_on_and_off():
    off_lane, off_heard, _ = _sight_run(False)
    lane, heard, m = _sight_run(True)
    assert heard == off_heard and lane.closed and abs(lane.ticks - off_lane.ticks) <= 3
    time.sleep(0.05)
    snap = m.close()
    e = snap["ended"][-1]
    assert e["name"] == "glance" and e["status"] == "done" and e["say"] == f"{len(lane.results)} glances"
    assert snap["counts"]["events"] == len(lane.results) >= 2  # each glance's result, read from the lane's log


# --- the idle breath ------------------------------------------------------------------------------------------------
def test_idle_same_with_the_manager_on_and_off(vrig, tmp_path):  # noqa: F811 (the fixture)
    from tests.test_charctl_m4 import SPEC, _rg, _streamed
    from roplay.social import idle_layer as IL

    gate, make = vrig
    out = {}
    for on in (False, True):
        arm, robot = make(operator=True, enabled=True, sensitivity=2)
        rg, home = _rg(robot, tmp_path, [])
        lay = IL.IdleLayer(rg, robot, spec=SPEC)
        m = _m() if on else None
        if on:
            A.observe_idle(m, lay)
        rec = lay.step()
        lay.close(1.0)
        out[on] = (bool(rec and rec["ok"]), _streamed(arm), lay.breaths, m)
    assert out[True][0] == out[False][0] and out[True][2] == out[False][2] == 1
    assert out[True][1] == out[False][1]  # the same rows streamed, tick for tick
    m = out[True][3]
    m._poll()
    snap = m.snapshot()
    assert snap["ended"][-1] == {**snap["ended"][-1], "name": "idle", "status": "done", "say": "1 breaths"}
    assert snap["counts"]["events"] >= 1  # the idle's own log: "cleared" (its plan rehearsed in the twin)


# --- the rally ------------------------------------------------------------------------------------------------------
def _rally_run(on: bool, tmp_path, monkeypatch):
    import roplay.rally.live as live_mod
    from roplay.orchestrator.decider import Decision, ScriptedDecider
    from roplay.rally.live import RallyLive

    monkeypatch.setattr(live_mod, "DATA", tmp_path)
    d = ScriptedDecider([Decision("Middle!", "play_point", {"zone": "middle"}), Decision("Again?")])
    live = RallyLive.open("hothead", d, seed=0)
    m = processes.observe_session(live, "ping_pong", writer=False) if on else None
    t0 = time.monotonic()
    said = "".join(live.voice.stream("ready", stop=lambda: False))
    took = time.monotonic() - t0
    rs = [(r.tool, r.status, r.say) for r in live.brain.tb.log]
    out = live.close(live.voice)
    return said, rs, out["points"], took, m


def test_rally_same_with_the_manager_on_and_off(tmp_path, monkeypatch):
    monkeypatch.setenv(processes.ENV, "1")
    off = _rally_run(False, tmp_path, monkeypatch)
    on = _rally_run(True, tmp_path, monkeypatch)
    assert on[:3] == off[:3]
    m = on[4]
    snap = m.snapshot()
    e = [x for x in snap["ended"] if x["name"] == "rally"]
    assert len(e) == 1 and e[0]["args"] == {"call": "play_point", "zone": "middle"}
    assert e[0]["say"] == next(r[2] for r in on[1] if r[0] == "play_point") and m.closed
    print(f"\nrally point: off {off[3]:.3f} s, on {on[3]:.3f} s")


# --- the pose watcher / senses lane ---------------------------------------------------------------------------------
class _Sense:
    name = "pose"
    last_people = 1

    def __init__(self):
        self.n, self.closed = 0, False

    def look(self, rgb, t, now, states=(), arms_moving=False):
        from roplay.social.senses import Reaction

        self.n += 1
        return [Reaction(now, "pose", "waved", gesture="wave", note="they waved")] if self.n % 3 == 0 else []

    def close(self):
        self.closed = True


def _senses_run(on: bool):
    from roplay.social.senses import SenseLane

    told = []
    lane = SenseLane([_Sense()], tell=lambda t, note: told.append((t, note)), dedupe_s=0.0)
    m = _m() if on else None
    if on:
        A.observe_senses(m, lane)
    outs = [[(r.what, r.gesture) for r in lane.step(None, float(i), float(i))] for i in range(9)]
    lane.close()
    return outs, told, m


def test_senses_same_with_the_manager_on_and_off():
    off = _senses_run(False)
    on = _senses_run(True)
    assert on[:2] == off[:2]
    m = on[2]
    m._poll()
    snap = m.snapshot()
    assert snap["ended"][-1]["name"] == "senses" and snap["ended"][-1]["say"] == "3 reactions"


# --- a live social session: prompts and tools byte-identical --------------------------------------------------------
def _social(on: bool, monkeypatch, tmp_path):
    import roplay.social.session_live as sl
    from roplay.orchestrator.decider import Decision, ScriptedDecider
    from roplay.social.session_live import SocialLive

    monkeypatch.setenv("ROPLAY_NAV", "1")
    monkeypatch.setenv("ROPLAY_SIGHT", "0")
    monkeypatch.setenv("ROPLAY_SPEECH_SIGHT", "0")
    monkeypatch.setattr(sl, "DATA", tmp_path)

    def player(brain, robot, skills):
        brain.tb.skills.act = lambda clip: Receipt(tool="act", args={"clip": clip}, status="done", say="ok")
        return ["wave", "nod"]
    asked = []
    dec = ScriptedDecider(lambda msgs: asked.append([dict(x) for x in msgs]) or Decision("Hello!", "act", {"clip": "wave"}))
    s = SocialLive.open("default", dec, arm="twin", player=player, frames=None)
    m = processes.observe_session(s, "social", writer=False) if on else None
    try:
        s.brain.hear("hi")
        assert s.brain.runner.wait_idle(5.0)
        return s.brain.system, s.brain.tb.schemas(), s.brain._state(), asked, m
    finally:
        s.close()


def test_social_session_prompts_are_byte_identical_and_the_manager_sees_the_gesture(monkeypatch, tmp_path):
    off = _social(False, monkeypatch, tmp_path)
    on = _social(True, monkeypatch, tmp_path)
    assert on[0] == off[0] and on[1] == off[1] and on[2] == off[2]
    assert on[3] == off[3]  # the exact messages the decider was sent
    m = on[4]
    assert m.closed and [e["name"] for e in m.snapshot()["ended"]] == ["gesture"]
