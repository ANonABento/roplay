"""Warm between sessions (robot day 12-05: ~30 s of model loading per Start session, SAM 3 reloaded per
look): the voice process parks after END SESSION (muted, deaf, released from the robot) and takes the
next session with the same settings; the eyes keep a warm worker. No robot, no models: fakes for the
brain / table job / gate, and a stand-in eyes script that speaks the worker protocol."""

import asyncio
import json
import os
import sys
import tempfile
import textwrap
import threading
import time
from pathlib import Path

import pytest

from roplay.runtime.g2.voice import warm
from roplay.voice.system_state import STOP

ARGV = ["loop", "--persona", "rookie", "--brain", "tools", "--scenario", "cleanup", "--arm", "real",
        "--table-scene", "a.yaml", "--hold-file", "/x/hold"]


# --- the voice process's side ------------------------------------------------------------------------
class FakeTable:
    def __init__(self, n):
        self.n, self.closed, self.out = n, 0, {}
        self.robot = types_ns(released=0)
        self.robot.release = lambda: setattr(self.robot, "released", self.robot.released + 1)

    def close(self, respond=None, join_s=20.0):
        self.closed += 1
        return self.out


def types_ns(**kw):
    import types

    return types.SimpleNamespace(**kw)


class Gate:
    def __init__(self):
        self.g = None  # open

    def __call__(self):
        return self.g


@pytest.fixture
def rig(tmp_path, monkeypatch):
    """Sessions with a fake build (a new brain + table per session), a fake gate, exit recorded."""
    from roplay.runtime.g2 import motion_gate

    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path))
    built, exits, gate = [], [], Gate()

    def build(av):
        r = types_ns(history=[], argv=list(av))  # a brain: its own (empty) history
        t = FakeTable(len(built))
        built.append((r, t))
        return r, t

    s = warm.Sessions(ARGV, build, hold_of=lambda av: None, warm_s=30.0, data=tmp_path,
                      exit=lambda rc: exits.append(rc), read_gate=gate, deadline_s=5.0)
    return s, built, exits, gate, tmp_path


def _end_session(s, gate):
    s.system.start(period_s=0.01)
    gate.g = ("stop", "session ended", time.time() + 1)  # END SESSION (closed after the session began)
    for _ in range(200):
        if s.system.mode == STOP:
            break
        time.sleep(0.01)
    s.ending.begin(s.system.why)  # (follow()'s stop hook does this in run.py)
    s.finish()


def test_signature_ignores_the_per_session_options_and_sees_file_edits(tmp_path):
    p = tmp_path / "persona.yaml"
    p.write_text("a: 1\n")
    a = ARGV + ["--persona-file", str(p)]
    b = [x if x != "a.yaml" else "b.yaml" for x in a]  # another table scene: the same process
    assert warm.signature(a, tmp_path) == warm.signature(b, tmp_path)
    c = [x if x != "rookie" else "hothead" for x in a]  # another persona: a fresh process
    assert warm.signature(a, tmp_path) != warm.signature(c, tmp_path)
    assert "hothead" in warm.differs(a, c)
    sig = warm.signature(a, tmp_path)
    p.write_text("a: 2\n")  # the operator edited the persona in Setup
    assert warm.signature(a, tmp_path) != sig
    p.write_text("a: 1\n")
    (tmp_path / "tts_size").write_text("0.6b\n")  # another voice model size
    assert warm.signature(a, tmp_path) != sig


def test_warm_reuse_resets_the_session_and_releases_the_robot(rig):
    from roplay.runtime.g2 import motion_gate

    s, built, exits, gate, data = rig
    r1, t1 = s.open()
    sys1 = s.system
    assert warm.read_json(warm.status_path(data))["state"] == "busy" and warm.parked(data) is None
    r1.history.append("one cheeseburger")
    motion_gate.own_motion("RealG2 voice")  # the session's real arm took the one-mover lock
    _end_session(s, gate)
    assert t1.closed == 1 and not exits  # the arm home + its record (the Ending), and the process lives on

    got = {}
    th = threading.Thread(target=lambda: got.update(req=s.park(sleep=lambda x: time.sleep(0.01))))
    th.start()
    for _ in range(300):
        if warm.parked(data):
            break
        time.sleep(0.01)
    st = warm.parked(data)
    assert st and st["pid"] == os.getpid() and st["until"] > time.time() + 20
    # parked: deaf, released from the robot, nothing of the old session reachable
    assert s.deaf.is_set() and t1.robot.released == 1 and not motion_gate.owns_motion()
    assert s.respond is None and s.table is None
    nxt = [x if x != "a.yaml" else "fresh_look.yaml" for x in ARGV]
    ok, pid = warm.request(nxt, "new.log", "new.out", data=data, timeout_s=5)
    th.join(5)
    assert ok and pid == os.getpid() and got["req"]["argv"] == nxt and got["req"]["log"] == "new.log"
    assert warm.read_json(warm.status_path(data))["answer"] == "reused" and not exits

    r2, t2 = s.open(got["req"]["argv"])
    assert r2 is not r1 and r2.history == [] and t2 is not t1  # a new brain (no history), a new table job
    assert r2.argv == nxt and s.served == 2 and not s.deaf.is_set()
    assert s.system is not sys1 and s.system.mode != STOP and s.system.t0 >= sys1.t0  # a new SystemState
    # the next session's STOP ends it the same way (the new table's close, not the old one's)
    _end_session(s, gate)
    assert t2.closed == 1 and t1.closed == 1


def test_parked_turns_and_old_turns_are_dropped(rig):
    import queue

    s, built, exits, gate, data = rig
    s.open()
    q = queue.Queue()
    q.put(("old", "turn"))
    q.put(("older", "turn"))
    assert s.drain(q) == 2 and q.empty()
    out = []
    th = threading.Thread(target=lambda: out.extend(s.turns(q, period_s=0.01)))
    th.start()
    q.put(("u", "t"))
    time.sleep(0.05)
    s.system.end("console STOP")
    th.join(2)
    assert out == [("u", "t")] and not th.is_alive()  # the turn loop ends without waiting for speech


def test_expiry_exits(rig):
    s, built, exits, gate, data = rig
    s.warm_s = 0.2
    s.open()
    _end_session(s, gate)
    assert s.park(sleep=lambda x: time.sleep(0.01)) is None and exits == [0]
    assert warm.read_json(warm.status_path(data))["state"] == "gone" and warm.parked(data) is None


def test_another_persona_is_a_fresh_start(rig):
    s, built, exits, gate, data = rig
    s.open()
    _end_session(s, gate)
    th = threading.Thread(target=lambda: s.park(sleep=lambda x: time.sleep(0.01)))
    th.start()
    for _ in range(300):
        if warm.parked(data):
            break
        time.sleep(0.01)
    other = [x if x != "rookie" else "hothead" for x in ARGV]
    ok, why = warm.request(other, data=data, check_only=True)
    assert not ok and "hothead" in why  # live.sh reuse says no before writing anything: live.sh start then
    # a request that slips through anyway (written by hand): refused, and the process exits
    warm._write(warm.request_path(data), {"id": "x", "argv": other})
    th.join(5)
    st = warm.read_json(warm.status_path(data))
    assert exits == [0] and st["answer"] == "refused" and st["state"] == "gone"


def test_no_parking_after_an_unclean_end_or_sigterm(rig):
    s, built, exits, gate, data = rig
    r, t = s.open()
    t.out["brain_still_running"] = True  # a tool still had the arm when the session closed
    _end_session(s, gate)
    s.park()
    assert exits == [0] and warm.parked(data) is None
    exits.clear()
    s.open()
    s.signal()  # SIGTERM (live.sh stop): the session ends, then the process
    for _ in range(300):
        if exits:
            break
        time.sleep(0.01)
    assert exits == [0] and s.system.why == "SIGTERM"
    exits.clear()
    s.exiting = False
    s.open()
    _end_session(s, gate)
    th = threading.Thread(target=lambda: s.park(sleep=lambda x: time.sleep(0.01)))
    th.start()
    for _ in range(300):
        if warm.parked(data):
            break
        time.sleep(0.01)
    s.signal()  # SIGTERM while parked: out at once
    th.join(5)
    assert exits and exits[0] == 0


def test_switch_log_moves_the_file_handler(tmp_path):
    import logging
    from logging.handlers import RotatingFileHandler

    root = logging.getLogger()
    h = RotatingFileHandler(tmp_path / "a.log", maxBytes=1000, backupCount=1)
    root.addHandler(h)
    try:
        warm.switch_log(str(tmp_path / "b.log"), None)
        logging.getLogger("roplay.voice").warning("[voice] step    arm ok: real arm up")
        assert "arm ok" in (tmp_path / "b.log").read_text() and "arm ok" not in (tmp_path / "a.log").read_text()
    finally:
        for x in list(root.handlers):
            if isinstance(x, RotatingFileHandler) and str(tmp_path) in x.baseFilename:
                root.removeHandler(x)
                x.close()


# --- the console's side ------------------------------------------------------------------------------
aiohttp = pytest.importorskip("aiohttp")


@pytest.fixture
def console(tmp_path, monkeypatch):
    from roplay.runtime.g2 import motion_gate
    from roplay.runtime.g2.console import voicelog
    from roplay.runtime.g2.console.server import Console
    from tests.test_console_server import _WS

    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path))
    c = Console(str(tmp_path / "none.log"), "http://127.0.0.1:9", data=str(tmp_path))
    monkeypatch.setattr(c, "llm_check", lambda url: None)
    monkeypatch.setattr(c, "home", lambda what: (True, "at the start pose"))
    ws = _WS()
    c.clients.add(ws)
    calls, voice = [], [False]
    reuse_rc = [0]

    def live_sh(*a):
        calls.append(a)
        if a[0] == "start":
            voice[0] = True
            return 0, "started pid 1"
        if a[0] == "reuse":
            if reuse_rc[0] == 0:
                park(None)
            return reuse_rc[0], "reused the warm voice loop" if reuse_rc[0] == 0 else "no warm reuse: different settings"
        if a[0] == "end":  # the voice parks itself on the gate's STOP
            park(time.time() + 600)
            return 0, ""
        if a[0] == "stop":
            voice[0] = False
            park(None)
        return 0, ""

    def park(until):
        st = {"pid": os.getpid(), "state": "warm" if until else "busy", "until": until or 0}
        warm._write(warm.status_path(tmp_path), st)

    monkeypatch.setattr(c, "live_sh", live_sh)
    monkeypatch.setattr(c.health, "poll", lambda watched=True: {"procs": {"voice": voice[0], "tts": True, "llm": True}})
    monkeypatch.setattr(c.health, "procs", lambda: {"voice": voice[0]})
    c.personas = [{"id": "rookie"}, {"id": "burnout"}]
    run = lambda m: asyncio.run(c.command(ws, m))  # noqa: E731
    tick = lambda: asyncio.run(c.health_tick())  # noqa: E731

    def feed(msg):
        asyncio.run(c.ingest(voicelog.parse(time.strftime("%Y-%m-%d %H:%M:%S") + ",900 " + msg)))
    return c, ws, motion_gate, run, tick, feed, calls, voice, reuse_rc


def _ready(feed):
    feed("[voice] step    models ok: stt nemotron, tts qwen3fast, brain llm")
    feed("[voice] ready   listening, 31.2 s after start")


def test_console_end_parks_then_start_reuses(console):
    c, ws, gate, run, tick, feed, calls, voice, reuse_rc = console
    c.boot_gate()
    run({"cmd": "golive", "persona": "rookie", "scenario": "fast_food"})
    assert calls[-1][0] == "start" and not any(x[0] == "reuse" for x in calls)  # nothing parked: a fresh start
    _ready(feed)
    run({"cmd": "go"})
    run({"cmd": "end"})
    assert calls[-1] == ("end",) and gate.state() == ("stop", "session ended")
    tick()
    s = c.session_msg()
    assert s["state"] == "ended" and not s["live"] and s["voice_warm"]["pid"] == os.getpid()  # parked, not adopted
    run({"cmd": "reset"})
    n = len(calls)
    run({"cmd": "golive", "persona": "rookie", "scenario": "fast_food"})  # within WARM_S: reused
    assert [x[0] for x in calls[n:]] == ["reuse"]
    s = c.session_msg()
    steps = {x["id"]: x for x in s["steps"]}
    assert s["state"] == "starting" and s["reused"] and steps["reset"]["state"] == "ok"  # RESET still ran
    assert steps["models"]["label"] == "models: warm (reused)" and "reused" in steps["voice"]["detail"]
    feed("[voice] step    models ok: warm (reused): stt nemotron, tts qwen3fast, brain llm")
    feed("[voice] ready   listening, 2.1 s after start")
    assert c.session_msg()["state"] == "ready"
    tick()
    assert c.session_msg()["state"] == "ready"  # busy again: a session, not a parked process


def test_console_reuse_refused_falls_back_to_a_fresh_start_and_stop_kills(console):
    c, ws, gate, run, tick, feed, calls, voice, reuse_rc = console
    c.boot_gate()
    run({"cmd": "golive", "persona": "rookie", "scenario": "fast_food"})
    _ready(feed)
    run({"cmd": "end"})
    tick()
    run({"cmd": "reset"})
    reuse_rc[0] = 3  # another persona / setting: the parked process says no
    n = len(calls)
    run({"cmd": "golive", "persona": "burnout", "scenario": "fast_food"})
    assert [x[0] for x in calls[n:]] == ["reuse", "start"] and not c.session_msg()["reused"]
    assert c.session_msg()["steps"][-1]["label"] != "models: warm (reused)"
    _ready(feed)
    run({"cmd": "end"})
    tick()
    run({"cmd": "reset"})
    # STOP during a warm reuse (the reused process loading its session): the start ends, the process is killed
    reuse_rc[0] = 0
    run({"cmd": "golive", "persona": "rookie", "scenario": "fast_food"})
    assert calls[-1][0] == "reuse" and c.session_msg()["state"] == "starting"
    run({"cmd": "stop"})
    s = c.session_msg()
    assert s["state"] == "ended" and calls[-1] == ("stop",) and gate.state() == ("stop", "console STOP")


def test_console_stop_while_live_ends_the_session_when_the_voice_parks(console):
    c, ws, gate, run, tick, feed, calls, voice, reuse_rc = console
    c.boot_gate()
    run({"cmd": "golive", "persona": "rookie", "scenario": "fast_food"})
    _ready(feed)
    run({"cmd": "go"})
    run({"cmd": "stop"})  # the voice ends its session on the operator's STOP and parks (it used to exit)
    feed("[voice] system  STOP (console STOP): ending the session")
    warm._write(warm.status_path(Path(c.data)), {"pid": os.getpid(), "state": "warm", "until": time.time() + 600})
    tick()
    s = c.session_msg()
    assert s["state"] == "ended" and "kept warm" in s["ended"]["why"] and not s["live"]


# --- the eyes' warm worker ---------------------------------------------------------------------------
FAKE = textwrap.dedent('''
    import json, os, sys, time
    sys.path.insert(0, os.environ["REPO"])
    OUT = os.environ["FAKE_OUT"]
    N = [0]

    def look(phrase):
        if "crash" in phrase:
            os._exit(139)  # the worker dies mid-look
        if "slow" in phrase:
            time.sleep(30)
        N[0] += 1
        d = os.path.join(OUT, f"look_{os.getpid()}_{N[0]}")
        os.makedirs(os.path.join(d, "x_look"), exist_ok=True)
        open(os.path.join(d, "scene.yaml"), "w").write("items: []\\n")
        json.dump({"hits": [{"oid": "obj_1", "score": 0.7, "why": "x"}], "chosen": "obj_1"},
                  open(os.path.join(d, "x_look", "look.json"), "w"))
        return 0, f"segmenter: Fake\\nscene: {os.path.join(d, 'scene.yaml')}  (0 items)\\n"

    if "--serve" in sys.argv:
        from roplay.runtime.g2.eyes_server import serve
        k = sys.argv.index("--serve")
        flags = sys.argv[1:k] + sys.argv[k + 2:]
        open(os.path.join(OUT, f"loaded_{os.getpid()}"), "w").write("SAM 3")
        def handle(req):
            json.dump(req.get("more") or [], open(os.path.join(OUT, "more_last.json"), "w"))
            return look(req["phrase"])
        serve(sys.argv[k + 1], handle, flags=flags, idle_s=float(os.environ.get("IDLE", "30")))
    else:
        phrase = sys.argv[-1].replace("crash", "fine")  # the one-shot fallback works
        rc, out = look(phrase)
        print("one-shot"); print(out); sys.exit(rc)
''')


@pytest.fixture
def eyes(tmp_path, monkeypatch):
    from roplay.runtime.g2.eyes_look import EyesProcess

    script = tmp_path / "fake_eyes.py"
    script.write_text(FAKE)
    monkeypatch.setenv("FAKE_OUT", str(tmp_path))
    monkeypatch.setenv("REPO", str(Path(__file__).resolve().parents[1]))
    monkeypatch.setenv("ROPLAY_DATA", str(tmp_path / "data"))
    d = tempfile.mkdtemp(prefix="rpe")  # (a unix socket path must be short)
    sock = os.path.join(d, "w.sock")
    made = []

    def mk(**kw):
        e = EyesProcess(python=sys.executable, script=str(script), server=sock, **kw)
        made.append(e)
        return e
    yield mk, sock, tmp_path
    for e in made:
        e.server = e.server or sock
        e.stop_worker()
    import shutil

    shutil.rmtree(d, ignore_errors=True)


def test_the_consoles_look_now_shares_the_sessions_worker(eyes):
    """12-11: LOOK NOW's --out (the console's looks folder) was one of the worker's flags, so the session's worker
    answered rc 99 and every press reloaded SAM 3. --out (and a closer look's --side) are per-request now."""
    mk, sock, tmp = eyes
    session = mk(timeout_s=20)
    assert session.look("the cube").kind == "chosen" and session.served == 1
    now = mk(timeout_s=20, out=str(tmp / "console_looks"))
    assert now.look("the items", sweep=False).kind == "chosen" and now.served == 1  # served, not one-shot
    assert len(list(tmp.glob("loaded_*"))) == 1  # one SAM 3 load for both
    assert json.loads((tmp / "more_last.json").read_text()) == [f"--out={tmp / 'console_looks'}"]
    assert session.look("the cube", side=["/l/side_yaw+0.60", "/l/side_yaw-0.60"]).kind == "chosen"
    assert json.loads((tmp / "more_last.json").read_text()) == ["--side=/l/side_yaw+0.60", "--side=/l/side_yaw-0.60"]


def test_a_look_run_by_hand_is_answered_by_the_warm_worker(eyes, monkeypatch, capsys):
    """12-11: `eyes_scene.py --local "<phrase>"` by hand loaded SAM 3 every time (every look in out/eyes_newtable:
    warm false). It asks the shared worker now; --one-shot, other engines or a saved look still run in-process."""
    import importlib.util

    mk, sock, tmp = eyes
    assert mk(timeout_s=20).look("the cube").kind == "chosen"  # the worker runs (the session started it)
    spec = importlib.util.spec_from_file_location("eyes_scene_hand", Path(__file__).resolve().parents[1] / "scripts" / "eyes_scene.py")
    es = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(es)
    monkeypatch.setenv("ROPLAY_EYES_SERVER", sock)
    capsys.readouterr()
    assert es.main(["--local", "--out", str(tmp / "hand"), "the red can"]) == 0
    out = capsys.readouterr().out
    assert "scene: " in out and "answered by the warm eyes worker" in out
    assert json.loads((tmp / "more_last.json").read_text()) == [f"--out={tmp / 'hand'}"]
    assert len(list(tmp.glob("loaded_*"))) == 1
    a = es.parser().parse_args(["--local", "--vlm", "none", "the can"])
    assert es.via_worker(a) is None  # other engines than the worker's: here


def test_eyes_worker_loads_once_and_answers_like_a_one_shot(eyes):
    mk, sock, tmp = eyes
    e = mk(timeout_s=20)
    assert e.check() is None  # the session's eyes check starts the worker (it loads while the session gets Ready)
    a = e.look("the white cube")
    b = e.look("the red can")
    assert a.kind == b.kind == "chosen" and a.chosen == "obj_1" and a.scene != b.scene
    assert e.served == 2 and len(list(tmp.glob("loaded_*"))) == 1  # SAM 3 loaded once for both looks
    pid = e.worker_pid()
    e2 = mk(timeout_s=20)  # the next session's eyes: the same warm worker
    assert e2.look("the cube").kind == "chosen" and e2.worker_pid() == pid and len(list(tmp.glob("loaded_*"))) == 1


def test_eyes_worker_crash_falls_back_to_a_one_shot_look(eyes):
    mk, sock, tmp = eyes
    e = mk(timeout_s=20)
    r = e.look("crash it")  # the worker dies mid-look: this look runs one-shot instead
    assert r.kind == "chosen" and "one-shot" in r.tail and e.server == sock
    assert e.look("again").kind == "chosen" and e.served == 1  # once: the next look starts a new worker (12-11)
    r = e.look("crash it")  # it dies again: one-shot for the rest of this session
    assert r.kind == "chosen" and "one-shot" in r.tail and e.server is None
    assert e.look("again").kind == "chosen" and e.served == 1
    e2 = mk(timeout_s=20)  # the next session tries a worker again
    assert e2.look("cube").kind == "chosen" and e2.served == 1


def test_eyes_worker_cancel_and_timeout_kill_it(eyes):
    mk, sock, tmp = eyes
    e = mk(timeout_s=20)
    assert e.look("warm up").kind == "chosen"
    pid = e.worker_pid()
    seen = []
    t = threading.Thread(target=lambda: seen.append(e.look("slow one")))
    t.start()
    time.sleep(0.5)
    e.cancel()  # STOP / the session ends: the look in the worker goes with the worker
    t.join(10)
    assert seen[0].kind == "error" and "cancelled" in seen[0].why
    for _ in range(100):
        if e.worker_pid() is None:
            break
        time.sleep(0.05)
    assert e.worker_pid() is None
    with pytest.raises(OSError):
        os.kill(pid, 0)
    e2 = mk(timeout_s=1.5)
    r = e2.look("slow again")  # the timeout kills the worker too
    assert r.kind == "error" and "took over" in r.why
    time.sleep(0.3)
    assert e2.worker_pid() is None


def test_eyes_worker_idles_out(eyes, monkeypatch):
    mk, sock, tmp = eyes
    monkeypatch.setenv("IDLE", "0.5")
    e = mk(timeout_s=20)
    assert e.look("cube").kind == "chosen"
    for _ in range(100):
        if e.worker_pid() is None:
            break
        time.sleep(0.05)
    assert e.worker_pid() is None and not os.path.exists(sock)


def test_local_eyes_use_the_worker_unless_off(monkeypatch, tmp_path):
    from roplay.runtime.g2 import eyes_look

    monkeypatch.setenv("ROPLAY_DATA", str(tmp_path))
    monkeypatch.setattr(eyes_look, "EYES_SERVER", "")
    assert eyes_look.make_eyes("local").server == str(tmp_path / "eyes" / "worker.sock")
    monkeypatch.setattr(eyes_look, "EYES_SERVER", "off")
    assert eyes_look.make_eyes("local").server is None
    assert eyes_look.make_eyes("cmd:python x.py").server is None  # stand-ins: one-shot as before
