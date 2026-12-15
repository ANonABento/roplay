"""Console server: origin check, gate commands, history (needs aiohttp, as on the Thor)."""

import asyncio
import json
import os
import time

import pytest

from roplay.runtime.g2.console import voicelog

T = "2026-11-30 06:58:"

aiohttp = pytest.importorskip("aiohttp")


def test_origin_check():
    from roplay.runtime.g2.console.server import origin_ok

    assert origin_ok(None, "127.0.0.1:8765")  # curl / a script on the laptop
    assert origin_ok("http://127.0.0.1:8765", "127.0.0.1:8765")
    assert origin_ok("http://localhost:9000", "localhost:9000")  # tunnel on another local port
    assert not origin_ok("http://evil.example", "127.0.0.1:8765")  # a website reaching the tunnel
    assert not origin_ok("http://evil.example:8765", "evil.example:8765")  # DNS rebinding


class _WS:
    def __init__(self):
        self.sent = []

    async def send_str(self, s):
        self.sent.append(json.loads(s))


@pytest.fixture
def console(tmp_path, monkeypatch):
    from roplay.runtime.g2 import motion_gate
    from roplay.runtime.g2.console.server import Console

    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path))
    motion_gate.release_motion()  # (an earlier test in this process may still hold it: RESET would see it held)
    c = Console(str(tmp_path / "none.log"), "http://127.0.0.1:9", data=str(tmp_path))
    # Start session's own steps: the LLM answers, RESET reaches the start pose (tests override them)
    monkeypatch.setattr(c, "llm_check", lambda url: None)
    monkeypatch.setattr(c, "home", lambda what: (True, "at the start pose"))
    monkeypatch.setattr(c, "home_line_check", lambda: (True, "clear (test)"))  # RESET's way-home check (own tests)
    ws = _WS()
    c.clients.add(ws)
    return c, ws, motion_gate, lambda m: asyncio.run(c.command(ws, m))


def refused(ws, cmd):
    return any(f"{cmd.upper()} refused" in m.get("line", {}).get("msg", "") for m in ws.sent)


def test_start_pause_resume_reset(console, monkeypatch):
    c, ws, gate, run = console
    at_pose, calls = [False], []

    def home(what):
        calls.append(what)
        if what == "go":
            assert gate.state() is None  # moves under an open gate, like any task
            at_pose[0] = True
            return True, "at the start pose"
        return at_pose[0], "at the start pose" if at_pose[0] else "idx61_arm_r_joint1 is 400 mrad off: RESET"

    monkeypatch.setattr(c, "home", home)
    c.boot_gate()
    assert gate.state()[0] == "start"  # comes up waiting for START
    run({"cmd": "pause"})
    run({"cmd": "resume"})
    assert refused(ws, "pause") and refused(ws, "resume") and gate.state()[0] == "start"
    run({"cmd": "start"})  # arms not at the start pose
    assert calls == ["check"] and refused(ws, "start") and gate.state()[0] == "start"
    run({"cmd": "reset"})  # drives there, lands in START: doesn't start by itself
    assert calls[-1] == "go" and gate.state()[0] == "start"
    run({"cmd": "start"})
    assert gate.state() is None
    run({"cmd": "start"})
    run({"cmd": "reset"})  # running: PAUSE first
    assert gate.state() is None and calls.count("go") == 1
    run({"cmd": "pause"})
    assert gate.state() == ("pause", "console PAUSE")
    run({"cmd": "resume"})
    assert gate.state() is None
    run({"cmd": "pause"})
    run({"cmd": "reset"})  # paused: cancels the task (none running here), drives home, START
    assert gate.state()[0] == "start" and calls.count("go") == 2
    gate.stop("session ended")
    run({"cmd": "pause"})  # a stop outranks a pause
    run({"cmd": "resume"})  # the stopped task ended: no RESUME
    run({"cmd": "start"})
    assert gate.state() == ("stop", "session ended")
    run({"cmd": "reset"})
    assert gate.state()[0] == "start"
    run({"cmd": "hb", "ts": 5})
    assert ws.sent[-1] == {"t": "pong", "ts": 5}
    run({"cmd": "start"})
    monkeypatch.setattr(gate, "HB_TIMEOUT_S", 0.0)
    assert gate.state()[0] == "stop"  # the page went quiet: latched


def test_reset_that_fails_or_is_stopped_stays_stopped(console, monkeypatch):
    c, ws, gate, run = console
    gate.stop("x")
    monkeypatch.setattr(c, "home", lambda what: (False, "no start pose 'default' saved"))
    run({"cmd": "reset"})
    assert gate.state() == ("stop", "RESET failed: no start pose 'default' saved")

    def stopped_on_the_way(what):
        gate.stop("console STOP")
        return False, "stopped on the way"

    monkeypatch.setattr(c, "home", stopped_on_the_way)
    run({"cmd": "reset"})
    assert gate.state() == ("stop", "console STOP")  # the operator's stop, not overwritten


def test_reset_while_paused_waits_for_the_task_to_end(console, monkeypatch):
    c, ws, gate, run = console
    monkeypatch.setattr(c, "home", lambda what: (_ for _ in ()).throw(AssertionError("moved")))
    run({"cmd": "pause"})
    monkeypatch.setattr(gate, "activity", lambda: "arm_response.py")  # a script that never ends
    run({"cmd": "reset"})
    assert gate.state()[0] == "stop"  # left STOPPED, nothing driven under a running script
    assert any("still running" in m.get("line", {}).get("msg", "") for m in ws.sent)


def test_reset_never_opens_the_gate_while_another_process_holds_the_robot(console, monkeypatch):
    """A task paused between two moves (a pick that is rehearsing, a live session's idle arm) reports no
    activity but still holds the one-mover lock, and hasn't looked at the gate since the pause. RESET used to
    stop, find no activity and open the gate for home.py at once: the STOP was gone before that task read
    it, so IT carried on under the open gate while home.py was refused the robot. (from g2-review-fixes)"""
    c, ws, gate, run = console
    opened = []
    monkeypatch.setattr(c, "home", lambda what: (_ for _ in ()).throw(AssertionError("moved")))
    monkeypatch.setattr(gate, "rearm", lambda: opened.append(1))
    monkeypatch.setattr(gate, "owner", lambda: "RealG2 loop pid 4242")
    monkeypatch.setattr(time, "time", lambda t=iter(range(0, 10000, 2)): float(next(t)))  # (the 3 s wait, at once)
    gate.pause("console PAUSE")
    run({"cmd": "reset"})
    assert not opened and gate.state()[0] == "stop"  # the paused task was cancelled; nothing opened, nothing driven
    assert any("RealG2 loop pid 4242 still holds the robot" in m.get("line", {}).get("msg", "") for m in ws.sent)
    gate.start("ready")
    run({"cmd": "reset"})  # from START the same: nothing changes
    assert not opened and gate.state()[0] == "start"
    run({"cmd": "drive", "dx": 0.1})  # ... and a base move isn't sent under a live session's arm either
    assert refused(ws, "drive") and not opened and gate.state()[0] == "start"


def test_a_reset_or_drive_helper_that_blows_up_never_leaves_the_gate_open(console, monkeypatch):
    c, ws, gate, run = console

    def boom(*a):
        assert gate.state() is None  # (the gate is open for the move at this point)
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "home.py printed bytes")

    gate.start("ready")
    monkeypatch.setattr(c, "home", boom)
    with pytest.raises(UnicodeDecodeError):
        run({"cmd": "reset"})
    assert gate.state()[0] == "stop" and "RESET failed" in gate.state()[1] and c.homing is None
    gate.start("ready")
    monkeypatch.setattr(c, "run_drive", boom)
    with pytest.raises(UnicodeDecodeError):
        run({"cmd": "drive", "dx": 0.1})
    assert gate.state()[0] == "stop" and "DRIVE failed" in gate.state()[1] and c.homing is None
    # the helpers themselves answer instead of raising: output that isn't UTF-8, a command that isn't there
    c.home_cmd = "printf 'caf\\351\\n'; echo RESULT '{\"ok\": false, \"why\": \"off\"}'; exit 1; echo"
    assert c.run_home("check", "default") == (False, "off")
    c.drive_cmd = "printf '\\377\\n'; exit 3; echo"
    run_drive = type(c).run_drive.__get__(c)  # (the real one: c.run_drive is the one that blows up)
    assert run_drive(["move", "0.1", "0", "0"])["fatal"]
    monkeypatch.setattr("roplay.runtime.g2.console.server.subprocess.run",
                        lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("bash")))
    assert c.run_home("go", "default")[0] is False and run_drive(["move"])["fatal"] and c.live_sh("stop")[0] == 1


def test_end_session_stops_motion_even_when_the_session_is_busy(console, monkeypatch):
    """END SESSION's stop came after the `busy` refusal: the one button that must always stop motion did
    nothing while something else was under way. And `busy` clears even when the ending blows up."""
    c, ws, gate, run = console
    gate.rearm()
    c.busy = "ending"
    run({"cmd": "end"})
    assert gate.state() == ("stop", "session ended") and refused(ws, "end")
    c.busy = None
    gate.rearm()

    def hung(*a):
        raise RuntimeError("save failed")

    monkeypatch.setattr(c, "save_session", hung)
    with pytest.raises(RuntimeError):
        run({"cmd": "end"})
    assert gate.state() == ("stop", "session ended") and c.busy is None and c.session is None


def test_a_message_that_is_no_command_does_not_end_the_pages_connection(console):
    """The page's socket carries the heartbeat (the dead-man). JSON that isn't an object, or whose cmd isn't a
    string, raised out of the read loop and closed it."""
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    c, ws, gate, run = console

    async def go():
        app = web.Application()
        app.router.add_get("/ws", c.ws)
        async with TestClient(TestServer(app)) as client:
            sock = await client.ws_connect("/ws")
            for junk in ("[1, 2]", "7", "null", '{"cmd": ["hb"]}', '{"cmd": {"a": 1}}', "not json"):
                await sock.send_str(junk)
            await sock.send_str(json.dumps({"cmd": "hb", "ts": 5}))
            for _ in range(50):
                m = json.loads((await asyncio.wait_for(sock.receive(), 5)).data)
                if m.get("t") == "pong":
                    return m
            return None

    assert asyncio.run(go()) == {"t": "pong", "ts": 5}


def test_the_page_keeps_its_heartbeat_while_a_look_now_runs(console, monkeypatch):
    """LOOK NOW runs a whole eyes look (8-40 s). It was awaited in the page's read loop: that page's heartbeats
    (and STOP) sat unread until it ended. Now it runs beside the loop, as the other slow commands do."""
    import threading

    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    c, ws, gate, run = console
    done = threading.Event()

    def look(phrase):
        done.wait(5)
        return {"kind": "none", "phrase": phrase, "secs": 1.0}

    monkeypatch.setattr(c, "run_look", look)
    monkeypatch.setattr(c.health, "procs", lambda: {"voice": False})

    async def go():
        app = web.Application()
        app.router.add_get("/ws", c.ws)
        async with TestClient(TestServer(app)) as client:
            sock = await client.ws_connect("/ws")
            await sock.send_str(json.dumps({"cmd": "look_now"}))
            await sock.send_str(json.dumps({"cmd": "hb", "ts": 7}))
            try:
                for _ in range(50):
                    m = json.loads((await asyncio.wait_for(sock.receive(), 2)).data)
                    if m.get("t") == "pong":
                        return m, c.looking_now
                return None, None
            finally:
                done.set()

    pong, looking = asyncio.run(go())
    assert pong == {"t": "pong", "ts": 7} and looking == "the items"  # answered while the look still ran


def test_file_tail_reads_only_the_end(tmp_path):
    """llm_job_tick kept 300 chars of llm_job.log by reading all of it (an Edge-LLM build log: MBs) on the loop."""
    from roplay.runtime.g2.console.server import file_tail

    p = tmp_path / "llm_job.log"
    p.write_text("x" * 5_000_000 + "\nbuilt engine é ok\n")
    assert file_tail(str(p), 300).endswith("built engine é ok\n") and len(file_tail(str(p), 300)) == 300
    assert file_tail(str(tmp_path / "none.log"), 300) == ""
    (tmp_path / "short.log").write_text("done")
    assert file_tail(str(tmp_path / "short.log"), 300) == "done"


def test_health_procs_scans_proc_fully_only_every_10_s_or_when_a_service_dies(monkeypatch):
    """12-11: with any service off (edge / llm: the usual case) every 1 s health poll re-read every process's
    cmdline. Now an absent service is looked for among new processes only; a full scan every 10 s or on a death."""
    from roplay.runtime.g2.console.server import Health

    h = Health("http://127.0.0.1:1")
    procs = {"10": b"python -m roplay.runtime.g2.voice.run loop", "11": b"python tts_sidecar.py", "12": b"bash"}
    full, read = [], []
    monkeypatch.setattr(Health, "_cmdlines", staticmethod(lambda: full.append(1) or iter(list(procs.items()))))
    monkeypatch.setattr(Health, "_pids", staticmethod(lambda: set(procs)))
    monkeypatch.setattr(Health, "_cmdline", staticmethod(lambda pid: read.append(pid) or procs.get(pid)))
    monkeypatch.setattr(Health, "_alive", staticmethod(lambda pid: pid in procs))
    assert h.procs() == {"voice": True, "tts": True, "llm": False, "edge": False} and len(full) == 1
    for _ in range(5):
        assert h.procs()["llm"] is False
    assert len(full) == 1 and read == []  # nothing new: no cmdline read
    procs["20"] = b"llama-server --port 18080 -m /m/qwen.gguf"
    assert h.procs()["llm"] is True and read == ["20"] and len(full) == 1  # a new process: its cmdline alone
    del procs["10"]  # the voice loop ended: a full scan
    assert h.procs()["voice"] is False and len(full) == 2
    h.scan_t -= 11
    h.procs()
    assert len(full) == 3


def test_boot_keeps_a_stop(console):
    c, ws, gate, run = console
    gate.stop("heartbeat lost")
    c.boot_gate()
    assert gate.state() == ("stop", "heartbeat lost")


def test_home_runs_the_command(console, tmp_path):
    c, ws, gate, run = console
    c.home_cmd = "echo noise; echo RESULT '{\"ok\": true, \"why\": \"at\"}'; echo"
    home = lambda what: type(c).home(c, what)  # noqa: E731  (the fixture stubs c.home)
    assert home("check") == (True, "at")
    c.home_cmd = "echo RESULT '{\"ok\": false, \"why\": \"off\"}'; exit 1; echo"
    assert home("check") == (False, "off")
    c.home_cmd = "echo boom >&2; exit 3; echo"
    ok, why = home("go")
    assert not ok and "rc 3" in why and "boom" in why
    # a check reads the joints: 30 s, not the move's 300 (a hung check held `homing` for 5 min)
    import roplay.runtime.g2.console.server as srv

    seen = []
    c.run_home = lambda what, pose, timeout: seen.append((what, timeout)) or (True, "")
    type(c).home(c, "check"), type(c).home(c, "go")
    assert seen == [("check", srv.HOME_CHECK_TIMEOUT_S), ("go", srv.HOME_GO_TIMEOUT_S)] and srv.HOME_CHECK_TIMEOUT_S == 30.0


def test_session_go_live_and_end(console, monkeypatch):
    c, ws, gate, run = console
    calls = []
    monkeypatch.setattr(c, "live_sh", lambda *a: calls.append(a) or (0, "ok"))
    c.personas = [{"id": "rookie"}]
    run({"cmd": "golive", "persona": "rookie; rm -rf /", "scenario": "fast_food"})
    assert refused(ws, "golive") and not calls
    run({"cmd": "golive", "persona": "rookie", "scenario": "fast_food"})
    assert calls[-1][:4] == ("start", "loop", "--persona", "rookie") and "--role" not in calls[-1]
    assert calls[-1][calls[-1].index("--scenario") + 1] == "fast_food"
    assert (__import__("pathlib").Path(c.data) / "tts_size").read_text().strip() == "1.7b"  # the default
    assert c.session_msg()["tts"] == "1.7b"
    assert c.session_msg()["live"] and c.session_msg()["persona"] == "rookie"
    assert c.session_msg()["ready"] is False  # running, still loading its speech models
    asyncio.run(c.ingest(voicelog.parse(T + "30,000 [voice] ready   listening, 31.2 s after start")))
    assert c.session_msg()["ready"] is True and ws.sent[-1]["t"] == "session"
    run({"cmd": "golive", "persona": "rookie", "scenario": "fast_food"})
    assert refused(ws, "golive") and len(calls) == 1  # already live
    c.keep(voicelog.parse(T + "01,000 [voice] stt   9 ms backend='n' text='Hi'"))
    c.session["since"] = 0
    run({"cmd": "end"})
    assert calls[-1] == ("stop",) and not c.session_msg()["live"]
    assert gate.state() == ("stop", "session ended")  # latched: nothing moves until RESET
    saved = list((c.data and __import__("pathlib").Path(c.data) / "sessions").iterdir())
    assert len(saved) == 1 and "text='Hi'" in saved[0].read_text()
    run({"cmd": "golive", "persona": "rookie", "scenario": "fast_food", "tts": "70b"})
    assert refused(ws, "golive") and len(calls) == 2  # start, stop: an unknown model starts nothing
    run({"cmd": "golive", "persona": "rookie", "scenario": "fast_food", "tts": "0.6b"})
    assert (__import__("pathlib").Path(c.data) / "tts_size").read_text().strip() == "0.6b"
    assert c.session_msg()["tts"] == "0.6b" and c.tts_size() == "0.6b"


def test_history_keeps_persona_past_the_window(tmp_path):
    from roplay.runtime.g2.console.server import Console

    c = Console(str(tmp_path / "x.log"), "http://127.0.0.1:9", history=3)
    c.keep(voicelog.parse(T + "00,000 [voice] brain   role=fast_food_counter persona=rookie"))
    for i in range(5):
        c.keep(voicelog.parse(T + f"0{i},000 [board] [voice] speech  turn {i} started"))
    h = c.history()
    assert h[0]["ev"]["k"] == "persona" and len(h) == 4


def test_adopted_session_learns_its_persona(console):
    c, ws, gate, run = console
    c.session = {"persona": None, "scenario": None, "since": 5.0}  # adopted before the log was read
    c.keep(voicelog.parse(T + "00,000 [voice] brain   role=fast_food_counter persona=rookie"))  # an old loop
    assert c.session["persona"] == "rookie" and c.session["scenario"] == "fast_food"
    c.session = {"persona": None, "scenario": None, "since": 5.0}
    c.keep(voicelog.parse(T + "00,000 [voice] brain   tools role=cleanup persona=hothead scenario=cleanup decider=x"))
    assert c.session["persona"] == "hothead" and c.session["scenario"] == "cleanup"


def _now_line(msg):
    """A voice log line stamped now (the console only takes start-up lines from the loop it started)."""
    return voicelog.parse(time.strftime("%Y-%m-%d %H:%M:%S") + ",500 " + msg)


def _flow_rig(console, monkeypatch):
    c, ws, gate, run = console
    calls, voice = [], [False]
    monkeypatch.setattr(c, "live_sh", lambda *a: calls.append(a) or voice.__setitem__(0, a[0] == "start") or (0, "started pid 1"))
    monkeypatch.setattr(c.health, "poll", lambda watched=True: {"procs": {"voice": voice[0], "tts": True, "llm": True}})
    monkeypatch.setattr(c.health, "procs", lambda: {"voice": voice[0]})
    c.personas = [{"id": "rookie"}, {"id": "burnout"}]
    tick = lambda: asyncio.run(c.health_tick())  # noqa: E731
    feed = lambda msg: asyncio.run(c.ingest(_now_line(msg)))  # noqa: E731
    return c, ws, gate, run, calls, voice, tick, feed


def test_one_path_start_ready_go_live_end(console, monkeypatch, tmp_path):
    """The one path: Start session -> Starting (each step ticked) -> Ready (voice muted, gate at START)
    -> Go (START + unmute) -> Live -> END SESSION. START can't run ahead of the voice, and the voice
    can't listen before the arms were RESET."""
    from roplay.runtime.g2.console.server import hold_path

    c, ws, gate, run, calls, voice, tick, feed = _flow_rig(console, monkeypatch)
    homes = []
    monkeypatch.setattr(c, "home", lambda what: homes.append((what, gate.state())) or (True, "at the start pose"))
    sess = c.session_msg
    c.boot_gate()
    assert sess()["state"] == "off" and not sess()["live"]
    run({"cmd": "golive", "persona": "rookie", "scenario": "cleanup", "arm": "real"})
    s = sess()
    assert s["state"] == "starting" and s["busy"] == "starting"
    assert [x["id"] for x in s["steps"]] == ["llm", "reset", "voice", "arm", "eyes", "models"]
    assert [x["state"] for x in s["steps"]] == ["ok", "ok", "ok", "running", "pending", "pending"]
    assert s["steps"][3]["label"] == "Robot connection (GDK)" and "18090" in s["steps"][0]["label"]
    # RESET ran before the voice process started (it opens the robot at the start pose), and left START
    assert homes == [("go", None)] and gate.state()[0] == "start"
    a = list(calls[-1])
    assert a[0] == "start" and a[a.index("--hold-file") + 1] == hold_path() and os.path.exists(hold_path())
    run({"cmd": "start"})  # START can't run ahead of the voice
    run({"cmd": "go"})
    run({"cmd": "reset"})
    assert refused(ws, "start") and refused(ws, "go") and refused(ws, "reset") and gate.state()[0] == "start"
    feed("[voice] step    arm ok: real arm up (GDK connected)")
    feed("[voice] step    eyes ok: EyesProcess")
    tick()
    assert [x["state"] for x in sess()["steps"]][3:] == ["ok", "ok", "pending"]
    feed("[voice] step    models ok: stt nemotron + whisper, tts qwen3fast, brain tools")
    feed("[voice] system  MUTED (waiting for Go on the console): listening, not answering")
    feed("[voice] ready   listening, 31.2 s after start")
    s = sess()
    assert s["state"] == "ready" and s["busy"] is None and s["live"] and s["ready"] and s["voice"] == "muted"
    assert os.path.exists(hold_path()) and gate.state()[0] == "start"  # still muted, gate closed
    tick()
    assert sess()["state"] == "ready"
    run({"cmd": "go"})  # Go: START's pose check, the gate opens, the voice unmutes (and greets)
    assert homes[-1][0] == "check" and gate.state() is None and not os.path.exists(hold_path())
    assert sess()["state"] == "live"
    run({"cmd": "pause"})  # PAUSE / RESUME as before
    assert gate.state() == ("pause", "console PAUSE") and sess()["state"] == "live"
    run({"cmd": "resume"})
    assert gate.state() is None
    run({"cmd": "end"})
    assert gate.state() == ("stop", "session ended") and calls[-1] == ("end",)  # it parks warm (voice/warm.py)
    s = sess()
    assert s["state"] == "ended" and not s["live"] and not os.path.exists(hold_path())
    run({"cmd": "reset"})
    run({"cmd": "golive", "persona": "burnout", "scenario": "fast_food"})  # Start again: talk only, no arm steps
    assert [x["id"] for x in sess()["steps"]] == ["llm", "reset", "voice", "models"]


def test_a_failing_step_is_an_error_naming_it_and_nothing_half_started(console, monkeypatch, tmp_path):
    from roplay.runtime.g2.console.server import hold_path

    c, ws, gate, run, calls, voice, tick, feed = _flow_rig(console, monkeypatch)
    sess = c.session_msg
    c.boot_gate()
    go = {"cmd": "golive", "persona": "rookie", "scenario": "cleanup", "arm": "real"}

    # the brain's LLM down: nothing moves, nothing starts
    monkeypatch.setattr(c, "llm_check", lambda url: f"{url} not answering (URLError)")
    run(go)
    s = sess()
    assert s["state"] == "error" and s["error"]["step"] == "llm" and "not answering" in s["error"]["why"]
    assert not calls and not os.path.exists(hold_path()) and not s["live"] and s["busy"] is None
    assert any("failed at 'Brain LLM reachable" in m.get("line", {}).get("msg", "") for m in ws.sent)
    monkeypatch.setattr(c, "llm_check", lambda url: None)

    # RESET can't reach the start pose: Error at RESET, the gate STOPPED, no voice process
    monkeypatch.setattr(c, "home", lambda what: (False, "no start pose 'default' saved"))
    run(go)
    s = sess()
    assert s["error"]["step"] == "reset" and "no start pose" in s["error"]["why"] and not calls
    assert gate.state()[0] == "stop"
    monkeypatch.setattr(c, "home", lambda what: (True, "at the start pose"))
    run({"cmd": "reset"})

    # the robot connection fails in the voice process: Error names it; the voice process is stopped
    run(go)
    assert calls[-1][0] == "start" and sess()["state"] == "starting"
    feed("[voice] step    arm fail: RuntimeError: GDK is not initialized")
    s = sess()
    assert s["state"] == "error" and s["error"]["label"] == "Robot connection (GDK)"
    assert "GDK is not initialized" in s["error"]["why"] and calls[-1] == ("stop",)
    assert "Robot connection (GDK): RuntimeError: GDK is not initialized" == s["ended"]["why"]
    assert not os.path.exists(hold_path()) and not s["live"] and gate.state()[0] == "start"

    # the voice process dies while loading: its crash line, at the step it was on
    run(go)
    feed("[voice] step    arm ok: real arm up (GDK connected)")
    (tmp_path / "none.out").write_text("Traceback (most recent call last):\n  File \"x\", line 1\n    y\n"
                                       "OSError: no eyes venv\n")
    voice[0] = False
    c.spawned -= 10
    tick()
    s = sess()
    assert s["state"] == "error" and s["error"]["step"] == "eyes" and s["error"]["why"] == "OSError: no eyes venv"

    # no ready in time: Error, torn down
    (tmp_path / "none.out").write_text("")
    run(go)
    from roplay.runtime.g2.console import server

    c.spawned -= server.START_TIMEOUT_S + 1
    tick()
    s = sess()
    assert s["state"] == "error" and s["error"]["step"] == "arm" and "no 'ready'" in s["error"]["why"]
    assert calls[-1] == ("stop",) and not voice[0]


def test_stop_while_starting_ends_the_start(console, monkeypatch, tmp_path):
    from roplay.runtime.g2.console.server import hold_path

    c, ws, gate, run, calls, voice, tick, feed = _flow_rig(console, monkeypatch)
    c.boot_gate()
    run({"cmd": "golive", "persona": "rookie", "scenario": "fast_food"})
    run({"cmd": "stop"})
    s = c.session_msg()
    assert s["state"] == "ended" and "stopped while starting (STOP)" in s["ended"]["why"] and calls[-1] == ("stop",)
    assert gate.state() == ("stop", "console STOP") and not os.path.exists(hold_path())

    # STOP during RESET (before the voice process): RESET sees it, nothing more starts
    run({"cmd": "reset"})
    n = len(calls)

    def home(what):
        c.flow.aborted = "STOP"  # the STOP command lands while home.py runs ...
        gate.stop("console STOP")  # ... and home.py stops on it
        return False, "stopped on the way"

    monkeypatch.setattr(c, "home", home)
    run({"cmd": "golive", "persona": "rookie", "scenario": "fast_food"})
    s = c.session_msg()
    assert s["state"] == "ended" and len(calls) == n and gate.state() == ("stop", "console STOP")


def test_the_voice_loop_ending_says_why(console, monkeypatch, tmp_path):
    """Live, the voice process exits: the session ends with the voice's own last words (its 'session
    over' line or its last error), not 'voice loop gone: session over'."""
    c, ws, gate, run, calls, voice, tick, feed = _flow_rig(console, monkeypatch)
    c.boot_gate()
    run({"cmd": "golive", "persona": "rookie", "scenario": "fast_food"})
    feed("[voice] ready   listening, 31.2 s after start")
    run({"cmd": "go"})
    assert c.session_msg()["state"] == "live"
    feed("[voice] arm     not started: the motion gate is closed")
    feed("[voice] system  session over (the loop returned)")
    voice[0] = False
    tick()
    s = c.session_msg()
    assert s["state"] == "ended" and "session over (the loop returned)" in s["ended"]["why"]
    assert "voice loop gone" not in s["ended"]["why"]


def test_crash_reason_only_for_this_session(console, tmp_path):
    c, ws, gate, run = console
    out = tmp_path / "none.out"
    assert c.crash_reason(0) is None  # no file
    out.write_text("all fine\n")
    assert c.crash_reason(0) is None
    out.write_text("Traceback (most recent call last):\n  File \"x\", line 1\n    y\nRuntimeError: boom\nlater noise\n")
    assert c.crash_reason(0) == "RuntimeError: boom"
    import os
    os.utime(out, (1000, 1000))
    assert c.crash_reason(time.time()) is None  # from an older run


def test_setup_settings_persist_and_reach_go_live(console, monkeypatch, tmp_path):
    """Setup: start pose / brain / volume are checked, saved to console.json and used by Go live."""
    from roplay.runtime.g2.console.server import Console

    c, ws, gate, run = console
    (tmp_path / "poses.json").write_text(json.dumps({"default": {"joints": {"a": 0.1}}, "counter": {"joints": {"a": 0.5}}}))
    run({"cmd": "set", "key": "start_pose", "value": "nowhere"})
    assert refused(ws, "set") and c.start_pose == "default"
    run({"cmd": "set", "key": "start_pose", "value": "counter"})
    assert c.start_pose == "counter" and c.start_pose_joints() == {"a": 0.5}
    run({"cmd": "set", "key": "volume", "value": 130})
    run({"cmd": "set", "key": "brain", "value": "gpt"})
    assert c.settings["volume"] == 50 and c.settings["brain"] == "local"
    run({"cmd": "set", "key": "volume", "value": 70})
    run({"cmd": "set", "key": "brain", "value": "edge"})
    assert ws.sent[-1]["t"] == "setup" and {k: ws.sent[-1]["settings"][k] for k in ("start_pose", "brain", "volume")} == {"start_pose": "counter", "brain": "edge", "volume": 70}
    calls = []
    monkeypatch.setattr(c, "live_sh", lambda *a: calls.append(a) or (0, "ok"))
    c.personas = [{"id": "rookie"}]
    run({"cmd": "golive", "persona": "rookie", "role": "fast_food_counter"})  # an old console: the role's scenario
    a = list(calls[-1])
    # fast_food runs the tool brain: Gemma on Edge-LLM as its decider
    assert a[a.index("--brain") + 1] == "tools" and a[a.index("--decider-url") + 1] == "http://127.0.0.1:18090/v1/chat/completions"
    assert a[a.index("--volume") + 1] == "70" and a.count("--brain") == 1 and "--front" in a
    assert a[a.index("--scenario") + 1] == "fast_food" and a[a.index("--greet") + 1] == "auto"
    # a restarted console comes back with them
    c2 = Console(str(tmp_path / "none.log"), "http://127.0.0.1:9", data=str(tmp_path))
    assert (c2.start_pose, c2.settings["brain"], c2.settings["volume"]) == ("counter", "edge", 70)
    assert c2.health.llm == "http://127.0.0.1:18090"
    c2.settings["brain"] = "echo"
    a = c2.go_args()
    assert a[a.index("--brain") + 1] == "echo" and "--llm-url" not in a


def test_setup_poses(console, tmp_path):
    c, ws, gate, run = console
    (tmp_path / "poses.json").write_text(json.dumps({"default": {"joints": {"a": 0.1}}, "old": {"joints": {"a": 0.2}}}))
    run({"cmd": "pose_delete", "name": "default"})
    assert refused(ws, "pose_delete")  # the start pose
    run({"cmd": "pose_delete", "name": "old"})
    assert set(c.poses()) == {"default"}
    seen = []
    c.home_cmd = f"echo \"$@\" > {tmp_path}/args; echo RESULT '{{\"ok\": true, \"why\": \"saved\"}}'; echo"
    run({"cmd": "pose_save", "name": "Bad Name"})
    assert refused(ws, "pose_save")
    run({"cmd": "pose_save", "name": "counter"})
    assert (tmp_path / "args").read_text().split() == ["save", "counter"] and c.homing is None
    assert any("pose 'counter': saved" in m.get("line", {}).get("msg", "") for m in ws.sent)


def test_setup_words(console, tmp_path):
    c, ws, gate, run = console
    run({"cmd": "words", "scenario": "fast_food", "add": ["Frosty"], "remove": ["burger"]})
    run({"cmd": "words", "scenario": "nope", "add": ["x"]})
    assert refused(ws, "words")
    rookie = next(p for p in c.personas if p["id"] == "rookie")
    w = [x.lower() for x in rookie["words_by_scenario"]["fast_food"]]
    assert "frosty" in w and "burger" not in w and "cheeseburger" in w
    assert set(rookie["words_by_scenario"]) == {"default", "fast_food", "cleanup", "ping_pong", "social"}
    assert any(m["t"] == "personas" for m in ws.sent)
    run({"cmd": "words", "role": "fast_food_counter", "add": ["burger"], "remove": ["Frosty"]})  # an old console: both undone
    assert json.loads((tmp_path / "words.json").read_text()) == {"fast_food": {"add": [], "remove": []}}


def test_stations(console, tmp_path):
    c, ws, gate, run = console
    run({"cmd": "station_save", "name": "counter"})
    assert refused(ws, "station_save")  # no pose: odometry off
    run({"cmd": "station_save", "name": "counter", "x": 1.234567, "y": -0.5, "yaw": 0.1})
    st = json.loads((tmp_path / "stations.json").read_text())["counter"]
    assert (st["x"], st["y"], st["yaw"]) == (1.2346, -0.5, 0.1) and "boot" in st
    assert ws.sent[-1]["t"] == "setup" and "counter" in ws.sent[-1]["stations"]
    run({"cmd": "station_save", "name": "x", "x": float("nan"), "y": 0, "yaw": 0})
    assert "x" not in c.stations()
    run({"cmd": "station_delete", "name": "counter"})
    assert c.stations() == {}


def test_drive_only_from_start_and_closes_after(console, tmp_path):
    c, ws, gate, run = console
    args = tmp_path / "args"
    c.drive_cmd = f"echo \"$@\" > {args}; echo RESULT '{{\"ok\": true, \"why\": \"moved +10 cm\", \"moved\": [0.1, 0, 0]}}'; echo"
    gate.stop("session ended")
    run({"cmd": "drive", "dx": 0.1})
    assert refused(ws, "drive") and not args.exists()  # STOPPED: RESET first
    gate.start("ready")
    run({"cmd": "drive", "dx": 0.8})
    assert refused(ws, "drive") and not args.exists()  # over a step
    run({"cmd": "drive", "dx": 0.1, "dyaw": 0})
    assert args.read_text().split() == ["move", "0.1000", "0.0000", "0.00"]
    assert gate.state()[0] == "start" and c.homing is None  # closed again after the move
    assert any(m["t"] == "drive" and m["ok"] for m in ws.sent)
    # the move dies in a way we don't understand: STOPPED, latched
    c.drive_cmd = "echo boom; exit 3; echo"
    run({"cmd": "drive", "dx": 0.1})
    assert gate.state()[0] == "stop"
    # blocked by the base's own check: back to START (nothing of ours moved wrongly)
    gate.start("ready")
    c.drive_cmd = "echo RESULT '{\"ok\": false, \"blocked\": true, \"why\": \"base blocked\"}'; echo"
    run({"cmd": "drive", "dy": -0.05})
    assert gate.state()[0] == "start"
    # a station: from the file, refused when saved before a restart
    (tmp_path / "stations.json").write_text(json.dumps({"bar": {"x": 1.0, "y": 0.5, "yaw": 0.5, "boot": "old"},
                                                        "now": {"x": 1.0, "y": 0.5, "yaw": 0.5, "boot": c.boot_id()}}))
    c.drive_cmd = f"echo \"$@\" > {args}; echo RESULT '{{\"ok\": true, \"why\": \"there\"}}'; echo"
    if c.boot_id():
        run({"cmd": "drive", "station": "bar"})
        assert refused(ws, "drive")
    run({"cmd": "drive", "station": "now"})
    a = args.read_text().split()
    assert a[:3] == ["to", "1.0", "0.5"] and abs(float(a[3]) - 28.6479) < 1e-3


def test_setup_personas_edit_copy_and_go_live(console, monkeypatch, tmp_path):
    """Persona edits and copies live in $ROPLAY_DATA and reach Go live as --voices / --persona-file."""
    c, ws, gate, run = console
    run({"cmd": "persona_copy", "from": "rookie", "id": "Bad Id"})
    assert refused(ws, "persona_copy")
    run({"cmd": "persona_copy", "from": "rookie", "id": "shy", "name": "Shy Rookie"})
    run({"cmd": "persona_edit", "id": "shy", "prompt": "You are shy."})
    p = next(x for x in c.personas if x["id"] == "shy")
    assert p["name"] == "Shy Rookie" and p["base"] == "rookie" and p["prompt"] == "You are shy."
    calls = []
    monkeypatch.setattr(c, "live_sh", lambda *a: calls.append(a) or (0, "ok"))
    run({"cmd": "golive", "persona": "shy", "scenario": "fast_food"})
    a = list(calls[-1])
    assert a[a.index("--voices") + 1] == str(tmp_path / "voices_live.yaml") and a[a.index("--endpoint") + 1] == "smart"
    import yaml
    live = yaml.safe_load(open(a[a.index("--persona-file") + 1]))
    assert live["persona_id"] == "shy" and live["character"]["prompt"] == "You are shy."
    assert yaml.safe_load(open(tmp_path / "voices_live.yaml"))["shy"]["qwen3"]["clone"] == "rookie"
    from roplay.persona import load_persona
    assert load_persona(a[a.index("--persona-file") + 1]).behaviour.on_change == "stash_and_confirm"  # the rookie's
    run({"cmd": "end"})
    run({"cmd": "persona_remove", "id": "shy"})
    assert "shy" not in {x["id"] for x in c.personas}
    run({"cmd": "persona_remove", "id": "rookie"})  # nothing edited: nothing to remove
    assert refused(ws, "persona_remove")


def test_setup_preview_and_llm(console, monkeypatch, tmp_path):
    """The voice preview runs only without a voice loop; LLM start/stop runs detached, one at a time."""
    import subprocess
    c, ws, gate, run = console
    c.say_cmd = lambda src, text, persona, voices, vol, prompt=None: ["bash", "-c", f"echo said {text} {vol}"]
    c.last_health = {"procs": {"voice": False}}
    run({"cmd": "say", "persona": "rookie", "text": "Hi!", "volume": 40})
    assert any(m.get("t") == "said" and m["ok"] for m in ws.sent) and c.busy is None
    c.last_health = {"procs": {"voice": True}}
    run({"cmd": "say", "persona": "rookie", "text": "Hi!"})
    assert refused(ws, "say")
    monkeypatch.setattr(c, "models", lambda: {"local": [{"id": "m", "path": "/m.gguf"}], "edge": []})
    started = []
    monkeypatch.setattr(subprocess, "Popen", lambda args, **k: started.append(args) or type("P", (), {"poll": lambda s: None})())
    run({"cmd": "llm", "brain": "edge", "action": "start"})
    assert refused(ws, "llm") and not started  # no Edge-LLM model here
    run({"cmd": "llm", "brain": "local", "action": "start"})
    assert started and started[0][-1] == "/m.gguf" and c.llm_job["model"] == "m"
    run({"cmd": "llm", "brain": "local", "action": "stop"})
    assert refused(ws, "llm") and len(started) == 1


def test_setup_persona_any_setting(console, tmp_path):
    """Every persona setting (roplay.persona.fields) can be edited, checked, and reset."""
    import yaml
    c, ws, gate, run = console
    run({"cmd": "persona_edit", "id": "hothead", "set": {"body.speed": 0.7, "voice.fillers": ["Ugh.", ""],
                                                         "behaviour.argues_back": False, "body.face.greet": "happy"}})
    p = next(x for x in c.personas if x["id"] == "hothead")
    s = p["settings"]
    assert s["body"]["speed"] == 0.7 and s["voice"]["fillers"] == ["Ugh."] and not s["behaviour"]["argues_back"]
    assert s["body"]["face"]["greet"] == "happy" and s["body"]["place_style"] == "firm"  # the rest unchanged
    assert set(p["edited"]) == {"body.speed", "voice.fillers", "behaviour.argues_back", "body.face.greet"}
    for bad in ({"body.speed": 9}, {"behaviour.on_change": "explode"}, {"nope.x": 1}, {"behaviour.argues_back": "yes"}):
        run({"cmd": "persona_edit", "id": "hothead", "set": bad})
        assert refused(ws, "persona_edit")
    assert next(x for x in c.personas if x["id"] == "hothead")["settings"]["body"]["speed"] == 0.7  # refused: kept
    run({"cmd": "persona_edit", "id": "hothead", "reset": ["body.speed", "voice.fillers", "behaviour.argues_back",
                                                           "body.face.greet"]})
    assert "hothead" not in json.loads((tmp_path / "persona_edits.json").read_text())
    assert next(x for x in c.personas if x["id"] == "hothead")["settings"]["body"]["speed"] == 1.1
    # an old edits file (name / prompt / voice) still reads
    (tmp_path / "persona_edits.json").write_text(json.dumps({"rookie": {"name": "Rook", "voice": "Bright."}}))
    from roplay.runtime.g2.console import setup_tools as st
    d, base, edited = st.settings(st.os.path.dirname(st.os.path.dirname(st.os.path.dirname(st.os.path.dirname(
        st.os.path.dirname(st.os.path.abspath(st.__file__)))))), str(tmp_path), "rookie")
    assert d["display_name"] == "Rook" and d["voice"]["qwen3"]["design"] == "Bright." and base is None


def test_go_live_from_a_scenario(console, monkeypatch, tmp_path):
    """Two choices: the scenario (its job and run options) and any persona; old names map."""
    import yaml
    c, ws, gate, run = console
    calls = []
    monkeypatch.setattr(c, "live_sh", lambda *a: calls.append(a) or (0, "ok"))
    c.scenarios.append({"id": "slow_demo", "name": "Slow demo", "options": {"brain": "tools", "greet": "off", "filler_after_s": 0.0},
                        "persona_overrides": {"body": {"speed": 0.5}}})
    monkeypatch.setattr("roplay.scenario.scenario_ids", lambda: [x["id"] for x in c.scenarios])
    run({"cmd": "golive", "scenario": "nope", "persona": "hothead"})
    assert refused(ws, "golive") and not calls
    run({"cmd": "golive", "scenario": "slow_demo", "persona": "rookie"})
    a = list(calls[-1])
    assert a[a.index("--persona") + 1] == "rookie" and "--role" not in a
    assert a[a.index("--brain") + 1] == "tools" and a[a.index("--greet") + 1] == "off"
    assert a[a.index("--filler-after") + 1] == "0.0" and a[a.index("--scenario") + 1] == "slow_demo"
    live = yaml.safe_load(open(a[a.index("--persona-file") + 1]))
    assert live["persona_id"] == "rookie" and live["body"]["speed"] == 0.5  # the scenario's override
    assert c.session_msg()["scenario"] == "slow_demo" and c.session_msg()["mode"] == "tools"
    assert [x["id"] for x in c.scenarios[:4]] == ["default", "fast_food", "cleanup", "ping_pong"]
    assert all(x["job"]["prompt"] for x in c.scenarios[:4]) and c.scenarios[1]["tests"][0]["test_id"] == "change_of_mind"
    assert "synthetic" not in {p["id"] for p in c.personas}  # tests only


def test_go_live_with_the_arm_picked_in_setup(console, monkeypatch, tmp_path):
    """cleanup / ping_pong pass the arm Setup picked (else the scenario's: twin); cleanup also its table."""
    c, ws, gate, run = console
    calls = []
    monkeypatch.setattr(c, "live_sh", lambda *a: calls.append(a) or (0, "ok"))
    run({"cmd": "golive", "scenario": "table_live", "persona": "hothead"})  # the old name: cleanup
    a = list(calls[-1])
    assert a[a.index("--scenario") + 1] == "cleanup" and a[a.index("--brain") + 1] == "tools"
    assert a[a.index("--arm") + 1] == "twin" and a[a.index("--table-scene") + 1].endswith("demo_table.yaml")
    assert c.session_msg()["arm"] == "twin"
    c.session, c.busy = None, None  # (the next Start session: the last one is still Starting here)
    n = len(calls)
    # no eyes look yet: the session starts anyway and looks before each pick (--eyes local)
    run({"cmd": "golive", "scenario": "cleanup", "persona": "rookie", "arm": "real"})
    a = list(calls[-1])
    assert len(calls) == n + 1 and a[a.index("--arm") + 1] == "real" and a[a.index("--eyes") + 1] == "local"
    assert c.session_msg()["arm"] == "real"
    c.session, c.busy = None, None  # (the next Start session: the last one is still Starting here)
    look = tmp_path / "eyes" / "20261205_101010"  # an eyes look (scene.yaml + its look.json): the starting table
    (look / "x_look").mkdir(parents=True)
    (look / "scene.yaml").write_text(open(os.path.join(os.path.dirname(__file__), "..", "data", "robot", "a4",
                                                        "demo_table.yaml")).read())
    (look / "x_look" / "look.json").write_text(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S")}))
    run({"cmd": "golive", "scenario": "cleanup", "persona": "rookie", "arm": "real"})
    a = list(calls[-1])
    assert a[a.index("--table-scene") + 1] == str(look / "scene.yaml")  # the look, not the measured demo table
    c.session, c.busy = None, None  # (the next Start session: the last one is still Starting here)
    assert "--eyes" not in c.go_args("rookie", c.scenario_for("cleanup"), "twin")  # the twin: its own truth
    assert a[a.index("--speed") + 1] == "operator"  # supervised fast default (12-10, D1) ...
    assert "--speed" not in c.go_args("rookie", c.scenario_for("cleanup"), "twin")  # ... for the real arm only
    msgs = [m.get("line", {}).get("msg", "") for m in ws.sent]
    assert any(x.startswith("FAST SPEED (operator only)") for x in msgs)
    run({"cmd": "golive", "scenario": "cleanup", "persona": "rookie", "arm": "fast"})
    assert refused(ws, "golive")
    assert "--arm" not in c.go_args("rookie", c.scenario_for("fast_food"), "real")  # no arm there
    a = c.go_args("rookie", c.scenario_for("ping_pong"), "twin")
    assert a[a.index("--arm") + 1] == "twin" and "--table-scene" not in a


def test_go_live_social_session(console, monkeypatch):
    """The social session (checkpoint 1.5): Setup's arm, the tool brain, the real arm at Setup's speed with the same
    loud note as the table session; no eyes, no ready plans."""
    c, ws, gate, run = console
    calls = []
    monkeypatch.setattr(c, "live_sh", lambda *a: calls.append(a) or (0, "ok"))
    a = c.go_args("rookie", c.scenario_for("social"), "twin")
    assert a[a.index("--scenario") + 1] == "social" and a[a.index("--brain") + 1] == "tools"
    assert a[a.index("--arm") + 1] == "twin" and "--speed" not in a and "--eyes" not in a
    run({"cmd": "golive", "scenario": "social", "persona": "rookie", "arm": "real"})
    a = list(calls[-1])
    assert a[a.index("--arm") + 1] == "real" and a[a.index("--speed") + 1] == "operator"
    assert a[a.index("--table-scene") + 1].endswith("demo_table.yaml") and "--eyes" not in a and "--ready-plans" not in a
    assert c.session_msg()["arm"] == "real"
    msgs = [m.get("line", {}).get("msg", "") for m in ws.sent]
    assert any(x.startswith("FAST SPEED (operator only)") for x in msgs)


def test_console_page_served_when_built(console, monkeypatch, tmp_path):
    """/: the console from static/next.html; a clear 404 when it has not been built."""
    from aiohttp import web
    from aiohttp.test_utils import make_mocked_request
    from roplay.runtime.g2.console import server

    c, ws, gate, run = console
    monkeypatch.setattr(server, "STATIC", str(tmp_path))
    r = asyncio.run(c.index(make_mocked_request("GET", "/")))
    assert r.status == 404 and "npm run build" in r.text
    (tmp_path / "next.html").write_text("<!doctype html>")
    r = asyncio.run(c.index(make_mocked_request("GET", "/")))
    assert isinstance(r, web.FileResponse) and r.headers["Cache-Control"] == "no-store"


def test_runs_listed_and_served(console, tmp_path):
    """The table job's run logs ($ROPLAY_DATA/a4) for the Plan pane: newest first, files as written,
    nothing outside that folder."""
    import os
    from aiohttp import web
    from aiohttp.test_utils import make_mocked_request

    c, ws, gate, run = console
    r = asyncio.run(c.runs(make_mocked_request("GET", "/runs")))
    assert json.loads(r.body) == []  # no folder yet
    d = tmp_path / "a4"
    d.mkdir()
    (d / "20261202_114817_real.json").write_text('{"scene": {}}')
    (d / "20261202_120000_live_twin.json").write_text('{"scene": {}}')
    os.utime(d / "20261202_114817_real.json", (1, 1))
    (tmp_path / "secret.json").write_text("{}")
    names = [x["name"] for x in json.loads(asyncio.run(c.runs(make_mocked_request("GET", "/runs"))).body)]
    assert names == ["a4/20261202_120000_live_twin.json", "a4/20261202_114817_real.json"]

    def get(name, kind=None):
        mi = {"name": name} if kind is None else {"dir": kind, "name": name}
        return asyncio.run(c.run_file(make_mocked_request("GET", "/runs/" + name, match_info=mi)))

    assert isinstance(get("20261202_114817_real.json"), web.FileResponse)  # old links: a4 by bare name
    assert isinstance(get("20261202_114817_real.json", "a4"), web.FileResponse)
    for bad in ("../secret.json", "..", ".hidden.json", "nope.json", "a4.txt"):
        with pytest.raises(web.HTTPNotFound):
            get(bad)
        with pytest.raises(web.HTTPNotFound):
            get(bad, "a1")
    with pytest.raises(web.HTTPNotFound):
        get("secret.json", "..")


@pytest.mark.parametrize("page", ["runs", "looks", "look"])
def test_a_slow_history_read_does_not_block_heartbeats(console, monkeypatch, page):
    from threading import Event

    from aiohttp.test_utils import make_mocked_request

    from roplay.runtime.g2.console import run_history

    c, ws, gate, _ = console
    release = Event()

    async def check():
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        stamp = "20261204_101500"
        result = {"stamp": stamp, "runs": []} if page == "look" else []

        def slow_read(*_):
            loop.call_soon_threadsafe(started.set)
            assert release.wait(3), "history read blocked the event loop"
            return result

        owner, name = {"runs": (run_history, "rows"), "looks": (c, "_looks_rows"),
                       "look": (c, "_look_detail")}[page]
        monkeypatch.setattr(owner, name, slow_read)
        request = make_mocked_request("GET", f"/{page}", match_info={"stamp": stamp})
        response = asyncio.create_task(getattr(c, page)(request))
        try:
            await asyncio.wait_for(started.wait(), 3)
            await c.command(ws, {"cmd": "hb", "ts": 123})
            assert ws.sent[-1] == {"t": "pong", "ts": 123}
            assert gate.deadman(strict=True) is None
            assert not response.done()
        finally:
            release.set()
        assert json.loads((await response).body) == result

    asyncio.run(check())


def test_runs_from_every_job_and_the_eyes_looks(console, tmp_path):
    """K9: a1 (pick_place), b2, calib, ping_pong runs are listed too, a1 with its trajectory file; the
    eyes' looks are listed and served with their scene, marked.png and the a1 runs made from them."""
    import os
    from aiohttp import web
    from aiohttp.test_utils import make_mocked_request

    c, ws, gate, run = console
    look = tmp_path / "eyes" / "20261204_101500"
    look.mkdir(parents=True)
    (look / "scene.yaml").write_text("# eyes_scene.py 20261204_101500: 'the red can' -> obj_3. Robot frame, metres.\n"
                                     "table: {near_x: 0.45, height: 0.77}\nbin: {x: 0.9, y: -0.3, size: [0.3, 0.3, 0.1]}\n"
                                     "items:\n- {name: obj_3, kind: thing, shape: cylinder, dims: [0.03, 0.1], x: 0.7, y: 0.0}\n")
    (look / "marked.png").write_bytes(b"\x89PNG")
    (tmp_path / "eyes" / "raw").mkdir()  # not a look
    a1 = tmp_path / "a1"
    a1.mkdir()
    (a1 / "20261204_101600_obj_3.json").write_text(json.dumps(
        {"item": "obj_3", "scene_file": str(look / "scene.yaml"), "rehearsal": {"ok": True, "why": "done"},
         "real": {"ok": True}, "traj_file": "20261204_101600_obj_3.traj.json",
         "gate_file": "20261204_101600_obj_3.gate.json"}))
    (a1 / "20261204_101600_obj_3.traj.json").write_text('{"rehearsal": {"t": [0]}}')
    (a1 / "20261204_101600_obj_3.gate.json").write_text('{"obstacles": [], "keepout": null}')
    (a1 / "20261204_090000_can_0.json").write_text(json.dumps({"item": "can_0", "scene_file": "/elsewhere/scene.yaml"}))
    os.utime(a1 / "20261204_090000_can_0.json", (5, 5))
    (tmp_path / "ping_pong" / "rally_3").mkdir(parents=True)
    (tmp_path / "ping_pong" / "rally_3" / "log.jsonl").write_text("{}\n")
    os.utime(tmp_path / "ping_pong" / "rally_3" / "log.jsonl", (1, 1))

    rows = json.loads(asyncio.run(c.runs(make_mocked_request("GET", "/runs"))).body)
    assert [r["name"] for r in rows] == ["a1/20261204_101600_obj_3.json", "a1/20261204_090000_can_0.json",
                                         "ping_pong/rally_3/log.jsonl"]
    assert rows[0]["traj"] == "a1/20261204_101600_obj_3.traj.json" and "traj" not in rows[1]
    assert rows[0]["gate"] == "a1/20261204_101600_obj_3.gate.json" and "gate" not in rows[1]
    only = json.loads(asyncio.run(c.runs(make_mocked_request("GET", "/runs?dir=ping_pong"))).body)
    assert [r["name"] for r in only] == ["ping_pong/rally_3/log.jsonl"]
    get = lambda k, n: asyncio.run(c.run_file(make_mocked_request("GET", "/", match_info={"dir": k, "name": n})))  # noqa: E731
    assert isinstance(get("a1", "20261204_101600_obj_3.traj.json"), web.FileResponse)
    assert isinstance(get("a1", "20261204_101600_obj_3.gate.json"), web.FileResponse)
    assert isinstance(get("ping_pong", "rally_3/log.jsonl"), web.FileResponse)
    for k, n in (("ping_pong", "rally_3/../../a1/x.json"), ("ping_pong", "a/b/c.json"), ("eyes", "x.json")):
        with pytest.raises(web.HTTPNotFound):
            get(k, n)

    looks = json.loads(asyncio.run(c.looks(make_mocked_request("GET", "/looks"))).body)
    assert [(x["stamp"], x["phrase"], x["chosen"], x["marked"]) for x in looks] == [("20261204_101500", "the red can", "obj_3", True)]
    one = lambda s: asyncio.run(c.look(make_mocked_request("GET", "/", match_info={"stamp": s})))  # noqa: E731
    lk = json.loads(one("20261204_101500").body)
    assert lk["scene"]["items"][0]["name"] == "obj_3" and lk["chosen"] == "obj_3"
    assert [(r["name"], r["traj"], r["gate"], r["rehearsal_ok"], r["real"]) for r in lk["runs"]] == [
        ("a1/20261204_101600_obj_3.json", "a1/20261204_101600_obj_3.traj.json", "a1/20261204_101600_obj_3.gate.json",
         True, True)]
    png = asyncio.run(c.look_png(make_mocked_request("GET", "/", match_info={"stamp": "20261204_101500"})))
    assert isinstance(png, web.FileResponse)
    for bad in ("raw", "..", "20261204_101501"):
        with pytest.raises(web.HTTPNotFound):
            one(bad)


def test_looks_now_says_what_a_live_look_is_for(console, tmp_path):
    """/looks/now: the live session's eyes write $ROPLAY_DATA/eyes/looking.json while they look (the
    Eyes view shows 'looking for ...'); none, or one left by a crashed look (> 5 min), is {}."""
    import asyncio

    from aiohttp.test_utils import make_mocked_request

    c, ws, gate, run = console
    get = lambda: json.loads(asyncio.run(c.looking(make_mocked_request("GET", "/looks/now"))).body)  # noqa: E731
    assert get() == {}
    os.makedirs(c.looks_dir(), exist_ok=True)
    p = os.path.join(c.looks_dir(), "looking.json")
    with open(p, "w") as f:
        json.dump({"phrase": "the white cube", "since": time.time()}, f)
    assert get()["phrase"] == "the white cube"
    with open(p, "w") as f:
        json.dump({"phrase": "the white cube", "since": time.time() - 600}, f)
    assert get() == {}


def test_look_now_runs_one_look_without_a_session_and_moves_nothing(console, monkeypatch):
    """LOOK NOW: a vision check on demand -- the look as a session takes it, no side sweep (the head stays), the
    gate untouched; refused while a session is live, a look is in flight or RESET runs."""
    c, ws, gate, run = console
    c.boot_gate()
    before = gate.state()
    seen = []

    def look(phrase):
        seen.append(phrase)
        assert c.looking_now == phrase and c.session_msg()["looking_now"] == phrase  # the page sees it running
        return {"kind": "ambiguous", "phrase": phrase, "hits": [{"oid": "obj_1"}, {"oid": "obj_3"}], "secs": 21.4,
                "say": "I can't see the bin"}

    monkeypatch.setattr(c, "run_look", look)
    monkeypatch.setattr(c.health, "procs", lambda: {"voice": False})
    run({"cmd": "look_now"})
    assert seen == ["the items"] and c.looking_now is None and gate.state() == before
    msgs = [m.get("line", {}).get("msg", "") for m in ws.sent]
    assert any("2 could be it in 21 s · I can't see the bin" in x for x in msgs)
    run({"cmd": "look_now", "phrase": "  the   red can  "})
    assert seen[-1] == "the red can"
    monkeypatch.setattr(c.health, "procs", lambda: {"voice": True})  # a session's voice loop runs: its looks show instead
    run({"cmd": "look_now"})
    assert refused(ws, "look now") and len(seen) == 2
    monkeypatch.setattr(c.health, "procs", lambda: {"voice": False})
    os.makedirs(c.looks_dir(), exist_ok=True)
    with open(os.path.join(c.looks_dir(), "looking.json"), "w") as f:  # another look in flight
        json.dump({"phrase": "the cube", "since": time.time()}, f)
    ws.sent.clear()
    run({"cmd": "look_now"})
    assert refused(ws, "look now") and len(seen) == 2


def test_look_now_runs_the_sessions_look_with_the_sweep_off(console, monkeypatch, tmp_path):
    c, ws, gate, run = console
    from roplay.runtime.g2 import eyes_look

    got = {}

    class Eyes:
        def __init__(self, **kw):
            got.update(kw)

        def look(self, phrase, **kw):
            got["phrase"], got["look"] = phrase, kw
            return eyes_look.LookResult("none", phrase, why="nothing matches")

    monkeypatch.setattr(eyes_look, "EyesProcess", Eyes)
    monkeypatch.setenv("ROPLAY_EYES_SWEEP", "1")
    monkeypatch.delenv("ROPLAY_EYES_SERVER", raising=False)
    monkeypatch.setattr(eyes_look, "EYES_SERVER", "")
    monkeypatch.setattr(eyes_look, "data_dir", lambda: tmp_path)
    r = c.run_look("the cube")
    assert r["kind"] == "none" and got["out"] == c.looks_dir() and got["env"]["ROPLAY_EYES_SWEEP"] == "0"
    # the sessions' warm worker (12-11: one-shot every press, SAM 3 reloaded), and never a sweep
    assert got["server"] == str(tmp_path / "eyes" / "worker.sock") and got["look"] == {"sweep": False}


def test_a_killed_looks_marker_is_not_a_look_in_flight(console):
    """12-10: a console restart killed a LOOK NOW mid-look; its looking.json named a dead process for 5 minutes."""
    import subprocess
    import sys

    c, ws, gate, run = console
    os.makedirs(c.looks_dir(), exist_ok=True)
    p = os.path.join(c.looks_dir(), "looking.json")
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    with open(p, "w") as f:
        json.dump({"phrase": "the items", "since": time.time(), "pid": dead.pid}, f)
    assert c.look_in_flight() == {} and c.look_busy() is None
    with open(p, "w") as f:
        json.dump({"phrase": "the items", "since": time.time(), "pid": os.getpid()}, f)  # alive
    assert c.look_in_flight()["phrase"] == "the items" and "in flight" in c.look_busy()
    with open(p, "w") as f:
        json.dump({"phrase": "the items", "since": time.time() - 400, "pid": os.getpid()}, f)  # too old
    assert c.look_in_flight() == {}


def test_reset_checks_the_straight_way_home_first_and_refuses_a_blocked_one(console, monkeypatch):
    """12-10 review B14: RESET drove a straight joint line home unchecked. It is checked in the twin first; a line
    into the table or the robot itself is refused with the reason, the gate left at STOP, and nothing driven."""
    c, ws, gate, run = console
    went = []
    monkeypatch.setattr(c, "home", lambda what: went.append(what) or (True, "at the start pose"))
    monkeypatch.setattr(c, "home_line_check", lambda: (False, "the straight way home takes gripper_r_base_link / "
                                                              "table 12 mm inside its gap at 30% of the way (look x)"))
    gate.stop("x")
    run({"cmd": "reset"})
    assert "go" not in went and gate.state()[0] == "stop"
    msgs = [m.get("line", {}).get("msg", "") for m in ws.sent]
    assert any("table 12 mm inside its gap" in x for x in msgs)
    monkeypatch.setattr(c, "home_line_check", lambda: (True, "clear: x keeps +9 mm over its gap (look x)"))
    run({"cmd": "reset"})
    assert went[-1] == "go" and gate.state()[0] == "start"


def test_the_way_home_check_reads_the_joints_and_the_newest_look(console, monkeypatch, tmp_path):
    c, ws, gate, run = console
    from roplay.runtime.g2 import home_line
    from roplay.runtime.g2.console.server import Console

    check = Console.home_line_check.__get__(c)
    seen = {}
    monkeypatch.setattr(c, "run_home_result", lambda what, pose, t=0: {"ok": False, "why": "off", "rc": 1,
                                                                        "now": {"j": 0.0}, "pose": {"j": 1.0}})
    monkeypatch.setattr(home_line, "check", lambda now, pose, scene: seen.update(now=now, pose=pose, scene=scene)
                        or {"ok": True, "why": "clear"})
    os.makedirs(os.path.join(c.looks_dir(), "20261210_120000"), exist_ok=True)
    with open(os.path.join(c.looks_dir(), "20261210_120000", "scene.yaml"), "w") as f:
        f.write("table: {near_x: 0.4, depth: 0.6, length: 1.2, y: 0.0, height: 0.78}\n")
    ok, why = check()
    assert ok and seen["now"] == {"j": 0.0} and seen["scene"]["table"]["height"] == 0.78 and "look 20261210_120000" in why
    monkeypatch.setattr(c, "run_home_result", lambda what, pose, t=0: {"ok": False, "why": "gdk down", "rc": 1})
    ok, why = check()  # no joints: RESET stays possible (a recovery move), said loudly
    assert ok and "NOT checked" in why
    monkeypatch.setattr(c, "run_home_result", lambda what, pose, t=0: {"ok": True, "why": "at the start pose", "rc": 0})
    assert check() == (True, "already at the start pose")


def test_a_real_arm_session_runs_at_operator_speed_by_default_and_can_be_set_back(console):
    """12-10 safety review D1 (user: yes): supervised real-arm sessions run the class speeds (operator only near,
    at the console with the e-stop) until a live obstacle watch sets the speed; Setup: speed = near for the caps."""
    c, ws, gate, run = console
    assert c.settings["speed"] == "operator"
    run({"cmd": "set", "key": "speed", "value": "warp"})
    assert refused(ws, "set") and c.settings["speed"] == "operator"
    run({"cmd": "set", "key": "speed", "value": "near"})
    assert c.settings["speed"] == "near" and c.load_settings()["speed"] == "near"  # saved in console.json


def test_the_cleanup_arms_setting_reaches_a_real_session(console):
    """User 12-15: cleanup with both arms. Settings 'arms' (right by default), checked, saved, and passed to a real
    cleanup session as --arms; the twin session is unchanged."""
    c, ws, gate, run = console
    assert c.settings["arms"] == "right"
    run({"cmd": "set", "key": "arms", "value": "three"})
    assert refused(ws, "set") and c.settings["arms"] == "right"
    a = c.go_args("rookie", c.scenario_for("cleanup"), "real")
    assert a[a.index("--arms") + 1] == "right"
    run({"cmd": "set", "key": "arms", "value": "both"})
    assert c.settings["arms"] == "both" and c.load_settings()["arms"] == "both"
    c.session, c.busy = None, None
    a = c.go_args("rookie", c.scenario_for("cleanup"), "real")
    assert a.count("--arms") == 1 and a[a.index("--arms") + 1] == "both"
    assert "--arms" not in c.go_args("rookie", c.scenario_for("cleanup"), "twin")


def test_voice_run_passes_the_arms_to_the_table_session():
    from roplay.runtime.g2.voice import run as R
    src = open(R.__file__).read()
    assert 'ap.add_argument("--arms", choices=["right", "left", "both"], default="right"' in src
    assert 'arms=("left", "right") if args.arms == "both" else (args.arms,)' in src


def test_helper_may_beat_only_while_a_page_was_heard_within_3_s():
    from roplay.runtime.g2.console.server import PAGE_QUIET_S, helper_may_beat
    assert PAGE_QUIET_S == 3.0  # user 12-15
    assert not helper_may_beat({}, 100.0)  # no page open: the helper alone never keeps the robot going
    assert helper_may_beat({"p1": 98.0}, 100.0)  # a throttled page heard 2 s ago
    assert not helper_may_beat({"p1": 96.9}, 100.0)  # quiet 3.1 s: frozen, closed or crashed
    assert helper_may_beat({"p1": 90.0, "p2": 99.5}, 100.0)  # any open page will do


def test_the_heartbeat_helper_socket_beats_only_while_a_page_is_heard(console, monkeypatch):
    """/hb (scripts/console_beater.py): its beats arm the dead-man while a page beat within PAGE_QUIET_S, never
    otherwise; it is no page (no lease, not in the page list)."""
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from roplay.runtime.g2 import motion_gate
    from roplay.runtime.g2.console import server as srv

    c, ws, gate, run = console
    beats = []
    monkeypatch.setattr(motion_gate, "heartbeat", lambda: beats.append(time.monotonic()))

    async def hb(sock, ts):
        await sock.send_str(json.dumps({"cmd": "hb", "ts": ts}))
        while True:
            m = json.loads((await asyncio.wait_for(sock.receive(), 5)).data)
            if m.get("t") == "pong" and m.get("ts") == ts:
                return m

    async def go():
        app = web.Application()
        app.router.add_get("/ws", c.ws)
        app.router.add_get("/hb", c.hb_ws)
        async with TestClient(TestServer(app)) as client:
            n0 = len(c.pages())
            helper = await client.ws_connect("/hb")
            out = [(await hb(helper, 1))["counted"], len(beats)]  # no page yet: not counted
            page = await client.ws_connect("/ws")
            await hb(page, 2)
            n = len(beats)
            out += [(await hb(helper, 3))["counted"], len(beats) - n]  # page heard just now: counted
            for pid in list(c.heard):
                c.heard[pid] = time.monotonic() - srv.PAGE_QUIET_S - 0.5  # the page went quiet 3.5 s ago
            n = len(beats)
            out += [(await hb(helper, 4))["counted"], len(beats) - n]
            out.append(len(c.pages()) - n0)  # only the page is a page
            await hb(page, 6)  # heard again
            await page.close()
            await asyncio.sleep(0.1)
            # the page closed 0.1 s ago (a reload, a frozen tab's socket): still heard within PAGE_QUIET_S (r3)
            out.append((await hb(helper, 5))["counted"])
            for pid in list(c.heard):
                c.heard[pid] = time.monotonic() - srv.PAGE_QUIET_S - 0.1  # closed and quiet 3.1 s: not counted
            out.append((await hb(helper, 7))["counted"])
            return out

    assert asyncio.run(go()) == [False, 0, True, 1, False, 0, 1, True, False]


def test_the_lease_message_carries_the_heartbeat_health(console, monkeypatch):
    """r3 item 1: each page's and the helper's gaps, the gate's view and the rule ride the 1 Hz lease message; a closed
    page and a gone helper leave it."""
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    from roplay.runtime.g2 import motion_gate
    from roplay.runtime.g2.console import hbwatch

    c, ws, gate, run = console
    monkeypatch.setattr(motion_gate, "heartbeat", lambda: None)

    async def hb(sock, ts):
        await sock.send_str(json.dumps({"cmd": "hb", "ts": ts}))
        while True:
            m = json.loads((await asyncio.wait_for(sock.receive(), 5)).data)
            if m.get("t") == "pong" and m.get("ts") == ts:
                return m

    async def go():
        app = web.Application()
        app.router.add_get("/ws", c.ws)
        app.router.add_get("/hb", c.hb_ws)
        async with TestClient(TestServer(app)) as client:
            page = await client.ws_connect("/ws")
            for i in range(3):
                await hb(page, 10 + i)
            helper = await client.ws_connect("/hb")
            await hb(helper, 20)
            await hb(helper, 21)
            m1 = c.lease_msg()
            await helper.close()
            await page.close()
            await asyncio.sleep(0.1)
            return m1, c.lease_msg()

    m1, m2 = asyncio.run(go())
    h = m1["hb"]
    pid = next(p["id"] for p in m1["pages"] if p["hb_ms"] is not None)  # (the page that beat)
    assert pid in h["sources"] and hbwatch.HELPER in h["sources"]
    assert h["helper"] == {"counted": True}
    assert h["gate"]["worst_ms"] is not None and h["gate"]["last_ms"] is not None
    assert h["rule"]["deadman_ms"] == 500 and h["rule"]["page_quiet_ms"] == 3000
    assert m2["hb"]["helper"] is None and pid not in m2["hb"]["sources"]


def test_the_hello_says_which_console_and_which_bundle(console, tmp_path, monkeypatch):
    """r3 item 4: the hello carries the console's boot (a page tells a restart) and the app bundle it serves (a page from
    before a deploy tells it is old); the bundle is next.html's next-app-<hash>.js, read again when next.html changes."""
    from roplay.runtime.g2.console import server as srv

    monkeypatch.delenv("ROPLAY_FAKE_BUNDLE", raising=False)
    (tmp_path / "next.html").write_text('<script type="module" src="/static/next-app-AbC_12.js"></script>')
    assert srv.bundle_id(str(tmp_path)) == "next-app-AbC_12.js"
    os.utime(tmp_path / "next.html", (1, 1))
    (tmp_path / "next.html").write_text('<script src="/static/next-app-Zz9.js"></script>')
    assert srv.bundle_id(str(tmp_path)) == "next-app-Zz9.js"  # a deploy: read again
    assert srv.bundle_id(str(tmp_path / "nowhere")) is None
    monkeypatch.setenv("ROPLAY_FAKE_BUNDLE", "next-app-NEW.js")
    assert srv.bundle_id(str(tmp_path)) == "next-app-NEW.js"
    c, ws, gate, run = console
    sid = c.server_id()
    assert sid["boot"] == c.spine.boot and sid["bundle"] == "next-app-NEW.js"
