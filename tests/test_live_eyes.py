"""Hit START, name the cube, the robot does it: the live table job with a fresh eyes look per pick.

The voice session's brain (scripted decider, no LLM, no audio) drives the table job; the eyes are a
stand-in that hands back a saved real look of the robot-day table (out/eyes/20261204_124121: obj_2 is
the white cube) with a fresh capture time, or the twin's own render (TwinEyes). The real path runs on
RealG2 over the stubbed vendor GDK (tests/test_real_g2.py): the rehearsal is canned (one test runs the
real one), the arm's pick / drop are stand-ins that stream a few servo ticks, so the motion gate, the
tube, the reflex and the fresh-look checks are the real code."""

import json
import shutil
import sys
import textwrap
import threading
import time
import types
from pathlib import Path

import pytest

from roplay.orchestrator.decider import Decision, ScriptedDecider
from roplay.runtime.g2.eyes_look import EyesProcess, LookResult, finish, where_words
from roplay.voice import table_live
from roplay.voice.brain_link import BrainVoice
from roplay.voice.table_live import TableLive
from tests.test_real_g2 import R1, g2  # noqa: F401  (the fixture: RealG2 over a fake GDK)

ROOT = Path(__file__).resolve().parents[1]
SCENE = str(ROOT / "data" / "robot" / "a4" / "demo_table.yaml")
SAVED = ROOT / "out" / "eyes" / "20261204_124121"  # a real look: obj_2 = the white cube, obj_1 left / obj_3 right
needs_saved = pytest.mark.skipif(not (SAVED / "scene.yaml").exists(), reason="the saved robot-day look isn't here")


# --- the stand-in eyes ---------------------------------------------------------------------------
class SavedLooks:
    """look(phrase): a copy of the saved real look, captured 'now' (raw/look.json t), with the hits the
    phrase gets: the white cube -> obj_2; box -> obj_1 or obj_3 (a tie: ask); else nothing."""

    def __init__(self, root: Path, during=None):
        self.root, self.during, self.n, self.phrases = root, during, 0, []
        self.cancelled = threading.Event()

    def cancel(self):
        self.cancelled.set()

    def look(self, phrase: str) -> LookResult:
        t0 = time.time()
        self.phrases.append(phrase)
        if self.during is not None:
            self.during(self)
        if self.cancelled.is_set():
            return LookResult("error", phrase, why="cancelled (the session is ending)")
        self.n += 1
        d = self.root / f"20261205_1200{self.n:02d}"
        (d / "raw").mkdir(parents=True)
        (d / "x_look").mkdir()
        shutil.copy(SAVED / "scene.yaml", d / "scene.yaml")
        (d / "raw" / "look.json").write_text(json.dumps({"t": time.time()}))
        hits = ([{"oid": "obj_2", "score": 0.77, "why": "white cube"}] if "cube" in phrase else
                [{"oid": "obj_1", "score": 0.5, "why": "box"}, {"oid": "obj_3", "score": 0.5, "why": "box"}]
                if "box" in phrase else [])
        chosen = hits[0]["oid"] if len(hits) == 1 else None
        (d / "x_look" / "look.json").write_text(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "phrase": phrase,
                                                            "hits": hits, "chosen": chosen}))
        return finish(phrase, str(d / "scene.yaml"), 0 if chosen else 2, t0)


def test_saved_look_stand_in_reads_like_the_eyes(tmp_path):
    if not (SAVED / "scene.yaml").exists():
        pytest.skip("no saved look")
    e = SavedLooks(tmp_path)
    r = e.look("the white cube")
    assert r.ok and r.chosen == "obj_2" and r.kind == "chosen"
    from roplay.runtime.g2.freshlook import check_look

    assert check_look(r.scene, last_motion=lambda: None)["ok"]
    a = e.look("the box")
    assert a.kind == "ambiguous" and [h["oid"] for h in a.hits] == ["obj_1", "obj_3"]
    assert where_words(a.scene, ["obj_1", "obj_3"]) == ["the one on my left", "the one on my right"]
    assert e.look("the banana").kind == "none"


# --- the subprocess --------------------------------------------------------------------------------
FAKE_EYES = textwrap.dedent('''
    import json, os, sys, time
    phrase = sys.argv[-1]
    out = os.environ["FAKE_OUT"]
    if "crash" in phrase:
        print("Traceback: boom"); sys.exit(1)
    if "slow" in phrase:
        time.sleep(30)
    d = os.path.join(out, "20261205_120000")
    os.makedirs(os.path.join(d, "x_look"), exist_ok=True)
    open(os.path.join(d, "scene.yaml"), "w").write("items: []\\n")
    hits = [{"oid": "obj_1", "score": 0.7, "why": "x"}] + ([{"oid": "obj_2", "score": 0.7, "why": "x"}] if "two" in phrase else [])
    chosen = hits[0]["oid"] if len(hits) == 1 else None
    json.dump({"hits": hits, "chosen": chosen}, open(os.path.join(d, "x_look", "look.json"), "w"))
    print("segmenter: Fake (loaded in 0.0 s)")
    print(f"scene: {os.path.join(d, 'scene.yaml')}  (0 items)")
    sys.exit(0 if chosen else 2)
''')


def test_eyes_subprocess_chosen_tie_crash_timeout_cancel(tmp_path, monkeypatch):
    script = tmp_path / "fake_eyes.py"
    script.write_text(FAKE_EYES)
    monkeypatch.setenv("FAKE_OUT", str(tmp_path))
    monkeypatch.setenv("ROPLAY_DATA", str(tmp_path / "data"))
    e = EyesProcess(python=sys.executable, script=str(script), timeout_s=20)
    r = e.look("the white cube")
    assert r.kind == "chosen" and r.chosen == "obj_1" and r.scene.endswith("scene.yaml")
    assert e.cmd[2] == "--local"  # as by hand on the Thor
    assert e.look("two cubes").kind == "ambiguous"
    bad = e.look("crash")
    assert bad.kind == "error" and "exit 1" in bad.why and "boom" in bad.tail
    assert EyesProcess(python=sys.executable, script=str(script), timeout_s=0.5).look("slow").kind == "error"
    looking = tmp_path / "data" / "eyes" / "looking.json"
    seen = []
    t = threading.Thread(target=lambda: seen.append(e.look("slow")))
    t.start()
    for _ in range(100):
        if looking.exists():
            break
        time.sleep(0.05)
    assert json.loads(looking.read_text())["phrase"] == "slow"  # the console shows what is being looked for
    e.cancel()
    t.join(10)
    assert seen[0].kind == "error" and "cancelled" in seen[0].why and not looking.exists()


def test_a_scene_made_from_a_saved_frame_is_never_fresh(tmp_path):
    from roplay.runtime.g2.freshlook import check_look

    d = tmp_path / "20261205_120000"
    (d / "x_look").mkdir(parents=True)
    (d / "scene.yaml").write_text("items: []\n")
    (d / "x_look" / "look.json").write_text(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S")}))  # processed now
    v = check_look(str(d / "scene.yaml"), last_motion=lambda: None)
    assert not v["ok"] and "saved frame" in v["why"]
    (d / "raw").mkdir()
    (d / "raw" / "look.json").write_text(json.dumps({"t": time.time() - 2}))  # the frame grabbed 2 s ago
    assert check_look(str(d / "scene.yaml"), last_motion=lambda: None)["ok"]


def test_a_look_stamped_in_the_future_is_not_fresh(tmp_path):
    """The wall clock stepped back after the capture: the look's age can't be told (it would pass as
    fresh for as long as the step was, whatever the age limit)."""
    from roplay.runtime.g2.freshlook import check_look

    d = tmp_path / "20261205_120000"
    (d / "x_look").mkdir(parents=True)
    (d / "raw").mkdir()
    (d / "scene.yaml").write_text("items: []\n")
    (d / "x_look" / "look.json").write_text(json.dumps({"t": time.time()}))
    (d / "raw" / "look.json").write_text(json.dumps({"t": time.time() + 3600}))
    v = check_look(str(d / "scene.yaml"), last_motion=lambda: None)
    assert not v["ok"] and "in the future" in v["why"]
    (d / "raw" / "look.json").write_text(json.dumps({"t": time.time() + 0.5}))  # two clocks a hair apart: fine
    assert check_look(str(d / "scene.yaml"), last_motion=lambda: None)["ok"]


# --- the open menu ---------------------------------------------------------------------------------
def test_the_open_menu_takes_the_persons_words():
    from roplay.orchestrator.reflex import Ears
    from roplay.orchestrator.table_job import table_brain
    from roplay.orchestrator.tools import strip_articles

    assert strip_articles("The white cube.") == "white cube" and strip_articles("that red can") == "red can"

    class Sk:
        lib = None
        at = None

        def now(self):
            return 0.0

    from roplay.skills import load_library

    Sk.lib = load_library()
    b = table_brain(_empty_meas(), "rookie", Sk(), ScriptedDecider(lambda m: Decision("hi")), Ears())
    tb = b.tb
    assert tb.choices("menu") is None or tb.choices("menu") == []
    tb.open_menu = True
    assert tb._menu_word("cube") is None  # hearing a word doesn't put it on the menu
    r = tb.call("order", {"items": "the white cube"})
    assert r.status == "done" and tb.world.order.items == ["white cube"] and tb.stock["white cube"] == "table"
    fetch = next(s for s in tb.schemas() if s["function"]["name"] == "fetch")
    assert "enum" not in fetch["function"]["parameters"]["properties"]["item"]  # free words, the eyes decide
    assert tb._menu_word("The white cube") == "white cube"


def _empty_meas():
    from roplay.sim.tabletop import load

    m = load(SCENE)
    return m.model_copy(update={"items": []})


# --- the real path, on the stubbed GDK --------------------------------------------------------------
def _canned(monkeypatch, ok=True, during=None, seen=None):
    from roplay.sim import rehearse as R

    def rehearse(meas, item, joints, **kw):
        if seen is not None:
            seen.append((type(meas).__name__, item))
        if during is not None:
            during()
        return {"item": item, "ok": ok, "why": "done" if ok else "the elbow hits the bin", "hits": [],
                "pick": {"status": "done", "say": "x", "data": {"grip": "top_0"}},
                "traj": {"hz": 25, "t": [0.0], "names": [], "q": [], "const": {n: joints[n] for n in sorted(joints)},
                         "stages": []}}

    monkeypatch.setattr(R, "rehearse", rehearse)


def _fake_arm_tools(monkeypatch, during_move=None, moves=None):
    """SimSkills.pick / discard on the real robot: a few servo ticks of R1 (the gate, the tube, the reflex
    see them), then the hand holds / lets go. `during_move(k)` runs before tick k."""
    from roplay.robot.interface import Interrupted
    from roplay.sim.skills import SimSkills

    def ticks(sk, n=12):
        q0 = sk.r.commanded_positions([R1])[0]
        for k in range(n):
            if during_move is not None:
                during_move(k)
            sk.r.servo([R1], [q0 + 0.0005 * (k + 1)])
        sk.r.end_servo()

    orig_pick, orig_discard = SimSkills.pick, SimSkills.discard

    def pick(self, obj, _again=True):
        if not hasattr(self.r, "set_tube"):  # a twin (the rehearsal itself): the real skill
            return orig_pick(self, obj, _again)
        t0 = self.r.now()
        if moves is not None:
            moves.append(("pick", obj.object_id, obj.label, self.only_grip, self.r.tube is not None))
        try:
            ticks(self)
        except Interrupted as e:
            return self._stopped("pick", e, t0, "lift")
        self.held = types.SimpleNamespace(item=obj.object_id, picked_from=None)
        return self._rc("pick", "done", f"Holding {obj.object_id}.", t0, data={"grip": self.only_grip})

    def discard(self, obj):
        if not hasattr(self.r, "set_tube"):
            return orig_discard(self, obj)
        t0 = self.r.now()
        if moves is not None:
            moves.append(("discard", obj.object_id, obj.label, None, self.r.tube is not None))
        ticks(self, 6)
        self.held = None
        return self._rc("discard", "done", f"{obj.object_id} in the bin.", t0)

    monkeypatch.setattr(SimSkills, "pick", pick)
    monkeypatch.setattr(SimSkills, "discard", discard)


@pytest.fixture
def real(g2, monkeypatch, tmp_path):  # noqa: F811
    """open(decide, eyes) -> (TableLive on RealG2 over the fake GDK, BrainVoice, progress lines said)."""
    arm, real_g2, gate = g2
    if not (SAVED / "scene.yaml").exists():
        pytest.skip("the saved robot-day look isn't here")
    from roplay.runtime.g2 import pick_place

    monkeypatch.setattr(table_live, "DATA", tmp_path / "data")
    monkeypatch.setattr(pick_place, "HOME_FILE", tmp_path / "data" / "a1" / "last_home.json")
    from roplay.motion import grip_log

    monkeypatch.setattr(grip_log, "robot_log_path", lambda: tmp_path / "grips.jsonl")

    def open_(decide, eyes):
        t = TableLive.open(SCENE, "rookie", ScriptedDecider(decide), arm="real", eyes=eyes)
        bv = BrainVoice(t.brain, progress_after_s=1e9)
        return t, bv

    return arm, gate, open_


@pytest.fixture
def real_no_look(g2, monkeypatch, tmp_path):  # noqa: F811
    """As `real`, without the saved robot-day look (out/ isn't in the repo): for what happens before any look."""
    arm, real_g2, gate = g2
    from roplay.motion import grip_log
    from roplay.runtime.g2 import pick_place

    monkeypatch.setattr(table_live, "DATA", tmp_path / "data")
    monkeypatch.setattr(pick_place, "HOME_FILE", tmp_path / "data" / "a1" / "last_home.json")
    monkeypatch.setattr(grip_log, "robot_log_path", lambda: tmp_path / "grips.jsonl")

    def open_(decide, eyes):
        t = TableLive.open(SCENE, "rookie", ScriptedDecider(decide), arm="real", eyes=eyes)
        return t, BrainVoice(t.brain, progress_after_s=1e9)

    return arm, gate, open_


class _NoEyes:
    """Eyes that see nothing: every look is counted."""

    def __init__(self):
        self.phrases = []

    def cancel(self):
        pass

    def look(self, phrase: str) -> LookResult:
        self.phrases.append(phrase)
        return LookResult("none", phrase, why="nothing like it on the table")


def test_a_pick_asked_for_while_the_gate_is_closed_is_refused_at_once(real_no_look, monkeypatch):
    """No START yet, or a STOP: said at once, with what the operator has to do. It used to look and
    rehearse (a minute), be refused at the last check, look and rehearse again, and count as a failed
    pick of the item -- and "press START" was the advice for a latched STOP too (it needs RESET)."""
    arm, gate, open_ = real_no_look
    seen = []
    _canned(monkeypatch, seen=seen)
    eyes = _NoEyes()
    t, bv = open_(_fetch_cube, eyes)
    n = len(arm.sent)
    gate.start("console up: RESET or START")
    _say(bv, "Put the white cube in the bin.")
    r = _receipts(t)[-1]
    assert (r.tool, r.status) == ("fetch", "refused") and "START" in r.say and "RESET" not in r.say, r.say
    assert not eyes.phrases and not seen and len(arm.sent) == n  # no look, no rehearsal, nothing sent
    assert t.brain.tb.failed_picks == {} and t.down is None  # not a failed pick; the arm isn't out of service
    gate.stop("console STOP")
    r = t.call("fetch", {"item": "white cube"})
    assert r.status == "refused" and "RESET" in r.say and not eyes.phrases
    gate.pause("console PAUSE")  # (a STOP stays a STOP under a pause)
    assert t.call("fetch", {"item": "white cube"}).status == "refused"
    gate.rearm()  # open: the fetch goes on to its look
    r = t.call("fetch", {"item": "white cube"})
    assert eyes.phrases == ["the white cube"] and r.status == "failed" and "can't see" in r.say
    assert len(t.out["gate_refusals"]) == 3 and len(arm.sent) == n
    t.close(bv)


def test_an_idle_live_session_does_not_keep_the_robot_from_reset(real_no_look, monkeypatch):
    """The session's RealG2 took the one-mover lock when it was built and kept it until a move was
    stopped: the console's RESET (home.py, another process) was refused the robot for as long as a
    session was live. Between tools the lock is free; the arm takes it again for its next command."""
    arm, gate, open_ = real_no_look
    _canned(monkeypatch)
    moves = []
    _fake_arm_tools(monkeypatch, moves=moves)
    t, bv = open_(_fetch_cube, _NoEyes())
    assert not gate.owns_motion() and gate.owner() is None  # live, waiting for its first words
    held = []
    q0 = t.robot.commanded_positions([R1])[0]

    def a_move(name, args=None):  # a tool that moves the arm: it holds the robot while it does ...
        t.robot.servo([R1], [q0 + 0.0005])
        held.append(gate.owns_motion())
        from roplay.storage.schemas import Receipt

        return Receipt(tool=name, args=dict(args or {}), status="done", say="ok")

    monkeypatch.setattr(t, "_guarded", a_move)
    assert t.call("go_to", {"place": "table"}).status == "done"
    assert held == [True] and not gate.owns_motion() and gate.owner() is None  # ... and gives it back after
    import subprocess  # another process (RESET's home.py) gets the robot while the session is live

    code = ("import sys; sys.path.insert(0, %r); import motion_gate as g; g.DIR = %r\n"
            "try:\n    g.own_motion('home.py')\n    print('took')\nexcept g.MotionOwned as e:\n    print('refused', e)\n"
            % (str(Path(table_live.__file__).resolve().parents[1] / "runtime" / "g2"), gate.DIR))
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.startswith("took")
    t.robot.servo([R1], [q0 + 0.0005])  # (while the arm itself holds it, that process is refused)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout
    assert out.startswith("refused") and "RealG2" in out, out
    t.close(bv)


def _wall_sleep(s):
    """Wait `s` of wall time. The RealG2 fixture runs g2common on a simulated clock by patching the time
    module itself (time.sleep is instant in these tests), so a 'resume in 0.3 s' thread or a polling
    loop must not use time.sleep."""
    threading.Event().wait(s)


def _say(bv, text):
    out = "".join(p or "" for p in bv.stream(text))
    bv._worker.join(60)
    return out


def _receipts(t):
    return [s.receipt for s in t.brain.turns[-1].steps if s.receipt]


def _fetch_cube(m):
    k = len([x for x in m if x["role"] == "assistant"])
    return [Decision("Sure.", "order", {"items": "white cube"}), Decision("", "fetch", {"item": "white cube"}),
            Decision("Done.")][min(k, 2)]


def test_happy_path_look_rehearse_move_unchecked(real, monkeypatch, tmp_path):
    arm, gate, open_ = real
    seen, moves = [], []
    _canned(monkeypatch, seen=seen)
    _fake_arm_tools(monkeypatch, moves=moves)
    eyes = SavedLooks(tmp_path / "eyes")
    t, bv = open_(_fetch_cube, eyes)
    said = _say(bv, "Put the white cube in the bin.")
    rc = _receipts(t)
    assert [(r.tool, r.status) for r in rc] == [("order", "done"), ("fetch", "done")], [(r.tool, r.say) for r in rc]
    assert eyes.phrases == ["the white cube"]  # one look, for the person's words
    assert seen == [("TabletopMeas", "obj_2")]  # rehearsed on the look itself
    assert moves[0][:4] == ("pick", "obj_2", "thing", "top_0") and moves[0][4]  # the scene's kind, the rehearsed grip, in the tube
    assert moves[1][0] == "discard" and t.robot.tube is None  # the tube ends with the drop
    assert "unchecked" in rc[-1].say and rc[-1].data["verdict"] == "done (unchecked)"
    assert t.labels == {"obj_2": "white cube"} and t.scene_path.endswith("scene.yaml") and t.robot.scene.items
    for line in ("Let me take a look.", "Practising it first.", "Here goes."):
        assert line in said, said
    out = t.close(bv)
    assert out["looks"][0]["adopted"] and out["home_ok"] is not None
    log = json.loads(next((tmp_path / "data" / "a4").glob("*_live_real.json")).read_text())
    assert log["labels"] == {"obj_2": "white cube"} and log["out"]["looks"][0]["chosen"] == "obj_2"


def test_an_ambiguous_phrase_asks_and_nothing_moves(real, monkeypatch, tmp_path):
    arm, gate, open_ = real
    seen = []
    _canned(monkeypatch, seen=seen)
    _fake_arm_tools(monkeypatch)

    def decide(m):
        k = len([x for x in m if x["role"] == "assistant"])
        return [Decision("", "order", {"items": "box"}), Decision("", "fetch", {"item": "box"}),
                Decision("Which one: the one on my left or the one on my right?")][min(k, 2)]

    t, bv = open_(decide, SavedLooks(tmp_path / "eyes"))
    said = _say(bv, "Bin the box.")
    rc = _receipts(t)
    assert rc[-1].tool == "fetch" and rc[-1].status == "failed"
    assert "Ask the person which one" in rc[-1].say and "on my left" in rc[-1].say and "never guess" in rc[-1].say
    assert not arm.sent and not seen  # no rehearsal, no motion
    assert "which one" in said.lower()
    t.close(bv)


def test_a_stale_look_looks_again_before_the_next_pick(real, monkeypatch, tmp_path):
    arm, gate, open_ = real
    seen = []
    _canned(monkeypatch, seen=seen)
    _fake_arm_tools(monkeypatch)
    eyes = SavedLooks(tmp_path / "eyes")

    def decide(m):
        k = len([x for x in m if x["role"] == "assistant"])
        return [Decision("", "order", {"items": "white cube"}), Decision("", "fetch", {"item": "white cube"}),
                Decision("Done."), Decision("", "order", {"items": "white cube"}),
                Decision("", "pick", {"item": "obj_2"}), Decision("Got it.")][min(k, 5)]

    t, bv = open_(decide, eyes)
    _say(bv, "The white cube, please.")
    first = t.scene_path
    assert gate.last_motion_time() is not None and not t.look_status()["ok"]  # the arm moved after the look
    _say(bv, "Again, the white cube.")  # the same cube, put back by hand: a pick on a stale look
    assert len(eyes.phrases) == 2 and t.scene_path != first  # it looked again first
    assert [r.status for r in _receipts(t) if r.tool == "pick"] == ["done"]
    assert len(seen) == 2
    t.close(bv)


def test_a_failed_rehearsal_is_said_and_nothing_moves(real, monkeypatch, tmp_path):
    arm, gate, open_ = real
    _canned(monkeypatch, ok=False)
    moves = []
    _fake_arm_tools(monkeypatch, moves=moves)
    t, bv = open_(_fetch_cube, SavedLooks(tmp_path / "eyes"))
    _say(bv, "Put the white cube in the bin.")
    rc = _receipts(t)
    assert rc[-1].tool == "fetch" and rc[-1].status == "failed" and "rehearsal" in rc[-1].say
    assert "Nothing moved" in rc[-1].say and not moves and not arm.sent
    assert t.skills.rehearsals[-1]["ok"] is False and t.skills.rehearsals[-1]["on"] == "the eyes look"
    t.close(bv)


def test_a_pause_mid_look_holds_everything_then_it_looks_again(real, monkeypatch, tmp_path):
    """PAUSE while the eyes look: the look finishes, but the next step is refused (paused) and nothing
    moves; after RESUME the person asks again and the robot looks again (the paused look is suspect)."""
    arm, gate, open_ = real
    _canned(monkeypatch)
    moves = []
    _fake_arm_tools(monkeypatch, moves=moves)
    paused = {"on": False}
    holder = {}

    def during(e):
        if len(e.phrases) == 1:  # the first look: the operator presses PAUSE
            gate.pause("console PAUSE")
            paused["on"] = True
            holder["t"].on_system("pause")
            holder["t"].brain.cancel.set()  # (system_state.follow's cut)

    eyes = SavedLooks(tmp_path / "eyes", during=during)

    def decide(m):
        k = len([x for x in m if x["role"] == "assistant"])
        return [Decision("", "order", {"items": "white cube"}), Decision("", "fetch", {"item": "white cube"}),
                Decision("Okay."), Decision("", "fetch", {"item": "white cube"}), Decision("Done.")][min(k, 4)]

    t, bv = open_(decide, eyes)
    holder["t"] = t
    bv.blocked = lambda: "system PAUSE (console PAUSE)" if paused["on"] else None
    _say(bv, "Put the white cube in the bin.")
    assert not moves and not arm.sent  # paused: nothing moved
    assert t._paused_since_look
    gate.rearm()
    paused["on"] = False
    t.on_system("resume")
    _say(bv, "Go on, the white cube.")
    assert len(eyes.phrases) == 2  # looked again after the pause
    assert [m[0] for m in moves] == ["pick", "discard"]
    t.close(bv)


def test_a_pause_after_the_rehearsal_waits_then_looks_again(real, monkeypatch, tmp_path):
    """PAUSE while rehearsing: the arm waits for RESUME, then refuses to use the look from before the
    pause and looks again, once, by itself."""
    arm, gate, open_ = real
    holder, moves = {}, []

    def during():
        t = holder["t"]
        if len(t.skills.rehearsals) == 0:
            gate.pause("console PAUSE")
            t.on_system("pause")

            def resume():
                _wall_sleep(0.3)
                gate.rearm()
                t.on_system("resume")
            threading.Thread(target=resume, daemon=True).start()

    _canned(monkeypatch, during=during)
    _fake_arm_tools(monkeypatch, moves=moves)
    eyes = SavedLooks(tmp_path / "eyes")
    t, bv = open_(_fetch_cube, eyes)
    holder["t"] = t
    _say(bv, "Put the white cube in the bin.")
    assert len(eyes.phrases) == 2 and [m[0] for m in moves] == ["pick", "discard"]
    assert _receipts(t)[-1].status == "done"
    assert t.brain.tb.failed_picks == {}  # the refused start wasn't a failed pick
    t.close(bv)


def test_a_pause_mid_move_holds_and_resume_carries_on(real, monkeypatch, tmp_path):
    arm, gate, open_ = real
    _canned(monkeypatch)
    holder = {}

    def during_move(k):
        t = holder["t"]
        if k == 4 and t.skills.activity == "" and not holder.get("done"):
            holder["done"] = True
            gate.pause("console PAUSE")
            t.on_system("pause")
            t.brain.cancel.set()  # (the pause's cut: the system's, not the person's)

            def resume():
                _wall_sleep(0.3)
                gate.rearm()
                t.on_system("resume")
            threading.Thread(target=resume, daemon=True).start()

    _fake_arm_tools(monkeypatch, during_move=during_move)
    t, bv = open_(_fetch_cube, SavedLooks(tmp_path / "eyes"))
    holder["t"] = t
    _say(bv, "Put the white cube in the bin.")
    rc = _receipts(t)
    assert rc[-1].tool == "fetch" and rc[-1].status == "done", [(r.tool, r.status, r.say) for r in rc]
    assert t.robot.receipt()["stops"]  # the gate held it
    t.close(bv)


def test_stop_mid_move_takes_the_arm_out_of_service(real, monkeypatch, tmp_path):
    arm, gate, open_ = real
    _canned(monkeypatch)

    def during_move(k):
        if k == 3:
            gate.stop("console STOP")

    _fake_arm_tools(monkeypatch, during_move=during_move)

    def decide(m):
        k = len([x for x in m if x["role"] == "assistant"])
        return [Decision("", "order", {"items": "white cube"}), Decision("", "fetch", {"item": "white cube"}),
                Decision("", "fetch", {"item": "white cube"}), Decision("Stopped.")][min(k, 3)]

    t, bv = open_(decide, SavedLooks(tmp_path / "eyes"))
    _say(bv, "Put the white cube in the bin.")
    rc = _receipts(t)
    assert rc[1].status == "failed" and t.down and t.out["held_for_operator"]
    assert rc[2].status == "refused" and "out of service" in rc[2].say
    n = len(arm.sent)
    out = t.close(bv)
    assert "home_ok" not in out and len(arm.sent) == n  # no trip home after an operator stop


def test_stop_mid_look_ends_the_look_and_nothing_moves(real, monkeypatch, tmp_path):
    arm, gate, open_ = real
    _canned(monkeypatch)
    moves = []
    _fake_arm_tools(monkeypatch, moves=moves)

    def during(e):
        e.cancelled.wait(10)  # a long look, ended by close()

    t, bv = open_(_fetch_cube, SavedLooks(tmp_path / "eyes", during=during))
    threading.Thread(target=lambda: bv.stream and "".join(p or "" for p in bv.stream("The white cube.")),
                     daemon=True).start()
    for _ in range(100):
        if t.eyes.phrases:
            break
        _wall_sleep(0.05)
    out = t.close(bv, join_s=10)
    assert not moves and not arm.sent and out["looks"][0]["kind"] == "error"


def test_a_change_of_mind_mid_move_holds_the_arm(real, monkeypatch, tmp_path):
    """'Wait, not that!' while the arm reaches: it holds on the next tick, the fetch says stopped, the
    tube is off (a put-back isn't the rehearsed path), and the brain hears them out."""
    arm, gate, open_ = real
    _canned(monkeypatch)
    holder = {}

    def during_move(k):
        if k == 5 and not holder.get("done"):
            holder["done"] = True
            holder["t"].reflex.trip("the person said 'wait'")

    _fake_arm_tools(monkeypatch, during_move=during_move)

    def decide(m):
        k = len([x for x in m if x["role"] == "assistant"])
        return [Decision("", "order", {"items": "white cube"}), Decision("", "fetch", {"item": "white cube"}),
                Decision("Okay, I'll leave it.", "order", {"items": "nothing"}), Decision("Left it.")][min(k, 3)]

    t, bv = open_(decide, SavedLooks(tmp_path / "eyes"))
    holder["t"] = t
    t.skills.activity = "pick:reach:obj_2"  # (the stand-in pick doesn't set it: the reflex trips only while moving)
    _say(bv, "Put the white cube in the bin.")
    rc = _receipts(t)
    assert rc[-1].tool == "fetch" and rc[-1].status == "stopped", [(r.tool, r.status, r.say) for r in rc]
    assert t.robot.tube is None and t.reflex.held
    t.skills.activity = ""
    _say(bv, "Wait, not that one!")
    assert t.brain.tb.world.order.items == []
    t.close(bv)


def test_the_real_rehearsal_on_a_robot_day_look(real, monkeypatch, tmp_path):
    """The rehearsal itself (not canned) on the saved robot-day look, from the fake robot's pose."""
    arm, gate, open_ = real
    moves = []
    _fake_arm_tools(monkeypatch, moves=moves)
    t, bv = open_(_fetch_cube, SavedLooks(tmp_path / "eyes"))
    _say(bv, "Put the white cube in the bin.")
    reh = t.skills.rehearsals[-1]
    assert reh["item"] == "obj_2" and reh["on"] == "the eyes look"
    assert (reh["ok"] and moves) or (not reh["ok"] and not moves), reh
    t.close(bv)


# --- the twin with twin eyes -----------------------------------------------------------------------
def test_twin_eyes_label_the_twins_item(monkeypatch, tmp_path):
    monkeypatch.setattr(table_live, "DATA", tmp_path)
    monkeypatch.setenv("ROPLAY_DATA", str(tmp_path))
    picks = []
    from roplay.sim.skills import SimSkills

    def pick(self, obj, _again=True):
        picks.append((obj.object_id, obj.label))
        return self._rc("pick", "failed", "stand-in: not tried", self.r.now(), stage="close")

    monkeypatch.setattr(SimSkills, "pick", pick)

    def decide(m):
        k = len([x for x in m if x["role"] == "assistant"])
        return [Decision("", "order", {"items": "red can"}), Decision("", "fetch", {"item": "red can"}),
                Decision("Hm.")][min(k, 2)]

    t = TableLive.open(SCENE, "rookie", ScriptedDecider(decide), arm="twin", eyes="twin")
    bv = BrainVoice(t.brain, progress_after_s=1e9)
    _say(bv, "The red can, please.")
    assert t.labels == {"can_0": "red can"} and picks and picks[0] == ("can_0", "can")  # the kind for the arm
    assert list((tmp_path / "eyes").glob("*/scene.yaml"))
    t.close(bv)
