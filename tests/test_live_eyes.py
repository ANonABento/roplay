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
    # the wall clock stepped back since the capture (NTP): its age can't be told, so it isn't fresh
    v = check_look(str(d / "scene.yaml"), last_motion=lambda: None, now=time.time() - 60)
    assert not v["ok"] and "in the future" in v["why"]


def test_the_direct_pick_refuses_a_view_from_before_pause_and_rearm(tmp_path, monkeypatch):
    from roplay.runtime.g2 import motion_gate, pick_place

    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path))
    scene = tmp_path / "scene.yaml"
    scene.write_text("items: []\n")
    (tmp_path / "x_look").mkdir()
    (tmp_path / "x_look" / "look.json").write_text(json.dumps({"t": time.time() - 2}))
    (tmp_path / "raw").mkdir()
    capture = tmp_path / "raw" / "look.json"
    capture.write_text(json.dumps({"t": time.time() - 2}))
    args = types.SimpleNamespace(scene=str(scene), look_max_age=120.0)
    log = {}

    assert pick_place._fresh(args, log, "before_rehearsal")
    motion_gate.pause("console PAUSE")
    motion_gate.rearm()
    assert not pick_place._fresh(args, log, "after_rehearsal")
    assert "paused" in log["fresh_look"]["after_rehearsal"]["why"]

    capture.write_text(json.dumps({"t": time.time()}))
    assert pick_place._fresh(args, log, "new_look")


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
        t = TableLive.open(SCENE, "rookie", ScriptedDecider(decide), arm="real", eyes=eyes, readback=False)
        bv = BrainVoice(t.brain, progress_after_s=1e9)
        return t, bv

    return arm, gate, open_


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


class _NoEyes:
    """Eyes that see nothing: every look is counted."""

    def __init__(self):
        self.phrases = []

    def cancel(self):
        pass

    def look(self, phrase: str, **kw) -> LookResult:
        self.phrases.append(phrase)
        return LookResult("none", phrase, why="nothing like it on the table")


def test_a_pick_asked_for_while_the_gate_is_closed_is_refused_at_once(real, monkeypatch):
    """No START yet, or a STOP: said at once, with what the operator has to do. It used to look and rehearse
    (a minute), be refused at the last check, look and rehearse again, and count as a failed pick of the
    item -- and "press START" was the advice for a latched STOP too (it needs RESET)."""
    arm, gate, open_ = real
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
    assert eyes.phrases and set(eyes.phrases) == {"the white cube"} and r.status == "failed"
    assert len(t.out["gate_refusals"]) == 3 and len(arm.sent) == n
    t.close(bv)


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

    t = TableLive.open(SCENE, "rookie", ScriptedDecider(decide), arm="twin", eyes="twin", readback=False)
    bv = BrainVoice(t.brain, progress_after_s=1e9)
    _say(bv, "The red can, please.")
    assert t.labels == {"can_0": "red can"} and picks and picks[0] == ("can_0", "can")  # the kind for the arm
    assert list((tmp_path / "eyes").glob("*/scene.yaml"))
    t.close(bv)


# --- robot day 12-05: a refused pick, said plainly; the re-look the brain asked for; the record ------
def _canned_too_close(monkeypatch):
    """The rehearsal says no the way it did on 12-05: the gripper 10 mm from the bin while reaching."""
    from roplay.sim import rehearse as R

    def rehearse(meas, item, joints, **kw):
        v = {"stage": "pick:reach", "pair": "gripper_r_outer_link4|bin", "kind": "world", "dist_m": 0.010,
             "need_m": 0.020, "t": 1.2}
        return {"item": item, "ok": False, "why": "too close: gripper_r_outer_link4|bin 10 mm (needs 20) at pick:reach",
                "hits": [], "clearance": {"violations": [v]},
                "pick": {"status": "done", "say": "x", "data": {"grip": "top_0"}},
                "traj": {"hz": 25, "t": [0.0], "names": [], "q": [], "const": {n: joints[n] for n in sorted(joints)},
                         "stages": []}}

    monkeypatch.setattr(R, "rehearse", rehearse)


def test_a_refused_pick_says_why_plainly_and_a_relook_names_the_item(real, monkeypatch, tmp_path):
    """12-05 voice log: the rehearsal refused (gripper 10 mm from the bin); the brain heard only the
    technical line and said "I had a little trouble"; it then called look(place=table), the eyes found
    the cube, yet it said "I can't see a white cube" -- the look's receipt and the state block named
    only "obj_2". Now the refusal carries a plain reason + what the person can do, and every place the
    brain reads an item shows its label: "obj_2 (white cube)"."""
    arm, gate, open_ = real
    _canned_too_close(monkeypatch)
    moves = []
    _fake_arm_tools(monkeypatch, moves=moves)
    msgs = []

    def decide(m):
        msgs.append([dict(x) for x in m])
        k = len([x for x in m if x["role"] == "assistant"])
        return [Decision("Sure.", "order", {"items": "white cube"}), Decision("", "fetch", {"item": "white cube"}),
                Decision("", "look", {"place": "table"}), Decision("It's there.")][min(k, 3)]

    eyes = SavedLooks(tmp_path / "eyes")
    t, bv = open_(decide, eyes)
    _say(bv, "Put the white cube in the bin.")
    rc = _receipts(t)
    assert [(r.tool, r.status) for r in rc] == [("order", "done"), ("fetch", "failed"), ("look", "done")], \
        [(r.tool, r.say) for r in rc]
    fetch = rc[1]
    assert "Not started: it's too close to the bin" in fetch.say  # the plain reason first ...
    assert "Could you move it a little away from the bin, toward me?" in fetch.say  # ... and what they can do
    assert "Tell the person why" in fetch.say and "gripper_r_outer_link4|bin" in fetch.say  # (the detail last)
    assert not moves and not arm.sent
    # the re-look: a fresh look for the word it had, and the brain is told what it found, by name
    assert len(eyes.phrases) >= 2 and set(eyes.phrases) == {"the white cube"}  # (the Rookie also looks again in its fetch)
    assert "obj_2 (white cube)" in rc[2].say, rc[2].say
    last = [x for x in msgs[-1] if x["role"] == "tool"][-1]  # what the brain read after its look
    assert last["role"] == "tool" and "obj_2 (white cube)" in last["content"]
    assert "Known: " in last["content"] and "obj_2 (white cube) @ table" in last["content"]

    # the session record, written after each tool (before close): the receipts, the reason, the safety so far
    rec = json.loads(next((tmp_path / "data" / "a4").glob("*_live_real.json")).read_text())
    assert rec["closed"] is False and [r["tool"] for r in rec["receipts"]][-1] == "look"
    pick = next(r for r in rec["receipts"] if r["tool"] == "pick")
    assert pick["reason"]["near"] == "bin" and pick["reason"]["stage"] == "pick:reach"
    s = rec["safety_now"]
    assert s["violations"] == [] and "entries" in s and "clipped_ticks" in s and "stops" in s
    assert rec["rehearsals"][-1]["violations"][0]["pair"] == "gripper_r_outer_link4|bin"
    t.close(bv)
    rec = json.loads(next((tmp_path / "data" / "a4").glob("*_live_real.json")).read_text())
    assert rec["closed"] is True and "safety" in rec["out"]


def test_the_record_keeps_the_real_arms_safety_entries(real, monkeypatch, tmp_path):
    """A pick that moves: the record written after the tool has the safety receipt so far (checked
    commands, ticks) and the hand-off entries RealG2 logs (here: a join onto the new stream)."""
    arm, gate, open_ = real
    _canned(monkeypatch)
    _fake_arm_tools(monkeypatch)
    t, bv = open_(_fetch_cube, SavedLooks(tmp_path / "eyes"))
    t.robot._record("join", mrad=17.0, joint="idx67_arm_r_joint7")  # as servo() logs a hand-off glide
    _say(bv, "Put the white cube in the bin.")
    rec = json.loads(next((tmp_path / "data" / "a4").glob("*_live_real.json")).read_text())
    s = rec["safety_now"]
    assert s["commands_checked"] > 0 and s["ticks"] > 0 and s["speed_cap_rad_s"] <= 0.3 + 1e-9
    assert {"kind": "join", "mrad": 17.0, "joint": "idx67_arm_r_joint7"}.items() <= s["entries"][0].items()
    assert [r["tool"] for r in rec["receipts"]][-1] == "fetch" and rec["receipts"][-1]["status"] == "done"
    t.close(bv)


# --- the look started while the turn ends (prelook) ----------------------------------------------------
def _wait_for(cond, s=10.0):
    t_end = time.monotonic() + s
    while not cond() and time.monotonic() < t_end:
        _wall_sleep(0.02)
    return cond()


def _open_prefetching(decide, eyes):
    """The session as the voice runs it: the brain's decider prefetches (PrefetchDecider)."""
    from roplay.orchestrator.decider import PrefetchDecider

    t = TableLive.open(SCENE, "rookie", PrefetchDecider(ScriptedDecider(decide)), arm="real", eyes=eyes,
                       readback=False)
    return t, BrainVoice(t.brain, progress_after_s=1e9)


def test_the_look_starts_while_the_turn_ends_and_the_fetch_uses_it(real, monkeypatch, tmp_path):
    """The words so far name the cube: the prefetched decision (order white cube) starts the look at once;
    the final turn's fetch takes that look (one look in all) and the pick goes on it."""
    arm, gate, open_ = real
    seen, moves = [], []
    _canned(monkeypatch, seen=seen)
    _fake_arm_tools(monkeypatch, moves=moves)
    eyes = SavedLooks(tmp_path / "eyes")
    t, bv = _open_prefetching(_fetch_cube, eyes)
    bv.prepare("Put the white cube in the bin")
    assert _wait_for(lambda: eyes.n == 1 and t._pre is not None and t._pre["done"].is_set())
    _say(bv, "Put the white cube in the bin.")
    rc = _receipts(t)
    assert [(r.tool, r.status) for r in rc] == [("order", "done"), ("fetch", "done")], [(r.tool, r.say) for r in rc]
    assert eyes.phrases == ["the white cube"]  # the early look was the look
    assert seen == [("TabletopMeas", "obj_2")] and [m[0] for m in moves] == ["pick", "discard"]
    out = t.close(bv)
    early = out["early_looks"]
    assert len(early) == 1 and early[0]["used"] and early[0]["age_at_claim_s"] <= table_live.PRELOOK_MAX_AGE_S
    assert out["looks"][0]["early"]["used"] and out["looks"][0]["adopted"]


def test_an_early_look_for_another_item_or_too_old_is_not_used(real, monkeypatch, tmp_path):
    arm, gate, open_ = real
    _canned(monkeypatch)
    _fake_arm_tools(monkeypatch)
    eyes = SavedLooks(tmp_path / "eyes")
    t, bv = _open_prefetching(_fetch_cube, eyes)
    assert t.prelook("red box")  # the words so far named something else
    assert _wait_for(lambda: eyes.n == 1)
    _say(bv, "Put the white cube in the bin.")
    assert eyes.phrases == ["the red box", "the white cube"]  # looked again, for the cube
    assert t.out["early_looks"][0]["why_not"] == "it was for another item"
    t.close(bv)

    eyes = SavedLooks(tmp_path / "eyes2")
    t, bv = _open_prefetching(_fetch_cube, eyes)
    monkeypatch.setattr(table_live, "PRELOOK_MAX_AGE_S", 0.0)  # the turn took longer than the rule allows
    assert t.prelook("white cube") and _wait_for(lambda: eyes.n == 1)
    _say(bv, "Put the white cube in the bin.")
    assert eyes.phrases == ["the white cube", "the white cube"]
    assert "over 0 s" in t.out["early_looks"][0]["why_not"]
    t.close(bv)


def test_an_early_look_is_not_used_after_a_pause_or_a_move(real, monkeypatch, tmp_path):
    arm, gate, open_ = real
    _canned(monkeypatch)
    _fake_arm_tools(monkeypatch)
    eyes = SavedLooks(tmp_path / "eyes")
    t, bv = _open_prefetching(_fetch_cube, eyes)
    assert t.prelook("white cube") and _wait_for(lambda: eyes.n == 1)
    t.on_system("pause")
    t.on_system("resume")
    _say(bv, "Put the white cube in the bin.")
    assert len(eyes.phrases) == 2 and "paused" in t.out["early_looks"][0]["why_not"]
    t.close(bv)

    eyes = SavedLooks(tmp_path / "eyes2")
    t, bv = _open_prefetching(_fetch_cube, eyes)
    assert t.prelook("white cube") and _wait_for(lambda: eyes.n == 1)
    t.call("act", {"clip": "small_nod"})  # a tool that moves the robot
    _say(bv, "Put the white cube in the bin.")
    assert len(eyes.phrases) == 2 and "moved" in t.out["early_looks"][0]["why_not"]
    t.close(bv)


def test_no_early_look_while_holding_paused_or_already_looking(real, monkeypatch, tmp_path):
    arm, gate, open_ = real
    _canned(monkeypatch)
    _fake_arm_tools(monkeypatch)
    gate_look = threading.Event()
    eyes = SavedLooks(tmp_path / "eyes", during=lambda e: gate_look.wait(5))
    t, bv = _open_prefetching(_fetch_cube, eyes)
    t.reflex.paused_at = t.reflex.clock()
    assert not t.prelook("white cube")
    t.reflex.paused_at = None
    assert t.prelook("white cube")
    assert not t.prelook("white cube")  # one running
    assert not t.prelook("red box")  # the eyes are busy
    gate_look.set()
    assert _wait_for(lambda: t._pre["done"].is_set())
    t.brain.tb.world.holding = "obj_2"
    assert not t.prelook("red box")
    t.brain.tb.world.holding = None
    t.close(bv)


# --- the pick rehearsed while the read-back is said and answered (early rehearsal) --------------------------------
ORDER_CUBE = Decision("Sure.", "order", {"items": "white cube"})
FETCH_CUBE = Decision("", "fetch", {"item": "white cube"})
DONE = Decision("Done.")


def _open_rb(decide, eyes):
    """The session with the read-back on (the live default)."""
    t = TableLive.open(SCENE, "rookie", ScriptedDecider(decide), arm="real", eyes=eyes, readback=True)
    return t, BrainVoice(t.brain, progress_after_s=1e9)


def _early_done(t):
    return _wait_for(lambda: t._early is not None and t._early["done"].is_set())


def _read_back_with_early(t, bv, eyes, words="Put the white cube in the bin."):
    """The early look (the prefetch named the cube), then the request: the order is read back, and the pick
    rehearses on the early look while the read-back waits for its answer."""
    assert t.prelook("white cube") and _wait_for(lambda: t._pre is not None and t._pre["done"].is_set())
    said = _say(bv, words)
    assert "white cube" in said and t.brain.tb.readback.pending is not None, said
    assert _early_done(t)
    return t._early


def test_the_pick_rehearses_while_the_read_back_waits_and_the_yes_uses_it(real, monkeypatch, tmp_path):
    from tests.test_readback import by_turn

    arm, gate, open_ = real
    seen, moves = [], []
    _canned(monkeypatch, seen=seen)
    _fake_arm_tools(monkeypatch, moves=moves)
    eyes = SavedLooks(tmp_path / "eyes")
    t, bv = _open_rb(by_turn([ORDER_CUBE], [FETCH_CUBE, DONE]), eyes)
    n0 = len(arm.sent)
    ep = _read_back_with_early(t, bv, eyes)
    assert ep["plan"] is not None and ep["plan"].ok and ep["ask_n"] == 1 and ep["items"] == ["white cube"]
    assert seen == [("TabletopMeas", "obj_2")]  # rehearsed on the early look, before the yes
    assert len(arm.sent) == n0 and moves == []  # ... and nothing moved
    assert "yes wasn't" in t._early_why_not(ep, "white cube", ep["res"])  # (no yes yet: not usable)
    _say(bv, "Yes.")
    rc = _receipts(t)
    assert rc[-1].tool == "fetch" and rc[-1].status == "done", [(r.tool, r.say) for r in rc]
    assert seen == [("TabletopMeas", "obj_2")]  # the yes didn't rehearse again
    assert [m[0] for m in moves] == ["pick", "discard"] and moves[0][3] == "top_0"  # the early rehearsal's grip
    assert eyes.phrases == ["the white cube"]  # one look in all: the early one
    er = t.out["early_rehearsals"]
    assert len(er) == 1 and er[0]["used"] and er[0]["item"] == "obj_2"
    assert t.skills.rehearsals[-1].get("ready_plan")  # the pick held it to every input (ready_plans.mismatch)
    t.close(bv)


def test_an_early_rehearsal_is_thrown_away_when_something_moved(real, monkeypatch, tmp_path):
    from tests.test_readback import by_turn

    arm, gate, open_ = real
    seen, moves = [], []
    _canned(monkeypatch, seen=seen)
    _fake_arm_tools(monkeypatch, moves=moves)
    eyes = SavedLooks(tmp_path / "eyes")
    t, bv = _open_rb(by_turn([ORDER_CUBE], [FETCH_CUBE, DONE]), eyes)
    ep = _read_back_with_early(t, bv, eyes)
    t.call("act", {"clip": "small_nod"})  # a tool that may move the robot, while the read-back waits
    assert "moved" in t._early_why_not(ep, "white cube", ep["res"])
    _say(bv, "Yes.")
    assert len(eyes.phrases) == 2 and len(seen) == 2  # a fresh look and a fresh rehearsal, as before
    assert [m[0] for m in moves] == ["pick", "discard"] and not t.out.get("early_rehearsals")
    assert not t.skills.rehearsals[-1].get("ready_plan")
    t.close(bv)


def test_a_no_throws_the_early_rehearsal_away_and_the_next_read_back_rehearses_again(real, monkeypatch, tmp_path):
    from tests.test_readback import by_turn

    arm, gate, open_ = real
    seen, moves = [], []
    _canned(monkeypatch, seen=seen)
    _fake_arm_tools(monkeypatch, moves=moves)
    eyes = SavedLooks(tmp_path / "eyes")
    t, bv = _open_rb(by_turn([ORDER_CUBE], [DONE], [ORDER_CUBE], [FETCH_CUBE, DONE]), eyes)
    n0 = len(arm.sent)
    ep1 = _read_back_with_early(t, bv, eyes)
    _say(bv, "No.")
    assert t.brain.tb.readback.pending is None and t.brain.tb.world.order.items == []
    assert "yes wasn't" in t._early_why_not(ep1, "white cube", ep1["res"])  # a no: never used
    _say(bv, "Put the white cube in the bin.")  # the same order again: a new read-back, its own early rehearsal
    assert _wait_for(lambda: t._early is not ep1 and t._early is not None and t._early["done"].is_set())
    ep2 = t._early
    assert ep2["ask_n"] == 2 and len(seen) == 2 and len(arm.sent) == n0 and moves == []
    _say(bv, "Yes.")
    assert len(seen) == 2 and [m[0] for m in moves] == ["pick", "discard"]
    assert t.out["early_rehearsals"][0]["used"] and t._claimed_pre["early"] is ep2
    t.close(bv)


def test_an_early_rehearsal_is_not_used_when_the_order_names_another_item(real, monkeypatch, tmp_path):
    from tests.test_readback import by_turn

    arm, gate, open_ = real
    seen, moves = [], []
    _canned(monkeypatch, seen=seen)
    _fake_arm_tools(monkeypatch, moves=moves)
    eyes = SavedLooks(tmp_path / "eyes")
    t, bv = _open_rb(by_turn([ORDER_CUBE], [Decision("Got it.", "order", {"items": "red box"})],
                             [Decision("", "fetch", {"item": "red box"}), DONE]), eyes)
    n0 = len(arm.sent)
    _read_back_with_early(t, bv, eyes)
    _say(bv, "No, the red box.")  # a correction to another item: its read-back gets no early rehearsal on the cube
    assert t.brain.tb.readback.pending.items == ["red box"] and len(seen) == 1
    _say(bv, "Yes.")  # the fetch looks for the box (two could be it: asks), nothing rehearsed or moved
    assert eyes.phrases == ["the white cube", "the red box"] and len(seen) == 1
    assert len(arm.sent) == n0 and moves == [] and not t.out.get("early_rehearsals")
    t.close(bv)


def test_the_early_rehearsal_rule_item_look_words_pause(real, monkeypatch, tmp_path):
    """The look step's rule (`_early_why_not`), each part on its own; the pick's own input check after it."""
    import dataclasses

    from tests.test_readback import by_turn

    arm, gate, open_ = real
    seen, moves = [], []
    _canned(monkeypatch, seen=seen)
    _fake_arm_tools(monkeypatch, moves=moves)
    eyes = SavedLooks(tmp_path / "eyes")
    t, bv = _open_rb(by_turn([ORDER_CUBE], [FETCH_CUBE, DONE]), eyes)
    ep = _read_back_with_early(t, bv, eyes)
    res = ep["res"]
    rb = t.brain.tb.readback
    rb.confirmed, rb.confirmed_n = ["white cube"], ep["ask_n"]  # (as the yes to it leaves them)
    assert t._early_why_not(ep, "the white cube", res) is None
    assert t._early_why_not(ep, "red box", res) == "it was for another item"
    assert t._early_why_not(ep, "white cube", dataclasses.replace(res)) == "it was made on another look"
    scene0 = res.scene
    res.scene = scene0 + ".closer"
    assert "closer look" in t._early_why_not(ep, "white cube", res)
    res.scene = scene0
    rb.confirmed = ["white cube", "red box"]
    assert t._early_why_not(ep, "white cube", res) == "the order's words changed"
    rb.confirmed = ["white cube"]
    t.on_system("pause")
    t.on_system("resume")
    assert "paused" in t._early_why_not(ep, "white cube", res)
    rb.confirmed, rb.confirmed_n = [], None
    t.close(bv)


def test_the_pick_still_checks_every_input_of_an_early_rehearsal(real, monkeypatch, tmp_path):
    """The look step hands the early rehearsal over; the pick holds it to the inputs a rehearsal now would have
    (ready_plans.mismatch): the arm not where it was rehearsed from -> rehearsed afresh, then the pick."""
    from tests.test_readback import by_turn

    arm, gate, open_ = real
    seen, moves = [], []
    _canned(monkeypatch, seen=seen)
    _fake_arm_tools(monkeypatch, moves=moves)
    eyes = SavedLooks(tmp_path / "eyes")
    t, bv = _open_rb(by_turn([ORDER_CUBE], [FETCH_CUBE, DONE]), eyes)
    ep = _read_back_with_early(t, bv, eyes)
    j = next(iter(ep["plan"].inputs["joints"]))
    ep["plan"].inputs["joints"][j] += 0.05  # (as if the robot stood elsewhere when it was rehearsed)
    _say(bv, "Yes.")
    assert t.out["early_rehearsals"][0]["used"]  # handed over by the look step ...
    assert len(seen) == 2 and not t.skills.rehearsals[-1].get("ready_plan")  # ... refused by the pick: rehearsed afresh
    assert [m[0] for m in moves] == ["pick", "discard"]
    t.close(bv)


def test_a_look_back_only_after_the_yes_still_rehearses_before_the_pick(real, monkeypatch, tmp_path):
    """The look slower than the read-back and its answer (the Thor's): it comes back after the yes, before the fetch's
    look step claims it -- the early rehearsal starts then, for the order the person said yes to."""
    from tests.test_readback import by_turn

    arm, gate, open_ = real
    seen, moves = [], []
    _canned(monkeypatch, seen=seen)
    _fake_arm_tools(monkeypatch, moves=moves)
    eyes = SavedLooks(tmp_path / "eyes")
    t, bv = _open_rb(by_turn([ORDER_CUBE], [FETCH_CUBE, DONE]), eyes)
    monkeypatch.setenv(table_live.EARLY_ENV, "0")  # (nothing early while the read-back waits, in this test)
    assert t.prelook("white cube") and _wait_for(lambda: t._pre is not None and t._pre["done"].is_set())
    _say(bv, "Put the white cube in the bin.")
    rb = t.brain.tb.readback
    p = rb.pending
    assert t._early is None and seen == []
    rb.pending = None
    rb._confirm(list(p.items), p.n)  # the yes (as ReadBack.answer leaves it), the look just back
    monkeypatch.setenv(table_live.EARLY_ENV, "1")
    assert t._rehearse_early("the early look is back")
    assert _early_done(t) and t._early["ask_n"] == p.n and len(seen) == 1 and moves == []
    r = t.call("fetch", {"item": "white cube"})
    assert r.status == "done" and len(seen) == 1 and [m[0] for m in moves] == ["pick", "discard"]
    assert t.out["early_rehearsals"][0]["used"]
    t.close(bv)


def test_no_early_rehearsal_when_switched_off(real, monkeypatch, tmp_path):
    from tests.test_readback import by_turn

    arm, gate, open_ = real
    seen, moves = [], []
    _canned(monkeypatch, seen=seen)
    _fake_arm_tools(monkeypatch, moves=moves)
    monkeypatch.setenv(table_live.EARLY_ENV, "0")
    eyes = SavedLooks(tmp_path / "eyes")
    t, bv = _open_rb(by_turn([ORDER_CUBE], [FETCH_CUBE, DONE]), eyes)
    assert t.prelook("white cube") and _wait_for(lambda: t._pre is not None and t._pre["done"].is_set())
    _say(bv, "Put the white cube in the bin.")
    assert t._early is None and seen == []
    _say(bv, "Yes.")
    assert len(seen) == 1 and [m[0] for m in moves] == ["pick", "discard"] and eyes.phrases == ["the white cube"]
    t.close(bv)
