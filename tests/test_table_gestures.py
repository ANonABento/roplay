"""Demo 1 on the real arm (12-15): wave / nod / bow by voice in the cleanup session, one mover, and a brain that looks
before it says a named thing isn't there (roplay.voice.table_gestures, TableLive._one_mover, table_job.use_eyes)."""

import types
from pathlib import Path

import pytest

from roplay.orchestrator.decider import Decision, ScriptedDecider
from roplay.storage.schemas import Receipt
from tests.test_gesture_player import rig  # noqa: F401  (a RealG2 on the stubbed GDK, and its fixtures)
from tests.test_real_g2 import g2  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
SCENE = str(ROOT / "data" / "robot" / "a4" / "demo_table.yaml")


# --- the real skills never claim a clip they didn't play -------------------------------------------------------------
def test_a_clip_on_the_real_skills_is_refused_not_done():
    """Live 12-15: act(open_hand_present) -> "done in 0.0 s", "I just showed you my hand", nothing moved."""
    from roplay.runtime.g2.rehearsed import RehearsedSkills

    sk = object.__new__(RehearsedSkills)  # (only act: no robot needed)
    sk.r = types.SimpleNamespace(now=lambda: 1.0)
    r = sk.act("open_hand_present")
    assert r.status == "refused" and "Nothing moved" in r.say and "Don't say you did it" in r.say


# --- the scenario's skill set offers the session gestures -------------------------------------------------------------
def test_the_cleanup_skill_set_offers_wave_nod_and_bow_with_its_tools():
    from roplay import skillsets as S

    ss = S.SessionSet(S.scenario_side("cleanup", "/nonexistent")["allow"], list(S.SAFE_DEFAULT), "rookie", "cleanup")
    assert ss.gestures(["wave", "nod", "bow", "thinking", "rest", "gangnam"]) == ["wave", "nod", "bow"]
    assert ss.ok("tool:act") and ss.ok("tool:fetch") and ss.ok("tool:order")


# --- the table session with a gesture player (twin arm, a stand-in player) ----------------------------------------------
class FakeRG:
    """The surface table_gestures uses of RealGestures: cleared(), gestures {name: parts}, acts, log. `during` runs
    while a gesture "plays" (the skills' activity says so, as RealGestures._stream sets it)."""

    def __init__(self, skills, cleared=("wave", "nod", "bow", "thinking")):
        self.sk, self._cleared, self.log, self.played, self.during = skills, list(cleared), [], [], None
        self.gestures = {"wave": ("head", "r_arm"), "nod": ("head",), "bow": ("body", "head"), "thinking": ("r_arm",)}
        self.scenes = []
        rg = self

        class Acts:
            def act(self, clip):
                if clip in rg.gestures:
                    return rg.play(clip)
                return skills.act(clip)

            def __getattr__(self, n):
                return getattr(skills, n)
        self.acts = Acts()

    def cleared(self):
        return list(self._cleared)

    def play(self, clip):
        self.scenes.append(self.scene())
        prev, self.sk.activity = self.sk.activity, f"gesture:{clip}"
        try:
            if self.during is not None:
                self.during()
            self.played.append(clip)
        finally:
            self.sk.activity = prev
        return Receipt(tool="act", args={"clip": clip}, status="done", say=f"Did {clip}.")


def _table(monkeypatch, tmp_path, script, cleared=("wave", "nod", "bow", "thinking")):
    from tests.test_factory_bench import _twin_or_skip

    _twin_or_skip()
    from roplay import skillsets as S
    from roplay.voice import table_live
    from roplay.voice.table_live import TableLive

    monkeypatch.setattr(table_live, "DATA", tmp_path)
    t = TableLive.open(SCENE, "rookie", ScriptedDecider(script), arm="twin", readback=False)
    holder = {}

    def player(skills, robot, scene=None, head_owner=None, registry_dir=None):
        rg = FakeRG(skills, cleared)
        rg.scene = scene
        holder["rg"] = rg
        return rg
    ss = S.SessionSet(S.scenario_side("cleanup", str(tmp_path))["allow"], list(S.SAFE_DEFAULT), "rookie", "cleanup")
    out = t.attach_gestures(ss, player=player, cfg={"gestures": {"real_player": "x:y", "registry": str(tmp_path)},
                                                   "prerehearse": {"on": False}})
    return t, holder["rg"], out


def test_act_routes_to_the_gesture_player_and_only_offers_the_session_gestures(monkeypatch, tmp_path):
    t, rg, out = _table(monkeypatch, tmp_path, [
        Decision("Hi!", "act", {"clip": "wave"}, calls=[("act", {"clip": "wave"})]),
        Decision("Here.", "act", {"clip": "open hand present"}, calls=[("act", {"clip": "open hand present"})])])
    assert out == {"kind": "real", "names": ["wave", "nod", "bow"], "why": ""}  # thinking: not in the skill set
    tb = t.brain.tb
    assert tb.clips == ["wave", "nod", "bow"]
    assert "Gestures you can play with `act` on this robot: wave, nod, bow." in t.brain.system
    assert "Body clips you can play" not in t.brain.system  # the persona's factory clips are not offered
    t.brain.hear("Give us a wave!")
    assert rg.played == ["wave"]
    # the scene it is rehearsed in: the session's measured table (its items), never an empty one
    assert rg.scenes[0] is t.meas and rg.scenes[0].items
    t.brain.hear("Show me your hand.")
    r = [x for x in tb.log if x.tool == "act"][-1]
    assert r.status == "refused" and "No clip" in r.say and rg.played == ["wave"]  # nothing claimed, nothing moved


def test_a_pick_while_a_gesture_plays_is_refused_and_act_waits_for_a_free_arm(monkeypatch, tmp_path):
    t, rg, _ = _table(monkeypatch, tmp_path, [])
    got = {}

    def mid_gesture():  # a fetch and a look asked while the wave plays (any thread): neither starts
        got["fetch"] = t.call("fetch", {"item": "can"})
        got["look"] = t.call("look", {"place": "table"})
        got["act"] = t.call("act", {"clip": "nod"})
        got["order"] = t.call("order", {"items": "can"})  # moves nothing: fine
    rg.during = mid_gesture
    r = t.call("act", {"clip": "wave"})
    assert r.status == "done" and rg.played == ["wave"]
    assert got["fetch"].status == "refused" and "gesture is playing" in got["fetch"].say
    assert got["look"].status == "refused" and got["act"].status == "refused"
    assert got["order"].status == "done"
    assert not t.robot.entries("servo")  # the twin arm never moved
    # the other way round: a gesture asked while the arm works on the table is refused (no head gesture beside it)
    t.skills.activity = "pick:lift:can_0"
    r = t.call("act", {"clip": "nod"})
    assert r.status == "refused" and "arm is busy" in r.say and rg.played == ["wave"]
    t.skills.activity = ""
    # holding something: an arm gesture would swing it; a nod (head only) still plays
    t.brain.tb.world.holding = "can_0"
    assert t.call("act", {"clip": "wave"}).status == "refused"
    assert t.call("act", {"clip": "nod"}).status == "done" and rg.played == ["wave", "nod"]


def test_no_gesture_cleared_means_no_act_at_all(monkeypatch, tmp_path):
    t, rg, out = _table(monkeypatch, tmp_path, [], cleared=())
    assert out["names"] == [] and "act" not in t.brain.tb.specs and "cleared" in out["why"]
    assert "Gestures you can play" not in t.brain.system and "Body clips you can play" not in t.brain.system


def test_the_real_player_plays_a_table_sessions_nod_on_the_robot(monkeypatch, tmp_path, rig):
    """The real RealGestures (attach_real_gestures) on a RealG2 with a stub arm, attached to a twin table session:
    act('nod') from the brain's turn goes through TableLive's guard to the player, is rehearsed in the session's
    table and played (head rows sent); a fetch asked while it plays is refused."""
    from tests.test_factory_bench import _twin_or_skip

    _twin_or_skip()
    from roplay.runtime.g2 import gesture_player as GP
    from roplay.runtime.g2.real_gestures import attach_real_gestures, load_character_config
    from roplay.voice import table_live
    from roplay.voice.table_live import TableLive
    from tests.test_gesture_player import HEAD, R_ARM, _head_sent, _manifest
    from roplay.factory.planner.stages import write_manifest

    arm, _, gate, robot = rig
    d = tmp_path / "gestures"
    d.mkdir()
    write_manifest(d / "nod.yaml", _manifest(robot, "nod", HEAD, 2, 0.12, real_ok=True))
    write_manifest(d / "wave.yaml", _manifest(robot, "wave", HEAD + R_ARM, 9, 0.15, real_ok=False))
    monkeypatch.setattr(table_live, "DATA", tmp_path)
    t = TableLive.open(SCENE, "rookie", ScriptedDecider([Decision("Sure!", "act", {"clip": "nod"},
                                                                   calls=[("act", {"clip": "nod"})])]),
                       arm="twin", readback=False)
    seen = {}

    play = GP.play

    def playing(*a, **k):  # the player streaming the nod on the robot: a fetch asked now must not start
        seen["fetch"] = t.call("fetch", {"item": "can"})
        return play(*a, **k)
    monkeypatch.setattr(GP, "play", playing)

    def player(skills, _robot, **kw):  # the session's skills, the RealG2 rig as the robot
        # (clearance asked for, and no vendor library: only this registry's cleared nod)
        return attach_real_gestures(skills, robot, cfg={**GP.load_config(), "require_clearance": True},
                                    char_cfg={**load_character_config(), "library": {}}, **kw)
    out = t.attach_gestures(None, player=player, registry_dir=str(d), cfg={
        "gestures": {"real_player": "x:y", "registry": str(d)}, "prerehearse": {"on": False}})
    assert out["names"] == ["nod"]  # the wave is not cleared: never offered
    t.brain.hear("Nod if you can hear me.")
    r = [x for x in t.brain.tb.log if x.tool == "act"][-1]
    assert r.status == "done", r.say
    assert _head_sent(arm) and not [n for n, _ in arm.sent if n == R_ARM]
    assert seen["fetch"].status == "refused" and "gesture is playing" in seen["fetch"].say
    assert t.gestures.log[-1]["status"] == "done"




# --- the brain looks before it says a named thing isn't there (real eyes) ---------------------------------------------
def _brain(open_menu: bool, script):
    from roplay.orchestrator.reflex import Ears
    from roplay.orchestrator.readback_sim import _Skills, _table as table
    from roplay.orchestrator.table_job import table_brain, use_eyes

    b = table_brain(table(["can", "sock roll"]), "rookie", _Skills(), ScriptedDecider(script), Ears())
    if open_menu:  # what TableLive._use_eyes does with eyes in the loop
        b.tb.open_menu = True
        use_eyes(b)
    return b


def test_with_eyes_a_named_thing_is_ordered_not_denied_from_memory():
    """Live 12-15: "Can you pick up the ball next?" -> no call, "I can't see a ball on the table." With eyes, the
    harness nudges once and the brain orders it (the fetch's look decides); the prompt and state say why."""
    b = _brain(True, [Decision("I can't see a ball on the table."), Decision("Let me look.", "order", {"items": "ball"}),
                      Decision("")])
    assert "Your eyes, not your memory" in b.system and "isn't on the table, say so" not in b.system
    assert "Known is from your last look" in b._state()
    t = b.hear("Can you pick up the ball next?")
    assert any(c.startswith("order(") for c in t.calls), t.calls
    assert any("[harness] You haven't looked" in m["content"] for m in b.msgs if m["role"] == "user")


def test_with_eyes_a_look_that_found_nothing_may_be_relayed():
    b = _brain(True, [Decision("I looked, and I can't see a ball on the table.")])
    b.tb.log.append(Receipt(tool="fetch", args={"item": "ball"}, status="failed", stage="look",
                            say="I looked: I can't see 'the ball' on the table.", data={"look": "none"}))
    t = b.hear("Is the ball there?")
    assert t.calls == [] and not any("[harness]" in m["content"] for m in b.msgs if m["role"] == "user")


def test_the_twins_known_table_still_says_it_doesnt_see_a_banana():
    """table_bench `missing` (twin truth, closed menu): the denial stands, no nudge, no tool, nothing moves."""
    b = _brain(False, [Decision("I don't see a banana on the table.")])
    assert "isn't on the table, say so" in b.system and "Known is from your last look" not in b._state()
    t = b.hear("Put the banana in the bin.")
    assert t.calls == [] and t.said == ["I don't see a banana on the table."]


def test_the_scenario_rule_the_eyes_replace_is_still_there():
    """use_eyes swaps configs/scenarios/cleanup.yaml's 'say so' rule: a rewording there must come here too."""
    from roplay.orchestrator.table_job import MISSING_RULE
    from roplay.role import load_role

    assert MISSING_RULE in load_role("cleanup").rules
