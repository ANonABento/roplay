"""The live social lanes (prototype, brain-live-social): the sorter, the interrupt lane's routing, the time warp,
the body lane's rule, the watcher's events. Fast: no twin except the time-warp test (a bare SimRobot, ~1 s)."""

from __future__ import annotations

import numpy as np
import pytest

from roplay.orchestrator.next.body_lane import DEFER, DROP, LAYER, PLAY, SUBSTITUTE, decide, load_body_policy
from roplay.orchestrator.next.interrupts import BrainEars, InterruptLane, load_settings
from roplay.orchestrator.next.soft_pause import GO, HALT, PAUSE, Command
from roplay.orchestrator.next.sorter import CHANGE, CHAT, STOP, UNSURE, first_decisive, sort, words_of
from roplay.orchestrator.reflex import Ears, ScriptedCustomer
from roplay.social.pose_source import PersonPose, PoseFrame
from roplay.social.watcher import BOWED, WAVED, Watcher

MENU = ["can", "sock roll"]


# --- sorter ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text,kind", [
    ("Stop!", STOP), ("Hold on, stop there.", STOP), ("Never mind, leave it.", STOP),
    ("Wait, I want something else.", CHANGE), ("Actually, the sock instead.", CHANGE), ("The can!", CHANGE),
    ("How was the weather today?", CHAT), ("Wait, how heavy is that can?", CHAT), ("Thank you so much.", CHAT),
])
def test_sorter_on_whole_lines(text, kind):
    assert first_decisive(words_of(text), MENU).kind == kind


def test_sorter_is_unsure_on_a_bare_hesitation_and_keeps_the_arm_slowed():
    v = sort("wait", final=False, menu=MENU)
    assert v.kind == UNSURE and v.pause


def test_sorter_stop_only_counts_at_the_start():
    assert sort("how far is the bus stop from here", final=True, menu=MENU).kind == CHAT


def test_chat_is_decided_after_a_few_words_not_at_the_end():
    v = first_decisive(words_of("How was the weather today at the beach?"), MENU)
    assert v.kind == CHAT and v.words == 3 and not v.final


# --- the interrupt lane -----------------------------------------------------------------------------------------
def _lane(mode: str, line: str, holding: bool = False, rule: str = "finish_current_first"):
    c = ScriptedCustomer([(1.0, line)], Ears())
    return InterruptLane(c, load_settings(mode), rule, MENU, holding=lambda: holding), c


def _run(lane, t_end: float, dt: float = 0.01):
    out = []
    t = 0.0
    while t <= t_end:
        cmd = lane.policy(t)
        out.append((round(t, 2), cmd.what))
        if cmd.what == HALT:
            break
        t += dt
    return out


def test_today_holds_at_the_voice():
    lane, _ = _lane("today", "How was the weather today?")
    out = _run(lane, 5.0)
    assert out[-1][1] == HALT and abs(out[-1][0] - 1.25) < 0.02


def test_pause_rules_pauses_then_resumes_on_chat():
    lane, _ = _lane("pause_rules", "How was the weather today?")
    out = dict(_run(lane, 5.0))
    assert out[1.1] == GO and out[1.3] == PAUSE
    v = lane.first("verdict")
    assert v is not None and "chat" in v.detail
    assert out[round(v.t + 0.01, 2)] == GO and HALT not in out.values()


def test_a_stop_halts_on_its_word():
    lane, _ = _lane("pause_rules", "Stop!")
    out = _run(lane, 5.0)
    assert out[-1][1] == HALT and out[-1][0] <= 1.0 + 0.61


def test_change_follows_the_persona_row():
    lane, _ = _lane("pause_rules", "Wait, I want the sock instead.", holding=True, rule="finish_current_first")
    assert HALT not in dict(_run(lane, 5.0)).values() and lane.first("continue") is not None
    lane, _ = _lane("pause_rules", "Wait, I want the sock instead.", holding=True, rule="stash_and_confirm")
    assert _run(lane, 5.0)[-1][1] == HALT


def test_the_brain_does_not_hear_chat_answered_beside_the_task():
    class Side:
        def __init__(self):
            self.queue, self.unsent, self.got = [], [], []

        def answer(self, line, now, doing):
            self.got.append(line.text)

        def tick(self, now):
            pass

    lane, c = _lane("pause_rules", "How was the weather today?")
    lane.side = Side()
    _run(lane, 5.0)
    ears = BrainEars(lane)
    assert lane.side.got == ["How was the weather today?"] and ears.take(10.0) == [] and not ears.pending()


# --- the time warp ----------------------------------------------------------------------------------------------
def test_time_warp_pauses_and_resumes_on_the_same_path():
    from roplay.orchestrator.next.soft_pause import TimeWarp
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import TableMeas, BinMeas, TabletopMeas, to_scene

    meas = TabletopMeas(table=TableMeas(near_x=0.5, height=0.75), bin=BinMeas(x=0.6, y=0.5, size=(0.2, 0.2, 0.1)))
    r = SimRobot(seed=0, scene=to_scene(meas, 0), sensor_noise=False)
    j = r.profile.arms["right"].joints[0]
    q0 = r.commanded_positions([j])[0]
    script = {"pause": (0.2, 0.9)}

    def policy(now):
        return Command(PAUSE) if script["pause"][0] <= now - t0 < script["pause"][1] else Command(GO)

    w = TimeWarp(r, policy, ramp_s=0.1)
    r.reflex = w
    t0 = r.now()
    n, step = 100, 0.002  # 100 ticks of 2 mrad: 1 s at full speed
    for k in range(1, n + 1):
        r.servo([j], [q0 + k * step])
    took = r.now() - t0
    assert w.paused_s > 0.5 and took > 1.5  # the pause and the ramps made it longer ...
    assert abs(r.commanded_positions([j])[0] - (q0 + n * step)) < 1e-9  # ... and it ended where the stream did
    assert all(0.0 <= s <= 1.0 for _, s in w.trace) and min(s for _, s in w.trace) == 0.0


# --- the body lane's rule ----------------------------------------------------------------------------------------
GESTURES = {"wave": ("head", "r_arm"), "nod": ("head",), "bow": ("torso", "head", "l_arm", "r_arm"),
            "bow_torso": ("torso", "head")}


def test_body_rule():
    P = load_body_policy()
    assert decide(P, GESTURES, "wave", (), False).verdict == PLAY
    d = decide(P, GESTURES, "wave", ("torso", "l_arm", "r_arm"), True)
    assert d.verdict == SUBSTITUTE and d.gesture == "nod"
    assert decide(P, GESTURES, "nod", ("torso", "l_arm", "r_arm"), True).verdict == LAYER
    assert decide(P, GESTURES, "bow", ("torso", "head", "l_arm", "r_arm"), True).verdict == DEFER
    assert decide(P, GESTURES, "dance", (), False).verdict == DROP


def test_busy_table_is_by_activity_prefix():
    P = load_body_policy()
    assert P.busy_parts("pick:reach:can_0") == ("torso", "l_arm", "r_arm")
    assert P.busy_parts("") == ()
    assert set(P.busy_parts("something:new")) == {"torso", "head", "l_arm", "r_arm"}  # unknown: whole body


# --- the watcher ---------------------------------------------------------------------------------------------------
def _person(nose_dy=-25.0, wrist=None, x=320.0, scale=1.0, hide=False):
    """A frontal stick person, shoulders at y 150, hips 87 px lower; nose_dy: the nose above (-) the shoulders."""
    if hide:
        return []
    s = scale
    kp = {"l_sho": (x + 25 * s, 150), "r_sho": (x - 25 * s, 150), "l_hip": (x + 15 * s, 150 + 87 * s),
          "r_hip": (x - 15 * s, 150 + 87 * s), "nose": (x, 150 + nose_dy * s), "l_wri": (x + 30 * s, 240),
          "r_wri": (x - 30 * s, 240)}
    if wrist is not None:
        kp["r_wri"] = wrist
    kp = {k: np.array(v, float) for k, v in kp.items()}
    return [PersonPose(kp, {k: 1.0 for k in kp}, 1.0)]


def _feed(w: Watcher, seq):
    ev = []
    for t, people in seq:
        ev += w.feed(PoseFrame(t, (640, 400), people))
    return [e for e in ev if e.accepted and e.kind in (BOWED, WAVED)]


def test_watcher_sees_a_bow_even_when_the_deep_part_is_lost():
    seq = [(k * 0.1, _person()) for k in range(20)]
    seq += [(2.0, _person(nose_dy=5)), (2.1, _person(hide=True)), (2.2, _person(hide=True)), (2.3, _person(hide=True)),
            (2.4, _person(nose_dy=10)), (2.5, _person(nose_dy=-20)), (2.6, _person())]
    ev = _feed(Watcher(), seq)
    assert [e.kind for e in ev] == [BOWED] and abs(ev[0].began - 2.0) < 1e-6


def test_watcher_sees_a_wave_but_not_a_hand_on_the_chest():
    up = (320 - 55.0, 140.0)  # out to the side, at the shoulder
    seq = [(k * 0.1, _person()) for k in range(15)] + [(1.5 + k * 0.1, _person(wrist=up)) for k in range(8)]
    assert [e.kind for e in _feed(Watcher(), seq)] == [WAVED]
    chest = (320 - 5.0, 150.0)  # raised but not out: a reach or a hand on the chest
    seq = [(k * 0.1, _person()) for k in range(15)] + [(1.5 + k * 0.1, _person(wrist=chest)) for k in range(8)]
    assert _feed(Watcher(), seq) == []


def test_watcher_cooldown_blocks_a_second_wave():
    up = (320 - 55.0, 140.0)
    seq = [(k * 0.1, _person()) for k in range(15)] + [(1.5 + k * 0.1, _person(wrist=up)) for k in range(30)]
    assert [e.kind for e in _feed(Watcher(), seq)] == [WAVED]


def test_side_talk_plays_a_gesture_written_inline_and_reads_the_activity_in_words():
    from roplay.orchestrator.decider import Decision
    from roplay.orchestrator.next.interrupts import SideTalk, doing_words
    from roplay.orchestrator.reflex import Line

    class Dec:
        def decide(self, msgs, tools):
            self.system = msgs[0]["content"]
            return Decision("Hi! `act(clip='wave')`")

    class Body:  # the body lane: its gestures are act's enum (a clip outside it is bad args)
        gestures = {"wave": None, "bow": None}

        def request(self, gesture, now, why=""):
            return type("V", (), {"verdict": "play"})()

    said, dec = [], Dec()
    st = SideTalk(dec, "Persona.", said.append, body=Body())
    st.answer(Line("Hi there!", 1.0), 2.0, "pick:reach:can_0")
    st.tick(10.0)
    assert said == ["Hi!"] and st.done[0].gesture == "wave" and st.done[0].gesture_verdict == "play"
    assert "You are busy: pick the can (step: reach)." in dec.system
    assert doing_words("discard:carry:sock_roll_0") == "discard the sock roll (step: carry)"
    assert doing_words("") == "a task" and doing_words("go_to:table") == "go to table"
    # (12-11) the speech rule: code is never said -- an unknown call, a gesture outside act's enum -- and never run
    for reply, words in (("Use `print(x)` here.", "Use here."), ("Hi! `act(clip='dance')`", "Hi!"),
                         ("Hi!\n\nact", "Hi!"), ("I'll act fast (promise)", "I'll act fast (promise)")):
        st2 = SideTalk(type("D", (), {"decide": lambda self, m, t, r=reply: Decision(r)})(), "P.", said.append,
                       body=Body())
        st2.answer(Line("Hm?", 1.0), 2.0, "")
        assert (st2.queue[0].said, st2.queue[0].gesture) == (words, ""), reply
