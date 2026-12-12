"""Fixes from the robot session of 12-12 17:00-17:11 (character controller, after M0):
A. a gesture queued behind another is rehearsed from a settled pose, and a start miss at play re-rehearses once;
B. a short misheard stop ("Soft.", "Soph.") stops a running job, ordinary short replies don't;
C. `act`'s clip argument says what `rest` is for (it was played as a filler). No robot: fakes only."""

import types

import pytest

from roplay.runtime.g2 import gesture_player as GP
from roplay.runtime.g2 import real_gestures as RGm
from roplay.voice.loop import is_stop, job_interrupt, sounds_like_stop
from tests.test_charctl_m0 import _Brain, _voice
from tests.test_social_session import CFG, brain_with

HEAD_J = "idx13_head_joint3"
NOD_TRAIL_RAD = 0.026  # robot 12-12 17:10: the head 26 mrad off its rehearsal's start right after the nod


# --- A. settle, then rehearse; one retry ------------------------------------------------------------------------------
class SettlingRobot:
    """The profile's joints on a clock that moves only by wait(); after a play the head trails its last command by
    NOD_TRAIL_RAD and closes it in `ticks` equal steps, one a wait()."""

    def __init__(self, ticks: int):
        from roplay.embodiment.profile import load_profile

        self.profile = load_profile("agibot_g2_omnipicker")
        self.t, self.ticks = 0.0, ticks
        self.q = {j: 0.0 for j in self.profile.joints}
        self.left, self.step = 0, 0.0

    def now(self):
        return self.t

    def wait(self, dt):
        self.t += dt
        if self.left > 0:
            self.q[HEAD_J] += self.step
            self.left -= 1

    def joint_positions(self, names):
        return [self.q[n] for n in names]

    def trail(self, cmd_end: float):
        """A play ended with the head commanded to `cmd_end`; it is NOD_TRAIL_RAD short and settles."""
        self.q[HEAD_J] = cmd_end - NOD_TRAIL_RAD
        self.left, self.step = self.ticks, NOD_TRAIL_RAD / self.ticks


@pytest.fixture
def rig(monkeypatch, tmp_path):
    def make(ticks=5, drift=None):
        robot = SettlingRobot(ticks)
        rehearsed, played = [], []
        cfg = {**GP.load_config(), "rest": True}
        tol = float(cfg["start_tol_rad"])

        def rehearse(manifest, meas, joints, klass):
            rehearsed.append(dict(joints))
            if drift is not None:
                drift(robot, len(rehearsed))
            return {"verdict": "pass"}, {"start": dict(joints)}

        def play(r, plan, cfg_, **kw):
            off = max(abs(r.q[j] - v) for j, v in plan.start.items())
            played.append(off)
            if off > tol:
                return {"ok": False, "moved": False, "why": f"refused before moving: {off * 1e3:.0f} mrad off",
                        "abort": {"kind": RGm.START_ABORT}}
            r.trail(plan.start[HEAD_J] + 0.1)  # the gesture moved the head; it trails its last command
            return {"ok": True, "moved": True}

        monkeypatch.setattr(GP, "speed_in_use", lambda r: {"mode": "near"})
        monkeypatch.setattr(GP, "rehearsed_speed", lambda *a: (None, None))
        monkeypatch.setattr(GP, "check_rehearsal", lambda *a, **k: [])
        monkeypatch.setattr(GP, "Plan", types.SimpleNamespace(
            of=lambda m, **kw: types.SimpleNamespace(names=list(m["start"]), start=m["start"])))
        monkeypatch.setattr(GP, "play", play)
        monkeypatch.setattr(GP, "write_record", lambda *a, **k: None)
        sk = types.SimpleNamespace(activity="", act=lambda clip: None, look_meas=None)
        scene = types.SimpleNamespace(table=True, model_dump=lambda mode: {"t": len(rehearsed)})  # (no cache hits)
        rg = RGm.RealGestures(robot, sk, tmp_path, scene=scene, cfg=cfg, rehearse=rehearse,
                              rest_pose=lambda: {HEAD_J: 1.0})
        rg.manifest_of = lambda name, joints=None: name
        return robot, rg, rehearsed, played

    return make


def test_a_gesture_queued_behind_another_is_rehearsed_from_the_settled_pose(rig):
    robot, rg, rehearsed, played = rig(ticks=5)
    assert rg.play("rest").status == "done"  # the first: nothing moved before it, no wait
    assert robot.t == 0.0
    end = robot.q[HEAD_J] + NOD_TRAIL_RAD  # where the head was commanded and is settling to
    rc = rg.play("rest")  # the next, at once: before the fix rehearsed from the head 26 mrad short
    assert rc.status == "done", rc.say
    assert abs(rehearsed[-1][HEAD_J] - end) < 1e-9 and played[-1] == 0.0 and len(rehearsed) == 2
    assert robot.t < rg.settle_timeout_s()  # it waited for the settling, not the whole bound


def test_the_settle_wait_is_bounded(rig):
    robot, rg, rehearsed, played = rig()
    rg.play("rest")
    robot.left, robot.step = 10 ** 6, 0.01  # a head that never settles (0.01 rad a tick: 0.13 rad/s)
    t0 = robot.t
    got = rg._settle_after_last()
    assert got is not None and not got["settled"] and got["joint"] == HEAD_J
    lead = float(robot.profile.lookahead.lead_s)
    assert rg.settle_timeout_s() <= robot.t - t0 < rg.settle_timeout_s() + lead + 1e-9


def test_a_start_miss_at_play_is_rehearsed_again_once_from_the_live_pose(rig):
    def drift(robot, n):  # the robot moves after the first rehearsal only
        if n == 1:
            robot.q[HEAD_J] += NOD_TRAIL_RAD

    robot, rg, rehearsed, played = rig(drift=drift)
    rc = rg.play("rest")
    assert rc.status == "done", rc.say
    assert len(rehearsed) == 2 and played[0] > 0.01 and played[1] == 0.0
    assert rehearsed[1][HEAD_J] == pytest.approx(rehearsed[0][HEAD_J] + NOD_TRAIL_RAD)
    assert [e["status"] for e in rg.log].count("retry") == 1


def test_only_one_retry(rig):
    def drift(robot, n):  # something keeps moving the robot
        robot.q[HEAD_J] += NOD_TRAIL_RAD

    robot, rg, rehearsed, played = rig(drift=drift)
    rc = rg.play("rest")
    assert rc.status == "refused" and len(rehearsed) == 1 + RGm.START_RETRIES == len(played)


# --- B. a misheard stop during a job -----------------------------------------------------------------------------------
MISHEARD_STOPS = ["Soft.", "Soph.", "Stopped.", "Stop."]  # robot 12-12 at 2 m ("Stop." heard as the first two)
NOT_STOPS = ["What's up?", "Yes.", "So.", "Sure.", "Soup.", "Stuff?", "Top.", "Okay.", "Sock.", "Song.", "Thanks.",
             "Hand.", "Sorry.", "Great.", "Shop."]


@pytest.mark.parametrize("text", MISHEARD_STOPS)
def test_a_short_misheard_stop_stops_a_job(text):
    assert sounds_like_stop(text) == "stop"
    assert job_interrupt(text) == "stop word"


@pytest.mark.parametrize("text", NOT_STOPS)
def test_ordinary_short_replies_do_not_sound_like_a_stop(text):
    assert sounds_like_stop(text) is None
    assert job_interrupt(text) is None


def test_no_is_still_a_job_interrupt_of_its_own_not_a_misheard_stop():
    assert sounds_like_stop("No.") is None and job_interrupt("No.") == "no"  # (12-08 decision, unchanged)


def test_a_misheard_stop_only_counts_while_a_job_runs():
    assert not is_stop("Soft.")  # plain conversation: a turn, answered
    assert sounds_like_stop("I like soft toys a lot") is None  # a sentence is judged by its words, as before
    assert job_interrupt("Soft", final=False) is None  # a partial may still grow ("Soft drink, please")


def test_soft_heard_during_a_gesture_holds_it():
    b = _Brain()
    bv = _voice(b)
    assert bv._cut_running("Soft.", "a new turn") and len(b.stopped) == 1
    b.gesture = None
    assert not bv._cut_running("Soft.", "a new turn")  # nothing runs: just a turn


# --- C. `rest` is no filler ------------------------------------------------------------------------------------------
def _act_schema(b):
    return next(s for s in b.tb.schemas() if s["function"]["name"] == "act")["function"]["parameters"]["properties"]


def test_the_act_schema_says_what_rest_is_for():
    b = brain_with(lambda m: None, gestures=("wave", "nod", "rest"))
    clip = _act_schema(b)["clip"]
    assert "rest" in clip["enum"] and CFG["rest_rule"] in clip["description"]
    assert "whenever you want to settle" not in b.system
    plain = brain_with(lambda m: None, gestures=("wave", "nod"))
    assert CFG["rest_rule"] not in _act_schema(plain)["clip"]["description"]


def test_the_rest_rule_is_one_short_line():
    assert "\n" not in CFG["rest_rule"] and len(CFG["rest_rule"]) < 120
