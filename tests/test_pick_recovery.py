"""Recovery after a failed pick is robot policy, not the persona's (12-06 review):

- the toolbox: a failed pick gets a fresh look and one more try for every persona; a refusal before
  anything moved ("plan") only when the skills have something new to try (another grip family, the
  other arm); taking the arm back to the start pose doesn't use the retry; never a third try;
- RehearsedSkills: a widened retry rehearses the other arm first, then this arm without the refused
  grip families;
- the live queue: an item that still doesn't go in is skipped, said plainly, and the order goes on;
- planning keeps a margin to the |j6| + |j7| rule; the eyes don't report the bin's contents as items on
  the table."""

from types import SimpleNamespace

import numpy as np
import pytest

from tests.test_three_in_a_row import TableFake, _brain, _decide, _meas, live  # noqa: F401 -- the fixture


class FailingFake(TableFake):
    """TableFake whose picks of `kind` fail with `stage` (status failed), `n` times; `widen` answers `wide`."""

    def __init__(self, meas, kind, stage="grasp", n=99, wide=None, data=None):
        super().__init__(meas)
        self.kind, self.stage, self.n, self.data = kind, stage, n, data or {}
        self.widened = []
        if wide is not None:
            self.widen = lambda label: self.widened.append(label) or wide

    def pick(self, obj):
        if obj.label == self.kind and self.n > 0:
            self.n -= 1
            self.calls.append(("pick", obj.object_id))
            return self._r("pick", f"Couldn't get {obj.object_id}.", "failed", stage=self.stage, data=dict(self.data))
        return super().pick(obj)


@pytest.mark.parametrize("persona", ["rookie", "burnout", "hothead"])
def test_a_failed_pick_is_looked_at_again_and_retried_once_for_every_persona(persona):
    from roplay.orchestrator.decider import Decision, ScriptedDecider
    from roplay.orchestrator.reflex import Ears
    from roplay.orchestrator.table_job import table_brain

    meas = _meas(("cube",))
    sk = FailingFake(meas, "cube", stage="grasp", n=1)
    tb = table_brain(meas, persona, sk, ScriptedDecider([Decision()]), Ears()).tb
    assert not tb.world.persona.behaviour.double_checks or persona == "rookie"
    tb.call("order", {"items": "cube"})
    r = tb.call("fetch", {"item": "cube"})
    assert r.status == "done", r.say
    assert [c[0] for c in sk.calls] == ["look", "pick", "look", "pick", "discard"]


def test_the_retry_is_once_then_the_failure_is_handed_back():
    meas = _meas(("cube",))
    sk = FailingFake(meas, "cube", stage="grasp")
    tb = _brain(meas, sk).tb
    tb.call("order", {"items": "cube"})
    r = tb.call("fetch", {"item": "cube"})
    assert r.status == "failed" and "pick" in r.say
    assert [c[0] for c in sk.calls].count("pick") == 2 and [c[0] for c in sk.calls].count("look") == 2


def test_a_refusal_is_retried_only_with_something_new_to_try():
    meas = _meas(("cube",))
    plain = FailingFake(meas, "cube", stage="plan")  # no widen(): the same choices would be refused again
    tb = _brain(meas, plain).tb
    tb.call("order", {"items": "cube"})
    assert tb.call("fetch", {"item": "cube"}).status == "failed"
    assert [c[0] for c in plain.calls] == ["look", "pick"]
    none_left = FailingFake(meas, "cube", stage="plan", wide=False)
    tb = _brain(meas, none_left).tb
    tb.call("order", {"items": "cube"})
    tb.call("fetch", {"item": "cube"})
    assert [c[0] for c in none_left.calls] == ["look", "pick"] and none_left.widened == ["cube"]
    wider = FailingFake(meas, "cube", stage="plan", n=1, wide=True)
    tb = _brain(meas, wider).tb
    tb.call("order", {"items": "cube"})
    assert tb.call("fetch", {"item": "cube"}).status == "done"
    assert [c[0] for c in wider.calls] == ["look", "pick", "look", "pick", "discard"]


def test_going_back_to_the_start_pose_does_not_use_up_the_retry():
    meas = _meas(("cube",))
    sk = FailingFake(meas, "cube", stage="look", n=2, data={"back_to_start": "back at the start pose"})
    tb = _brain(meas, sk).tb
    tb.call("order", {"items": "cube"})
    assert tb.call("fetch", {"item": "cube"}).status == "done"
    assert [c[0] for c in sk.calls].count("pick") == 3


# --- RehearsedSkills: what a widened retry rehearses ------------------------------------------------------
def _rehearsed():
    from roplay.runtime.g2.rehearsed import RehearsedSkills

    sk = RehearsedSkills.__new__(RehearsedSkills)  # (the bookkeeping only: no robot)
    sk.P = SimpleNamespace(arms={"left": None, "right": None})
    sk.arm_names = ["right"]
    sk.retry_arms = ["left", "right"]
    sk._refused, sk._widen = None, False
    sk.arm_fallback = False  # (the widened retry on its own; the same-look fallback: its own test below)
    return sk


def test_a_widened_retry_tries_the_other_arm_then_the_grips_not_tried():
    sk = _rehearsed()
    can = (0.75, 0.03)
    assert not sk.widen("can")  # nothing refused yet: nothing new
    assert sk._rehearsal_plans(can, ["side0"]) == [(["right"], ["side0"])]
    sk._note_refusal(can, ["right"], {"ok": False, "tries": [{"grip": "r:side50@+35~"}, {"grip": "r:topa"}]})
    assert sk._rehearsal_plans(can, ["side0"]) == [(["right"], ["side0"])]  # not widened unless asked
    assert sk.widen("the can")
    assert sk._rehearsal_plans((0.62, -0.2), []) == [(["right"], [])]  # another item: as ever
    plans = sk._rehearsal_plans((0.76, 0.04), ["side0"])  # the same one, seen a cm off on the fresh look
    assert plans == [(["left"], ["side0"]), (["right"], ["side0", "side50@+35", "topa"])]
    sk._note_refusal(can, ["left"], {"ok": True})
    assert sk._refused is None and not sk.widen("can")


def test_no_widened_retry_when_every_arm_and_many_grips_were_refused():
    from roplay.runtime.g2.rehearsed import GRIP_FAMILIES_MAX

    sk = _rehearsed()
    xy = (0.7, 0.0)
    sk._note_refusal(xy, ["left", "right"], {"ok": False, "tries": [{"grip": f"r:g{k}"} for k in range(GRIP_FAMILIES_MAX)]})
    assert not sk.widen("can")
    sk.retry_arms = ["right"]  # (a robot setup that keeps to one arm)
    sk._refused = None
    sk._note_refusal(xy, ["right"], {"ok": False, "tries": [{"grip": "r:topa"}]})
    assert sk.widen("can") and sk._rehearsal_plans(xy, []) == [(["right"], ["topa"])]


def test_the_other_arm_is_rehearsed_on_the_same_look_before_any_retry():
    sk = _rehearsed()
    sk.arm_fallback = True
    can = (0.75, 0.03)
    assert sk._rehearsal_plans(can, ["side0"]) == [(["right"], ["side0"]), (["left"], ["side0"])]
    sk._note_refusal(can, ["right"], {"ok": False, "tries": [{"grip": "r:topa"}]})
    sk._note_refusal(can, ["left"], {"ok": False, "tries": [{"grip": "l:side50"}]})
    assert sk.widen("can")  # every arm refused: a widened retry has only grip families left to try
    assert sk._rehearsal_plans(can, []) == [(["right"], ["side50", "topa"])]
    sk.retry_arms = ["right"]  # a setup that keeps to one arm: no fallback
    sk._widen = False
    assert sk._rehearsal_plans((0.6, -0.2), []) == [(["right"], [])]


# --- the live queue ---------------------------------------------------------------------------------------
def test_the_queue_skips_an_item_that_wont_come_and_goes_on(live, tmp_path, monkeypatch):  # noqa: F811
    import yaml

    from roplay.orchestrator.decider import ScriptedDecider
    from roplay.sim.skills import SimSkills
    from roplay.voice.brain_link import BrainVoice

    TableLive, moves, _ = live
    pick0 = SimSkills.pick

    def pick(self, obj, _again=True):
        if obj.label == "can":
            moves.append(("refused", obj.object_id))
            return self._rc("pick", "failed", "Not started: it's too close to the bin. Nothing moved.", self.r.now(),
                            stage="plan")
        return pick0(self, obj, _again)

    monkeypatch.setattr(SimSkills, "pick", pick)
    scene = tmp_path / "scene.yaml"
    scene.write_text(yaml.safe_dump(_meas().model_dump()))
    t = TableLive.open(str(scene), "burnout", ScriptedDecider(_decide("cube, can, sock roll")), arm="twin", eyes="twin",
                       readback=False)
    bv = BrainVoice(t.brain, progress_after_s=1e9)
    said = "".join(x or "" for x in bv.stream("Put the cube, the can and the sock roll in the bin."))
    bv._worker.join(120)
    assert [m[0] for m in moves] == ["pick", "discard", "refused", "pick", "discard"], moves
    q = t.out.get("queues") or []
    assert q and q[-1]["done"] == ["the cube", "the sock roll"] and q[-1]["skipped"] == ["the can"], q
    fetch = [s for s in t.brain.turns[-1].steps if s.decision.tool == "fetch"][0].receipt
    assert fetch.status == "failed" and "Couldn't get the can" in fetch.say and "too close to the bin" in fetch.say
    assert "couldn't get the can" in said.lower() and not t.brain.tb.world.order.served
    t.close(bv)


# --- planning's margin to the coupled wrist rule ----------------------------------------------------------
def test_planned_joint_paths_keep_a_margin_to_the_coupled_wrist_rule():
    from roplay.embodiment.profile import load_profile
    from roplay.motion.jointplan import COUPLED_MARGIN, COUPLED_MIN, coupled_rules

    P = load_profile("agibot_g2_omnipicker")
    names = list(P.arms["right"].joints)
    rule = next(r for r in P.safety_rules.sum_abs_max if all(j in names for j in r.joints))
    (idx, bound), = coupled_rules(P, names)
    assert abs(bound - (rule.max - COUPLED_MARGIN)) < 1e-12
    a = np.zeros(len(names))
    a[idx] = [1.0, rule.max - 1.0 - 0.004]  # an end parked 4 mm(rad) under the rule: its own level is allowed
    (_, b2), = coupled_rules(P, names, a, np.zeros(len(names)))
    assert abs(b2 - (rule.max - 0.004)) < 1e-9
    a[idx] = [1.0, rule.max - 1.0 + 0.01]  # an end over the rule: never above max - COUPLED_MIN
    (_, b3), = coupled_rules(P, names, a)
    assert abs(b3 - (rule.max - COUPLED_MIN)) < 1e-12


# --- the eyes: what lies in the bin isn't on the table ----------------------------------------------------
def test_the_bins_contents_are_not_items_on_the_table():
    from roplay.perception.eyes.objects import in_bin_rim
    from roplay.sim.tabletop import BinMeas

    b = BinMeas(x=1.0, y=-0.05, size=(0.39, 0.31, 0.115), z=0.766, yaw=0.0)
    assert in_bin_rim(b, 0.874, -0.133) and in_bin_rim(b, 1.0, -0.05)
    assert not in_bin_rim(b, 0.754, 0.03) and not in_bin_rim(b, 1.0, 0.12)
    turned = b.model_copy(update={"yaw": np.pi / 2})  # its long side across now
    assert in_bin_rim(turned, 1.0, 0.13) and not in_bin_rim(turned, 1.17, -0.05)
