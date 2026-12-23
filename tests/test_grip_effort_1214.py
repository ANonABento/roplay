"""The squeeze to an effort (12-14 vendor teleop: the trigger closes fully, the drive pushes as hard as it can, settled
effort ~22.4; the full can, ball and bottle held at that; our 5.6 mm depth squeeze never lifted the full can).

roplay.motion.squeeze sizes a target effort from the item's weight band and rigidity; ParallelGripper.grasp closes on
past the stall until the settled effort reads it, fully closed for a target near the drive's hardest."""

import pytest

from roplay.embodiment.profile import load_profile

PROFILE = load_profile("agibot_g2_omnipicker")
FULL = 22.0


class _Pads:
    """Fingers that stall on an item of reading item_m; past it the effort grows k_per_m with the command's depth
    past contact and saturates at FULL (a drive pushing to a command it can't reach)."""

    def __init__(self, item_m, k_per_m=1500.0):
        self.spec = PROFILE.end_effectors["right_tool"]
        self.item_m, self.k = item_m, k_per_m
        self.cmd = self.spec.command_for_width(0.11)
        self.sent = []

    def command_end_effector(self, name, command):
        self.cmd = command[0]
        self.sent.append(self.spec.width_for_command(command[0]))

    def end_effector_state(self, name):
        class S:
            pass

        w_cmd = self.spec.width_for_command(self.cmd)
        s = S()
        s.position = [self.spec.command_for_width(max(w_cmd, self.item_m))]
        s.effort = [min(FULL, max(0.0, self.item_m - w_cmd) * self.k) if self.item_m > 0 else 0.5]
        return s

    def wait(self, dt):
        pass


def _grip(item_m, want, k=1500.0):
    from roplay.embodiment.end_effector import ParallelGripper

    rob = _Pads(item_m, k)
    g = ParallelGripper(rob, "right_tool", rob.spec)
    g.grasp(item_m + 0.002, expect_m=item_m + 0.004, squeeze_effort=want)
    return rob, g


def test_a_target_near_the_hardest_closes_fully_like_the_trigger():
    rob, g = _grip(0.063, 22.0)
    assert g.contact_m == pytest.approx(0.063, abs=1e-3)
    assert g.steps[-1][0] == 0.0 and g.efforts[-1] == (0.0, pytest.approx(FULL))
    assert g.is_holding()
    rob.item_m = 0.0  # the item slipped out: the fingers shut, not a hold
    assert not g.is_holding()


def test_a_lighter_target_closes_on_until_the_effort_reads_it():
    for k in (800.0, 1500.0, 4000.0):  # whatever the pads' stiffness: the effort it reads decides
        rob, g = _grip(0.070, 10.0, k)
        e = g.efforts[-1][1]
        assert e >= 0.9 * 10.0, (k, g.efforts)
        assert e < FULL - 1e-6 or k < 1000, (k, g.efforts)  # not slammed to the hardest
        assert len(g.efforts) <= 1 + g.EFFORT_STEPS
        assert g.is_holding()


def test_effort_targets_by_weight_and_rigidity():
    from roplay.motion import squeeze as S

    full_can = S.plan_squeeze(0.385 + 0.058, 0.4, "rigid", profile=PROFILE, end_effector="right_tool")
    assert full_can.effort == pytest.approx(FULL)  # needs more than the drive has: as hard as it can
    cube = S.plan_squeeze(0.08, 0.4, "rigid", profile=PROFILE, end_effector="right_tool")
    assert S.EFFORT_MIN <= cube.effort < 10.0
    empty = S.plan_squeeze(0.015, 0.4, "rigid", profile=PROFILE, end_effector="right_tool")
    assert empty.effort == S.EFFORT_MIN
    soft = S.plan_squeeze(0.385, 0.4, "soft", profile=PROFILE, end_effector="right_tool")
    assert soft.effort == pytest.approx(S.RIGIDITY_EFFORT_SHARE["soft"] * FULL)
    bottle = S.plan_squeeze(0.5, 0.4, "deformable", profile=PROFILE, end_effector="right_tool")
    assert bottle.effort == pytest.approx(FULL)  # the 12-14 teleop bottle held at full and wasn't hurt


def test_effort_mode_off_goes_back_to_the_depth(monkeypatch):
    from roplay.motion import squeeze as S

    monkeypatch.setenv("ROPLAY_GRIP_EFFORT", "0")
    sq = S.plan_squeeze(0.385, 0.4, "rigid", profile=PROFILE, end_effector="right_tool")
    assert sq.effort is None and sq.depth_m > 0


def test_the_real_miss_check_judges_the_stall_against_the_items_own_width():
    """12-14 refit: the red can's confirmed holds stalled 8-10 mm under the model's reading (66-67 mm on a 66-68 mm
    can): not misses on the robot any more; a stall ~20 mm inside the item still is. The twin keeps its rule."""
    from roplay.motion.grab import miss_allowance

    sig = 0.005
    want, width = 0.0761, 0.0679  # a 12-14 red can try: expected 76.1 mm, the eyes' width 67.9 mm
    assert want - 0.0663 <= miss_allowance(want, width, sig, real=True)  # got 66.3: a hold
    assert want - 0.0663 > miss_allowance(want, width, sig, real=False)  # (the twin's rule would have let go)
    assert want - 0.046 > miss_allowance(want, width, sig, real=True)  # 22 mm inside the can: a miss
