"""The 12-12 pick fixes (docs/research/pick_fixes_1212.md): the squeeze by item, the holding term, the low drop in
the bin, the empty hand after the lift. Robot 12-12 11:36: a full can stopped at the first stall (2.3 mm of command
lag), slipped out at the lift and the run let go "over the bin" with an empty hand."""

import json
from pathlib import Path

import numpy as np
import pytest

SNAP = Path(__file__).resolve().parents[1] / "data" / "robot" / "snap_1130" / "pose_tf.json"


# --- 1. the squeeze ------------------------------------------------------------------------------------------------
def test_a_full_can_gets_a_firm_squeeze_an_empty_one_stays_at_the_stall():
    from roplay.motion.squeeze import RIGIDITY_MAX_M, drive, plan_squeeze, rigidity_of

    per_m, most = drive()
    assert 3e3 < per_m < 6e3 and 20 < most < 30  # the twin's drive: ~4.4 N/mm, 25 N at 3.75 N*m
    assert rigidity_of(["thing", "can"])[0] == "rigid"
    full = plan_squeeze(0.385 + 0.058, 0.4, "rigid")
    assert full.depth_m == pytest.approx(most / per_m, abs=1e-4) and full.capped_by == "drive"  # all the drive has
    assert full.force_n > 2.5 * 0.385 * 9.81 / (2 * 0.4)
    empty = plan_squeeze(0.015, 0.4, "rigid")
    assert empty.depth_m < 0.0005  # under the lag any stall already has: nothing more (a 6 mm squeeze dented one)
    assert plan_squeeze(0.385, 0.4, "deformable").depth_m == RIGIDITY_MAX_M["deformable"]
    assert rigidity_of(["sock roll"])[0] == "soft"
    assert plan_squeeze(0.09, 0.9, "soft").depth_m <= RIGIDITY_MAX_M["soft"]
    assert rigidity_of(["thing"])[0] == "deformable"  # nothing matched: as if it might give
    assert plan_squeeze(0.385, 0.4, "rigid", stall_m=0.008).depth_m <= 0.25 * 0.008 + 1e-9  # a thin item: never shut


class _Fingers:
    """A gripper on a rigid item `item_m` wide in the reading (it stops there), else it goes where it's told."""

    def __init__(self, item_m):
        from roplay.embodiment.profile import load_profile

        self.profile = load_profile("agibot_g2_omnipicker")
        self.spec = self.profile.end_effectors["left_tool"]
        self.item_m, self.cmd = item_m, self.spec.command_for_width(0.11)
        self.sent = []

    def command_end_effector(self, name, command):
        self.cmd = command[0]
        self.sent.append(self.spec.width_for_command(command[0]))

    def end_effector_state(self, name):
        class S:
            pass

        s = S()
        s.position = [self.spec.command_for_width(max(self.spec.width_for_command(self.cmd), self.item_m))]
        return s

    def wait(self, dt):
        pass


def test_the_gripper_squeezes_on_from_the_stall_by_the_depth_it_is_given():
    from roplay.embodiment.end_effector import ParallelGripper

    rob = _Fingers(0.0705)
    g = ParallelGripper(rob, "left_tool", rob.spec)
    g.grasp(0.0722, expect_m=0.0812)  # as on 12-12: stops at the first stall
    assert g.contact_m == pytest.approx(0.0705, abs=1e-4) and g.steps[-1][0] == pytest.approx(0.0682, abs=1e-4)
    rob = _Fingers(0.0705)
    g = ParallelGripper(rob, "left_tool", rob.spec)
    g.grasp(0.0722, expect_m=0.0812, squeeze_m=0.0056)
    assert g.contact_m == pytest.approx(0.0705, abs=1e-4)
    assert g.steps[-1][0] == pytest.approx(0.0705 - 0.0056, abs=1e-4)  # on from the stall, not from the last step
    assert g.is_holding()
    rob.item_m = 0.0  # the item gone: the fingers close onto the squeeze command
    assert not g.is_holding()


# --- 4. the empty hand after the lift -------------------------------------------------------------------------------
def _skills(mass=0.08):
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import BinMeas, ItemMeas, TableMeas, TabletopMeas, to_scene

    j = json.loads(SNAP.read_text())["joints"]
    joints = {k: v for k, v in j.items() if "_arm_" in k or "_body_" in k or "_head_" in k}
    meas = TabletopMeas(table=TableMeas(near_x=0.46, height=0.76), bin=BinMeas(x=0.70, y=-0.50, size=(0.36, 0.27, 0.11), z=0.76),
                        items=[ItemMeas(name="cube_0", kind="thing", shape="box", dims=[0.06, 0.06, 0.07], x=0.62,
                                        y=-0.12, yaw=0.3, mass=mass, aka=["toy block"])])
    r = SimRobot(scene=to_scene(meas), start_joints=joints, sensor_noise=False)
    sk = SimSkills(r, stationary=True, allow_torso=False, arms=["right"])
    sk.at = "table"
    obj = next(o for o in sk.look("table")[1] if o.object_id == "cube_0")
    return r, sk, obj


def test_the_pick_squeezes_by_the_item_and_drops_it_low_in_the_bin():
    from roplay.sim.rehearse import run_pick_place

    r, sk, obj = _skills()
    assert r.scene.items[0].rigidity == "rigid"  # (the library's "toy block": a cube)
    out = run_pick_place(r, sk, "cube_0")
    assert out["ok"], out.get("why")
    pk = out["pick"]["data"]
    assert pk["squeeze"]["rigidity"] == "rigid" and pk["squeeze"]["mass_kg"] == pytest.approx(0.08, abs=1e-3)
    steps = [e for e in out["grasp_log"] if e["kind"] == "grasp_steps"][-1]
    if pk["squeeze"].get("effort") is not None:  # effort mode (default, 12-14): squeezed to the item's effort
        assert steps["squeeze_effort"] == pytest.approx(pk["squeeze"]["effort"], abs=1e-3)
        assert steps["efforts"] and steps["efforts"][-1][1] >= 0.9 * pk["squeeze"]["effort"]
    else:
        assert steps["squeeze_m"] == pytest.approx(pk["squeeze"]["depth_m"], abs=1e-4)
    dr = out["drop"]["data"]
    b = r.venue.bin
    floor = float(r.d.body("bin").xpos[2]) + b.wall
    top = float(r.d.site("bin_opening").xpos[2])
    assert dr["spot"].split(":")[1].startswith(("low", "mid")), dr  # let go inside the bin, not at the opening
    assert dr["spot_xyz"][2] < top - 0.05, dr
    assert r.d.body("cube_0").xpos[2] < floor + 0.06  # and it is on the floor


def test_an_empty_hand_after_the_lift_is_a_miss_and_goes_home(monkeypatch):
    """The item stays on the table at the lift (the pads let go of it): the fingers close onto the command, the run
    stops at the top of the lift, opens, says it missed and goes home; nothing goes to the bin."""
    import roplay.sim.skills as SK
    from roplay.sim.rehearse import run_pick_place

    r, sk, obj = _skills()
    home = {j: v for j, v in zip(r.profile.arms["right"].joints, r.joint_positions(r.profile.arms["right"].joints))}
    real = SK.SimSkills._came_up_check

    def emptied(self, h):  # from the lift on, the fingers read as closed onto the close's command (on air)
        from roplay.embodiment.end_effector import ParallelGripper

        chk = real(self, h)
        cmd = self._grip_hold[3]
        monkeypatch.setattr(ParallelGripper, "width", lambda s: cmd)
        return chk

    monkeypatch.setattr(SK.SimSkills, "_came_up_check", emptied)
    out = run_pick_place(r, sk, "cube_0", home)
    assert not out["ok"]
    assert "Missed cube_0 at lift" in out["drop"]["say"], out["drop"]["say"]
    assert [e for e in r.log if e.kind == "lift_empty"]
    assert sk.held is None and out.get("home_ok") is True
    assert r.d.body("cube_0").xpos[1] > -0.3  # not carried to the bin


# --- 2. the holding term --------------------------------------------------------------------------------------------
def test_the_holding_term_prefers_the_centre_of_mass_for_a_heavy_item():
    from roplay.motion.grasp_search import Candidates, hold_cost

    class M:  # just what hold_cost reads off a model
        def __init__(self, mass):
            self.body_mass = np.array([0.0, mass])
            self.geom_friction = np.array([[0.4, 0.003, 0.002]])
            self.geom_bodyid = np.array([1])
            self.ngeom = 1

        def body(self, name):
            class B:
                id = 1
            return B()

    R = np.array([np.eye(3)] * 3)
    C = Candidates(["side0", "side0^20", "side0^40"], np.zeros(3, int), R, np.array([[0, 0, 0.0], [0, 0, 0.02], [0, 0, 0.04]]),
                   np.zeros(3), np.zeros(3, bool), np.array([0, 0.02, 0.04]), np.zeros(3, int), ["left"])
    heavy, info = hold_cost(M(0.385), "can", C, [0.0, 0.0, 0.0])
    light, _ = hold_cost(M(0.015), "can", C, [0.0, 0.0, 0.0])
    assert heavy[0] == 0.0 and heavy[0] < heavy[1] < heavy[2]
    assert heavy[2] > 0.5 and light[2] < 0.05  # a full can held 40 mm up costs as much as a reach margin; empty: nothing
    assert 0 < info["slip_share"] < 1


# --- the scorecard's follow-up (12-12): a gate stop in the drop names the grip ------------------------------------
def test_a_stop_during_the_drop_still_names_the_grip_so_the_next_try_runs(monkeypatch):
    """12-12 scorecard, clear bottle at L07: the gate stopped a drop at its release (a finger link on the bottle).
    The stop came out of the run as a bare "stopped" with no grip, so rehearse_grips took it for "no grip was even
    planned" and tried neither the drop at the bin's opening nor the next grip."""
    import roplay.sim.skills as SK
    from roplay.robot.interface import Interrupted
    from roplay.sim.rehearse import rehearse

    r, _, _ = _skills()

    def stopped(self, obj, *a, **k):
        raise Interrupted("rehearsal gate: touched: gripper_r_outer_link2|cube_0 -0 mm (needs 0) at discard:release", 0.0)

    monkeypatch.setattr(SK.SimSkills, "discard", stopped)
    j = json.loads(SNAP.read_text())["joints"]
    out = rehearse(r.scene, "cube_0", {k: v for k, v in j.items() if "_arm_" in k or "_body_" in k or "_head_" in k},
                   arms=["right"])
    assert not out["ok"] and "discard:release" in out["why"]
    assert out["pick"]["data"]["grip"], out.get("pick")  # the grip it ran with: the next try can avoid it


# --- the grip as a commanded force (sketch, off by default; not wired to the robot) -------------------------------
def test_force_mode_is_off_by_default_and_sizes_a_force_from_the_weight(monkeypatch):
    from types import SimpleNamespace

    from roplay.motion import squeeze as S

    monkeypatch.delenv("ROPLAY_GRIP_FORCE", raising=False)
    assert not S.force_mode()
    can = SimpleNamespace(mass=0.385, mass_std=0.058, friction=0.6, rigidity="rigid", kind="can", aka=[])
    assert S.for_item(can).force_cmd is None and S.for_item(can).depth_m > 0  # off: the lag-based squeeze, as now
    monkeypatch.setenv("ROPLAY_GRIP_FORCE", "1")
    f = S.for_item(can)
    assert f.depth_m == 0.0  # no squeeze past the stall: the drive holds the force
    assert f.mu == S.FORCE_MU  # the fitted band's low end, not the item's 0.6
    assert f.force_n == pytest.approx(4 * 0.443 * (9.81 + 2.0) / 0.8) and f.force_cmd == pytest.approx(f.force_n / 30, abs=1e-4)
    heavy = S.plan_force(0.55)  # the 0.55 kg bottle: more than the full scale asks
    assert heavy.force_n == S.FORCE_FULL_SCALE_N and heavy.capped_by == "force full scale" and heavy.force_cmd == 1.0
    cube = S.plan_force(0.08)
    assert cube.force_n == pytest.approx(4 * 0.08 * (9.81 + 2.0) / (2 * 0.40)) and 0 < cube.force_cmd < 0.25
    assert S.plan_force(0.015).force_n == S.FORCE_MIN_N  # an empty can: the floor, not ~1 N
