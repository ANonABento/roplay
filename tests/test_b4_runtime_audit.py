"""Audit 12-08 batch B4 (runtime + safety): the runtime self-checks and the pinned safety constants.

- S7 / RT-21: a stale joint-state topic while the command moves -> gate STOP + StaleJoints (g2common.Servo);
- S4 / RT-50: RealG2.check_scene before a look's scene becomes the mirror; a placeholder bin is "absent";
- class-A constants named and pinned; duplicated numbers pinned equal to the profile (one source);
- class-B runtime numbers from the profile with provenance (contact watch, runtime checks, scene checks).
"""

import os
import sys
import time

import pytest

from roplay.embodiment.profile import load_profile
from tests.test_motion_gate import _Robot, gate, servo_mod  # noqa: F401  (fixtures)
from tests.test_real_g2 import R1, SCENE, _robot, g2  # noqa: F401  (fixture)

P = load_profile("agibot_g2_omnipicker")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --- S7: stale joint states --------------------------------------------------------------------------------------
class _Frozen(_Robot):
    """The joint-state topic stopped: commands are taken, the readings never change."""

    def joint_servo_control(self, req):
        self.sent.append(list(req.joint_positions))
        return 0


def test_stale_joint_states_while_moving_latch_stop(servo_mod):
    g2common, gate = servo_mod
    robot = _Frozen({"j": 0.0})
    s = g2common.Servo(robot, ["j"], max_vel=0.3, rate=100.0)
    assert s.stale_ticks() == 10  # 0.1 s at 100 Hz
    with pytest.raises(g2common.StaleJoints, match="joint states stale") as e:
        for _ in range(100):
            s.send([0.5])
    assert isinstance(e.value, g2common.MotionStopped)  # a stop: RealG2 lets go, nothing retreats on its own
    kind, why = gate.state()
    assert kind == "stop" and "stale" in why  # latched: a person looks
    assert len(robot.sent) <= 12  # caught within ~0.1 s of command travel (>= 10 mrad at 3 mrad/tick)


def test_frozen_readings_while_the_command_stands_still_are_fine(servo_mod):
    """At rest, or held by a PAUSE, the readings may repeat forever: only a moving command makes them stale."""
    g2common, gate = servo_mod
    robot = _Frozen({"j": 0.0})
    s = g2common.Servo(robot, ["j"], max_vel=0.3, rate=100.0)
    for _ in range(200):
        s.send([0.0])  # at rest
    gate.pause("console PAUSE")
    for _ in range(50):
        s.send([0.5])  # held: the command stays where the arm is
    assert gate.state() == ("pause", "console PAUSE")


def test_a_moving_arm_is_never_stale(servo_mod):
    g2common, gate = servo_mod
    robot = _Robot({"j": 0.0})  # follows one tick late, like the real arm
    s = g2common.Servo(robot, ["j"], max_vel=0.3, rate=100.0)
    for _ in range(300):
        s.send([0.5])
    assert gate.state() is None and s.frozen_max == 0


def test_a_few_repeated_readings_are_not_stale(servo_mod):
    """Single repeats (the HAL a tick late) happen on the robot: fewer than stale_ticks() in a row never trip."""
    g2common, gate = servo_mod
    robot = _Robot({"j": 0.0})
    s = g2common.Servo(robot, ["j"], max_vel=0.3, rate=100.0)
    real = g2common.positions
    held = {"q": None, "n": 0}

    def lagging(rb, names):  # every 5th tick the reading repeats for 3 ticks
        held["n"] += 1
        if held["n"] % 5 in (1, 2, 3) and held["q"] is not None:
            return held["q"]
        held["q"] = real(rb, names)
        return held["q"]

    g2common.positions = lagging
    try:
        for _ in range(300):
            s.send([0.8])
    finally:
        g2common.positions = real
    assert gate.state() is None


def test_realg2_takes_the_staleness_threshold_from_the_profile(g2):
    arm, real_g2, gate = g2
    from roplay.runtime.g2 import profile_extra

    r = _robot(real_g2, arm)
    assert r.stale_s == pytest.approx(0.10) == pytest.approx(profile_extra.stale_s(P))
    assert r.runtime_checks_source == "profile"
    q0 = r.commanded_positions([R1])[0]
    r.servo([R1], [q0 + 0.001])
    assert r._servo.stale_s == r.stale_s and r._servo.stale_travel == pytest.approx(0.01)
    r.end_servo()


def test_health_flags_fault_fields_it_does_not_know(servo_mod):
    """RT-22: a fault field a GDK update adds (non-zero *_error / *_estop) is unhealthy, not silently fine."""
    import types

    g2common, gate = servo_mod

    class R:
        def __init__(self, w):
            self.w = w

        def get_motion_control_status(self):
            return types.SimpleNamespace(error_code=0, error_msg="")

        def get_whole_body_status(self):
            return self.w

        def get_joint_states(self):
            return {"states": [{"name": "j", "position": 0.0, "error_code": 0}]}

    assert g2common.health(R({"left_arm_error": 0, "chassis_error": 0})) == []
    assert g2common.health(R({"lift_estop": 1})) == ["lift_estop=1"]
    assert g2common.health(R({"head_cam_error": 7, "left_arm_error": 2})) == ["left_arm_error=2", "head_cam_error=7"]


# --- S4: check_scene -------------------------------------------------------------------------------------------
def _scene(**change):
    """The demo table with changes: table=..., bin=..., items=[...] (TabletopMeas fields)."""
    from roplay.sim.tabletop import load, to_scene

    m = load(str(SCENE))
    if "table" in change:
        m = m.model_copy(update={"table": m.table.model_copy(update=change.pop("table"))})
    if "bin" in change:
        m = m.model_copy(update={"bin": m.bin.model_copy(update=change.pop("bin"))})
    if "item" in change:
        it = change.pop("item")
        m = m.model_copy(update={"items": [m.items[0].model_copy(update=it)] + list(m.items[1:])})
    return to_scene(m)


def test_a_good_look_is_adopted(g2):
    arm, real_g2, gate = g2
    r = _robot(real_g2, arm)
    rep = r.check_scene(_scene())
    assert rep["ok"] and rep["why"] is None and rep["bin_absent"] is None and rep["source"] == "profile", rep
    r.set_scene(_scene())
    assert r.bin_absent is None and r.entries("scene")[-1].data["bin"] == "seen"
    reach = r.arm_reach()
    assert set(reach) == {"left", "right"} and all(0.5 < rr < 1.5 for _, rr in reach.values())  # from the model


def test_a_placeholder_bin_is_absent_not_real(g2):
    """EYE-39 seen from the mirror: the eyes' 'none seen' stand-in (1 cm, 1.5 m away) is no bin."""
    arm, real_g2, gate = g2
    r = _robot(real_g2, arm)
    fake = {"x": 0.0, "y": -1.5, "size": (0.01, 0.01, 0.01), "z": 0.0, "bottom": None}
    rep = r.check_scene(_scene(bin=fake))
    assert not rep["ok"] and rep["why"] == "I can't see the bin" and "placeholder" in rep["bin_absent"]
    before = r.scene
    with pytest.raises(real_g2.SceneRejected, match="can't see the bin"):
        r.set_scene(_scene(bin=fake))
    assert r.scene is before  # the mirror keeps the last good look
    r.set_scene(_scene(bin=fake), need_bin=False)  # a look that doesn't need the bin: adopted, marked absent
    assert "placeholder" in r.bin_absent and r.entries("scene")[-1].data["bin"] == "absent"


@pytest.mark.parametrize("change, said", [
    ({"table": {"height": 1.6}}, "table top reads"),
    ({"table": {"height": 0.2}}, "table top reads"),
    ({"table": {"depth": 0.1}}, "a patch"),
    ({"table": {"near_x": 1.5}}, "near edge"),
    ({"item": {"x": 2.6}}, "off the table"),
])
def test_an_implausible_look_is_refused(g2, change, said):
    arm, real_g2, gate = g2
    r = _robot(real_g2, arm)
    rep = r.check_scene(_scene(**change))
    assert not rep["ok"] and said in rep["why"], rep


def test_an_item_beyond_reach_is_a_warning_not_a_refusal(g2):
    """12-09 user decision: far items on a real table are scenery, not wrong geometry; the planner checks the chosen one."""
    arm, real_g2, gate = g2
    r = _robot(real_g2, arm)
    rep = r.check_scene(_scene(table={"length": 6.0}, item={"y": 2.8}))
    assert rep["ok"] and any("beyond the arms' reach" in w for w in rep["warnings"]), rep


def _binned_meas(bin_absent: bool = False, name: str = "binned_0"):
    """12-15 robot day: the demo table with its bin beside the table (off the table's rectangle), and an item the
    session dropped in it carried into the look as RehearsedSkills._with_binned does (at the bin's centre)."""
    from roplay.sim.tabletop import ItemMeas, load

    m = load(str(SCENE))
    if bin_absent:  # the eyes' 'none seen' stand-in (EYE-39)
        b = m.bin.model_copy(update={"x": 0.0, "y": -1.5, "size": (0.01, 0.01, 0.01), "z": 0.0,
                                     "fit": {"absent": True, "how": "no bin seen"}})
    else:  # 15 cm past the table's right edge (y -0.8), on a stand as high as the table
        b = m.bin.model_copy(update={"x": 0.75, "y": -0.95, "size": (0.2, 0.2, 0.11), "z": 0.78})
    cube = ItemMeas(name=name, kind="cube", shape="box", dims=[0.05, 0.05, 0.05], x=0.75, y=-0.95, mass=0.1)
    return m.model_copy(update={"bin": b, "items": list(m.items) + [cube]})


def test_an_item_known_in_the_bin_does_not_block_a_look(g2):
    """12-15: after the first drop every look read 'binned_0 is 15 cm off the table it should stand on' and was
    refused. An item known to be in the bin stands on the bin's floor: never judged against the table."""
    from roplay.sim.tabletop import to_scene

    arm, real_g2, gate = g2
    r = _robot(real_g2, arm)
    sc = to_scene(_binned_meas())
    rep = r.check_scene(sc)
    assert rep["ok"] and not any("binned_0" in p for p in rep["problems"] + rep["warnings"]), rep
    it = next(i for i in sc.items if i.name == "binned_0")
    b = sc.venue.bin
    assert it.pos[2] == pytest.approx(b.z + b.wall + 0.025 + 0.001)  # on the bin's floor, not at the table top
    r.set_scene(sc)  # adopted as the mirror
    # the same item, 15 cm off the table, seen by the eyes (not known in the bin): still refused
    rep = r.check_scene(to_scene(_binned_meas(name="obj_9")))
    assert not rep["ok"] and "obj_9 is 15 cm off the table it should stand on" in rep["why"], rep


def test_an_item_known_in_the_bin_with_no_bin_seen_does_not_block_a_look(g2):
    """12-15: no bin in the look: the binned item is left out of the look's scene (the session still knows it is in
    the bin) -- only the bin itself is a question, and only when the job needs one."""
    from roplay.sim.tabletop import to_scene

    arm, real_g2, gate = g2
    r = _robot(real_g2, arm)
    sc = to_scene(_binned_meas(bin_absent=True))
    assert "binned_0" not in [i.name for i in sc.items] and len(sc.items) == 2
    rep = r.check_scene(sc, need_bin=False)
    assert rep["ok"] and rep["bin_absent"], rep
    rep = r.check_scene(sc, need_bin=True)
    assert rep["problems"] == ["I can't see the bin"], rep  # (the bin, not binned_0)


def test_an_item_known_in_the_bin_never_moves_the_bin_or_a_table_item():
    """resolve_overlaps fixes the eyes' fits; a binned item is where it was let go, no fit: the bin's wall isn't
    pulled back for it (straddling the rim), nor is a table item pushed off it."""
    from roplay.sim.tabletop import ItemMeas, load, resolve_overlaps

    m = load(str(SCENE))
    b = m.bin
    rim = ItemMeas(name="binned_0", kind="cube", shape="box", dims=[0.05, 0.05, 0.05], x=b.x, y=b.y + b.size[1] / 2,
                   mass=0.1)
    near = ItemMeas(name="binned_1", kind="cube", shape="box", dims=[0.05, 0.05, 0.05], x=0.62, y=-0.15, mass=0.1)
    out, said = resolve_overlaps(m.model_copy(update={"items": list(m.items) + [rim, near]}))
    assert (out.bin.x, out.bin.y, out.bin.size) == (b.x, b.y, b.size) and not said, said
    assert [(i.x, i.y) for i in out.items] == [(i.x, i.y) for i in m.items] + [(rim.x, rim.y), (0.62, -0.15)]


def test_a_look_older_than_the_last_motion_or_too_old_is_refused(g2):
    arm, real_g2, gate = g2
    r = _robot(real_g2, arm)
    t = time.time()
    assert r.check_scene(_scene(), taken_at=t + 1)["ok"]  # (after the arm's last motion record)
    gate.active("test", force=True)  # the arm moved just now
    assert "older than the arm's last motion" in r.check_scene(_scene(), taken_at=t - 1)["why"]
    assert "old (max" in r.check_scene(_scene(), taken_at=t - 3600)["why"]


def test_a_table_jump_between_looks_warns(g2):
    arm, real_g2, gate = g2
    r = _robot(real_g2, arm)
    r.set_scene(_scene())
    rep = r.check_scene(_scene(table={"height": 0.83}))
    assert rep["ok"] and any("table moved" in w for w in rep["warnings"])


# --- class A: named, one place, pinned ------------------------------------------------------------------------
def test_realg2_safety_constants_pinned():
    from roplay.runtime.g2 import real_g2 as R

    assert R.SPEED_TOL == 0.01  # never more: a 1.02 x cap step is refused (test_real_g2 refuses 1.5 x)
    assert R.TORSO_HOLD_TOL == 0.002
    assert (R.JOIN_MAX_RAD, R.JOIN_FRAC) == (0.05, 0.5)
    assert R.TUBE_RAD_MAX == 0.10 and R.TUBE_RAD <= R.TUBE_RAD_MAX
    assert {"HalRefused", "OutOfRange", "MotionOwned", "MotionStopped", "SafetyViolation", "StaleJoints"} <= set(R.NO_RECOVER)
    assert not hasattr(R, "WATCHDOG_S")  # the dead copy is gone: the profile's control.watchdog_gap_s
    assert R.tick_risk_s(P) == pytest.approx(P.control.watchdog_gap_s - 1 / P.control.joint_servo_rate_hz)
    assert R.TICK_RISK_S == pytest.approx(R.tick_risk_s(P))


def test_link_share_leaves_room_under_the_speed_tolerance():
    """RT-36: a planned tick (LINK_SHARE of the link limit) must pass the robot's check (1 + SPEED_TOL) with room."""
    from roplay.robot.speed_cap import LINK_SHARE
    from roplay.runtime.g2.real_g2 import SPEED_TOL

    assert LINK_SHARE < 1.0 < 1.0 + SPEED_TOL
    assert LINK_SHARE == 0.98


def test_the_tube_only_tightens(capsys):
    from roplay.runtime.g2.real_g2 import TUBE_RAD_MAX, tube_rad_from_env

    assert tube_rad_from_env({}) == TUBE_RAD_MAX
    assert tube_rad_from_env({"ROPLAY_TUBE_RAD": "0.05"}) == 0.05
    for wide in ("0.2", "5", "-1", "0", "nan", "wide"):
        assert tube_rad_from_env({"ROPLAY_TUBE_RAD": wide}) == TUBE_RAD_MAX
    assert "refused" in capsys.readouterr().err


def test_set_tube_never_widens(g2):
    arm, real_g2, gate = g2
    r = _robot(real_g2, arm)
    r.set_tube({"names": [R1], "q": [[0.0]], "const": {}}, rad=0.5)
    assert r.tube["rad"] == real_g2.TUBE_RAD_MAX
    r.set_tube({"names": [R1], "q": [[0.0]], "const": {}}, rad=0.02)
    assert r.tube["rad"] == 0.02


def test_servo_constants_pinned_and_resume_eases_in_from_the_floor(servo_mod, monkeypatch):
    """RT-08/09: the RESUME ease-in: the first step after RESUME is RESUME_STEP_FLOOR of the cap, full by RESUME_RAMP_S."""
    g2common, gate = servo_mod
    S = g2common.Servo
    assert (S.RESUME_RAMP_S, S.REANCHOR_RAD, S.REFUSE_RAD, S.PROBE_S) == (0.3, 0.02, 0.10, 0.6)
    assert S.RESUME_STEP_FLOOR == 0.05 and S.HAL_PERIOD_FACTOR == 1.2
    assert (S.STALE_S, S.STALE_TRAVEL_RAD) == (0.10, 0.01)
    monkeypatch.setattr(S, "MAX_VEL", 1.0)
    robot = _Robot({"j": 0.0})
    s = S(robot, ["j"], max_vel=1.0, rate=1000.0)  # 1 mrad / tick
    for _ in range(5):
        s.send([0.5])
    gate.pause("console")
    s.send([0.5])
    gate.rearm()
    a = robot.sent[-1][0]
    s.send([0.5])
    assert robot.sent[-1][0] - a == pytest.approx(0.05 * 0.001, rel=0.3)  # 5 % of the step, then it ramps


def test_standalone_copies_equal_the_profile():
    """Numbers the flat Thor scripts carry in code (no profile there) stay equal to the profile's (one source)."""
    from roplay.runtime.g2 import arm_lookahead as LA, profile_extra, servo_rt

    sys.path.insert(0, os.path.join(ROOT, "roplay", "runtime", "g2"))
    try:
        import g2math
    finally:
        sys.path.pop(0)
    assert servo_rt.GAP_WATCHDOG_S == P.control.watchdog_gap_s  # RT-25
    assert g2math.NEAR_VEL == P.control.max_joint_vel_rad_s and g2math.LIMIT_MARGIN == P.control.limit_margin_rad
    # RT-28/29: one arm lag -- the stop model's, the lookahead lead and the standalone default
    assert P.speed_caps.tracking_lag_s == P.lookahead.lead_s == LA.TAU_UNIFORM
    for j, v in P.lookahead.lead_per_joint_s.items():  # RT-27: the profile's per-joint leads = the code's fits
        assert LA.TAU_FIT[j] == v
    # S7: the standalone Servo's stale window (g2common.Servo.STALE_S 0.10 s / STALE_TRAVEL_RAD, pinned in
    # test_servo_constants_pinned...) = the profile's; and the code defaults = the profile (a profile without the
    # section gets the same checks)
    rc, _ = profile_extra.section(P, "runtime_checks")
    assert profile_extra.stale_s(P) == pytest.approx(0.10) and rc["joint_state_stale_travel_rad"] == 0.01
    for name in ("runtime_checks", "scene_checks", "contact_watch"):
        got, src = profile_extra.section(P, name)
        assert src == "profile"
        for k, v in profile_extra.DEFAULTS[name].items():
            if k != "provenance":
                assert tuple(got[k]) == tuple(v) if isinstance(v, tuple) else got[k] == v, (name, k)


def test_gripper_width_map_is_consistent_within_the_ruler():
    """MOT-24 / SIM-60 (not changed: a measurement decision): max_width_m vs open_command x m_per_unit differ by
    2.25 mm, inside the ~5 mm ruler accuracy the 150 mm/rad fit came from. Wider than that = a typo."""
    for ee in P.end_effectors.values():
        assert abs(ee.max_width_m - abs(ee.open_command * ee.m_per_unit)) <= 0.005


def test_operator_link_speed_comment_says_it_was_set_deliberately():
    """RT-33 / SIM-57: the value is the user's choice (12-08: 1.0, raised 12-14: 1.5); the comment must not say it is unset."""
    txt = open(os.path.join(ROOT, "configs", "robots", "agibot_g2_omnipicker.yaml")).read()
    block = txt[txt.index("# The link-point limit under the operator-only"):txt.index("operator_link_speed_m_s:")]
    assert "NOT SET on purpose" not in block and "DELIBERATELY BY THE USER on 12-08" in block
    assert "BY THE USER on 12-14" in block
    assert P.speed_caps.operator_link_speed_m_s == 1.5


# --- class B: the contact watch's thresholds from the profile (logging only) -----------------------------------
def test_contact_thresholds_come_from_the_profile_with_provenance():
    from roplay.runtime.g2 import contact_watch

    t = contact_watch.thresholds(P, env={})
    assert (t["track_rad"], t["torque_nm"], t["n_ticks"]) == (0.10, 6.0, 3)
    assert t["torque_skip"] == ["body_joint"]
    assert t["source"] == "profile" and "12-15 fit" in t["provenance"] and "logging only" in t["provenance"]
    # the code defaults equal the profile's (a profile without the section gets the same checks)
    d = contact_watch.thresholds(None, env={})
    assert (d["track_rad"], d["torque_nm"], d["n_ticks"], d["torque_skip"]) == (0.10, 6.0, 3, ["body_joint"])
    o = contact_watch.thresholds(P, env={"ROPLAY_CONTACT_TRACK_RAD": "0.05"})
    assert o["track_rad"] == 0.05 and "env ROPLAY_CONTACT_TRACK_RAD" in o["source"]


def test_realg2_contact_watch_uses_the_profile_and_stays_logging_only(g2):
    arm, real_g2, gate = g2
    r = _robot(real_g2, arm)
    assert r.contact is not None and r.contact.limits["source"] == "profile"
    s = r.contact.summary()
    assert s["logging_only"] is True and "logging only" in s["thresholds"]["provenance"]
    assert s["thresholds"]["torque_skip"] == ["body_joint"]
    assert "skipped_frac" in s


# --- RT-55: where_words ----------------------------------------------------------------------------------------
def test_where_words_measures_from_the_nearest_candidate(tmp_path):
    import yaml

    from roplay.runtime.g2.eyes_look import where_words

    p = tmp_path / "scene.yaml"
    items = [{"name": "far", "x": 0.80, "y": 0.0, "shape": "box", "dims": [0.05, 0.05, 0.05]},
             {"name": "near", "x": 0.55, "y": 0.02, "shape": "box", "dims": [0.05, 0.05, 0.05]},
             {"name": "mid", "x": 0.65, "y": -0.02, "shape": "box", "dims": [0.05, 0.05, 0.05]}]
    p.write_text(yaml.safe_dump({"items": items}))
    w = where_words(str(p), ["far", "near", "mid"])  # the far one first: the bug measured from it (15 cm)
    assert w == ["the one furthest away", "the nearest one", "the one 10 cm further back than the nearest"]
    wide = [dict(i, y=i["y"] * 4, dims=[0.12, 0.12, 0.1]) for i in items]  # 16 cm apart sideways, 12 cm wide items
    p.write_text(yaml.safe_dump({"items": wide}))
    assert where_words(str(p), ["far", "near", "mid"])[0] == "the one in the middle"
