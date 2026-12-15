"""Stance choice: picks a lean / base shift only when needed, stays stable, and the real IK agrees."""

import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mink")
from roplay.sim.g2_model import G2_SRC  # noqa: E402

pytestmark = pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")

from roplay.embodiment import load_profile  # noqa: E402
from roplay.motion.stance import (  # noqa: E402
    BASE_JOINTS, GripOption, StanceChooser, Waypoint, pick_options, shift_point, verify_in_scene)

P = load_profile("agibot_g2_omnipicker")


@pytest.fixture(scope="module")
def chooser():
    from roplay.sim.g2_model import load_model

    m = load_model().compile()
    return StanceChooser(P, m)  # the full cached maps (built once, ~2.5 min, in data/reach/)


def _ready():
    from roplay.sim.view import READY

    return READY


def test_wheel_footprint_and_upright_balance(chooser):
    poly = chooser.support
    assert len(poly) == 4  # four wheels
    assert poly[:, 0].min() < 0 < poly[:, 0].max() and poly[:, 1].min() < 0 < poly[:, 1].max()
    assert chooser.com_margin_at({}, _ready()) > 0.10


def test_leaning_and_payload_eat_into_the_balance(chooser):
    up = chooser.com_margin_at({}, _ready(), "right", payload=0.0)
    lean = chooser.com_margin_at({P.groups["body"][1]: 0.5}, _ready(), "right", payload=0.0)
    heavy = chooser.com_margin_at({P.groups["body"][1]: 0.5}, _ready(), "right", payload=5.0)
    assert lean < up and heavy < lean


def test_easy_target_keeps_the_current_stance(chooser):
    opts = [GripOption([Waypoint(np.array([0.5, -0.25, 0.75]), None)])]
    st = chooser.choose(opts, arm_q=_ready())
    assert not st.moved and st.shift == (0.0, 0.0, 0.0) and st.score > 0.45


def test_far_target_gets_a_lean_or_shift_and_stays_stable(chooser):
    far = np.array([0.88, -0.25, 0.72])  # past the upright reach
    up = StanceChooser(P, chooser.m, maps=chooser.maps, torso_joints=[])
    opts = pick_options(far)
    assert up.choose(opts, arm_q=_ready(), allow_base=False).score == 0.0
    st = chooser.choose(opts, arm_q=_ready())
    assert st.moved and st.score > 0.45
    assert st.com_margin >= chooser.com_margin
    lo_hi = [P.safe_range(j) for j in st.torso]
    assert all(lo <= v <= hi for v, (lo, hi) in zip(st.torso.values(), lo_hi, strict=True))


def test_unstable_stances_are_refused(chooser):
    strict = StanceChooser(P, chooser.m, maps=chooser.maps, com_margin=0.5)  # nothing can be that safe
    st = strict.choose(pick_options(np.array([0.85, -0.2, 0.72])), arm_q=_ready(), iters=3)
    assert st.notes and "centre of mass" in st.notes[0]


def test_base_shift_respects_the_venue(chooser):
    from roplay.sim.venue import load_venue

    v = load_venue("demo_booth")
    stand = v.stations["fries"].stand
    st = chooser.choose(pick_options(np.array([0.9, -0.45, 0.72])), arm_q=_ready(), venue=v,
                        base_pose=(stand.x, stand.y, stand.yaw))
    c, s = math.cos(stand.yaw), math.sin(stand.yaw)
    wx, wy = stand.x + c * st.shift[0] - s * st.shift[1], stand.y + s * st.shift[0] + c * st.shift[1]
    assert float(v.clearance(wx, wy)) >= min(float(v.clearance(stand.x, stand.y)), 0.40) - 1e-3


def test_shift_point_round_trip():
    p = np.array([0.7, -0.2, 0.8])
    q = shift_point(p, (0.1, -0.05, 0.3))
    c, s = math.cos(0.3), math.sin(0.3)
    back = np.array([c * q[0] - s * q[1] + 0.1, s * q[0] + c * q[1] - 0.05, q[2]])
    assert np.allclose(back, p)


def test_grab_planner_on_the_demo_booth(chooser):
    """Grips from each item's SkillPackage, adapted to its size: ghost-gripper prefilter +
    stance + real IK find plans for most items in the booth."""
    from roplay.motion.stance import GrabPlanner
    from roplay.sim.scene import build as build_scene, item_extents
    from roplay.skills import load_library

    lib = load_library()

    scene, m, d = build_scene(0, "demo_booth", start="counter")
    mujoco.mj_forward(m, d)
    gp = GrabPlanner(P, m, chooser)
    ok = 0
    items = [i for i in scene.items if i.graspable]
    for it in items:
        st = scene.venue.stations[it.station]
        bp = (st.stand.x, st.stand.y, st.stand.yaw)
        q = d.qpos.copy()
        for n, v in zip(BASE_JOINTS, bp, strict=True):
            q[m.jnt_qposadr[m.joint(n).id]] = v
        for n, v in _ready().items():
            q[m.jnt_qposadr[m.joint(n).id]] = v
        cyl = it.shape == "cylinder"
        r = gp.plan(q, it.name, d.body(it.name).xpos.copy(), 0.0, 0.0, None if cyl else it.yaw, bp, scene.venue,
                    arm_q=_ready(), skill=lib[it.skill], extents=item_extents(it))
        if r.ok:
            ok += 1
            assert r.stance.com_margin >= chooser.com_margin and len(r.check.q) == 3
            assert r.option.width <= r.grip_width - 0.02  # fingers open wider than the item
    assert ok >= len(items) - 2, f"{ok}/{len(items)}"


def test_sim_robot_picks_up_a_far_item():
    """End to end in SimRobot from where it really docked: plan, shift, lean, reach, grasp, lift."""
    from roplay.motion.grab import grab
    from roplay.motion.stance import GrabPlanner
    from roplay.sim.robot import SimRobot
    from roplay.sim.scene import item_extents
    from roplay.skills import load_library
    from roplay.skills.adapt import retrieve

    r = SimRobot(0, "demo_booth", start="counter")
    it = next(i for i in r.scene.items if i.name == "fry_carton_0")
    start = {i.name: r.d.body(i.name).xpos.copy() for i in r.scene.items}
    r.go_to_station(it.station)
    bp = r.base_pose()
    arm_q = {j: v for a in P.arms for j, v in zip(P.arms[a].joints, r.joint_positions(P.arms[a].joints), strict=True)}
    gp = GrabPlanner(P, r.m)
    skill = retrieve(load_library(), it.kind)  # looked up by the item's label, not wired by name
    assert skill.skill_id == "pick_fry_carton"
    plan = gp.plan(r.d.qpos.copy(), it.name, r.d.body(it.name).xpos.copy(), 0.0, 0.0, it.yaw,
                   bp, r.venue, arm_q=arm_q, skill=skill, extents=item_extents(it))
    assert plan.ok, plan.notes
    z0 = r.d.body(it.name).xpos[2]
    out = grab(r, gp.iks, plan.stance, plan.option, plan.check, bp, float(r.d.body(P.base_frame).xpos[2]),
               plan.option.width, item=(it.name,), gripper_open_m=plan.grip_width, sync=lambda: r.d.qpos)
    r.advance(1.0)
    assert out["holding"] and r.d.body(it.name).xpos[2] - z0 > 0.08
    assert not [n for n, p in start.items() if n != it.name and np.linalg.norm(r.d.body(n).xpos - p) > 0.01]
    assert not r.health() and not r.entries("bump")


def test_lean_keeps_both_hands_still_and_touches_nothing():
    from roplay.motion import ArmIK
    from roplay.motion.grab import lean_holding_hands
    from roplay.sim.robot import SimRobot

    r = SimRobot(0, "demo_booth", start="counter")
    r.go_to_station("drinks")
    iks = {a: ArmIK(P, r.m, a) for a in P.arms}
    before = {}
    for a, ik in iks.items():
        ik.sync(r.d.qpos)
        before[a] = ik.fk()[0]
    hip = P.groups["body"][1]
    lean_holding_hands(r, iks, {hip: 0.4}, sync_qpos=r.d.qpos)
    r.advance(0.5)
    assert r._q(hip) == pytest.approx(0.4, abs=0.01)
    for a, ik in iks.items():
        ik.sync(r.d.qpos)
        assert np.linalg.norm(ik.fk()[0] - before[a]) < 0.015, a
    assert not r.health() and not r.bumps() and not r.entries("bump")


def test_shift_base_is_a_small_redock():
    from roplay.robot import SafetyViolation
    from roplay.sim.robot import SimRobot

    r = SimRobot(0, "demo_booth", start="counter")
    r.go_to_station("drinks")
    x0, y0, yaw0 = r.base_pose()
    r.shift_base(0.0, 0.05, 0.0)  # 5 cm to the robot's left
    x1, y1, _ = r.base_pose()
    left = (-math.sin(yaw0) * (x1 - x0) + math.cos(yaw0) * (y1 - y0))
    assert left == pytest.approx(0.05, abs=0.03)
    with pytest.raises(SafetyViolation):
        r.shift_base(0.8, 0.0, 0.0)


def test_a_free_arm_held_out_is_brought_in_before_the_base_turns_under_it():
    """Demo 2 (2026-12-05): a left-arm pick at the drinks table turned the base 0.3 rad with the free
    right hand at the ready pose over the table -- it swept a cup off, or ended wedged behind it with
    no way to fold for the drive. A base shift always checks the arm that rides along: one that
    wouldn't stay clear is tucked (carry pose) first."""
    from roplay.motion import ArmIK
    from roplay.motion.stance import Stance, _rides_clear
    from roplay.runtime.navigation.posture import carry_pose
    from roplay.sim.robot import SimRobot

    r = SimRobot(0, "demo_booth", start="counter")
    r.go_to_station("drinks")  # arrives with both arms at the ready pose, hands over the table
    iks = {a: ArmIK(P, r.m, a) for a in P.arms}
    for ik in iks.values():
        ik.sync(r.d.qpos)
    st = Stance(arm="left", torso={}, shift=(0.06, -0.026, -0.307), option=0, score=1.0, com_margin=0.1, cost=0.0)
    tucked = {j: v for j, v in carry_pose(P).q.items() if j in iks["right"].joints}
    assert not _rides_clear(iks["right"], r.d.qpos, st, r.base_pose())
    assert _rides_clear(iks["right"], r.d.qpos, st, r.base_pose(), tucked)
    here = np.asarray(iks["left"].fk(frame="base")[0])  # a waypoint the left hand reaches from the turned base
    chk = verify_in_scene(iks, r.d.qpos.copy(), st, GripOption([Waypoint(here)]), r.base_pose(), grip_width=None)
    assert chk.ok and chk.tuck.get("right") == tucked


def _demo_far_item(seed: int = 1, item: str = "paper_cup_0", torso: bool = True):
    """The A3 bench's demo table, the robot in its real crouch, right arm, base fixed."""
    from roplay.runtime.g2.pick_place import SNAPSHOT, _snapshot_joints
    from roplay.sim.grasp_bench import demo_table
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import to_scene

    start = _snapshot_joints(SNAPSHOT)
    r = SimRobot(scene=to_scene(demo_table(seed, start)), start_joints=start, sensor_noise=False)
    sk = SimSkills(r, stationary=True, allow_torso=torso, arms=["right"])
    sk.at = "table"
    obj = next(o for o in sk.look("table")[1] if o.object_id == item)
    ex = obj.extents
    return sk, sk.gp.plan(r.d.qpos.copy(), obj.object_id, np.array(obj.pose[:3]), ex[2], min(ex[0], ex[1]), None,
                          r.base_pose(), r.venue, arm_q=sk._arm_q(), torso_now=sk._torso_q())


def test_far_item_on_the_demo_table_needs_a_lean_and_gets_a_small_one():
    """A3: a cup 0.87 m out, behind another cup: from the fixed crouch no grip reaches it; with the
    torso free the whole-body IK finds a lean (small, the arm does what it can first) and every
    line of the grab rehearses. (Was paper_cup_0: the bench put it 27 mm into the bin's wall, and the
    twin's physics shot it out to where only a lean reached it; now it stays where placed, the bin's box
    gives way (tabletop.resolve_overlaps), and the crouch reaches it.)"""
    sk, plan = _demo_far_item(item="paper_cup_2", torso=False)
    assert not plan.ok
    sk, plan = _demo_far_item(item="paper_cup_2", torso=True)
    assert plan.ok, plan.notes[-5:]
    now = sk._torso_q()
    moved = {j: abs(plan.stance.torso[j] - now[j]) for j in now}
    assert max(moved.values()) > 0.02  # it leaned
    assert max(moved.values()) < 0.6, moved  # ... but not a whole new posture
    assert plan.stance.com_margin >= 0.06


def test_straight_path_tells_a_fast_wrist_turn_from_a_change_of_shape():
    """A step whose joints move more than PATH_JUMP is split: smooth parts are kept (near the
    top-down wrist singularity), a real flip is still refused."""
    from roplay.motion import cartesian as C

    class FakeIK:  # one joint that follows the target's x; a "flip" past x = 0.5
        joints = ["j"]

        def solve(self, p, q, frame, seed, ignore, natural, max_iters):
            from types import SimpleNamespace

            x = float(p[0])
            return SimpleNamespace(ok=True, q={"j": 3.0 * x if x < 0.5 else 3.0 * x + 2.0}, problems=[])

    ik = FakeIK()
    q = np.array([1.0, 0.0, 0.0, 0.0])
    smooth = C._rehearse(ik, {"j": 0.0}, [(np.array([0.1 * k, 0, 0]), q) for k in range(1, 4)], "world", (),
                         between=lambda i, f: (np.array([0.1 * (i + f), 0, 0]), q))
    assert smooth is not None and len(smooth) == 1 + 3 * C.SPLIT  # 0.3 rad per step: split, kept
    flip = C._rehearse(ik, {"j": 0.0}, [(np.array([0.1 * k, 0, 0]), q) for k in range(1, 8)], "world", (),
                       between=lambda i, f: (np.array([0.1 * (i + f), 0, 0]), q))
    assert flip is None


def test_a_torso_meant_to_stay_is_never_commanded():
    """With torso motion off the real robot refuses any torso command off its reading (RealG2,
    2 mrad). A plan made a moment ago (the torso sagged a hair since) or a target clamped into the
    safe range must not turn into a torso command: the reach, the lean-holding-hands and a joint path
    hold such joints exactly where they are, by not commanding them at all."""
    from roplay.motion import ArmIK
    from roplay.motion.grab import lean_holding_hands, reach_while_leaning
    from roplay.motion.jointplan import stream_joint_path
    from roplay.sim.robot import SimRobot

    r = SimRobot(0, "demo_booth", start="counter")
    r.go_to_station("drinks")
    sent = []
    servo = r.servo
    r.servo = lambda names, q: (sent.append(list(names)), servo(names, q))[1]
    body = P.groups["body"]
    stale = {j: v + 0.003 for j, v in zip(body, r.joint_positions(body), strict=True)}  # a few mrad off
    iks = {a: ArmIK(P, r.m, a) for a in P.arms}
    lean_holding_hands(r, iks, stale, sync_qpos=r.d.qpos)
    ik = iks["right"]
    ik.sync(r.d.qpos)
    p, q = ik.fk()
    reach_while_leaning(r, iks, stale, "right", p + np.array([0.0, 0.0, 0.02]), q, sync_qpos=r.d.qpos)
    arm = ik.joints
    now = dict(zip(arm + body, r.commanded_positions(arm + body), strict=True))
    stream_joint_path(r, [now, {**now, arm[0]: now[arm[0]] + 0.05}])
    assert sent and not any(j in names for names in sent for j in body)


def test_reach_comfort_is_smooth_across_a_map_cell_border(chooser):
    """The chooser's map score blends the cells around a point (smooth_score_base): moving a waypoint
    1 mm changes it by little, where the nearest-cell lookup jumped at every 5 cm cell border (robot day
    12-05: two looks of the same cube a few mm apart ranked another grip first)."""
    from roplay.motion.stance import smooth_score_base

    rm = chooser.maps["left"]
    T = chooser.torso_frame({})
    a = np.array([0.0, 0.0, -1.0])
    for y in (0.10, 0.14, 0.20):
        s = [smooth_score_base(rm, T, [x, y, 0.80], a, 15.0) for x in np.arange(0.50, 0.65, 0.001)]
        assert max(s) > 0.0
        assert max(abs(np.diff(s))) < 0.05


def _first_grips(scene, item, arm, look="cube_left_1305", prior=None):
    import json
    from pathlib import Path

    from roplay.sim.rehearse import _keepout
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import load, pose_stds, to_scene

    d = Path(__file__).resolve().parents[1] / "data" / "robot" / "a1" / look
    meas = load(d / scene)
    r = SimRobot(scene=to_scene(meas), start_joints=json.loads((d / "start_joints.json").read_text()),
                 sensor_noise=False)
    # these tests rank the hand-made grip families (StanceChooser.choose); since 24f8db64 the grasp search runs first
    # by default and the families are its fall-back, so the planner is built with it off (its attach also hooks the
    # arm IK's unseen-space check, so the switch, not GrabPlanner.search = None afterwards)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ROPLAY_GRASP_SEARCH", "0")
        sk = SimSkills(r, stationary=True, allow_torso=False, arms=[arm])
    sk.gp.keepout = _keepout(meas, r)
    sk.gp.prior = prior
    got = []
    choose = sk.gp.chooser.choose
    sk.gp.chooser.choose = lambda options, *a, **k: (lambda c: (got.append([options[s.option].name for s in c]), c)[1])(
        choose(options, *a, **k))
    sk.at = "table"
    _, objs = sk.look("table")
    obj = next(o for o in objs if o.object_id == item)
    ex = obj.extents
    plan = sk.gp.plan(r.d.qpos.copy(), item, np.array(obj.pose[:3]), ex[2], min(ex[0], ex[1]), obj.pose[3],
                      r.base_pose(), r.venue, arm_q=sk._arm_q(), torso_now=sk._torso_q(), footprint=ex[:2],
                      kind=obj.label, pose_std=pose_stds(meas).get(item))
    return obj.pose, got[0], plan


def test_two_looks_of_the_left_cube_rank_the_same_grips():
    """Robot day 12-05: the same cube in front of the left hand, looked at 13:05 and 14:09 (1 deg / 0.4 mm
    apart as fitted), its far corner seen 26-30 mm into the bin's wall. The twin's physics used to shoot it
    out 6 cm in one and 25 cm in the other, and the planner ranked other grips each time. Now both keep it
    where seen (the bin's box gives way) and rank the same grips. Every grip the plan refuses on the way says why; the low-elbow
    reaches pass within a few mm of the head camera's left view edge, so the plan checks them against the
    gate's unseen-space rule (with UNSEEN_PLAN_MARGIN) before the rehearsal does."""
    pa, ga, plan_a = _first_grips("scene.yaml", "obj_2", "left")
    pb, gb, plan_b = _first_grips("scene_1409_no_grip.yaml", "obj_3", "left")
    assert math.hypot(pa[0] - pb[0], pa[1] - pb[1]) < 0.008
    assert ga[:4] == gb[:4]
    for plan in (plan_a, plan_b):
        if plan.ok:
            assert plan.option.name.startswith("l:side")
        assert any("space the eyes didn't see" in n for n in plan.notes)


def test_real_grip_outcomes_rank_the_family_that_held_first():
    """Robot day 12-05 16:41 (right arm): the planner ranked a 25-deg side grip first on the cube, the twin
    passed it, and on the robot it slipped out at the lift; an hour earlier a top grip held the same cube.
    With those two outcomes as the grip prior (real_grips.RealGripPrior) the top grip ranks first."""
    from roplay.learn.real_grips import RealGripPrior

    _, plain, _ = _first_grips("scene.yaml", "obj_2", "right", look="cube_right_1641")
    assert plain[0].startswith("r:side25")  # what the robot ran
    prior = RealGripPrior([{"grip": "r:topa", "result": "held", "shape": "box", "kind": "white cube"},
                           {"grip": "r:side25@f1^12~", "result": "slipped", "shape": "box", "kind": "white cube"}])
    _, ranked, plan = _first_grips("scene.yaml", "obj_2", "right", look="cube_right_1641", prior=prior)
    assert ranked[0].startswith("r:top") and plan.ok and plan.option.name.startswith("r:top")


def test_a_pick_lift_blocked_overhead_is_cut_to_what_clears_never_under_the_floor():
    """12-13 shelf drink: the 12 cm straight lift put the wrist camera within 13-17 mm of the deck above (the gate's
    gap: 20). A pick grip whose way in is clear lifts only as high as stays clear (clear_options(min_lift=)), never
    under min_lift; without min_lift (places, drops, pushes) or with no room even for min_lift it is dropped."""
    from roplay.motion.ik import PLAN_SLACK
    from roplay.motion.stance import PICK_LIFT_MIN, clear_options, pick_options

    class Ceiling:  # a stand-in ghost world: anything at or above z_top is too close
        def __init__(self, z_top):
            self.z_top = z_top

        def sweep(self, poses, item=(), ride=(), any_part=False, **_):
            worst = min(self.z_top - float(p[2]) for p, _ in poses)
            return (1.0, None) if worst > 0 else (worst, "deck above")

    def opts():
        return [o for o in pick_options(np.array([0.45, 0.0, 0.0]), 0.12, top_down=False) if o.rotation() is not None]

    grasp_z = opts()[0].waypoints[1].pos[2]
    o = opts()
    keep, why = clear_options(o, Ceiling(grasp_z + 0.07), (0.0, 0.0, 0.0), 0.0, min_lift=PICK_LIFT_MIN)
    assert keep == list(range(len(o))) and not why
    for opt in o:
        g, up = opt.waypoints[1].pos, opt.waypoints[2].pos
        assert np.allclose(up[:2], g[:2]) and PICK_LIFT_MIN <= up[2] - g[2] < 0.07
        # ... and keeps the planners' slack over the ghost's gap under what is overhead (the arm check's COLLISION_GAP:
        # cut to the ghost's gap exactly, the wrist camera sat 21 mm from the deck above and the arm check refused it)
        assert up[2] - g[2] <= 0.07 - PLAN_SLACK + 1e-9
    assert clear_options(opts(), Ceiling(grasp_z + 0.07), (0.0, 0.0, 0.0), 0.0)[0] == []  # no min_lift: as before
    assert clear_options(opts(), Ceiling(grasp_z + 0.02), (0.0, 0.0, 0.0), 0.0, min_lift=PICK_LIFT_MIN)[0] == []
