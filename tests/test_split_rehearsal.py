"""The split rehearsal (roplay.sim.split, flag ROPLAY_REHEARSAL_SPLIT, default off) and the gate as a
function over a trajectory's samples (roplay.sim.gate_traj). Flag off = today's rehearsal bit for bit:
test_rehearsal_speed.py's golden looks run with it off. The full 5-look comparison (replay / measured /
planned / split) is scripts/gate_traj_compare.py."""

import mujoco
import numpy as np
import pytest

from roplay.embodiment.profile import load_profile

PROFILE = load_profile("agibot_g2_omnipicker")


@pytest.fixture(scope="module")
def twin():
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import BinMeas, ItemMeas, TableMeas, TabletopMeas, to_scene

    meas = TabletopMeas(table=TableMeas(near_x=0.46, height=0.76), bin=BinMeas(x=0.66, y=-0.55, size=(0.25, 0.2, 0.15), z=0.76),
                        items=[ItemMeas(name="cube_0", kind="thing", shape="box", dims=[0.075, 0.075, 0.075], x=0.64,
                                        y=-0.12, yaw=0.0, mass=0.1)])
    return SimRobot(scene=to_scene(meas), sensor_noise=False)


def test_split_is_off_unless_asked(monkeypatch):
    from roplay.sim.split import CARRY_STAGES, FREE_STAGES, split_mode

    monkeypatch.delenv("ROPLAY_REHEARSAL_SPLIT", raising=False)
    assert split_mode() is None and split_mode(False) is None
    assert split_mode(True) == FREE_STAGES and split_mode("carry") == FREE_STAGES + CARRY_STAGES
    monkeypatch.setenv("ROPLAY_REHEARSAL_SPLIT", "on")
    assert split_mode() == FREE_STAGES
    monkeypatch.setenv("ROPLAY_REHEARSAL_SPLIT", "off")
    assert split_mode() is None
    assert not any(s.endswith(":carry") for s in FREE_STAGES)  # the carry's hold is physics by default


def _arm_poses(twin, n, seed):
    m = twin.m
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        q = {}
        for j in PROFILE.arms["right"].joints:
            lo, hi = PROFILE.safe_range(j)
            mid = twin.d.qpos[m.jnt_qposadr[m.joint(j).id]]
            q[j] = float(np.clip(mid + rng.uniform(-0.6, 0.6), lo, hi))
        out.append(q)
    return out


def test_trajectory_gate_is_the_stepped_gates_check(twin):
    """The same states through ClearanceGate.check (as the stepped rehearsal does) and through
    TrajectoryGate.check_leg: the same per-stage minima, violations and verdict."""
    from roplay.sim.gate import ClearanceGate
    from roplay.sim.gate_traj import TrajectoryGate, _Pose

    m = twin.m
    poses = _arm_poses(twin, 30, 5)
    stage = {"s": ""}
    d = mujoco.MjData(m)
    d.qpos[:] = twin.d.qpos
    pose = _Pose(m, d)
    a = ClearanceGate(pose, item="cube_0", stage=lambda: stage["s"])
    a.check(clear=True)
    for k, q in enumerate(poses):
        for j, v in q.items():
            d.qpos[m.jnt_qposadr[m.joint(j).id]] = v
        stage["s"] = "pick:reach:cube_0"
        pose.t = 0.01 * (k + 1)
        a.check()
    b = TrajectoryGate(m, item="cube_0", start_qpos=twin.d.qpos)
    leg = b.check_leg(twin.d.qpos, [(0.01 * (k + 1), q, "pick:reach:cube_0") for k, q in enumerate(poses)])
    ra, rb = a.report(), b.report()
    for key in ("ok", "min_world_m", "min_self_m", "violations", "checks"):
        assert ra[key] == rb[key], key
    assert leg["ok"] == ra["ok"] and leg["samples"] == len(poses)
    assert ra["min_world_m"]  # the poses did come near something


def test_trajectory_gate_moves_the_fingers_by_the_linkage(twin):
    """A sample naming a gripper's driver joint sets every finger joint of the linkage as MuJoCo's own
    joint equalities would (no physics)."""
    from roplay.sim.gate_traj import TrajectoryGate

    m = twin.m
    tg = TrajectoryGate(m, start_qpos=twin.d.qpos)
    drv = PROFILE.end_effectors["right_tool"].joint
    links = tg._links()[drv]
    assert len(links) == 7
    d = mujoco.MjData(m)
    d.qpos[:] = twin.d.qpos
    q = -0.6
    d.qpos[m.jnt_qposadr[m.joint(drv).id]] = q
    for a1, r1, c0, c1, ref in links:
        d.qpos[a1] = r1 + c0 + c1 * (q - ref)
    mujoco.mj_forward(m, d)
    eq = [e for e in range(m.neq) if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and m.joint(m.eq_obj2id[e]).name == drv]
    viol = d.efc_pos[d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY]
    assert eq and np.abs(viol).max() < 1e-6  # (the twin's own start state: ~1e-9)


def test_a_held_item_is_carried_rigidly(twin):
    from roplay.sim.gate_traj import _Attach, hand_body

    m = twin.m
    d = mujoco.MjData(m)
    d.qpos[:] = twin.d.qpos
    mujoco.mj_kinematics(m, d)
    at = _Attach(m, d, "cube_0", "right")
    hb, ib = hand_body(m, "right"), m.body("cube_0").id
    rel0 = d.xmat[hb].reshape(3, 3).T @ (d.xpos[ib] - d.xpos[hb])
    for q in _arm_poses(twin, 3, 6):
        for j, v in q.items():
            d.qpos[m.jnt_qposadr[m.joint(j).id]] = v
        mujoco.mj_kinematics(m, d)
        at.place(d)
        mujoco.mj_kinematics(m, d)
        assert np.allclose(d.xmat[hb].reshape(3, 3).T @ (d.xpos[ib] - d.xpos[hb]), rel0, atol=1e-9)


def test_robot_steps_physics_unless_a_split_takes_the_step(twin):
    assert twin.step_mode is None

    class Take:
        n = 0

        def take(self, n):
            Take.n += n
            return True

    t0, q0 = twin.d.time, twin.d.qpos.copy()
    twin.step_mode = Take()
    try:
        twin._step(5)
    finally:
        twin.step_mode = None
    assert Take.n == 5 and twin.d.time == t0 and np.array_equal(twin.d.qpos, q0)


@pytest.mark.slow
def test_split_rehearsal_gives_the_golden_verdicts(monkeypatch):
    """Flag on (reach, retreat, home kinematic; the carry physics): the 12-05 cube look gives the stepped
    rehearsal's verdict, grip and tries (tests/fixtures/rehearsal_1205_golden.json)."""
    import json
    from pathlib import Path

    from roplay.sim.rehearse import rehearse_grips
    from roplay.sim.tabletop import load

    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("ROPLAY_LIFT_PROBE", "off")
    monkeypatch.setenv("ROPLAY_GRASP_SEARCH", "0")  # (the golden's grips are the hand-made families')
    meas = load(root / "data" / "robot" / "a1" / "cube_1205" / "scene.yaml")
    out = rehearse_grips(meas, "obj_4", dict(meas.views[0].joints), arms=["right"], record=True, prior=False, split=True)
    gold = json.loads((root / "tests" / "fixtures" / "rehearsal_1205_golden.json").read_text())["cube_1205/right"]
    assert out["ok"] == gold["ok"] and out["pick"]["data"]["grip"] == gold["grip"]
    assert [t["grip"] for t in out["tries"]] == [t["grip"] for t in gold["tries"]]
    sp = out["split"]
    assert {x["stage"] for x in sp["legs"]} >= {"pick:reach", "discard:retreat"} and all(x["ok"] for x in sp["legs"])
    assert sp["kin_steps"] > sp["phys_steps"] / 2



def test_curobo_export_spheres_cover_the_twin_and_the_world_sits_in_the_base_frame(twin, tmp_path):
    """The G2 -> cuRobo export (roplay.sim.curobo_export): a finger link's covering spheres leave at most a
    few mm of the twin's mesh out (that becomes its buffer); an arm link keeps the twin's own spheres; the
    world's cuboids land where the twin has them, seen from base_link; the robot config plans one arm
    within the profile's safe ranges with everything else locked."""
    from roplay.sim.curobo_export import fit_link_spheres, robot_config, sphere_coverage, world_config

    m, d = twin.m, twin.d
    fin = m.body("gripper_r_inner_link4").id
    sp = fit_link_spheres(m, fin)
    cov = sphere_coverage(m, fin, sp)
    assert cov["under_max_m"] < 0.005 and cov["protrusion_max_m"] < 0.015
    arm = m.body("arm_r_link5").id
    assert sphere_coverage(m, arm, fit_link_spheres(m, arm))["under_max_m"] == 0.0
    world, note = world_config(m, d, tmp_path)
    cube = m.body("cube_0").id
    g = next(g for g in range(m.ngeom) if m.geom_bodyid[g] == cube and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX)
    name = m.geom(g).name or f"cube_0_g{g}"
    base = d.body("base_link")
    want = base.xmat.reshape(3, 3).T @ (d.geom_xpos[g] - base.xpos)
    assert np.allclose(world["cuboid"][name]["pose"][:3], want, atol=1e-5)
    rc = robot_config(m, PROFILE, "right", "g2.urdf", {"arm_r_link5": []}, {}, {j: 0.0 for j in PROFILE.joints})
    kin = rc["robot_cfg"]["kinematics"]
    assert kin["cspace"]["joint_names"] == PROFILE.arms["right"].joints
    assert all(j not in kin["lock_joints"] for j in PROFILE.arms["right"].joints)
    lim = kin["cspace"]["position_limits"]["idx64_arm_r_joint4"]
    assert lim == [round(v, 6) for v in PROFILE.safe_range("idx64_arm_r_joint4")]


def test_eroded_hull_keeps_every_point_of_the_hull_within_the_erosion():
    """cuRobo gets the locked links (torso, head, other arm) as hulls shrunk by e = 20 - 8 = 12 mm, so its single
    20 mm world gap means >= 8 mm from the true links (the gate's self gap). That holds only if every point
    of the true hull is within e of the shrunk one (directed Hausdorff <= e) and the shrunk hull lies inside."""
    from scipy.spatial import Delaunay

    from roplay.sim.curobo_export import erode_hull

    rng = np.random.default_rng(0)
    box = np.array([[x, y, z] for x in (0, 0.10) for y in (0, 0.06) for z in (0, 0.04)])
    blob = rng.normal(size=(200, 3)) * [0.05, 0.03, 0.08]
    for P in (box, blob):
        V, F, H = erode_hull(P, 0.012)
        assert V is not None and H <= 0.012 + 1e-6
        assert Delaunay(P).find_simplex(V, tol=1e-9).min() >= 0  # inside the true hull
        # the true hull's corners: none farther than e from the shrunk hull (the box's: sqrt(3) * face shift)
        d = np.array([np.min(np.linalg.norm(V - p, axis=1)) for p in P])  # (to its vertices: an upper bound)
        assert H <= d.max() + 1e-9
    V, F, H = erode_hull(box, 0.012)
    shift = 0.10 - (V[:, 0].max() - V[:, 0].min())  # the box shrinks on both faces by delta
    assert shift / 2 == pytest.approx(0.012 / np.sqrt(3), abs=2e-4)


def test_held_item_spheres_keep_every_point_of_the_item_within_the_gap():
    """curobo_export.held_item_spheres: the held item rides on the hand link as spheres covering it, each
    shrunk by the world gap. cuRobo's 20 mm from the world then means the real item keeps >= 0 mm (the gate's
    rule for a held item: no contact). Every point of the item (corners included) is within 20 mm."""
    from roplay.sim.curobo_export import _quat_mat, _T_of, held_item_spheres

    held = {"item": "can_0", "link": "arm_r_link7", "pose_in_link": [0.28, 0.01, 0.0, 0.6835, 0.6969, -0.1579, -0.149],
            "geoms": [{"type": "cylinder", "size": [0.033, 0.0615], "pose_in_item": [0, 0, 0.01, 1, 0, 0, 0]}]}
    S = held_item_spheres(held, 0.02)
    T = _T_of(held["pose_in_link"][:3], _quat_mat(held["pose_in_link"][3:]))
    rng = np.random.default_rng(1)
    a, z = rng.uniform(0, 2 * np.pi, 5000), rng.uniform(-0.0615, 0.0615, 5000)
    rr = 0.033 * np.sqrt(rng.uniform(0, 1, 5000))
    P = np.c_[rr * np.cos(a), rr * np.sin(a), z + 0.01]
    rim = np.c_[0.033 * np.cos(a[:200]), 0.033 * np.sin(a[:200]), np.where(a[:200] > np.pi, 0.0615, -0.0615) + 0.01]
    Q = np.vstack([P, rim]) @ T[:3, :3].T + T[:3, 3]
    C, R = np.array([s["center"] for s in S]), np.array([s["radius"] for s in S])
    d = (np.linalg.norm(Q[:, None] - C[None], axis=2) - R).min(1)
    assert d.max() <= 0.02 + 1e-6 and (R > 0).all()


def test_the_reached_item_shrinks_by_at_most_the_world_gap():
    """scripts/curobo_5090_bench.py::_shrink_item: cuRobo keeps 20 mm from the item being reached for, shrunk
    so that no point of the real item is farther than 20 mm from it: the hand then never pushes into the real
    item (the gate's need on it, 0 mm). The other items and the rest of the world are left as they are."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from curobo_5090_bench import _shrink_item

    gap = 0.02
    w = {"cuboid": {"obj_4_geom": {"dims": [0.075, 0.07, 0.073], "pose": [0, 0, 0, 1, 0, 0, 0]},
                    "obj_40_geom": {"dims": [0.05, 0.05, 0.05], "pose": [0, 0, 0, 1, 0, 0, 0]}},
         "cylinder": {"can_0_geom": {"radius": 0.033, "height": 0.123, "pose": [0, 0, 0, 1, 0, 0, 0]}}}
    assert _shrink_item(w, "obj_4", gap) == ["cuboid:obj_4_geom"]
    assert w["cuboid"]["obj_40_geom"]["dims"] == [0.05, 0.05, 0.05]
    h = np.array([0.075, 0.07, 0.073]) / 2
    hs = np.array(w["cuboid"]["obj_4_geom"]["dims"]) / 2
    assert np.linalg.norm(h - hs) <= gap + 1e-9 and (hs > 0).all()  # the farthest point: a corner
    _shrink_item(w, "can_0", gap)
    c = w["cylinder"]["can_0_geom"]
    assert np.hypot(0.033 - c["radius"], 0.123 / 2 - c["height"] / 2) <= gap + 1e-9  # the rim
    assert c["radius"] > 0 and c["height"] > 0
