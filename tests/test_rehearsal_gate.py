"""The rehearsal's clearance gate (roplay.sim.gate), unseen space (roplay.sim.keepout), the eyes'
obstacles (roplay.perception.eyes.obstacles) and the rehearsed recovery."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from roplay.sim.gate import REHEARSE_GAP, SELF_GAP, ClearanceGate
from roplay.sim.robot import SimRobot
from roplay.sim.tabletop import BinMeas, BoxMeas, ItemMeas, TableMeas, TabletopMeas, ViewMeas, to_scene

J1 = "idx61_arm_r_joint1"  # at the ready pose, -0.3 rad here takes the right hand ~17 cm down and in
J2 = "idx62_arm_r_joint2"


def _meas(table_x=0.80, obstacles=(), views=()):
    return TabletopMeas(table=TableMeas(near_x=table_x, height=0.70),
                        bin=BinMeas(x=0.70, y=-0.80, size=(0.25, 0.20, 0.15), z=0.0),
                        items=[ItemMeas(name="can_0", kind="can", shape="cylinder", dims=[0.033, 0.122],
                                        x=table_x + 0.15, y=0.30, mass=0.1)],
                        obstacles=list(obstacles), views=list(views))


def _hand_low(m, d) -> float:
    """Lowest point of the right gripper's collision meshes."""
    zs = []
    for g in range(m.ngeom):
        if m.body(m.geom_bodyid[g]).name.startswith("gripper_r") and m.geom_contype[g] and \
                m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[g]
            V = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            zs.append(float((d.geom_xpos[g] + V @ d.geom_xmat[g].reshape(3, 3).T)[:, 2].min()))
    return min(zs)


def _hand_high(m, d) -> float:
    """Highest point of the right wrist and gripper (meshes: their vertices; spheres: their tops)."""
    zs = []
    for g in range(m.ngeom):
        n = m.body(m.geom_bodyid[g]).name
        if not (n.startswith("gripper_r") or n in ("arm_r_link6", "arm_r_link7")) or not m.geom_contype[g]:
            continue
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[g]
            V = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            zs.append(float((d.geom_xpos[g] + V @ d.geom_xmat[g].reshape(3, 3).T)[:, 2].max()))
        else:
            zs.append(float(d.geom_xpos[g][2] + m.geom_rbound[g]))
    return max(zs)


def _lowered():
    """Where the right hand ends after J1 -0.3 (xy of the gripper base, lowest z of the gripper)."""
    r = SimRobot(scene=to_scene(_meas()), sensor_noise=False)
    d = mujoco.MjData(r.m)
    d.qpos[:] = r.d.qpos
    d.qpos[r.m.joint(J1).qposadr[0]] -= 0.3
    mujoco.mj_kinematics(r.m, d)
    return d.body("gripper_r_base_link").xpos.copy(), _hand_low(r.m, d), r.joint_positions([J1])[0]


def _plate_under(xy, top):
    return BoxMeas(name="seen_0", x=float(xy[0]), y=float(xy[1]), z=top - 0.01, size=(0.30, 0.30, 0.02))


@pytest.mark.parametrize("clear, fails", [(0.010, True), (0.045, False)])
def test_a_pass_closer_than_the_gap_fails(clear, fails):
    """The hand comes down to `clear` over a seen obstacle: 10 mm fails (the gap is ~22), 45 mm passes."""
    p, low, q1 = _lowered()
    r = SimRobot(scene=to_scene(_meas(obstacles=[_plate_under(p, low - clear)])), sensor_noise=False)
    gate = ClearanceGate(r).attach()
    r.move_joints([J1], [q1 - 0.3], vel=0.3)
    r.advance(0.5)
    rep = gate.report()
    assert gate.ok is (not fails), rep["violations"]
    if fails:
        v = rep["violations"][0]
        assert v["kind"] == "world" and "obstacle_seen_0" in v["pair"] and 0.0 < v["dist_m"] < REHEARSE_GAP, v
        assert "too close" in gate.why()


def test_s9_widened_gap_refuses_a_22mm_pass_at_1_5():
    """The hand comes down to ~22 mm (measured; the plate 24 mm under its mesh) over a seen obstacle: the 1.0 rad/s
    gap (20 mm) passes it; at the 1.5 rad/s session cap the gap widens to 25.6 mm (the real arm's 12.8 mm drift) and
    the same pass is refused."""
    from roplay.sim.gate import rehearsal_gap

    p, low, q1 = _lowered()
    verdicts = {}
    for cap in (1.0, 1.5):
        r = SimRobot(scene=to_scene(_meas(obstacles=[_plate_under(p, low - 0.024)])), sensor_noise=False)
        gate = ClearanceGate(r, gap=rehearsal_gap(cap)["gap_m"]).attach()
        r.move_joints([J1], [q1 - 0.3], vel=0.3)
        r.advance(0.5)
        verdicts[cap] = (gate.ok, gate.report())
    assert verdicts[1.0][0], verdicts[1.0][1]["violations"]
    ok, rep = verdicts[1.5]
    assert not ok and rep["gap_m"] == pytest.approx(0.0256)
    v = rep["violations"][0]
    assert "obstacle_seen_0" in v["pair"] and REHEARSE_GAP <= v["dist_m"] < 0.0256, v


def test_every_physics_step_is_watched_not_just_servo_ticks():
    """A move that happens while the robot only waits (advance: a close, a release, a settle -- no
    servo tick) is caught: the hand driven into the table under advance() fails, as a contact."""
    p, low, q1 = _lowered()
    r = SimRobot(scene=to_scene(_meas(table_x=float(p[0]) - 0.15)), sensor_noise=False)
    stage = {"s": "pick:close:can_0"}
    gate = ClearanceGate(r, item="can_0", stage=lambda: stage["s"]).attach()
    i = r._act[J1]
    r._target[J1] = q1 - 0.3
    r.d.ctrl[i] = q1 - 0.3  # as a blocking move would, but time only passes in advance()
    r.advance(1.5)
    assert not gate.ok
    hit = [v for v in gate.report()["violations"] if "table_work" in v["pair"]]
    assert hit and hit[0]["stage"] == "pick:close" and hit[0]["dist_m"] < 0, gate.report()["violations"]
    assert any(h.endswith("|table_work") for h in gate.hits)


def test_the_pads_may_hold_the_item_but_not_hit_the_table():
    """Pads vs the item being picked are exempt from the grasp on; the same pads vs the table are not."""
    r = SimRobot(scene=to_scene(_meas()), sensor_noise=False)
    gate = ClearanceGate(r, item="can_0", stage=lambda: "pick:close:can_0")
    pad = next(g for g in range(r.m.ngeom) if gate.pad[g] and gate.robot[g])
    can = next(g for g in range(r.m.ngeom) if r.m.body(r.m.geom_bodyid[g]).name == "can_0")
    table = r.m.geom("table_work_geom").id
    gate._classify(np.array([[pad, can]]), np.array([-0.002]))
    assert gate.ok
    gate._classify(np.array([[pad, table]]), np.array([0.010]))
    assert not gate.ok and gate.report()["violations"][0]["pair"].endswith("|table_work")


def test_self_collision_is_a_violation():
    """The right arm swung in across the body: some pose brings it within SELF_GAP of the torso,
    head or the other arm, and the gate says so (the twin's physics never lets robot parts touch)."""
    r = SimRobot(scene=to_scene(_meas()), sensor_noise=False)
    gate = ClearanceGate(r).attach()
    assert gate.ok, gate.report()["violations"]  # the ready pose is clear of itself
    q0 = r.d.qpos.copy()
    a = r.m.joint(J2).qposadr[0]
    for dq in np.arange(0.0, -2.0, -0.05):
        r.d.qpos[:] = q0
        r.d.qpos[a] = q0[a] + dq
        gate.check()
        if any(v["kind"] == "self" for v in gate.report()["violations"]):
            break
    selfv = [v for v in gate.report()["violations"] if v["kind"] == "self"]
    assert selfv and selfv[0]["need_m"] == pytest.approx(SELF_GAP), gate.report()
    assert selfv[0]["pair"].split("|")[0].startswith(("arm_r_", "gripper_r_"))


def test_the_held_item_dragging_on_the_table_fails_but_not_when_let_go_into_the_bin():
    r = SimRobot(scene=to_scene(_meas()), sensor_noise=False)
    stage = {"s": "discard:carry:can_0"}
    gate = ClearanceGate(r, item="can_0", stage=lambda: stage["s"], held=lambda: "can_0").attach()
    r.advance(0.2)  # the can stands on the table: as if dragged along it in the hand
    assert not gate.ok
    v = gate.report()["violations"][0]
    assert v["kind"] == "held" and v["pair"].startswith("can_0|"), v
    r2 = SimRobot(scene=to_scene(_meas()), sensor_noise=False)
    g2 = ClearanceGate(r2, item="can_0", stage=lambda: "discard:release:can_0", held=lambda: "can_0").attach()
    r2.advance(0.2)  # letting go: whatever it lands on is fine
    assert g2.ok, g2.report()["violations"]


def test_a_pair_already_close_at_the_start_keeps_its_start_distance():
    p, low, q1 = _lowered()
    r = SimRobot(scene=to_scene(_meas(obstacles=[_plate_under(p, low - 0.012)])), sensor_noise=False)
    r.move_joints([J1], [q1 - 0.3], vel=0.3)
    r.advance(0.5)
    gate = ClearanceGate(r).attach()  # starts 12 mm over the plate (a parked hand): that's its floor now
    rep = gate.report()
    assert gate.ok and rep["start_exceptions"], rep
    r.move_joints([J1], [q1 - 0.33], vel=0.3)  # ... but not closer
    assert not gate.ok


# --- unseen space -------------------------------------------------------------------------------------
def _down_view(joints):
    """A camera 1.5 m up over (0.75, 0), looking straight down, narrow: sees the table front only."""
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])  # z down, x along x
    T[:3, 3] = [0.75, 0.0, 1.5]
    return ViewMeas(T=T.tolist(), intrinsics=(400.0, 400.0, 160.0, 120.0), size=(320, 240), joints=joints)


def test_unseen_space_is_kept_out_of():
    from roplay.sim.keepout import KeepOut

    r = SimRobot(scene=to_scene(_meas()), sensor_noise=False)
    joints = dict(zip(r.profile.joints, r.joint_positions(list(r.profile.joints))))
    meas = _meas(views=[_down_view(joints)])
    ko = KeepOut.from_meas(meas, r.m)
    seen, beside = ko.clearance(np.array([[0.75, 0.0, 0.9], [0.5, -0.9, 0.9]]))
    assert seen > 0.05 and beside < 0, (seen, beside)
    assert KeepOut.from_meas(_meas(), r.m) is None  # no views (an old scene): not checked
    # the right hand swung out sideways (J2 +0.3: ~20 cm out) goes where nobody looked
    r2 = SimRobot(scene=to_scene(meas), sensor_noise=False)
    gate = ClearanceGate(r2, keepout=ko).attach()
    q2 = r2.joint_positions([J2])[0]
    r2.move_joints([J2], [q2 + 0.6], vel=0.3)
    r2.advance(0.3)
    kinds = {v["kind"] for v in gate.report()["violations"]}
    assert "unseen" in kinds, gate.report()


def _from_boxes(v):
    g = np.zeros(v["shape"], bool)
    for i0, j0, k0, i1, j1, k1 in v["boxes"]:
        assert not g[i0:i1, j0:j1, k0:k1].any()  # no overlaps
        g[i0:i1, j0:j1, k0:k1] = True
    return g


def test_unseen_space_for_the_plan_view_is_the_gates_grid_as_boxes():
    """KeepOut.to_view (pick_place's <run>.gate.json): boxes that cover exactly the gate's unseen cells;
    past max_boxes a coarser grid that covers them all (drawn bigger, never smaller)."""
    import json

    from roplay.sim.keepout import KeepOut

    r = SimRobot(scene=to_scene(_meas()), sensor_noise=False)
    joints = dict(zip(r.profile.joints, r.joint_positions(list(r.profile.joints))))
    ko = KeepOut.from_meas(_meas(views=[_down_view(joints)]), r.m)
    v = ko.to_view()
    assert v["frame"] == "floor" and v["res"] == ko.res and v["lo"] == pytest.approx(ko.lo.tolist())
    assert np.array_equal(_from_boxes(v), ko.unseen)
    assert len(json.dumps(v)) < 60_000  # small: it is served to the console as is
    c = ko.to_view(max_boxes=len(v["boxes"]) // 2)
    assert c["res"] > v["res"] and len(c["boxes"]) <= len(v["boxes"]) // 2
    f = round(c["res"] / ko.res)
    fine = np.argwhere(ko.unseen)
    assert _from_boxes(c)[tuple((fine // f).T)].all()  # every unseen cell inside a coarse one


def test_pick_place_writes_the_gates_geometry_beside_the_run(tmp_path, monkeypatch):
    """<run>.gate.json: the scene's obstacles and the rehearsal's unseen space (taken out of the log);
    none when the scene had neither."""
    import json

    from roplay.runtime.g2 import pick_place

    monkeypatch.setattr(pick_place, "DATA", tmp_path)
    ko = {"frame": "floor", "lo": [-1.3, -1.3, 0.03], "res": 0.02, "shape": [2, 2, 2], "boxes": [[0, 0, 0, 1, 2, 2]]}
    obst = [{"name": "seen_0", "x": 1.0, "y": -0.5, "z": 1.0, "size": [0.3, 0.03, 0.8]}]
    log = {"item": "obj_3", "scene": {"obstacles": obst}, "rehearsal": {"ok": False, "why": "x", "keepout": ko,
                                                                         "traj": {"t": [0]}}}
    pick_place._save(log)
    saved = json.loads((tmp_path / "a1" / log["log_file"]).read_text())
    assert "keepout" not in saved["rehearsal"] and saved["gate_file"].endswith(".gate.json")
    gate = json.loads((tmp_path / "a1" / saved["gate_file"]).read_text())
    assert gate == {"item": "obj_3", "frame": "floor", "obstacles": obst, "keepout": ko}
    bare = {"item": "can_0", "scene": {"obstacles": []}, "rehearsal": {"ok": True}}
    pick_place._save(bare)
    assert "gate_file" not in bare and len(list((tmp_path / "a1").glob("*.gate.json"))) == 1


# --- the eyes: walls and the rest of what was seen ----------------------------------------------------
def _fake_look():
    """Depth points of: an L-shaped table top (0.75 m), a wall face at y = -0.50 standing over its back
    right corner (x 0.85-1.15, up to 1.6 m), the floor past the table's right edge."""
    from roplay.perception.eyes.scene import SupportSurface
    from roplay.runtime.g2.pick_place import SNAPSHOT, _snapshot_joints

    g = np.mgrid[0.45:1.20:0.01, -0.75:0.60:0.01].reshape(2, -1).T
    keep = ~((g[:, 0] > 0.80) & (g[:, 1] < -0.50))  # no table top where the wall stands
    tab = np.c_[g[keep], np.full(keep.sum(), 0.75)]
    w = np.mgrid[0.85:1.15:0.01, 0.76:1.60:0.01].reshape(2, -1).T
    wall = np.c_[w[:, 0], np.full(len(w), -0.50), w[:, 1]]
    f = np.mgrid[0.50:0.80:0.01, -0.95:-0.80:0.01].reshape(2, -1).T
    floor = np.c_[f, np.full(len(f), 0.0)]
    cloud = np.r_[tab, wall, floor]
    hull = np.array([[0.45, -0.75], [0.80, -0.75], [1.19, -0.50], [1.19, 0.59], [0.45, 0.59]])
    s = SupportSurface(normal=np.array([0.0, 0.0, 1.0]), d=-0.75, height=0.75, polygon=hull, near_x=0.45,
                       n_points=len(tab), near_edge_seen=True)
    T = np.eye(4)
    T[:3, 3] = [0.3, 0.0, 1.5]
    frames = SimpleNamespace(joints=_snapshot_joints(SNAPSHOT), color=np.zeros((400, 640, 3), np.uint8))
    return SimpleNamespace(cloud=cloud, work_surface=s, frames=frames, T_color=T), tab, wall


def test_the_table_is_clipped_to_what_was_seen_and_the_wall_becomes_obstacles():
    from roplay.perception.eyes.obstacles import scene_obstacles, table_rect

    view, tab, wall = _fake_look()
    rect = table_rect(view)
    assert rect["y0"] >= -0.52 and "right" in rect["clipped"], rect  # not under the wall
    meas = TabletopMeas(table=TableMeas(near_x=rect["near_x"], height=0.75, depth=rect["far_x"] - rect["near_x"],
                                        length=rect["y1"] - rect["y0"], y=(rect["y0"] + rect["y1"]) / 2),
                        bin=BinMeas(x=0.0, y=-1.5, size=(0.01, 0.01, 0.01)))
    boxes, note = scene_obstacles(view, meas)
    assert boxes and note["seen_boxes"] == len(boxes) <= 60

    def covered(p):
        return any(abs(p[0] - b.x) <= b.size[0] / 2 + 1e-6 and abs(p[1] - b.y) <= b.size[1] / 2 + 1e-6 and
                   abs(p[2] - b.z) <= b.size[2] / 2 + 1e-6 for b in boxes)

    near = wall[np.hypot(wall[:, 0], wall[:, 1]) < 1.25]
    assert np.mean([covered(p) for p in near[::7]]) > 0.95  # the wall within reach is in the twin
    cut = tab[tab[:, 1] < rect["y0"] - 0.03]  # the table's front-right corner the rectangle left out ...
    assert len(cut) and np.mean([covered(p) for p in cut[::5]]) > 0.95  # ... comes back as obstacles
    # in the twin: the boxes collide like the table, and the old scene format still loads
    m, _ = __import__("roplay.sim.scene", fromlist=["build_scene"]).build_scene(to_scene(meas.model_copy(
        update={"obstacles": boxes})))
    g = m.geom("obstacle_seen_0_geom").id
    assert (m.geom_contype[g], m.geom_conaffinity[g]) == (m.geom_contype[m.geom("table_work_geom").id],
                                                           m.geom_conaffinity[m.geom("table_work_geom").id])


# --- full rehearsals ----------------------------------------------------------------------------------
def _snap():
    from roplay.runtime.g2.pick_place import SNAPSHOT, _snapshot_joints

    return _snapshot_joints(SNAPSHOT)


def _a1_scene(obstacles=()):
    return TabletopMeas(table=TableMeas(near_x=0.46, height=0.76),
                        bin=BinMeas(x=0.70, y=-0.62, size=(0.25, 0.20, 0.15), z=0.76),
                        items=[ItemMeas(name="can_0", kind="can", shape="cylinder", dims=[0.033, 0.122],
                                        x=0.64, y=-0.10, mass=0.03)], obstacles=list(obstacles))
# (test_a1's scene has the bin at y -0.55: its retreat passes the bin's rim 16 mm off, under the gap)


def test_rehearsal_reports_clearance_per_stage_and_fails_by_a_wall():
    from roplay.sim.rehearse import rehearse

    ok = rehearse(_a1_scene(), "can_0", _snap(), arms=["right"])
    assert ok["ok"], ok["why"]
    c = ok["clearance"]
    assert c["ok"] and c["gap_m"] == REHEARSE_GAP and c["min_world_m"] and c["min_self_m"]
    assert all(v["m"] >= REHEARSE_GAP for v in c["min_world_m"].values()), c["min_world_m"]
    assert "pick:grasp" in c["min_world_m"] and c["steps"] > 1000
    # a wall right beside the can (1.5 cm from its side, up to 1.2 m): every way in passes too close
    wall = BoxMeas(name="seen_0", x=0.64, y=-0.10 - 0.033 - 0.015 - 0.05, z=0.98, size=(0.40, 0.10, 0.44))
    bad = rehearse(_a1_scene([wall]), "can_0", _snap(), arms=["right"])
    assert not bad["ok"], bad["why"]


def test_recover_is_rehearsed_arms_only_and_refused_when_the_way_up_is_blocked():
    """--recover without --torso and the software-error retreat: up 6 cm, then home, arms only, under
    the gate; a plate 3 cm over the hand blocks the way up: FAIL, nothing should move."""
    from roplay.sim.rehearse import rehearse_recover

    p, low, q1 = _lowered()
    r = SimRobot(scene=to_scene(_meas()), sensor_noise=False)
    home = dict(zip(r.profile.arms["right"].joints, r.joint_positions(r.profile.arms["right"].joints)))
    home.update({j: v for j, v in zip(r.profile.groups["body"], r.joint_positions(r.profile.groups["body"]))})
    r.move_joints([J1], [q1 - 0.3], vel=0.3)
    r.advance(0.5)
    now = dict(zip(r.profile.joints, r.joint_positions(list(r.profile.joints))))
    out = rehearse_recover(_meas(), now, home, torso=False, arms=["right"])
    assert out["ok"], out["why"]
    assert out["clearance"]["ok"] and out["torso"] is False and out["worst_joint_off_rad"] < 0.02
    xy = r.d.body("gripper_r_base_link").xpos
    lid = BoxMeas(name="seen_0", x=float(xy[0]), y=float(xy[1]), z=_hand_high(r.m, r.d) + 0.035 + 0.01,
                  size=(0.10, 0.10, 0.02))
    blocked = rehearse_recover(_meas(obstacles=[lid]), now, home, torso=False, arms=["right"])
    assert not blocked["ok"], blocked
