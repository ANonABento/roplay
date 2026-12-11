"""Table pose and person points for the rally (roplay.rally.head_depth) on twin-rendered head depth
and LiDAR: the table found where it is, people near the arm found (in front by the head camera,
beside / behind the robot by the LiDARs), the ball / paddle / table / net not taken for a person."""

import math

import numpy as np
import pytest

from roplay.rally.geometry import TableFrame
from roplay.rally.head_depth import PersonWatch, head_depth_points, table_from_depth
from roplay.rally.table_cal import check_drift


@pytest.fixture(scope="module")
def rig():
    import roplay.rally.rally_play as rp
    from roplay.rally.twin import RallyTwin

    tw = RallyTwin(seed=2, vel_override=3.6, stand_name="rally_stand")
    names = list(tw.robot.profile.joints)
    joints = dict(zip(names, tw.robot.joint_positions(names)))
    q = rp.ready_pose(tw.rally)
    joints.update(q)
    p, R = tw.kin.fk(q)
    return tw, joints, tw.table.to_table(p), tw.table.rot_to_table(R)


def _renderer(table, joints, seed=0):
    from roplay.rally.stereo_sim import HeadDepthRenderer

    try:
        return HeadDepthRenderer(table, joints, seed=seed)
    except Exception as e:  # no offscreen GL here
        pytest.skip(f"no renderer: {e}")


def test_the_table_is_found_where_it_stands(rig):
    tw, joints, *_ = rig
    hx, hy = 1.37, 0.7625
    for k, (so, y, yaw) in enumerate(((0.60, 0.30, 0.0), (0.70, -0.10, 6.0), (0.65, 0.35, -9.0))):
        true = TableFrame.behind_end(standoff=so, y=y, base_z=tw.table.t[2], yaw=math.radians(yaw))
        dep = _renderer(true, joints, seed=k).render()
        fit = table_from_depth(*head_depth_points(dep, joints, stride=1, border=True))
        assert fit is not None, (so, y, yaw)
        tc = np.array([true.to_base(c) for c in ([-hx, -hy, 0], [-hx, hy, 0], [hx, hy, 0], [hx, -hy, 0])])
        assert np.linalg.norm(fit.corners[:2] - tc[:2], axis=1).max() < 0.04  # near corners
        dyaw = math.degrees(math.atan2(fit.table.R[0, 1], fit.table.R[0, 0]) - math.atan2(true.R[0, 1], true.R[0, 0]))
        assert abs(dyaw) < 1.5
        assert abs(true.to_table(fit.table.to_base([0, 0, 0]))[2]) < 0.005  # the top's height: exact
        # a second look at the same table agrees with the first (the drift check between points)
        fit2 = table_from_depth(*head_depth_points(_renderer(true, joints, seed=k + 10).render(), joints, stride=1, border=True))
        assert check_drift(fit.corners, fit2.corners, tw.cfg).ok


def test_a_person_near_the_arm_stops_it_and_nothing_else_does(rig):
    tw, joints, blade, bR = rig
    r = _renderer(tw.table, joints)
    w = PersonWatch(tw.gate.shoulder_table, tw.table)
    for xy, ball in ((None, None), ((2.0, 0.2), None), (None, blade + [0.1, 0, 0.02])):  # nobody, far end, ball at the paddle
        assert w.find(r.render(xy, ball=ball, paddle=blade, paddle_R=bR), joints, blade, blade_R=bR) == []
    pts = w.find(r.render((-0.9, -0.55), paddle=blade, paddle_R=bR), joints, blade, blade_R=bR)  # leaning over the table
    assert not tw.gate.person(pts).ok


def test_the_lidars_see_beside_and_behind_the_robot(rig):
    tw, joints, blade, bR = rig
    r = _renderer(tw.table, joints)
    w = PersonWatch(tw.gate.shoulder_table, tw.table, sources=("lidar_front", "lidar_rear"))
    for xy, stop in ((None, False), ((2.0, 0.2), False), ((-1.9, -0.9), True), ((-2.4, -0.6), True)):
        r.render(xy, paddle=blade, paddle_R=bR)
        pts = []
        for name in ("lidar_front", "lidar_rear"):
            pts += w.update_points(name, 0.0, r.lidar(tw.table, name), joints, blade, bR)
        assert tw.gate.person(pts).ok != stop, xy
    # the head camera can't see someone beside the robot: that's what the LiDARs are for
    head = PersonWatch(tw.gate.shoulder_table, tw.table)
    assert head.find(r.render((-1.9, -0.9), paddle=blade, paddle_R=bR), joints, blade, blade_R=bR) == []


def test_a_silent_source_stops_the_arm():
    w = PersonWatch(np.array([-1.86, 0.23, 0.62]), TableFrame.behind_end(), keep_s=0.2,
                    sources=("head_depth", "lidar_front"))
    w.latest["head_depth"] = (1.0, [])
    w.latest["lidar_front"] = (1.0, [])
    assert w.points(1.1) == []
    w.latest["head_depth"] = (1.3, [])
    pts = w.points(1.3)  # the LiDAR went quiet for 0.3 s
    assert len(pts) == 1 and np.allclose(pts[0].pos_table_m, w.shoulder) and "lidar_front" in pts[0].name
