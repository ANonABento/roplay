"""pp7 (12-16): the watch's per-frame cuts give the same answers -- the sparse voxel components equal the dense label,
a read gripper places the fingers (reading +- play) instead of sweeping, a scan's joint window drops repeat readings,
and the grippers' GDK readings map onto the model's driver joints (failed readings left out: the sweep)."""

import numpy as np
from scipy import ndimage

from roplay.rally.head_depth import VOXEL, _robot, finger_play, voxel_components
from roplay.rally.robot_rig import gripper_joints, read_grippers


def test_sparse_components_equal_the_dense_label():
    rng = np.random.default_rng(3)
    for trial in range(20):
        p = rng.random((int(rng.integers(1, 2500)), 3)) * rng.uniform(0.2, 3.0, 3)
        if trial % 2:
            p = np.concatenate([p, rng.random((40, 3)) * 0.1 + 4.0])
        ijk = np.floor(p / VOXEL).astype(int)
        ijk -= ijk.min(0)
        g = np.zeros(ijk.max(0) + 1, bool)
        g[tuple(ijk.T)] = True
        lab, k = ndimage.label(g, structure=np.ones((3, 3, 3)))
        got, k2 = voxel_components(p, VOXEL)
        assert k2 == k and np.array_equal(got, lab[tuple(ijk.T)])


def test_a_read_gripper_is_placed_at_its_reading_plus_minus_play():
    sf = _robot().self_filter
    play = finger_play()
    assert set(play) == {"idx31_gripper_l_inner_joint1", "idx71_gripper_r_inner_joint1"}
    assert all(abs(v - 0.01 / 0.075) < 1e-9 for v in play.values())  # one 1 cm voxel per finger (0.150 m/rad width)
    arm = {sf.m.joint(j).name: 0.0 for j in sf.driven if sf.m.joint(j).name not in play}  # every other joint read
    assert len(sf.configs(arm)) == 7  # grippers unread: swept (SWEEP)
    q = dict(arm, idx31_gripper_l_inner_joint1=-0.4, idx71_gripper_r_inner_joint1=-0.02)
    cfg = sf.configs(q, play)
    assert len(cfg) == 3
    j = sf.m.joint("idx71_gripper_r_inner_joint1").id
    vals = sorted(c[j] for c in cfg)
    assert vals[0] == -0.02 - play["idx71_gripper_r_inner_joint1"] and vals[-1] == 0.0  # clipped at its range
    assert len(sf.configs(q)) == 1  # no play asked: exact (demo 1's callers)
    # the fingers at the reading are masked under both
    m, d = sf.m, sf.d
    import mujoco
    d.qpos[:] = m.qpos0
    sf._set({sf.m.joint(k).id: v for k, v in q.items()})
    mujoco.mj_kinematics(m, d)
    b = next(b for b in sf.bodies if b.bid != m.jnt_bodyid[j] and sf._under(b.bid, int(m.jnt_bodyid[j])))
    pt = (d.xpos[b.bid] + d.xmat[b.bid].reshape(3, 3) @ b.centre)[None]
    assert sf.mask(pt, q, play)[0]


def test_the_joint_window_drops_repeat_readings():
    sf = _robot().self_filter
    q0 = {"a": 0.1, "b": 0.2}
    still = [dict(q0, a=0.1 + 1e-6 * i) for i in range(50)]  # a still arm's jitter (12-15 recording: ~4e-6 rad summed)
    assert sf.thin(still, q0) == []
    moving = [dict(q0, a=0.1 + 0.01 * i) for i in range(1, 6)]  # 10 mrad apart: every one tested
    assert sf.thin(moving, q0) == moving
    assert 0 < sf.still_step_rad < 0.01


class _FakeGdk:
    def __init__(self, st):
        self.st = st

    def get_end_state(self):
        if isinstance(self.st, Exception):
            raise self.st
        return self.st


def test_gripper_readings_map_to_the_driver_joints_and_failures_drop_out():
    keys = gripper_joints(_robot().P)
    assert keys == {"left_end_state": "idx31_gripper_l_inner_joint1", "right_end_state": "idx71_gripper_r_inner_joint1"}
    st = {"left_end_state": {"names": ["idx31_gripper_l_inner_joint1"], "end_states": [{"position": -0.3, "err_code": 0}]},
          "right_end_state": {"end_states": [{"position": -0.1, "err_code": 7}]}}
    assert read_grippers(_FakeGdk(st), keys) == {"idx31_gripper_l_inner_joint1": -0.3}
    st["left_end_state"]["names"] = ["something_else"]
    assert read_grippers(_FakeGdk(st), keys) == {}
    assert read_grippers(_FakeGdk(RuntimeError("no")), keys) == {}
