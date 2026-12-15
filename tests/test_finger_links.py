"""The finger fit models the whole finger the twin closes, not just the fingertip pads (roplay/motion/fingers.py:
link_bodies, _links_why). Twin 12-15, the real bottle: the planner ranked side grips whose fingers' middle link
(gripper_*_link2) pressed 0.6-0.9 mm into the box's near vertical edges at the squeeze, and the twin's gate (only the
fingertip bodies may press in) refused them one rehearsal try after another. Checked here against MuJoCo's own
collision geometry of the vendor model."""

import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
from roplay.sim.g2_model import G2_SRC, OUT_DIR  # noqa: E402

pytestmark = pytest.mark.skipif(not (G2_SRC.exists() or (OUT_DIR / "g2.xml").exists()), reason="no twin model")

BOX = (0.0541, 0.0541, 0.1464)  # m: the 12-15 bottle (obj_6) as the eyes fitted it


@pytest.fixture(scope="module")
def twin():
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import BinMeas, ItemMeas, TableMeas, TabletopMeas, to_scene

    meas = TabletopMeas(table=TableMeas(near_x=0.46, height=0.76), bin=BinMeas(x=0.66, y=-0.55, size=(0.25, 0.2, 0.15), z=0.76),
                        items=[ItemMeas(name="box_0", kind="thing", shape="box", dims=list(BOX), x=0.64, y=-0.12, yaw=0.0,
                                        mass=0.1)])
    return SimRobot(scene=to_scene(meas), sensor_noise=False)


@pytest.fixture(scope="module")
def fp(twin):
    from roplay.motion.fingers import finger_profile

    return finger_profile(twin.m, twin.profile, "right")


class _Probe:
    """The twin's box placed in the TCP frame of the right gripper at a reading; MuJoCo's distances from it."""

    def __init__(self, twin, fp):
        from roplay.motion.fingers import finger_vertices

        self.m, self.prof, self.fp = twin.m, twin.profile, fp
        m = self.m
        self.d = mujoco.MjData(m)
        self.ee = self.prof.arms["right"].end_effector
        self.site = m.site(f"{self.ee}_tcp").id
        b = m.body("box_0").id
        self.adr = int(m.jnt_qposadr[m.body_jntadr[b]])
        self.item = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
        self.set(0.08)

        def geoms(bodies):
            return [g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies and (m.geom_contype[g] or m.geom_conaffinity[g])]

        def side(bodies, s):
            return geoms({b_ for b_ in bodies if np.sign(finger_vertices(m, self.d, b_, self.site)[:, 1].mean()) == s})

        from roplay.motion.fingers import pad_bodies

        self.links = {s: side(fp.links, s) for s in (1, -1)}
        self.pads = {s: side(pad_bodies(m, "right"), s) for s in (1, -1)}

    def set(self, reading):
        from roplay.motion.stance import set_gripper

        self.d.qpos[:] = self.m.qpos0
        set_gripper(self.m, self.d.qpos, self.prof, self.ee, float(reading))
        mujoco.mj_kinematics(self.m, self.d)
        self.p = self.d.site_xpos[self.site].copy()
        self.R = self.d.site_xmat[self.site].reshape(3, 3).copy()

    def lateral(self, geoms, sign, c_t, R_i):
        """How far (m) the box can move toward `sign` y (TCP) before it touches `geoms` (MuJoCo's own distance)."""
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, (self.R @ R_i).flatten())

        def dist(shift):
            self.d.qpos[self.adr:self.adr + 3] = self.p + self.R @ (c_t + np.array([0.0, sign * shift, 0.0]))
            self.d.qpos[self.adr + 3:self.adr + 7] = q
            mujoco.mj_kinematics(self.m, self.d)
            return min(mujoco.mj_geomDistance(self.m, self.d, a, b, 0.2, None) for a in geoms for b in self.item)

        lo, hi = -0.02, 0.02
        if dist(lo) <= 0 or dist(hi) > 0:
            return None
        for _ in range(28):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if dist(mid) > 0 else (lo, mid)
        return (lo + hi) / 2


def _box_tcp(R_i, c_t):
    from roplay.motion.fingers import item_points

    return item_points(np.zeros(3), BOX, 0.0) @ R_i.T + c_t


def test_the_links_are_the_fingers_middle_links_and_linkage(fp):
    assert sorted(n.split("_", 2)[2] for n in fp.link_names) == sorted(
        f"{s}_link{k}" for s in ("inner", "outer") for k in (1, 2, 3))
    # they reach in among the pads' depths on both sides at every opening (link2 ~18 mm off the closing centre
    # 30-70 mm in from the TCP), deeper than the pads' tips
    for r in (0.03, 0.06, 0.09, 0.12):
        lp, ln = fp.link_faces(r)
        for face in (lp, ln):
            z = fp.z[np.isfinite(face).any(axis=0)]
            assert len(z) and z.max() < fp.tip_z(r) - fp.pad_len


def test_the_link_faces_are_mujocos_own_geometry(twin, fp):
    """Per side, the profile's lateral clearance of the links from a turned / tilted box is never more than MuJoCo's
    (the fit can't promise room the twin hasn't got) and mostly within 1 mm of it."""
    from roplay.motion.fingers import _item_cells

    pr = _Probe(twin, fp)
    rng = np.random.default_rng(1)
    err = []
    for _ in range(24):
        r = rng.uniform(0.055, 0.11)
        yaw, tilt, depth = rng.uniform(-0.8, 0.8), rng.uniform(-0.6, 0.6), rng.uniform(0.02, 0.06)
        ca, sa, ct, st = math.cos(yaw), math.sin(yaw), math.cos(tilt), math.sin(tilt)
        R_i = (np.array([[ct, 0, st], [0, 1, 0], [-st, 0, ct]]) @ np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
               @ np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]))  # the box's long axis across the finger, turned, tilted
        c_t = np.array([0.0, 0.0, 0.03 - depth])
        pr.set(r)
        cip, cin = _item_cells(fp, _box_tcp(R_i, c_t))
        lp, ln = fp.link_faces(r)
        pred = {1: float(np.where(np.isfinite(cip) & np.isfinite(lp), lp - cip, np.inf).min()),
                -1: float(np.where(np.isfinite(cin) & np.isfinite(ln), ln - cin, np.inf).min())}
        for s in (1, -1):
            true = pr.lateral(pr.links[s], s, c_t, R_i)
            if true is not None and np.isfinite(pred[s]):
                err.append(pred[s] - true)
    err = np.array(err)
    assert len(err) >= 15
    assert err.max() <= 0.0003  # never optimistic (0.3 mm: the bisection and the 1 mm depth bands)
    assert np.median(np.abs(err)) <= 0.001


def test_a_side_grip_keeps_the_middle_link_off_the_box_edges(twin, fp):
    """The 12-15 bottle's r:side25@f0^32~: a side grip 32 mm above the box's centre, approach 25 deg down. The pads-only
    fit took it at full depth, where the box's near vertical edges sit inside link2's reach at the stall (twin: link2
    0.16 mm into the box at the close, the gate refused it). The fit with the links backs it out until, by MuJoCo's
    own distances at the stall, each link stays behind that side's pad by at least the pads' squeeze sink."""
    from roplay.motion.fingers import fit_grip

    t = math.radians(25)
    a = np.array([0.0, math.cos(t), -math.sin(t)])  # approach (item frame: the box face-on, its faces at x / y)
    f = np.array([1.0, 0.0, 0.0])  # fingers across the box
    R = np.stack([np.cross(f, a), f, a], axis=1)  # TCP axes (columns)
    g = np.array([0.0, 0.0, 0.032])
    R_i, c0 = R.T, -(g @ R)  # the box's axes and centre in the TCP frame
    pts = _box_tcp(R_i, c0)
    links, fp.links = fp.links, []
    try:
        old, why_old = fit_grip(fp, pts, 0.01)
    finally:
        fp.links = links
    new, why = fit_grip(fp, pts, 0.01)
    assert old is not None and new is not None, (why_old, why)
    assert new.back_m > old.back_m

    pr = _Probe(twin, fp)

    def link_behind_pad(fit):  # min over the sides of (links' lateral room - the pad's), m, at the stall
        pr.set(fit.stall_m)
        c_t = c0 + np.array([0.0, 0.0, fit.back_m])
        out = []
        for s in (1, -1):
            ln, pd = pr.lateral(pr.links[s], s, c_t, R_i), pr.lateral(pr.pads[s], s, c_t, R_i)
            assert pd is not None
            out.append(np.inf if ln is None else ln - pd)
        return min(out)

    assert link_behind_pad(old) < 0.0  # the link meets the box before the pads stop: it presses in (the gate's fail)
    assert link_behind_pad(new) >= fp.pad_tol / 2 - 0.0003


def test_the_item_cells_at_each_depth_are_a_slice_of_one_table(fp):
    """fit_grip works the item's (x, z) cells out once and slices them per depth tried: the same cells as worked out
    from the item moved to that depth (up to a sample landing on the other side of a band's rounding edge)."""
    from roplay.motion.fingers import BACK_MAX, BACK_STEP, _item_cells, _item_cells_raw, item_points

    rng = np.random.default_rng(2)
    for _ in range(8):
        yaw, tilt = rng.uniform(-0.8, 0.8), rng.uniform(-0.6, 0.6)
        ca, sa, ct, st = math.cos(yaw), math.sin(yaw), math.cos(tilt), math.sin(tilt)
        R_i = np.array([[ct, 0, st], [0, 1, 0], [-st, 0, ct]]) @ np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
        pts = item_points(np.zeros(3), (0.05, 0.06, 0.12), 0.0) @ R_i.T + np.array([0.0, 0.0, rng.uniform(-0.06, 0.0)])
        raw = _item_cells_raw(fp, pts)
        for back in np.arange(-0.03, BACK_MAX + 1e-9, BACK_STEP):
            a = _item_cells(fp, pts, 0.0, float(back), raw)
            b = _item_cells(fp, pts + np.array([0.0, 0.0, round(back / 0.001) * 0.001]), 0.0, 0.0)
            for x, y in zip(a, b):
                both = np.isfinite(x) & np.isfinite(y)
                assert np.mean(np.isfinite(x) != np.isfinite(y)) < 0.01
                assert np.abs(x[both] - y[both]).max(initial=0.0) < 0.0025


def test_the_side_clearances_share_one_close_per_depth(fp):
    """fit_grip's memo (_fit_at with a memo: the slack per opening and one closing scan per depth) gives the numbers
    the plain _fit_at gives, for every side clearance the planner relaxes through."""
    from roplay.motion.fingers import BACK_MAX, BACK_STEP, _fit_at, _item_bands, item_points

    rng = np.random.default_rng(4)
    n = 0
    for case in range(30):
        w, h = rng.uniform(0.02, 0.11), rng.uniform(0.03, 0.2)
        yaw = None if case % 4 == 0 else float(rng.uniform(-np.pi, np.pi))
        R = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]]) if case % 2 else np.array([[0.0, 0, 1], [0, 1, 0], [-1, 0, 0]])
        pts = (item_points(np.zeros(3), (w, w * rng.uniform(0.6, 1.4), h), yaw) - np.array([0, 0, h / 2 - rng.uniform(0, 0.06)])) @ R
        for back in np.arange(0.0, BACK_MAX + 1e-9, 4 * BACK_STEP):
            ip, ineg = _item_bands(fp, pts, 0.0, back)
            memo = {}
            for side in np.linspace(0.02, 0.005, 9):
                a, wa = _fit_at(fp, ip, ineg, float(side), fp.spec.max_width_m, memo)
                b, wb = _fit_at(fp, ip, ineg, float(side), fp.spec.max_width_m)
                assert (a is None) == (b is None) and wa == wb
                if a is not None:
                    n += 1
                    assert {k: v for k, v in a.items() if k != "stall_m"} == {k: v for k, v in b.items() if k != "stall_m"}
                    assert a["stall_m"] == pytest.approx(b["stall_m"], abs=1e-9)
    assert n > 50
