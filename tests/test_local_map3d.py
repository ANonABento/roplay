"""local_map3d: the rolling 3-D map (sim2-ownnav). Pure: synthetic frames only."""

import math

import numpy as np

from roplay.runtime.navigation import local_map3d as L

LIDAR_O = (0.30, 0.0, 0.35)
CAM_O = (0.20, 0.0, 1.55)


def floor_pts(x0=-3.0, x1=3.5, y0=-3.0, y1=3.0, step=0.05):
    x, y = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step), indexing="ij")
    return np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]


def box_pts(cx, cy, hx, hy, z0, z1, step=0.03):
    """Surface points of an axis-aligned box (all faces)."""
    xs, ys, zs = np.arange(cx - hx, cx + hx + 1e-9, step), np.arange(cy - hy, cy + hy + 1e-9, step), \
        np.arange(z0, z1 + 1e-9, step)
    out = []
    for z in (z0, z1):
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        out.append(np.c_[X.ravel(), Y.ravel(), np.full(X.size, z)])
    for x in (cx - hx, cx + hx):
        Y, Z = np.meshgrid(ys, zs, indexing="ij")
        out.append(np.c_[np.full(Y.size, x), Y.ravel(), Z.ravel()])
    for y in (cy - hy, cy + hy):
        X, Z = np.meshgrid(xs, zs, indexing="ij")
        out.append(np.c_[X.ravel(), np.full(X.size, y), Z.ravel()])
    return np.vstack(out)


def table(cx=1.8, cy=0.0):
    """A 1.2 x 0.8 m table: a 3 cm top at 0.75 m and four 4 cm legs."""
    parts = [box_pts(cx, cy, 0.6, 0.4, 0.72, 0.75)]
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(box_pts(cx + sx * 0.55, cy + sy * 0.35, 0.02, 0.02, 0.0, 0.72))
    return np.vstack(parts)


def at(m, xy, band):
    ij = m.cell(np.array(xy))
    return bool(m.occupied(10.0, band)[ij[0], ij[1]])


def test_one_frame_is_not_an_obstacle_two_are():
    """HIT_MIN frames make an obstacle, one fewer doesn't (sim2-ownnav2: 3; the realistic LiDAR's mixed edge points
    left count-2 specks all over open floor)."""
    m = L.LocalMap3D()
    speck = np.array([[1.5, 0.3, 0.30]])
    for k in range(L.HIT_MIN - 1):
        m.add(0.1 * k, (0, 0, 0), speck, LIDAR_O)
        assert not m.occupied(0.1 * k).any()
    m.add(0.5, (0, 0, 0), speck, LIDAR_O)
    assert m.occupied(0.5).sum() == 1


def test_table_top_is_in_the_arm_band_not_the_base_band():
    m = L.LocalMap3D()
    pts = np.vstack([table(), floor_pts()])
    for k in range(3):
        m.add(0.1 * k, (0, 0, 0), pts, LIDAR_O)
    t = 0.3
    high, low = m.occupied(t, L.ARM_BAND), m.occupied(t, L.BASE_BAND)
    mid = m.cell(np.array([1.8, 0.0]))
    assert high[mid[0], mid[1]] and not low[mid[0], mid[1]]  # the top over the middle; nothing low under it
    leg = m.cell(np.array([1.8 + 0.55, 0.35]))
    assert low[leg[0], leg[1]]
    # the 2-D watch's band sees only the legs: the table's footprint is mostly free in it, covered in the arm band
    xs, ys = m.centres()
    inside = (np.abs(xs[:, None] - 1.8) < 0.55) & (np.abs(ys[None, :]) < 0.35)
    assert high[inside].mean() > 0.9
    assert low[inside].mean() < 0.1


def test_a_person_who_walks_off_is_cleared_by_rays_through_them():
    m = L.LocalMap3D()
    person = box_pts(1.5, 0.0, 0.15, 0.2, 0.0, 1.7)
    wall = box_pts(3.0, 0.0, 0.05, 1.5, 0.0, 1.9)
    for k in range(3):
        m.add(0.1 * k, (0, 0, 0), np.vstack([person, wall]), LIDAR_O)
    assert m.occupied(0.3, L.BASE_BAND)[tuple(m.cell(np.array([1.33, 0.0])))]
    for k in range(3, 23):  # gone: 2 s of sweeps see the wall and the floor behind (CARVE_GRACE_S, MAX_RAYS)
        m.add(0.1 * k, (0, 0, 0), np.vstack([wall, floor_pts(0.4, 2.9, -1, 1)]), LIDAR_O)
    assert not m.occupied(2.3, L.BASE_BAND)[tuple(m.cell(np.array([1.33, 0.0])))]
    assert m.occupied(2.3, L.BASE_BAND)[tuple(m.cell(np.array([2.97, 0.0])))]


def test_out_of_view_decays():
    m = L.LocalMap3D(decay_s=5.0)
    b = box_pts(1.0, 1.0, 0.1, 0.1, 0.0, 0.3)
    for k in range(L.HIT_MIN):
        m.add(0.1 * k, (0, 0, 0), b, LIDAR_O)
    assert m.occupied(4.0, L.BASE_BAND).any()
    assert not m.occupied(5.2, L.BASE_BAND).any()


def test_depth_floor_noise_makes_no_phantoms():
    """Floor points with the head depth's r^2 noise and a 0.5 deg pitch error, 30 frames: nothing occupied."""
    rng = np.random.default_rng(0)
    m = L.LocalMap3D()
    f = floor_pts(0.4, 3.0, -1.5, 1.5, 0.04)
    r = np.hypot(f[:, 0] - CAM_O[0], f[:, 1])
    pitch = math.radians(0.5)
    for k in range(30):
        z = rng.normal(0, 0.004 * r * r) + np.tan(pitch) * (f[:, 0] - CAM_O[0])
        m.add(0.1 * k, (0, 0, 0), np.c_[f[:, :2], z], CAM_O, kind="depth")
    assert m.occupied(3.0).sum() == 0


def test_low_box_seen_by_depth_is_an_obstacle():
    m = L.LocalMap3D()
    pts = np.vstack([floor_pts(0.4, 2.5, -1, 1, 0.04), box_pts(1.2, 0.0, 0.1, 0.1, 0.0, 0.10, 0.02)])
    for k in range(L.HIT_MIN):
        m.add(0.1 * k, (0, 0, 0), pts, CAM_O, kind="depth")
    assert at(m, (1.2, 0.0), L.BASE_BAND) or m.occupied(0.1, L.BASE_BAND)[tuple(m.cell(np.array([1.2, 0.0])))]


def test_seen_free_floor_and_not_under_a_box():
    m = L.LocalMap3D()
    pts = np.vstack([floor_pts(0.5, 2.5, -1, 1), box_pts(1.5, 0.5, 0.1, 0.1, 0.0, 0.25)])
    for k in range(L.HIT_MIN):
        m.add(0.1 * k, (0, 0, 0), pts, LIDAR_O)
    sf = m.seen_free(0.2)
    c = m.cell(np.array([1.0, -0.5]))
    assert sf[c[0], c[1]]
    b = m.cell(np.array([1.5, 0.5]))
    assert not sf[b[0], b[1]]
    far = m.cell(np.array([-2.0, 0.0]))  # never looked at
    assert not sf[far[0], far[1]]
    assert not m.seen_free(40.0).any()  # the evidence ages out


def test_recentre_keeps_things_where_they_are():
    m = L.LocalMap3D()
    b = box_pts(2.0, 1.0, 0.1, 0.1, 0.0, 0.4)
    for k in range(L.HIT_MIN):
        m.add(0.1 * k, (0, 0, 0), b, LIDAR_O)
    before = m.points(0.2, L.BASE_BAND)
    m.recentre((2.0, 0.0))
    after = m.points(0.2, L.BASE_BAND)
    assert len(before) == len(after) and np.allclose(np.sort(before, 0), np.sort(after, 0))


def test_pose_moves_points_into_the_map_frame():
    m = L.LocalMap3D()
    b = box_pts(1.0, 0.0, 0.05, 0.05, 0.0, 0.4)
    pose = (1.0, 2.0, math.pi / 2)  # facing +y: 1 m ahead is (1, 3)
    for k in range(L.HIT_MIN):
        m.add(0.1 * k, pose, b, LIDAR_O)
    c = m.points(0.2, L.BASE_BAND).mean(0)
    assert math.dist(c, (1.0, 3.0)) < 0.08


def test_robot_own_box_is_dropped():
    m = L.LocalMap3D()
    arms = box_pts(0.2, 0.0, 0.15, 0.3, 0.9, 1.2)  # the carried arms, inside SELF_BOX
    for k in range(L.HIT_MIN):
        m.add(0.1 * k, (0, 0, 0), arms, CAM_O, kind="depth")
    assert not m.occupied(0.2).any()


def test_mask_on_its_own_grid_is_the_same():
    m = L.LocalMap3D()
    pts = table()
    for k in range(L.HIT_MIN):
        m.add(0.1 * k, (0, 0, 0), pts, LIDAR_O)
    a = m.occupied(0.2, L.ARM_BAND)
    b = m.mask_on(0.2, L.ARM_BAND, m.x0, m.y0, m.shape, m.res)
    assert (a == b).all()


def test_head_pitch_error_is_levelled_by_the_floor_it_shows():
    """A 4 deg head pitch error lifts the floor 8 cm at 1.2 m: add() alone makes phantoms, add_depth() levels them
    away and still keeps a real 15 cm box."""
    f = floor_pts(0.5, 2.6, -1.0, 1.0, 0.04)
    bx = box_pts(1.6, 0.0, 0.1, 0.1, 0.0, 0.15, 0.02)
    bx = bx[bx[:, 2] > 0.01]
    err = math.radians(4.0)

    def tilt(p):  # rotate about the camera's y axis (pitch), as a head model error would
        q = p - CAM_O
        c, s = math.cos(err), math.sin(err)
        return np.c_[c * q[:, 0] - s * q[:, 2], q[:, 1], s * q[:, 0] + c * q[:, 2]] + CAM_O

    raw, lev = L.LocalMap3D(), L.LocalMap3D()
    for k in range(3):
        raw.add(0.1 * k, (0, 0, 0), tilt(f), CAM_O, kind="depth")
        lev.add_depth(0.1 * k, (0, 0, 0), tilt(np.vstack([f, bx])), CAM_O)
    assert raw.occupied(0.3, L.BASE_BAND).sum() > 20
    occ = lev.points(0.3, L.BASE_BAND)
    assert len(occ) and np.all(np.hypot(occ[:, 0] - 1.6, occ[:, 1]) < 0.3)


def test_driven_cells_are_seen_free():
    m = L.LocalMap3D()
    m.mark_driven(0.0, (1.0, 1.0, 0.5))
    sf = m.seen_free(1.0)
    c = m.cell(np.array([1.0, 1.0]))
    assert sf[c[0], c[1]]
    assert 0.5 < sf.sum() * m.res ** 2 / (0.79 * 0.66) < 1.3
    on = m.seen_on(1.0, m.x0, m.y0, m.shape, m.res)
    assert (on == sf).all()


def test_glass_and_thin_legs_hit_now_and_then_stay():
    """A thing returning one sweep in three (glass at a grazing angle, a 1.2 cm tripod leg) while the other sweeps' rays
    pass through it: kept (CARVE_GRACE_S), and it is an obstacle once hit twice."""
    m = L.LocalMap3D()
    leg = box_pts(1.5, 0.0, 0.006, 0.006, 0.0, 1.2, 0.01)
    behind = box_pts(3.0, 0.0, 0.01, 0.02, 0.1, 1.0, 0.01)  # the wall straight behind it: every ray passes the leg
    for k in range(30):
        pts = np.vstack([behind, leg]) if k % 3 == 0 else behind
        m.add(0.1 * k, (0, 0, 0), pts, LIDAR_O)
    assert m.occupied(3.0, (0.30, 0.60))[tuple(m.cell(np.array([1.5, 0.0])))]  # (where the rays cross it)


def test_standing_there_clears_the_base_band_not_the_top():
    m = L.LocalMap3D()
    stale = box_pts(2.1, 0.0, 0.05, 0.05, 0.0, 0.3)  # e.g. feet seen from 2 m back, then the base drove there
    shelf = box_pts(2.1, 0.0, 0.05, 0.05, 1.3, 1.4)  # something high over the same spot stays
    for k in range(L.HIT_MIN):
        m.add(0.1 * k, (-2.0, 0.0, 0.0), np.vstack([stale, shelf]), LIDAR_O)
    assert m.occupied(0.2, L.BASE_BAND).any()
    m.mark_driven(0.3, (0.0, 0.0, 0.0))
    assert not m.occupied(0.3, L.BASE_BAND).any()
    assert m.occupied(0.3, L.ARM_BAND).any()
