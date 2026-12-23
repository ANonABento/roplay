"""own_static + own_selfmask (sim2-ownnav2). Pure: a synthetic house and the G2 body voxels."""

import math

import numpy as np

from roplay.runtime.navigation import own_static as S
from roplay.runtime.navigation.house_twin import House, Solid
from roplay.runtime.navigation.own_selfmask import SelfMask


def _house():
    rooms = [(0.0, 6.0, 0.0, 4.0)]
    solids = [Solid("wall_mid", 3.0, 1.5, 0.05, 1.5, 0.0, 1.2, kind="wall"),  # a wall from y 0 to 3 at x = 3
              Solid("table", 1.0, 3.2, 0.4, 0.3, 0.0, 0.75, label="table")]
    return House(rooms, solids, [], (0.5, 0.5, 0.0), [])


def test_from_house_puts_the_solids_in_the_map_frame():
    h = _house()
    st = S.from_house(h, (0.5, 0.5, 0.0))  # the map's origin at home
    def occ(xm, ym):
        i, j = int((xm - st.x0) / st.res), int((ym - st.y0) / st.res)
        return bool(st.occ[i, j])
    assert occ(2.5, 1.0)  # the wall at world (3.0, 1.5)
    assert not occ(1.0, 1.0)
    st2 = S.from_house(h, (0.5, 0.5, math.pi / 2))  # the map turned: world +y is map +x
    i, j = int((1.0 - st2.x0) / st2.res), int((-2.5 - st2.y0) / st2.res)
    assert st2.occ[i, j]


def test_route_point_goes_round_the_wall_inside_the_window():
    h = _house()
    st = S.from_house(h, (0.0, 0.0, 0.0))
    r = S.Route(st, (5.0, 1.0))  # behind the wall: the way is round its top end (y > 3)
    p = r.point((1.0, 1.0), lambda xy: math.dist(xy, (1.0, 1.0)) < 2.2)
    assert p is not None
    assert p[1] > 1.8  # heads up toward the gap, not straight at the wall


def test_self_mask_drops_the_arms_and_keeps_a_table_edge():
    m = SelfMask("hips_crouch")
    arm = np.array([[0.15, 0.37, 0.9], [0.15, -0.37, 0.9]])  # the elbows' outside (the realistic LiDAR's self-hits)
    assert m.inside(arm).all()
    edge = np.array([[0.46, 0.0, 0.75], [0.0, 0.50, 0.75]])  # a table top 6 cm past the bumper; a shelf edge beside
    assert not m.inside(edge).any()
    chassis_side = np.array([[0.0, 0.37, 0.15]])  # a mixed return at the chassis' side
    assert m.inside(chassis_side).all()
