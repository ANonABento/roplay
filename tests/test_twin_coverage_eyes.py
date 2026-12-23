"""Audit B2 (SIM-26 / EYE-74): the eyes on the rendered twin at every stance the twin's coverage sweeps -- the real
12-08 stance, closer and farther (up to the head 1.14 m from the near edge), the table turned +-8 / 15 deg, the robot
turned on the spot +-8 deg, the head pitch at its range's ends. The scene the eyes hand the rehearsal
(to_tabletop) must be the twin's truth: the table's height, near edge and turn, every item within reach, the bin.

Slow (a render + the eyes per stance, ~10 s each): `pytest -m slow tests/test_twin_coverage_eyes.py`.
"""

import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
from roplay.sim.g2_model import G2_SRC  # noqa: E402

pytestmark = [pytest.mark.slow,
              pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")]

from roplay.sim.coverage import sweep_stances  # noqa: E402

STANCES = sweep_stances(eyes=True)
HEIGHT_TOL_M = 0.01  # the table top, eyes vs truth (the twin's depth noise ~2 mm at 1 m: tabletop.to_scene)
NEAR_TOL_M = 0.015  # the near edge (a seen one), eyes vs truth
YAW_TOL_DEG = 1.0  # the table's turn (B1's synthetic tests hold 1.5 deg at +-20)
ITEM_TOL_M = 0.03  # an item handed over: its centre vs the truth
REACH_ITEM_M = 0.95  # m from the robot's centre: an item closer than this is within the arms' reach at any sweep
#                     stance (eyes/tidy.within_reach at the real torso keeps 0.98 m and drops 1.09 m in this sweep)


@pytest.fixture(autouse=True)
def _fresh_bin_memory():
    from roplay.perception.eyes import checks

    checks._LAST_BIN.clear()
    yield


@pytest.mark.parametrize("i", range(len(STANCES)), ids=[s.name for s in STANCES])
def test_eyes_read_the_twin_at_every_stance(i):
    from roplay.perception.eyes.objects import look_objects, to_tabletop
    from roplay.perception.eyes.scene import build_scene
    from roplay.perception.eyes.twin import TwinSegmenter, demo_tabletop, stance_look_pose, twin_look

    st = STANCES[i]
    truth = demo_tabletop(i, stance=st)
    r, frames = twin_look(truth, stance_look_pose(st), i)
    assert frames.joints["idx13_head_joint3"] == pytest.approx(st.head_pitch, abs=1e-3)  # the stance's head pitch
    view = build_scene(frames)
    s = view.work_surface
    assert s is not None, st.name
    assert s.height == pytest.approx(st.height, abs=HEIGHT_TOL_M), st.name
    ov = look_objects(view, TwinSegmenter(r, truth))
    tm = to_tabletop(ov)
    t, T = tm.table, truth.table
    if t.near_edge_seen:
        assert t.near_x == pytest.approx(T.near_x, abs=NEAR_TOL_M), st.name
        assert math.degrees(t.yaw) == pytest.approx(math.degrees(T.yaw), abs=YAW_TOL_DEG), st.name
    else:  # unseen (the head looks past it): put at the chassis, the robot side of the true edge or within 5 cm of it
        assert abs(T.yaw) < 1e-9 and t.near_x <= T.near_x + 0.05, (st.name, t.near_x, T.near_x)
    # the twin's table under every true item it was handed
    for it in tm.items:
        assert t.contains(it.x, it.y), (st.name, it.name)
    # every true item within reach is handed over, where it is
    for it in truth.items:
        if math.hypot(it.x, it.y) >= REACH_ITEM_M:
            continue
        d = min((math.hypot(o.x - it.x, o.y - it.y) for o in tm.items), default=np.inf)
        assert d < ITEM_TOL_M, (st.name, it.name, d, ov.tidy_note, (tm.obstacle_note or {}).get("dropped"))
    # the bin: seen (it stands on the table, in view), never the placeholder
    assert tm.bin.absent is None, st.name
    assert math.hypot(tm.bin.x - truth.bin.x, tm.bin.y - truth.bin.y) < 0.05, st.name
    # no "the twin takes no yaw" warning any more (B1's S2 hand-over note): the twin got the turned table
    assert not [c for c in (ov.checks or []) if "takes no yaw" in c.get("what", "")]
    assert "table_handed" not in (tm.obstacle_note or {})
