"""The body-share fit of a phased gesture (roplay.runtime.g2.real_gestures module doc, 9; 12-15: the session bow in front
of a real table bows less instead of being refused):

- clip_phases.body_share scales the torso's and head's excursion only, the arms' columns untouched;
- a phased gesture at a share is made apart (its own piece names) with the arms' part as it is;
- only a refusal for want of space is retried smaller; any other stands, rehearsed once;
- in the twin from the robot's tucked start pose: the vendor bow plays whole in the open, with a smaller torso / head
  share before a table (every piece through check_rehearsal, the chain's join check), more of it the farther the table,
  and the share found is tried first next time.
"""


import numpy as np
import pytest

from tests.test_charctl_m1 import FACTORY, _twin_rg, needs_vendor

from roplay.factory.gesture import clip_phases as C
from roplay.runtime.g2 import chain as CH

# The G2's tucked start pose (the robot's own, read 12-15 at the start of a session; the console's start pose).
TUCKED = {"idx01_body_joint1": -0.6899, "idx02_body_joint2": 1.5603, "idx03_body_joint3": -0.8642,
          "idx04_body_joint4": 0.0, "idx05_body_joint5": 0.0, "idx11_head_joint1": 0.0, "idx12_head_joint2": 0.0,
          "idx13_head_joint3": 0.3535, "idx21_arm_l_joint1": 0.9914, "idx22_arm_l_joint2": -0.9491,
          "idx23_arm_l_joint3": -1.9667, "idx24_arm_l_joint4": -2.35, "idx25_arm_l_joint5": -0.0076,
          "idx26_arm_l_joint6": 0.0032, "idx27_arm_l_joint7": -0.0148, "idx61_arm_r_joint1": -1.0834,
          "idx62_arm_r_joint2": -0.8976, "idx63_arm_r_joint3": 1.9658, "idx64_arm_r_joint4": -2.35,
          "idx65_arm_r_joint5": 0.0013, "idx66_arm_r_joint6": 0.0029, "idx67_arm_r_joint7": 0.0485}


def _profile():
    from roplay.embodiment.profile import load_profile
    from roplay.factory.planner.skill import PROFILE

    return load_profile(PROFILE)


def test_body_share_scales_the_torso_and_head_only():
    P = _profile()
    names = ["idx02_body_joint2", "idx13_head_joint3", "idx61_arm_r_joint1", "idx64_arm_r_joint4"]
    K = np.array([[1.0, 0.3, -1.0, -2.0], [1.5, 0.5, -0.5, -1.0], [1.2, 0.4, -0.8, -1.5]])
    S = C.body_share(K, names, P, 0.5)
    assert np.allclose(S[0], K[0])  # about its first knot
    assert np.allclose(S[:, :2] - K[0, :2], 0.5 * (K[:, :2] - K[0, :2]))
    assert np.array_equal(S[:, 2:], K[:, 2:])  # the arms as they are
    assert np.array_equal(C.body_share(K, names, P, 1.0), K)
    with pytest.raises(ValueError):
        C.body_share(K, names, P, 0.0)


def test_only_a_refusal_for_want_of_space_counts_as_no_room():
    from roplay.runtime.g2.real_gestures import _no_room

    assert _no_room({"say": "Not started: no room for x__way_in here even at 100% of its size: ..."})
    assert _no_room({"contacts": ["arm_r_link4|table"]}) and _no_room({"clearance_violations": 3})
    assert not _no_room({"say": "Not started: x was timed under the 'vendor_limits' speed class and a joint goes past"})
    assert not _no_room({"verdict": "error", "say": "RuntimeError: no twin"})


needs_twin = pytest.mark.skipif(not FACTORY.is_dir(), reason="the factory registry is not on this machine")


@needs_vendor
@needs_twin
def test_a_phased_gesture_at_a_share_is_made_apart_with_its_arms_as_they_are():
    rg, _ = _twin_rg(C.load_config())
    rg.rest_pose = lambda: dict(TUCKED)
    full, half = rg.phased("bow"), rg.phased("bow", 0.5)
    assert full.share == 1.0 and half.share == 0.5 and full.body_rad > 0.1  # (the vendor bow pitches the torso)
    assert {m.name for m in full.manifests()}.isdisjoint(m.name for m in half.manifests())
    assert all(m.name in rg._piece_manifests for m in full.manifests() + half.manifests())
    from roplay.factory.gesture.skill import GestureParams
    from roplay.factory.gesture.timing import decode

    p = GestureParams.model_validate(full.stroke.params)
    F, H = decode(full.stroke.params["knots"]), decode(half.stroke.params["knots"])
    body = C.body_cols(p.joints, rg.r.profile)
    arms = [c for c in range(len(p.joints)) if c not in body]
    assert np.allclose(F[:, arms], H[:, arms], atol=1e-3)
    # (the stroke's torso / head motion halved -- its shape the same, wherever the range kept it: the tape's int16
    # encoding to ~1e-3)
    assert np.allclose(H[:, body] - H[0, body], 0.5 * (F[:, body] - F[0, body]), atol=2e-3)
    # and where the robot bows from: the way in's pose is half as far from the rest pose on the pitch joint
    j = p.joints.index("idx02_body_joint2")
    wf, wh = decode(full.way_in.params["knots"])[0], decode(half.way_in.params["knots"])[0]
    names = GestureParams.model_validate(full.way_in.params).joints
    k = names.index(p.joints[j])
    assert abs((wh[k] - TUCKED[p.joints[j]]) - 0.5 * (wf[k] - TUCKED[p.joints[j]])) < 2e-3


@needs_vendor
@needs_twin
def test_a_refusal_not_for_space_is_not_tried_smaller():
    rg, _ = _twin_rg(C.load_config())
    calls = []

    def refuse(manifest, meas, joints, klass):
        calls.append(manifest.name)
        return {"verdict": "refused", "ran": False, "say": "Not started: it is not cleared for the real robot"}, None

    rg._rehearse = refuse
    res, plan, bad = rg._chained("bow", rg.phased("bow"), _table(0.49), dict(TUCKED), "vendor_limits")
    assert bad and plan is None and len(calls) == 1 and "body_share" not in res


def _table(near_x, height=0.78):
    """The open world's table brought to `near_x` (m from the robot) at `height`, its bin with it, nothing on it."""
    from roplay.factory.gesture import worlds as W

    o = W.table_meas("open", 0)
    dx = o.table.near_x - near_x
    return o.model_copy(update={"table": o.table.model_copy(update={"near_x": near_x, "height": height}), "items": [],
                                "bin": o.bin.model_copy(update={"x": o.bin.x - dx})})


@needs_vendor
@needs_twin
def test_the_bow_bows_less_before_a_table_and_whole_in_the_open(monkeypatch):
    from roplay.factory.gesture import worlds as W
    from roplay.factory.gesture.skill import MIN_SCALE

    monkeypatch.setenv("ROPLAY_OPERATOR_ONLY", "1")  # (the session's operator-only speeds: vendor_limits)
    rg, _ = _twin_rg(C.load_config())
    rg.rest_pose = lambda: dict(TUCKED)
    klass = "vendor_limits"
    start = dict(TUCKED)

    res, plan, bad = rg._chained("bow", rg.phased("bow"), W.table_meas("open", 0), start, klass)
    assert not bad and res["scale"] == 1.0 and "body_share" not in res

    near = _table(0.49)  # (the 12-15 table: its near edge 0.49 m ahead, 0.78 m high)
    _, _, full_bad = rg._chain_once("bow", rg.phased("bow"), near, start, klass)
    assert full_bad and "no room" in full_bad[0]  # (the whole bow does not fit there)
    res, plan, bad = rg._chained("bow", rg.phased("bow"), near, start, klass)
    assert not bad, bad
    share = res["scale"]
    assert MIN_SCALE <= share < 1.0 and res["body_share"]["found"] == share
    assert all(v["verdict"] == "pass" for v in res["pieces"].values())
    assert set(res["pieces"]) == {CH.WAY_IN, CH.STROKE, CH.WAY_OUT}
    # it starts where the robot is and ends at the rest pose
    assert all(abs(plan.start[j] - start[j]) < 1e-5 for j in CH.body_joints(rg.r.profile))
    assert np.abs(plan.q[-1] - [start[j] for j in plan.names]).max() < 1e-3
    # a bow still: the torso pitches at least MIN_SCALE of the full bow's pitch
    full_plan = rg._chained("bow", rg.phased("bow"), W.table_meas("open", 0), start, klass)[1]
    pitch = [plan.names.index(j) for j in ("idx02_body_joint2",)]
    assert np.ptp(plan.q[:, pitch]) >= MIN_SCALE * np.ptp(full_plan.q[:, pitch]) - 1e-3

    # the share found is tried first next time (one rehearsal round, not a search)
    again, _, bad2 = rg._chained("bow", rg.phased("bow"), near, start, klass)
    assert not bad2 and again["body_share"]["tried"] == [share]

    # a table farther away: more of the bow
    farther, _, bad3 = rg._chained("bow", rg.phased("bow"), _table(0.60), start, klass)
    assert not bad3 and farther["scale"] >= share
