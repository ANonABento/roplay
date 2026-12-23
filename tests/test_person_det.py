"""Follow-me's learned person detector + re-id (ROPLAY_FOLLOW_DETECTOR, default off): decoding, the floor lifting on a
recorded head frame, the fusion with the depth rule, the fallback, re-id in the tracker, and the sim emulation."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from roplay.perception import person_det as pd
from roplay.perception.person_det import PersonBox, decode
from roplay.runtime.navigation import person_boxes as pb
from roplay.runtime.navigation import person_det_emul as emu
from roplay.runtime.navigation.person_reid import REJECT, ReidGate
from roplay.runtime.navigation.person_tracker import PersonTracker
from roplay.runtime.navigation.table_eyes import people_seen

FRAMES = Path(__file__).parent / "data" / "person_det_frames.npz"  # 12-22: robot 1 look-around frames (nav_1221),
#   head depth points at stride 4 in the body band + RF-DETR-S boxes + the hand-checked truth boxes


# --- decoding -----------------------------------------------------------------------------------------------------
def test_decode_keeps_person_class_over_threshold_highest_first():
    boxes = np.array([[0.5, 0.5, 0.2, 0.4], [0.25, 0.5, 0.1, 0.2], [0.8, 0.5, 0.1, 0.1]], np.float32)
    logits = np.full((3, 91), -9.0, np.float32)
    logits[0, 1], logits[1, 1], logits[2, 62] = 0.5, 2.0, 5.0  # person 0.62, person 0.88, a chair
    out = decode(boxes, logits, (640, 400), min_score=0.5)
    assert [round(b.score, 2) for b in out] == [0.88, 0.62]
    b = out[1]
    assert (b.x0, b.y0, b.x1, b.y1) == pytest.approx((256.0, 120.0, 384.0, 280.0))


def test_flag_off_means_no_detector(tmp_path):
    assert pd.make_person_detector(env={}) is None
    assert pd.make_embedder(env={}) is None
    # on, but no model file: None (the caller keeps the depth rule), no exception
    env = {pd.FLAG_ENV: "1", pd.MODEL_ENV: str(tmp_path / "missing.onnx"),
           pd.REID_MODEL_ENV: str(tmp_path / "missing_reid.onnx")}
    assert pd.make_person_detector(env=env) is None
    assert pd.make_embedder(env=env) is None
    assert pb.make_person_vision(env=env) is None


# --- the fallback ---------------------------------------------------------------------------------------------------
class _Det:
    def __init__(self, ms=5.0, fail=False):
        self.ms, self.fail, self.calls = ms, fail, 0

    def detect(self, rgb):
        self.calls += 1
        if self.fail:
            raise RuntimeError("engine gone")
        return [PersonBox(0, 0, 10, 10, 0.9)]


def test_guard_falls_back_when_slow_and_retries_later():
    t = [0.0]
    d = _Det(ms=pb.SLOW_MS + 10)
    g = pb.DetectorGuard(d, clock=lambda: t[0])
    got = [g.run(np.zeros((4, 4, 3), np.uint8)) for _ in range(pb.SLOW_N + 3)]
    assert all(x is not None for x in got[:pb.SLOW_N]) and all(x is None for x in got[pb.SLOW_N:])
    assert g.fallbacks == 1 and d.calls == pb.SLOW_N
    t[0] = pb.RETRY_S + 1
    d.ms = 5.0
    assert g.run(np.zeros((4, 4, 3), np.uint8)) is not None


def test_guard_falls_back_on_error():
    g = pb.DetectorGuard(_Det(fail=True), clock=lambda: 0.0)
    assert g.run(np.zeros((4, 4, 3), np.uint8)) is None and g.fallbacks == 1


# --- lifting on a recorded frame ----------------------------------------------------------------------------------
def _frame(name):
    z = np.load(FRAMES)
    return (z[f"{name}_pts"].astype(float), z[f"{name}_uv"].astype(float), tuple(z[f"{name}_cam"]),
            [PersonBox(*b[:4], 1.0) for b in z[f"{name}_gt"]], [PersonBox(*b) for b in z[f"{name}_det"]])


def test_lift_recorded_person_lands_on_their_floor_spot():
    pts, uv, cam, gt, det = _frame("person")
    lg = pb.lift_boxes(gt, pts, uv, (0.0, 0.0, 0.0), cam)
    ld = pb.lift_boxes([b for b in det if b.score >= pd.MIN_SCORE], pts, uv, (0.0, 0.0, 0.0), cam)
    assert len(ld.xy) == 1 and not ld.unplaced
    r = math.hypot(*ld.xy[0])
    assert 1.8 < r < 3.0  # seated at the desk ~2.3 m out (the look's range)
    assert min(math.dist(ld.xy[0], g) for g in lg.xy) < 0.3


def test_lift_moves_with_the_robot_pose():
    pts, uv, cam, _, det = _frame("person")
    a = pb.lift_boxes(det, pts, uv, (0.0, 0.0, 0.0), cam).xy[0]
    b = pb.lift_boxes(det, pts, uv, (1.0, 2.0, math.pi / 2), cam).xy[0]
    assert b == pytest.approx((1.0 - a[1], 2.0 + a[0]), abs=1e-6)


def test_recorded_shelf_frame_no_person_either_way():
    pts, uv, cam, gt, det = _frame("shelf")
    assert not gt and not [b for b in det if b.score >= pd.MIN_SCORE]
    assert people_seen(pts, (), (0.0, 0.0, 0.0), cam, uv=uv) == []


def test_box_without_depth_is_unplaced():
    pts, uv, cam, _, _ = _frame("person")
    far = PersonBox(600, 390, 639, 399, 0.9)  # a corner with no body-band points
    out = pb.lift_boxes([far], pts, uv, (0.0, 0.0, 0.0), cam)
    assert out.xy == [] and out.unplaced == [far]


# --- people_seen's kinds hook changes nothing -----------------------------------------------------------------------
def _column(x, y, top, n=400, w=0.3, seed=0):
    r = np.random.default_rng(seed)
    return np.c_[x + r.uniform(-0.05, 0.05, n), y + r.uniform(-w / 2, w / 2, n), r.uniform(0.35, top, n)]


def test_people_seen_kinds_hook_pins_output():
    pts = np.r_[_column(2.0, 0.0, 1.7), _column(3.0, 1.0, 1.75, seed=1)]
    kinds: list = []
    a = people_seen(pts, (), (0.0, 0.0, 0.0), (0.1, 0.0))
    b = people_seen(pts, (), (0.0, 0.0, 0.0), (0.1, 0.0), kinds=kinds)
    assert a == b and len(a) == 2 and kinds == ["whole", "whole"]


# --- fusion -------------------------------------------------------------------------------------------------------
def test_fuse_modes():
    det = [(2.0, 0.0), (4.0, 1.0)]
    depth = [(2.1, 0.05), (3.0, -1.0), (1.0, 1.0)]  # one matches; a coat rack ("whole"); legs cut off ("cut")
    kinds = ["whole", "whole", "cut"]
    assert pb.fuse(det, depth, "det") == [(2.0, 0.0), (4.0, 1.0)]
    assert pb.fuse(det, depth, "and") == [(2.1, 0.05)]
    assert pb.fuse(det, depth, "or", depth_kinds=kinds) == [(1.0, 1.0), (2.1, 0.05), (3.0, -1.0), (4.0, 1.0)]
    assert pb.fuse(det, depth, "veto", depth_kinds=kinds) == [(1.0, 1.0), (2.1, 0.05), (4.0, 1.0)]
    idx = pb.fuse_idx(det, depth, "veto", depth_kinds=kinds)
    assert [k for _, k in idx] == [None, 0, 1]


def test_vision_drops_a_coat_rack_the_depth_rule_takes_for_a_person():
    rack = _column(2.0, 0.0, 1.8)  # 1.8 m tall, 0.3 m wide: the depth rule's person
    depth = people_seen(rack, (), (0.0, 0.0, 0.0), (0.1, 0.0))
    assert len(depth) == 1
    v = pb.PersonVision(type("NoOne", (), {"ms": 3.0, "detect": lambda self, rgb: []})(), clock=lambda: 0.0,
                        env={pb.FUSE_ENV: "veto"})
    uv = np.zeros((len(rack), 2))
    got = v.people(np.zeros((400, 640, 3), np.uint8), rack, uv, (0.0, 0.0, 0.0), (0.1, 0.0), depth, ["whole"])
    assert got == ([], [])
    assert v.people(None, rack, uv, (0.0, 0.0, 0.0), (0.1, 0.0), depth, ["whole"]) is None  # no colour: depth rule


# --- re-id ----------------------------------------------------------------------------------------------------------
def _e(*v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def test_reid_gate_prefers_appearance_and_rejects_strangers():
    g = ReidGate()
    g.enrol(_e(1, 0, 0))
    ours, other = _e(1, 0.2, 0), _e(0.2, 1, 0)
    assert g.choose([((1.0, 0.0), other), ((1.2, 0.0), ours)], (1.0, 0.0), 0.6) == 1  # nearer, but not them
    assert g.choose([((1.0, 0.0), other)], (1.0, 0.0), 0.6) is None  # a stranger alone in our spot
    assert float(other @ _e(1, 0, 0)) < REJECT
    assert g.choose([((1.0, 0.0), None)], (1.0, 0.0), 0.6) == 0  # depth-only point: as before


def test_reid_learns_only_from_clear_sightings():
    g = ReidGate()
    g.enrol(_e(1, 0, 0))
    g.learn(_e(0, 1, 0))  # doubtful: not learnt
    assert g.template @ _e(1, 0, 0) == pytest.approx(1.0)
    g.learn(_e(1, 0.3, 0))
    assert 0.99 < g.template @ _e(1, 0, 0) < 1.0


def _cross(reid: bool, seed: int) -> bool:
    """Two people pass each other inside the gate (ours walking +x, the other -x, 0.3 m apart sideways) while the
    head misses ours for a few frames: True if the track ends on ours."""
    rng = np.random.default_rng(seed)
    st = emu.EmuState()
    tr = PersonTracker(use_lidar=False)
    if reid:
        from roplay.runtime.navigation.person_reid import ReidGate as G

        tr.reid = G()
    pose = (0.0, 0.0, 0.0)
    ours = lambda t: (2.0 + 0.8 * t, 0.0)  # noqa: E731
    other = lambda t: (4.0 - 0.8 * t, 0.3)  # noqa: E731
    e0 = emu.person_embedding(0, rng, state=st)
    tr.start(0.0, [ours(0.0), other(0.0)], (2.0, 0.0), embs=[e0, emu.person_embedding(1, rng, state=st)])
    for k in range(1, 40):
        t = k * 0.1
        seen = [(emu.SimPerson(0, ours(t), 2.5), 0), (emu.SimPerson(1, other(t), 2.5), 1)]
        if 10 <= k <= 14:  # ours hidden behind the other as they pass
            seen = seen[1:]
        people = [p.xy for p, _ in seen]
        embs = [emu.person_embedding(i, rng, state=st) for _, i in seen]
        tr.update(t, pose, people, (), embs=embs if reid else None)
    end = (tr.track.x, tr.track.y)
    return math.dist(end, ours(3.9)) < math.dist(end, other(3.9))


def test_reid_keeps_ours_through_a_crossing_the_motion_gate_loses():
    motion = sum(_cross(False, s) for s in range(20))
    with_reid = sum(_cross(True, s) for s in range(20))
    assert with_reid >= 19 and with_reid > motion


def test_tracker_without_embeddings_is_unchanged():
    a, b = PersonTracker(use_lidar=False), PersonTracker(use_lidar=False)
    b.reid = ReidGate()
    for tr in (a, b):
        tr.start(0.0, [(2.0, 0.0)], (2.0, 0.0))
    for k in range(1, 6):
        oa = a.update(0.1 * k, (0, 0, 0), [(2.0 + 0.1 * k, 0.0)])
        ob = b.update(0.1 * k, (0, 0, 0), [(2.0 + 0.1 * k, 0.0)])
        assert oa == ob


# --- emulation ------------------------------------------------------------------------------------------------------
def test_emulated_reid_sims_match_the_measured():
    rng = np.random.default_rng(0)
    st = emu.EmuState()
    same, diff = [], []
    for k in range(20):  # 20 pairs of people (each pair's likeness varies, as real people's)
        a = [emu.person_embedding(2 * k, rng, state=st) for _ in range(100)]
        b = [emu.person_embedding(2 * k + 1, rng, state=st) for _ in range(100)]
        same += [a[i] @ a[i + 1] for i in range(0, 98, 2)]
        diff += [a[i] @ b[i] for i in range(100)]
    same, diff = np.array(same), np.array(diff)
    R = emu.MEASURED
    assert abs(same.mean() - R.same_mean) < 0.03 and abs(diff.mean() - R.diff_mean) < 0.05
    assert abs(same.std() - R.same_sd) < 0.03 and abs(diff.std() - R.diff_sd) < 0.04


def test_emulated_detections_follow_the_rates():
    rng = np.random.default_rng(1)
    st = emu.EmuState()
    n = 3000
    near = sum(bool(emu.emulate([emu.SimPerson(0, (2, 0), 2.0)], rng, state=st)) for _ in range(n)) / n
    hidden = sum(bool(emu.emulate([emu.SimPerson(0, (2, 0), 2.0, visible=0.05)], rng, state=st)) for _ in range(200))
    far = sum(bool(emu.emulate([emu.SimPerson(0, (8, 0), 8.0)], rng, state=st)) for _ in range(200))
    fp = sum(len(emu.emulate([], rng, clutter=[(1, 1)], state=st)) for _ in range(n)) / n
    assert near > 0.97 and hidden == 0 and far == 0
    assert abs(fp - emu.MEASURED.fp_per_clutter) < 0.01
    d = emu.emulate([emu.SimPerson(7, (2, 0), 2.0)], np.random.default_rng(3), state=emu.EmuState())
    assert d and d[0].pid == 7 and d[0].emb.shape == (emu.MEASURED.emb_dim,)


def test_reid_reacquire_needs_several_looks():
    g = ReidGate()
    g.enrol(_e(1, 0, 0))
    stranger = _e(0.55, 0.835, 0)  # sim 0.55: passes REJECT, a lone look would be taken
    assert all(g.choose([((1.0, 0.0), stranger)], (1.0, 0.0), 0.8, unseen_s=1.0) is None for _ in range(10))
    ours = _e(0.85, 0.527, 0)  # sim 0.85
    got = [g.choose([((1.0, 0.0), ours)], (1.0, 0.0), 0.8, unseen_s=1.0) for _ in range(3)]
    assert got == [None, None, 0]
