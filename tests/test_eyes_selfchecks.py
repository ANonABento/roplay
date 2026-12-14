"""The eyes' self-checks (roplay/perception/eyes/checks.py: S1-S3) and the table / surface assumptions they
guard (audit docs/research/magic_numbers_audit_1208.md, batch B1), as properties over looks:

- real looks: 12-08 (the floor past the front edge: data/robot/eyes_1208_floor_past_edge), the four 12-05 looks
  kept in the repo (data/robot/eyes/looks_1205), and -- when on this machine -- the 11-30 mix looks
  (data/robot/items_1130/mix_*) and the 12-05 robot-day looks ($ROPLAY_REAL_LOOKS, default
  ~/roplay_data/thor_1205/roplay/eyes): items on the table stay items, nothing within reach on the table plane is
  dropped as "past the work table" (S1 quiet), and the 12-08 bug brought back makes S1 fire;
- synthetic looks rendered for the robot's real head camera at the 12-08 stance (a table box, items, a bin, the
  floor; build_scene as on the robot): stand distance 0.40-0.70 m, robot yaw +-20 deg, head pitch +-5 deg, a
  second surface, no table, no bin -- items on the table stay items and the checks fire when they should.
"""

import math
import os
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
from roplay.sim.g2_model import G2_SRC  # noqa: E402

pytestmark = pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")

from roplay.perception.eyes.checks import look_checks, say  # noqa: E402
from roplay.perception.eyes.objects import NoWorkSurface, objects_from_masks, to_tabletop  # noqa: E402
from roplay.perception.eyes.obstacles import handed_rect, rect_contains, table_rect, twin_has_yaw  # noqa: E402
from roplay.perception.eyes.scene import HeadFrames, build_scene, load_head_frames  # noqa: E402
from roplay.perception.eyes.tidy import tidy, within_reach  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LOOK_1208 = ROOT / "data" / "robot" / "eyes_1208_floor_past_edge"
ITEMS_1208 = {"red can": (0.793, -0.144), "blue can": (0.616, -0.129), "cube": (0.787, 0.058), "tin": (0.654, 0.072)}


@pytest.fixture(autouse=True)
def _fresh_bin_memory():
    """Each look here is its own scene (S3's "the bin moved since the last look" is for one sitting)."""
    from roplay.perception.eyes import checks

    checks._LAST_BIN.clear()
    yield


def _warns(checks, id_):
    return [c for c in checks if c["id"] == id_ and c["level"] in ("warn", "error")]


def _region_masks(view, surface_only: bool = True):
    """One mask per candidate region (its points' pixels, grown 2 px): a segmenter that sees what geometry sees."""
    from scipy import ndimage

    H, W = view.frames.color.shape[:2]
    s = view.work_surface
    si = next((i for i, x in enumerate(view.surfaces) if x is s), -1)
    out = {}
    for r in view.regions:
        if not r.candidate or (surface_only and r.surface != si):
            continue
        m = np.zeros((H, W), bool)
        px = view.pixels[r.idx]
        m[np.clip(px[:, 1], 0, H - 1), np.clip(px[:, 0], 0, W - 1)] = True
        out[f"obj_{len(out)}"] = ndimage.binary_dilation(m, iterations=2)
    return out


def _objects(view, bin_at=None):
    """The look's objects from region masks, tidied (bin_at: (x, y) of the region to label the bin)."""
    masks = _region_masks(view)
    ov = objects_from_masks(view, masks)
    if bin_at is not None and ov.objects:
        b = min(ov.objects, key=lambda o: math.hypot(o.pose[0] - bin_at[0], o.pose[1] - bin_at[1]))
        if math.hypot(b.pose[0] - bin_at[0], b.pose[1] - bin_at[1]) < 0.08:
            b.label = "bin"
    ov.tidy_note = tidy(ov)
    return ov


def _near(ov, xy, tol=0.04):
    return [o for o in ov.objects if math.hypot(o.pose[0] - xy[0], o.pose[1] - xy[1]) < tol]


# --- real looks -----------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def view_1208():
    return build_scene(load_head_frames(LOOK_1208))


def test_1208_items_stay_items_and_s1_is_quiet(view_1208):
    """The 12-08 look: the cans, cube and tin are items on the twin's table; no S1 / S3-table alarm."""
    ov = _objects(view_1208)
    for name, xy in ITEMS_1208.items():
        assert _near(ov, xy), (name, [(o.oid, o.pose[:2]) for o in ov.objects],
                               [(o.oid, o.pose[:2], w) for o, w in ov.scenery])
    hand = handed_rect(view_1208)
    for name, (x, y) in ITEMS_1208.items():
        assert rect_contains(hand, x, y), (name, hand)
    assert not _warns(ov.checks, "S1"), ov.checks
    meas = to_tabletop(ov)
    assert len(meas.items) >= 4 and not _warns(meas.obstacle_note["checks"], "S1")
    assert meas.obstacle_note["table_rect"]["rule"] == "ray crossing"


def test_1208_the_old_rule_makes_s1_fire(view_1208, monkeypatch):
    """Bring back the 12-08 bug (floor points say "no table" under themselves, not at their ray's crossing): the
    table is clipped to a patch and the items are dropped -- S1 fires (and S2: the rect keeps little of the
    plane). This is the check that would have caught 12-08."""
    from roplay.perception.eyes import obstacles

    monkeypatch.setattr(obstacles, "_below_at_crossing", lambda P, hgt, s, origin, below=None: P)
    view = build_scene(load_head_frames(LOOK_1208))
    ov = _objects(view)
    s1 = _warns(ov.checks, "S1")
    assert s1, ov.checks
    dropped = {o["oid"] for o in s1[0]["offenders"]}
    assert len(dropped) >= 3
    rect = table_rect(view)
    assert rect["coverage"] < 0.5 and _warns(ov.checks, "S2"), (rect, ov.checks)


def test_1208_table_yaw_and_near_edge(view_1208):
    """12-08: the robot stood ~3 deg off square (the edge runs 0.545 -> 0.578 m over y -0.2 -> 0.6). The edge line
    says so, the near edge matches the old one within 1 cm, and the yaw warning (5 deg) stays quiet."""
    s = view_1208.work_surface
    assert s.near_edge_seen and abs(s.near_x - 0.554) < 0.01
    assert -5.0 < math.degrees(s.yaw) < -1.0, s.edge
    ov = _objects(view_1208)
    assert not [c for c in ov.checks if c["id"] == "S2" and "from square" in c["what"]]
    if not twin_has_yaw():  # the twin's TableMeas has no yaw yet: it gets the table square, and S2 says so
        assert [c for c in ov.checks if c["id"] == "S2" and "takes no yaw" in c["what"]]


LOOKS_1205 = sorted((ROOT / "data" / "robot" / "eyes" / "looks_1205").glob("2026*"))


@pytest.mark.parametrize("d", LOOKS_1205, ids=[p.name for p in LOOKS_1205])
def test_1205_looks_keep_the_chosen_item_and_the_bin(d):
    """The 12-05 robot-day looks (frames + the robot's own SAM 3 masks): the item the person named and the bin
    are items, and nothing within reach on the table plane is dropped (S1 quiet)."""
    from roplay.perception.eyes.record import replay_look

    ov, look = replay_look(d)
    ids = {o.oid for o in ov.objects}
    if look["chosen"] in {o["oid"] for o in look["objects"]} and look["chosen"] not in dict(ov.tidy_note["merged"]):
        assert look["chosen"] in ids or look["chosen"] in {o.oid for o, why in ov.scenery if why != "past the work table"}
    if look.get("bin"):
        assert look["bin"] in ids
    assert not _warns(ov.checks, "S1"), ov.checks


def _robot_day_looks():
    roots = [Path(p).expanduser() for p in os.environ.get("ROPLAY_REAL_LOOKS", "~/roplay_data/thor_1205/roplay/eyes").split(":")]
    return sorted(p for r in roots if r.exists() for p in r.glob("*/*_look") if (p / "masks.npz").exists())


@pytest.mark.slow
@pytest.mark.parametrize("d", _robot_day_looks() or [None], ids=lambda p: p.name if p else "none")
def test_robot_day_looks_s1_quiet_and_named_items_kept(d):
    """Every saved 12-04/05 robot-day look on this machine: S1 never fires on a look where the person's item and
    the bin are where the look found them (it fires only when something within reach on the plane is left off)."""
    if d is None:
        pytest.skip("no robot-day looks here ($ROPLAY_REAL_LOOKS)")
    from roplay.perception.eyes.record import replay_look

    ov, look = replay_look(d)
    assert not [c for c in ov.checks if c["id"] == "S1" and c["level"] == "error"], ov.checks
    chosen = look.get("chosen")
    if chosen and chosen in {o["oid"] for o in look["objects"]} and chosen not in dict(ov.tidy_note["merged"]):
        assert chosen not in {o.oid for o, why in ov.scenery if why == "past the work table"}, (chosen, ov.checks)


def _mix_looks():
    for r in (ROOT / "data" / "robot" / "items_1130", ROOT.parents[2] / "data" / "robot" / "items_1130"
              if ROOT.parent.name == "worktrees" else ROOT / "_none"):
        got = sorted(p.with_suffix("") for p in r.glob("mix_*.json")) if r.exists() else []
        if got:
            return got
    return []


@pytest.mark.slow
@pytest.mark.parametrize("d", _mix_looks() or [None], ids=lambda p: p.name if p else "none")
def test_mix_looks_reachable_regions_on_the_plane_are_on_the_twin_table(d):
    """The 11-30 mix looks (a person at the table, a wall at the right): every candidate region on the work
    surface, within reach and inside the plane's outline, is on the twin's table -- or against the wall / a
    structure column the table stops at."""
    if d is None:
        pytest.skip("items_1130 mix looks not on this machine")
    v = build_scene(load_head_frames(d))
    s = v.work_surface
    hand = handed_rect(v)
    walls = hand.get("_structure_xy", np.zeros((0, 2)))
    si = next(i for i, x in enumerate(v.surfaces) if x is s)
    missed = []
    for r in v.regions:
        x, y = r.centre[:2]
        if r.surface != si or not r.candidate or not within_reach(r.centre, v.frames.joints):
            continue
        if not s.over(np.array([[x, y]]), -0.05)[0] or rect_contains(hand, x, y):
            continue
        if x < hand["near_x"]:  # in front of the table's near edge (the person's arm reaching over it, 11-30)
            continue
        if len(walls) and np.min(np.hypot(*(walls - [x, y]).T)) < 0.15:
            continue
        missed.append((r.rid, round(float(x), 3), round(float(y), 3)))
    assert not missed, (missed, {k: hand[k] for k in ("near_x", "far_x", "y0", "y1", "clipped")})


# --- synthetic looks: the robot's head camera, a rendered table ------------------------------------------
def _joints(pitch_delta: float = 0.0):
    import json

    j = json.loads((LOOK_1208 / "pose_tf.json").read_text())["joints"]
    j = {k: float(v) for k, v in j.items() if v is not None}
    j["idx13_head_joint3"] += pitch_delta
    return j


def _boxes_hit(o, d, boxes):
    """Nearest positive ray parameter t per ray (o: (3,), d: (N, 3)) over yawed boxes [(centre, half, yaw)]."""
    t = np.full(len(d), np.inf)
    for c, half, yaw in boxes:
        ca, sa = math.cos(yaw), math.sin(yaw)
        R = np.array([[ca, sa, 0.0], [-sa, ca, 0.0], [0.0, 0.0, 1.0]])  # world -> box
        oo = R @ (o - c)
        dd = d @ R.T
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (-np.asarray(half) - oo) / dd, (np.asarray(half) - oo) / dd
        tn = np.nanmax(np.minimum(t1, t2), axis=1)
        tf = np.nanmin(np.maximum(t1, t2), axis=1)
        hit = (tn <= tf) & (tf > 0) & (tn > 0)
        t = np.where(hit & (tn < t), tn, t)
    return t


def render(joints, boxes):
    """HeadFrames for the robot's head depth (registered to colour, as on the robot) of a world of boxes and the
    floor: camera-frame z of the nearest hit, in the profile's depth units."""
    from roplay.perception.eyes.scene import _Robot
    from roplay.perception.eyes.selfcal import HeadCalib, head_cameras

    R = _Robot.get()
    dcam, _ = head_cameras(R, joints, HeadCalib())
    W, H = R.P.cameras["head_color"].size
    v, u = np.mgrid[0:H, 0:W]
    rays = dcam.rays(u.ravel(), v.ravel())  # camera frame, z = 1: t is the camera depth
    T = np.asarray(dcam.T, float)
    d = rays @ T[:3, :3].T
    o = T[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        tf = np.where(d[:, 2] < 0, -o[2] / d[:, 2], np.inf)  # the floor, z = 0
    t = np.minimum(tf, _boxes_hit(o, d, boxes))
    z = np.where(np.isfinite(t) & (t < 4.0), t / dcam.scale, 0).reshape(H, W)
    colour = np.full((H, W, 3), 128, np.uint8)
    return HeadFrames(colour, [np.round(z).astype(np.uint16)], dict(joints), "synthetic", twin=True)


TABLE_H, TABLE_T = 0.76, 0.03


def table_world(near=0.55, yaw_deg=0.0, items=((0.18, -0.12), (0.22, 0.10), (0.30, -0.02)), bin_at=(0.40, 0.30),
                table=True, second=False, depth=0.8, length=1.6):
    """Boxes for a table (its near edge `near` m ahead on the robot's centre line, turned yaw_deg), 6 x 6 x 10 cm
    items at (u, v) in the table's own frame (u from the near edge), a 24 x 18 x 10 cm open bin, and optionally a
    second, bigger table further away and higher (out of reach, no items). Returns (boxes, items xy, bin xy)."""
    yaw = math.radians(yaw_deg)
    ca, sa = math.cos(yaw), math.sin(yaw)

    def world(u, v):  # table frame (u from the near edge along its depth, v across) -> robot frame
        x0 = near * ca  # the near edge crosses the robot's centre line at x = near / cos(yaw) ~ near
        return np.array([x0 + u * ca - v * sa, near * sa + u * sa + v * ca])

    boxes, items_xy, bin_xy = [], [], None
    if table:
        c = world(depth / 2, 0.0)
        boxes.append((np.r_[c, TABLE_H - TABLE_T / 2], (depth / 2, length / 2, TABLE_T / 2), yaw))
        for u, v in items:
            c = world(u, v)
            items_xy.append(c)
            boxes.append((np.r_[c, TABLE_H + 0.05], (0.03, 0.03, 0.05), yaw))
        if bin_at is not None:
            c = world(*bin_at)
            bin_xy = c
            bx, by, bh, w = 0.12, 0.09, 0.10, 0.008
            for du, dv, hx, hy in ((bx - w, 0, w, by), (-bx + w, 0, w, by), (0, by - w, bx, w), (0, -by + w, bx, w)):
                cc = world(bin_at[0] + du, bin_at[1] + dv)
                boxes.append((np.r_[cc, TABLE_H + bh / 2], (hx, hy, bh / 2), yaw))
            boxes.append((np.r_[c, TABLE_H + w / 2], (bx, by, w / 2), yaw))
    if second:  # a counter at the left, higher, bigger in view than the table: nothing on it within reach
        boxes.append((np.array([1.22, 1.15, 0.92 - TABLE_T / 2]), (0.77, 0.65, TABLE_T / 2), 0.0))
    return boxes, items_xy, bin_xy


def synthetic(pitch_delta=0.0, **kw):
    boxes, items_xy, bin_xy = table_world(**kw)
    view = build_scene(render(_joints(pitch_delta), boxes))
    return view, items_xy, bin_xy


CASES = {
    "stand 0.40": dict(near=0.40), "stand 0.55": dict(near=0.55), "stand 0.70": dict(near=0.70),
    "yaw -20": dict(yaw_deg=-20.0), "yaw -10": dict(yaw_deg=-10.0), "yaw +10": dict(yaw_deg=10.0),
    "yaw +20": dict(yaw_deg=20.0), "pitch -5": dict(pitch_delta=math.radians(-5)),
    "pitch +5": dict(pitch_delta=math.radians(5)), "stand 0.70 yaw +15": dict(near=0.70, yaw_deg=15.0),
}


@pytest.mark.parametrize("case", list(CASES))
def test_synthetic_items_on_the_table_stay_items(case):
    """Items 6 x 6 x 10 cm on the table within reach: each one is an item (not scenery), on the twin's table, and
    S1 is quiet; S2 says the robot isn't square iff it is more than 5 deg off."""
    kw = CASES[case]
    view, items_xy, bin_xy = synthetic(**kw)
    s = view.work_surface
    assert s is not None and abs(s.height - TABLE_H) < 0.01, [(x.label, x.height) for x in view.surfaces]
    yaw = kw.get("yaw_deg", 0.0)
    if s.near_edge_seen and abs(yaw) >= 5:
        assert abs(math.degrees(s.yaw) - yaw) < 1.5, (s.edge, yaw)
    ov = _objects(view, bin_at=bin_xy)
    for xy in items_xy:
        if not within_reach(np.r_[xy, TABLE_H + 0.05], view.frames.joints):
            continue
        assert _near(ov, xy), (case, xy, [(o.oid, o.pose[:2], w) for o, w in ov.scenery], table_rect(view))
    assert not _warns(ov.checks, "S1"), ov.checks
    squareness = [c for c in ov.checks if c["id"] == "S2" and "from square" in c["what"]]
    assert bool(squareness) == (abs(yaw) > 5 and s.near_edge_seen), (case, ov.checks, s.edge)
    meas = to_tabletop(ov)
    assert len(meas.items) >= sum(1 for xy in items_xy if within_reach(np.r_[xy, TABLE_H + 0.05], view.frames.joints))


def test_synthetic_second_surface_doesnt_take_over():
    """A counter beside the work table, higher and bigger in view (EYE-22: the old rule took the biggest plane):
    the work surface is still the table holding the items within reach, and S3 says the biggest plane wasn't
    chosen."""
    view, items_xy, _ = synthetic(second=True, depth=0.45, length=0.7, bin_at=None)
    s = view.work_surface
    assert abs(s.height - TABLE_H) < 0.01, [(x.label, round(x.height, 3), x.n_points) for x in view.surfaces]
    ch = view.surface_choice
    assert len(ch["surfaces"]) == 2 and ch["chosen"] != ch["biggest"], ch  # the counter is the bigger plane
    ov = _objects(view)
    for xy in items_xy:
        assert _near(ov, xy), xy
    assert [c for c in ov.checks if c["id"] == "S3" and "not the biggest" in c["what"]], ov.checks


def test_synthetic_no_table_is_an_honest_answer():
    """Only the floor in view: no work surface; the checks say "I can't see the table" and to_tabletop raises
    NoWorkSurface (not a TypeError on a None table)."""
    view, _, _ = synthetic(table=False)
    assert view.work_surface is None
    ov = objects_from_masks(view, {})
    ov.tidy_note = tidy(ov)
    assert say(ov.checks) == "I can't see the table"
    assert [c for c in ov.checks if c["id"] == "S3" and c["level"] == "error"]
    with pytest.raises(NoWorkSurface) as e:
        to_tabletop(ov)
    assert "can't see the table" in str(e.value) and e.value.checks


def test_synthetic_no_bin_is_flagged_not_faked():
    """No bin on the table: the scene's bin is the out-of-the-way placeholder marked absent, the obstacle note
    lists it, and the checks say "I can't see the bin"."""
    view, items_xy, _ = synthetic(bin_at=None)
    ov = _objects(view)
    meas = to_tabletop(ov)
    assert meas.bin.fit and meas.bin.fit.get("absent") is True
    assert meas.obstacle_note.get("absent") == ["bin"]
    assert say(meas.obstacle_note["checks"]) == "I can't see the bin"
    assert len(meas.items) == len(items_xy)


def test_look_checks_log_loudly_once(caplog, view_1208):
    """Each check is logged once per look at WARNING / ERROR (not again when to_tabletop re-runs them)."""
    import logging

    ov = objects_from_masks(view_1208, {})
    ov.tidy_note = tidy(ov)  # no objects: no bin -> S3 warning
    with caplog.at_level(logging.WARNING, logger="roplay.eyes.checks"):
        look_checks(ov)
        look_checks(ov)
    lines = [r for r in caplog.records if "no bin seen" in r.getMessage()]
    assert len(lines) <= 1 and all(r.levelno >= logging.WARNING for r in lines)


def test_drop_check_refuses_an_absent_bin():
    """The drop check never judges a drop against the placeholder bin (EYE-39): "unchecked"."""
    from types import SimpleNamespace

    from roplay.perception.drop_check import DropCheck, Frame

    dc = DropCheck.__new__(DropCheck)  # (no model needed for this branch)
    meas = SimpleNamespace(bin=SimpleNamespace(fit={"absent": True}), table=None)
    f = Frame(np.zeros((4, 4), np.uint16), {"idx11_head_joint1": 0.0})
    v = dc.check(f, f, meas)
    assert v.where == "unchecked" and "no bin" in v.why
