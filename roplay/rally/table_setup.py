"""Auto setup at a ping pong table (12-13): the robot is wheeled to a table and calibrates itself to it.

    res = run_setup(sensors, head_to, profile, cfg, rig, base_z)    # head looks -> table -> pose -> stance -> checks
    write_session(path, res)                                         # the session calibration file
    table = session_table(path) or <the profile / venue numbers>     # what the rally stack reads

Steps (everything reuses the existing eyes; no new detector):
1. **Looks.** The head turns to LOOK_YAWS at LOOK_PITCH; each look's head depth (median of LOOK_FRAMES frames, the
   noise of one frame halved) becomes base_link points with that look's joints (`head_depth.head_depth_points`, the
   demo-1 depth reading) and the looks are merged: base_link doesn't move while the head does.
2. **Table.** `head_depth.table_from_depth` on the merged points (the demo-1 surface finder, the end-line / side-edge
   fits snapped to ITTF, the net when seen): the table frame relative to the robot, its four corners, the top's height
   over the floor; the net's height from the points over the middle line (`net_height`).
3. **Robot pose** in the table frame (x along the table toward the person, y to the robot's left, yaw).
4. **Stance.** Torso height for the table's height (`stance_for_table`: the leaned player's stance with its crouch
   changed so the shoulder keeps its height over the top -- the swing library and every ready pose were made for that
   height), and the head pose that keeps the most of the play in both stereo images (`pick_head`: the far court and
   the person's hitting zone, the net, our end and the contact window).
5. **Checks + advice.** Placement against the target spot (`setup_stand` in the venue file: the leaned stance's
   standoff 0.764 and 0.30 m left of centre, the scorecard's), corrected for the torso's own shoulder shift; outside
   PLACE_TOL_M / PLACE_TOL_DEG it says where to roll it ("30 cm left, turn 10 deg right"). Reach: the zone poses the
   arm can hold along the end line from there (`routine.zones_for`, the same IK + gate as the rally). View: which key
   points are in both images at the chosen head pose.
6. **Session file** (JSON): the rally stack reads its table frame in place of the hand-entered stand (the profile /
   venue numbers stay the fallback when there is no file).

Time budget: < 15 s (one-off). Looks ~1.5 s each on the robot (head move at HEAD_LOOK_VEL + settle + 5 frames at 30
fps); the fit ~0.3 s; the head pick ~1 s (grid of FKs); reach ~2 s (IK at 30 end-line points). `SetupResult.timing`
reports each.
"""

from __future__ import annotations

import json
import math
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

from roplay.rally.ballistics import NET_H, TABLE_X, TABLE_Y
from roplay.rally.geometry import TableFrame

VENUE = Path(__file__).resolve().parents[2] / "configs" / "venues" / "ping_pong_table.yaml"
SESSION_VERSION = 1
HEAD_YAW, HEAD_ROLL, HEAD_PITCH = "idx11_head_joint1", "idx12_head_joint2", "idx13_head_joint3"
TORSO_KNEE, TORSO_HIP = "idx01_body_joint1", "idx02_body_joint2"
LOOK_YAWS = (0.45, 0.0, -0.45)  # rad (+ = left): three looks; the head stereo / depth is ~82 deg wide, so +-0.45 rad
#                                  (26 deg) covers a table from 40 cm off its middle and turned 20 deg (the twin test)
LOOK_PITCH_DOWN = 0.30  # rad down from level for the looks: the table top 0.5-3 m ahead, ~0.5 m under the head
LOOK_FRAMES = 3  # head depth frames per look, median (calibrate_table uses 5 for one look; 3 x 3 looks = 9 frames)
PLACE_TOL_M = 0.05  # placement within this of the target spot needs no move (the twin test checks it costs no returns)
PLACE_TOL_DEG = 3.0
HEAD_GRID_STEP = 0.05  # rad, the head pose grid of `pick_head`
SHOULDER_BODY = "arm_r_link1"  # the playing shoulder's first link (the rally's arm is the right one)
CROUCH_SEARCH = np.linspace(-0.6, 0.6, 121)  # rad of crouch tried by `stance_for_table` (0.01 rad steps)


def target_stand() -> Dict[str, float]:
    """The spot the robot should stand on (venue `setup_stand`): base_link `standoff` behind its end line, `y` to the
    left of the centre line, square to the table."""
    s = yaml.safe_load(VENUE.read_text())["setup_stand"]
    return {"standoff": float(s["standoff"]), "y": float(s["y"]), "yaw": 0.0}


# --- 1-2: looks and the table -----------------------------------------------------------------------------------
def merged_looks(sensors, head_to: Callable[[Dict[str, float]], None], looks: Sequence[Dict[str, float]],
                 frames: int = LOOK_FRAMES, wait: Callable[[float], None] = time.sleep):
    """(points base_link, at_border, per-look counts): each look's median head depth as points."""
    from roplay.rally.head_depth import head_depth_points

    pts, brd, counts = [], [], []
    for q in looks:
        head_to(q)
        deps = []
        for _ in range(frames * 6):
            r = sensors.head_depth()
            if r is not None and (not deps or not np.array_equal(r[1], deps[-1])):
                deps.append(r[1])
            if len(deps) >= frames:
                break
            wait(1.0 / 30)
        if not deps:
            counts.append(0)
            continue
        st = np.stack(deps).astype(float)
        st[st == 0] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nan_to_num(np.nanmedian(st, 0), nan=0).astype(np.uint16)
        p, b = head_depth_points(med, sensors.joints(), stride=1, border=True)
        pts.append(p)
        brd.append(b)
        counts.append(len(p))
    if not pts:
        return np.zeros((0, 3)), np.zeros(0, bool), counts
    return np.concatenate(pts), np.concatenate(brd), counts


def table_height(table: TableFrame, base_z: float) -> float:
    """The top's height over the floor (m): the table frame's origin in base_link, + base_link over the floor."""
    return float(table.to_base(np.zeros(3))[2] + base_z)


NET_BAND_M = 0.06  # m either side of the middle line: points of the net
NET_TOP_Q = 0.97  # quantile of the net points' heights = its top band (a stray point over it is noise)
NET_MIN_PTS = 30


def net_height(pts_base: np.ndarray, table: TableFrame) -> Optional[float]:
    """The net's height over the top (m) from the points over the middle line, inside the sidelines; None if too few."""
    p = np.array([table.to_table(x) for x in pts_base]) if len(pts_base) < 2000 else (pts_base @ table.R.T + table.t)
    sel = (np.abs(p[:, 0]) < NET_BAND_M) & (np.abs(p[:, 1]) < TABLE_Y - 0.05) & (p[:, 2] > 0.02) & (p[:, 2] < 0.40)
    if sel.sum() < NET_MIN_PTS:
        return None
    return float(np.quantile(p[sel, 2], NET_TOP_Q))


# --- 3: where the robot is ---------------------------------------------------------------------------------------
def robot_pose(table: TableFrame) -> Dict[str, float]:
    """base_link in the table frame: x, y (m), yaw (rad, + = turned to its left)."""
    o = table.to_table(np.zeros(3))
    ex = table.R[:, 0]  # base x in the table frame
    return {"x": float(o[0]), "y": float(o[1]), "yaw": float(math.atan2(ex[1], ex[0]))}


def advice(pose: Dict[str, float], target: Dict[str, float], shoulder_dx: float = 0.0,
           tol_m: float = PLACE_TOL_M, tol_deg: float = PLACE_TOL_DEG) -> Tuple[bool, str, Dict[str, float]]:
    """Where to roll the robot: (ok, the sentence, {"fwd", "left", "turn_left_deg"} it should move, in its own frame).
    target x = -(end line) - standoff - shoulder_dx (the torso's crouch moves the shoulder shoulder_dx along the base's x:
    the base moves the other way, so the shoulder lands where the swing library expects it)."""
    want_x = -TABLE_X - target["standoff"] - shoulder_dx
    dx_t, dy_t = want_x - pose["x"], target["y"] - pose["y"]  # table frame
    c, s = math.cos(pose["yaw"]), math.sin(pose["yaw"])
    fwd, left = c * dx_t + s * dy_t, -s * dx_t + c * dy_t  # the robot's own frame
    turn = math.degrees(target.get("yaw", 0.0) - pose["yaw"])
    ok = math.hypot(fwd, left) <= tol_m and abs(turn) <= tol_deg
    if ok:
        return True, "The robot is in a good spot.", {"fwd": fwd, "left": left, "turn_left_deg": turn}
    parts = []
    if abs(left) > tol_m / 2:
        parts.append(f"{abs(left) * 100:.0f} centimetres {'left' if left > 0 else 'right'}")
    if abs(fwd) > tol_m / 2:
        parts.append(f"{abs(fwd) * 100:.0f} centimetres {'forward' if fwd > 0 else 'back'}")
    if abs(turn) > tol_deg / 2:
        parts.append(f"turn {abs(turn):.0f} degrees {'left' if turn > 0 else 'right'}")
    return False, "Please roll me " + ", ".join(parts) + ".", {"fwd": fwd, "left": left, "turn_left_deg": turn}


# --- 4: stance ---------------------------------------------------------------------------------------------------
def _shoulder_base(model, data, q: Dict[str, float]) -> np.ndarray:
    import mujoco

    data.qpos[:] = 0.0
    for k, v in q.items():
        data.qpos[model.jnt_qposadr[model.joint(k).id]] = v
    mujoco.mj_kinematics(model, data)
    base = model.body("base_link").id
    Rb = data.xmat[base].reshape(3, 3)
    return Rb.T @ (data.xpos[model.body(SHOULDER_BODY).id] - data.xpos[base])


def stance_for_table(profile, table_h: float, nominal_h: float = 0.76, base: Optional[Dict[str, float]] = None
                     ) -> Tuple[Dict[str, float], float, float]:
    """The player's stance for a table top table_h m high: the leaned stance (natural.STANCE_LEAN) with its crouch
    changed (knee-like joint 1 and hip-like joint 2 moved oppositely, so the trunk's lean and the level head stay) until
    the shoulder is as high over this top as the stance's is over a nominal_h top. Returns (posture, the height change
    it got (m), the shoulder's x shift (m, + = toward the table)); the torso joints stay inside their safe ranges, so a
    table out of reach of the crouch is matched as far as it goes (the height change says how far)."""
    import mujoco

    from roplay.rally.natural import stance_posture
    from roplay.sim.g2_model import load_model

    q0 = dict(base or stance_posture(profile, free_arm=False))
    m = load_model().compile()
    d = mujoco.MjData(m)
    s0 = _shoulder_base(m, d, q0)
    want = table_h - nominal_h
    lo1, hi1 = profile.safe_range(TORSO_KNEE)
    lo2, hi2 = profile.safe_range(TORSO_HIP)
    best = (abs(want), 0.0, 0.0, 0.0)
    for c in CROUCH_SEARCH:  # c > 0: deeper crouch (knee back, hip forward), lower shoulder
        j1, j2 = q0[TORSO_KNEE] - c, q0[TORSO_HIP] + c
        if not (lo1 + 0.01 <= j1 <= hi1 - 0.01 and lo2 + 0.01 <= j2 <= hi2 - 0.01):
            continue
        s = _shoulder_base(m, d, {**q0, TORSO_KNEE: j1, TORSO_HIP: j2})
        dz = float(s[2] - s0[2])
        if abs(dz - want) < best[0]:
            best = (abs(dz - want), float(c), dz, float(s[0] - s0[0]))
    _, c, dz, dx = best
    q = {**q0, TORSO_KNEE: q0[TORSO_KNEE] - c, TORSO_HIP: q0[TORSO_HIP] + c}
    return q, dz, dx


def key_points(table_contact_x: float, zone_ys: Sequence[float]) -> Dict[str, np.ndarray]:
    """What the head stereo must see (table frame): the far court and the person's hitting zone (their hit starts the
    flight), the net, our end, and the contact window at the zones (the late re-plans need the last frames)."""
    pts = {"far_left": [TABLE_X, TABLE_Y, 0.0], "far_right": [TABLE_X, -TABLE_Y, 0.0],
           "person_hit": [TABLE_X + 0.5, 0.0, 0.35], "net_top": [0.0, 0.0, NET_H],
           "our_left": [-TABLE_X, TABLE_Y, 0.0], "our_right": [-TABLE_X, -TABLE_Y, 0.0]}
    for i, y in enumerate(zone_ys):
        pts[f"contact_{i}"] = [table_contact_x, y, 0.30]
    return {k: np.asarray(v, float) for k, v in pts.items()}


PLAY_POINTS = ("person_hit", "net_top", "contact_")  # key points a rally can't do without (name prefixes)


def view_of(head_T: np.ndarray, rig, pts: Dict[str, np.ndarray], edge_px: float = 12.0) -> Dict[str, float]:
    """Each key point's margin in both stereo images (px from the nearest edge; < 0: outside one of them)."""
    out = {}
    for k, p in pts.items():
        m = math.inf
        for cam in (rig.left, rig.right):
            T = head_T @ cam.T_head
            pc = T[:3, :3].T @ (p - T[:3, 3])
            if pc[2] < 0.2:
                m = -math.inf
                break
            uv = cam.project(pc)[0]
            w, h = cam.size
            m = min(m, uv[0] - edge_px, w - edge_px - uv[0], uv[1] - edge_px, h - edge_px - uv[1])
        out[k] = float(m)
    return out


def pick_head(head_T_of: Callable[[Dict[str, float]], np.ndarray], rig, pts: Dict[str, np.ndarray],
              lo: Dict[str, float], hi: Dict[str, float]) -> Tuple[Dict[str, float], Dict[str, float]]:
    """The head yaw / pitch (grid, HEAD_GRID_STEP) that sees, in both images, the most of PLAY_POINTS (the person's
    hit, the net, the contact window: the flight's start and its last frames), then the most key points in all, then
    the largest smallest margin of the play points. Returns (pose, each point's margin there)."""
    best = None
    for yaw in np.arange(lo[HEAD_YAW], hi[HEAD_YAW] + 1e-9, HEAD_GRID_STEP):
        for pitch in np.arange(lo[HEAD_PITCH], hi[HEAD_PITCH] + 1e-9, HEAD_GRID_STEP):
            q = {HEAD_YAW: float(yaw), HEAD_PITCH: float(pitch)}
            v = view_of(head_T_of(q), rig, pts)
            play = [m for k, m in v.items() if k.startswith(PLAY_POINTS)]
            score = (sum(m >= 0 for m in play), sum(m >= 0 for m in v.values()), min(play))
            if best is None or score > best[0]:
                best = (score, q, v)
    return best[1], best[2]


# --- 5: reach ----------------------------------------------------------------------------------------------------
def reach_check(kin, gate, table: TableFrame, seed: Dict[str, float]) -> Dict:
    """The zones the arm can hold along the end line from this stance (routine.zones_for: the rally's own IK + gate)."""
    from roplay.rally.routine import zones_for

    zones, _ = zones_for(kin, gate, table, seed)
    ys = sorted(float(z[1]) for z in zones.values())
    return {"zones": {k: [round(float(x), 3) for x in v] for k, v in zones.items()}, "n": len(zones),
            "span_m": round(ys[-1] - ys[0], 3) if ys else 0.0, "ok": len(zones) == 3}


# --- the result and the session file -----------------------------------------------------------------------------
@dataclass
class SetupResult:
    ok: bool
    table: Optional[TableFrame]
    corners_base: Optional[np.ndarray] = None
    table_h: Optional[float] = None
    net_h: Optional[float] = None
    fit_detail: str = ""
    pose: Dict[str, float] = field(default_factory=dict)
    placement_ok: bool = False
    say: str = ""
    move: Dict[str, float] = field(default_factory=dict)
    posture: Dict[str, float] = field(default_factory=dict)
    crouch_dz: float = 0.0
    shoulder_dx: float = 0.0
    head: Dict[str, float] = field(default_factory=dict)
    view: Dict[str, float] = field(default_factory=dict)
    reach: Dict = field(default_factory=dict)
    timing: Dict[str, float] = field(default_factory=dict)
    looks: List[int] = field(default_factory=list)


def look_poses(home_pitch: float, lo: Dict[str, float], hi: Dict[str, float]) -> List[Dict[str, float]]:
    pitch = float(np.clip(home_pitch + LOOK_PITCH_DOWN, lo[HEAD_PITCH], hi[HEAD_PITCH]))
    return [{HEAD_YAW: float(np.clip(y, lo[HEAD_YAW], hi[HEAD_YAW])), HEAD_ROLL: 0.0, HEAD_PITCH: pitch} for y in LOOK_YAWS]


def run_setup(sensors, head_to: Callable[[Dict[str, float]], None], profile, base_z: float, rig,
              head_T_of: Callable[[Dict[str, float], TableFrame], np.ndarray], home_pitch: float,
              reach: Optional[Callable[[TableFrame, Dict[str, float]], Dict]] = None, contact_x: float = -1.43,
              zone_ys: Sequence[float] = (0.0, -0.3, 0.3), target: Optional[Dict[str, float]] = None,
              wait: Callable[[float], None] = time.sleep) -> SetupResult:
    """Steps 1-5 (module doc). head_to(q): move the head (and wait until it's there); head_T_of(q, table): head_link3
    in the table frame at head joints q (the robot model's FK); reach(table, posture) -> reach_check's dict (None:
    skipped); contact_x / zone_ys (table frame): where contacts happen (the ready blade's x, the zones' y)."""
    from roplay.rally.head_depth import LAST_WHY, table_from_depth
    from roplay.rally.head_view import head_range

    t = {}
    t0 = time.perf_counter()
    lo, hi = head_range(profile)
    target = target or target_stand()
    pts, brd, counts = merged_looks(sensors, head_to, look_poses(home_pitch, lo, hi), wait=wait)
    t["looks_s"] = time.perf_counter() - t0
    t1 = time.perf_counter()
    fit = table_from_depth(pts, brd, base_z=base_z) if len(pts) else None
    if fit is None and len(pts):  # the merged cloud can blur an edge one look sees cleanly: each look, each pair
        fit = _best_subset_fit(pts, brd, counts, base_z)
    t["fit_s"] = time.perf_counter() - t1
    if fit is None:
        return SetupResult(False, None, fit_detail=f"no table: {LAST_WHY[0]}", say="I can't see a ping pong table. "
                           "Please roll me to its end, facing it, about a metre back.", timing=t, looks=counts)
    res = SetupResult(True, fit.table, fit.corners, table_height(fit.table, base_z), net_height(pts, fit.table),
                      fit.detail, robot_pose(fit.table), looks=counts)
    t2 = time.perf_counter()
    res.posture, res.crouch_dz, res.shoulder_dx = stance_for_table(profile, res.table_h)
    res.placement_ok, res.say, res.move = advice(res.pose, target, res.shoulder_dx)
    t["stance_s"] = time.perf_counter() - t2
    t3 = time.perf_counter()
    res.head, res.view = pick_head(lambda q: head_T_of(q, fit.table), rig, key_points(contact_x, zone_ys), lo, hi)
    t["head_s"] = time.perf_counter() - t3
    if reach is not None:
        t4 = time.perf_counter()
        res.reach = reach(fit.table, res.posture)
        t["reach_s"] = time.perf_counter() - t4
        if not res.reach.get("ok", False) and res.placement_ok:
            res.say = "I'm in the right spot but I can't reach the whole end line. Please check the table and my paddle."
    blind = [k for k, m in res.view.items() if m < 0]
    if blind and res.placement_ok:
        res.say += f" I can't see {', '.join(blind)} from here."
    res.ok = res.placement_ok and (not res.reach or res.reach.get("ok", False))
    t["total_s"] = time.perf_counter() - t0
    res.timing = {k: round(v, 2) for k, v in t.items()}
    return res


def _best_subset_fit(pts: np.ndarray, brd: np.ndarray, counts: Sequence[int], base_z: float):
    """The table from single looks and pairs of looks (merged_looks' order), the fit with the most end-line points."""
    import itertools

    from roplay.rally.head_depth import table_from_depth

    edges = np.cumsum([0] + list(counts))
    best = None
    for k in (1, 2):
        for idx in itertools.combinations(range(len(counts)), k):
            sel = np.concatenate([np.arange(edges[i], edges[i + 1]) for i in idx])
            f = table_from_depth(pts[sel], brd[sel], base_z=base_z) if len(sel) else None
            if f is not None and (best is None or f.edge_points > best.edge_points):
                best = f
    return best


def write_session(path, res: SetupResult, extra: Optional[dict] = None) -> None:
    """The session calibration file (JSON). `table` is what the rally stack reads (p_table = R p_base + t)."""
    if res.table is None:
        raise ValueError("no table to write")
    d = asdict(res)
    d.pop("table")
    d["corners_base"] = None if res.corners_base is None else np.asarray(res.corners_base).round(4).tolist()
    out = {"version": SESSION_VERSION, "made": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": "setup",
           "table": {"R": np.asarray(res.table.R).round(6).tolist(), "t": np.asarray(res.table.t).round(5).tolist()},
           **{k: v for k, v in d.items()}, **(extra or {})}
    Path(path).write_text(json.dumps(out, indent=1, default=float))


def load_session(path) -> Optional[dict]:
    p = Path(path) if path else None
    if p is None or not p.exists():
        return None
    d = json.loads(p.read_text())
    if d.get("version") != SESSION_VERSION:
        raise ValueError(f"{p}: session file version {d.get('version')} (this code reads {SESSION_VERSION})")
    return d


def session_table(path) -> Optional[TableFrame]:
    """The session's table frame, or None (no file: the caller falls back to the profile / venue numbers)."""
    d = load_session(path)
    if d is None:
        return None
    return TableFrame(np.array(d["table"]["R"], float), np.array(d["table"]["t"], float))
