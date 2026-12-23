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
                 frames: int = LOOK_FRAMES, wait: Callable[[float], None] = time.sleep, per_frame: Optional[list] = None):
    """(points base_link, at_border, per-look counts): each look's median head depth as points. per_frame (12-16): if
    a list, it gets one merged (points, at_border) per frame index k -- every look's k-th frame -- for one table fit
    each (fused by run_setup: a single reading's wander doesn't drive the roll advice)."""
    from roplay.rally.head_depth import head_depth_points

    pts, brd, counts = [], [], []
    by_frame: List[List[Tuple[np.ndarray, np.ndarray]]] = []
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
        if per_frame is not None:
            jq = sensors.joints()
            for k, dep in enumerate(deps):
                while len(by_frame) <= k:
                    by_frame.append([])
                by_frame[k].append(head_depth_points(dep, jq, stride=1, border=True))
        st = np.stack(deps).astype(float)
        st[st == 0] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nan_to_num(np.nanmedian(st, 0), nan=0).astype(np.uint16)
        p, b = head_depth_points(med, sensors.joints(), stride=1, border=True)
        pts.append(p)
        brd.append(b)
        counts.append(len(p))
    if per_frame is not None:
        per_frame.extend((np.concatenate([a for a, _ in fr]), np.concatenate([b for _, b in fr])) for fr in by_frame)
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

# 12-17 (pp8): the flight corridor -- the frames between the person's hit and our contact, not only its ends. Served
# balls from the person's hitting zone (key_points' person_hit x / z, across the middle half of the table) that clear
# the net by a low / a high margin, bounce on our half and fly on to the contact plane (gravity + the shared ball
# model's table bounce), sampled at the camera's rate. pick_head ranks poses that see the same play
# points by the share of these frames inside both images (before 12-17 the tie went to the far corners' count and the
# largest edge margin, which could tilt the near or the far half of every flight out of the image).
CORRIDOR_START_Y = (-0.5, 0.0, 0.5)  # x TABLE_Y: the person's hit across the middle half of their end
CORRIDOR_BOUNCE_X = (-1.0 / 3.0, -2.0 / 3.0)  # x TABLE_X: bounces on our half, net side and end side
CORRIDOR_NET_CLEAR = (0.10, 0.40)  # m over the net: a flat and a looping ball
CORRIDOR_FPS = 30.0  # the head stereo's frame rate (frames counted as the tracker gets them)


def flight_corridor(contact_x: float, zone_ys: Sequence[float]) -> np.ndarray:
    """(M, 3) table-frame ball positions, one per camera frame, of model serves from the person's hitting zone over
    the net to a bounce on our half and on to the contact plane x = contact_x at each zone's y (gravity and the
    shared model's table bounce; drag is left out: a few cm over these flights, closed form)."""
    from roplay.rally.ballistics import G, KXY, KZ

    p_hit = key_points(contact_x, ())["person_hit"]
    out = []
    for sy in CORRIDOR_START_Y:
        p0 = np.array([p_hit[0], sy * TABLE_Y, p_hit[2]])
        for zy in zone_ys:
            for bx in CORRIDOR_BOUNCE_X:
                pb = np.array([bx * TABLE_X, float(zy), 0.0])
                s = p0[0] / (p0[0] - pb[0])  # share of the way at the net (x = 0)
                for clear in CORRIDOR_NET_CLEAR:
                    # z along the path: linear + A s (1 - s), A = g T^2 / 2 -> the flight time that clears the net
                    a = (NET_H + clear - p0[2] * (1 - s) - pb[2] * s) / (s * (1 - s))
                    if a <= 0:
                        continue
                    T = math.sqrt(2.0 * a / G)
                    v0 = (pb - p0) / T + np.array([0.0, 0.0, 0.5 * G * T])
                    vb = v0 - np.array([0.0, 0.0, G * T])
                    v1 = np.array([vb[0] * KXY, vb[1] * KXY, -vb[2] * KZ])  # the shared model's table bounce
                    t2 = (contact_x - pb[0]) / v1[0] if v1[0] < 0 else 0.0  # bounce -> the contact plane
                    t = np.arange(0.0, T + max(t2, 0.0), 1.0 / CORRIDOR_FPS)
                    a1, a2 = t[t <= T, None], t[t > T, None] - T
                    gz = np.array([0.0, 0.0, -G])
                    out.append(np.vstack([p0 + v0 * a1 + 0.5 * gz * a1 ** 2, pb + v1 * a2 + 0.5 * gz * a2 ** 2]))
    return np.concatenate(out) if out else np.zeros((0, 3))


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
              lo: Dict[str, float], hi: Dict[str, float], corridor: Optional[np.ndarray] = None
              ) -> Tuple[Dict[str, float], Dict[str, float]]:
    """The head yaw / pitch (grid, HEAD_GRID_STEP) that sees, in both images, the most of PLAY_POINTS (the person's
    hit, the net, the contact window: the flight's start and its last frames), then (corridor given: flight_corridor's
    frames) the largest share of the flight corridor's frames (to the percent), then the most key points in all, then
    the largest smallest margin of the play points. Returns (pose, each point's margin there)."""
    best = None
    C = None if corridor is None or len(corridor) == 0 else np.asarray(corridor, float)
    for yaw in np.arange(lo[HEAD_YAW], hi[HEAD_YAW] + 1e-9, HEAD_GRID_STEP):
        for pitch in np.arange(lo[HEAD_PITCH], hi[HEAD_PITCH] + 1e-9, HEAD_GRID_STEP):
            q = {HEAD_YAW: float(yaw), HEAD_PITCH: float(pitch)}
            T = head_T_of(q)
            v = view_of(T, rig, pts)
            play = [m for k, m in v.items() if k.startswith(PLAY_POINTS)]
            seen = int(round(100 * float(np.mean(view_margins(T[None], rig, C)[0] >= 0)))) if C is not None else 0
            score = (sum(m >= 0 for m in play), seen, sum(m >= 0 for m in v.values()), min(play))
            if best is None or score > best[0]:
                best = (score, q, v)
    return best[1], best[2]


def camera_axis(head_T: np.ndarray, rig) -> Tuple[float, float]:
    """The left camera's optical axis in the table frame: (deg below level, deg to the left of the table's +x)."""
    z = (head_T @ rig.left.T_head)[:3, 2]
    return round(math.degrees(math.asin(-float(z[2]))), 1), round(math.degrees(math.atan2(float(z[1]), float(z[0]))), 1)


def view_margins(T_heads: np.ndarray, rig, P: np.ndarray, edge_px: float = 12.0) -> np.ndarray:
    """view_of for many head poses at once: (N, 4, 4) head_link3 poses (table frame), (M, 3) points -> (N, M) margins
    (px from the nearest edge in the worse of the two images; -inf behind / too near a camera)."""
    out = np.full((len(T_heads), len(P)), np.inf)
    for cam in (rig.left, rig.right):
        T = T_heads @ cam.T_head
        pc = np.einsum("nji,nmj->nmi", T[:, :3, :3], P[None, :, :] - T[:, None, :3, 3])
        bad = pc[..., 2] < 0.2
        pc[bad, 2] = 1.0
        uv = cam.project(pc.reshape(-1, 3)).reshape(len(T_heads), len(P), 2)
        w, h = cam.size
        m = np.minimum.reduce([uv[..., 0] - edge_px, w - edge_px - uv[..., 0], uv[..., 1] - edge_px, h - edge_px - uv[..., 1]])
        m[bad] = -np.inf
        out = np.minimum(out, m)
    return out


# the spot search (12-16, pp6): spots around the target (the scorecard's, `setup_stand`), nearest first, until one has a
# head pose that sees every play point and the arm reaches the three zones. Moving the spot costs returns (a leaned
# shoulder 16 cm nearer the bounce: 14 % / 24 % returns vs ~52 % in the twin, docs/reports/PINGPONG_REPORT_NATURAL.md), so the
# steps stay small and the cost (cm from the target) is reported with the choice.
SPOT_BACK_STEPS = (0.0, 0.05, -0.05, 0.10, 0.15)  # m further back (+) / nearer (-) than the target standoff
SPOT_SIDE_STEPS = (0.0, -0.05, 0.05, -0.10, 0.10, -0.15, 0.15)  # m to the robot's left (+)
SPOT_REACH_TRIES = 3  # reach (IK, ~0.3-0.8 s each on the Thor) is checked on the best-view spots first
SPOT_REACH_NEAREST = 3  # then on this many of the nearest spots (pp9: reach is the constraint, the view the preference)


@dataclass
class SpotChoice:
    standoff: float
    y: float
    cost_m: float  # from the target spot
    head: Dict[str, float]
    view: Dict[str, float]
    reach: Dict = field(default_factory=dict)
    sees_all_play: bool = False
    tried: int = 0
    note: str = ""


def _head_grid(lo: Dict[str, float], hi: Dict[str, float]) -> List[Dict[str, float]]:
    return [{HEAD_YAW: float(y), HEAD_PITCH: float(p)}
            for y in np.arange(lo[HEAD_YAW], hi[HEAD_YAW] + 1e-9, HEAD_GRID_STEP)
            for p in np.arange(lo[HEAD_PITCH], hi[HEAD_PITCH] + 1e-9, HEAD_GRID_STEP)]


def pick_spot(head_T_base: Callable[[Dict[str, float]], np.ndarray], rig, target: Dict[str, float], base_z: float,
              lo: Dict[str, float], hi: Dict[str, float], contact_x: float, zone_ys: Sequence[float],
              reach: Optional[Callable[[TableFrame, Dict[str, float]], Dict]] = None, posture: Optional[Dict] = None
              ) -> SpotChoice:
    """Where to stand. head_T_base(q): head_link3 in base_link at head joints q in the play posture; base_z: base_link
    relative to the table top (TableFrame.behind_end's: about -0.72 at a 0.76 m table -- NOT base_link over the floor);
    the contact points move with the spot (zone_ys are for the target's y).
    reach given (12-17, pp9): reaching 3 zones is the constraint, the view the preference -- the spots are tried best
    view first (every play point seen, then the most seen, then nearest) and the first that reaches 3 zones is chosen;
    when none of those does, the nearest ones that reach (fewer play points seen, reported); when nothing tried
    reaches, the target itself with its failed reach (never a spot whose reach failed or was not checked over the target).
    Before pp9 a spot that saw the most was returned without its reach checked (12-17 robot: 13 cm back, 0 zones there).
    No reach: the nearest spot that sees every play point, else the one that sees the most (nearest first)."""
    grid = _head_grid(lo, hi)
    Tb = np.array([head_T_base(q) for q in grid])
    spots = sorted(((target["standoff"] + b, target["y"] + d) for b in SPOT_BACK_STEPS for d in SPOT_SIDE_STEPS),
                   key=lambda s: math.hypot(s[0] - target["standoff"], s[1] - target["y"]))
    cands = []  # (play points seen, spot, its table)
    for sto, y in spots:
        table = TableFrame.behind_end(standoff=sto, y=y, base_z=base_z)
        Tt = np.eye(4)
        Tt[:3, :3], Tt[:3, 3] = table.R, table.t
        pts = key_points(contact_x, [z + (y - target["y"]) for z in zone_ys])
        names = list(pts)
        play = np.array([k.startswith(PLAY_POINTS) for k in names])
        M = view_margins(Tt[None] @ Tb, rig, np.array([pts[k] for k in names]))
        score = np.stack([(M[:, play] >= 0).sum(1), (M >= 0).sum(1), M[:, play].min(1)], 1)
        i = max(range(len(grid)), key=lambda n: tuple(score[n]))
        cost = math.hypot(sto - target["standoff"], y - target["y"])
        ch = SpotChoice(round(sto, 3), round(y, 3), round(cost, 3), grid[i], {k: float(M[i, j]) for j, k in enumerate(names)},
                        sees_all_play=bool(score[i, 0] == play.sum()))
        cands.append((int(score[i, 0]), ch, table))
    by_view = sorted(cands, key=lambda c: (-c[0], c[1].cost_m))  # stable: nearest first among equal views
    if reach is None:
        ch = by_view[0][1]
        ch.note = "nearest spot that sees every play point" if ch.sees_all_play else "no spot nearby sees every play point: the one seeing the most"
        return ch
    tries, tried = 0, set()

    def ok(c) -> bool:
        nonlocal tries
        tries += 1
        tried.add(id(c[1]))
        c[1].reach = reach(c[2], posture or {})
        return bool(c[1].reach.get("ok", False))

    for c in by_view[:SPOT_REACH_TRIES]:
        if ok(c):
            c[1].tried, c[1].note = tries, ("nearest spot that sees every play point and reaches 3 zones" if c[1].sees_all_play
                                            else "reaches 3 zones; no spot tried sees every play point: the one seeing the most")
            return c[1]
    for c in cands[:SPOT_REACH_NEAREST]:  # nearest first: reach over view
        if id(c[1]) in tried:
            continue
        if ok(c):
            c[1].tried, c[1].note = tries, "the nearest spot that reaches 3 zones (the better views didn't reach)"
            return c[1]
    ch = cands[0][1]  # the target (cost 0): its reach is in ch.reach, failed
    if id(ch) not in tried:
        ok(cands[0])
    ch.tried, ch.note = tries, "no spot nearby reaches 3 zones: the target spot"
    return ch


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
    spot: Dict = field(default_factory=dict)  # 12-16: the spot search's choice (pick_spot)
    fits_fused: int = 0  # 12-16: per-frame table fits fused into the placement
    view_body: str = ""  # 12-17: the body the view was judged in (run_setup's play_body: stance / measured / given)
    view_axis: Tuple[float, float] = (0.0, 0.0)  # 12-17: the left camera's axis there (deg down, deg left; camera_axis)
    view_corridor: float = 0.0  # 12-17: share of flight_corridor's frames in both images at the chosen head pose
    look_q: List[Dict[str, float]] = field(default_factory=list)  # 12-17 (pp9): the looks' head joints
    fits: List[Optional[Dict]] = field(default_factory=list)  # 12-17 (pp9): each fused fit (fit_record; None: no fit)


def fit_record(fit) -> Optional[Dict]:
    """A head_depth.TableFit as JSON (the session / run dir record, for diagnosing a later disagreement)."""
    if fit is None:
        return None
    return {"corners_base": np.asarray(fit.corners).round(4).tolist(), "R": np.asarray(fit.table.R).round(6).tolist(),
            "t": np.asarray(fit.table.t).round(5).tolist(), "sides_seen": [bool(s) for s in fit.sides_seen],
            "edge_points": int(fit.edge_points), "edge_rms_m": round(float(fit.edge_rms_m), 5), "detail": fit.detail}


def look_poses(home_pitch: float, lo: Dict[str, float], hi: Dict[str, float]) -> List[Dict[str, float]]:
    pitch = float(np.clip(home_pitch + LOOK_PITCH_DOWN, lo[HEAD_PITCH], hi[HEAD_PITCH]))
    return [{HEAD_YAW: float(np.clip(y, lo[HEAD_YAW], hi[HEAD_YAW])), HEAD_ROLL: 0.0, HEAD_PITCH: pitch} for y in LOOK_YAWS]


def run_setup(sensors, head_to: Callable[[Dict[str, float]], None], profile, base_z: float, rig,
              head_T_of: Callable[[Dict[str, float], TableFrame], np.ndarray], home_pitch: float,
              reach: Optional[Callable[[TableFrame, Dict[str, float]], Dict]] = None, contact_x: float = -1.43,
              zone_ys: Sequence[float] = (0.0, -0.3, 0.3), target: Optional[Dict[str, float]] = None,
              wait: Callable[[float], None] = time.sleep, play_body: Optional[Dict[str, float]] = None) -> SetupResult:
    """Steps 1-5 (module doc). head_to(q): move the head (and wait until it's there); head_T_of(q, table): head_link3
    in the table frame at head joints q (the robot model's FK); reach(table, posture) -> reach_check's dict (None:
    skipped); contact_x / zone_ys (table frame): where contacts happen (the ready blade's x, the zones' y).
    play_body: the body joints the robot will play in, over head_T_of's own joints, for the spot, the head view and the
    reach. None: the stance posture for this table (`res.posture`, which the twin commands before play); {}: the joints
    head_T_of already holds (the robot's measured body: the robot doesn't command the stance, cmd_setup)."""
    from roplay.rally.head_depth import LAST_WHY, fuse_fits, table_from_depth
    from roplay.rally.head_view import head_range

    t = {}
    t0 = time.perf_counter()
    lo, hi = head_range(profile)
    target = target or target_stand()
    per_frame: list = []
    looks_q = look_poses(home_pitch, lo, hi)
    pts, brd, counts = merged_looks(sensors, head_to, looks_q, wait=wait, per_frame=per_frame)
    t["looks_s"] = time.perf_counter() - t0
    t1 = time.perf_counter()
    # 12-16: one fit per frame set (every look's k-th frame), fused -- the median depth's fit wandered 2-5 cm run to run
    singles = [table_from_depth(p, b, base_z=base_z) for p, b in per_frame if len(p)]
    fit = fuse_fits(singles)
    n_fused = sum(f is not None for f in singles)
    if fit is None and len(pts):
        fit = table_from_depth(pts, brd, base_z=base_z)
    if fit is None and len(pts):  # the merged cloud can blur an edge one look sees cleanly: each look, each pair
        fit = _best_subset_fit(pts, brd, counts, base_z)
    t["fit_s"] = time.perf_counter() - t1
    if fit is None:
        return SetupResult(False, None, fit_detail=f"no table: {LAST_WHY[0]}", say="I can't see a ping pong table. "
                           "Please roll me to its end, facing it, about a metre back.", timing=t, looks=counts)
    res = SetupResult(True, fit.table, fit.corners, table_height(fit.table, base_z), net_height(pts, fit.table),
                      fit.detail, robot_pose(fit.table), looks=counts, fits_fused=n_fused, look_q=looks_q,
                      fits=[fit_record(f) for f in singles])
    t2 = time.perf_counter()
    res.posture, res.crouch_dz, res.shoulder_dx = stance_for_table(profile, res.table_h)
    t["stance_s"] = time.perf_counter() - t2
    # 12-16: the spot with the view as a constraint, in the play posture (the view used to be checked afterwards, at the
    # head joints of whatever posture the robot stood in during setup).
    # 12-17 (pp8): in the body the robot will really play in. The robot doesn't command the stance (torso leaned 21 deg
    # forward, head pitched back): judged in it, the head pose was picked for a camera ~19 deg lower than the robot's
    # (12-17 setup: modelled axis 34 deg down, real 15.5 deg), so the view / spot lines failed on points the real
    # images held, and the head sat level with the ceiling in half the frame.
    body = res.posture if play_body is None else dict(play_body)
    t3 = time.perf_counter()
    ident = TableFrame(np.eye(3), np.zeros(3))
    # 12-17 (pp9): the candidate spots' tables at the measured top's height (base_link relative to the top). Before, the
    # floor-relative base_z (0.04 m) put every candidate's top on the floor: its view was of points 0.76 m too low and
    # its reach never passed (12-17 robot: "13 cm back", no spot ever reach-checked)
    spot = pick_spot(lambda q: head_T_of({**body, **q}, ident), rig, target, base_z - res.table_h, lo, hi, contact_x,
                     zone_ys, reach=reach, posture=body)
    res.spot = asdict(spot)
    goal = {"standoff": spot.standoff, "y": spot.y, "yaw": target.get("yaw", 0.0)}
    res.placement_ok, res.say, res.move = advice(res.pose, goal, res.shoulder_dx)
    t["spot_s"] = time.perf_counter() - t3
    t4 = time.perf_counter()
    shift = res.pose["y"] - target["y"]  # the contacts move with the robot
    zones_here = [z + shift for z in zone_ys]
    corridor = flight_corridor(contact_x, zones_here)
    res.head, res.view = pick_head(lambda q: head_T_of({**body, **q}, fit.table), rig,
                                   key_points(contact_x, zones_here), lo, hi, corridor=corridor)
    T_play = head_T_of({**body, **res.head}, fit.table)
    res.view_axis = camera_axis(T_play, rig)
    res.view_corridor = round(float(np.mean(view_margins(T_play[None], rig, corridor)[0] >= 0)), 3) if len(corridor) else 0.0
    res.view_body = "stance" if play_body is None else ("measured" if not play_body else "given")
    t["head_s"] = time.perf_counter() - t4
    if reach is not None:
        t5 = time.perf_counter()
        res.reach = reach(fit.table, body)
        t["reach_s"] = time.perf_counter() - t5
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
