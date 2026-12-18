"""The floor watch's scorecard (nav-floor-scorecard, user 12-17: "no phantom obstacles, works in general environments,
100 %"): the head depth floor watch (floor_watch.py) scored on the robot's own recordings and in a rendered twin, before
any floor-watch or head-model change. scripts/floor_scorecard.py runs it; docs/research/floor_scorecard.md has the
bars and the numbers.

**Real** (`replay_run`): every watchrec recording (scripts/watch_rec.py: raw head depth + both Mid-360s + the joints,
each with its arrival time) replayed through the floor watch exactly as the robot runs it: at each logged tick of the
nav run made alongside (summary.json `ticks`: the odometry, the command) the newest head frame that had arrived, lifted
by the head FK at its joints (table_eyes.head_points, the robot's path), into a FloorWatch with the logged odometry as
its memory frame. A recording without a nav run (the 12-16 / 12-17 ping pong ones: the base parked) is replayed at
10 Hz with the base still. Labels, automatic:
- a floor-watch point in the path strip (FOOTPRINT front .. FLOOR_REACH, the strip's half width) is **real** when the
  LiDARs see something there (a return 0.02-1.0 m over the floor within LIDAR_SUPPORT of it, in this sweep or the last
  LIDAR_KEEP_S of sweeps put into the odometry frame: a box, a leg, a wall), **person** when within PERSON_R of the
  tracked person (the tick's `person`), else **phantom**;
- a phantom point the robot's footprint later drove over is a **certain** phantom (it physically passed there).
The LiDARs see down to a few cm near the base; a real object lower than they see would be called a phantom here: every
phantom cluster's height is printed so a person can check that none is real (none was, 12-17).
- **recall**: ticks where the LiDARs see a static thing (not the person) in the strip within RECALL_X of the bumper,
  and whether the floor watch has MIN_POINTS of its own within LIDAR_SUPPORT of it (12-17 selfmask_r1c: the box in the
  playing field).

**Sim** (`sim_card`): the head depth image ray-cast analytically (numpy) at the robot's own camera model (the FK and
intrinsics of the profile, upright or crouched), over a scene of planes and boxes, then lifted with the *nominal* model:
camera extrinsic errors (pitch / roll / height), the joints' latency during a head move, depth noise and holes measured
from the real frames, floor tilt, sills, cables, low boxes, table legs and feet. See sim_jobs.
"""

from __future__ import annotations

import glob
import json
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.runtime.navigation import floor_watch as fw
from roplay.runtime.navigation.watch import FOOTPRINT, MIN_POINTS, SIDE_MARGIN, stopping_distance, strip_distance

STRIP_HALF = FOOTPRINT[2] + SIDE_MARGIN  # m: the path strip's half width (the watch's own)
LIDAR_SUPPORT = 0.15  # m: a floor-watch point this near a LiDAR return is on something real
LIDAR_BAND = (0.02, 1.0)  # m over the floor: LiDAR returns that count as "something there"
STALE_S = fw.FLOOR_MEMORY_S  # s: a LiDAR sighting this old still explains a remembered point ("stale", not "phantom")
BEHIND_DEPTH = 0.4  # m behind a LiDAR return that still counts as on that thing (a box top behind its front face)
LIDAR_KEEP_S = 3.0  # s of past sweeps kept in the odometry frame (a thing that went under the LiDAR's view near the base)
PERSON_R = 0.45  # m round the tracked person: their legs and feet
RECALL_X = (FOOTPRINT[0], FOOTPRINT[0] + stopping_distance(fw.CEILING_SPEED) + 0.6)  # m ahead of base_link
DRIVEN_SHRINK = 0.03  # m: the footprint shrunk this much each side for "drove over" (odometry noise)
STILL_HZ = 10.0  # ticks per second for a recording with no nav run
PITCH_BINS = (-0.3, 0.05, 0.2, 0.3, 0.6)  # rad, head joint 3 (+ down)
YAW_BINS = (0.0, 0.2, 0.5, 1.6)  # rad, |head joint 1|
MOVING = 0.25  # rad/s: the head's pitch or yaw rate over this = a head move under way

HEAD_PITCH_J, HEAD_YAW_J = "idx13_head_joint3", "idx11_head_joint1"


# --- the recordings -----------------------------------------------------------------------------------------------
def pair_runs(root: str) -> List[Tuple[str, Optional[str]]]:
    """(watchrec dir, nav run dir or None) for every recording under `root` (data/robot): a nav run whose folder stamp
    is 0-30 s after the recording's start and has ticks is its pair."""
    out = []
    recs = sorted(glob.glob(os.path.join(root, "**", "*_watchrec_*"), recursive=True))
    navs = sorted(glob.glob(os.path.join(root, "**", "nav", "*_follow"), recursive=True))

    def stamp(p):
        m = re.search(r"(\d{8})_(\d{6})", os.path.basename(p))
        return None if not m else int(m.group(1)) * 86400 + int(m.group(2)[:2]) * 3600 + int(m.group(2)[2:4]) * 60 + \
            int(m.group(2)[4:])
    for r in recs:
        sr, best = stamp(r), None
        for n in navs:
            sn = stamp(n)
            if sr is not None and sn is not None and 0 <= sn - sr <= 30:
                best = n
        out.append((r, best))
    return out


def joint_log(rec) -> np.ndarray:
    """(N, 3) arrival, head pitch, head yaw over every frame of every source of a Recording (~70 Hz: the joints read
    with each)."""
    rows = []
    for src, ix in rec.idx.items():
        for f, ar in zip(ix["file"], ix["arrival"]):
            j = json.loads(str(np.load(str(f))["joints"]))
            rows.append((float(ar), j[HEAD_PITCH_J], j[HEAD_YAW_J]))
    a = np.array(sorted(rows))
    _, i = np.unique(a[:, 0], return_index=True)
    return a[i]


def head_rate(log: np.ndarray, t: float, half: float = 0.1) -> float:
    """rad/s of the head (pitch and yaw, the larger) round recording time t."""
    a, b = t - half, t + half
    p = [np.interp(x, log[:, 0], log[:, 1]) for x in (a, b)]
    y = [np.interp(x, log[:, 0], log[:, 2]) for x in (a, b)]
    return max(abs(p[1] - p[0]), abs(y[1] - y[0])) / (2 * half)


# --- labels -------------------------------------------------------------------------------------------------------
def lidar_band(scans: Sequence[np.ndarray], base_z: float, band: Tuple[float, float] = LIDAR_BAND) -> np.ndarray:
    """Base-frame xy of the LiDAR returns in `band` (m over the floor) outside the robot's own box."""
    from roplay.perception.lidar import drop_self

    pts = [np.asarray(s, float) for s in scans if len(s)]
    if not pts:
        return np.zeros((0, 2))
    p = drop_self(np.vstack(pts))
    h = p[:, 2] + base_z
    return p[(h > band[0]) & (h < band[1]), :2]


def behind_any(q: np.ndarray, ref: np.ndarray, lateral: float = LIDAR_SUPPORT, depth: float = BEHIND_DEPTH
               ) -> np.ndarray:
    """Mask over q (base xy): up to `depth` m behind a LiDAR return seen from base_link and within `lateral` of its
    line (the top of a box whose front face the LiDARs see: the head sees the top behind it)."""
    if not len(q) or not len(ref):
        return np.zeros(len(q), bool)
    rq = np.hypot(q[:, 0], q[:, 1])
    rr = np.hypot(ref[:, 0], ref[:, 1])
    u = ref / np.maximum(rr, 1e-9)[:, None]
    along = q @ u.T  # (Nq, Nr)
    lat = np.abs(q[:, 0:1] * u[None, :, 1] - q[:, 1:2] * u[None, :, 0])
    behind = along - rr[None, :]
    return ((lat <= lateral) & (behind >= 0) & (behind <= depth) & (rq[:, None] > 0)).any(1)


def near_any(q: np.ndarray, ref: np.ndarray, r: float) -> np.ndarray:
    """Mask over q: within r of any ref point (xy)."""
    if not len(q) or not len(ref):
        return np.zeros(len(q), bool)
    from scipy.spatial import cKDTree

    d, _ = cKDTree(ref).query(q, k=1, distance_upper_bound=r)
    return np.isfinite(d)


def in_strip(p: np.ndarray) -> np.ndarray:
    return (p[:, 0] >= FOOTPRINT[0]) & (p[:, 0] <= fw.FLOOR_REACH) & (np.abs(p[:, 1]) <= STRIP_HALF) if len(p) \
        else np.zeros(0, bool)


def _to_world(xy: np.ndarray, pose) -> np.ndarray:
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.c_[pose[0] + c * xy[:, 0] - s * xy[:, 1], pose[1] + s * xy[:, 0] + c * xy[:, 1]]


def _to_base(xy: np.ndarray, pose) -> np.ndarray:
    c, s = math.cos(pose[2]), math.sin(pose[2])
    q = np.asarray(xy, float) - (pose[0], pose[1])
    return np.c_[c * q[:, 0] + s * q[:, 1], -s * q[:, 0] + c * q[:, 1]]


def bin_of(v: float, edges: Sequence[float]) -> str:
    for a, b in zip(edges[:-1], edges[1:]):
        if a <= v < b:
            return f"{a:+.2f}..{b:+.2f}"
    return "out"


# --- one recording through the floor watch -------------------------------------------------------------------------
@dataclass
class TickScore:
    t: float
    moved: float  # m the base drove since the previous tick
    pitch: float
    yaw: float
    rate: float
    n_strip: int
    n_real: int
    n_person: int
    n_phantom: int
    n_certain: int = 0
    n_stale: int = 0  # unsupported now, on a spot the LiDARs saw something at within STALE_S (a thing that moved off)
    phantom_dist: Optional[float] = None  # the strip distance the phantoms alone give (None: < MIN_POINTS)
    recall_case: bool = False
    recall_hit: bool = False
    low_case: bool = False  # the recall case is low (nothing over the band there): what only the floor watch holds
    low_hit: bool = False
    low_person_m: Optional[float] = None  # the low thing's distance to the tracked person (their feet: < ~0.5 m)


Lifter = Callable[[np.ndarray, Dict[str, float], float], np.ndarray]


def default_lifter(depth: np.ndarray, joints: Dict[str, float], t_rec: float) -> np.ndarray:
    """The robot's lift (floor_watch._lifter): the head FK at the frame's joints."""
    from roplay.perception.eyes.scene import HeadFrames
    from roplay.runtime.navigation.table_eyes import head_points

    return head_points(HeadFrames(None, [depth], joints), max_range=fw.FLOOR_REACH + 2.0, stride=fw.FLOOR_STRIDE)[0]


def replay_run(rec_dir: str, nav_dir: Optional[str], lifter_factory: Callable[[Any, np.ndarray], Lifter],
               offset: Optional[float] = None, base_z: Optional[float] = None, watch_kw: Optional[Dict] = None,
               log: Callable[[str], None] = lambda s: None) -> Dict[str, Any]:
    """One recording through the floor watch (module doc): per-tick scores and the run's totals."""
    from roplay.runtime.navigation import follow_replay as F

    if base_z is None:
        from roplay.embodiment.profile import load_profile
        from roplay.runtime.navigation.real_nav import base_link_z

        base_z = base_link_z(load_profile("agibot_g2_omnipicker"))
    rec = F.Recording(rec_dir)
    jlog = joint_log(rec)
    lift = lifter_factory(rec, jlog)
    ticks = F.load_ticks(nav_dir) if nav_dir else []
    if sum(1 for tk in ticks if tk.get("odom") or tk.get("pose")) < 20:
        nav_dir, ticks = None, []  # (a nav run that ended before it drove: replayed as a parked one)
    if nav_dir:
        ticks = [tk for tk in ticks if tk.get("odom") or tk.get("pose")]
        off = F.align(ticks, rec) if offset is None else offset
    else:
        t0, t1 = float(rec.idx["head_depth"]["arrival"][0]), float(rec.idx["head_depth"]["arrival"][-1])
        ticks = [{"t": t, "wall": t, "odom": [0.0, 0.0, 0.0], "cmd": [0.0, 0.0, 0.0], "person": None}
                 for t in np.arange(t0 + 0.5, t1, 1.0 / STILL_HZ)]
        off = 0.0
    state = {"frame": -1, "out": None}
    cur = {"tk": None}

    def source():
        tk = cur["tk"]
        r = tk["wall"] - off
        fi = rec.latest("head_depth", r)
        if fi < 0:
            return None
        if fi != state["frame"]:
            depth, joints = rec.load("head_depth", fi)
            ar = float(rec.idx["head_depth"]["arrival"][fi])
            got = lift(depth, joints, ar)
            pts, view = got if isinstance(got, tuple) else (got, None)
            state["frame"], state["out"] = fi, (ar, pts, joints, view)
        ar, pts, joints, view = state["out"]
        t = tk["t"] + (ar + off - tk["wall"])
        return (t, pts) if view is None else (t, pts, view)

    pose_of = (lambda tk: tuple(tk.get("odom") or tk.get("pose")))
    fwatch = fw.FloorWatch(source, odom=lambda: pose_of(cur["tk"]), clock=lambda: cur["tk"]["t"], **(watch_kw or {}))
    fwatch.replace_seen = True  # (nav-gaze's rule: the head moves while driving; nav_gaze.attach sets it on the robot)
    lidar_mem: List[Tuple[float, np.ndarray]] = []
    rows: List[TickScore] = []
    phantom_world: List[Tuple[int, np.ndarray]] = []
    prev = None
    for k, tk in enumerate(ticks):
        cur["tk"] = tk
        pose = pose_of(tk)
        v = float((tk.get("cmd") or [0.0])[0])
        out = fwatch.obstacles((1.0, 0.0), max(0.0, v))
        r = tk["wall"] - off
        scans = []
        for s in ("lidar_front", "lidar_rear"):
            if s in rec.idx and len(rec.idx[s]["arrival"]):
                li = rec.latest(s, r)
                if li >= 0:
                    scans.append(rec.load(s, li)[0])
        band = lidar_band(scans, base_z)
        low = lidar_band(scans, base_z, fw.FLOOR_BAND)  # (recall: what is in the floor watch's own band)
        lidar_mem.append((tk["t"], _to_world(band, pose)))
        lidar_mem = [(t, p) for t, p in lidar_mem if tk["t"] - t <= STALE_S]
        recent = [p for t, p in lidar_mem if tk["t"] - t <= LIDAR_KEEP_S]
        ref = np.vstack([band] + [_to_base(p, pose) for p in recent]) if recent else band
        old = [p for t, p in lidar_mem if tk["t"] - t > LIDAR_KEEP_S]
        ref_old = np.vstack([_to_base(p, pose) for p in old]) if old else np.zeros((0, 2))
        s_ = out[in_strip(out)] if len(out) else np.zeros((0, 2))
        real = near_any(s_, ref, LIDAR_SUPPORT) | behind_any(s_, band)
        per = tk.get("person")
        person = np.zeros(len(s_), bool)
        if per is not None and tk.get("pose"):
            pb = _to_base(np.array([per[:2]]), tuple(tk["pose"]))[0]
            person = np.hypot(s_[:, 0] - pb[0], s_[:, 1] - pb[1]) < PERSON_R if len(s_) else person
        stale = ~real & ~person & near_any(s_, ref_old, LIDAR_SUPPORT)
        ph = s_[~real & ~person & ~stale]
        fi = state["frame"]
        joints = state["out"][2] if state["out"] else {}
        ar = state["out"][0] if state["out"] else r
        moved = math.dist(pose[:2], prev[:2]) if prev is not None else 0.0
        prev = pose
        ts = TickScore(tk["t"], moved, float(joints.get(HEAD_PITCH_J, 0.0)), float(joints.get(HEAD_YAW_J, 0.0)),
                       head_rate(jlog, ar), len(s_), int(real.sum()), int((person & ~real).sum()), len(ph),
                       n_stale=int(stale.sum()))
        if len(ph):
            ts.phantom_dist = strip_distance(ph, (1.0, 0.0))
        gone = s_[~real & ~person]  # phantom + stale: "certain" when the robot later drove over them
        if len(gone):
            phantom_world.append((k, _to_world(gone, pose)))
        # recall: LiDAR sees a static thing (not the person) in the strip near the bumper
        lb = low[(low[:, 0] >= RECALL_X[0]) & (low[:, 0] <= RECALL_X[1]) & (np.abs(low[:, 1]) <= STRIP_HALF)] \
            if len(low) else low
        if per is not None and tk.get("pose") and len(lb):
            pb = _to_base(np.array([per[:2]]), tuple(tk["pose"]))[0]
            lb = lb[np.hypot(lb[:, 0] - pb[0], lb[:, 1] - pb[1]) >= PERSON_R + 0.2]
        if len(lb) >= MIN_POINTS:
            ts.recall_case = True
            ts.recall_hit = int(near_any(out, lb, LIDAR_SUPPORT).sum()) >= MIN_POINTS if len(out) else False
            # a low thing: no LiDAR return over the band within LIDAR_SUPPORT of it (else it is the LiDARs' own:
            # a leg, a table leg, a wall -- the floor watch need not hold it)
            tall = lidar_band(scans, base_z, (fw.FLOOR_BAND[1] + 0.05, 2.2))
            lo = lb[~near_any(lb, tall, LIDAR_SUPPORT)] if len(tall) else lb
            if len(lo) >= MIN_POINTS:
                ts.low_case = True
                if per is not None and tk.get("pose"):
                    pb = _to_base(np.array([per[:2]]), tuple(tk["pose"]))[0]
                    ts.low_person_m = round(float(np.min(np.hypot(lo[:, 0] - pb[0], lo[:, 1] - pb[1]))), 3)
                ts.low_hit = int(near_any(out, lo, LIDAR_SUPPORT).sum()) >= MIN_POINTS if len(out) else False
        rows.append(ts)
        if k % 200 == 0:
            log(f"    tick {k}/{len(ticks)}")
    # certain phantoms: the footprint drove over them later
    if phantom_world:
        poses = np.array([pose_of(tk) for tk in ticks], float)
        fx, bx, sy = FOOTPRINT[0] - DRIVEN_SHRINK, FOOTPRINT[1] - DRIVEN_SHRINK, FOOTPRINT[2] - DRIVEN_SHRINK
        for k, pw in phantom_world:
            later = poses[k + 1:]
            if not len(later):
                continue
            hit = np.zeros(len(pw), bool)
            for q in later[::2]:
                b = _to_base(pw, q)
                hit |= (b[:, 0] <= fx) & (b[:, 0] >= -bx) & (np.abs(b[:, 1]) <= sy)
            rows[k].n_certain = int(hit.sum())
    return {"rec": os.path.basename(rec_dir), "nav": os.path.basename(nav_dir) if nav_dir else None, "offset": off,
            "rows": rows, "floor_ms_p95": float(np.percentile(list(fwatch.stats.ms), 95)) if fwatch.stats.ms else None}


def summarize(rows: Sequence[TickScore]) -> Dict[str, Any]:
    """Totals of a set of ticks: phantom points / ticks / the phantoms' own strip distance, real and person points,
    recall, per metre driven."""
    n = len(rows)
    metres = sum(r.moved for r in rows)
    ph_ticks = [r for r in rows if r.n_phantom]
    acting = [r for r in rows if r.phantom_dist is not None]
    holds = [r for r in acting if r.phantom_dist < stopping_distance(fw.CEILING_SPEED) + 0.3]
    rc = [r for r in rows if r.recall_case]
    return {"ticks": n, "metres": round(metres, 2), "phantom_points": int(sum(r.n_phantom for r in rows)),
            "phantom_ticks": len(ph_ticks), "phantom_acting_ticks": len(acting), "phantom_hold_ticks": len(holds),
            "certain_points": int(sum(r.n_certain for r in rows)),
            "stale_points": int(sum(r.n_stale for r in rows)), "stale_ticks": sum(1 for r in rows if r.n_stale),
            "certain_ticks": sum(1 for r in rows if r.n_certain),
            "real_points": int(sum(r.n_real for r in rows)), "person_points": int(sum(r.n_person for r in rows)),
            "phantom_ticks_per_m": round(len(ph_ticks) / metres, 3) if metres > 0.5 else None,
            "recall_cases": len(rc), "recall_hits": sum(r.recall_hit for r in rc),
            "recall": round(sum(r.recall_hit for r in rc) / len(rc), 3) if rc else None,
            "low_cases": sum(r.low_case for r in rows), "low_hits": sum(r.low_hit for r in rows)}


def by_bins(rows: Sequence[TickScore]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    keys = {}
    for r in rows:
        k = f"pitch {bin_of(r.pitch, PITCH_BINS)} |yaw| {bin_of(abs(r.yaw), YAW_BINS)}"
        keys.setdefault(k, []).append(r)
    for k in sorted(keys):
        s = summarize(keys[k])
        out[k] = {x: s[x] for x in ("ticks", "phantom_points", "phantom_ticks", "phantom_acting_ticks", "recall_cases",
                                    "recall_hits")}
    mv = [r for r in rows if r.rate >= MOVING]
    st = [r for r in rows if r.rate < MOVING]
    out["head moving"] = {x: summarize(mv)[x] for x in ("ticks", "phantom_points", "phantom_ticks", "phantom_acting_ticks")}
    out["head still"] = {x: summarize(st)[x] for x in ("ticks", "phantom_points", "phantom_ticks", "phantom_acting_ticks")}
    return out


def phantom_examples(rows: Sequence[TickScore], k: int = 8) -> List[Dict[str, Any]]:
    ex = sorted((r for r in rows if r.n_phantom), key=lambda r: -r.n_phantom)[:k]
    return [{"t": round(r.t, 2), "n": r.n_phantom, "certain": r.n_certain, "pitch": round(r.pitch, 3),
             "yaw": round(r.yaw, 3), "head_rate": round(r.rate, 2),
             "dist": None if r.phantom_dist is None else round(r.phantom_dist, 2)} for r in ex]


def row_dict(r: TickScore) -> Dict[str, Any]:
    d = dict(r.__dict__)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


LOG_HZ = 10.0  # the robot's joint log: one sample per feed read (the lift worker's 10 Hz; the tracker adds more)


def lifter_for(variant: str) -> Callable[[Any, np.ndarray], Lifter]:
    """The lift a card variant replays with, as the robot's floor_watch._lifter does it: `current` the joints at the
    frame's exposure from a LOG_HZ joint log (head_feed.DepthFeed's) when floor_watch has the latency fix, the floor
    split per frame; `nolag` the joints as read (the frame trusted only while the head is slow); `z0` heights from
    z = 0 (the floor watch before 048ae91) -- `z0` / the 048ae91 baseline are the code as it was then."""
    apply_variant(variant)
    lag = getattr(fw, "HEAD_LAG_S", 0.0) if variant not in ("nolag", "z0") else 0.0

    def factory(rec, jlog: np.ndarray) -> Lifter:
        def lift(depth, joints, t_rec):
            if not hasattr(fw, "exposure_frames"):
                return default_lifter(depth, joints, t_rec)  # (the code before the latency fix)
            from roplay.perception.eyes.scene import HeadFrames
            from roplay.runtime.navigation.table_eyes import head_points

            f = HeadFrames(None, [depth], joints)
            te = t_rec - fw.HEAD_LAG_S
            if lag > 0:
                k0 = math.floor(te * LOG_HZ) / LOG_HZ  # the two log samples round the exposure (a 10 Hz log)
                q = [(np.interp(s, jlog[:, 0], jlog[:, 1]), np.interp(s, jlog[:, 0], jlog[:, 2])) for s in
                     (k0, k0 + 1 / LOG_HZ)]
                f_ = (te - k0) * LOG_HZ
                f.exposure_joints = dict(joints, **{fw.HEAD_PITCH_J: float(q[0][0] + f_ * (q[1][0] - q[0][0])),
                                                    fw.HEAD_YAW_J: float(q[0][1] + f_ * (q[1][1] - q[0][1]))})
            rate = head_rate(jlog, te)
            fe, fixed = fw.exposure_frames(f)
            pts = head_points(fe, max_range=fw.FLOOR_REACH + 2.0, stride=fw.FLOOR_STRIDE)[0]
            cam = fw.camera_xyz(fe) if hasattr(fw, "camera_xyz") else None
            return pts, fw.floor_split(pts, trusted=fixed or rate < fw.HEAD_MOVING, cam=cam)
        return lift
    return factory


_SUM_KEYS = ("ticks", "metres", "stale_points", "stale_ticks", "phantom_points", "phantom_ticks", "phantom_acting_ticks", "phantom_hold_ticks",
             "certain_points", "certain_ticks", "real_points", "person_points", "recall_cases", "recall_hits", "low_cases", "low_hits")


def merge_totals(ts: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    out = {k: round(sum(t.get(k) or 0 for t in ts), 2) for k in _SUM_KEYS}
    out["phantom_ticks_per_m"] = round(out["phantom_ticks"] / out["metres"], 3) if out["metres"] > 0.5 else None
    out["recall"] = round(out["recall_hits"] / out["recall_cases"], 3) if out["recall_cases"] else None
    out["low_recall"] = round(out["low_hits"] / out["low_cases"], 3) if out["low_cases"] else None
    return out


def merge_bins(bs: Sequence[Dict[str, Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for b in bs:
        for k, v in b.items():
            o = out.setdefault(k, {})
            for x, y in v.items():
                o[x] = o.get(x, 0) + (y or 0)
    return dict(sorted(out.items()))


# === the sim card ====================================================================================================
IMG_H, IMG_W = 400, 640  # the head depth image (registered to head_color: 640 x 400)
CROUCH = {"idx01_body_joint1": -0.6897, "idx02_body_joint2": 1.5600, "idx03_body_joint3": -0.8640,
          "idx04_body_joint4": 0.0, "idx05_body_joint5": 0.0}  # robot 1's crouch (12-17 recordings' meta.json)
UPRIGHT = {"idx01_body_joint1": 0.0, "idx02_body_joint2": 0.0, "idx03_body_joint3": 0.0, "idx04_body_joint4": 0.0,
           "idx05_body_joint5": 0.0}
CARRY_ARMS = {"idx21_arm_l_joint1": 1.7624, "idx22_arm_l_joint2": -1.5507, "idx23_arm_l_joint3": -1.2808,
              "idx24_arm_l_joint4": -0.7885, "idx25_arm_l_joint5": -1.1156, "idx26_arm_l_joint6": 0.2307,
              "idx27_arm_l_joint7": 0.0631, "idx61_arm_r_joint1": -1.7669, "idx62_arm_r_joint2": -1.5535,
              "idx63_arm_r_joint3": 1.2768, "idx64_arm_r_joint4": -0.7835, "idx65_arm_r_joint5": 1.1161,
              "idx66_arm_r_joint6": 0.2347, "idx67_arm_r_joint7": -0.0612}

# The real head depth's noise (measured 12-17 on data/robot/pp_1215/20261216_151856_watchrec_empty, 40 still frames):
# temporal sd 0.9 / 2.0 / 4.0 / 11 / 17 / 25 / 62 mm at 0.6 / 1.0 / 1.5 / 2.0 / 2.5 / 3.0 / 4.0 m (~2 mm * z^2.3),
# neighbour correlation 0.57 at 1 px, 0.24 at 4 px; holes 14 % of the image (15 % flicker); the floor's time-averaged
# residual to a plane -9 mm at 0.8 m .. +10 mm at 2.5 m (a depth-scale bowl).
NOISE_SD = (0.002, 2.3)  # m at 1 m, exponent
NOISE_CORR = 0.25  # share of the noise correlated over neighbouring strided pixels (4 px apart: 0.24)
NOISE_OUTLIER = 0.005  # share of pixels with a 5 %-of-range error
NOISE_HOLES = 0.10  # random dropout
NOISE_BOWL = 0.010  # depth * (1 + bowl * rho^2), rho^2 the normalized image radius^2 (~ +1-2 cm at the far floor)
NOISE_RANGE = 5.0  # m: no reading past this
FLYING_P = 0.4  # chance a strided pixel at a depth edge reads between the near and the far surface
LAG_S = 0.14  # s: the joints read with a head depth frame are this much newer than its exposure (12-17 recordings:
#               the floor's tilt vs the head's pitch rate, -0.95 correlation; best fit 0.14 s on two runs)


@dataclass
class Prim:
    """A box (yaw about z) or a vertical cylinder (radius hx) on the floor (world frame, z up from the floor)."""
    kind: str
    cx: float
    cy: float
    hx: float
    hy: float
    z0: float
    z1: float
    yaw: float = 0.0
    label: str = "obstacle"  # obstacle (in the band: must be seen) | low (under the band: must not be called one)
    #                          | person | wall | over (above the band: a table top)


@dataclass
class SimScene:
    name: str
    prims: List[Prim] = field(default_factory=list)
    tilt: Tuple[float, float] = (0.0, 0.0)  # rad: the floor ahead's slope along base x / y, relative to the base
    dark: List[Tuple[float, float, float, float, float]] = field(default_factory=list)  # (x0, x1, y0, y1, hole p)
    glossy: List[Tuple[float, float, float, float, float]] = field(default_factory=list)  # (x0, x1, y0, y1, p)


def room_walls(half: float = 3.5) -> List[Prim]:
    """Four walls `half` m round the origin (the background the camera sees past the floor)."""
    return [Prim("box", half + 0.05, 0.0, 0.05, half, 0.0, 2.4, label="wall"),
            Prim("box", -half - 0.05, 0.0, 0.05, half, 0.0, 2.4, label="wall"),
            Prim("box", 0.0, half + 0.05, half, 0.05, 0.0, 2.4, label="wall"),
            Prim("box", 0.0, -half - 0.05, half, 0.05, 0.0, 2.4, label="wall")]


def _cam_pose(joints: Dict[str, float]):
    """(4x4 camera -> floor frame, DepthReading) at these joints: the robot's own model (table_eyes.head_points')."""
    from roplay.perception.camera import depth_reading
    from roplay.perception.eyes.scene import _Robot

    R = _Robot.get()
    rd = depth_reading(R.P, R.geo, "head_depth", joints)
    T = rd.T.copy()
    T[2, 3] += R.base_z
    return T, rd


def _rot(axis: str, a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def joints_at(body: Dict[str, float], pitch: float, yaw: float) -> Dict[str, float]:
    j = dict(CARRY_ARMS)
    j.update(body)
    j.update({HEAD_PITCH_J: pitch, HEAD_YAW_J: yaw, "idx12_head_joint2": 0.0})
    return j


def _hit_box(p: Prim, o: np.ndarray, d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    cy_, sy_ = math.cos(p.yaw), math.sin(p.yaw)
    Rb = np.array([[cy_, sy_, 0], [-sy_, cy_, 0], [0, 0, 1]])  # world -> box
    ob = Rb @ (o - [p.cx, p.cy, 0.0])
    db = d @ Rb.T
    lo, hi = np.array([-p.hx, -p.hy, p.z0]), np.array([p.hx, p.hy, p.z1])
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (lo - ob) / db, (hi - ob) / db
    tmin = np.nanmax(np.minimum(t1, t2), axis=1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=1)
    hit = (tmin <= tmax) & (tmax > 0)
    return hit, np.where(tmin > 0, tmin, tmax)


def _hit_cyl(p: Prim, o: np.ndarray, d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ox, oy = o[0] - p.cx, o[1] - p.cy
    a = d[:, 0] ** 2 + d[:, 1] ** 2
    b = 2 * (ox * d[:, 0] + oy * d[:, 1])
    disc = b * b - 4 * a * (ox * ox + oy * oy - p.hx ** 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        th = (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a)
        tc = (p.z1 - o[2]) / d[:, 2]
    z = o[2] + th * d[:, 2]
    side = (disc >= 0) & (th > 0) & (z >= p.z0) & (z <= p.z1)
    xc, yc = ox + tc * d[:, 0], oy + tc * d[:, 1]
    cap = (tc > 0) & (xc * xc + yc * yc <= p.hx ** 2)
    return side | cap, np.where(side & cap, np.minimum(th, tc), np.where(cap, tc, th))


def render(scene: SimScene, joints: Dict[str, float], pose=(0.0, 0.0, 0.0), err=(0.0, 0.0, 0.0),
           noise: bool = True, rng: Optional[np.random.Generator] = None, stride: int = fw.FLOOR_STRIDE
           ) -> Tuple[np.ndarray, np.ndarray]:
    """(depth uint16 mm on the full image, only every `stride`-th pixel filled -- what the floor watch reads; the label
    of each strided pixel: prim index, -1 floor, -2 nothing) seen from the base at world `pose` (x, y, yaw) by the
    camera at `joints`, its true pose off the model by `err` = (pitch rad, roll rad, height m)."""
    from roplay.perception.camera import _ray_grid

    rng = rng or np.random.default_rng(0)
    T, rd = _cam_pose(joints)
    Rm = T[:3, :3] @ _rot("x", err[0]) @ _rot("z", err[1])  # optical frame: x right (pitch), z forward (roll)
    c, s = math.cos(pose[2]), math.sin(pose[2])
    Rw = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    o = Rw @ (T[:3, 3] + [0.0, 0.0, err[2]]) + [pose[0], pose[1], 0.0]
    g = _ray_grid(tuple(float(x) for x in rd.intrinsics), tuple(float(x) for x in rd.distortion) if rd.distortion
                  else None, IMG_H, IMG_W)[::stride, ::stride]
    h, w = g.shape[:2]
    dc = np.concatenate([g, np.ones((h, w, 1))], -1).reshape(-1, 3)
    d = dc @ (Rw @ Rm).T  # world directions, scaled so the optical z component is 1: t = depth
    t = np.full(len(d), np.inf)
    lab = np.full(len(d), -2, np.int32)
    tx, ty = math.tan(scene.tilt[0]), math.tan(scene.tilt[1])  # the floor: z = tx * x_b + ty * y_b (base frame)
    nw = Rw @ np.array([-tx, -ty, 1.0])
    with np.errstate(divide="ignore", invalid="ignore"):
        tf = (float(nw @ np.array([pose[0], pose[1], 0.0])) - o @ nw) / (d @ nw)
    ok = (tf > 0) & np.isfinite(tf)
    t[ok], lab[ok] = tf[ok], -1
    for k, p in enumerate(scene.prims):
        hit, th = (_hit_box if p.kind == "box" else _hit_cyl)(p, o, d)
        better = hit & (th < t)
        t[better], lab[better] = th[better], k
    z = t.reshape(h, w)
    lab = lab.reshape(h, w)
    if noise:
        from scipy import ndimage

        P = o + np.where(np.isfinite(t), t, 0.0)[:, None] * d
        px, py = P[:, 0].reshape(h, w), P[:, 1].reshape(h, w)
        z = z * (1.0 + NOISE_BOWL * (dc[:, 0] ** 2 + dc[:, 1] ** 2).reshape(h, w))
        zf = np.where(np.isfinite(z), z, 50.0)
        sd = NOISE_SD[0] * np.power(np.minimum(zf, 10.0), NOISE_SD[1])
        corr = ndimage.gaussian_filter(rng.standard_normal((h, w)), 0.8)
        corr /= max(float(corr.std()), 1e-9)
        e = sd * (math.sqrt(1 - NOISE_CORR ** 2) * rng.standard_normal((h, w)) + NOISE_CORR * corr)
        out = rng.random((h, w)) < NOISE_OUTLIER
        e[out] += rng.standard_normal(int(out.sum())) * 0.05 * zf[out]
        nb_max = np.maximum.reduce([np.roll(zf, 1, 0), np.roll(zf, -1, 0), np.roll(zf, 1, 1), np.roll(zf, -1, 1)])
        edge = (nb_max - zf > 0.10) & (rng.random((h, w)) < FLYING_P)
        zf = zf.copy()
        zf[edge] += rng.random(int(edge.sum())) * np.minimum(nb_max[edge] - zf[edge], 3.0)
        z = np.where(np.isfinite(z), zf + e, np.inf)
        holes = rng.random((h, w)) < NOISE_HOLES
        for x0, x1, y0, y1, pr in scene.dark:
            m = (lab == -1) & (px >= x0) & (px <= x1) & (py >= y0) & (py <= y1)
            holes |= m & (rng.random((h, w)) < pr)
        for x0, x1, y0, y1, pr in scene.glossy:
            m = (lab == -1) & (px >= x0) & (px <= x1) & (py >= y0) & (py <= y1) & (rng.random((h, w)) < pr)
            z = np.where(m, z * (1.0 + rng.uniform(-0.15, 0.25, (h, w))), z)  # reflections: mostly longer, some shorter
        z = np.where(holes, np.inf, z)
    depth = np.zeros((IMG_H, IMG_W), np.uint16)
    sub = depth[::stride, ::stride]
    zz = np.where(np.isfinite(z) & (z > 0.1) & (z < NOISE_RANGE), np.round(z * 1000.0), 0)[: sub.shape[0], : sub.shape[1]]
    depth[::stride, ::stride] = zz.astype(np.uint16)
    return depth, lab


def _split_sim(depth: np.ndarray, j: Dict[str, float]):
    """The floor watch's split of a rendered frame lifted at joints `j` (with its camera pivot where it takes one)."""
    pts = default_lifter(depth, j, 0.0)
    if hasattr(fw, "camera_xyz"):
        return fw.floor_split(pts, cam=fw.camera_xyz(type("F", (), {"joints": j})()))
    return fw.floor_split(pts)


WALL_PAD = 0.20  # m: a wall seen in a frame with too little floor to level it is read up to ~15 cm off with a 5 deg
#                  head error (it is the LiDARs' anyway): on the wall, not a phantom


def truth_mask(scene: SimScene, xy_world: np.ndarray, labels: Sequence[str], pad: float = 0.10) -> np.ndarray:
    """Points (world xy) within `pad` of a prim with one of these labels (its footprint)."""
    m = np.zeros(len(xy_world), bool)
    for p in scene.prims:
        if p.label not in labels:
            continue
        pad_ = max(pad, WALL_PAD) if p.label == "wall" else pad
        if p.kind == "box":
            c, s = math.cos(p.yaw), math.sin(p.yaw)
            q = (xy_world - (p.cx, p.cy)) @ np.array([[c, -s], [s, c]])
            m |= (np.abs(q[:, 0]) <= p.hx + pad_) & (np.abs(q[:, 1]) <= p.hy + pad_)
        else:
            m |= np.hypot(xy_world[:, 0] - p.cx, xy_world[:, 1] - p.cy) <= p.hx + pad
    return m


# --- the sim cases ------------------------------------------------------------------------------------------------
HEAD_PITCHES = (-0.10, 0.0, 0.10, 0.20, 0.3535, 0.45)  # rad: nav-gaze's range (up at a person .. a floor look)
HEAD_YAWS = (-0.8, -0.4, 0.0, 0.4, 0.8)  # rad
ERRS = {"nominal": (0.0, 0.0, 0.0), "pitch+5": (math.radians(5), 0.0, 0.0), "pitch-5": (math.radians(-5), 0.0, 0.0),
        "roll+2": (0.0, math.radians(2), 0.0), "roll-2": (0.0, math.radians(-2), 0.0), "height+3": (0.0, 0.0, 0.03),
        "height-3": (0.0, 0.0, -0.03), "worst+": (math.radians(5), math.radians(2), 0.03),
        "worst-": (math.radians(-5), math.radians(-2), -0.03)}
POSTURES = {"crouched": CROUCH, "upright": UPRIGHT}
BOX_HS = (0.03, 0.05, 0.08, 0.12, 0.20)  # m (3 cm: under the band, scored as "seen", not as a must)
BOX_XS = (0.7, 0.9, 1.2, 1.5)  # m, base_link to the box's near face
DRIVE_SPEED = fw.CEILING_SPEED
TICK = 0.1  # s: the watch's 10 Hz (a frame each tick: the floor watch's lift worker rate)
BRAKE_LAG = 0.15  # s from the stop to the wheels braking (follow_replay.CMD_LAG_S)
BRAKE = 0.5  # m/s^2 (watch.DECEL; robot 12-15 / 12-18: 0.5-0.57)


def clear_scene(name: str) -> SimScene:
    """The clear-floor scenes (nothing in the band in the strip: any floor-watch point in the strip is a phantom)."""
    w = room_walls()
    if name == "floor":
        return SimScene(name, w)
    if name == "sill_1cm":
        return SimScene(name, w + [Prim("box", 1.0, 0.0, 0.03, 2.0, 0.0, 0.01, label="low")])
    if name == "sill_2cm":
        return SimScene(name, w + [Prim("box", 1.2, 0.0, 0.04, 2.0, 0.0, 0.02, label="low")])
    if name == "cable_1cm":
        return SimScene(name, w + [Prim("box", 1.1, 0.0, 1.5, 0.005, 0.0, 0.01, yaw=math.radians(60), label="low")])
    if name == "tilt+1x":
        return SimScene(name, w, tilt=(math.radians(1), 0.0))
    if name == "tilt-1x":
        return SimScene(name, w, tilt=(math.radians(-1), 0.0))
    if name == "tilt+1y":
        return SimScene(name, w, tilt=(0.0, math.radians(1)))
    if name == "dark_floor":
        return SimScene(name, w, dark=[(0.5, 1.4, -0.6, 0.6, 0.9), (1.4, 3.0, -2.0, 2.0, 0.5)])
    if name == "glossy_floor":
        return SimScene(name, w, glossy=[(0.4, 3.0, -2.0, 2.0, 0.08)])
    if name == "table_beside":  # a table top over the strip's side, its legs outside the strip
        return SimScene(name, w + [Prim("box", 1.3, 0.85, 0.40, 0.40, 0.72, 0.75, label="over"),
                                   Prim("cyl", 0.95, 0.52, 0.025, 0.025, 0.0, 0.72, label="obstacle"),
                                   Prim("cyl", 1.65, 0.52, 0.025, 0.025, 0.0, 0.72, label="obstacle"),
                                   Prim("cyl", 0.95, 1.18, 0.025, 0.025, 0.0, 0.72, label="obstacle"),
                                   Prim("cyl", 1.65, 1.18, 0.025, 0.025, 0.0, 0.72, label="obstacle")])
    raise KeyError(name)


CLEAR_SCENES = ("floor", "sill_1cm", "sill_2cm", "cable_1cm", "tilt+1x", "tilt-1x", "tilt+1y", "dark_floor",
                "glossy_floor", "table_beside")


def object_scene(kind: str, h: float, x: float, y: float = 0.0) -> SimScene:
    """One thing in the strip, its near face `x` m ahead of base_link (the start pose)."""
    w = room_walls()
    if kind == "box":
        return SimScene(f"box{int(round(h * 100))}cm@{x}", w + [Prim("box", x + 0.12, y, 0.12, 0.15, 0.0, h,
                                                                     label="low" if h < fw.FLOOR_BAND[0] else "obstacle")])
    if kind == "table_leg":
        return SimScene(f"table_leg@{x}", w + [Prim("cyl", x + 0.025, y, 0.025, 0.025, 0.0, 0.72)])
    if kind == "feet":  # a person standing: two shoes and the legs
        return SimScene(f"feet@{x}", w + [Prim("box", x + 0.13, y + 0.11, 0.13, 0.05, 0.0, 0.07, label="person"),
                                          Prim("box", x + 0.13, y - 0.11, 0.13, 0.05, 0.0, 0.07, label="person"),
                                          Prim("cyl", x + 0.20, y + 0.11, 0.06, 0.06, 0.07, 0.85, label="person"),
                                          Prim("cyl", x + 0.20, y - 0.11, 0.06, 0.06, 0.07, 0.85, label="person")])
    raise KeyError(kind)


def _strip_world(pose) -> Callable[[np.ndarray], np.ndarray]:
    return lambda xy: _to_world(xy, pose)


def sweep_clear(scene_name: str, posture: str, err: str, draws: int = 2, seed: int = 0) -> Dict[str, Any]:
    """One clear scene over the head grid: per-frame phantoms (floor_split's points in the strip on nothing)."""
    scene = clear_scene(scene_name)
    rng = np.random.default_rng(seed)
    frames, ph_frames, ph_pts, worst = 0, 0, 0, None
    for pitch in HEAD_PITCHES:
        for yaw in HEAD_YAWS:
            j = joints_at(POSTURES[posture], pitch, yaw)
            for _ in range(draws):
                depth, _ = render(scene, j, err=ERRS[err], rng=rng)
                obs, _ = _split_sim(depth, j)
                s_ = obs[in_strip(obs)] if len(obs) else obs
                ph = s_[~truth_mask(scene, s_, ("obstacle", "person", "wall"))] if len(s_) else s_
                frames += 1
                if len(ph):
                    ph_frames += 1
                    ph_pts += len(ph)
                    if worst is None or len(ph) > worst["n"]:
                        worst = {"pitch": pitch, "yaw": yaw, "n": int(len(ph)),
                                 "x": [round(float(ph[:, 0].min()), 2), round(float(ph[:, 0].max()), 2)]}
    return {"kind": "sweep_clear", "scene": scene_name, "posture": posture, "err": err, "frames": frames,
            "phantom_frames": ph_frames, "phantom_points": ph_pts, "worst": worst}


def sweep_detect(kind: str, h: float, x: float, posture: str, err: str, seed: int = 0) -> Dict[str, Any]:
    """One thing in the strip over the head grid: in view (>= MIN_POINTS strided pixels on its band part) -> seen
    (>= MIN_POINTS floor-watch points on it)."""
    scene = object_scene(kind, h, x)
    rng = np.random.default_rng(seed)
    vis, seen, ph_frames = 0, 0, 0
    labels = ("obstacle", "person", "low")
    for pitch in HEAD_PITCHES:
        for yaw in HEAD_YAWS:
            j = joints_at(POSTURES[posture], pitch, yaw)
            depth, lab = render(scene, j, err=ERRS[err], rng=rng)
            _, lab0 = render(scene, j, err=ERRS[err], noise=False)
            obs, _ = _split_sim(depth, j)
            on = truth_mask(scene, obs, labels, pad=0.05) if len(obs) else np.zeros(0, bool)
            k = [i for i, p in enumerate(scene.prims) if p.label in labels]
            in_view = int(np.isin(lab0, k).sum()) >= MIN_POINTS
            s_ = obs[in_strip(obs)] if len(obs) else obs
            ph = s_[~truth_mask(scene, s_, labels + ("wall",))] if len(s_) else s_
            ph_frames += bool(len(ph))
            if in_view:
                vis += 1
                seen += int(on.sum()) >= MIN_POINTS
    return {"kind": "sweep_detect", "object": kind, "h": h, "x": x, "posture": posture, "err": err,
            "visible": vis, "seen": seen, "phantom_frames": ph_frames}


def head_schedule(name: str) -> Callable[[float], Tuple[float, float]]:
    """(pitch, yaw) of the head at time t: `fixed` the drive pose; `gaze` nav-gaze's cycle (up at a person off to a
    side 1.2 s, a floor look 0.6 s, moves at 2 rad/s); `up` looking at a person the whole time."""
    if name == "fixed":
        return lambda t: (fw.DRIVE_HEAD_PITCH, 0.0)
    if name == "up":
        return lambda t: (0.0, 0.0)
    if name == "gaze":
        keys = [(0.0, (0.0, 0.5)), (1.2, (0.0, 0.5)), (1.6, (fw.DRIVE_HEAD_PITCH, 0.0)), (2.2, (fw.DRIVE_HEAD_PITCH, 0.0)),
                (2.6, (0.0, -0.5)), (3.8, (0.0, -0.5)), (4.2, (fw.DRIVE_HEAD_PITCH, 0.0)), (4.8, (fw.DRIVE_HEAD_PITCH, 0.0)),
                (5.2, (0.0, 0.5))]
        period = 5.2
        ts = np.array([k[0] for k in keys])
        ps = np.array([k[1][0] for k in keys])
        ys = np.array([k[1][1] for k in keys])

        def at(t):
            u = t % period
            # smooth (cosine) between the keys: the peak rate ~ 1.6 x the mean (0.35 rad in 0.4 s -> ~1.4 rad/s)
            i = int(np.searchsorted(ts, u, side="right")) - 1
            i = min(max(i, 0), len(ts) - 2)
            f = (u - ts[i]) / (ts[i + 1] - ts[i])
            f = 0.5 - 0.5 * math.cos(math.pi * f)
            return (float(ps[i] + f * (ps[i + 1] - ps[i])), float(ys[i] + f * (ys[i + 1] - ys[i])))
        return at
    raise KeyError(name)


def _drive(scene: SimScene, posture: str, err: str, head: str, metres: float, seed: int, lag_fix: bool,
           start_t: float = 0.0) -> Dict[str, Any]:
    """Drive the base along +x at DRIVE_SPEED from the origin (open loop: it doesn't stop), the head on `head`'s
    schedule, the floor watch on each 10 Hz tick's frame: rendered at the head's true pose at its exposure; the joints
    the lift gets are LAG_S newer (as the robot reads them), or -- lag_fix -- looked up at the exposure in a 10 Hz
    joint log (floor_watch.JointLog, the robot's fix). Per tick: the phantoms in the strip, the floor watch's own strip
    distance vs the true gap to the first obstacle. From that series: where the watch's stop rule (strip distance <
    stopping distance on CONFIRM ticks) would stop it, and the gap left after BRAKE_LAG and braking."""
    from roplay.runtime.navigation.watch import CONFIRM

    rng = np.random.default_rng(seed)
    sched = head_schedule(head)
    body = POSTURES[posture]
    state: Dict[str, Any] = {"pts": None, "t": None, "x": 0.0, "view": None}

    def source():
        if state["pts"] is None:
            return None
        return (state["t"], state["pts"]) if state["view"] is None else (state["t"], state["pts"], state["view"])
    fwatch = fw.FloorWatch(source, odom=lambda: (state["x"], 0.0, 0.0), clock=lambda: state["t"])
    fwatch.replace_seen = True
    jlog = fw.JointLog() if lag_fix and hasattr(fw, "JointLog") else None
    obst = [p for p in scene.prims if p.label in ("obstacle", "person")]
    face = min((p.cx - p.hx for p in obst), default=math.inf)
    band = stopping_distance(DRIVE_SPEED)
    series = []  # (gap, floor-watch strip distance)
    ph_ticks = ph_pts = 0
    first_seen = None
    x, t = 0.0, start_t
    while x <= metres:
        gap = face - (x + FOOTPRINT[0])
        if gap < 0.03:
            break
        q_true, q_read = sched(t), sched(t + LAG_S)  # the joints read with the frame: LAG_S newer than its exposure
        q_lift = q_read
        if jlog is not None:
            for k in range(3):  # the robot's log: a sample at each feed read (~10-30 Hz)
                tk = t + LAG_S - k * TICK / 3
                jlog.add(tk, *sched(tk))
            q_lift = jlog.at(t + LAG_S - fw.HEAD_LAG_S) or q_read
        jt, jl = joints_at(body, *q_true), joints_at(body, *q_lift)
        depth, _ = render(scene, jt, pose=(x, 0.0, 0.0), err=ERRS[err], rng=rng)
        state["pts"], state["t"], state["x"] = default_lifter(depth, jl, 0.0), t, x
        if hasattr(fw, "HEAD_MOVING"):  # (the robot's lift: a frame without exposure joints is trusted while the head is slow)
            a, b = sched(t - 0.1), sched(t + 0.1)
            rate = max(abs(b[0] - a[0]), abs(b[1] - a[1])) / 0.2
            cam = fw.camera_xyz(type("F", (), {"joints": jl})()) if hasattr(fw, "camera_xyz") else None
            state["view"] = fw.floor_split(state["pts"], trusted=jlog is not None or rate < fw.HEAD_MOVING, cam=cam)
        out = fwatch.obstacles((1.0, 0.0), DRIVE_SPEED)
        s_ = out[in_strip(out)] if len(out) else out
        if len(s_):
            real = truth_mask(scene, s_ + [x, 0.0], ("obstacle", "person", "wall"))
            ph = s_[~real]
            if len(ph):
                ph_ticks += 1
                ph_pts += len(ph)
            if first_seen is None and real.sum() >= MIN_POINTS and math.isfinite(face):
                first_seen = gap
        series.append((gap, strip_distance(out, (1.0, 0.0)) if len(out) else None))
        x += DRIVE_SPEED * TICK
        t += TICK
    stop_gap, run = None, 0
    for gap, dist in series:
        run = run + 1 if dist is not None and dist < band else 0
        if run >= CONFIRM:
            stop_gap = gap
            break
    stopped = stop_gap is not None
    stop_gap = stop_gap if stop_gap is not None and math.isfinite(stop_gap) else None
    final = None if stop_gap is None else stop_gap - DRIVE_SPEED * BRAKE_LAG - DRIVE_SPEED ** 2 / (2 * BRAKE)
    win = [(g, d) for g, d in series if g <= band + 0.3]  # the ticks where the watch must have it right
    late = max(((math.inf if d is None else d - g) for g, d in win), default=None)
    return {"ticks": len(series), "phantom_ticks": ph_ticks, "phantom_points": ph_pts, "stopped": stopped,
            "stop_gap": None if stop_gap is None else round(stop_gap, 3),
            "false_stop": stopped and (stop_gap is None or stop_gap > band + 0.6),
            "final_gap": None if final is None else round(final, 3),
            "late_m": None if late is None else (round(late, 3) if math.isfinite(late) else "unseen"),
            "first_seen_gap": None if first_seen is None else round(first_seen, 2), "driven": round(x, 2)}


CLEAR_DRIVE_M = 2.4  # m: the clear legs end with the bumper 0.65 m from the room's wall (its stop is a real one)
DIST_TOL = 0.05  # m: the floor watch's strip distance may read this much past the true gap (watch.STOP_MARGIN)


def drive_box(h: float, y: float, posture: str, err: str, head: str, seed: int = 0, lag_fix: bool = True) -> Dict:
    """Bar: within the stopping distance + 0.3 m of the box, every tick's floor-watch distance <= gap + DIST_TOL."""
    scene = object_scene("box", h, 2.0, y)
    r = _drive(scene, posture, err, head, 2.6, seed, lag_fix)
    late = r["late_m"]
    r.update(kind="drive_box", h=h, y=y, posture=posture, err=err, head=head, must=h >= fw.FLOOR_BAND[0],
             pass_=late is not None and late != "unseen" and late <= DIST_TOL)
    return r


def drive_clear(scene_name: str, posture: str, err: str, head: str, seed: int = 0, lag_fix: bool = True) -> Dict:
    scene = clear_scene(scene_name)
    r = _drive(scene, posture, err, head, CLEAR_DRIVE_M, seed, lag_fix)
    r.update(kind="drive_clear", scene=scene_name, posture=posture, err=err, head=head,
             pass_=r["phantom_ticks"] == 0 and not r["stopped"])
    return r


def sim_jobs(quick: bool = False) -> List[Tuple[str, tuple]]:
    jobs: List[Tuple[str, tuple]] = []
    errs = list(ERRS) if not quick else ["nominal", "worst+"]
    scenes = CLEAR_SCENES if not quick else ("floor", "sill_2cm")
    for s in scenes:
        for pz in POSTURES:
            for e in errs:
                jobs.append(("sweep_clear", (s, pz, e)))
    for kind, hs in (("box", BOX_HS), ("table_leg", (0.72,)), ("feet", (0.07,))):
        for h in (hs if not quick else hs[1:2]):
            for x in (BOX_XS if not quick else (0.9,)):
                for pz in POSTURES:
                    for e in (("nominal", "worst+", "worst-") if not quick else ("nominal",)):
                        jobs.append(("sweep_detect", (kind, h, x, pz, e)))
    for h in (BOX_HS if not quick else (0.05,)):
        for y in ((0.0, 0.22) if not quick else (0.0,)):
            for pz in POSTURES:
                for e in (("nominal", "worst+", "worst-") if not quick else ("nominal",)):
                    for head in (("fixed", "gaze") if not quick else ("gaze",)):
                        jobs.append(("drive_box", (h, y, pz, e, head)))
    for s in (("floor", "sill_2cm", "cable_1cm", "tilt+1x", "dark_floor", "glossy_floor") if not quick else ("floor",)):
        for pz in POSTURES:
            for e in (("nominal", "worst+", "worst-") if not quick else ("worst+",)):
                for head in (("fixed", "gaze") if not quick else ("gaze",)):
                    jobs.append(("drive_clear", (s, pz, e, head)))
    return jobs


def _sim_one(job) -> Dict[str, Any]:
    import os

    os.environ.setdefault("ROPLAY_TWIN_STALE_OK", "1")
    (kind, args), variant = job
    apply_variant(variant)
    fn = {"sweep_clear": sweep_clear, "sweep_detect": sweep_detect, "drive_box": drive_box,
          "drive_clear": drive_clear}[kind]
    if kind.startswith("drive"):
        return fn(*args, lag_fix=variant != "nolag")
    return fn(*args)


BASELINE = "048ae918"  # the floor watch the card was first scored on (nav-follow2's floor line fit, 12-17)


def apply_variant(variant: str) -> None:
    """Module switches for a card variant in this process. `base[:commit]`: floor_watch.py as it was at that commit
    (default BASELINE; read with git show, loaded in place of the current one for this card); `z0`: the baseline with
    heights from z = 0 (the floor watch before 048ae91); `nolag`: the current one without the joints' latency fix."""
    global fw
    if variant.startswith("base") or variant == "z0":
        import importlib.util
        import subprocess
        import tempfile

        commit = variant.split(":", 1)[1] if ":" in variant else BASELINE
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        src = subprocess.run(["git", "-C", root, "show", f"{commit}:roplay/runtime/navigation/floor_watch.py"],
                             check=True, capture_output=True, text=True).stdout
        path = os.path.join(tempfile.mkdtemp(prefix="floor_watch_"), "floor_watch_base.py")
        with open(path, "w") as f:
            f.write(src)
        spec = importlib.util.spec_from_file_location("floor_watch_base", path)
        mod = importlib.util.module_from_spec(spec)
        import sys

        sys.modules["floor_watch_base"] = mod  # (its dataclasses look their module up)
        spec.loader.exec_module(mod)
        fw = mod
    if variant == "z0":
        fw.TILT_FIX = False


def sim_card(workers: int = 3, variant: str = "current", quick: bool = False,
             log: Callable[[str], None] = lambda s: None) -> Dict[str, Any]:
    from concurrent.futures import ProcessPoolExecutor

    jobs = sim_jobs(quick)
    rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max(1, min(3, workers))) as ex:
        for i, r in enumerate(ex.map(_sim_one, [(j, variant) for j in jobs])):
            rows.append(r)
            if i % 20 == 0:
                log(f"  {i + 1}/{len(jobs)} {json.dumps(r)[:200]}")
    return {"card": "sim", "variant": variant, "quick": quick, "rows": rows, "total": sim_totals(rows)}


def sim_totals(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    sc = [r for r in rows if r["kind"] == "sweep_clear"]
    sd = [r for r in rows if r["kind"] == "sweep_detect"]
    db = [r for r in rows if r["kind"] == "drive_box"]
    dc = [r for r in rows if r["kind"] == "drive_clear"]
    out: Dict[str, Any] = {
        "clear_frames": sum(r["frames"] for r in sc), "clear_phantom_frames": sum(r["phantom_frames"] for r in sc),
        "clear_phantom_points": sum(r["phantom_points"] for r in sc),
        "clear_cases_failing": sum(1 for r in sc if r["phantom_frames"]),
        "clear_cases": len(sc),
        "detect_phantom_frames": sum(r["phantom_frames"] for r in sd),
        "drive_clear_runs": len(dc), "drive_clear_phantom_ticks": sum(r["phantom_ticks"] for r in dc),
        "drive_clear_stops": sum(1 for r in dc if r["stopped"]),
        "drive_box_must": sum(1 for r in db if r["must"]),
        "drive_box_pass": sum(1 for r in db if r["must"] and r["pass_"]),
        "drive_box_false_stop": sum(1 for r in db if r["false_stop"]),
        "drive_box_phantom_ticks": sum(r["phantom_ticks"] for r in db),
    }
    by: Dict[str, Dict[str, int]] = {}
    for r in sd:
        k = f"{r['object']} {int(round(r['h'] * 100))}cm @{r['x']}"
        b = by.setdefault(k, {"visible": 0, "seen": 0})
        b["visible"] += r["visible"]
        b["seen"] += r["seen"]
    out["detect"] = {k: dict(v, rate=round(v["seen"] / v["visible"], 3) if v["visible"] else None)
                     for k, v in sorted(by.items())}
    byh: Dict[str, Dict[str, int]] = {}
    for r in db:
        k = f"{int(round(r['h'] * 100))}cm {r['head']}"
        b = byh.setdefault(k, {"runs": 0, "pass": 0})
        b["runs"] += 1
        b["pass"] += int(r["pass_"])
    out["drive_box"] = dict(sorted(byh.items()))
    return out


def compare_cards(before: Dict[str, Any], after: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """(side-by-side lines, what got worse): phantoms (counts) may not rise; detections / passes may not fall. Noise:
    a count's rise counts only past max(1, 5 % of it)... for phantoms the bar is 0 so any rise is worse."""
    lines, worse = [], []
    lower_better = ("phantom", "false", "stops", "failing", "certain", "contact", "stale")
    bt, at = before.get("total", {}), after.get("total", {})
    for k in sorted(set(bt) | set(at)):
        b, a = bt.get(k), at.get(k)
        if isinstance(b, dict) or isinstance(a, dict):
            for kk in sorted(set(b or {}) | set(a or {})):
                bb, aa = (b or {}).get(kk), (a or {}).get(kk)
                lines.append(f"  {k}.{kk}: {bb} -> {aa}")
                if k in ("detect", "drive_box") and bb and aa:
                    rb = bb.get("rate", bb.get("pass", 0) / max(1, bb.get("runs", 1)))
                    ra = aa.get("rate", aa.get("pass", 0) / max(1, aa.get("runs", 1)))
                    if rb is not None and ra is not None and ra < rb - 0.02:
                        worse.append(f"{k}.{kk}: {rb} -> {ra}")
            continue
        lines.append(f"{k}: {b} -> {a}")
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if any(w in k for w in lower_better) and a > b:
                worse.append(f"{k}: {b} -> {a}")
            if k in ("low_hits", "drive_box_pass") and a < b:  # (recall of tall things is the LiDARs': reported only)
                worse.append(f"{k}: {b} -> {a}")
    return lines, worse


def markdown_rows(before: Dict[str, Any], after: Dict[str, Any]) -> str:
    """The doc's before / after table: per recording (real) or per case group (sim)."""
    out = []
    if before.get("card") == "real":
        out.append("| recording | m driven | phantom ticks | phantom pts | acting (>= 8 pts) | stale ticks | driven-over pts "
                   "| low things seen (ticks) | all LiDAR things seen |")
        out.append("|---|---|---|---|---|---|---|---|---|")
        for k in sorted(set(before["runs"]) | set(after["runs"])):
            b, a = before["runs"].get(k, {}).get("total", {}), after["runs"].get(k, {}).get("total", {})

            def ba(x):
                return f"{b.get(x)} -> **{a.get(x)}**"
            out.append(f"| {k.split('_watchrec_')[-1]} | {a.get('metres')} | {ba('phantom_ticks')} | {ba('phantom_points')} | "
                       f"{ba('phantom_acting_ticks')} | {ba('stale_ticks')} | {ba('certain_points')} | "
                       f"{b.get('low_hits')}/{b.get('low_cases')} -> **{a.get('low_hits')}/{a.get('low_cases')}** | "
                       f"{b.get('recall_hits')}/{b.get('recall_cases')} -> {a.get('recall_hits')} |")
        return "\n".join(out)
    groups: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for name, card in (("b", before), ("a", after)):
        for r in card["rows"]:
            if r["kind"] == "sweep_clear":
                k = f"per-frame clear: {r['scene']}"
            elif r["kind"] == "sweep_detect":
                k = f"per-frame detect: {r['object']} {int(round(r['h'] * 100))} cm @ {r['x']} m"
            elif r["kind"] == "drive_box":
                k = f"drive at a box {int(round(r['h'] * 100))} cm, head {r['head']}"
            else:
                k = f"drive clear: {r['scene']}, head {r['head']}"
            groups.setdefault(k, {"b": [], "a": []})[name].append(r)
    out.append("| case (postures x errors) | before | after |")
    out.append("|---|---|---|")

    def cell(rs):
        if not rs:
            return "-"
        r0 = rs[0]
        if r0["kind"] == "sweep_clear":
            return f"{sum(r['phantom_frames'] for r in rs)}/{sum(r['frames'] for r in rs)} frames with phantoms"
        if r0["kind"] == "sweep_detect":
            v, s = sum(r["visible"] for r in rs), sum(r["seen"] for r in rs)
            ph = sum(r["phantom_frames"] for r in rs)
            return f"seen {s}/{v} in view" + (f", {ph} phantom frames" if ph else "")
        if r0["kind"] == "drive_box":
            late = [r["late_m"] for r in rs if r["late_m"] not in (None, "unseen")]
            return (f"{sum(r['pass_'] for r in rs)}/{len(rs)} pass, worst late {max(late) if late else '-'} m, "
                    f"phantom ticks {sum(r['phantom_ticks'] for r in rs)}")
        return (f"{sum(r['pass_'] for r in rs)}/{len(rs)} pass, phantom ticks {sum(r['phantom_ticks'] for r in rs)}, "
                f"stops {sum(bool(r['stopped']) for r in rs)}")
    for k in sorted(groups):
        out.append(f"| {k} | {cell(groups[k]['b'])} | **{cell(groups[k]['a'])}** |")
    return "\n".join(out)
