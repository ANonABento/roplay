"""Follow-me replay bench: a robot follow run (nav_robot.py follow -> summary.json `ticks`) and the watch recording
made alongside it (scripts/watch_rec.py: head depth + both LiDARs with stamps, arrival times and joints) run tick by
tick through the real person detection (real_nav.detect_people), PersonTracker and FollowController offline.

    rec = Recording(rec_dir); ticks = load_ticks(nav_dir)
    off = align(ticks, rec)              # recording clock -> wall (time.time()), from the LiDAR walls vs odometry
    rows = replay(ticks, rec, off)       # one row per logged tick: the replayed detection / track / state
    report(ticks, rows)                  # % following / holding / searching (logged vs replayed), why searching, gaps

**The clocks.** The recorder stamps frames on its own monotonic clock (its process start = 0); the follow's ticks
carry `wall` = time.time() and the odometry's `odom_t` stamp (wall). The offset is the one at which the LiDAR's walls,
put into the odometry frame with the logged poses, land sharpest (fewest occupied 5 cm cells): the robot turns and
drives, so a wrong offset smears every wall. Seeded by the recording folder's name (the robot's UTC clock).

**Open loop.** The poses are the logged ones (the robot moved as it did), so the detection and the tracker are judged
exactly; the controller's replayed state is what it would have *wanted* at those poses (its speed is reset to the sent
one each tick, as the robot does), not a new trajectory. Closed-loop checks of a controller change are the twin's
(smooth_twin / n6_twin follow scenarios).

Each tick gets the newest head frame that had arrived by then -- once (the robot's `new_only` feed: no new frame ->
no head detection that tick) -- and the newest sweep of each LiDAR, as `head_lidar_detect` reads them.
"""

from __future__ import annotations

import bisect
import calendar
import glob
import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

SOURCES = ("head_depth", "lidar_front", "lidar_rear")
STAND_SPEED = 0.2  # m/s: a person slower than this (their detections over STAND_WINDOW_S) is standing
STAND_WINDOW_S = 1.0  # s
STAND_MIN_S = 1.5  # s standing before the gap is counted as "the gap once they stood"
CMD_FORWARD = 0.02  # m/s: a forward command of ours
CMD_WINDOW_S = 0.7  # s: the longest roll-out of a forward command (0.3 m/s at CMD_BRAKE + the lag)
CMD_BRAKE = 0.55  # m/s^2 the base sheds speed at (robot 12-15 / 12-18: 0.5-0.57)
CMD_LAG_S = 0.15  # s from our command to the wheels
ROBOT_CLOSING = 0.05  # m/s: the robot's own speed toward the person over this = the robot is closing in


def load_ticks(nav_dir: str) -> List[Dict[str, Any]]:
    d = json.load(open(os.path.join(nav_dir, "summary.json")))
    return list(d.get("ticks") or [])


class Recording:
    """A watchrec folder's frame index (stamp, arrival per source; the data loaded on demand, the last few kept)."""

    def __init__(self, run_dir: str, sources: Sequence[str] = SOURCES):
        from roplay.rally.watch_timing import DUP_STAMP_S

        self.dir = run_dir
        self.meta = json.load(open(os.path.join(run_dir, "meta.json")))
        self.idx: Dict[str, Dict[str, np.ndarray]] = {}
        for src in sources:
            files, st, ar = [], [], []
            for f in sorted(glob.glob(os.path.join(run_dir, f"{src}_*.npz"))):
                z = np.load(f)
                s = float(z["stamp"])
                if st and abs(s - st[-1]) < DUP_STAMP_S:
                    continue
                files.append(f)
                st.append(s)
                ar.append(float(z["arrival"]))
            o = np.argsort(ar, kind="stable")
            self.idx[src] = {"file": np.array(files)[o] if files else np.array([]), "stamp": np.array(st)[o],
                             "arrival": np.array(ar)[o]}
        self._cache: Dict[str, Any] = {}

    def latest(self, src: str, t: float) -> int:
        """Index of the newest frame of `src` that had arrived by recording time `t` (-1: none yet)."""
        return int(np.searchsorted(self.idx[src]["arrival"], t, side="right")) - 1

    def load(self, src: str, i: int):
        f = str(self.idx[src]["file"][i])
        if f not in self._cache:
            if len(self._cache) > 16:
                self._cache.pop(next(iter(self._cache)))
            z = np.load(f)
            data = z["depth"] if src == "head_depth" else z["points"].astype(float)
            self._cache[f] = (data, json.loads(str(z["joints"])))
        return self._cache[f]

    def start_guess(self, near_wall: Optional[float] = None) -> Optional[float]:
        """The offset wall - recording clock from the folder name (YYYYmmdd_HHMMSS, the robot's local time: the first
        frame arrives within that second, +0.5 s). The robot's time zone is not recorded (robot 1: UTC+8), so with
        `near_wall` (the follow's first tick) the whole-hour shift that puts the recording's start nearest it wins."""
        m = re.search(r"(\d{8}_\d{6})", os.path.basename(os.path.normpath(self.dir)))
        if not m:
            return None
        w = calendar.timegm(time.strptime(m.group(1), "%Y%m%d_%H%M%S")) + 0.5
        if near_wall is not None:
            w = min((w - h * 1800 for h in range(-28, 29)), key=lambda x: abs(x - near_wall))
        first = min(float(v["arrival"][0]) for v in self.idx.values() if len(v["arrival"]))
        return w - first


def _odom_series(ticks):
    key = "odom" if any("odom" in x for x in ticks) else "pose"
    tw = np.array([x.get(key + "_t", x["wall"]) if x.get(key + "_stamped") else x["wall"] for x in ticks if x.get(key)])
    q = np.array([x[key] for x in ticks if x.get(key)], float)
    tw, i = np.unique(tw, return_index=True)
    q = q[i]
    q[:, 2] = np.unwrap(q[:, 2])
    return tw, q


def align(ticks, rec: Recording, guess: Optional[float] = None, span: float = 3.0, src: str = "lidar_front") -> float:
    """The offset (wall - recording clock) at which the LiDAR's walls land sharpest in the odometry frame."""
    tw, q = _odom_series(ticks)
    guess = rec.start_guess(near_wall=ticks[0]["wall"]) if guess is None else guess
    if guess is None:
        raise ValueError("no clock guess: pass one (wall time - recording time)")
    ix = rec.idx[src]
    scans = []
    for i in range(0, len(ix["stamp"]), 2):
        p, _ = rec.load(src, i)
        r = np.hypot(p[:, 0], p[:, 1])
        k = (p[:, 2] > 0.2) & (p[:, 2] < 1.2) & (r > 0.6) & (r < 6.0)
        scans.append((float(ix["stamp"][i]), p[k][::3, :2]))
    rec._cache.clear()

    def blur(off: float) -> float:
        cells, n = set(), 0
        for st, p in scans:
            w = st + off
            if w < tw[0] or w > tw[-1]:
                continue
            x, y, th = (np.interp(w, tw, q[:, j]) for j in range(3))
            c, s = math.cos(th), math.sin(th)
            g = np.floor(np.c_[x + c * p[:, 0] - s * p[:, 1], y + s * p[:, 0] + c * p[:, 1]] / 0.05).astype(int)
            cells.update(map(tuple, g))
            n += 1
        return len(cells) / max(n, 1)

    best = guess
    for step, half in ((0.1, span), (0.01, 0.1)):
        grid = np.arange(best - half, best + half + 1e-9, step)
        best = float(min(grid, key=blur))
    return best


@dataclass
class Row:
    t: float
    wall: float
    frame: Optional[int]  # head frame index used this tick (None: no new frame)
    people: List[Tuple[float, float]]
    clumps: List[Tuple[float, float, int]]
    seen: bool
    src: str
    xy: Optional[Tuple[float, float]]
    state: str
    want: float
    gap: Optional[float]
    det_ms: float
    near_people: Optional[float] = None  # m from the track's prediction to the nearest head detection
    near_clump: Optional[float] = None  # ... to the nearest LiDAR torso clump
    extra: Dict[str, Any] = field(default_factory=dict)


def default_parts(lidar_alone_s: Optional[float] = None):
    """(tracker, controller) as the robot's follow builds them now (TrackerSource's tracker settings);
    `lidar_alone_s`: another LiDAR-alone time (0: the tracker before nav-follow2)."""
    from roplay.runtime.navigation.follow import FollowController
    from roplay.runtime.navigation.person_tracker import PersonTracker
    from roplay.runtime.navigation.real_nav import FOLLOW_LIDAR_ALONE_S

    s = FOLLOW_LIDAR_ALONE_S if lidar_alone_s is None else lidar_alone_s
    return PersonTracker(lidar_alone_s=s), FollowController()


def replay(ticks, rec: Recording, off: float, parts: Callable[[], Tuple[Any, Any]] = default_parts,
           base_z: Optional[float] = None, enrol_t: Optional[float] = None, log: Callable[[str], None] = lambda s: None
           ) -> List[Row]:
    """Each logged tick through detect -> tracker -> controller (see the module doc). `parts()` -> (tracker,
    controller): the ones under test. Enrolled on the newest frame before the first tick (the robot enrols at t = 0 of
    its clock, just before the first tick), nearest 1.5 m ahead (TrackerSource.ENROL_AHEAD), as the robot does."""
    from roplay.perception.eyes.scene import HeadFrames
    from roplay.runtime.navigation.real_nav import TrackerSource, base_link_z, detect_people

    if base_z is None:
        from roplay.embodiment.profile import load_profile

        base_z = base_link_z(load_profile("agibot_g2_omnipicker"))
    tracker, ctl = parts()
    rows: List[Row] = []
    last_frame = -1
    t_first = ticks[0]["t"]
    enrolled = False
    prev_t = None
    for k, tk in enumerate(ticks):
        r = tk["wall"] - off
        pose = tuple(tk.get("pose") or tk.get("odom"))
        fi = rec.latest("head_depth", r)
        f = None
        if fi >= 0 and fi != last_frame:
            depth, joints = rec.load("head_depth", fi)
            f = HeadFrames(None, [depth], joints)
            last_frame = fi
        lid = []
        for s in ("lidar_front", "lidar_rear"):
            if s in rec.idx:
                li = rec.latest(s, r)
                if li >= 0:
                    lid.append(rec.load(s, li)[0])
        t0 = time.perf_counter()
        people, clumps = detect_people(f, lid, pose, base_z)
        det_ms = (time.perf_counter() - t0) * 1e3
        t = tk["t"]
        if not enrolled:
            ahead = (pose[0] + TrackerSource.ENROL_AHEAD * math.cos(pose[2]),
                     pose[1] + TrackerSource.ENROL_AHEAD * math.sin(pose[2]))
            te = (t_first if enrol_t is None else enrol_t) if k == 0 else t
            if not tracker.start(te, list(people), ahead):
                rows.append(Row(t, tk["wall"], fi if f is not None else None, people, clumps, False, "none", None,
                                "enrolling", 0.0, None, det_ms))
                continue
            tr = tracker.track
            ctl.start(te, (tr.x, tr.y))
            enrolled = True
            prev_t = te
        tr = tracker.track
        pred = tr.predict(t) if tr is not None else None
        out = tracker.update(t, pose, list(people), list(clumps))
        seen = tracker.last_det if out.seen else None
        dt = max(1e-3, t - prev_t) if prev_t is not None else 0.05
        prev_t = t
        cmd = ctl.step(t, dt, pose, seen)
        ctl.v = float(tk["cmd"][0])  # (as the robot: the controller ramps from what was really sent)
        near_p = min((math.dist(p, pred) for p in people), default=None) if pred else None
        near_c = min((math.dist(c[:2], pred) for c in clumps), default=None) if pred else None
        rows.append(Row(t, tk["wall"], fi if f is not None else None, list(people), list(clumps), out.seen, out.source,
                        out.xy, str(cmd.state), float(cmd.v), cmd.gap, det_ms, near_p, near_c,
                        {"head_yaw": cmd.head_yaw}))
        if k % 100 == 0:
            log(f"  tick {k}/{len(ticks)} t={t:.1f} state={cmd.state} seen={out.seen}")
    return rows


# --- metrics -----------------------------------------------------------------------------------------------------
def state_share(states: Sequence[str]) -> Dict[str, float]:
    n = max(1, len(states))
    out: Dict[str, float] = {}
    for s in states:
        out[s] = out.get(s, 0.0) + 1.0 / n
    return {k: round(v, 3) for k, v in sorted(out.items())}


def robot_closing(ticks) -> List[bool]:
    """Per tick: is the robot itself closing in on the person (its odometry speed toward the person's estimate over
    ROBOT_CLOSING m/s, from the neighbouring ticks)? The person stepping in while the robot stands is not."""
    out = []
    for i, tk in enumerate(ticks):
        a, b = ticks[max(0, i - 1)], ticks[min(len(ticks) - 1, i + 1)]
        pa, pb, per = a.get("pose"), b.get("pose"), tk.get("person")
        if not pa or not pb or per is None or b["t"] <= a["t"]:
            out.append(False)
            continue
        vx, vy = (pb[0] - pa[0]) / (b["t"] - a["t"]), (pb[1] - pa[1]) / (b["t"] - a["t"])
        p = tk["pose"]
        d = math.hypot(per[0] - p[0], per[1] - p[1])
        toward = (vx * (per[0] - p[0]) + vy * (per[1] - p[1])) / d if d > 1e-6 else 0.0
        out.append(toward > ROBOT_CLOSING)
    return out


def commanded_forward(ticks, window: float = CMD_WINDOW_S) -> List[bool]:
    """Per tick: is the base still rolling out a forward command of ours -- within that command's own stop time (its
    speed / CMD_BRAKE + CMD_LAG_S, at most `window`) after the last forward command? (12-18 R1b: a fixed 0.6 s caught the
    person walking in right after a 0.03 m/s command, which the base had shed in ~0.2 s.)"""
    out, last, v_last = [], -math.inf, 0.0
    for tk in ticks:
        if tk.get("cmd") and tk["cmd"][0] > CMD_FORWARD:
            last, v_last = tk["t"], tk["cmd"][0]
        out.append(tk["t"] - last <= min(window, v_last / CMD_BRAKE + CMD_LAG_S))
    return out


def closest_robot_caused(ticks) -> Optional[float]:
    """The closest gap while the robot itself was closing in under our own forward command (robot_closing and
    commanded_forward): the follow test's 1.15 m bar. (nav-follow2, 12-17 run d: the 0.975 m 'fail' was the vendor's
    smart mode moving the base ~0.1 m/s toward the person while we sent vx = 0 and only turned -- closest_uncommanded.)"""
    c, f = robot_closing(ticks), commanded_forward(ticks)
    g = [tk["gap"] for tk, m, k in zip(ticks, c, f) if m and k and tk.get("gap") is not None]
    return min(g) if g else None


def closest_uncommanded(ticks) -> Optional[float]:
    """The closest gap while the base closed in on the person with no forward command of ours (the vendor's own motion:
    a flag for the robot test, not our controller's bar)."""
    c, f = robot_closing(ticks), commanded_forward(ticks)
    g = [tk["gap"] for tk, m, k in zip(ticks, c, f) if m and not k and tk.get("gap") is not None]
    return min(g) if g else None


def standing(times: Sequence[float], xy: Sequence[Optional[Tuple[float, float]]]) -> List[bool]:
    """Per sample: the person has moved less than STAND_SPEED * STAND_WINDOW_S over the last STAND_WINDOW_S (None
    positions: not standing)."""
    out = []
    for i, (t, p) in enumerate(zip(times, xy)):
        if p is None:
            out.append(False)
            continue
        j = bisect.bisect_left(list(times), t - STAND_WINDOW_S)
        q = xy[j] if j < i else None
        out.append(q is not None and t - times[j] >= 0.5 * STAND_WINDOW_S
                   and math.dist(p, q) < STAND_SPEED * STAND_WINDOW_S)
    return out


def stood_gaps(times, xy, gaps) -> List[float]:
    """The gaps at samples where the person had been standing STAND_MIN_S or longer."""
    st = standing(times, xy)
    out, since = [], None
    for t, s, g in zip(times, st, gaps):
        since = (since if since is not None else t) if s else None
        if s and t - since >= STAND_MIN_S and g is not None:
            out.append(g)
    return out


def pct(v: Sequence[float], qs=(5, 50, 95)) -> Optional[List[float]]:
    return [round(float(x), 3) for x in np.percentile(v, qs)] if len(v) else None


def why_searching(rows: Sequence[Row]) -> Dict[str, float]:
    """Each replayed searching tick by its cause: no new head frame that tick; the head saw nobody; it saw someone
    but not within the gate (someone else, or our person read far off); (a LiDAR clump within the gate)."""
    n = 0
    out: Dict[str, float] = {}
    for r in rows:
        if r.state != "searching":
            continue
        n += 1
        if r.frame is None:
            k = "no new head frame"
        elif not r.people:
            k = "head saw nobody"
        else:
            k = "head saw someone off the gate"
        if r.near_clump is not None and r.near_clump < 0.6:
            k += " (LiDAR clump within 0.6 m)"
        out[k] = out.get(k, 0) + 1
    return {k: round(v / max(1, n), 3) for k, v in sorted(out.items(), key=lambda kv: -kv[1])}


def report(ticks, rows: Sequence[Row]) -> Dict[str, Any]:
    logged = [tk.get("state", "?") for tk in ticks]
    rep = [r.state for r in rows]
    agree = float(np.mean([a == b for a, b in zip(logged, rep)])) if rows else float("nan")
    lseen = [("det" in tk) for tk in ticks]
    rseen = [r.seen for r in rows]
    det_err = [math.dist(tk["det"], r.extra.get("det", r.xy)) for tk, r in zip(ticks, rows)
               if "det" in tk and r.seen and r.xy is not None]
    times = [r.t for r in rows]
    stood = stood_gaps(times, [r.xy if r.seen else None for r in rows], [r.gap for r in rows])
    stood_logged = stood_gaps([tk["t"] for tk in ticks], [tuple(tk["det"]) if "det" in tk else None for tk in ticks],
                              [tk.get("gap") for tk in ticks])
    moving = [tk.get("gap") for tk in ticks if tk["cmd"][0] > 0.02 and tk.get("gap") is not None]
    frames = [r.frame is not None for r in rows]
    return {
        "ticks": len(ticks), "secs": round(ticks[-1]["t"] - ticks[0]["t"], 1) if ticks else 0,
        "tick_hz": round((len(ticks) - 1) / max(1e-6, ticks[-1]["t"] - ticks[0]["t"]), 1) if len(ticks) > 1 else 0,
        "logged_states": state_share(logged), "replayed_states": state_share(rep), "state_agreement": round(agree, 3),
        "logged_seen_frac": round(float(np.mean(lseen)), 3), "replayed_seen_frac": round(float(np.mean(rseen)), 3),
        "head_frame_new_frac": round(float(np.mean(frames)), 3),
        "head_people_frac": round(float(np.mean([bool(r.people) for r in rows if r.frame is not None] or [0])), 3),
        "replayed_sources": state_share([r.src for r in rows]),
        "why_searching_replayed": why_searching(rows),
        "det_vs_logged_m_p50_p95": pct(det_err, (50, 95)),
        "detect_ms_p50_p95": pct([r.det_ms for r in rows], (50, 95)),
        "closest_m": round(min(tk["gap"] for tk in ticks if tk.get("gap") is not None), 3),
        "closest_robot_caused_m": closest_robot_caused(ticks),
        "closest_uncommanded_m": closest_uncommanded(ticks),
        "min_gap_commanding_forward_m": round(min(moving), 3) if moving else None,
        "stood_gap_logged_p5_50_95": pct(stood_logged), "stood_gap_replayed_p5_50_95": pct(stood),
    }


__all__ = ["Recording", "Row", "align", "closest_robot_caused", "closest_uncommanded", "load_ticks", "replay", "report", "robot_closing",
           "stood_gaps"]
