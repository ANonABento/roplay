"""Speed truth (nav4 step `arrive`, item 3; robot 12-15 finding 4): commanded 0.30 m/s read 0.36-0.37 m/s from the map
pose, twice. Which is it, the base or the reading?

**Three witnesses** of one straight drive, beside the command:
- the map pose (`Slam.get_curr_pose`): its speed over its own stamps (`PoseWatch.velocity`, when the GDK gives any), over
  our read times (nav2/3's estimator: `map_read`), and a 1 s least-squares fit (`map_fit`);
- the odometry (TF odom: the vendor's wheel / chassis odometry, `g2base.Base.pose`): a 1 s fit (`odom`);
- the LiDAR: the scene before and after the drive matched by ICP (`icp_shift`): the distance actually driven, from
  nothing the vendor computes.

**What each explanation predicts** (reproduced on the fake vendor by `main()`):
- *the reading*: a SLAM output that isn't in step with our poll (a pose of up to ~0.1 s ago, read as now) and a short
  window (0.3 s) inflate `map_read` (and its max over a drive more so); `map` by stamps, `map_fit`, `odom` and the
  scan distance stay at the command;
- *the base*: the vendor drives `gain` x the twist: every witness reads the same higher speed, and the LiDAR distance
  over the drive's time agrees. Then real_nav.TWIST_GAIN (the measured gain) divides the command so the 0.3 ceiling holds;
- *the odometry scale*: odometry alone reads off (a wheel radius); the map and the LiDAR agree with each other.

Runbook row S1 (`nav_robot.py speed`) drives 0.3 m/s for 2 m and prints the three side by side with the verdict.

**12-17 (robot S1 read "0.85 x, set TWIST_GAIN=0.85", top 0.53 m/s).** Two faults of ours, not the base's: the ratio was
the drive's median / the ceiling (the drive ramps and slows, so a tracking base reads under 1), and TWIST_GAIN divides
the twist, so 0.85 would have raised the speed; and the map pose came back without a stamp, repeated on consecutive
reads then jumped, so `map` = `map_read` and both peaked ~2x. Now: the verdict compares with the speed commanded at
each poll in steady cruise (PoseWatch logs it), the advice follows TWIST_GAIN's direction, repeated poses are one
sample (real_nav.PoseTrack), and every poll's raw sample goes to summary.json. The fake reproduces the robot's shape
(`CASES["robot_1217"]`: outputs held 0.15 s, no stamps, late reads).
"""

from __future__ import annotations

import json
import math
import threading
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

ICP_ITERS = 30  # iterations (a 2 m drive in a room converges in < 15)
ICP_MAX_PAIR = 0.30  # m: point pairs farther apart than this are not the same surface
ICP_MIN_PAIRS = 50  # pairs needed for a trusted match
ICP_BAND = (0.05, 1.80)  # m over the floor: everything the scene offers (walls, furniture), not only what blocks
ICP_RANGE = 8.0  # m: points nearer than this (the Mid-360's density falls off; the room's walls are within)
ICP_CELL = 0.05  # m: points thinned to one per cell (a sweep is ~20k points: ICP on ~2k)
AGREE_M = 0.03  # m: two witnesses of a 2 m drive agree within this (map 3 mm scatter, odometry mm, ICP ~1-2 cm)
GAIN_TOL = 0.05  # a measured / commanded ratio within 5 % of 1 is the command (the fake's and the vendor's ramps)
STEADY_PEAK_OK = 1.2  # x the ceiling: the 1 s fits' peaks on a tracking base (the fake with the robot's shape: <= 1.15)


def thin(xy: np.ndarray, cell: float = ICP_CELL) -> np.ndarray:
    if not len(xy):
        return xy
    _, idx = np.unique(np.floor(xy / cell).astype(np.int64), axis=0, return_index=True)
    return xy[np.sort(idx)]


def icp_shift(before: np.ndarray, after: np.ndarray, guess: Tuple[float, float, float] = (0.0, 0.0, 0.0),
              iters: int = ICP_ITERS, max_pair: float = ICP_MAX_PAIR) -> Optional[Tuple[float, float, float, int]]:
    """The base's motion (dx, dy, dyaw in the `before` base frame) between two scans of a still scene, each (N, 2)
    base-frame xy: `after` mapped by the motion lands on `before`. None: too few pairs. `guess`: the odometry's.
    Returns (dx, dy, dyaw, pairs)."""
    from scipy.spatial import cKDTree

    a, b = thin(np.asarray(before, float)[:, :2]), thin(np.asarray(after, float)[:, :2])
    if len(a) < ICP_MIN_PAIRS or len(b) < ICP_MIN_PAIRS:
        return None
    tree = cKDTree(a)
    x, y, th = guess
    n = 0
    for _ in range(iters):
        c, s = math.cos(th), math.sin(th)
        bb = np.c_[x + c * b[:, 0] - s * b[:, 1], y + s * b[:, 0] + c * b[:, 1]]
        d, j = tree.query(bb, distance_upper_bound=max_pair)
        ok = np.isfinite(d)
        n = int(ok.sum())
        if n < ICP_MIN_PAIRS:
            return None
        p, q = bb[ok], a[j[ok]]
        pm, qm = p.mean(axis=0), q.mean(axis=0)
        H = (p - pm).T @ (q - qm)
        dth = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
        cd, sd = math.cos(dth), math.sin(dth)
        R = np.array([[cd, -sd], [sd, cd]])
        t = qm - R @ pm
        # compose the increment onto (x, y, th)
        x, y = R @ np.array([x, y]) + t
        th += dth
        if abs(dth) < 1e-6 and float(np.hypot(*t)) < 1e-5:
            break
    return float(x), float(y), float(th), n


def scene_xy(scans: Sequence, profile, base_z: float, tether: bool = False) -> np.ndarray:
    """Every LiDAR point of the scene in ICP_BAND within ICP_RANGE, base-frame xy (the robot's own box removed)."""
    from roplay.perception.lidar import blocks_base, scan_to_base
    from roplay.runtime.navigation.watch import drop_tether

    got = []
    for sc in scans or []:
        if not len(sc.points):
            continue
        b = scan_to_base(sc, profile)
        if tether:
            b = drop_tether(b, base_z)
        got.append(b[blocks_base(b, base_z, ICP_BAND, ICP_RANGE), :2])
    return np.vstack(got) if got else np.zeros((0, 2))


def _peaks_note(peak: Dict[str, float]) -> str:
    """The read-time estimator's peaks beside the steady ones' (1 s fits)."""
    hi = peak.get("map_read")
    steady = max((peak[k] for k in ("odom", "map_fit") if k in peak), default=None)
    if hi is None or hi - 1.0 <= GAIN_TOL:
        return "every estimate agrees"
    if steady is None or steady <= STEADY_PEAK_OK:
        tail = f" (the steady 1 s fits peak at {steady:.2f} x)" if steady is not None else ""
        return f"the read-time estimator (nav2/3) peaks at {hi:.2f} x: its jitter, not the base{tail}"
    return (f"the read-time estimator peaks at {hi:.2f} x and the steady 1 s fits at {steady:.2f} x: more than read "
            "jitter explains (stale reads of a source with no stamp?) -- check the raw samples in summary.json")


def verdict(commanded: float, speeds: Dict[str, Dict[str, float]], dist: Dict[str, Optional[float]],
            gain: float = 1.0, overspeed: bool = False) -> Dict:
    """What the witnesses say. `commanded`: the ceiling the drive ran at; `speeds`: PoseWatch.end_drive's (with
    `cruise_ratio`: measured / the speed commanded at that poll, over the steady-cruise polls only); `gain`: the
    real_nav.TWIST_GAIN the drive ran with (the vendor got the command / gain); `overspeed`: the drive was stopped by
    real_nav's overspeed guard (real_nav.overspeed_stop: the 1 s fit over 1.25 x the ceiling).

    12-17 fix: the ratio is measured / the speed **commanded at that moment** in steady cruise -- drive_path ramps,
    slows for the goal and for heading, so a median over the whole drive / the ceiling read 0.85 on a base that tracks
    -- and the advice's direction follows TWIST_GAIN's (the twist sent is divided by it: a gain under 1 sends MORE).
    Without cruise ratios (an old log) the medians / the ceiling stand in: a lower bound, no gain advice from them
    unless they are over 1. `peak`: max / the ceiling (what the ceiling is about)."""
    cruise = {k: v["cruise_ratio"] for k, v in speeds.items() if v.get("cruise_ratio")}
    basis = "steady cruise vs the command" if cruise else "median over the drive vs the ceiling (no command log)"
    ratio = {k: round(float(x), 3) for k, x in cruise.items()} if cruise else \
        {k: round(v["median"] / commanded, 3) for k, v in speeds.items() if v.get("median")}
    peak = {k: round(v["max"] / commanded, 3) for k, v in speeds.items() if v.get("max")}
    dd = {k: v for k, v in dist.items() if v is not None}
    spread = (max(dd.values()) - min(dd.values())) if len(dd) >= 2 else None
    truth = [ratio[k] for k in ("odom", "map_fit", "map") if k in ratio]
    meant = float(np.median(truth)) if truth else None  # the base's speed / the speed we meant
    base_gain = round(meant * gain, 3) if meant is not None else None  # / the twist the vendor got
    advice = None
    steady_peak = [peak[k] for k in ("odom", "map_fit") if k in peak]
    if overspeed and steady_peak:  # stopped before a steady cruise: the steady estimates' peaks (a lower bound: they lag)
        meant = float(np.median(steady_peak))
        base_gain = round(meant * gain, 3)
        advice = base_gain
        why = (f"the base overshoots: our overspeed guard stopped the drive at {meant:.2f} x the ceiling (odometry / map "
               f"fit peaks): set ROPLAY_NAV_TWIST_GAIN={base_gain:.2f} (at least: the 1 s fits lag; real_nav.TWIST_GAIN "
               "divides the twist sent) and run S1 again")
    elif meant is None:
        why = "no speed estimate while moving"
    elif not cruise and meant < 1.0 + GAIN_TOL:
        why = (f"no steady-cruise samples (no command log): the medians are {meant:.2f} x the ceiling, a lower bound "
               "(the drive ramps and slows); no evidence the base exceeds the ceiling, none on its gain; "
               + _peaks_note(peak))
    elif abs(meant - 1.0) <= GAIN_TOL:
        why = ("the base drives the command" + (f" (with TWIST_GAIN {gain:.2f}: the base's own gain {base_gain:.2f})"
                                                if abs(gain - 1.0) > 1e-9 else "") + "; " + _peaks_note(peak))
    elif meant > 1.0:
        advice = base_gain
        why = (f"the base drives {meant:.2f} x the command, over the ceiling (odometry and the map pose agree): set "
               f"ROPLAY_NAV_TWIST_GAIN={base_gain:.2f} (real_nav.TWIST_GAIN divides the twist sent) so the ceiling "
               "holds")
    else:
        advice = base_gain
        why = (f"the base drives {meant:.2f} x the command: slower, under the ceiling -- nothing to fix for safety. "
               f"ROPLAY_NAV_TWIST_GAIN={base_gain:.2f} would RAISE the real speed up to the command (it divides the "
               "twist sent); only once the distances agree")
    if spread is not None and spread > AGREE_M:
        why += f"; the distances disagree by {spread * 100:.1f} cm ({dd}): the odometry's scale or the map is off"
    return {"ratio": ratio, "basis": basis, "peak": peak, "base_gain": base_gain, "vs_command": meant,
            "set_twist_gain": advice, "dist_m": dd, "dist_spread_m": spread, "why": why}


# --- the fake vendor's reproduction -------------------------------------------------------------------------------------
def fake_drive(twist_gain: float = 1.0, odom_scale: float = 1.0, jitter_s: float = 0.0, speed: float = 0.3,
               dist: float = 2.0, cmd_gain: Optional[float] = None, seed: int = 0, pose_hold_s: float = 0.0,
               pose_stamps: bool = True, odom_hold_s: float = 0.0, read_lag_s: float = 0.0) -> Dict:
    """One straight `dist` m drive at `speed` on the fake (velocity mode, real_nav.drive_path) with the injections, the
    three witnesses and the verdict. `cmd_gain`: real_nav.TWIST_GAIN for this drive (None: as configured). The rest:
    fake_vendor's speed-truth injections (`pose_hold_s` ... the robot's shape, 12-17)."""
    from roplay.runtime.navigation import real_nav
    from roplay.runtime.navigation.base_limits import Limits
    from roplay.runtime.navigation.fake_vendor import FakeWorld, fake_driver

    w = FakeWorld(speedup=10.0, seed=seed).start()
    w.twist_gain, w.odom_scale, w.pose_jitter_s = twist_gain, odom_scale, jitter_s
    w.pose_hold_s, w.pose_stamps, w.odom_hold_s, w.read_lag_s = pose_hold_s, pose_stamps, odom_hold_s, read_lag_s
    keep = real_nav.TWIST_GAIN
    if cmd_gain is not None:
        real_nav.TWIST_GAIN = cmd_gain
    d, _, _ = fake_driver(w, lim=Limits(vx=speed))
    try:
        d.poses.poll()
        w.wait(threading.Event(), 1.2)
        p0, o0, t0 = d.poses.pose(), d.base.pose(), w.true
        a = scene_xy(d.guard.scans(), d.guard.watch.profile, d.guard.watch.base_z)
        r = d.drive_path([p0[:2], (p0[0] + dist * math.cos(p0[2]), p0[1] + dist * math.sin(p0[2]))], threading.Event())
        w.wait(threading.Event(), 1.2)
        p1, o1, t1 = d.poses.pose(), d.base.pose(), w.true
        b = scene_xy(d.guard.scans(), d.guard.watch.profile, d.guard.watch.base_z)
        icp = icp_shift(a, b, guess=_rel(o0, o1))
        dists = {"map": math.dist(p0[:2], p1[:2]), "odom": math.dist(o0[:2], o1[:2]),
                 "lidar_icp": None if icp is None else math.hypot(icp[0], icp[1])}
        out = verdict(speed, r.speeds, dists, gain=real_nav.TWIST_GAIN, overspeed=real_nav.overspeed_stop(r))
        out.update(status=r.status, drive_why=r.why, truth_m=round(math.dist(t0[:2], t1[:2]), 3), speeds=r.speeds,
                   top_measured=round(r.max_speed, 3), samples=r.samples)
        return out
    finally:
        real_nav.TWIST_GAIN = keep
        d.close()
        w.close()


def _rel(a, b) -> Tuple[float, float, float]:
    c, s = math.cos(a[2]), math.sin(a[2])
    dx, dy = b[0] - a[0], b[1] - a[1]
    return c * dx + s * dy, -s * dx + c * dy, b[2] - a[2]


CASES = {  # name: fake_drive kwargs (the explanations above)
    "plain": {},
    "slam_out_of_step": {"jitter_s": 0.1},
    "base_overshoots": {"twist_gain": 1.2},
    "base_overshoots_scaled": {"twist_gain": 1.2, "cmd_gain": 1.2},
    "odometry_scale": {"odom_scale": 1.05},
    # 12-17's robot shape: no stamps, the map pose held ~0.15 s and the odometry ~0.1 s between outputs, reads late
    "robot_1217": {"pose_hold_s": 0.15, "pose_stamps": False, "odom_hold_s": 0.1, "read_lag_s": 0.03},
    "base_slow": {"twist_gain": 0.85, "pose_hold_s": 0.15, "pose_stamps": False, "odom_hold_s": 0.1},
    "base_045": {"twist_gain": 1.5, "pose_hold_s": 0.15, "pose_stamps": False, "odom_hold_s": 0.1},
}


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    res = {}
    for name in a.cases.split(","):
        res[name] = fake_drive(**CASES[name])
        print(name, json.dumps({k: res[name][k] for k in ("ratio", "peak", "dist_m", "why")}, default=str), flush=True)
        res[name].pop("samples", None) if not a.out else None
    if a.out:
        from pathlib import Path

        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
