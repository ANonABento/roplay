"""The glide's timing along its waypoint path (pp-robotpath2, 12-22): Rally.glide's samples.

Rally.glide plays a route (piecewise-straight legs in joint space, each leg checked against the table, the net and the
robot's body: routine.Rally.route / route_home) as one min-jerk sweep of the path's length. The legs are followed
exactly, but the sweep keeps its speed through each waypoint corner, so the joints' velocities turn there in one 10 ms
tick: the 12-22 twin measured 50-190 rad/s^2 of commanded acceleration in the glides to ready (pp-robotpath, against
the vendor servo's ~22 and the play stages' 30 rad/s^2 clip).

`accel_samples` times the same path with bounded acceleration: the samples stay on the checked legs (no corner is
cut: the gate's verdicts still describe what is commanded), every joint's speed stays under the glide's speed, and
- along a leg the path speed changes by at most `acc` (so every joint's acceleration is <= acc: a leg's direction
  has max-norm 1);
- at a corner the path slows to the speed at which the turn's velocity change fits in CORNER_SHARE of one tick's
  (CORNER_SHARE x acc x dt / the largest joint's direction change): a straight-through waypoint keeps full speed, a
  reversal (the wiggle) stops. A corner tick also carries the ramp into or out of it: <= ~1.65 x acc there.

`minjerk_samples` is the old timing (ROPLAY_GLIDE_PROFILE=minjerk)."""

from __future__ import annotations

import math
import os
from typing import Dict, List, Sequence

import numpy as np

PROFILE = os.environ.get("ROPLAY_GLIDE_PROFILE", "smooth")  # "smooth" / "accel" (12-22) or "minjerk" (before)
ACC_RAD_S2 = float(os.environ.get("ROPLAY_GLIDE_ACC", "8.0"))  # the glide's acceleration bound, per joint
CORNER_SHARE = 0.5  # of acc * dt for a corner's velocity turn (the tick that straddles a corner mixes the two legs)
MIN_DUR_S = 0.3  # the min-jerk sweep's floor (kept for it)


def minjerk_samples(nodes: List[Dict[str, float]], names: Sequence[str], vel: float, rate: float) -> List[Dict[str, float]]:
    """The 12-06 timing: one min-jerk sweep of the path's (max-norm) length, peak joint speed <= vel."""
    seg = [max(abs(b[n] - a[n]) for n in names) for a, b in zip(nodes, nodes[1:])]
    total = sum(seg)
    dur = max(MIN_DUR_S, 1.875 * total / (vel * 0.95))  # min-jerk peaks at 1.875x the mean speed
    steps = max(1, math.ceil(dur * rate))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    samples = []
    for k in range(1, steps + 1):
        u = k / steps
        d = total * u * u * u * (10 - 15 * u + 6 * u * u)
        i = min(int(np.searchsorted(cum, d, side="right")) - 1, len(seg) - 1)
        a = 0.0 if seg[i] < 1e-9 else (d - cum[i]) / seg[i]
        q0, q1 = nodes[i], nodes[i + 1]
        samples.append({j: q0[j] + a * (q1[j] - q0[j]) for j in names})
    return samples


def node_speeds(Q: np.ndarray, vmax: float, acc: float, dt: float, ends: float = 0.0) -> np.ndarray:
    """Path speed (max-norm rad/s) allowed at each node of the polyline Q (n x joints; no zero-length legs): 0 at both
    ends (`ends`: another speed there), each corner's turn limit, then the forward / backward passes (v^2 <= v0^2 + 2 acc L along each leg)."""
    d = np.diff(Q, axis=0)
    L = np.abs(d).max(axis=1)
    U = d / L[:, None]
    v = np.full(len(Q), vmax)
    v[0] = v[-1] = min(ends, vmax)
    for k in range(1, len(Q) - 1):
        turn = float(np.abs(U[k] - U[k - 1]).max())
        if turn > 1e-9:
            v[k] = min(vmax, CORNER_SHARE * acc * dt / turn)
    for k in range(len(L)):
        v[k + 1] = min(v[k + 1], math.sqrt(v[k] ** 2 + 2 * acc * L[k]))
    for k in range(len(L) - 1, -1, -1):
        v[k] = min(v[k], math.sqrt(v[k + 1] ** 2 + 2 * acc * L[k]))
    return v


def _minjerk_speed(s: np.ndarray, total: float, vmax: float, acc: float) -> np.ndarray:
    """The whole path's min-jerk sweep's speed at path positions s: its duration the old one's, stretched until its
    peak acceleration (5.77 total / T^2) is <= acc. Smooth start and end (no acceleration step at either)."""
    T = max(MIN_DUR_S, 1.875 * total / vmax, math.sqrt(5.7735 * total / acc))
    u = np.linspace(0.0, 1.0, 4001)
    s_u = total * u ** 3 * (10 - 15 * u + 6 * u * u)
    v_u = total / T * 30 * u * u * (1 - u) ** 2
    return np.interp(s, s_u, v_u)


def accel_s(Q: np.ndarray, vmax: float, acc: float, rate: float, smooth: bool = False) -> np.ndarray:
    """The path position s (cumulative max-norm length) at each tick 1..N of the acceleration-bounded timing; the last
    is the path's end. smooth: under the min-jerk sweep's speed too (`_minjerk_speed`), which then sets the ends."""
    dt = 1.0 / rate
    L = np.abs(np.diff(Q, axis=0)).max(axis=1)
    vn = node_speeds(Q, vmax, acc, dt, ends=vmax if smooth else 0.0)
    cum = np.concatenate([[0.0], np.cumsum(L)])
    total = float(cum[-1])
    # the speed along s (each leg: min of the cruise, the ramp up from its start node and down to its end node), then
    # t(s) by the integral of ds / v on a fine grid (midpoints: finite at the ends, where v -> 0 as sqrt)
    n = int(min(200000, max(400, math.ceil(total / 2e-4))))
    s = np.linspace(0.0, total, n + 1)
    mid = 0.5 * (s[:-1] + s[1:])
    k = np.clip(np.searchsorted(cum, mid, side="right") - 1, 0, len(L) - 1)
    off = mid - cum[k]
    v = np.minimum(vmax, np.minimum(np.sqrt(vn[k] ** 2 + 2 * acc * off), np.sqrt(vn[k + 1] ** 2 + 2 * acc * (L[k] - off))))
    if smooth:
        v = np.minimum(v, _minjerk_speed(mid, total, vmax, acc))
    t = np.concatenate([[0.0], np.cumsum(np.diff(s) / np.maximum(v, 1e-9))])
    steps = max(1, math.ceil(t[-1] * rate - 1e-9))
    out = np.interp(np.arange(1, steps + 1) * dt, t, s)
    out[-1] = total
    return out


def accel_samples(nodes: List[Dict[str, float]], names: Sequence[str], vel: float, rate: float,
                  acc: float = None, smooth: bool = False) -> List[Dict[str, float]]:
    """The glide's samples (module doc): on the legs, joint speed <= 0.95 vel, joint acceleration bounded by acc;
    smooth: also under the min-jerk sweep (smooth start and arrival)."""
    acc = ACC_RAD_S2 if acc is None else float(acc)
    Q = np.array([[nd[j] for j in names] for nd in nodes], float)
    keep = [0] + [i for i in range(1, len(Q)) if np.abs(Q[i] - Q[i - 1]).max() > 1e-9]  # (repeated waypoints)
    Q = Q[keep]
    if len(Q) < 2:
        return []
    L = np.abs(np.diff(Q, axis=0)).max(axis=1)
    cum = np.concatenate([[0.0], np.cumsum(L)])
    out = []
    for sv in accel_s(Q, vel * 0.95, acc, rate, smooth):
        i = min(int(np.searchsorted(cum, sv, side="right")) - 1, len(L) - 1)
        a = (sv - cum[i]) / L[i]
        q = Q[i] + a * (Q[i + 1] - Q[i])
        out.append({j: float(x) for j, x in zip(names, q)})
    return out


def samples(nodes: List[Dict[str, float]], names: Sequence[str], vel: float, rate: float) -> List[Dict[str, float]]:
    """Rally.glide's samples by the PROFILE switch."""
    if PROFILE == "minjerk":
        return minjerk_samples(nodes, names, vel, rate)
    return accel_samples(nodes, names, vel, rate, smooth=PROFILE != "accel")
