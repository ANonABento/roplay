"""The twin's person: hits a ball from their end that bounces once on the robot's half and passes
through a target point (the called zone), with aim error -- or misses on purpose (net / long).

Shots are planned with the ballistic model (roplay.rally.ballistics); the MuJoCo scene then flies
them with its own contacts, so the model's error is part of the aim error, as for a real player.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from roplay.rally import ballistics as bl

PLAN_DT = 0.004


@dataclass
class Shot:
    start: np.ndarray
    vel: np.ndarray
    kind: str  # "aimed" / "net" / "long" / a shot type (SHOT_TYPES)
    target: Optional[np.ndarray] = None
    spin: Optional[np.ndarray] = None  # rad/s, table frame (the scene's Magnus + table friction act on it)


# The twin person's repertoire (spec v3 sec. 8): (speed m/s, spin kind, |spin| rad/s, extra y spread m).
# Spin: top dips + kicks on, back floats + checks, side curves. 10-30 rev/s is a casual rally.
SHOT_TYPES = {
    "gentle": ((5.0, 6.5), None, (0, 0), 0.0),
    "topspin_drive": ((5.5, 6.5), "top", (90, 180), 0.0),
    "backspin_push": ((4.5, 6.0), "back", (60, 140), 0.0),
    "sidespin": ((5.0, 6.5), "side", (60, 140), 0.0),
    "wide_corner": ((5.0, 6.5), None, (0, 0), 0.25),
    "fast_drive": ((7.0, 9.0), "top", (60, 120), 0.0),  # the cap study's fast drive (rally doc sec. 4.2)
}
MIXED = {"gentle": 0.3, "topspin_drive": 0.25, "backspin_push": 0.2, "sidespin": 0.15, "wide_corner": 0.1}
# the person attacks the robot's called zone ("block the drive", rally doc sec. 6, stage R2)
ATTACK = {"topspin_drive": 0.6, "fast_drive": 0.4}


def _spin_vec(kind, mag, direction, rng) -> Optional[np.ndarray]:
    if kind == "local":  # mag = (topspin, sidespin about z, along the flight) rad/s for this direction
        h = np.array([direction[0], direction[1], 0.0])
        h /= np.linalg.norm(h)
        top, side, axial = mag
        return top * np.cross([0.0, 0.0, 1.0], h) + side * np.array([0.0, 0.0, 1.0]) + axial * h
    if kind is None or np.all(np.asarray(mag) == 0):
        return None
    if kind == "side":
        return np.array([0.0, 0.0, mag * rng.choice([-1.0, 1.0])])
    h = np.array([direction[0], direction[1], 0.0])
    h /= np.linalg.norm(h)
    top = np.cross([0.0, 0.0, 1.0], h)  # topspin axis for a ball flying along h
    return mag * top if kind == "top" else -mag * top


def _cross_bp(start, V, x_plane: float, spin, prm, dt: float = PLAN_DT, t_end: float = 1.6):
    """_cross with roplay.rally.ball_physics (spin-aware flight and bounce): a person who knows the
    published-physics table (their spin's kick included)."""
    from roplay.rally import ball_physics as bp

    n = len(V)
    P = np.repeat(np.asarray(start, float)[None], n, 0)
    V = np.array(V, float)
    W = np.repeat((np.zeros(3) if spin is None else np.asarray(spin, float))[None], n, 0)
    bounces = np.zeros(n, int)
    bad = np.zeros(n, bool)
    hit = np.full((n, 3), np.nan)
    done = np.zeros(n, bool)
    for _ in range(int(t_end / dt)):
        Pn, V, W, down = bp.step(P, V, W, dt, prm)
        live = ~done
        bad |= live & (P[:, 0] > 0) & (Pn[:, 0] <= 0) & (Pn[:, 2] < bl.NET_H + bl.BALL_R)
        bad |= live & down & (Pn[:, 0] > 0)
        bounces += live & down
        cross = live & (P[:, 0] > x_plane) & (Pn[:, 0] <= x_plane)
        hit[cross] = Pn[cross]
        done |= cross | (Pn[:, 2] < -0.3)
        P = Pn
        if done.all():
            break
    return hit, ~bad & (bounces == 1) & ~np.isnan(hit[:, 0])


def _cross(start, V, x_plane: float, dt: float = PLAN_DT, t_end: float = 1.6, spin=None, prm=None):
    if prm is not None:
        return _cross_bp(start, V, x_plane, spin, prm, dt, t_end)
    """Batched flights from `start` with velocities V (n, 3): the position where each first reaches
    x_plane, and whether it got there cleanly (over the net, exactly one bounce, on the robot's half).
    spin: the person's own model of their spin's Magnus pull (the bounce's kick isn't in it)."""
    from roplay.sim.ping_pong_scene import K_MAGNUS
    n = len(V)
    P = np.repeat(np.asarray(start, float)[None], n, 0)
    V = np.array(V, float)
    bounces = np.zeros(n, int)
    bad = np.zeros(n, bool)
    hit = np.full((n, 3), np.nan)
    done = np.zeros(n, bool)
    for _ in range(int(t_end / dt)):
        sp = np.linalg.norm(V, axis=1, keepdims=True)
        A = np.array([0, 0, -bl.G]) - bl.DRAG_K * sp * V
        if spin is not None:
            A = A + K_MAGNUS * np.cross(spin, V)
        V = V + A * dt
        Pn = P + V * dt
        live = ~done
        net = live & (P[:, 0] > 0) & (Pn[:, 0] <= 0) & (Pn[:, 2] < bl.NET_H + bl.BALL_R)
        bad |= net
        down = live & (Pn[:, 2] < bl.BALL_R) & (V[:, 2] < 0) & (np.abs(Pn[:, 0]) <= bl.TABLE_X) & (np.abs(Pn[:, 1]) <= bl.TABLE_Y)
        bad |= down & (Pn[:, 0] > 0)  # bounced on the person's own half
        bounces += down
        Pn[down, 2] = bl.BALL_R
        V[down] = V[down] * np.array([bl.KXY, bl.KXY, -bl.KZ])
        cross = live & (P[:, 0] > x_plane) & (Pn[:, 0] <= x_plane)
        hit[cross] = Pn[cross]
        done |= cross | (Pn[:, 2] < -0.3)
        P = Pn
        if done.all():
            break
    ok = ~bad & (bounces == 1) & ~np.isnan(hit[:, 0])
    return hit, ok


START_JITTER_M = 0.02  # m: `aim`'s tries from a given start (the person's bat is not exactly there each time)


def aim(target, rng, speed_range=(5.0, 6.5), tries: int = 8, spin_kind=None, spin_mag: float = 0.0,
        kind: str = "aimed", prm=None, start=None) -> Optional[Shot]:
    """A shot from the far end whose path, after one bounce on the robot's half, passes `target`
    (within 1.5 cm in the model; prm: aim with roplay.rally.ball_physics instead). spin_kind "local":
    spin_mag is (topspin, sidespin, axial) rad/s relative to the shot's direction (e.g. a measured
    human shot's spin, `shot_data.local_spin`). Speeds: a ball that still rises ~0.3 m over the robot's end
    line after its bounce leaves the person's paddle at ~5-6.5 m/s."""
    target = np.asarray(target, float)
    sp = np.linspace(*speed_range, 7)
    el = np.radians(np.linspace(-20, 40, 61))
    given = None if start is None else np.asarray(start, float)
    for _ in range(tries):
        # 12-14: `start` (the twin person hitting the robot's return where it is: twin.person_from_landing) jittered
        # per try; else (default, unchanged) a random spot behind the far end line
        start = np.array([rng.uniform(1.45, 1.75), rng.uniform(-0.4, 0.4), rng.uniform(0.15, 0.35)]) if given is None \
            else given + rng.normal(0.0, START_JITTER_M, 3)
        d = target[:2] - start[:2]
        yaw0 = math.atan2(d[1], d[0])
        w = _spin_vec(spin_kind, spin_mag, d, rng)
        best = None
        curve = spin_kind == "side" or (spin_kind == "local" and abs(spin_mag[1]) > 40)
        yaws = [0.0, -1.0, 1.0, -2.0, 2.0] if not curve else list(range(-14, 15, 2))  # a curve: aim off
        for dyaw in np.radians(yaws):
            S, E = np.meshgrid(sp, el)
            S, E = S.ravel(), E.ravel()
            yaw = yaw0 + dyaw
            V = np.column_stack([S * np.cos(E) * math.cos(yaw), S * np.cos(E) * math.sin(yaw), S * np.sin(E)])
            hit, ok = _cross(start, V, target[0], spin=w, prm=prm)
            if not ok.any():
                continue
            err = np.where(ok, np.linalg.norm(hit[:, 1:] - target[1:], axis=1), np.inf)
            i = int(np.argmin(err))
            if best is None or err[i] < best[0]:
                best = (err[i], V[i])
        if best is None:
            continue
        # refine: a finer speed / elevation grid around the best
        s0, v0 = np.linalg.norm(best[1]), best[1]
        e0, y0 = math.asin(v0[2] / s0), math.atan2(v0[1], v0[0])
        S, E, Y = np.meshgrid(s0 + np.linspace(-0.12, 0.12, 9), e0 + np.radians(np.linspace(-1, 1, 9)),
                              y0 + np.radians(np.linspace(-0.6, 0.6, 7)))
        S, E, Y = S.ravel(), E.ravel(), Y.ravel()
        V = np.column_stack([S * np.cos(E) * np.cos(Y), S * np.cos(E) * np.sin(Y), S * np.sin(E)])
        hit, ok = _cross(start, V, target[0], spin=w, prm=prm)
        err = np.where(ok, np.linalg.norm(hit[:, 1:] - target[1:], axis=1), np.inf)
        i = int(np.argmin(err))
        if err[i] < 0.015:
            return Shot(start, V[i], kind, target, w)
    return None


def miss(kind: str, rng, tries: int = 200) -> Shot:
    """A shot the person messes up (checked in the model): "net" reaches the net below its top
    without bouncing first; "long" clears the robot's end of the table without touching it."""
    for _ in range(tries):
        start = np.array([rng.uniform(1.45, 1.75), rng.uniform(-0.3, 0.3), rng.uniform(0.15, 0.3)])
        s = rng.uniform(4.5, 6.5) if kind == "net" else rng.uniform(6.5, 8.5)
        el = math.radians(rng.uniform(-5, 25) if kind == "net" else rng.uniform(8, 30))
        yaw = math.pi + rng.uniform(-0.08, 0.08)
        v0 = s * np.array([math.cos(el) * math.cos(yaw), math.cos(el) * math.sin(yaw), math.sin(el)])
        ts, ps, vs, b = bl.fly(start, v0, 1.5, dt=PLAN_DT, max_bounces=1)
        if kind == "net":
            i = next((i for i in range(1, len(ps)) if ps[i - 1][0] > 0 >= ps[i][0]), None)
            if i is not None and (not b or b[0] > i) and 0.03 < ps[i][2] < bl.NET_H - 0.03:
                return Shot(start, v0, "net")
        elif not b and any(p[0] < -bl.TABLE_X and p[2] > 0.05 for p in ps):
            return Shot(start, v0, "long")
    raise RuntimeError(f"no {kind} shot")


class SimHuman:
    """Aims at the zone the robot called, with `aim_sigma` m of aim error (and the model's).
    mix: shot type -> probability (SHOT_TYPES; default all gentle, as before; MIXED for a harder
    person). A spun shot's bounce kick isn't in the person's model: it lands their aim off, as for
    a real player."""

    def __init__(self, rng, aim_sigma: float = 0.03, miss_rate: float = 0.0, mix: Optional[dict] = None, prm=None):
        """prm: a roplay.rally.ball_physics.BallParams to aim with (the published-physics scene)."""
        self.rng, self.aim_sigma, self.miss_rate, self.prm = rng, aim_sigma, miss_rate, prm
        self.mix = mix or {"gentle": 1.0}

    def shot_at(self, zone_target, start=None) -> Shot:
        """start: where the person's bat meets the ball (None: a random spot behind the far end, as before)."""
        if self.rng.uniform() < self.miss_rate:
            return miss(self.rng.choice(["net", "long"]), self.rng)
        names = list(self.mix)
        kind = names[int(self.rng.choice(len(names), p=np.array([self.mix[k] for k in names]) / sum(self.mix.values())))]
        speeds, spin_kind, mags, wide = SHOT_TYPES[kind]
        t = np.asarray(zone_target, float) + np.array([0.0, *self.rng.normal(0, self.aim_sigma, 2)])
        if wide:
            t[1] = np.clip(t[1] + wide * self.rng.choice([-1.0, 1.0]), -bl.TABLE_Y + 0.1, bl.TABLE_Y - 0.1)
        s = aim(t, self.rng, speeds, spin_kind=spin_kind, spin_mag=self.rng.uniform(*mags),
                kind="aimed" if kind == "gentle" else kind, prm=self.prm, start=start)
        if s is None and kind != "gentle":  # that shot can't reach there: play it gentle
            s = aim(t, self.rng, prm=self.prm, start=start)
        if s is None and start is not None:  # nothing reaches there from where they met it: from their usual spot
            s = aim(t, self.rng, prm=self.prm)
        if s is None:
            raise RuntimeError(f"no shot reaches {t}")
        return s
