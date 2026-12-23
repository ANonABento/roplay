"""A rally (rung 2): the robot returns the ball, hit after hit, until someone misses.

    from roplay.rally.rally_play import play_rally
    r = play_rally(rally, Limits(2.0, 12.0, 200.0))   # RallyReceipt (rally_hits = returns made)

Per incoming ball: track it (EKF), plan a swing (roplay.rally.swing) as soon as the prediction
allows, run it tick by tick through `Robot.servo()`, watch the return, glide back to ready.

Safety layers, all kept from rung 0 and extended for a moving arm:
- the gate clears every 10 ms of a swing, and a stop from its fastest point, before it starts;
- a person within reach, or a stop word, brings the arm to a **smooth stop** (each joint decelerates
  at the acceleration limit -- no velocity step at swing speed), then it holds;
- the robot's own checks (position rules, speed cap, motion gate) on every tick, as always. On the
  robot, RealG2 still caps the arm at the profile's 0.3 rad/s: a rally refuses to start unless the
  robot's cap covers the swing limits (`can_swing`), so nothing here raises a speed.
"""

from __future__ import annotations

import copy
import logging
import time
from typing import Dict, List, Optional

import numpy as np

from roplay.rally import ballistics as bl
from roplay.rally.ekf import BallEKF
from roplay.rally.feedforward import derivs
from roplay.rally.routine import Rally, no_zone
from roplay.rally.schemas import RallyPhase, RallyReceipt
from roplay.rally.swing import FAST_MARGIN, SWING_EDGE_M, Limits, Segment, SwingPlan, body_need, plan_swing
from roplay.robot.safety import SafetyViolation, position_violations
from roplay.robot.speed_cap import current_cap, current_link_limit, robot_link_step

log = logging.getLogger(__name__)

READY_ZONE = "middle"
PLAN_AFTER = 2  # frames of the ball before the first plan (then re-aimed every frame) ...
PLAN_LATENCY_S = 0.05  # the swing starts no sooner than this after the frame it was planned on: the
# planner's compute (swing library: ~20 ms median on the Mac). On the robot (rally.plan_wall_guard) a
# plan that took longer is dropped and the next frame replans; the twin's clock is simulated, so it
# charges this budget instead of its (machine-dependent) wall time
PLAN_VSIG = 0.8  # ... and the track's velocity sigma (m/s) under this: what 3 frames give at 30 Hz. A
# frame count alone plans on noise at a faster camera (3 frames at 120 Hz: 25 ms of track, ~2 m/s off)
SPEED_MIN_UPDATES = 4  # sightings since the track (re)started before its speed counts for the fast-ball rule ...
SPEED_AGREE = 3  # ... and the speed read is the lowest of its last this many settled estimates. 12-17 (pp9): the twin's
# gentle 5.5 m/s hand feeds were refused 3-5 in 20 as 'ball too fast' at 18-30 m/s -- the EKF's velocity sigma passes
# PLAN_VSIG right after a (re)start from two close frames (the reversal restart's sigma comes from the stereo noise
# alone), so one bad pair set the running peak; a real fast ball keeps its speed over several sightings


class SettledSpeed:
    """The ball's speed for the fast-ball rule, from settled EKF estimates only (SPEED_*): feed(ekf) each frame, then
    .peak (the running max of the settled speed; 0 until settled)."""

    def __init__(self):
        self.peak = 0.0
        self._recent: List[float] = []
        self._n = 0

    def feed(self, ekf) -> float:
        if ekf.n_updates < self._n:  # the track restarted (a new ball, a reversal): its old speeds say nothing
            self._recent = []
        self._n = ekf.n_updates
        if ekf.n_updates >= SPEED_MIN_UPDATES and ekf.vel_sigma() <= PLAN_VSIG:
            self._recent = (self._recent + [float(np.linalg.norm(ekf.x[3:]))])[-SPEED_AGREE:]
            if len(self._recent) >= SPEED_AGREE:
                self.peak = max(self.peak, float(np.median(self._recent)))
        return self.peak


LAG_S = 0.07  # command -> motion at swing speed: the twin's arm trails its commands by ~70 ms
# (measured: 7 ticks on joints 2 and 4). The robot's is unmeasured: a Robot-day item.


def make_predictor(rally: Rally):
    """The ball predictor: the 6-state EKF (default), or with `rally.predictor = "spin"` the spin-aware
    fit (roplay.rally.spin_fit) through `rally.ball_prm` (BallParams; published defaults if unset), whose
    spin the planner also uses for the paddle contact."""
    if getattr(rally, "predictor", "ekf") == "spin":
        from roplay.rally.ball_physics import BallParams
        from roplay.rally.spin_fit import SpinAwareEKF

        if getattr(rally, "ball_prm", None) is None:
            rally.ball_prm = BallParams()
        prior = getattr(rally, "spin_prior", None)  # (topspin, sidespin, sigma) rad/s when the game says
        kind = getattr(rally, "spin_prior_kind", "flat")  # spin_fit.prior_for: "flat" (default) / "dm" / ...
        if prior is not None:  # what's coming (the block game: an attack); else zero-mean, the default sigma
            return SpinAwareEKF(rally.ball_prm, spin_sigma=prior[2], spin_mean=prior[:2], prior=kind)
        return SpinAwareEKF(rally.ball_prm, prior=kind)
    return BallEKF()


def can_swing(rally: Rally, lim: Limits) -> Optional[str]:
    """None if the robot's own speed cap covers the swing (with a two-cap governor: the cap right
    now, so a rally only starts on the CLEAR cap); else why not."""
    cap = current_cap(rally.robot)
    gov = getattr(rally.robot, "speed_cap", None)
    if gov is not None and lim.vel > cap + 1e-9 and lim.vel <= gov.clear + 1e-9:
        return f"a return needs the arm at {lim.vel:.1f} rad/s and the cap is {cap:.2f} now: {gov.why}"
    if lim.vel > cap + 1e-9:
        return (f"a return needs the arm at {lim.vel:.1f} rad/s and this robot is capped at {cap:.1f} "
                f"(raising it is a robot test after demo 1)")
    return None


READY_FACE = np.array([np.cos(np.radians(25)), 0.0, np.sin(np.radians(25))])  # tilted up like most returns
READY_X = -bl.TABLE_X + 0.07  # (at the 0.46 m stand) blade just over the table's edge
READY_FWD, READY_UP = 0.424, 0.34  # ready: blade this far in front of the shoulder, this high over the
# table. Lower (0.24, a swing rising into the ball like a person's forehand) returned 37% vs 67%
# (12-02) from the same elbow-up family: more of the swing is spent getting up to the ball
READY_PICK = "seed"  # one solve from the zone pose (the elbow-up family it gives). "coverage": the shape
# reaching most of the window, lowest elbow among near-ties -- the elbow-low one, which returned 8% vs
# 67% (12-02). Not the mount (elbow-low contact poses exist at 18 / 24 window points with today's;
# tilting the paddle in the hand makes it worse): the low-elbow poses are different arm shapes (wrist
# flips), not one family a swing from one ready pose gets to in time. A precomputed swing library with
# one consistent low-elbow family is the way to a natural stroke
READY_SEEDS = 24  # starting guesses for the ready pose (IK keeps the elbow family of its seed)
COVER = [(f, u, dy) for f in (0.45, 0.55, 0.65) for u in (0.22, 0.32) for dy in (-0.3, 0.0, 0.3)]
COVER_FACE = np.array([np.cos(np.radians(20)), 0.0, np.sin(np.radians(20))])
_READY_CACHE: Dict[tuple, Dict[str, float]] = {}


def _coverage(rally: Rally, q: Dict[str, float]) -> int:
    """How many points of the contact window the arm reaches from q (IK seeded at q keeps q's family)."""
    sx, y0 = float(rally.gate.shoulder_table[0]), float(rally.zones[READY_ZONE][1])
    n = rally.table.dir_to_base(COVER_FACE)
    return sum(rally.kin.solve(rally.table.to_base([sx + f, y0 + dy, u]), n, q, iters=150, rounds=2)[0]
               for f, u, dy in COVER)


def ready_pose(rally: Rally) -> Optional[Dict[str, float]]:
    """The rally's waiting pose: blade in front of the shoulder, low (a swing rises into the ball),
    face to the person. The arm can hold it in several shapes (the IK keeps the elbow family of its
    starting guess) and each shape reaches a different part of the contact window: the shape that
    reaches the most wins, the lowest elbow among those that reach nearly as much (the repo's natural
    arm). Cached per stand. None with no ready pose cached and no middle zone to build one from (pp-robotpath3)."""
    if getattr(rally, "_q_rally_ready", None) is None and READY_ZONE not in rally.zones:
        return None
    if getattr(rally, "_q_rally_ready", None) is None and READY_PICK == "seed":
        z = rally.zones[READY_ZONE]
        p = np.array([float(rally.gate.shoulder_table[0]) + READY_FWD, z[1], READY_UP])
        ok, q, *_ = rally.kin.solve(rally.table.to_base(p), rally.table.dir_to_base(READY_FACE), rally.zone_q(READY_ZONE))
        rally._q_rally_ready = q if ok and rally.gate.pose(q).ok else rally.zone_q(READY_ZONE)
    if getattr(rally, "_q_rally_ready", None) is None:
        key = (tuple(np.round(rally.table.t, 3)), tuple(rally.names), round(float(rally.gate.shoulder_table[2]), 3))
        if key not in _READY_CACHE:
            z = rally.zones[READY_ZONE]
            p = np.array([float(rally.gate.shoulder_table[0]) + READY_FWD, z[1], READY_UP])
            rng = np.random.default_rng(0)
            seeds = [rally.zone_q(READY_ZONE)] + [{j: float(rng.uniform(*rally.kin.profile.safe_range(j)))
                                                   for j in rally.names} for _ in range(READY_SEEDS)]
            found = []
            for sd in seeds:
                ok, q, *_ = rally.kin.solve(rally.table.to_base(p), rally.table.dir_to_base(READY_FACE), sd, rounds=3)
                if ok and rally.gate.pose(q, FAST_MARGIN).ok and \
                        all(max(abs(q[j] - o[j]) for j in q) > 0.2 for o, *_ in found):
                    found.append((q, _coverage(rally, q), rally.kin.elbow_drop(q)))
            if found:
                top = max(c for _, c, _ in found)
                _READY_CACHE[key] = max((f for f in found if f[1] >= top - 1), key=lambda f: f[2])[0]
            else:
                _READY_CACHE[key] = rally.zone_q(READY_ZONE)
            rally.ready_choices = [(c, round(e, 2)) for _, c, e in found]
        rally._q_rally_ready = dict(_READY_CACHE[key])
    return rally._q_rally_ready


SHIFT_MAX, SHIFT_STEP = 0.30, 0.10  # m: how far the ready pose follows a read of the person's aim


def shifted_ready(rally: Rally, y: float) -> Optional[Dict[str, float]]:
    """The ready pose moved sideways toward y (table frame; rounded to SHIFT_STEP, at most SHIFT_MAX
    from the middle), solved from the ready pose and cleared by the gate; None if it can't be."""
    q0 = ready_pose(rally)
    mid = float(rally.zones[READY_ZONE][1])
    dy = float(np.clip(round((y - mid) / SHIFT_STEP) * SHIFT_STEP, -SHIFT_MAX, SHIFT_MAX))
    if abs(dy) < 1e-9:
        return q0
    cache = rally.__dict__.setdefault("_shifted", {})
    if dy not in cache:
        p = rally.table.to_table(rally.kin.fk(q0)[0]) + np.array([0.0, dy, 0.0])
        ok, q, *_ = rally.kin.solve(rally.table.to_base(p), rally.table.dir_to_base(READY_FACE), q0, rounds=3)
        cache[dy] = q if ok and rally.gate.pose(q, FAST_MARGIN).ok else None
    return cache[dy]


class _Stop(Exception):
    def __init__(self, reason: str, why: str):
        super().__init__(why)
        self.reason, self.why = reason, why


ACC_CLIP_RAD_S2 = None  # pp-robotpath (12-22; ROPLAY_RALLY_ACC_CLIP, roplay.rally.fast_mode): without a feedforward (the
# robot) the command's velocity changes at most this much per second per joint (Drive._acc_clip). None: off
BRAKE_SHARE = 0.5  # ... the approach back onto the path brakes at this share of it (the rest: the path's own changes)


class Drive:
    """Commands the arm along a desired path. With a feedforward (Rally.feedforward, e.g. the twin's
    TwinFeedforward) the command is shifted so the soft joint controller lands on the desired path;
    without one, the command leads the path by LAG_S. Keeps the desired state for plans and stops."""

    def __init__(self, rally: Rally):
        self.rally = rally
        self.ff = getattr(rally, "feedforward", None)
        prof = rally.kin.profile
        self.lo = {j: prof.safe_range(j)[0] for j in rally.names}
        self.hi = {j: prof.safe_range(j)[1] for j in rally.names}
        self.cap4 = {j: c for j, c in (prof.safety_rules.max_position or {}).items() if j in self.hi}
        self.des = rally._q_cmd()
        self.prev = dict(self.des)
        self.zero = {j: 0.0 for j in rally.names}

    def go(self, q: Dict[str, float], qd=None, qdd=None) -> None:
        cmd = self.ff(q, qd or self.zero, qdd or self.zero) if self.ff else q
        last = getattr(self, "last_cmd", None) or self.rally._q_cmd()
        if ACC_CLIP_RAD_S2 and not self.ff:
            cmd = self._acc_clip(last, cmd)
        # never command outside the safe range (the feedforward shift can lean past a limit), nor
        # faster than the robot's cap (the shift makes commands run ahead of the arm)
        cmd = {j: min(self.hi[j], self.cap4.get(j, self.hi[j]), max(self.lo[j], v)) for j, v in cmd.items()}
        step = 0.98 * current_cap(self.rally.robot) / self.rally.rate
        cmd = self._link_clip(last, {j: last[j] + max(-step, min(step, v - last[j])) for j, v in cmd.items()})
        if position_violations(self.rally.kin.profile, cmd):  # e.g. a coupled limit (|j6 + j7|) the
            # feedforward's lead crosses where the plan itself doesn't: command the plan, or hold
            plain = self._link_clip(last, {j: last[j] + max(-step, min(step, q[j] - last[j])) for j in cmd})
            cmd = plain if not position_violations(self.rally.kin.profile, plain) else dict(last)
            self.held = getattr(self, "held", 0) + 1
        self.prev_cmd, self.last_cmd = last, cmd
        self.rally._tick(cmd)
        self.prev, self.des = self.des, dict(q)

    def _acc_clip(self, last: Dict[str, float], want: Dict[str, float]) -> Dict[str, float]:
        """pp-robotpath (12-22, ACC_CLIP_RAD_S2): the command's per-tick velocity change bounded per joint. A path that
        steps (a re-plan / re-aim branching in the command's past, a plan's start) was sent as one tick's jump -- twin
        p99 77 rad/s^2, single ticks ~390, against the vendor servo's ~22. The clipped command chases the path with a
        brake-able approach (never faster toward it than it can stop at the clip: no overshoot past the path), and is
        the path itself whenever the step fits (then bit-identical). Applied before the safe-range, cap and link
        clips, which stay the last word. `acc_clipped` counts the ticks it changed."""
        raw_prev = getattr(self, "_raw_last", None)
        prev = getattr(self, "last_cmd", None)
        pc = getattr(self, "prev_cmd", None)
        self._raw_last = dict(want)
        if prev is None or pc is None or raw_prev is None:
            return want
        rate, dt = self.rally.rate, 1.0 / self.rally.rate
        dv = ACC_CLIP_RAD_S2 * dt
        out, clipped = {}, False
        for j, c in want.items():
            v0 = (last[j] - pc[j]) * rate
            v = (c - last[j]) * rate
            e = raw_prev[j] - last[j]  # how far the command trailed the path last tick
            if abs(e) <= 1e-9 and abs(v - v0) <= dv:  # on the path and the step fits: the path itself
                out[j] = c
                continue
            clipped = True
            vp = (c - raw_prev[j]) * rate  # the path's own velocity
            r = np.sign(e) * min(abs(e) * rate, np.sqrt(2.0 * ACC_CLIP_RAD_S2 * BRAKE_SHARE * abs(e)))
            v = min(v0 + dv, max(v0 - dv, vp + r))
            out[j] = c if abs(c - (last[j] + v * dt)) <= 1e-9 else last[j] + v * dt
        if clipped:
            self.acc_clipped = getattr(self, "acc_clipped", 0) + 1
        return out

    def _link_clip(self, last: Dict[str, float], cmd: Dict[str, float]) -> Dict[str, float]:
        """At NEAR's link-point speed (speed_caps.near_link_speed_m_s; with a governor only at NEAR): the step
        last -> cmd shortened (every joint by one factor: it keeps its direction) until no link point moves
        more than 0.98 of it in the tick. `link_clipped` counts the ticks it did."""
        lv = current_link_limit(self.rally.robot)
        if not lv:
            return cmd
        if getattr(self, "_link_step", None) is None:
            self._link_step = robot_link_step(self.rally.robot, self.rally.names)
        if self._link_step is None:
            return cmd
        names = self.rally.names
        a, b = np.array([last[j] for j in names]), np.array([cmd[j] for j in names])
        room = 0.98 * lv / self.rally.rate
        k = 1.0
        for _ in range(4):  # (link travel is close to linear in a step this small)
            d = self._link_step(a, a + k * (b - a))
            if d <= room:
                break
            k *= 0.999 * room / d
        if k < 1.0:
            self.link_clipped = getattr(self, "link_clipped", 0) + 1
        return {j: float(a[i] + k * (b[i] - a[i])) for i, j in enumerate(names)}

    def follow(self, fn, t: float) -> None:
        """One tick along a path q = fn(t); t = the time this tick's command takes effect. `t_path`: the path time
        this command was taken at (with no feedforward the command leads the path by LAG_S)."""
        if self.ff:
            self.t_path = t
            q, qd, qdd = derivs(lambda x: fn(x), t, self.rally.names)
            self.go(q, qd, qdd)
        else:
            self.t_path = t + LAG_S
            self.go(fn(t + LAG_S))

    def vel(self) -> Dict[str, float]:
        return {j: (self.des[j] - self.prev[j]) * self.rally.rate for j in self.rally.names}


def smooth_stop(rally: Rally, lim: Limits, drive: Drive) -> float:
    """Decelerate every arm joint at the acceleration limit from its current (desired) velocity to
    zero, then hold. Returns the time it took. With a two-cap governor on the robot: at its braking
    rate (the measured one), the rate its cap envelope falls at, so the stop rides under it."""
    q, v = dict(drive.des), drive.vel()
    dt = 1.0 / rally.rate
    lc, pc = getattr(drive, "last_cmd", None), getattr(drive, "prev_cmd", None)
    if not drive.ff and lc is not None and pc is not None:
        # brake from what the arm was last SENT, not the desired path: without a feedforward the command is the path,
        # but go()'s cap / link-speed clip can hold it back, and `des` runs on ahead (12-13 twin R1 arm sweeps at
        # NEAR: des 0.263 rad/s, sent 0.185). From `des` the stop's command chased that backlog at the clipped speed
        # for ~100 ms after the stop word (blade 56-64 mm past it, P_BRAKE 50 mm). Same deceleration, from the state
        # the arm is really following. (With a feedforward `des` is the path the shifted command leads by design.)
        q = dict(lc)
        v = {j: (lc[j] - pc[j]) * rally.rate for j in rally.names}
    t0 = rally.robot.now()
    gov = getattr(rally.robot, "speed_cap", None)
    acc = gov.decel if gov is not None else lim.acc
    while any(abs(x) > 1e-6 for x in v.values()):
        a = {}
        for j in rally.names:
            dv = acc * dt
            nv = 0.0 if abs(v[j]) <= dv else v[j] - dv * np.sign(v[j])
            a[j] = (nv - v[j]) / dt
            v[j] = nv
            q[j] += v[j] * dt
        drive.go(q, dict(v), a)
    drive.go(q)
    return rally.robot.now() - t0


def _start_refusal(rally: Rally, lim: Limits) -> Optional[RallyReceipt]:
    """play_rally's checks before anything moves: the cap, the person, and (pp-robotpath3) a middle zone at all."""
    why = can_swing(rally, lim)
    if why:
        return rally._receipt("aborted", "robot_refused", READY_ZONE, notes=why)
    p = rally._person()
    if not p.ok:
        return rally._receipt("aborted", "person_in_reach", READY_ZONE, notes=p.detail)
    if READY_ZONE not in rally.zones:  # the arm holds no blade point along the end line from here
        return rally._receipt("aborted", "out_of_reach", READY_ZONE, notes=no_zone(rally, READY_ZONE).detail)
    return None


def play_rally(rally: Rally, lim: Limits, max_hits: int = 20) -> RallyReceipt:
    refused = _start_refusal(rally, lim)
    if refused is not None:
        return refused
    rally.points += 1
    rally.called = READY_ZONE
    q_ready = ready_pose(rally)
    if q_ready is None:
        return rally._receipt("aborted", "out_of_reach", READY_ZONE, notes="no ready pose")
    legs, bad = rally.route(q_ready, READY_ZONE)
    if legs is None:
        return rally._receipt("aborted", bad.reason, READY_ZONE, notes=bad.detail)
    prev_reflex = getattr(rally.robot, "reflex", None)
    hits, peak, last_q = 0, 0.0, rally._q_cmd()
    drive = None
    try:
        rally._set(RallyPhase.SETTING)
        # pp-robotpath (12-22): the glide to ready (the robot's speed) keeps the robot's own stop-word hold (it was off
        # from here: a stop word in this glide waited for READY); the rally polls stop words itself from READY on, where
        # a stop at swing speed must be smooth
        rally.glide(legs)
        rally.robot.reflex = None
        drive = Drive(rally)
        back_to = None
        while True:
            rally._set(RallyPhase.READY)
            outcome, notes, last_q, pk = _one_ball(rally, lim, drive, hits == 0, back_to)
            peak = max(peak, pk)
            if outcome != "returned":
                rally._set(RallyPhase.POST)
                rally._hold_ticks(rally._q_cmd(), rally.cfg.post_contact_hold_s)
                if outcome == "aborted":  # stop word / person: smooth stop already done
                    return rally._receipt("aborted", notes[0], READY_ZONE, peak, notes=notes[1], hits=hits)
                return rally._receipt(outcome, "none", READY_ZONE, peak, notes=notes, hits=hits)
            hits += 1
            if hits >= max_hits:
                rally._set(RallyPhase.POST)
                return rally._receipt("returned", "none", READY_ZONE, peak, notes=f"{hits} returns: stopped there", hits=hits)
            # back to ready, gated, at the rally's speed (the next ball is on its way)
            back = rally.gate.path(drive.des, q_ready, extra=FAST_MARGIN)
            if not back.ok:
                return rally._receipt("aborted", back.reason, READY_ZONE, peak, notes=back.detail, hits=hits)
            back_to = q_ready  # the next ball's loop glides back while it already watches
    except _Stop as e:
        return rally._receipt("aborted", e.reason, READY_ZONE, peak, notes=e.why, hits=hits)
    except SafetyViolation as e:
        rally._set(RallyPhase.ABORTING)
        return rally._receipt("aborted", "robot_refused", READY_ZONE, peak, notes=str(e), hits=hits)
    except BaseException as e:  # pp-robotpath (12-22): any other error mid-point (a planner job's, a reader's, a bug):
        # the arm decelerates smoothly before the error goes on (it held its last swing command before); the robot's
        # own refusals hold by themselves (safe_end.robot_refused)
        from roplay.rally.safe_end import hold_on_error

        rally._set(RallyPhase.ABORTING)
        hold_on_error(rally, lim, drive, e)
        raise
    finally:
        rally.robot.end_servo()
        worker = getattr(rally, "plan_worker", None)
        if worker is not None:  # (a late job may still be solving IK: the next route / glide needs the IK model)
            worker.wait_idle()
        rally.robot.reflex = prev_reflex
        rally._set(RallyPhase.INTERMISSION)


WATCH_M = 0.02  # m above the clearance limits: the measured paddle this close and closing -> stop ...
WATCH_LAG_M = 0.03  # ... or this much lower than its plan has it, and dropping: the plan clears every pose
# with FAST_MARGIN (5 cm) to spare, so the arm trailing its plan is what eats the margin -- stop while
# ~2 cm of it is left (a stop from swing speed carries on a little)
TABLE_WATCH = "lag"  # "lag": the rule above (the default, robot and twin). "window" (P1 12-12, twin opt-in):
# the same rule against where the plan had the paddle over the last WINDOW_S (its lowest clearance there), not
# where it has it this tick: an arm ~80-100 ms behind its commands (the 12-08 fits) always sits > 3 cm under a
# fast stroke that has turned back up, and the lag rule stopped those swings 16-50 cm over the table (limit 12;
# scorecard p1_D gentle 1.5: 136 stops, the paddle never under 15.6 cm). An arm that leaves its plan (overshoot,
# corner cutting, a saturated joint) still sits under every recent plan pose and stops. The floor (limit +
# WATCH_M and closing) is unchanged. (A braking-distance rule was tried first: at 3.6 rad/s the paddle closes at
# ~3 m/s and needs ~0.5 m to stop, so it stopped every fast stroke -- at speed the plan, not a stop, is what
# keeps the paddle off the table, so the watch has to judge the arm against its plan.)
WINDOW_S = 0.12  # s: the arm's lag at swing speed (77-100 ms) and some room
WATCH_LAG_NEAR_M = None  # pp-speed (12-18; ROPLAY_RALLY_FAST=1 sets 0.06): the lag rule (WATCH_LAG_M under the plan)
# only counts while the paddle is within this of its clearance limit. None: everywhere (today). The 12-18 twin sweep's
# 16 in-swing stops in 2616 balls were all this rule, with the measured paddle 19.7-47 cm over the table (limit 12) and
# the planned stroke's own lowest point 22-39 cm: none was near the table. The floor rule (limit + WATCH_M, dropping)
# is unchanged.


def _lag_counts(c: float, limit: float) -> bool:
    return WATCH_LAG_NEAR_M is None or c < limit + WATCH_LAG_NEAR_M


def _clearance_at(rally: Rally, q: Dict[str, float]):
    from roplay.rally.geometry import clearances, paddle_corners

    pos, R = rally.kin.fk(q)
    return clearances(paddle_corners(rally.table.to_table(pos), rally.table.rot_to_table(R), rally.cfg))


def _measured_clearance(rally: Rally):
    """Table / net clearance of the paddle where the arm really is (measured joints)."""
    return _clearance_at(rally, dict(zip(rally.names, rally.robot.joint_positions(rally.names))))


def _check_stop(rally: Rally, lim: Limits, drive: Drive) -> None:
    """Person in reach, a stop word, or the measured paddle about to break a clearance: smooth stop,
    then raise _Stop. The last is the backstop for what the arm actually does (a plan only clears
    what was commanded)."""
    why = rally.reflex(rally.robot.now())
    reason = "voice_stop_word" if why else None
    if not why:
        p = rally._person()
        if not p.ok:
            why, reason = p.detail, "person_in_reach"
    gov = getattr(rally.robot, "speed_cap", None)
    if not why and gov is not None and gov.target == "near" and max(map(abs, drive.vel().values())) > gov.near + 1e-9:
        # someone inside the CLEAR radius (or the watch unsure): a swing above the NEAR cap stops smoothly
        why, reason = f"speed cap back to near ({gov.why})", "person_near"
    if not why:
        tc, nc = _measured_clearance(rally)
        dtc, dnc = _clearance_at(rally, drive.des)  # where the plan has the paddle
        prev = getattr(drive, "_clear", None)
        now = rally.robot.now()
        drive._clear = (tc, nc, dtc, dnc, now)
        if TABLE_WATCH == "window":
            hist = getattr(drive, "_plan_hist", [])
            win = WINDOW_S + (0.0 if drive.ff else LAG_S)  # without a feedforward `des` is the command, LAG_S ahead
            hist = [h for h in hist if now - h[0] <= win] + [(now, dtc, dnc)]
            drive._plan_hist = hist
            ref_t = min(h[1] for h in hist)
            ref_n = min(h[2] for h in hist)
        if prev is not None and TABLE_WATCH == "window":
            def under(c, c_prev, ref, limit):
                lag = ref - c if np.isfinite(c) and np.isfinite(ref) else 0.0
                return c < c_prev and (c < limit + WATCH_M or (lag > WATCH_LAG_M and _lag_counts(c, limit)))

            if under(tc, prev[0], ref_t, rally.cfg.table_clearance_m):
                why, reason = f"paddle {tc * 100:.1f} cm over the table and dropping", "too_close_to_table"
            elif under(nc, prev[1], ref_n, rally.cfg.net_clearance_m):
                why, reason = f"paddle {nc * 100:.1f} cm from the net and closing", "too_close_to_net"
        elif prev is not None:
            def heading_under(c, c_prev, d, limit):
                # (inf = not over the table / near the net: no lag to read unless both are finite)
                lag = d - c if np.isfinite(c) and np.isfinite(d) else 0.0
                return c < c_prev and (c < limit + WATCH_M or (lag > WATCH_LAG_M and _lag_counts(c, limit)))

            if heading_under(tc, prev[0], dtc, rally.cfg.table_clearance_m):
                why, reason = f"paddle {tc * 100:.1f} cm over the table and dropping", "too_close_to_table"
            elif heading_under(nc, prev[1], dnc, rally.cfg.net_clearance_m):
                why, reason = f"paddle {nc * 100:.1f} cm from the net and closing", "too_close_to_net"
    if why:
        rally._set(RallyPhase.ABORTING)
        t = smooth_stop(rally, lim, drive)
        raise _Stop(reason, f"{why}; stopped smoothly in {t * 1000:.0f} ms and holding")


def _glide_fast(rally: Rally, lim: Limits, drive: Drive, target: Dict[str, float]) -> None:
    """Back to ready between balls: the swing limits, the stop checks every tick."""
    dist = max(abs(target[j] - drive.des[j]) for j in rally.names)
    # without a feedforward `follow` commands fn(t + LAG_S): start the path LAG_S ahead, as the swings do, or the
    # first tick jumps LAG_S into it (12-12 twin dry run of R1 arm: a 0.315 rad/s step on a 0.28 glide, over the
    # robot's 0.3 near cap -> the person_near check stopped it, "speed cap back to near")
    t0 = rally.robot.now() + (0.0 if drive.ff else LAG_S)
    seg = Segment(t0, t0 + max(0.15, lim.min_time(dist)), [dict(drive.des), dict(target)])
    while rally.robot.now() < seg.t1 + 0.05:
        _check_stop(rally, lim, drive)
        drive.follow(lambda t: seg.at(t, rally.names), rally.robot.now() + 1.0 / rally.rate)


CORRECT_M = 0.02  # m: re-aim the contact when the prediction moves this much
CORRECT_MIN_S = 0.06  # s before contact: no more corrections (too late to move smoothly)
CORRECT_PARTIAL = None  # P2 twin option: shares of a refused re-aim to try, e.g. (0.6, 0.35) (None: all or nothing)


class _Offset:
    """A smooth joint offset added to a plan: from `a` at t0 to `b` at t1 (min-jerk), `b` after."""

    def __init__(self, t0, t1, a, b):
        self.t0, self.t1, self.a, self.b = t0, t1, a, b

    def at(self, t):
        u = min(1.0, max(0.0, (t - self.t0) / max(self.t1 - self.t0, 1e-9)))
        s = u * u * u * (10 - 15 * u + 6 * u * u)
        return {j: self.a[j] + s * (self.b[j] - self.a[j]) for j in self.a}


def _correct(rally: Rally, lim: Limits, plan: SwingPlan, off, ekf, now: float):
    """Re-aim a planned swing at the latest prediction. The blade sweeps along its face normal, so a
    ball a little early or late still meets it, just earlier or later in the stroke: find where the
    predicted ball meets the stroke as it is now (the ball within a radius of the face), and move the
    blade only *across* its face there (a quick IK from that pose), ramped in smoothly until then.
    Returns the new offset, or the old one if it isn't needed / isn't safe."""
    from roplay.robot.safety import position_violations

    names, n = rally.names, plan.n
    zero = {j: 0.0 for j in names}

    def q_at(t):
        q = plan.at(t, names)
        o = off.at(t) if off is not None else zero
        return {j: q[j] + o[j] for j in names}

    blade_plan = rally.table.to_table(rally.kin.fk(plan.at(plan.t_contact, names))[0])
    keep = blade_plan - plan.p  # the planned off-centre aim (across the face): kept
    keep = keep - np.dot(keep, n) * n
    ts, ps, _, _ = ekf.path(max(0.05, plan.t_contact + 0.1 - ekf.t))
    t_hit = None
    for t in np.arange(max(now + 0.02, plan.t_contact - 0.08), plan.t_contact + 0.08, 0.005):
        k = int(np.clip(np.searchsorted(ts, t - ekf.t), 0, len(ps) - 1))
        blade = rally.table.to_table(rally.kin.fk(q_at(t))[0])
        if np.dot(ps[k] - blade, n) <= bl.BALL_R:
            t_hit, ball, q_hit_now = float(t), ps[k], q_at(t)
            break
    if t_hit is None:  # it doesn't meet the stroke in this window: aim at the planned instant
        t_hit = plan.t_contact
        ball, _ = ekf.state_at(t_hit)
        q_hit_now = q_at(t_hit)
    aim = rally.table.to_table(rally.kin.fk(q_hit_now)[0])
    d = ball + keep - aim
    want = aim + d - np.dot(d, n) * n  # across the face only
    cur = off.at(t_hit) if off is not None else zero
    stats = rally.__dict__.setdefault("correct_stats", {})

    def refuse(why):
        stats[why] = stats.get(why, 0) + 1
        return off

    if np.linalg.norm(want - aim) < CORRECT_M:
        return off
    if t_hit - now < CORRECT_MIN_S:
        return refuse(f"too late ({np.linalg.norm(want - aim) * 100:.0f} cm off)" if np.linalg.norm(want - aim) > 0.05 else "too late (<5 cm off)")
    ok, q_new, *_ = rally.kin.solve(rally.table.to_base(want), rally.table.dir_to_base(plan.n), q_hit_now,
                                    iters=150, rounds=2)
    if not ok:
        return refuse("no IK")
    start = off.at(now) if off is not None else {j: 0.0 for j in rally.names}
    # the corrected swing must pass the same checks: limits, gate -- and stay inside the arm's speed
    # and acceleration (a big change is fine early, not late)
    body = not getattr(rally, "_study_no_body_check", False) and hasattr(rally, "body_gap")
    need = body_need(rally, q_at(now)) if body else None

    def fails(new):
        dt, t, prev, prev_v = 0.01, now, None, None
        while t <= plan.t_end:
            q = {j: plan.at(t, rally.names)[j] + new.at(t)[j] for j in rally.names}
            if position_violations(rally.kin.profile, q) or not rally.gate.pose(q, FAST_MARGIN, edge=SWING_EDGE_M).ok:
                return "gate / limits"
            if body and rally.body_gap(q) < need:  # the swing's own body rule (swing.SWING_BODY_GAP)
                return "robot body"
            if prev is not None:
                v = {j: (q[j] - prev[j]) / dt for j in rally.names}
                if max(abs(x) for x in v.values()) > lim.vel * 1.05:
                    return "speed"
                if prev_v is not None and max(abs(v[j] - prev_v[j]) / dt for j in rally.names) > lim.acc * 1.3:
                    return "acceleration"
                prev_v = v
            prev = q
            t += dt
        return None

    # P2 (12-13, twin option; CORRECT_PARTIAL None = today's): a re-aim refused whole is tried again at these
    # shares of the move (largest first), each through the same checks -- part of the way is better than none
    shares = (1.0,) + tuple(CORRECT_PARTIAL or ())
    why0 = None
    for share in shares:
        target = {j: cur[j] + share * (q_new[j] - q_hit_now[j]) for j in rally.names}
        new = _Offset(now, t_hit, start, target)
        why = fails(new)
        if why is None:
            break
        why0 = why0 or why
    else:
        return refuse(why0)
    rally.corrections = getattr(rally, "corrections", 0) + 1
    stats["accepted"] = stats.get("accepted", 0) + 1
    if share < 1.0:
        stats[f"accepted at {share:g} of the move"] = stats.get(f"accepted at {share:g} of the move", 0) + 1
    return new


class _Chain:
    """Two rest-to-rest glides back to back (the second starts where and when the first ends)."""

    def __init__(self, a: Segment, b: Segment):
        self.a, self.b, self.t1 = a, b, b.t1

    def at(self, t, names):
        return self.a.at(t, names) if t < self.b.t0 else self.b.at(t, names)


DEAD_WINDOW_S = 0.4  # run 7 (12-08): the ball's last frames over this long ...
DEAD_MIN_FRAMES = 6  # ... (at least this many) all on the robot's half of the table ...
DEAD_Z_MED, DEAD_Z_MAX = 0.045, 0.08  # ... and this low (median / every frame, m: the centre rides at 0.02 when
# it rolls or rests; the twin's eyes are ~1 cm noisy there) = a dead ball (resting or rolling): no bounce left in
# it, it can't become a return or a hittable ball. Before this a ball that died on our half (a net cord rolling
# back) was still tracked and the point never ended (docs/research/stroke_learning_warp.md section 7.1)
OFF_TABLE_Z = -0.03  # m: after our hit, a frame this far under the playing surface on our side = off the table
POINT_MAX_S = 3.0  # s after our contact: no return flies this long; the point ends (liveness backstop)


def dead_ball(frames, now: float) -> Optional[str]:
    """frames: recent (stamp, position) observations of this ball. "dead ball" if it rests or rolls on the robot's
    half (DEAD_*), "off the table" if it dropped under the playing surface on our side, else None."""
    if not frames:
        return None
    t_last, p_last = frames[-1]
    if p_last[2] < OFF_TABLE_Z and p_last[0] < 0:
        return "off the table"
    win = [p for t, p in frames if t >= t_last - DEAD_WINDOW_S]
    if len(win) < DEAD_MIN_FRAMES or frames[0][0] > t_last - DEAD_WINDOW_S + 0.1:  # too short a look
        return None
    P = np.array(win)
    on_ours = (P[:, 0] < 0) & (P[:, 0] >= -bl.TABLE_X) & (np.abs(P[:, 1]) <= bl.TABLE_Y)
    if on_ours.all() and float(np.median(P[:, 2])) < DEAD_Z_MED and float(P[:, 2].max()) < DEAD_Z_MAX:
        return "dead ball"
    return None


def _one_ball(rally: Rally, lim: Limits, drive: Drive, first: bool, back_to=None):
    """Wait for the ball (gliding back to ready first, if asked, while already watching), swing,
    re-aim the swing as the prediction firms up, judge the return.
    Returns (outcome, notes, last_q, peak speed). With `rally.plan_worker` (roplay.rally.plan_async) the planning
    runs beside this loop; a job still in flight when the ball's loop ends is dropped."""
    worker = getattr(rally, "plan_worker", None)
    if worker is not None:
        worker.drop()
    # pp10 (12-18): this ball's planning timeline (robot s from its first sighting) for the point log -- when the track
    # first allowed a plan, the first plan asked / applied, how far ahead its contact was; read-only diagnostics
    rally.ball_diag = {"first_obs": None, "plan_gate": None, "first_ask": None, "applied": None, "t_lead": None,
                       "asks": 0, "kind": None}
    rally.__dict__.setdefault("ball_diags", []).append(rally.ball_diag)
    try:
        return _one_ball_loop(rally, lim, drive, first, back_to, worker)
    finally:
        if worker is not None:
            worker.drop()


def _diag_gate(rally, now: float) -> None:
    d = getattr(rally, "ball_diag", None)
    if d is not None and d["plan_gate"] is None:
        d["plan_gate"] = now


def _diag_ask(rally, now: float) -> None:
    d = getattr(rally, "ball_diag", None)
    if d is not None:
        d["asks"] += 1
        if d["first_ask"] is None:
            d["first_ask"] = now


def _diag_applied(rally, now: float, plan, kind: str = "plan") -> None:
    d = getattr(rally, "ball_diag", None)
    if d is not None and d["applied"] is None:
        d["applied"], d["t_lead"], d["kind"] = now, round(float(plan.t_contact - now), 3), kind


def _job_plan(rally: Rally, lim: Limits, drive: Drive, ekf, bounced: bool, q0, glide_t1: float, planner):
    """The first plan's job (plan_async): the loop's own formula for the start, from the time it will be applied."""
    snap = copy.deepcopy(ekf)

    def job(t_apply: float):
        start = max(t_apply + 1.0 / rally.rate + (0.0 if drive.ff else LAG_S), t_apply + PLAN_LATENCY_S, glide_t1)
        return (planner or plan_swing)(rally, snap, t_apply, lim, start - t_apply, bounced=bounced, q0=q0)

    return job


UPDATE_AT_CMD = False  # pp-speed (12-18; on with ROPLAY_RALLY_FAST=1, roplay.rally.fast_mode): re-plans and re-aims
# branch from the path time the arm is COMMANDED at, not the loop's clock. Without a feedforward the command leads its
# path by LAG_S (85 ms): a re-plan branching at now + PLAN_LATENCY_S (50 ms) or a re-aim offset starting at now lies
# already in the command's past, so the command stepped onto the new path in one tick -- at 2-3 rad/s a velocity step
# of up to ~4 rad/s in 10 ms (twin, 12-18: commanded accelerations of 100-400 rad/s^2 against the vendor servo's
# 21-24), and a re-aim closer than LAG_S to contact arrived as a position step. On: both start at the command's time.


def _update_now(rally: Rally, drive: "Drive", now: float) -> float:
    """The time a re-plan / re-aim branches from: now, or (UPDATE_AT_CMD, no feedforward) the next command's path time."""
    if not UPDATE_AT_CMD or drive is None or drive.ff:
        return now
    return now + 1.0 / rally.rate + LAG_S


def _job_update(rally: Rally, lim: Limits, ekf, plan: SwingPlan, off, drive=None):
    """The re-plan / re-aim job (plan_async): rally.refine's re-plan, else the across-the-face re-aim, as the loop
    does them, from the time it will be applied. ("plan", new plan) / ("off", offset) / ("none", None)."""
    snap = copy.deepcopy(ekf)
    refine = getattr(rally, "refine", None)

    def job(t_apply: float):
        t_apply = _update_now(rally, drive, t_apply)
        if t_apply >= plan.t_contact:
            return "none", None
        new = refine(rally, snap, t_apply, lim, plan, off) if refine is not None else None
        if new is not None:
            return "plan", new
        return "off", _correct(rally, lim, plan, off, snap, t_apply)

    return job


def _one_ball_loop(rally: Rally, lim: Limits, drive: Drive, first: bool, back_to, worker):
    ekf = make_predictor(rally)
    rally.live_ekf = ekf  # read-only for watchers (12-13: the head tracker, roplay.rally.head_view) -- this ball's EKF
    t0 = rally.robot.now()
    plan: Optional[SwingPlan] = None
    off = None
    last_why = "no ball"
    glide = None
    if back_to is not None:
        dist = max(abs(back_to[j] - drive.des[j]) for j in rally.names)
        glide = Segment(t0, t0 + max(0.15, lim.min_time(dist)), [dict(drive.des), dict(back_to)])
    hold = dict(back_to if back_to is not None else drive.des)
    last_seen, peak, contact, robot_bounce, prev_vz = None, 0.0, False, False, None
    speed = SettledSpeed()
    shifted = False
    early_tried = early = False  # swing reading: an early plan was tried / the plan came from it
    split_tried = False  # run 6: the split step was tried for this ball
    timeout = rally.cfg.serve_timeout_s if first else 3.0
    frames = []  # run 7: (stamp, position) of this ball's recent frames, for the dead-ball rule
    contact_at = None  # robot time our contact was seen
    # run 7 (12-08): rally.judge "clean" (default) ends a point on a dead ball and on our own return bouncing on our
    # half (the clean return rule); "loose" = the judge before run 7 (to reproduce older numbers)
    dead_rule = getattr(rally, "judge", "clean") == "clean"

    version = 0  # plan_async: bumped whenever what a job was computed from (plan, offset, hold, glide) changes

    def path(t):
        if plan is not None and t >= plan.t_start:
            q = plan.at(t, rally.names)
            if off is not None:
                o = off.at(t)
                q = {j: q[j] + o[j] for j in rally.names}
            return q
        if glide is not None:
            return glide.at(t, rally.names)
        return dict(hold)

    while True:
        _check_stop(rally, lim, drive)
        now = rally.robot.now()
        if worker is not None and not contact:
            job = worker.poll(now, version)
            if job is not None:  # (polled before this tick's command: a plan applied now is in it)
                if job.kind == "plan":
                    p_new, why = job.result
                    if p_new is None:
                        last_why = why
                    elif p_new.t_start > getattr(drive, "t_path", -np.inf) + 1e-9:  # its start still ahead of the arm
                        plan, last_why, version = p_new, why, version + 1
                        worker.applied(job)
                        _diag_applied(rally, now, plan)
                    else:
                        last_why = "plan came back after its start"
                        worker.stats.bump(worker.stats.late, "plan (start passed)")
                else:
                    what, val = job.result
                    if what == "plan":
                        plan, off, version = val, None, version + 1
                        worker.applied(job)
                    elif what == "off" and val is not off:
                        off, version = val, version + 1
                        worker.applied(job)
        drive.follow(path, now + 1.0 / rally.rate)
        q = drive.des
        now = rally.robot.now()
        # a read of the person's aim before they hit (pose tracker; the twin's stand-in): drift the
        # ready pose toward it while no ball is in play -- the swing then starts nearer
        if plan is None and not ekf.live and not shifted and getattr(rally, "intent", None) is not None:
            y = rally.intent(now)
            if y is not None:
                shifted = True
                q_s = shifted_ready(rally, y)
                if q_s is not None and rally.gate.path(hold, q_s, extra=FAST_MARGIN).ok:
                    # from where the arm comes to rest (now, or the end of the glide back): rest to rest
                    t0s = max(now, glide.t1 if glide is not None else now)
                    dist = max(abs(q_s[j] - hold[j]) for j in rally.names)
                    seg = Segment(t0s, t0s + max(0.15, lim.min_time(dist)), [dict(hold), dict(q_s)])
                    glide = _Chain(glide, seg) if glide is not None and now < glide.t1 else seg
                    hold = dict(q_s)
                    version += 1
        # 12-18 (pp-anticipate, ROPLAY_RALLY_ANTICIPATE=1 + a reader of the person's body: roplay.rally.anticipate):
        # the ready pose drifts toward the read (sideways, and back for a long / fast read) while no ball is in play,
        # at most a commit + one correction a stroke, each rest to rest like the intent drift and at rest by the
        # anticipator's deadline (just after the hit: a later drift would delay the stroke's first plan, which starts
        # where the drift ends); the ball flying freezes it
        ant = getattr(rally, "anticipator", None)
        if ant is not None and plan is None and not ekf.live:
            d_ant = ant.decide(now)
            if d_ant is not None:
                from roplay.rally.anticipate import fit_glide

                t0s = max(now, glide.t1 if glide is not None else now)
                fit = fit_glide(rally, lim, hold, d_ant[0], d_ant[1], t0s, ant.deadline())
                if fit is not None and rally.gate.path(hold, fit[0], extra=FAST_MARGIN).ok:
                    q_s, dur = fit[0], fit[1]
                    seg = Segment(t0s, t0s + dur, [dict(hold), dict(q_s)])
                    glide = _Chain(glide, seg) if glide is not None and now < glide.t1 else seg
                    hold = dict(q_s)
                    version += 1
                    ant.applied(now, fit[2], fit[3])
                else:
                    ant._bump("no drift (no time / no pose / gate)")
        elif ant is not None and ekf.live and not ant.frozen:
            ant.ball_flies(now)
        fresh = False
        for obs in rally.tracker.poll(now):
            if obs.stamp_s < t0:
                continue
            ekf.update(obs)
            last_seen, fresh = now, True
            frames.append((float(obs.stamp_s), np.asarray(obs.pos_table_m, float)))
            if rally.ball_diag["first_obs"] is None:
                rally.ball_diag["first_obs"] = now
        if fresh and frames and frames[0][0] < frames[-1][0] - 1.0:
            frames = [f for f in frames if f[0] >= frames[-1][0] - 1.0]
        # swing reading (roplay.rally.swing_read): a predicted flight from the hitter's body, before the ball
        # is tracked -> the planner's first plan now (the low-cap stroke's long run-up); the same planner and
        # check_plan as any plan. The track's own re-plan takes over once it settles (below).
        reader = getattr(rally, "swing_read", None)
        if reader is not None and plan is None and not early_tried and getattr(rally, "planner", None) is not None \
                and not (ekf.live and ekf.n_updates >= PLAN_AFTER):
            pr = reader(now)
            if pr is not None and pr.made_at >= t0:
                from roplay.rally.ball_physics import BallParams
                from roplay.rally.swing_read import PriorFlight

                early_tried = True
                pf = PriorFlight(pr, getattr(rally, "ball_prm", None) or BallParams(), now)
                start = max(now + 1.0 / rally.rate + (0.0 if drive.ff else LAG_S), now + PLAN_LATENCY_S,
                            glide.t1 if glide else 0.0)
                rally.ball_peak = float(np.linalg.norm(pr.v))  # the planner's fast-ball rule reads the predicted speed
                plan, last_why = rally.planner(rally, pf, now, lim, start - now, bounced=False, q0=hold)
                early = plan is not None
                st = rally.__dict__.setdefault("read_stats", {})
                key = "early plan" if early else "no early plan: " + last_why.split("(")[0][:40]
                st[key] = st.get(key, 0) + 1
        if early and plan is not None and ekf.live and ekf.vel_sigma() <= PLAN_VSIG and ekf.n_updates >= PLAN_AFTER \
                and peak > rally.cfg.max_safe_ball_speed_ms:
            # the profile's fast-ball rule on the real track: an early plan for a ball that turns out too fast
            # is dropped -- a smooth stop, then hold (the arm never swings at it)
            smooth_stop(rally, lim, drive)
            plan, off, glide, early = None, None, None, False
            hold = dict(drive.des)
            version += 1
            last_why = f"ball too fast ({peak:.1f} m/s > {rally.cfg.max_safe_ball_speed_ms}): early plan stopped"
            st = rally.__dict__.setdefault("read_stats", {})
            st["early plan stopped: ball too fast"] = st.get("early plan stopped: ball too fast", 0) + 1
        if not ekf.live:
            if now - t0 > timeout:
                return ("timeout" if first else "human_missed"), "no ball came", q, peak
            continue
        x, v = ekf.x[:3], ekf.x[3:]
        if fresh:  # the speed check reads a settled track, not a 2-frame guess (SettledSpeed)
            peak = max(peak, speed.feed(ekf))
        split = getattr(rally, "split_step", None)  # run 6 (twin, opt-in: roplay.rally.split_step)
        if split is not None and plan is None and not split_tried and fresh and not contact and v[0] < -0.5 \
                and ekf.n_updates >= 1:
            split_tried = True
            q_s = split(rally, ekf, now, hold)
            if q_s is not None:  # rest to rest from where the arm comes to rest, at the cap's min time (as the intent drift)
                t0s = max(now + 1.0 / rally.rate, glide.t1 if glide is not None else now)
                dist = max(abs(q_s[j] - hold[j]) for j in rally.names)
                seg = Segment(t0s, t0s + max(0.06, lim.min_time(dist)), [dict(hold), dict(q_s)])
                glide = _Chain(glide, seg) if glide is not None and now < glide.t1 else seg
                hold = dict(q_s)
                version += 1
        if not contact and v[0] < -0.5:
            if rally.phase != RallyPhase.POINT:
                rally._set(RallyPhase.POINT)
            if fresh and prev_vz is not None and prev_vz < -0.3 and v[2] > 0.3 and x[0] < 0 and x[2] < 0.25:
                robot_bounce = True
            if ekf.bounces and ekf.last_bounce_x is not None and ekf.last_bounce_x < 0:
                robot_bounce = True
            if fresh:
                prev_vz = float(v[2])
            # plan once the track has a few frames; replan while no plan has been found
            # rally.planner: another planner with plan_swing's signature (the block game,
            # roplay.rally.block); it reads rally.ball_peak and applies the fast-ball rule itself
            planner = getattr(rally, "planner", None)
            if plan is None and planner is None and peak > rally.cfg.max_safe_ball_speed_ms:
                last_why = f"ball too fast ({peak:.1f} m/s > {rally.cfg.max_safe_ball_speed_ms})"
            elif plan is None and fresh and ekf.n_updates >= PLAN_AFTER and ekf.vel_sigma() <= PLAN_VSIG \
                    and worker is not None:
                _diag_gate(rally, now)
                if not worker.busy:
                    _diag_ask(rally, now)
                    rally.ball_peak = peak
                    worker.submit("plan", version, now, _job_plan(rally, lim, drive, ekf, robot_bounce, dict(hold),
                                                                   glide.t1 if glide else 0.0, planner))
            elif plan is None and fresh and ekf.n_updates >= PLAN_AFTER and ekf.vel_sigma() <= PLAN_VSIG:
                # the plan starts where the glide back ends (or now): its first command is where the
                # arm already is (no step over the speed cap)
                start = max(now + 1.0 / rally.rate + (0.0 if drive.ff else LAG_S), now + PLAN_LATENCY_S,
                            glide.t1 if glide else 0.0)
                t_wall = time.perf_counter()
                rally.ball_peak = peak
                plan, last_why = (planner or plan_swing)(rally, ekf, now, lim, start - now, bounced=robot_bounce, q0=hold)
                if plan is not None and getattr(rally, "plan_wall_guard", True) \
                        and time.perf_counter() - t_wall > PLAN_LATENCY_S:
                    plan, last_why = None, "planning over its latency budget"
                    st = getattr(rally, "plan_stats", None)
                    if st is not None:
                        st["over the latency budget"] = st.get("over the latency budget", 0) + 1
            elif plan is not None and fresh and now < plan.t_contact and worker is not None and \
                    (not early or (ekf.n_updates >= PLAN_AFTER and ekf.vel_sigma() <= PLAN_VSIG)):
                if not worker.busy:
                    worker.submit("update", version, now, _job_update(rally, lim, ekf, plan, off, drive))
            elif plan is not None and fresh and now < plan.t_contact and \
                    (not early or (ekf.n_updates >= PLAN_AFTER and ekf.vel_sigma() <= PLAN_VSIG)):
                # (an early plan from swing reading waits for a settled track before re-planning / re-aiming)
                # rally.refine (the low-cap stroke, roplay.rally.lowcap): before the stroke commits it may
                # re-plan from the arm's current path state (continuous: no stop, no jump); None = keep
                refine = getattr(rally, "refine", None)
                t_up = _update_now(rally, drive, now)
                new = refine(rally, ekf, t_up, lim, plan, off) if refine is not None and t_up < plan.t_contact else None
                if new is not None:
                    plan, off = new, None
                elif t_up < plan.t_contact:
                    off = _correct(rally, lim, plan, off, ekf, t_up)
        if not contact and v[0] > 0.3 and x[0] < -0.5:
            contact = True
            contact_at = now
            if not robot_bounce:
                return "human_missed", "no bounce on our half", q, peak
        if dead_rule and not contact and fresh and dead_ball(frames, now) == "dead ball":
            # the person's ball died on our half (rests / rolls) before any contact: the point is over
            return ("robot_missed", "dead ball before contact", q, peak) if robot_bounce else \
                ("human_missed", "dead ball", q, peak)
        if contact:
            if dead_rule:  # run 7: a dead ball on our half / off the table after our hit ends the point (no hang)
                why_dead = dead_ball([f for f in frames if f[0] >= contact_at - 0.15], now) if fresh else None
                if why_dead is not None:
                    return "return_out", why_dead, q, peak
                if now - contact_at > POINT_MAX_S:
                    return "return_out", "dead ball (point time limit)", q, peak
            # the return: over the net and down on their half?
            if x[0] > 0.05 and v[2] > 0.3 and fresh and prev_vz is not None and prev_vz < -0.3:
                return "returned", "", q, peak
            if dead_rule and fresh and now - contact_at > 0.1 and prev_vz is not None and prev_vz < -0.3 and v[2] > 0.3 \
                    and -bl.TABLE_X <= x[0] < -0.05 and x[2] < 0.15:
                return "return_out", "bounced on our half", q, peak  # the clean rule: not a return
            if fresh:
                prev_vz = float(v[2])
            if x[0] > bl.TABLE_X + 0.1:
                return "return_out", "long", q, peak
            if last_seen is not None and now - last_seen > 0.5:
                return "return_out", "net or wide", q, peak
            continue
        if x[0] < -bl.TABLE_X - 0.45 or (last_seen is not None and now - last_seen > 1.0):
            if not robot_bounce and plan is None:
                return "human_missed", "long", q, peak
            return "robot_missed", ("no swing: " + last_why) if plan is None else "swung and missed", q, peak
