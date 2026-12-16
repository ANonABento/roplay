"""What the head stereo sees while the head moves, and a head that follows the ball (12-13, setup step).

Three pieces, all twin-side except `HeadAim` (pure geometry + a rate limiter, shared with the robot's runbook):

* `HeadFK` / `in_both`: the head stereo's pose in the table frame at any head joints (the robot model's FK, torso and
  base where they are now), and whether a table point lands inside both images. The cameras are `stereo_sim.sim_rig`
  (the factory mounts + the assumed 82 x 70 deg lens) until robot day reads the real lens.
* `FovTracker`: the twin's ball eye with a field of view. Before 12-13 the twin's `SimBallTracker` saw the ball
  anywhere within 4 m whatever the head did (no view at all), so a head pose could not matter. Here a frame only
  holds the ball when it is inside both images at the head's measured joints *at that frame's time* (interpolated
  between control ticks), and the robot's table-frame position is made with the head pose its joints said at
  `sync_s` earlier: the camera / joint stamp mismatch (ASSUMED until R0 measures it). It also counts the in-view
  frames of every incoming flight and keeps the true ball for the contact-prediction probe.
* `HeadTracker`: the head leads the ball with the rally's own EKF (rally_play sets `rally.live_ekf`): it aims so that
  both the ball `lead` s from now (the head's dead time + the eye's latency) and the predicted contact point are in
  view, rate-limited by the head's speed / acceleration and commanded with every arm tick (the twin's servo path, as
  `natural.WaistTurn`). With the head's measured dead time on (SimRobot.use_measured_body_response) the aim leads it.

Latency (the rule: never add perception or planning latency without measuring it): the tracker's per-tick cost is a
few head FKs (`HeadTracker.summary()["cost_us_median"]` reports it); it runs beside the planner, not in front of it,
and adds nothing to the camera -> plan path. The FOV check is twin-only bookkeeping.
"""

from __future__ import annotations

import math
import time
from bisect import bisect_left
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np

from roplay.rally.ballistics import TABLE_X
from roplay.rally.schemas import BallObservation

HEAD_YAW, HEAD_ROLL, HEAD_PITCH = "idx11_head_joint1", "idx12_head_joint2", "idx13_head_joint3"  # yaw + = left, pitch + = down
HEAD_JOINTS = (HEAD_YAW, HEAD_ROLL, HEAD_PITCH)
FIXED_HEAD_YAW = -0.20  # rad: the 12-13 session's fixed head turn (docs/ping_pong_session_1213.md decision 3)
EDGE_PX = 12  # px: a ball centre this close to an image edge isn't counted as seen (the blob is cut; the 40 mm ball
#               is ~22 px across at 2 m with fx 1100)
MIN_DEPTH_M = 0.2  # StereoTracker._pair's nearest accepted depth
FLIGHT_VX = -0.5  # m/s: a ball moving toward the robot faster than this is "incoming" (rally_play's v[0] < -0.5)
FLIGHT_X_END = -TABLE_X - 0.30  # m: incoming frames counted up to 30 cm behind our end line (contacts are before it)
NEAR_X = -0.90  # m: the last ~45 cm before our end line: the frames the late re-plans live on
AIM_ITERS = 6  # Gauss-Newton steps at most per aim (each 3 FKs; stops under 1 mrad): warm-started from the last aim 1-2 do,
#               a cold start ~0.5 rad away needs 4-5
AIM_FD = 1e-3  # rad, the finite difference
VIEW_HALF_USE = 0.80  # share of the half field of view the two aim points may span (keeps both off the edges)
HIST_KEEP = 400  # control ticks of head joints kept (4 s at 100 Hz: far past any sync offset)


class HeadFK:
    """head_link3 and the stereo cameras in the table frame at any head joints, from the twin robot's model with every
    other joint where the robot is now (its own MjData: the robot's state is never touched)."""

    def __init__(self, robot, table, rig=None):
        from roplay.rally.stereo_sim import sim_rig

        self.robot, self.table = robot, table
        self.rig = rig or sim_rig()
        self.m = robot.m
        self.d = mujoco.MjData(self.m)
        self.adr = {j: int(self.m.jnt_qposadr[self.m.joint(j).id]) for j in HEAD_JOINTS}
        self.base = self.m.body(robot.profile.base_frame).id
        self.head = self.m.body("head_link3").id
        self.n_fk = 0

    def head_T(self, joints: Dict[str, float]) -> np.ndarray:
        """head_link3 in the table frame (4x4) with these head joints (others: the robot's now)."""
        self.d.qpos[:] = self.robot.d.qpos
        for j, v in joints.items():
            if j in self.adr:
                self.d.qpos[self.adr[j]] = v
        mujoco.mj_kinematics(self.m, self.d)
        self.n_fk += 1
        Rb = self.d.xmat[self.base].reshape(3, 3)
        T = np.eye(4)
        T[:3, :3] = self.table.R @ Rb.T @ self.d.xmat[self.head].reshape(3, 3)
        T[:3, 3] = self.table.to_table(Rb.T @ (self.d.xpos[self.head] - self.d.xpos[self.base]))
        return T

    def pixels(self, p_table: np.ndarray, T_head: np.ndarray) -> List[Optional[np.ndarray]]:
        """The point's pixel in the left and right images (None: behind the camera / too near)."""
        out = []
        for cam in (self.rig.left, self.rig.right):
            T = T_head @ cam.T_head
            pc = T[:3, :3].T @ (np.asarray(p_table, float) - T[:3, 3])
            out.append(None if pc[2] < MIN_DEPTH_M else cam.project(pc)[0])
        return out

    def in_both(self, p_table: np.ndarray, T_head: np.ndarray, edge_px: float = EDGE_PX) -> bool:
        for uv, cam in zip(self.pixels(p_table, T_head), (self.rig.left, self.rig.right)):
            w, h = cam.size
            if uv is None or not (edge_px <= uv[0] <= w - edge_px and edge_px <= uv[1] <= h - edge_px):
                return False
        return True


class FovTracker:
    """Drop-in for the twin's `SimBallTracker` (capture / poll / latency / period / sigma0 / k / head) with the head
    stereo's field of view at the head's measured pose per frame (module doc). `base`: the SimBallTracker it wraps
    (its timing, noise and latency are kept exactly)."""

    FORWARD = ("sigma0", "k", "latency", "period", "head", "max_range", "pending", "next_capture")

    def __init__(self, tw, base, fk: Optional[HeadFK] = None, sync_s: float = 0.0, edge_px: float = EDGE_PX):
        self.tw, self.base = tw, base
        self.fk = fk or HeadFK(tw.robot, tw.table)
        self.sync_s, self.edge_px = float(sync_s), float(edge_px)
        self.hist: List[Tuple[float, np.ndarray]] = []  # (robot time, head joints) per control tick
        self.stats = {"incoming": 0, "incoming_seen": 0, "near": 0, "near_seen": 0, "frames": 0, "seen": 0}
        self.obs_err: List[Tuple[float, float]] = []  # (head speed rad/s, |obs - truth| m) per seen incoming frame
        self.true_track: List[Tuple[int, float, np.ndarray]] = []  # (ball index, time, true position) while in play
        self._last_p: Optional[Tuple[float, np.ndarray]] = None

    def __getattr__(self, k):  # SimBallTracker's own attributes (only reached for names this object lacks)
        if k == "base":
            raise AttributeError(k)
        return getattr(self.base, k)

    def __setattr__(self, k, v):
        if k in self.FORWARD and "base" in self.__dict__:
            setattr(self.base, k, v)
        else:
            object.__setattr__(self, k, v)

    def _note_joints(self) -> None:
        t = float(self.tw.robot.now())
        if not self.hist or t > self.hist[-1][0]:
            self.hist.append((t, np.array(self.tw.robot.joint_positions(list(HEAD_JOINTS)), float)))
            if len(self.hist) > HIST_KEEP:
                del self.hist[: HIST_KEEP // 2]

    def joints_at(self, t: float) -> Dict[str, float]:
        """The head joints at robot time t, linear between control ticks (held outside the record)."""
        h = self.hist
        if not h:
            return dict(zip(HEAD_JOINTS, self.tw.robot.joint_positions(list(HEAD_JOINTS))))
        i = bisect_left([x[0] for x in h], t)
        if i <= 0:
            q = h[0][1]
        elif i >= len(h):
            q = h[-1][1]
        else:
            (t0, q0), (t1, q1) = h[i - 1], h[i]
            q = q0 + (q1 - q0) * (t - t0) / max(t1 - t0, 1e-9)
        return dict(zip(HEAD_JOINTS, (float(x) for x in q)))

    def capture(self, now: float) -> None:
        b = self.base
        self._note_joints()
        if b.next_capture is None:
            b.next_capture = now + b.rng.uniform(0, b.period)
        while now >= b.next_capture:
            tc = b.next_capture
            p = np.asarray(b.truth(), float)
            k = len(self.tw.truths) - 1
            vel = None
            if self._last_p is not None and tc > self._last_p[0]:
                vel = (p - self._last_p[1]) / (tc - self._last_p[0])
            self._last_p = (tc, p)
            if k >= 0 and p[2] > -0.3:
                self.true_track.append((k, float(tc), p.copy()))
            r = float(np.linalg.norm(p - b.head))
            q_true = self.joints_at(tc)
            T_true = self.fk.head_T(q_true)
            seen = r <= b.max_range and p[2] > -0.05 and self.fk.in_both(p, T_true, self.edge_px)
            incoming = vel is not None and vel[0] < FLIGHT_VX and FLIGHT_X_END < p[0] < TABLE_X + 0.5 and p[2] > -0.3
            self.stats["frames"] += 1
            self.stats["seen"] += int(seen)
            if incoming:
                self.stats["incoming"] += 1
                self.stats["incoming_seen"] += int(seen)
                if p[0] < NEAR_X:
                    self.stats["near"] += 1
                    self.stats["near_seen"] += int(seen)
            if seen:
                s = b.sigma0 + b.k * r * r
                p_obs = p
                if self.sync_s:  # the robot turns the stereo point into the table with the joints read sync_s off
                    T_bel = self.fk.head_T(self.joints_at(tc - self.sync_s))
                    p_obs = (T_bel @ np.linalg.inv(T_true) @ np.append(p, 1.0))[:3]
                if incoming:
                    q_prev = self.joints_at(tc - 0.01)
                    w = math.hypot(q_true[HEAD_YAW] - q_prev[HEAD_YAW], q_true[HEAD_PITCH] - q_prev[HEAD_PITCH]) / 0.01
                    self.obs_err.append((w, float(np.linalg.norm(p_obs - p))))
                b.pending.append(BallObservation(stamp_s=tc, pos_table_m=p_obs + b.rng.normal(0, s, 3),
                                                 cov_m2=np.eye(3) * s * s, confidence=0.95, source="sim"))
            b.next_capture += b.period

    def poll(self, now: float) -> List[BallObservation]:
        return self.base.poll(now)

    def summary(self) -> dict:
        s = self.stats
        e = np.array(self.obs_err) if self.obs_err else np.zeros((0, 2))
        moving = e[e[:, 0] > 0.2, 1] if len(e) else np.zeros(0)
        return {**s, "incoming_in_view": round(s["incoming_seen"] / max(1, s["incoming"]), 4),
                "near_in_view": round(s["near_seen"] / max(1, s["near"]), 4), "sync_ms": self.sync_s * 1e3,
                "sync_err_mm_p90_head_moving": round(float(np.percentile(moving, 90)) * 1e3, 2) if len(moving) else None,
                "head_moving_frames": int(len(moving))}


class ContactProbe:
    """Read-only: each ball's last accepted plan (contact time, aim point) against the true ball at that time ->
    the prediction error at contact. Wraps rally.planner / rally.refine (install after them)."""

    def __init__(self, tw, fov: FovTracker):
        self.tw, self.fov = tw, fov
        self.last: Dict[int, Tuple[float, float, np.ndarray]] = {}  # ball -> (made at, t_contact, p)

    def install(self) -> "ContactProbe":
        r = self.tw.rally
        planner0, refine0 = r.planner, getattr(r, "refine", None)

        def planner(rally, ekf, now, lim, lag, bounced=False, q0=None):
            plan, why = planner0(rally, ekf, now, lim, lag, bounced=bounced, q0=q0)
            self._note(now, plan)
            return plan, why

        def refine(rally, ekf, now, lim, plan, off):
            new = refine0(rally, ekf, now, lim, plan, off)
            self._note(now, new)
            return new

        r.planner = planner
        if refine0 is not None:
            r.refine = refine
        return self

    def _note(self, now, plan) -> None:
        if plan is not None:
            self.last[len(self.tw.truths) - 1] = (float(now), float(plan.t_contact), np.array(plan.p, float))

    def errors(self) -> List[dict]:
        by_ball: Dict[int, List[Tuple[float, np.ndarray]]] = {}
        for k, t, p in self.fov.true_track:
            by_ball.setdefault(k, []).append((t, p))
        out = []
        for k, (made, tc, p) in sorted(self.last.items()):
            tr = by_ball.get(k)
            if not tr:
                continue
            ts = np.array([x[0] for x in tr])
            i = int(np.argmin(np.abs(ts - tc)))
            if abs(ts[i] - tc) > 0.04:  # the ball was no longer in play then (a short flight / dead ball)
                continue
            out.append({"ball": k, "err_m": round(float(np.linalg.norm(tr[i][1] - p)), 4), "age_s": round(tc - made, 3)})
        return out


class HeadAim:
    """Where the head should look and how fast it may get there: the ball `lead` s ahead and the predicted contact
    point both in view; joints from a Gauss-Newton on the left camera's centre ray; a velocity / acceleration limiter.
    Pure geometry over a `HeadFK`-like object (head_T(joints), rig): the same code drives the twin and would drive the
    robot's head stream (runbook)."""

    def __init__(self, fk, home: Dict[str, float], vmax: float, amax: float, lo: Dict[str, float], hi: Dict[str, float]):
        self.fk, self.home = fk, dict(home)
        self.vmax, self.amax = float(vmax), float(amax)
        self.lo, self.hi = lo, hi
        self.cmd = {HEAD_YAW: home[HEAD_YAW], HEAD_PITCH: home[HEAD_PITCH]}
        self.vel = {HEAD_YAW: 0.0, HEAD_PITCH: 0.0}
        self.target = dict(self.cmd)
        cam = fk.rig.left
        self.half_view = VIEW_HALF_USE * min(math.atan(cam.size[0] / 2 / cam.fx), math.atan(cam.size[1] / 2 / cam.fy))

    def _cam(self, q: Dict[str, float]) -> np.ndarray:
        return self.fk.head_T({**self.home, **q}) @ self.fk.rig.left.T_head

    def joints_for(self, p_table: np.ndarray, q0: Dict[str, float]) -> Dict[str, float]:
        """Head yaw / pitch that put p on the left camera's optical axis (from q0; clipped to the limits)."""
        q = dict(q0)
        p = np.asarray(p_table, float)

        def res(qq):
            T = self._cam(qq)
            pc = T[:3, :3].T @ (p - T[:3, 3])
            return np.array([pc[0], pc[1]]) / max(pc[2], 0.05)

        for _ in range(AIM_ITERS):
            r0 = res(q)
            if float(np.abs(r0).max()) < 1e-3:
                break
            J = np.zeros((2, 2))
            for c, j in enumerate((HEAD_YAW, HEAD_PITCH)):
                dq = dict(q)
                dq[j] += AIM_FD
                J[:, c] = (res(dq) - r0) / AIM_FD
            step = -np.linalg.lstsq(J, r0, rcond=None)[0]
            q[HEAD_YAW] = float(np.clip(q[HEAD_YAW] + step[0], self.lo[HEAD_YAW], self.hi[HEAD_YAW]))
            q[HEAD_PITCH] = float(np.clip(q[HEAD_PITCH] + step[1], self.lo[HEAD_PITCH], self.hi[HEAD_PITCH]))
        return q

    def aim_point(self, p_ball: np.ndarray, p_contact: Optional[np.ndarray]) -> np.ndarray:
        """A point whose direction from the camera keeps both in view: the bisector, or (too far apart) the direction
        `half_view` from the ball toward the contact point."""
        if p_contact is None:
            return np.asarray(p_ball, float)
        o = self._cam(self.cmd)[:3, 3]
        d1, d2 = np.asarray(p_ball, float) - o, np.asarray(p_contact, float) - o
        r1 = float(np.linalg.norm(d1))
        u1, u2 = d1 / r1, d2 / np.linalg.norm(d2)
        ang = math.acos(float(np.clip(u1 @ u2, -1, 1)))
        if ang <= 2 * self.half_view:
            u = u1 + u2
        else:  # rotate from the ball's direction toward the contact's by half_view
            perp = u2 - (u1 @ u2) * u1
            perp /= max(np.linalg.norm(perp), 1e-9)
            u = math.cos(self.half_view) * u1 + math.sin(self.half_view) * perp
        return o + r1 * u / np.linalg.norm(u)

    def step(self, dt: float) -> Dict[str, float]:
        """One command period toward `target` under vmax / amax (stops on the target, no overshoot)."""
        for j in (HEAD_YAW, HEAD_PITCH):
            e = self.target[j] - self.cmd[j]
            h = 0.5 * self.amax * dt  # the discrete-time stopping speed (stops on e braking at amax, period dt)
            v_stop = math.copysign(min(self.vmax, math.sqrt(h * h + 2.0 * self.amax * abs(e)) - h), e)
            dv = self.amax * dt
            v = self.vel[j] + float(np.clip(v_stop - self.vel[j], -dv, dv))
            if abs(e) < abs(v) * dt and abs(e / dt - self.vel[j]) <= dv:  # lands on the target within amax
                v = e / dt
            self.vel[j] = v
            self.cmd[j] = float(np.clip(self.cmd[j] + v * dt, self.lo[j], self.hi[j]))
        return dict(self.cmd)


def head_range(profile) -> Tuple[Dict[str, float], Dict[str, float]]:
    """The head yaw / pitch range a command may use: the safe range inside the vendor's own head range
    (safety_rules.max_position), 0.01 rad in from each end."""
    lo, hi = {}, {}
    for j in (HEAD_YAW, HEAD_PITCH):
        a, b = profile.safe_range(j)
        mp = (profile.safety_rules.max_position or {}).get(j)
        if mp is not None:
            a, b = max(a, mp[0]), min(b, mp[1])
        lo[j], hi[j] = a + 0.01, b - 0.01
    return lo, hi


class HeadTracker:
    """TWIN (flag `rally_eval --head lead`): the head follows the ball with the rally's EKF (module doc). Waits at
    `home` with no ball; aims at the ball `lead` s ahead and the predicted contact while it comes; after our contact it
    follows the return, and goes back home once the ball is past the net."""

    def __init__(self, tw, fk: HeadFK, home: Dict[str, float], lead: float, vmax: float, amax: float,
                 contact_x: float):
        lo, hi = head_range(tw.robot.profile)
        self.tw, self.lead, self.contact_x = tw, float(lead), float(contact_x)
        self.aim = HeadAim(fk, home, vmax, amax, lo, hi)
        self.cost: List[float] = []
        self.modes: Dict[str, int] = {}
        self.peak_v = 0.0

    def _targets(self, now: float) -> Tuple[str, Optional[np.ndarray], Optional[np.ndarray]]:
        ekf = getattr(self.tw.rally, "live_ekf", None)
        if ekf is None or not getattr(ekf, "live", False):
            return "home", None, None
        x, v = np.asarray(ekf.x[:3], float), np.asarray(ekf.x[3:6], float)
        p_lead, _ = ekf.state_at(now + self.lead)
        if v[0] < FLIGHT_VX and x[0] > self.contact_x:  # coming: the contact point is where it crosses contact_x
            t_c = (self.contact_x - x[0]) / v[0]
            p_c, _ = ekf.state_at(now + min(max(t_c, 0.0), 1.5))
            return "incoming", np.asarray(p_lead, float), np.asarray(p_c, float)
        if v[0] > 0.3 and x[0] < 0.3:  # our return on its way out: watch it over the net
            return "outgoing", np.asarray(p_lead, float), None
        return "home", None, None

    def __call__(self, now: float, dt: float) -> Dict[str, float]:
        t0 = time.perf_counter()
        mode, p1, p2 = self._targets(now)
        self.modes[mode] = self.modes.get(mode, 0) + 1
        if mode == "home":
            self.aim.target = {j: self.aim.home[j] for j in (HEAD_YAW, HEAD_PITCH)}
        else:
            self.aim.target = self.aim.joints_for(self.aim.aim_point(p1, p2), self.aim.target)
        self.cost.append((time.perf_counter() - t0) * 1e6)
        q = self.aim.step(dt)
        self.peak_v = max(self.peak_v, max(abs(v) for v in self.aim.vel.values()))
        return q

    def install(self) -> "HeadTracker":
        """The head with every arm servo tick (the twin's one servo path; every step checked by SimRobot.servo)."""
        robot, arm = self.tw.robot, set(self.tw.rally.names)
        orig = robot.servo
        dt = 1.0 / robot.profile.control.joint_servo_rate_hz

        def servo(names, values):
            names = list(names)
            if set(names) >= arm and HEAD_YAW not in names:
                q = self(robot.now(), dt)
                return orig(names + [HEAD_YAW, HEAD_PITCH], list(values) + [q[HEAD_YAW], q[HEAD_PITCH]])
            return orig(names, values)

        robot.servo = servo
        return self

    def summary(self) -> dict:
        c = np.array(self.cost) if self.cost else np.zeros(1)
        return {"modes": self.modes, "cost_us_median": round(float(np.median(c)), 1),
                "cost_us_p99": round(float(np.percentile(c, 99)), 1), "peak_head_vel_rad_s": round(self.peak_v, 3),
                "vmax": self.aim.vmax, "amax": self.aim.amax, "lead_s": self.lead}


def head_limits(profile, arm_cap: float) -> Tuple[float, float]:
    """(vmax, amax) for the head: the vendor head model's (profile gesture_envelope via vendor_joint_limits: 2.5 rad/s,
    40 rad/s^2), under the twin's arm cap (its servo checks every joint against that cap)."""
    from roplay.embodiment.profile import vendor_joint_limits

    lim = vendor_joint_limits(profile).get(HEAD_YAW)
    if lim is None:
        raise ValueError("the profile has no vendor head limits (gesture_envelope): the head tracker needs them")
    return min(float(lim.vel_rad_s), 0.95 * arm_cap), float(lim.accel_rad_s2)


def install_view(tw, mode: str, sync_s: float = 0.0, lead: Optional[float] = None, cap: float = 1.5,
                 vmax: Optional[float] = None, body_lag: Optional[bool] = None, rig=None) -> dict:
    """rally_eval's hook: the FOV tracker (always), the contact probe, and with mode "lead" the head tracker, which
    starts from (and returns to) the head's pose now. Returns {"fov", "probe", "tracker"}. Install after the planner
    (the probe wraps it). rig: the head stereo (default stereo_sim.sim_rig, the assumed lens)."""
    fk = HeadFK(tw.robot, tw.table, rig)
    fov = FovTracker(tw, tw.tracker, fk, sync_s=sync_s)
    tw.tracker = tw.rally.tracker = fov
    out = {"fov": fov, "probe": ContactProbe(tw, fov).install(), "tracker": None}
    if body_lag if body_lag is not None else mode == "lead":  # the head's 0.105 s / the torso's 0.15 s dead time
        tw.robot.use_measured_body_response()
    if mode == "lead":
        from roplay.rally import rally_play as rp
        from roplay.sim.g2_model import HEAD_DELAY_PROBE_S

        q_r = rp.ready_pose(tw.rally)
        contact_x = float(tw.table.to_table(tw.kin.fk(q_r)[0])[0])  # the ready blade's x: contacts are near it
        home = dict(zip(HEAD_JOINTS, tw.robot.joint_positions(list(HEAD_JOINTS))))
        v_lim, amax = head_limits(tw.robot.profile, cap)
        vmax = v_lim if vmax is None else min(v_lim, float(vmax))  # e.g. 0.3: the robot's head rule today
        lead_s = HEAD_DELAY_PROBE_S + tw.cfg.pipeline_latency_s if lead is None else float(lead)
        out["tracker"] = HeadTracker(tw, fk, home, lead_s, vmax, amax, contact_x).install()
    return out
