"""A learned residual on the low-cap planner's stroke (roplay.rally.lowcap): small corrections to the contact the
planner chose -- timing, contact point, face tilt, push speed -- that then go through the planner's own stroke
builder (`LowCapStroke._build`) and the same `swing.check_plan` as every stroke (TWIN ONLY, offline study:
docs/research/stroke_learning_warp.md).

Nothing here changes a safety check. The residual only moves the planner's *target* (where / when / how fast the
blade should be at contact); the stroke that results is built by the planner, checked by `check_plan` (the gate
with FAST_MARGIN every 5 ms, the position rules, the body gap, a stop from contact), commanded by
`rally_play.Drive` under the cap and refused by `SimRobot.servo` like any other. If the modified stroke cannot be
built or fails the check, the planner's own stroke is used (`fallback`).

Action a in [-1, 1]^7 (scaled here, the same on the GPU trainer and the CPU twin):

    a[0]     contact time shift, +-DT_MAX s
    a[1:4]   blade contact point shift (table frame), +-DP_MAX m
    a[4:6]   face tilt (the normal's change along two directions across the face), +-TILT_MAX rad
    a[6]     push speed: the contact joint velocity scaled by exp(LOGS_MAX * a[6]), kept under the planner's
             own bound (plan_use x the plan's joint speed)

The pose change is one damped least-squares step on the blade's position + normal Jacobian at the planner's
contact pose (the residual is small: a nudge, not a new solve).

Observation (36 numbers, `obs_of`): the planner's choice at plan time -- predicted contact point, ball velocity and
spin there, face normal, planned blade velocity, joint velocity and pose at contact, lead time, predicted
landing, whether the arm is moving (a re-plan), the chain flag and the cap.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Dict, List, Optional

import numpy as np

DT_MAX = 0.03
DP_MAX = 0.03
TILT_MAX = 0.15
LOGS_MAX = 0.25
N_ACT = 7
N_OBS = 36


def obs_of(ch, t_go: float, state, cap: float, normal: np.ndarray, chain: bool, replan: bool) -> np.ndarray:
    """The policy's input for one planner choice (lowcap.Choice) about to be built into a stroke."""
    q0, v0, _ = state
    o = np.concatenate([
        np.asarray(ch.p_ball, float) - np.array([-1.6, 0.0, 0.2]),
        np.asarray(ch.v_ball, float) / 5.0,
        np.asarray(ch.w_ball, float) / 100.0,
        np.asarray(normal, float),
        np.asarray(ch.u, float) / 2.0,
        np.asarray(ch.dq, float) / max(cap, 1e-6),
        np.array([ch.q_hit[j] for j in ch.q_hit], float),
        [(ch.t_c - t_go) - 0.4],
        (np.asarray(ch.land, float)[:2] - np.array([0.75, 0.0])),
        [float(np.abs(v0).max()) / max(cap, 1e-6)],
        [1.0 if chain else 0.0, 1.0 if replan else 0.0, cap / 2.0],
    ])
    assert o.shape == (N_OBS,), o.shape
    return o.astype(np.float32)


def _perp_basis(n: np.ndarray) -> np.ndarray:
    a = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1)
    return np.stack([e1, np.cross(n, e1)])


def jacobian(kin, table, q_hit: Dict[str, float]):
    """(Jp (3, 7), Jn (3, 7)) of the blade centre / face normal in the table frame at q_hit."""
    from roplay.rally.block import task_jacobian

    Jp, Jn, _, _ = task_jacobian(kin, table, dict(q_hit))
    return Jp, Jn


LIMIT_ROOM = 0.03  # rad: a joint the nudge would bring this close to its safe range's edge is locked


def modify(ch, a: np.ndarray, normal: np.ndarray, J, vmax: float, profile=None):
    """The planner's choice `ch` (lowcap.Choice) with the residual `a` applied (a new Choice; `ch` untouched).
    vmax: the planner's own bound on the contact joint speed (plan_use x Limits.vel). profile: joints the step
    would push within LIMIT_ROOM of their safe range (or over a sum rule) are locked and the step re-solved with
    the others (the planner's contact poses often sit on a limit); the stroke is checked by check_plan anyway."""
    from roplay.robot.safety import position_violations

    a = np.clip(np.asarray(a, float), -1.0, 1.0)
    Jp, Jn = J
    names = list(ch.q_hit)
    n = np.asarray(normal, float)
    E = _perp_basis(n)
    A = np.vstack([Jp, E @ Jn])  # (5, 7)
    b = np.concatenate([DP_MAX * a[1:4], TILT_MAX * a[4:6]])
    lam = 1e-4
    q0 = np.array([ch.q_hit[j] for j in names])
    free = np.ones(len(names), bool)
    for _ in range(4):
        Af = A * free
        dq_pose = Af.T @ np.linalg.solve(Af @ Af.T + lam * np.eye(5), b)
        q = q0 + dq_pose
        if profile is None:
            break
        lock = np.zeros(len(names), bool)
        for i, j in enumerate(names):
            lo, hi = profile.safe_range(j)
            if (dq_pose[i] > 0 and q[i] > hi - LIMIT_ROOM) or (dq_pose[i] < 0 and q[i] < lo + LIMIT_ROOM):
                lock[i] = True
        qd = dict(zip(names, q.tolist()))
        for rule in profile.safety_rules.sum_abs_max:
            if all(j in qd for j in rule.joints) and sum(abs(qd[j]) for j in rule.joints) > rule.max - LIMIT_ROOM:
                for j in rule.joints:
                    i = names.index(j)
                    if abs(q[i]) > abs(q0[i]):
                        lock[i] = True
        lock &= free
        if not lock.any():
            break
        free &= ~lock
    if profile is not None and position_violations(profile, dict(zip(names, q.tolist()))):
        q = q0  # (no room at all: the pose stays the planner's; timing / speed still apply)
    dq = np.asarray(ch.dq, float) * math.exp(LOGS_MAX * a[6])
    m = float(np.abs(dq).max())
    if m > vmax:
        dq = dq * (vmax / m)
    u = Jp @ dq
    return dataclasses.replace(ch, t_c=float(ch.t_c + DT_MAX * a[0]), q_hit=dict(zip(names, q.tolist())), dq=dq, u=u)


# --- the policy (numpy forward of the trainer's MLP: tanh hidden layers, tanh-squashed mean) ----------
class ResidualPolicy:
    def __init__(self, weights: Dict[str, np.ndarray]):
        self.W = [np.asarray(weights[f"W{i}"], np.float64) for i in range(len([k for k in weights if k.startswith("W")]))]
        self.b = [np.asarray(weights[f"b{i}"], np.float64) for i in range(len(self.W))]
        self.mu = np.asarray(weights["obs_mu"], np.float64)
        self.sd = np.asarray(weights["obs_sd"], np.float64)
        self.scale = float(np.asarray(weights.get("act_scale", 1.0)))

    @classmethod
    def load(cls, path) -> "ResidualPolicy":
        z = np.load(path)
        return cls({k: z[k] for k in z.files})

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = (np.asarray(obs, np.float64) - self.mu) / self.sd
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.tanh(x)
        return np.tanh(x) * self.scale


class ConstantPolicy:
    """The same residual for every stroke (a bias correction; the trainer's first baseline)."""

    def __init__(self, a):
        self.a = np.asarray(a, float)

    def __call__(self, obs):
        return self.a


RESIDUAL_SCOPES = ("all", "accepted", "final")


def install(lc, policy, log: Optional[List[dict]] = None, scope: str = "all"):
    """Put `policy` between the low-cap planner's choice and its stroke builder. Returns `lc`; lc.residual_stats
    counts what happened, lc.residual_ms what it cost.

    scope "all" (12-08): every build try: the choice is modified, built by the planner and checked by `check_plan`
      here; if either fails, the planner's own stroke is built instead (and `_plan` checks that one as always). This
      also tries the residual on the many choices the planner itself cannot build (no time), at a planning cost.
    scope "accepted" (12-14): the planner builds its own stroke first; only when that succeeds is the residual tried
      (modified, built, `check_plan`), and the planner's own stroke stands if it is refused. This is what the GPU
      trainer learns on (the planner's accepted plan, modified), at a fraction of the planning time.
    scope "final" (12-14): once per planner call, on the plan it returns (fully accepted by `_plan`): modified, built,
      `check_plan` + the planner's reach rule; the planner's plan stands if refused. One extra build + check per plan:
      the cheapest, and exactly the GPU trainer's semantics (the last accepted plan, modified)."""
    import time

    from roplay.rally.lowcap import plan_reach
    from roplay.rally.swing import check_plan

    if scope not in RESIDUAL_SCOPES:
        raise ValueError(f"residual scope {scope!r} not in {RESIDUAL_SCOPES}")
    build0 = lc._build
    lc.residual_stats = {}
    # 12-14: what the residual adds to each build's compute (ms): the policy's forward pass, and all of it (forward,
    # the pose step, the extra build + check_plan; not the planner's own build)
    lc.residual_ms = {"policy": [], "added": []}
    r = lc.rally

    def note(k):
        lc.residual_stats[k] = lc.residual_stats.get(k, 0) + 1

    def residual(ch, t_go, state, lim, pre, shaped, kw):
        """(the residual's checked plan or None, why), its time logged."""
        t0 = time.perf_counter()
        cap = float(r.robot.profile.control.max_joint_vel_rad_s)
        n = lc._normal(ch)
        o = obs_of(ch, t_go, state, cap, n, bool(kw.get("chain")), pre is not None)
        a = np.asarray(policy(o), float)
        lc.residual_ms["policy"].append((time.perf_counter() - t0) * 1e3)
        ch2 = modify(ch, a, n, jacobian(r.kin, r.table, ch.q_hit), lim.vel * lc.plan_use, r.kin.profile)
        plan, why = build0(ch2, t_go, state, lim, pre, shaped, **kw)
        ok = False
        if plan is not None:
            g = check_plan(plan, r, lim)
            ok = g.ok
            note("residual stroke" if ok else "fallback: check_plan " + g.reason)
        else:
            note("fallback: build " + why[:40])
        if log is not None:
            log.append({"t_c": round(ch.t_c, 3), "a": np.round(a, 3).tolist(), "used": ok})
        lc.residual_ms["added"].append((time.perf_counter() - t0) * 1e3)
        return (plan if ok else None), why

    pending = {}

    def build(ch, t_go, state, lim, pre=None, shaped=False, **kw):
        if scope == "final":  # remember the last stroke built: the one `_plan` returns is the last that built
            out = build0(ch, t_go, state, lim, pre, shaped, **kw)
            pending.clear()
            if out[0] is not None:
                pending.update(args=(ch, t_go, state, lim, pre, shaped, kw), plan=out[0])
            return out
        if scope == "accepted":
            own = build0(ch, t_go, state, lim, pre, shaped, **kw)
            if own[0] is None:
                return own
            plan, why = residual(ch, t_go, state, lim, pre, shaped, kw)
            return (plan, why) if plan is not None else own
        plan, why = residual(ch, t_go, state, lim, pre, shaped, kw)
        if plan is not None:
            return plan, why
        return build0(ch, t_go, state, lim, pre, shaped, **kw)

    plan0 = lc._plan

    def plan_(*args, **kw):  # 12-14: the residual's added compute summed over each planner call's builds
        k = len(lc.residual_ms["added"])
        pending.clear()
        out = plan0(*args, **kw)
        if scope == "final" and out[0] is not None and pending.get("plan") is out[0]:
            ch, t_go, state, lim, pre, shaped, kw2 = pending["args"]
            plan, why = residual(ch, t_go, state, lim, pre, shaped, kw2)
            if plan is not None and getattr(r, "reach_limit_m", None) is not None and plan_reach(plan, r) > r.reach_limit_m:
                note("fallback: reach")
                plan = None
            if plan is not None:
                out = (plan, out[1])
        lc.residual_ms.setdefault("per_plan", []).append(float(sum(lc.residual_ms["added"][k:])))
        return out

    lc._build, lc._plan = build, plan_
    return lc


# --- recording (CPU twin -> the Warp trainer's stroke bank) -------------------------------------------
# servo ticks of target history kept before each launch: covers the longest arm dead time (arm_dyn
# ARM_RESPONSE_FAST_1208, 70 ms) plus the dead-time randomisation (stroke_learn: +-10 ms common, 3 ms per joint)
# at 10 ms ticks
TGT_PRE = 10


class Recorder:
    """Read-only hooks on a RallyTwin + LowCapStroke: every servo tick's arm state and command, every launch, and
    every accepted plan's builder arguments. `balls()` assembles one record per incoming ball."""

    def __init__(self, tw, lc):
        self.tw, self.lc = tw, lc
        m = tw.robot.m
        self.joints = list(tw.kin.joints)
        self.qadr = [m.jnt_qposadr[m.joint(j).id] for j in self.joints]
        self.dadr = [m.jnt_dofadr[m.joint(j).id] for j in self.joints]
        self.acts = [m.actuator(j).id for j in self.joints]
        self.t: List[float] = []
        self.q: List[np.ndarray] = []
        self.qd: List[np.ndarray] = []
        self.ctrl: List[np.ndarray] = []
        # 12-14: the servo targets as sent (before the twin's arm dead time, --arm-response): the GPU env replays these
        # through its own per-joint dead time (warp_stroke_env DeadTime), so the dead time can be randomised
        self.tgt: List[np.ndarray] = []
        self.launches: List[tuple] = []  # (tick index, truth index)
        self.plans: List[dict] = []
        self._pending = None
        r = tw.rally
        tick0 = r.on_tick

        def on_tick(now):
            d = tw.robot.d
            self.t.append(float(now))
            self.q.append(d.qpos[self.qadr].copy())
            self.qd.append(d.qvel[self.dadr].copy())
            self.ctrl.append(d.ctrl[self.acts].copy())
            self.tgt.append(np.array(tw.robot.commanded_positions(self.joints), float))
            tick0(now)

        r.on_tick = on_tick
        hit0 = tw._hit

        def hit(zone_target):
            # a serve launches before this tick's ball step; a rally re-hit (RallyTwin._rally_person) after it: that
            # ball's first flight is in the next tick (delay 1)
            late = tw.scene.now() + tw.offset >= tw.robot.now() - 1e-6
            hit0(zone_target)
            self.launches.append((len(self.t) - 1, len(tw.truths) - 1, int(late)))

        tw._hit = hit
        build0, plan0 = lc._build, lc._plan

        def build(ch, t_go, state, lim, pre=None, shaped=False, **kw):
            plan, why = build0(ch, t_go, state, lim, pre, shaped, **kw)
            self._pending = None if plan is None else dict(
                ch=ch, t_go=float(t_go), state=tuple(np.asarray(x, float).copy() for x in state), lim=(lim.vel, lim.acc, lim.jerk),
                replan=pre is not None, shaped=bool(shaped), chain=bool(kw.get("chain")), plan_use=lc.plan_use,
                normal=np.asarray(lc._normal(ch), float).copy())
            return plan, why

        def plan_(ekf, now, lim, lead, bounced, state, t_go, pre=None):
            plan, why = plan0(ekf, now, lim, lead, bounced, state, t_go, pre)
            if plan is not None and self._pending is not None:
                self.plans.append(dict(self._pending, tick=len(self.t) - 1, now=float(now)))
            self._pending = None
            return plan, why

        lc._build, lc._plan = build, plan_

    def balls(self, horizon: int = 190) -> List[dict]:
        """One dict per launch: start state (end of the tick before the launch), the next `horizon` commands, the
        last accepted plan for this ball (or None), and what the CPU physics said (touched / returned)."""
        from roplay.rally.metrics import ball_rows  # noqa: F401  (same rule, below)

        tw = self.tw
        T = np.array(self.t)
        out = []
        for i, (k, ti, late) in enumerate(self.launches):
            if k < 1 or k + horizon > len(T):
                continue
            seg = T[k - 1:k + horizon]
            if np.max(np.abs(np.diff(seg) - 0.01)) > 1e-6:  # ticks must be contiguous
                continue
            tr = tw.truths[ti]
            s = tr.shot
            nxt = self.launches[i + 1][0] if i + 1 < len(self.launches) else len(T)
            mine = [p for p in self.plans if k <= p["tick"] < nxt and (tr.paddle_contact is None or p["now"] < tr.contact_t)]
            hit = tr.paddle_contact is not None
            ret = hit and any(g == "table_top" and t > tr.contact_t and x > 0 for t, g, x in tr.touch_x)
            land = next(((t, x) for t, g, x in tr.touch_x if g == "table_top" and hit and t > tr.contact_t), None)
            out.append(dict(
                kind=s.kind, delay=late, pos=np.asarray(s.start, float), vel=np.asarray(s.vel, float),
                spin=np.zeros(3) if s.spin is None else np.asarray(s.spin, float),
                t0=float(T[k - 1]), q0=self.q[k - 1], qd0=self.qd[k - 1], c0=self.ctrl[k - 1],
                t=T[k:k + horizon].copy(), cmd=np.array(self.ctrl[k:k + horizon]),
                q=np.array(self.q[k:k + horizon]),  # run 8: the measured joints too (shadow_swings' loads)
                # 12-14: targets as sent, TGT_PRE ticks before the launch tick on (the dead time's history)
                tgt=np.array(self.tgt[max(0, k - TGT_PRE):k + horizon]), tgt_pre=min(TGT_PRE, k),
                plan=mine[-1] if mine else None, n_plans=len(mine),
                cpu=dict(touched=bool(hit), returned=bool(ret), contact_t=float(tr.contact_t) if hit else None,
                         counted=s.kind not in ("net", "long"), land_t=None if land is None else float(land[0]),
                         touches=[(round(float(t) - float(T[k - 1]), 4), g, round(float(x), 3)) for t, g, x in tr.touch_x])))
        return out


# --- the same twin + planner rally_eval builds (natural_chain / before configs), for the Warp env and the rebuilder
NAT = "docs/research/ping_pong_natural_1207"
P2 = "docs/research/ping_pong_run2_1206/ready_p2_c1.0.json"


def make_lowcap(cap: float, config: str = "natural_chain", seed: int = 0):
    """(RallyTwin, LowCapStroke) set up as `scripts/rally_eval.py --mode lowcap` does for run 5's natural_chain
    config (stance, stand back 0.764 m, IK prior, natural ready pose, chain) or run 4's `before`; spin predictor,
    published contact, spread 0.15. TWIN ONLY (cap is a twin parameter; 0.3 = the profile, untouched)."""
    import json
    from pathlib import Path

    import roplay.rally.rally_play as rp
    from roplay.rally import ball_physics as bp
    from roplay.rally.lowcap import LowCapStroke
    from roplay.rally.swing_lib import SwingLibrary
    from roplay.rally.twin import RallyTwin

    root = Path(__file__).resolve().parents[2]
    natural = config.startswith("natural")
    posture = None
    if natural:
        from roplay.embodiment.profile import load_profile
        from roplay.rally.natural import stance_posture

        posture = stance_posture(load_profile("agibot_g2_omnipicker"))
    tw = RallyTwin(seed=seed, vel_override=None if cap <= 0.3 + 1e-9 else cap, stand_name="rally_stand", contact="published",
                   posture=posture, standoff=0.764 if natural else None)
    if natural:
        from roplay.rally.natural import use_natural_kin

        use_natural_kin(tw)
    tw.rally_mode, tw.rally_spread = True, 0.15
    r = tw.rally
    r.spin_prior_kind = "dm"
    if natural:
        ready, lib_ready = root / NAT / f"ready_c{cap}.json", root / NAT / "lib_ready.json"
    else:
        ready = root / (P2 if cap <= 1.0 else NAT + "/run4_ready_c2.0.json")
        lib_ready = root / P2
    r._q_rally_ready = {k: float(v) for k, v in json.loads(ready.read_text())["q"].items()}
    q_l = {k: float(v) for k, v in json.loads(lib_ready.read_text())["q"].items()}
    r.swing_lib = SwingLibrary.build_or_load(r, q_l, log=lambda *a: None)
    r.predictor = "spin"
    r.ball_prm = tw.scene.air or bp.BallParams()
    lc = LowCapStroke(r, replan=True, plan_use=0.8).install()
    lc.chain = config.endswith("chain")
    return tw, lc


class Rebuilder:
    """CPU side of the trainer: a recorded ball + a residual action -> the servo commands the twin would have sent.

    The planner's last plan for the ball is rebuilt twice from its recorded arguments (`LowCapStroke._build`): as
    recorded (the base) and with the residual (`modify`). The modified stroke must pass `check_plan`; otherwise the
    action is refused and the recorded commands stand (what `install` does in the CPU twin). The new commands are
    the recorded ones plus the difference of the twin's feedforward (`rally_play.Drive`'s TwinFeedforward) along the
    two plans from the plan's first tick on -- so a zero action gives the recorded commands exactly -- held inside
    the safe range and stepped at most 0.98 x cap per tick as Drive does (ticks that needed it are counted)."""

    def __init__(self, cap: float, config: str = "natural_chain"):
        from roplay.rally.feedforward import derivs
        from roplay.rally.natural import CONTACT_BANDS, RobotSkeleton, features, unnaturalness

        self.tw, self.lc = make_lowcap(cap, config)
        self.r = self.tw.rally
        self.cap = cap
        self.ff = self.r.feedforward
        self.derivs = derivs
        prof = self.r.kin.profile
        self.names = list(self.r.names)
        self.lo = np.array([min(prof.safe_range(j)[1], (prof.safety_rules.max_position or {}).get(j, 9e9)) for j in self.names])
        self.lo = np.array([prof.safe_range(j)[0] for j in self.names])
        self.hi = np.array([min(prof.safe_range(j)[1], (prof.safety_rules.max_position or {}).get(j, 9e9)) for j in self.names])
        self.step = 0.98 * cap / self.r.rate
        self.sk = RobotSkeleton(self.r.kin, self.r.table)
        self._U = lambda q: unnaturalness(features(self.sk.points(q)), CONTACT_BANDS)[0]
        self._cache: Dict[int, tuple] = {}

    def _ffcmd(self, plan, t: float) -> np.ndarray:
        q, qd, qdd = self.derivs(lambda x: plan.at(x, self.names), t, self.names)
        c = self.ff(q, qd, qdd)
        return np.array([c[j] for j in self.names])

    def _base(self, key, rec):
        if key not in self._cache:
            from roplay.rally.swing import Limits

            p = rec["plan"]
            lim = Limits(*p["lim"])
            kw = {"chain": True} if p["chain"] else {}
            plan, why = self.lc._build(p["ch"], p["t_go"], p["state"], lim, None, p["shaped"], **kw)
            J = jacobian(self.r.kin, self.r.table, p["ch"].q_hit)
            k0 = int(np.searchsorted(rec["t"], p["now"] + 1e-6))  # first tick that follows this plan
            ff = None if plan is None else np.array([self._ffcmd(plan, t) for t in rec["t"][k0:]])
            Ub = None if plan is None else self._U(plan.at(p["ch"].t_c, self.names))
            self._cache[key] = (plan, J, k0, ff, Ub, lim, kw)
        return self._cache[key]

    def commands(self, key, rec, a, check: bool = True, horizon: Optional[int] = None):
        """(commands (H, 7), info) for record `rec` (cached under `key`) and action `a`."""
        from roplay.rally.swing import check_plan

        from roplay.sim.warp_stroke_env import pad

        H = horizon or len(rec["cmd"])
        rec = dict(rec, cmd=pad(rec["cmd"], H), t=np.concatenate([rec["t"], rec["t"][-1] + 0.01 * np.arange(1, max(1, H - len(rec["t"]) + 1))])[:max(H, len(rec["t"]))])
        cmd = np.array(rec["cmd"][:H], float)
        info = {"used": False, "why": "", "clip_ticks": 0, "U_base": None, "U": None}
        p = rec["plan"]
        if p is None:
            info["why"] = "no plan"
            return cmd, info
        base, J, k0, ffb, Ub, lim, kw = self._base(key, rec)
        info["U_base"] = info["U"] = Ub
        if base is None:
            info["why"] = "base not rebuilt"
            return cmd, info
        ch2 = modify(p["ch"], a, p.get("normal", self.lc._normal(p["ch"])), J, lim.vel * p.get("plan_use", 0.8), self.r.kin.profile)
        plan, why = self.lc._build(ch2, p["t_go"], p["state"], lim, None, p["shaped"], **kw)
        if plan is None:
            info["why"] = "build: " + why[:40]
            return cmd, info
        if check:
            g = check_plan(plan, self.r, lim)
            if not g.ok:
                info["why"] = "check_plan: " + g.reason
                return cmd, info
        ts = rec["t"][k0:H]
        if len(ts):
            ffm = np.array([self._ffcmd(plan, t) for t in ts])
            cmd[k0:H] += ffm - ffb[:len(ts)]
            prev = np.asarray(rec["cmd"][k0 - 1] if k0 >= 1 else rec["c0"], float)
            n_clip = 0
            for k in range(k0, H):
                c = np.clip(cmd[k], self.lo, self.hi)
                c2 = np.clip(c, prev - self.step, prev + self.step)
                if np.any(np.abs(c2 - cmd[k]) > 1e-9):
                    n_clip += 1
                cmd[k] = prev = c2
            info["clip_ticks"] = n_clip
        info["used"] = True
        info["U"] = self._U(plan.at(ch2.t_c, self.names))
        return cmd, info
