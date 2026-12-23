"""Returns and rallies on the real arm (12-14, step `robot`): the speed gate, the twin base's planner set up on any
Rally (RealG2 or the twin), and the twin's copy of the robot's link-point limit.

Speed (`speed_refusal`). The real path plays at a cap the stop-test evidence covers, or not at all:
- cap <= evidence_ceiling(profile): the fastest passing stop test in the profile (speed_caps.measured_stops, each stop
  <= stop_pass_s; 12-08: 1.0 / 1.5 / 2.0 rad/s stopped in 0.118 / 0.149 / 0.168 s);
- cap > the NEAR cap needs the operator-only session (ROPLAY_OPERATOR_ONLY=1, roplay.robot.speed_policy): RealG2 then
  caps every joint at the session's top class speed (`session_top`, the transit class 1.5) and every link point at
  speed_caps.operator_link_speed_m_s; the cap asked must be within ping pong's own top (`speed_policy.rally_top`:
  speed_caps.rally_top_rad_s, 2.0, user 12-17), and above session_top the play asks RealG2 for it in this process
  (RealG2.use_rally_top), else RealG2 would clip it. No other program's top changes;
- the two-cap governor is not used for play: its clear radius at 1.5 rad/s is ~6.8 m (roplay.robot.speed_cap
  clear_radius_m with the profile's stop numbers), past what the person watch covers (head_depth.WATCH_RADIUS 3.0 m),
  so it would never leave NEAR. The person rule that holds the arm is the rally gate's: no motion while a tracked
  point is within rally.person_reach_m of the shoulder (the person watch, every tick).
Nothing here raises a cap: a faster cap needs a passing stop test entered in the profile (the R2 ramp).

The base (`configure_returns`): the frozen twin base the step's scorecard measures (scripts/rally_scorecard_base.sh,
H3 = H2 + N): the low-cap planner with re-plans, the kinetic chain, partial late re-aims (0.6 / 0.35), the lag-aware
table watch ("window"), the command leading its plan by 85 ms (no model feedforward: RealG2 has none), plans at 0.93
of the cap at 17.4 rad/s^2, the spin predictor with the DeepMind spin prior, run 8's cap-1.5 ready pose (grip B in the
sleeve) re-solved for the arm's body as it stands, its swing library, every paddle corner 5 cm inside the person rule.

Link limit (`use_robot_link_limit`, twin only): RealG2 checks every link point of its MIRROR model (no paddle body)
against the limit in force; the twin's raised-cap runs drop the limit. This puts the robot's exact measure and limit
on a twin, so a twin number says what the robot would do (the rally Drive clips each tick to 0.98 of it).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
# run 8's ready pose for grip B in the TPU sleeve at cap 1.5: the P2 base's one ready pose (rally_scorecard_base.sh)
READY_FILE = ROOT / "docs" / "research" / "ping_pong_run8_1208" / "ready" / "Bsleeve_c1.5.json"
# the morning cap (user 12-13): inside the 12-08 stop tests, the twin base's best cell (gentle 57.3 %, DM 46.0 %)
MORNING_CAP_RAD_S = 1.5
# --- the base's planner numbers (scripts/rally_scorecard_base.sh + rally_eval defaults; one place for the robot) --
PLAN_FRAC = 0.93  # rally_eval --plan-frac default: plans use this share of the cap (the rest: tracking headroom)
ACC_RAD_S2 = 17.4  # --acc 17.4: the H2 base's plan acceleration (the vendor arm model's planning acceleration)
# 12-14 (step returns): the highest plan acceleration the robot command accepts (--acc, an explicit opt-in): what the
# vendor's own gestures already run on this arm (profile gesture_envelope.used: bow_v1, 11 arm joints at 21.1-22.6
# rad/s^2). Twin, link 1.5, 45 ms budget, paired vs 17.4: +2.8 (SE 1.9; gentle +4.0, SE 1.5) -- docs/ping_pong_mvp_plan.md
MAX_PLAY_ACC_RAD_S2 = 22.0
JERK_RAD_S3 = 600.0  # rally_eval --jerk default
PUSH_USE = 0.8  # rally_eval --push-use default: the push's share of the plan speed (headroom for late re-aims)
CORRECT_PARTIAL = (0.6, 0.35)  # N (12-13): a refused late re-aim tried again at these shares of the move
LEAD_S = 0.085  # --lag-comp lead --lead-s default: the command leads the plan (the 12-08 lag fits: 76-100 ms)
TABLE_WATCH = "window"  # --table-watch window: the in-swing table / net backstop judged against the plan's last window
REACH_MARGIN_M = 0.05  # --reach-margin 0.05: plans keep every paddle corner this far inside the person rule
SPIN_PRIOR = "dm"  # --predictor spin --spin-prior dm
TWIN_SPREAD_M = 0.15  # --spread 0.15: the twin person's rally-mode aim spread across the table (twin dry runs)
MAX_HITS = 8  # rally_eval --max-hits default: a rally stops after this many robot hits (the scorecard's rule)
# 12-14 (step returns): the planner's blade Jacobian on the robot (lowcap.JACOBIAN; "analytic" ~5x faster than "fd",
# within 2e-9 of it). Gated alone on the twin scorecard (s3_G0, docs/ping_pong_mvp_plan.md 12-14 returns block)
JACOBIAN = "analytic"
# the ready pose on the robot: re-solved to the file's blade point and face when the arm's body (torso, head, the
# other arm: frozen where they stand) puts it further off than this (the setup's stance tolerance is 2-3 cm)
READY_POS_TOL_M = 0.02
READY_FACE_TOL_DEG = 5.0


def speed_refusal(profile, cap: float, operator_only: bool) -> Optional[str]:
    """Why the real arm may not play at `cap` rad/s (None: it may). Module doc: evidence, session, its top speed."""
    from roplay.embodiment.profile import evidence_ceiling
    from roplay.robot.speed_policy import near_cap, rally_top

    ev = evidence_ceiling(profile)
    if cap > ev + 1e-9:
        stops = ", ".join(f"{c:g}" for c, _m, s in profile.speed_caps.measured_stops
                          if float(s) <= float(profile.speed_caps.stop_pass_s))
        return (f"{cap:g} rad/s is above the stop-test evidence ({ev:g} rad/s; passing stops at {stops or 'none'}): "
                f"run the R2 ramp to {cap:g} with the user present and enter the stop in speed_caps.measured_stops first")
    near = near_cap(profile)
    if cap <= near + 1e-9:
        return None
    if not operator_only:
        return (f"{cap:g} rad/s is above the NEAR cap ({near:g}): start the session with ROPLAY_OPERATOR_ONLY=1 "
                f"(only the operator at the e-stop near the robot; the feeder stays behind the far end line)")
    top = rally_top(profile)
    if cap > top + 1e-9:
        return f"{cap:g} rad/s is above ping pong's operator-only top speed ({top:g}, speed_caps.rally_top_rad_s)"
    return None


def evidence_text(profile) -> str:
    """The stop-test evidence in a few words: the ceiling and each passing stop (cap: stop time)."""
    from roplay.embodiment.profile import evidence_ceiling

    sc = profile.speed_caps
    stops = ", ".join(f"{c:g}: {s:.3f} s" for c, _m, s in sc.measured_stops if float(s) <= float(sc.stop_pass_s))
    return f"ceiling {evidence_ceiling(profile):g} rad/s; stops {stops or 'none'}"


def link_limit(profile, operator_only: bool) -> Optional[float]:
    """The link-point speed limit (m/s) RealG2 enforces for a governor-less play (speed_cap.current_link_limit)."""
    sc = profile.speed_caps
    return sc.operator_link_speed_m_s if operator_only else sc.near_link_speed_m_s


def limits(cap: float, acc: float = ACC_RAD_S2):
    from roplay.rally.swing import Limits

    if not 0 < acc <= MAX_PLAY_ACC_RAD_S2 + 1e-9:
        raise ValueError(f"plan acceleration {acc:g} rad/s^2: (0, {MAX_PLAY_ACC_RAD_S2:g}] (the vendor gestures' own)")
    return Limits(cap * PLAN_FRAC, acc, JERK_RAD_S3)


def _ready_q(ready_file: Path) -> Tuple[Dict[str, float], Dict[str, float], Any, Any]:
    d = json.loads(Path(ready_file).read_text())
    return ({k: float(v) for k, v in d["q"].items()}, {k: float(v) for k, v in d["q_lib"].items()},
            d.get("blade_table"), d.get("face_table"))


def ready_for_robot(rally, q, blade=None, face=None) -> Tuple[Optional[Dict[str, float]], str]:
    """The ready pose `q` for this rally's paddle and the body as it stands: q itself when its blade point and face
    are within READY_POS_TOL_M / READY_FACE_TOL_DEG of `blade` / `face` (table frame; default q's own, under the mount
    rule), else re-solved to them (seeded at q, then the middle zone pose); cleared by the position rules and the gate
    at the swing margin. (None, why) when nothing clears."""
    from roplay.rally import mount
    from roplay.rally.swing import FAST_MARGIN
    from roplay.robot.safety import position_violations

    q_m, note = mount.ready_follows_mount(rally, q, blade, face)
    if q_m is None:
        return None, note
    note = note or ""
    if blade is not None and face is not None:
        p, n = mount.face_table(rally, q_m)
        dp, da = float(np.linalg.norm(p - np.asarray(blade))), mount.face_angle_deg(n, face)
        if dp > READY_POS_TOL_M or da > READY_FACE_TOL_DEG:
            for name, seed in (("its own joints", q_m), ("the middle zone pose", rally.zone_q("middle"))):
                if seed is None:  # pp-robotpath3: no middle zone here
                    continue
                ok, qs, pe, ae, *_ = rally.kin.solve(rally.table.to_base(np.asarray(blade, float)),
                                                     rally.table.dir_to_base(np.asarray(face, float)), seed, rounds=3)
                if ok and not position_violations(rally.kin.profile, qs) and rally.gate.pose(qs, FAST_MARGIN).ok:
                    return qs, (note + f" body as it stands put the blade {dp * 100:.1f} cm / {da:.1f} deg off: "
                                f"re-solved from {name} ({pe * 1e3:.1f} mm, {ae:.1f} deg)").strip()
            return None, f"the ready pose is {dp * 100:.1f} cm / {da:.1f} deg off for this body and no re-solve cleared"
    if position_violations(rally.kin.profile, q_m) or not rally.gate.pose(q_m, FAST_MARGIN).ok:
        return None, "the ready pose is refused by the gate / position rules here"
    return q_m, note


def configure_returns(rally, ready_file: Path = READY_FILE, ball_params: Optional[str] = None,
                      log=print) -> Dict[str, Any]:
    """Set up `rally` (built by robot_rig.build_rally, or a twin's) with the twin base's planner (module doc).
    Sets rally_play's process-wide knobs (LAG_S, CORRECT_PARTIAL, TABLE_WATCH): the robot process plays only this.
    Returns what was set (logged into the run's summary). Raises ValueError when the ready pose can't be used."""
    import roplay.rally.rally_play as rp
    from roplay.rally import ball_physics as bp
    from roplay.rally import mount
    from roplay.rally.lowcap import LowCapStroke
    from roplay.rally.swing_lib import SwingLibrary

    q_r, q_l, blade, face = _ready_q(ready_file)
    q_ready, note = ready_for_robot(rally, q_r, blade, face)
    if q_ready is None:
        raise ValueError(f"ready pose {Path(ready_file).name}: {note}")
    if note:
        log(f"[returns] {note}")
    rally._q_rally_ready = q_ready
    if mount.reposed(rally.cfg):
        rally.zone_shifts = mount.zones_from_ready(rally, q_ready, float(rally.cfg.person_reach_m) - REACH_MARGIN_M)
    if mount.reposed(rally.cfg) or rally.cfg.paddle_model == "body":
        mount.install_route_fallback(rally)
    q_lf, lnote = mount.ready_follows_mount(rally, q_l)
    try:  # the file's library pose (the twin base's); with the body elsewhere its face can leave READY_FACE's reach
        rally.swing_lib = SwingLibrary.build_or_load(rally, q_lf if q_lf is not None else q_l, log=log, bucket=True)
    except ValueError as e:
        lnote = f"library pose unusable here ({e}); built from the ready pose instead"
        log(f"[returns] {lnote}")
        rally.swing_lib = SwingLibrary.build_or_load(rally, q_ready, log=log, bucket=True)
    rally.reach_limit_m = float(rally.cfg.person_reach_m) - REACH_MARGIN_M
    rally.predictor = "spin"
    rally.spin_prior_kind = SPIN_PRIOR
    rally.ball_prm = bp.BallParams.load(ball_params) if ball_params else bp.BallParams()
    from roplay.rally import flight_prior

    real_p = flight_prior.from_env()  # 12-22 (pp-predict): ROPLAY_BALL_REAL_PRIOR, off by default
    real_note = flight_prior.apply(rally, real_p) if real_p is not None else None
    if real_note:
        log(f"[returns] {real_note}")
    rally.judge = "clean"
    rally.plan_stats = {}
    rally.feedforward = None  # the robot has no model feedforward: the command leads its plan by LAG_S
    rp.LAG_S, rp.CORRECT_PARTIAL, rp.TABLE_WATCH = LEAD_S, CORRECT_PARTIAL, TABLE_WATCH
    lc = LowCapStroke(rally, replan=True, plan_use=PUSH_USE).install()
    lc.chain = True
    lc.jacobian = JACOBIAN
    from roplay.rally import lowcap_fast

    fast = lowcap_fast.install_from_env(lc) if lowcap_fast.enabled() else None  # 12-22, default off (module doc)
    jit_s = _warm_jit()
    fast_note = None if fast is None else {"pose_net": fast.pose is not None, "pre_vel": fast.pre_vel, "pre_acc": fast.pre_acc}
    return {"jacobian": JACOBIAN, "fast_plan": fast_note, "jit_warm_s": jit_s, "ready_file": str(ready_file), "ready_note": note, "lib_note": lnote, "lead_s": LEAD_S,
            "correct_partial": CORRECT_PARTIAL, "table_watch": TABLE_WATCH, "plan_frac": PLAN_FRAC,
            "acc": ACC_RAD_S2, "jerk": JERK_RAD_S3, "push_use": PUSH_USE, "reach_margin_m": REACH_MARGIN_M,
            "predictor": "spin", "spin_prior": rally.spin_prior_kind, "ball_params": ball_params or "BallParams() defaults",
            "real_prior": real_note,
            "planner": lc}


def _warm_jit() -> Optional[float]:
    """Compile / load the numba flight model before play (its first call otherwise takes ~2 s inside a plan)."""
    try:
        from roplay.rally import swing_check

        if swing_check.ENABLED:  # 12-22 (ROPLAY_CHECK_FAST): its numba pair cull too
            swing_check.warm()
    except ImportError as e:  # the fast check then compiles on its first plan (slower first plan, same result)
        print(f"swing_check warm: {e}")
    try:
        from roplay.rally import ball_physics as bp
        from roplay.rally import flight_jit

        if not (bp.USE_JIT and flight_jit.AVAILABLE):
            return None
        return round(flight_jit.warm(), 2)
    except Exception:  # noqa: BLE001 -- the numpy reference runs instead (slower plans, same results)
        return None


class PlanTimer:
    """Wall time (ms) of every call to rally.planner and rally.refine (read-only wrappers; the rally's own latency
    guard still drops a plan over rally_play.PLAN_LATENCY_S on the robot)."""

    def __init__(self, rally):
        import time

        self.ms = {"plan": [], "refine": []}
        for key in ("planner", "refine"):
            fn = getattr(rally, key, None)
            if fn is None:
                continue
            bucket = self.ms["plan" if key == "planner" else "refine"]

            def timed(*args, _fn=fn, _b=bucket, **kw):
                t = time.perf_counter()
                try:
                    return _fn(*args, **kw)
                finally:
                    _b.append((time.perf_counter() - t) * 1e3)

            if key == "planner":
                rally.planner = _Forward(fn, timed)
            else:
                rally.refine = timed

    def summary(self):
        v = np.array(self.ms["plan"] + self.ms["refine"])
        if not v.size:
            return {"n": 0}
        return {"n": int(v.size), "plans": len(self.ms["plan"]), "p50": round(float(np.median(v)), 1),
                "p90": round(float(np.percentile(v, 90)), 1), "max": round(float(v.max()), 1)}


class _Forward:
    """A callable standing in for the planner object: calls go through `call`, attributes to the planner."""

    def __init__(self, obj, call):
        self._obj, self._call = obj, call

    def __call__(self, *a, **k):
        return self._call(*a, **k)

    def __getattr__(self, name):
        return getattr(self._obj, name)


# --- twin only ----------------------------------------------------------------------------------------------------
class MirrorLinkSpeed:
    """The robot's link-point measure for a twin robot: LinkSpeed.for_profile on a model built as RealG2 builds its
    mirror (roplay.sim.scene.build_scene(generate(0), profile): links, flange, gripper, fingers, no paddle body), the
    other joints at the mirror's start pose (a body above the commanded joints only turns the chain: no distance
    changes). `m` is the twin robot's model, so speed_cap.link_speed_for keeps it."""

    def __init__(self, robot_m, profile):
        from roplay.robot.speed_cap import LinkSpeed
        from roplay.sim.scene import build_scene, generate

        mm, self._d = build_scene(generate(0), profile)
        self._ls = LinkSpeed.for_profile(mm, profile)
        self.m = robot_m

    def step(self, names, q0, q1, qpos=None) -> float:
        return self._ls.step(names, q0, q1, self._d.qpos)

    def path_steps(self, names, Q, qpos=None):
        return self._ls.path_steps(names, Q, self._d.qpos)


def use_robot_link_limit(robot, limit_m_s: float, profile_name: str = "agibot_g2_omnipicker") -> None:
    """TWIN ONLY: `robot` (a SimRobot, no governor) checks and clips link points as RealG2 would at `limit_m_s` (the
    profile's operator_link_speed_m_s for an operator-only play): its in-memory profile copy's NEAR link limit (what
    current_link_limit reads without a governor or the session flag) and RealG2's mirror measure."""
    from roplay.embodiment.profile import load_profile

    if getattr(robot, "speed_cap", None) is not None:
        raise ValueError("use_robot_link_limit: the robot has a governor (the real play runs without one)")
    p = robot.profile
    robot.profile = p.model_copy(update={"speed_caps": p.speed_caps.model_copy(update={"near_link_speed_m_s": float(limit_m_s)})})
    robot.__dict__["_link_speed"] = MirrorLinkSpeed(robot.m, load_profile(profile_name))


def operator_only_env() -> bool:
    from roplay.robot.speed_policy import OPERATOR_ENV, _on

    return _on(os.environ.get(OPERATOR_ENV))
