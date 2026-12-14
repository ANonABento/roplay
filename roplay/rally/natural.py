"""How human the robot looks while it plays: a naturalness score, human reference poses retargeted to the
G2, and the posture prior the ready-pose search and the stroke IK use (run 5).

**The score.** The same features are computed for the robot (forward kinematics of the full G2: torso,
both arms, the paddle) and for a person (COCO-17 keypoints + hand knuckles, `roplay.rally.human`), in a
*player frame* (forward = the way the player faces, up = z, origin = the racket shoulder):

    elbow_flex       180 - the angle at the elbow (0 = straight arm)                       deg
    upper_arm_elev   upper arm from straight down (0 = hanging, 90 = horizontal)           deg
    forearm_pitch    forearm over the horizontal (+ = hand above the elbow)                deg
    wrist_dev        forearm vs the wrist -> blade-centre line (the hand's bend + grip)    deg
    tip_elev         wrist -> blade-centre line over the horizontal (- = blade hanging)    deg
    paddle_height    blade centre over the table top                                       m
    paddle_fwd       blade centre in front of the racket shoulder                          m
    torso_lean       mid-shoulder over the waist pivot, from vertical (+ = forward)        deg
    free_elbow_flex  the free arm's elbow                                                  deg
    free_hand_fwd    the free hand in front of its shoulder                                m
    free_hand_drop   the free hand under its shoulder                                      m

Each feature has a human band (lo, hi) and a scale; its deviation is max(0, lo - x, x - hi) / scale, and a
pose's **unnaturalness U** is the RMS of the deviations (0 = inside every band; 1 = one scale off on
average). Bands come from published joint-angle studies (READY_BANDS / CONTACT_BANDS cite them) and agree
with our procedural player (`human.synth_stroke`); the OpenTTGames lift (CC BY-NC-SA: eval only) is only
a cross-check, never a source of a number used by the planner.

A stroke adds time features over [-0.5 s, +0.4 s] around contact (STROKE_BANDS): the trunk's turn, the
backswing depth and follow-through (blade travel before / after contact), the follow-through's rise, the
kinetic-chain order (each segment's forward-swing onset, waist -> shoulder -> elbow -> wrist) and the blade
path's log dimensionless jerk (LDLJ; smooth = less negative).

**Retargeting.** `retarget_arm` finds the G2 arm joints whose upper arm, forearm and wrist -> blade line
point along a person's (unit directions in the player frame: robot and person differ in size), with the
face normal along theirs: a small bounded least-squares on the robot's FK. The result is a posture target.

**The prior** (`HumanPrior`, used through `NaturalKin`): in the IK's null space of the paddle's position
(the face is a separate task), the elbow is pulled toward the human elbow direction, the blade's tip
direction toward the human one (projected onto the face plane, so it is only the roll about the face
normal: the face and the contact physics are untouched) and the arm toward the retargeted joints. It adds
no motion the gate doesn't see: every solution is still checked by the gate, the position rules, the
collision gaps and `swing.check_plan`, exactly as before.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

# --- human reference bands ---------------------------------------------------------------------------
# (lo, hi, scale). Published values (the report's table cites each; JSSM20 = Bankosz & Winiarski 2020, J Sports
# Sci Med 19:138, topspin forehand, n = 7 elite, IMU; ABB20 = PMC7238326; PeerJ 9170 = trunk inclination,
# n = 22): ready elbow flexion 68 +- 10 / 66 +- 7 deg; shoulder flexion 18 +- 8, abduction 4 +- 9 deg (the
# upper arm ~20 deg off hanging); lumbar flexion 22 +- 8 deg, whole-trunk forward inclination 30 +- 12 deg;
# knees ~40 deg; hip (pelvis) turn backswing -> finish ~33 deg (-30 -> -22 -> +3), the spine adds < 10 deg;
# the free arm ~30 deg of shoulder flexion, bent. Elbow at contact 47 deg, shoulder flexion 31 deg (JSSM20).
# Racket height / wrist: not published as such (wrist extension 8 +- 26 / 45 +- 42 deg: very variable); those
# bands are from the OpenTTGames lift (eval only: a check, p10-p90 of 402 strokes) and kept wide.
READY_BANDS: Dict[str, Tuple[float, float, float]] = {
    "elbow_flex": (55.0, 100.0, 15.0),
    "upper_arm_elev": (5.0, 45.0, 15.0),
    "forearm_pitch": (-30.0, 20.0, 15.0),
    "wrist_dev": (0.0, 45.0, 15.0),
    "tip_elev": (-40.0, 30.0, 20.0),
    "paddle_height": (0.0, 0.40, 0.10),
    "paddle_fwd": (0.15, 0.55, 0.10),
    "torso_lean": (15.0, 40.0, 8.0),
    "free_elbow_flex": (50.0, 120.0, 20.0),
    "free_hand_fwd": (0.05, 0.40, 0.10),
    "free_hand_drop": (0.15, 0.45, 0.10),
}
CONTACT_BANDS: Dict[str, Tuple[float, float, float]] = {
    "elbow_flex": (35.0, 110.0, 15.0),
    "upper_arm_elev": (15.0, 70.0, 15.0),
    "wrist_dev": (0.0, 50.0, 15.0),
    "tip_elev": (-50.0, 30.0, 20.0),
    "torso_lean": (10.0, 40.0, 8.0),
    "free_elbow_flex": (50.0, 130.0, 20.0),
}
STROKE_BANDS: Dict[str, Tuple[float, float, float]] = {
    "trunk_turn": (20.0, 50.0, 10.0),  # deg: waist / pelvis yaw range over the stroke (~33-43 deg published)
    "backswing": (0.20, 0.60, 0.10),  # m: farthest blade point before contact, from the contact point
    "follow": (0.20, 0.60, 0.10),  # m: farthest after contact
    "follow_rise": (0.10, 0.45, 0.08),  # m: the blade's rise after contact (shoulder flexion 31 -> 82 deg)
    "chain_order": (0.67, 1.0, 0.33),  # share of segment pairs starting proximal -> distal
}
WINDOW = (-0.5, 0.4)  # s around contact


def unnaturalness(feats: Dict[str, float], bands: Dict[str, Tuple[float, float, float]]) -> Tuple[float, Dict[str, float]]:
    """(U = RMS of the scaled deviations over the bands present, per-feature deviations)."""
    dev = {}
    for k, (lo, hi, s) in bands.items():
        x = feats.get(k)
        if x is None or not np.isfinite(x):
            continue
        dev[k] = max(0.0, lo - x, x - hi) / s
    return (float(np.sqrt(np.mean([v * v for v in dev.values()]))) if dev else float("nan")), dev


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def _ang(a, b) -> float:
    return math.degrees(math.acos(float(np.clip(np.dot(_unit(a), _unit(b)), -1.0, 1.0))))


def _elev(v) -> float:
    v = _unit(v)
    return math.degrees(math.asin(float(np.clip(v[2], -1.0, 1.0))))


@dataclass
class Points:
    """One pose as points (table frame, metres) -- robot or person."""
    S: np.ndarray  # racket shoulder
    E: np.ndarray  # racket elbow
    W: np.ndarray  # racket wrist
    P: np.ndarray  # blade centre
    n: np.ndarray  # face normal
    fwd: np.ndarray  # the player's facing direction (horizontal unit)
    waist: np.ndarray  # trunk pivot (robot: waist pitch joint; person: mid-hip)
    neck: np.ndarray  # mid-shoulder
    So: np.ndarray  # free shoulder
    Eo: np.ndarray  # free elbow
    Wo: np.ndarray  # free wrist
    yaw: float = 0.0  # trunk yaw about z (rad, + = to the player's left)
    grip: Optional[np.ndarray] = None  # run 6, robot only: the gripper's approach axis (unit, table frame)


def features(p: Points) -> Dict[str, float]:
    up = np.array([0.0, 0.0, 1.0])
    f = _unit(np.array([p.fwd[0], p.fwd[1], 0.0]))
    ua, fa, hb = p.E - p.S, p.W - p.E, p.P - p.W
    tr = p.neck - p.waist
    lean = math.degrees(math.atan2(float(tr @ f), float(tr[2])))
    ua_o, fa_o = p.Eo - p.So, p.Wo - p.Eo
    d_o = p.Wo - p.So
    return {
        "elbow_flex": _ang(ua, fa),
        "upper_arm_elev": _ang(ua, -up),
        "forearm_pitch": _elev(fa),
        "wrist_dev": _ang(fa, hb),
        "tip_elev": _elev(hb),
        "paddle_height": float(p.P[2]),
        "paddle_fwd": float((p.P - p.S) @ f),
        "torso_lean": lean,
        "free_elbow_flex": _ang(ua_o, fa_o),
        "free_hand_fwd": float(d_o @ f),
        "free_hand_drop": float(-d_o[2]),
        "trunk_yaw_deg": math.degrees(p.yaw),
        # run 6, read-only (in no band, so not in U): the elbow under the shoulder (m), and for the robot the wrist's
        # own bend -- forearm vs the gripper's approach axis (wrist_dev includes the mount's angle; this does not)
        "elbow_drop": float(p.S[2] - p.E[2]),
        **({"wrist_bend": _ang(fa, p.grip)} if p.grip is not None else {}),
    }


# --- the person (COCO keypoints, roplay.rally.human) ------------------------------------------------
def person_points(joints: np.ndarray, hand: str = "r", fwd: Optional[np.ndarray] = None) -> Points:
    """Points of a person's pose (23 x 3 keypoints in the table frame). fwd: their facing direction
    (default: from the shoulder line, toward the net side they face)."""
    from roplay.rally.human import J, racket_from_hand

    o = "l" if hand == "r" else "r"
    S, E, W = joints[J[f"{hand}_sho"]], joints[J[f"{hand}_elb"]], joints[J[f"{hand}_wri"]]
    So, Eo, Wo = joints[J[f"{o}_sho"]], joints[J[f"{o}_elb"]], joints[J[f"{o}_wri"]]
    P, n = racket_from_hand(joints, hand)
    neck = 0.5 * (joints[J["l_sho"]] + joints[J["r_sho"]])
    hip = 0.5 * (joints[J["l_hip"]] + joints[J["r_hip"]])
    sh_line = joints[J["l_sho"]] - joints[J["r_sho"]]  # right -> left
    face = _unit(np.cross(sh_line, [0.0, 0.0, 1.0]))  # left x up = forward
    if fwd is None:
        fwd = face
    yaw = math.atan2(float(np.cross(fwd, face)[2]), float(np.dot(fwd, face)))
    return Points(S, E, W, P, n, np.asarray(fwd, float), hip, neck, So, Eo, Wo, yaw)


# --- the robot (G2 FK) -------------------------------------------------------------------------------
class RobotSkeleton:
    """Points of a G2 pose from its joints (any subset of the model's hinge joints; the rest at `base_q`),
    on the paddle-carrying model of `kin` (roplay.rally.paddle.PaddleKin), in the table frame."""

    def __init__(self, kin, table, base_q: Optional[Dict[str, float]] = None):
        self.kin, self.table = kin, table
        self.m = kin.m
        self.d = mujoco.MjData(self.m)
        self.q0 = kin.q0_full.copy() if hasattr(kin, "q0_full") else np.zeros(self.m.nq)
        if base_q:
            for k, v in base_q.items():
                self.q0[self.m.jnt_qposadr[self.m.joint(k).id]] = v
        prof = kin.profile
        arm = kin.cfg.arm
        other = "left" if arm == "right" else "right"
        aj, oj = prof.arms[arm].joints, prof.arms[other].joints
        self.arm_joints, self.other_joints = list(aj), list(oj)
        jid = lambda n: self.m.joint(n).id  # noqa: E731
        self._S, self._E, self._W = jid(aj[1]), jid(aj[3]), jid(aj[5])
        self._So, self._Eo, self._Wo = jid(oj[1]), jid(oj[3]), jid(oj[5])
        self._waist = jid("idx03_body_joint3")
        self._yaw = self.m.jnt_qposadr[jid("idx05_body_joint5")]
        self._paddle = self.m.site("paddle").id
        self._tcp = self.m.site(f"{prof.arms[arm].end_effector}_tcp").id
        self._base = self.m.body(prof.base_frame).id
        self._sh_l, self._sh_r = jid(prof.arms["left"].joints[1]), jid(prof.arms["right"].joints[1])

    def set(self, q: Dict[str, float]) -> None:
        self.d.qpos[:] = self.q0
        for k, v in q.items():
            self.d.qpos[self.m.jnt_qposadr[self.m.joint(k).id]] = v
        mujoco.mj_kinematics(self.m, self.d)

    def _tab(self, p_world) -> np.ndarray:
        R, t = self.d.xmat[self._base].reshape(3, 3), self.d.xpos[self._base]
        return self.table.to_table(R.T @ (np.asarray(p_world) - t))

    def _tdir(self, v_world) -> np.ndarray:
        R = self.d.xmat[self._base].reshape(3, 3)
        return self.table.R @ (R.T @ np.asarray(v_world))

    def points(self, q: Dict[str, float]) -> Points:
        self.set(q)
        a = self.d.xanchor
        Rp = self.d.site_xmat[self._paddle].reshape(3, 3)
        fwd = self.table.R @ np.array([1.0, 0.0, 0.0])
        return Points(self._tab(a[self._S]), self._tab(a[self._E]), self._tab(a[self._W]),
                      self._tab(self.d.site_xpos[self._paddle]), self._tdir(Rp[:, 0]), fwd,
                      self._tab(a[self._waist]), self._tab(0.5 * (a[self._sh_l] + a[self._sh_r])),
                      self._tab(a[self._So]), self._tab(a[self._Eo]), self._tab(a[self._Wo]),
                      float(self.d.qpos[self._yaw]), _unit(self._tdir(self.d.site_xmat[self._tcp].reshape(3, 3)[:, 2])))

    def blade_tip_dir(self, q: Dict[str, float]) -> np.ndarray:
        """Unit direction from the blade centre toward the blade's tip (away from the handle), table frame."""
        self.set(q)
        Rp = self.d.site_xmat[self._paddle].reshape(3, 3)
        return _unit(self._tdir(Rp[:, 2]))


# --- stroke features over time ------------------------------------------------------------------------
def ldlj(t: np.ndarray, p: np.ndarray) -> float:
    """Log dimensionless jerk of a path p(t) (n x 3): -ln(T^5 / L^2 * int |jerk|^2 dt), L = path length.
    Min-jerk point-to-point is about -6 (more negative = jerkier)."""
    if len(t) < 8:
        return float("nan")
    dt = float(np.median(np.diff(t)))
    v = np.gradient(p, dt, axis=0)
    a = np.gradient(v, dt, axis=0)
    j = np.gradient(a, dt, axis=0)
    T = float(t[-1] - t[0])
    L = float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
    if L < 1e-4:
        return float("nan")
    return -math.log(T ** 5 / L ** 2 * float(np.sum(np.sum(j * j, 1)) * dt))


def stroke_features(t: np.ndarray, pts: Sequence[Points], t_contact: float,
                    seg_speed: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, float]:
    """Time features of one stroke. pts[k] at t[k]; seg_speed: per segment ('waist', 'shoulder', 'elbow',
    'wrist') an angular speed series on t (proximal -> distal order is checked by their onsets)."""
    t = np.asarray(t, float)
    sel = (t >= t_contact + WINDOW[0]) & (t <= t_contact + WINDOW[1])
    if sel.sum() < 5:
        return {}
    tt = t[sel]
    P = np.array([p.P for p, s in zip(pts, sel) if s])
    yaw = np.array([p.yaw for p, s in zip(pts, sel) if s])
    k_c = int(np.argmin(np.abs(tt - t_contact)))
    pc = P[k_c]
    before, after = P[:k_c + 1], P[k_c:]
    out = {
        "trunk_turn": math.degrees(float(yaw.max() - yaw.min())),
        "backswing": float(np.linalg.norm(before - pc, axis=1).max()),
        "follow": float(np.linalg.norm(after - pc, axis=1).max()),
        "follow_rise": float(after[:, 2].max() - pc[2]),
        "blade_ldlj": ldlj(tt, P),
        "blade_peak_ms": float(np.linalg.norm(np.gradient(P, tt, axis=0), axis=1).max()),
    }
    if seg_speed:
        # the kinetic chain: each segment's forward-swing *onset* -- the last time before contact its speed was
        # under 25% of its peak over [-0.4 s, +0.05 s] (Iino & Kojima time the racket at 25% of impact speed);
        # proximal segments should start first. Peaks alone mislead: people's hips and shoulder peak through and
        # after contact (JSSM20's angles keep growing to the finish)
        order = [k for k in ("waist", "shoulder", "elbow", "wrist") if k in seg_speed]
        win = (tt >= t_contact - 0.4) & (tt <= t_contact + 0.05)
        onsets = {}
        for k in order:
            sp = np.asarray(seg_speed[k], float)[sel][win]
            tw_ = tt[win]
            if not len(sp) or float(sp.max()) < 0.05:
                continue
            below = np.flatnonzero((sp < 0.25 * float(sp.max())) & (tw_ <= t_contact))
            onsets[k] = float(tw_[below[-1] + 1] - t_contact) if len(below) and below[-1] + 1 < len(tw_) else float(tw_[0] - t_contact)
        ks = [k for k in order if k in onsets]
        pairs = [(a, b) for i, a in enumerate(ks) for b in ks[i + 1:]]
        if pairs:
            out["chain_order"] = sum(onsets[a] <= onsets[b] + 1e-9 for a, b in pairs) / len(pairs)
        out.update({f"onset_t_{k}": v for k, v in onsets.items()})
    return out


SEGMENTS = {  # G2 joints per segment (right-arm play): the kinetic chain's links
    "waist": ["idx05_body_joint5"],
    "shoulder": ["idx61_arm_r_joint1", "idx62_arm_r_joint2", "idx63_arm_r_joint3"],
    "elbow": ["idx64_arm_r_joint4"],
    "wrist": ["idx65_arm_r_joint5", "idx66_arm_r_joint6", "idx67_arm_r_joint7"],
}


def robot_seg_speed(t: np.ndarray, Q: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Per segment: the norm of its joints' speeds (rad/s) from joint series Q[name] on t."""
    out = {}
    for seg, js in SEGMENTS.items():
        have = [j for j in js if j in Q]
        if have:
            out[seg] = np.sqrt(sum(np.gradient(np.asarray(Q[j], float), t) ** 2 for j in have))
    return out


def person_seg_speed(t: np.ndarray, clip_joints: np.ndarray, hand: str = "r") -> Dict[str, np.ndarray]:
    """Per segment angular speed (rad/s) of a person: trunk yaw (shoulder line), upper arm, forearm and the
    hand's direction (wrist -> middle knuckle)."""
    from roplay.rally.human import J

    o = "l" if hand == "r" else "r"

    def ang_speed(v):
        u = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        du = np.gradient(u, t, axis=0)
        return np.linalg.norm(du, axis=1)

    X = clip_joints
    sh = X[:, J["l_sho"]] - X[:, J["r_sho"]]
    sh[:, 2] = 0.0
    return {"waist": ang_speed(sh),
            "shoulder": ang_speed(X[:, J[f"{hand}_elb"]] - X[:, J[f"{hand}_sho"]]),
            "elbow": ang_speed(X[:, J[f"{hand}_wri"]] - X[:, J[f"{hand}_elb"]]),
            "wrist": ang_speed(X[:, J[f"{hand}_middle"]] - X[:, J[f"{hand}_wri"]])}


# --- retargeting -------------------------------------------------------------------------------------
RULE_SLACK = 0.03  # rad kept inside the profile's extra caps (max_position, |a| + |b|) by the solvers here


def _bounds(prof, names) -> Tuple[np.ndarray, np.ndarray]:
    """Safe ranges (limit margin applied), tightened by the profile's max_position caps."""
    lo = np.array([prof.safe_range(j)[0] for j in names])
    hi = np.array([prof.safe_range(j)[1] for j in names])
    caps = getattr(getattr(prof, "safety_rules", None), "max_position", None) or {}
    for i, j in enumerate(names):
        if j in caps:
            hi[i] = min(hi[i], float(caps[j]) - RULE_SLACK)
    return lo + 1e-6, hi - 1e-6


def _sum_rules(prof, names) -> List[Tuple[List[int], float]]:
    rules = getattr(getattr(prof, "safety_rules", None), "sum_abs_max", None) or []
    out = []
    for r in rules:
        js = list(getattr(r, "joints", None) or r["joints"])
        mx = float(getattr(r, "max", None) if not isinstance(r, dict) else r["max"])
        if all(j in names for j in js):
            out.append(([names.index(j) for j in js], mx - RULE_SLACK))
    return out

@dataclass
class ArmTarget:
    """A person's arm as unit directions in the player frame (x forward, y the player's left, z up)."""
    upper: np.ndarray  # shoulder -> elbow
    fore: np.ndarray  # elbow -> wrist
    hand: np.ndarray  # wrist -> blade centre
    normal: Optional[np.ndarray] = None  # face normal

    @classmethod
    def from_points(cls, p: Points) -> "ArmTarget":
        f = _unit(np.array([p.fwd[0], p.fwd[1], 0.0]))
        left = np.cross([0.0, 0.0, 1.0], f)
        M = np.stack([f, left, [0.0, 0.0, 1.0]])  # rows: player axes in the table frame
        return cls(_unit(M @ (p.E - p.S)), _unit(M @ (p.W - p.E)), _unit(M @ (p.P - p.W)), _unit(M @ p.n))

    def to_table(self, fwd: np.ndarray) -> "ArmTarget":
        f = _unit(np.array([fwd[0], fwd[1], 0.0]))
        left = np.cross([0.0, 0.0, 1.0], f)
        M = np.stack([f, left, [0.0, 0.0, 1.0]]).T
        return ArmTarget(M @ self.upper, M @ self.fore, M @ self.hand, None if self.normal is None else M @ self.normal)


def retarget_arm(skel: RobotSkeleton, target: ArmTarget, seed: Dict[str, float], blade_at: Optional[np.ndarray] = None,
                 w=(1.0, 1.0, 0.7, 0.5), w_pos: float = 4.0, body_q: Optional[Dict[str, float]] = None,
                 arm: Optional[List[str]] = None) -> Tuple[Dict[str, float], float]:
    """G2 arm joints (inside the profile's safe ranges) whose segment directions follow a person's.
    target: directions in the *table* frame. blade_at: also put the blade centre there (table frame).
    Returns (joints, residual RMS)."""
    from scipy.optimize import least_squares

    prof = skel.kin.profile
    names = list(arm or skel.arm_joints)
    lo, hi = _bounds(prof, names)
    sums = _sum_rules(prof, names)
    extra = dict(body_q or {})

    def res(x):
        q = dict(extra)
        q.update(dict(zip(names, x)))
        p = skel.points(q)
        r = [w[0] * (_unit(p.E - p.S) - target.upper), w[1] * (_unit(p.W - p.E) - target.fore),
             w[2] * (_unit(p.P - p.W) - target.hand)]
        if target.normal is not None:
            r.append(w[3] * (_unit(p.n) - target.normal))
        if blade_at is not None:
            r.append(w_pos * (p.P - np.asarray(blade_at, float)))
        r.append(np.array([20.0 * max(0.0, sum(abs(x[i]) for i in idx) - mx) for idx, mx in sums] or [0.0]))
        return np.concatenate(r)

    x0 = np.clip(np.array([seed[j] for j in names]), lo + 1e-6, hi - 1e-6)
    sol = least_squares(res, x0, bounds=(lo, hi), x_scale=1.0, max_nfev=400)
    return dict(zip(names, sol.x.tolist())), float(np.sqrt(np.mean(sol.fun ** 2)))


# --- the posture prior in the paddle IK --------------------------------------------------------------
@dataclass
class HumanPrior:
    """Where a person's racket arm points (robot base frame: x forward, y left, z up). Used only inside the
    IK's null space of the blade position *and* face: it picks among the arm shapes that put the same face
    at the same place (the elbow's swivel, the roll about the face normal), nothing else."""
    elbow_dir: np.ndarray = field(default_factory=lambda: _unit([0.42, -0.22, -0.88]))  # shoulder -> elbow
    tip_dir: np.ndarray = field(default_factory=lambda: _unit([0.0, 0.75, 0.66]))  # blade centre -> tip
    w_elbow: float = 1.0
    w_tip: float = 0.6
    iters: int = 60

    def tag(self) -> str:
        return "prior2:" + ",".join(f"{x:.3f}" for x in (*self.elbow_dir, *self.tip_dir, self.w_elbow, self.w_tip, self.iters))


def _skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def _dpinv(J, lam=1e-3):
    return J.T @ np.linalg.inv(J @ J.T + lam * np.eye(J.shape[0]))


class NullRefiner:
    """Redundancy resolution on the paddle arm: primary = blade centre at p* and face normal along n*
    (5 constraints of 7 joints); secondary = HumanPrior (elbow direction, blade tip direction) in the
    primary's null space (task-priority, damped pseudo-inverses), joints kept inside the profile's safe ranges
    and caps. MuJoCo Jacobians on a private MjData of the paddle model."""

    def __init__(self, kin, prior: HumanPrior):
        self.kin, self.prior = kin, prior
        m = self.m = kin.m
        self.d = mujoco.MjData(m)
        self.names = list(kin.joints)
        self.adr = np.array([m.jnt_qposadr[m.joint(j).id] for j in self.names])
        self.dof = np.array([m.jnt_dofadr[m.joint(j).id] for j in self.names])
        self.lo, self.hi = _bounds(kin.profile, self.names)
        self.sums = _sum_rules(kin.profile, self.names)
        self.site = m.site("paddle").id
        self.elbow = m.body(kin.ik.elbow_body).id
        self.shoulder = m.body(m.jnt_bodyid[m.joint(self.names[1]).id]).id
        self.base = m.body(kin.profile.base_frame).id
        self._jp, self._jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))

    def _fk(self, x):
        self.d.qpos[:] = self.kin.q0_full
        self.d.qpos[self.adr] = x
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def cost(self, x) -> float:
        self._fk(x)
        return float(np.sum(self._secondary(None)[0] ** 2))

    def _secondary(self, n_w):
        d, pr = self.d, self.prior
        Rb = d.xmat[self.base].reshape(3, 3)
        sh, el = d.xpos[self.shoulder], d.xpos[self.elbow]
        L = float(np.linalg.norm(el - sh))
        e_el = (el - (sh + Rb @ pr.elbow_dir * L)) / max(L, 1e-6)
        R = d.site_xmat[self.site].reshape(3, 3)
        t = R[:, 2]
        n = R[:, 0] if n_w is None else n_w
        tw = Rb @ pr.tip_dir
        tw = tw - float(tw @ n) * n
        tw = tw / max(float(np.linalg.norm(tw)), 1e-9)
        e_t = t - tw
        return np.concatenate([pr.w_elbow * e_el, pr.w_tip * e_t]), (L, t)

    def refine(self, q: Dict[str, float], p_base, n_base) -> Dict[str, float]:
        x = np.array([q[j] for j in self.names], float)
        self._fk(x)
        Rb, tb = self.d.xmat[self.base].reshape(3, 3), self.d.xpos[self.base].copy()
        p_w = Rb @ np.asarray(p_base, float) + tb
        n_w = Rb @ _unit(n_base)
        best, best_c = x.copy(), None
        for it in range(self.prior.iters):
            self._fk(x)
            d, m = self.d, self.m
            mujoco.mj_jacSite(m, d, self._jp, self._jr, self.site)
            Jp, Jr = self._jp[:, self.dof], self._jr[:, self.dof]
            R = d.site_xmat[self.site].reshape(3, 3)
            nn = R[:, 0]
            e1 = np.concatenate([d.site_xpos[self.site] - p_w, nn - n_w])
            J1 = np.vstack([Jp, -_skew(nn) @ Jr])
            e2, (L, t) = self._secondary(n_w)
            jpe, jre = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mujoco.mj_jacBody(m, d, jpe, jre, self.elbow)
            jps, jrs = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mujoco.mj_jacBody(m, d, jps, jrs, self.shoulder)
            J2 = np.vstack([self.prior.w_elbow * (jpe[:, self.dof] - jps[:, self.dof]) / max(L, 1e-6),
                            self.prior.w_tip * (-_skew(t) @ Jr)])
            c = float(e2 @ e2)
            if float(np.linalg.norm(e1[:3])) < 0.002 and float(np.linalg.norm(e1[3:])) < 0.01 and (best_c is None or c < best_c):
                best, best_c = x.copy(), c
            J1p = _dpinv(J1, 1e-4)
            N = np.eye(len(x)) - J1p @ J1
            dq1 = -J1p @ e1
            J2N = J2 @ N
            dq2 = N @ (_dpinv(J2N, 1e-2) @ (-e2 * 0.5 - J2 @ dq1))
            dq = dq1 + dq2
            mx = float(np.abs(dq).max())
            if mx > 0.08:
                dq *= 0.08 / mx
            x = np.clip(x + dq, self.lo, self.hi)
            for idx, mxs in self.sums:  # keep the wrist-sum cap
                ssum = sum(abs(x[i]) for i in idx)
                if ssum > mxs:
                    x[idx] *= mxs / ssum
            if mx < 1e-5:
                break
        return dict(zip(self.names, best.tolist()))


def natural_kin_class():
    """NaturalKin(PaddleKin): every IK answer refined toward the HumanPrior in the null space of the blade's
    position and face, kept only if it still passes PaddleKin's own checks (tolerances, position rules, body
    gap). Never a pose PaddleKin would refuse; never a different blade position or face."""
    from roplay.rally.paddle import PaddleKin

    class NaturalKin(PaddleKin):
        prior: Optional[HumanPrior] = None
        refined = kept = 0

        def set_prior(self, prior: Optional[HumanPrior]) -> "NaturalKin":
            self.prior = prior
            self._ref = NullRefiner(self, prior) if prior is not None else None
            if prior is not None:
                self.posture_tag = prior.tag()
            return self

        def solve(self, pos_base, normal_base, seed, iters=300, rounds=4, align_cost=0.5, angle_tol=5.0,
                  pos_tol=0.01, posture=None):
            r = super().solve(pos_base, normal_base, seed, iters=iters, rounds=rounds, align_cost=align_cost,
                              angle_tol=angle_tol, pos_tol=pos_tol, posture=posture)
            if self._ref is None or not r[0] or align_cost < 0.5:  # waypoints (loose face) are left alone
                return r
            self.refined += 1
            q2 = self._ref.refine(r[1], pos_base, normal_base)
            chk = self.check(q2, pos_base, normal_base, angle_tol, pos_tol)
            if not chk[0] or self._ref.cost(np.array([q2[j] for j in self.joints])) >= \
                    self._ref.cost(np.array([r[1][j] for j in self.joints])):
                return r
            self.kept += 1
            return chk

        def check(self, q, pos_base, normal_base, angle_tol=5.0, pos_tol=0.01):
            """PaddleKin._solve_once's acceptance on a given q: (ok, q, pos err, angle err, problems)."""
            from roplay.robot.safety import position_violations

            p, R = self.fk(q)
            pe = float(np.linalg.norm(p - np.asarray(pos_base, float)))
            ae = math.degrees(math.acos(float(np.clip(np.dot(R[:, 2], _unit(normal_base)), -1, 1))))
            problems = list(position_violations(self.profile, q))
            if pe > pos_tol:
                problems.append(f"paddle misses by {pe * 1e3:.0f} mm")
            if ae > angle_tol:
                problems.append(f"paddle face {ae:.0f} deg off")
            self.ik.cfg.update(self.q0_full)
            self.ik.set_joints(q)
            gap = self.ik.min_gap(())
            if self.paddle_geoms:  # run 6: the rigid paddle vs its own arm too
                gap = min(gap, self.paddle_arm_gap())
            if gap < 0.01:
                problems.append("arm near the body")
            return not problems, q, pe, ae, problems

    return NaturalKin


def make_natural_kin(kin, prior: Optional[HumanPrior] = None):
    """A NaturalKin with the same model, profile, config and frozen joints as `kin` (a PaddleKin)."""
    cls = natural_kin_class()
    body = {n: float(kin.q0_full[kin.m.jnt_qposadr[kin.m.joint(n).id]]) for n in _frozen_names(kin)}
    nk = cls(kin.profile, kin.cfg, body)
    nk.natural = kin.natural
    return nk.set_prior(prior or HumanPrior())


def _frozen_names(kin) -> List[str]:
    prof = kin.profile
    other = [j for a, s in prof.arms.items() if a != kin.cfg.arm for j in s.joints]
    return list(prof.groups.get("body", [])) + list(prof.groups.get("head", [])) + other


# --- the stance: torso lean, head kept level, free arm ------------------------------------------------
STANCE_LEAN = {"idx01_body_joint1": -0.36, "idx02_body_joint2": 0.72, "idx03_body_joint3": 0.0}  # ~21 deg forward
FREE_UPPER = _unit([0.48, 0.12, -0.87])  # free arm (left): ~30 deg of shoulder flexion, a little out
FREE_FORE = _unit([0.85, -0.35, 0.10])  # forearm forward and in, about level (elbow ~80-90 deg)


def stance_posture(profile, lean: Optional[Dict[str, float]] = None, head_level: bool = True,
                   free_arm: bool = True, yaw: float = 0.0) -> Dict[str, float]:
    """Body (+ head, + free arm) joints of a player's ready stance on the G2: the torso leaned forward by its
    pitch joints (a crouch: knee-like joint 1 back, hip-like joint 2 forward), the head pitched back by the
    same amount (the eyes keep their view of the table), the free arm bent in front. Static posture: set
    once before play (the paddle IK, the gate and the body check see it frozen, as they see today's)."""
    import mujoco as mj

    from roplay.sim.g2_model import load_model

    q = dict(lean or STANCE_LEAN)
    if yaw:
        q["idx05_body_joint5"] = yaw
    lean_rad = sum(q.get(j, 0.0) for j in ("idx01_body_joint1", "idx02_body_joint2", "idx03_body_joint3"))
    if head_level:
        lo, hi = profile.safe_range("idx13_head_joint3")
        q["idx13_head_joint3"] = float(np.clip(-lean_rad, lo + 0.01, hi - 0.01))
    for j, v in list(q.items()):
        lo, hi = profile.safe_range(j)
        q[j] = float(np.clip(v, lo + 0.01, hi - 0.01))
    if free_arm:
        m = load_model().compile()
        d = mj.MjData(m)
        q.update(_free_arm(profile, m, d, q))
    return q


def _free_arm(profile, m, d, body_q: Dict[str, float]) -> Dict[str, float]:
    """The free (left) arm: upper arm / forearm along FREE_UPPER / FREE_FORE in the torso's frame, hand in line
    with the forearm (a relaxed wrist). Bounded least squares on FK, inside the safe ranges."""
    import mujoco as mj
    from scipy.optimize import least_squares

    from roplay.sim.view import TRAVEL

    names = list(profile.arms["left"].joints)
    lo, hi = _bounds(profile, names)
    sums = _sum_rules(profile, names)
    jid = [m.joint(j).id for j in names]
    tcp = m.site("left_tool_tcp").id
    torso = m.body("body_link5").id

    def setq(x):
        d.qpos[:] = 0.0
        for k, v in {**TRAVEL, **body_q}.items():
            d.qpos[m.jnt_qposadr[m.joint(k).id]] = v
        for j, v in zip(jid, x):
            d.qpos[m.jnt_qposadr[j]] = v
        mj.mj_kinematics(m, d)

    def res(x):
        setq(x)
        R = d.xmat[torso].reshape(3, 3)  # the targets ride with the torso (lean, turn)
        S, E, W = d.xanchor[jid[1]], d.xanchor[jid[3]], d.xanchor[jid[5]]
        H = d.site_xpos[tcp]
        return np.concatenate([_unit(E - S) - R @ FREE_UPPER, _unit(W - E) - R @ FREE_FORE,
                               0.5 * (_unit(H - W) - R @ FREE_FORE),
                               [20.0 * max(0.0, sum(abs(x[i]) for i in idx) - mx) for idx, mx in sums] or [0.0]])

    x0 = np.clip(np.array([TRAVEL.get(j, 0.0) for j in names]), lo + 1e-6, hi - 1e-6)
    best = None
    for k in range(6):
        xs = x0 if k == 0 else np.random.default_rng(k).uniform(lo, hi)
        s = least_squares(res, xs, bounds=(lo + 1e-6, hi - 1e-6), max_nfev=300)
        if best is None or s.cost < best.cost:
            best = s
    return dict(zip(names, best.x.tolist()))


def use_natural_kin(tw, prior: Optional[HumanPrior] = None):
    """Swap the twin's paddle IK for a NaturalKin (same FK, same frozen body: the gate's numbers don't
    change; only which of the IK's equivalent arm shapes it settles in does)."""
    nk = make_natural_kin(tw.kin, prior)
    tw.kin = tw.gate.kin = tw.rally.kin = nk
    return nk


# --- scoring a twin run -------------------------------------------------------------------------------
class NaturalLog:
    """Read-only: every servo tick's body + arm joints; at the end, the naturalness of the ready pose and of
    every stroke that touched the ball (contact pose against CONTACT_BANDS, the stroke against STROKE_BANDS)."""

    def __init__(self, tw):
        self.tw = tw
        prof = tw.robot.profile
        self.names = list(prof.groups.get("body", [])) + [j for a in ("left", "right") for j in prof.arms[a].joints]
        self.t: List[float] = []
        self.q: List[np.ndarray] = []

    def tick(self, now: float) -> None:
        self.t.append(float(now))
        self.q.append(np.asarray(self.tw.robot.joint_positions(self.names), float))

    def summary(self, ready_q: Optional[Dict[str, float]] = None) -> dict:
        tw = self.tw
        sk = RobotSkeleton(tw.kin, tw.table)
        T = np.asarray(self.t)
        Q = np.asarray(self.q)
        out = {"strokes": []}
        if ready_q is not None:
            ft = features(sk.points(ready_q))
            out["ready_U"], dev = unnaturalness(ft, READY_BANDS)
            out["ready_features"] = {k: round(v, 3) for k, v in ft.items()}
        if not len(T):
            return out
        series = {n: Q[:, i] for i, n in enumerate(self.names)}
        seg = robot_seg_speed(T, series)
        for tr in tw.truths:
            if tr.paddle_contact is None:
                continue
            tc = float(tr.contact_t)
            sel = np.flatnonzero((T >= tc + WINDOW[0] - 0.05) & (T <= tc + WINDOW[1] + 0.05))
            if len(sel) < 10:
                continue
            pts = [sk.points(dict(zip(self.names, Q[k]))) for k in sel]
            st = stroke_features(T[sel], pts, tc, {k: v[sel] for k, v in seg.items()})
            kc = sel[int(np.argmin(np.abs(T[sel] - tc)))]
            fc = features(sk.points(dict(zip(self.names, Q[kc]))))
            Uc, _ = unnaturalness(fc, CONTACT_BANDS)
            Us, _ = unnaturalness(st, STROKE_BANDS)
            out["strokes"].append({"t": round(tc, 3), "contact_U": Uc, "stroke_U": Us,
                                   **{f"c_{k}": round(v, 3) for k, v in fc.items()},
                                   **{k: round(float(v), 4) for k, v in st.items()}})
        S = out["strokes"]
        if S:
            def med(k):
                v = [s[k] for s in S if k in s and np.isfinite(s[k])]
                return round(float(np.median(v)), 3) if v else None
            out["median"] = {k: med(k) for k in ("contact_U", "stroke_U", "trunk_turn", "backswing", "follow",
                                                  "follow_rise", "chain_order", "blade_ldlj", "blade_peak_ms",
                                                  "c_elbow_flex", "c_upper_arm_elev", "c_tip_elev", "c_wrist_dev",
                                                  "c_torso_lean", "c_wrist_bend", "c_elbow_drop")}
        return out


# --- the body turn (twin only, labelled) -------------------------------------------------------------
WAIST = "idx05_body_joint5"


class WaistTurn:
    """TWIN-ONLY (a labelled study, not for the robot): the waist yaw (body joint 5) turns with the stroke --
    w(q) = w0 + gain * (forward blade travel from the ready pose, measured in the torso's frame), clipped to
    +-limit. A function of the 7 arm joints alone, so the planner's own kinematics carry it: PaddleKin.fk (the
    gate, check_plan, the push Jacobian), the body check, the IK (a fixed-point solve: waist from the arm, arm
    for that waist) and the twin's measured paddle all see the turned torso. The servo carries the waist with
    every arm command (rate-limited under the cap).

    What it is NOT: checked by any layer for the moving *shoulder*. The rally gate's person rule is a sphere
    around the shoulder computed once (SafetyGate.shoulder_table); a turning waist moves the shoulder by up to
    ~r * limit. `shoulder_shift_max` reports how far; the robot needs the person rule to follow the shoulder
    (or that margin added) and real_g2 to stream the waist with the arm -- both for the safety / arm owners."""

    def __init__(self, tw, gain: float, limit: float = 0.5, q_ref: Optional[Dict[str, float]] = None,
                 vmax: Optional[float] = None, amax: Optional[float] = None):
        """vmax / amax (12-13, opt-in): the waist's own speed / acceleration limits (the vendor waist model: 1.21 rad/s,
        2.0 rad/s^2) on its command; None: only the arm's cap per tick (run 5, unchanged)."""
        self.tw, self.gain, self.limit = tw, float(gain), float(limit)
        self.vmax_w = None if vmax is None else float(vmax)
        self.amax_w = None if amax is None else float(amax)
        self.vel_w = 0.0
        kin = tw.kin
        self.kin = kin
        self.m = kin.m
        self.d = mujoco.MjData(self.m)
        self.names = list(kin.joints)
        self.adr = np.array([self.m.jnt_qposadr[self.m.joint(j).id] for j in self.names])
        self.wadr = self.m.jnt_qposadr[self.m.joint(WAIST).id]
        self.w0 = float(kin.q0_full[self.wadr])
        self.site = self.m.site("paddle").id
        self.torso = self.m.body("body_link5").id
        lo, hi = kin.profile.safe_range(WAIST)
        self.lo, self.hi = lo + 0.02, hi - 0.02
        self.x_ref = None
        if q_ref is not None:
            self.set_ref(q_ref)
        self.on = True
        self.cmd: Optional[float] = None
        self.rate_bound = 0  # servo ticks where the rate limit held the waist back
        self.ticks = 0
        self.shoulder_shift_max = 0.0
        self.w_log: List[Tuple[float, float]] = []

    def _fwd(self, x: np.ndarray) -> float:
        """Blade forward (torso frame, waist at w0) for arm joints x."""
        self.d.qpos[:] = self.kin.q0_full
        self.d.qpos[self.wadr] = self.w0
        self.d.qpos[self.adr] = x
        mujoco.mj_kinematics(self.m, self.d)
        R = self.d.xmat[self.torso].reshape(3, 3)
        return float(R[:, 0] @ self.d.site_xpos[self.site])

    def set_ref(self, q_ref: Dict[str, float]) -> None:
        self.x_ref = self._fwd(np.array([q_ref[j] for j in self.names]))

    def w(self, q: Dict[str, float]) -> float:
        if self.x_ref is None or not self.on:
            return self.w0
        dx = self._fwd(np.array([q[j] for j in self.names])) - self.x_ref
        return float(np.clip(self.w0 + np.clip(self.gain * dx, -self.limit, self.limit), self.lo, self.hi))

    def tag(self) -> str:
        return f"waist:{self.gain:.3f},{self.limit:.3f},{self.x_ref if self.x_ref is None else round(self.x_ref, 4)}"

    def install(self) -> "WaistTurn":
        tw, kin, wt = self.tw, self.kin, self
        arm = set(self.names)
        orig_set = kin.ik.set_joints

        def set_joints(q):
            orig_set(q)
            if wt.on and WAIST not in q and arm.issubset(q):
                orig_set({WAIST: wt.w(q)})

        kin.ik.set_joints = set_joints
        orig_solve = kin.solve

        def solve(pos_base, normal_base, seed, *args, **kw):
            """Fixed point: solve the arm with the waist held where the last answer puts it."""
            q = dict(seed)
            r = None
            saved = kin.q0_full[wt.wadr]
            try:
                for _ in range(5):
                    w = wt.w(q)
                    kin.q0_full[wt.wadr] = w
                    wt.on = False
                    r = orig_solve(pos_base, normal_base, q, *args, **kw)
                    wt.on = True
                    q = r[1]
                    if abs(wt.w(q) - w) < 1e-3:
                        break
            finally:
                kin.q0_full[wt.wadr] = saved
                wt.on = True
            if r is None or not r[0]:
                return r
            # acceptance with the coupled kinematics (the same tolerances the IK used)
            angle_tol = kw.get("angle_tol", args[4] if len(args) > 4 else 5.0)
            pos_tol = kw.get("pos_tol", 0.01)
            p, R = kin.fk(q)
            pe = float(np.linalg.norm(p - np.asarray(pos_base, float)))
            ae = math.degrees(math.acos(float(np.clip(np.dot(R[:, 2], _unit(normal_base)), -1, 1))))
            probs = []
            if pe > max(pos_tol, 0.01):
                probs.append(f"waist-coupled paddle misses by {pe * 1e3:.0f} mm")
            if ae > angle_tol:
                probs.append(f"waist-coupled face {ae:.0f} deg off")
            return (not probs, q, pe, ae, probs)

        kin.solve = solve
        tw.posture_waist = self
        # the twin's measured paddle: from the measured arm *and* the measured waist
        orig_sync = tw._sync_paddle

        def sync():
            wt.on = False
            saved = kin.q0_full[wt.wadr]
            kin.q0_full[wt.wadr] = float(tw.robot.joint_positions([WAIST])[0])
            try:
                orig_sync()
            finally:
                kin.q0_full[wt.wadr] = saved
                wt.on = True
            sh0 = tw.gate.shoulder_table
            ik = kin.ik
            sh = ik.cfg.get_transform_frame_to_world(ik.shoulder_body, "body").translation()
            # (fk just ran with the measured waist: the shoulder where it really is)
            self.shoulder_shift_max = max(self.shoulder_shift_max,
                                          float(np.linalg.norm(tw.table.to_table(ik._base().inverse().apply(sh)) - sh0)))

        tw._sync_paddle = sync
        # the servo: the waist with every arm command, rate-limited under the cap
        robot = tw.robot
        orig_servo = robot.servo
        vmax = 0.95 * robot.profile.control.max_joint_vel_rad_s / robot.profile.control.joint_servo_rate_hz

        def servo(names, values):
            names = list(names)
            if set(names) == arm and WAIST not in names:
                want = wt.w(dict(zip(names, values)))
                if wt.cmd is None:
                    wt.cmd = float(robot.commanded_positions([WAIST])[0])
                step = float(np.clip(want - wt.cmd, -vmax, vmax))
                if wt.amax_w is not None:  # 12-13: the waist's own limits (discrete-time stop at amax, as head_view)
                    dt = 1.0 / robot.profile.control.joint_servo_rate_hz
                    e, dv, h = want - wt.cmd, wt.amax_w * dt, 0.5 * wt.amax_w * dt
                    vlim = min(vmax / dt, wt.vmax_w if wt.vmax_w is not None else vmax / dt)
                    v_stop = math.copysign(min(vlim, math.sqrt(h * h + 2.0 * wt.amax_w * abs(e)) - h), e)
                    v = wt.vel_w + float(np.clip(v_stop - wt.vel_w, -dv, dv))
                    if abs(e) < abs(v) * dt and abs(e / dt - wt.vel_w) <= dv:
                        v = e / dt
                    wt.vel_w, step = v, v * dt
                wt.rate_bound += int(abs(want - wt.cmd) > abs(step) + 1e-9)
                wt.ticks += 1
                wt.cmd += step
                wt.w_log.append((robot.now(), wt.cmd))
                return orig_servo(names + [WAIST], list(values) + [wt.cmd])
            return orig_servo(names, values)

        robot.servo = servo
        tw.rally.stance_tag = (getattr(tw.rally, "stance_tag", None) or "") + "|" + self.tag()
        return self

    def summary(self) -> dict:
        w = np.array([x[1] for x in self.w_log]) if self.w_log else np.zeros(1)
        return {"gain_rad_per_m": self.gain, "limit_rad": self.limit, "range_deg": round(math.degrees(float(w.max() - w.min())), 1),
                "rate_bound_ticks": self.rate_bound, "servo_ticks": self.ticks,
                "shoulder_shift_max_m": round(self.shoulder_shift_max, 3)}


# --- the human reference: a player from published joint angles ---------------------------------------
# Keyframes of a forehand from JSSM20 (shoulder flexion / abduction / elbow flexion at ready, end of backswing,
# contact, finish), the pelvis turn (hip rotation -30 -> -22 -> +3 deg), trunk forward ~25 deg, knees ~40 deg
# and ABB20's phase durations (backswing 0.5 s, hit 0.1 s, follow-through 0.2 s, back to ready 0.4 s). The
# humeral rotation and the free arm are not tabulated: set by eye (medial rotation drives the forehand; the
# free arm ~30 deg flexion, elbow ~90 deg). A kinematic picture of the published numbers, not a recording.
REF_KEYS = {  # t (s from contact): (pelvis yaw, trunk lean, sh flex, sh abd, humeral medial rot, elbow flex, free sh flex)
    -0.75: (-5.0, 25.0, 18.0, 4.0, 35.0, 68.0, 30.0),
    -0.60: (-5.0, 25.0, 18.0, 4.0, 35.0, 68.0, 30.0),
    -0.10: (-30.0, 26.0, 2.0, 24.0, 5.0, 44.0, 30.0),
    0.00: (-22.0, 28.0, 31.0, 27.0, 40.0, 47.0, 38.0),
    0.20: (3.0, 24.0, 82.0, 48.0, 70.0, 72.0, 15.0),
    0.60: (-5.0, 25.0, 18.0, 4.0, 35.0, 68.0, 30.0),
}


REF_LEAD = (0.06, 0.03)  # s: pelvis / shoulder ahead of the elbow (tennis proxy: pelvis peaks ~75 ms before impact)


def _ref_angles(t: float) -> np.ndarray:
    """Keyframe angles at t: a shape-preserving cubic through the keys (PCHIP: moving through contact, no
    overshoot), held outside them."""
    global _REF_SPLINE
    if _REF_SPLINE is None:
        from scipy.interpolate import PchipInterpolator

        ks = sorted(REF_KEYS)
        _REF_SPLINE = (ks[0], ks[-1], PchipInterpolator(ks, np.array([REF_KEYS[k] for k in ks]), axis=0))
    lo, hi, f = _REF_SPLINE
    return np.asarray(f(min(max(t, lo), hi)), float)


_REF_SPLINE = None


def _rot(axis, ang):
    axis = _unit(axis)
    K = _skew(axis)
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def reference_player(t: float, right_shoulder: np.ndarray, height: float = 1.75, fwd=(1.0, 0.0, 0.0)) -> np.ndarray:
    """23 x 3 keypoints (roplay.rally.human.JOINTS, table frame) of the reference player at t s from contact,
    standing so its racket shoulder is at `right_shoulder` in the ready stance, facing `fwd`."""
    from roplay.rally.human import J, JOINTS, hand_points

    s = height / 1.75
    # the kinetic chain: the pelvis runs REF_LEAD[0] s ahead of the keys, the shoulder REF_LEAD[1], the elbow on time
    a_p, a_s, a_e = _ref_angles(t + REF_LEAD[0]), _ref_angles(t + REF_LEAD[1]), _ref_angles(t)
    psi, lean, phi, alpha, rho, eps, phi_o = np.radians([a_p[0], a_p[1], a_s[2], a_s[3], a_s[4], a_e[5], a_s[6]])
    f0 = _unit(np.array([fwd[0], fwd[1], 0.0]))
    up = np.array([0.0, 0.0, 1.0])
    left0 = np.cross(up, f0)
    Rz = _rot(up, psi)
    f, left = Rz @ f0, Rz @ left0
    # trunk: leaned forward about its own left axis
    Rl = _rot(left, lean)
    spine = Rl @ up
    fwd_t = Rl @ f  # the chest's forward
    L_sp, half_sh, half_hip = 0.50 * s, 0.19 * s, 0.11 * s
    a_up, a_lo, r_c = 0.30 * s, 0.27 * s, 0.19 * s
    # place the pelvis so the ready stance's right shoulder lands on `right_shoulder`
    psi0, lean0 = np.radians(REF_KEYS[-0.75][0]), np.radians(REF_KEYS[-0.75][1])
    f_r, l_r = _rot(up, psi0) @ f0, _rot(up, psi0) @ left0
    sp_r = _rot(l_r, lean0) @ up
    pel = np.asarray(right_shoulder, float) - (sp_r * L_sp - l_r * half_sh)
    pel_t = pel  # the pelvis turns about its own centre
    neck = pel_t + spine * L_sp
    P = {}
    P["r_hip"], P["l_hip"] = pel_t - left * half_hip, pel_t + left * half_hip
    P["r_sho"], P["l_sho"] = neck - left * half_sh, neck + left * half_sh
    head = neck + spine * 0.13 * s + fwd_t * 0.05 * s
    P["nose"] = head + fwd_t * 0.09 * s
    for sd, sg in (("l", 1), ("r", -1)):
        P[f"{sd}_eye"] = head + fwd_t * 0.07 * s + left * sg * 0.032 * s + up * 0.03 * s
        P[f"{sd}_ear"] = head + left * sg * 0.075 * s
    # legs: feet fixed (the ready stance's, right foot a little back), knees bent forward
    from roplay.rally.human import _two_link

    floor_z = -0.76
    pel_r = pel
    for sd, sg, back in (("r", -1, 0.08), ("l", 1, -0.04)):
        foot = pel_r + l_r * sg * 0.24 * s - f_r * back * s
        foot[2] = floor_z + 0.07 * s
        knee, _ = _two_link(P[f"{sd}_hip"], foot, 0.43 * s, 0.43 * s, P[f"{sd}_hip"] + f_r * 1.0 - up * 0.4)
        P[f"{sd}_knee"], P[f"{sd}_ank"] = knee, foot
    # racket arm (right): upper arm from hanging, flexed forward, abducted outward (-left)
    down = -spine
    u = _unit(_rot(-fwd_t, alpha) @ (_rot(left, -phi) @ down))  # flexion about the left axis, abduction about -forward
    # the elbow bends the forearm toward the chest's forward, turned medially (+left) by the humeral rotation
    b0 = _unit(fwd_t - (fwd_t @ u) * u)
    m0 = _unit(np.cross(u, b0))
    if m0 @ left < 0:
        m0 = -m0
    bend = math.cos(rho) * b0 + math.sin(rho) * m0
    fa = _unit(math.cos(eps) * u + math.sin(eps) * bend)
    S = P["r_sho"]
    E = S + u * a_up
    W = E + fa * a_lo
    # the racket: the hand in line with the forearm, tipped up ~30 deg (radial deviation / extension: shakehand)
    h = _unit(fa + 0.55 * _unit(up - (up @ fa) * fa))
    palm = _unit(fwd_t - (fwd_t @ h) * h)
    P["r_elb"], P["r_wri"] = E, W
    ip, mp, pp = hand_points(W, h, palm, 1.0, s)
    P["r_index"], P["r_middle"], P["r_pinky"] = ip, mp, pp
    # free arm: flexed forward, a little out, elbow ~90 deg with the forearm across the front
    uo = _unit(_rot(fwd_t, np.radians(12)) @ (_rot(left, -phi_o) @ down))
    bo = _unit(fwd_t - (fwd_t @ uo) * uo)
    mo = _unit(np.cross(uo, bo))
    if mo @ left > 0:
        mo = -mo
    fo = _unit(math.cos(np.radians(88)) * uo + math.sin(np.radians(88)) * (math.cos(0.5) * bo + math.sin(0.5) * mo))
    Eo = P["l_sho"] + uo * a_up
    Wo = Eo + fo * a_lo
    P["l_elb"], P["l_wri"] = Eo, Wo
    ip, mp, pp = hand_points(Wo, fo, -left, -1.0, s)
    P["l_index"], P["l_middle"], P["l_pinky"] = ip, mp, pp
    out = np.full((len(JOINTS), 3), np.nan)
    for k, v in P.items():
        out[J[k]] = v
    return out


def reference_clip(right_shoulder: np.ndarray, fps: float = 100.0, t0: float = -0.75, t1: float = 0.6, **kw):
    """The reference player as a roplay.rally.human.Clip (contact frame at t = 0)."""
    from roplay.rally.human import Clip

    ts = np.arange(t0, t1 + 1e-9, 1.0 / fps)
    X = np.stack([reference_player(float(t), right_shoulder, **kw) for t in ts])
    return Clip(X, fps, int(round(-t0 * fps)), "r", {"note": "published joint angles (JSSM20, ABB20)"},
                source="reference player (roplay.rally.natural.reference_player)", licence="own (from published numbers)",
                eval_only=False, meta={})
