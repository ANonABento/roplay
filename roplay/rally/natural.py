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
kinetic-chain order (time of each segment's peak speed, waist -> shoulder -> elbow -> wrist) and the blade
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
    "chain_order": (0.67, 1.0, 0.33),  # share of segment pairs peaking proximal -> distal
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
                      float(self.d.qpos[self._yaw]))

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
    'wrist') an angular speed series on t (proximal -> distal order is checked by their peak times)."""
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
        order = [k for k in ("waist", "shoulder", "elbow", "wrist") if k in seg_speed]
        # each segment's speed peak in the forward swing ([-0.3 s, contact])
        fw = (tt >= t_contact - 0.3) & (tt <= t_contact + 0.02)
        peaks = {}
        for k in order:
            s = np.asarray(seg_speed[k], float)[sel]
            if fw.any() and float(s[fw].max()) > 0.05:
                peaks[k] = float(tt[fw][int(np.argmax(s[fw]))] - t_contact)
        ks = [k for k in order if k in peaks]
        pairs = [(a, b) for i, a in enumerate(ks) for b in ks[i + 1:]]
        if pairs:
            out["chain_order"] = sum(peaks[a] <= peaks[b] + 1e-9 for a, b in pairs) / len(pairs)
        out.update({f"peak_t_{k}": v for k, v in peaks.items()})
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
            if self.ik.min_gap(()) < 0.01:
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
