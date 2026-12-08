"""Weighing what the hand holds, from the arm's own joint torques (12-08: "first time it picks up an
item -> auto-weighs -> helps the retry or next time").

    w = Weigher(robot, ik.joints, ik.site, item="obj_4")     # grab() makes one when weighing is on
    w.hold("ref", 0.4)          # fingers closed, the item still standing on the table (the close's own hold)
    ... lift ...
    w.sample("loaded")          # in a still window with the item in the air (the lift probe's own hold)
    est = w.estimate()          # PayloadEstimate: mass_kg +- std_kg, how, joints, residuals

The physics: held still, the arm's joint torques carry the arm's own weight plus the item's. The twin
has the arm's inertias, so the empty arm's gravity torque at any pose is known (`ArmGravity.tau`,
MuJoCo inverse dynamics at zero speed); what is left over is the item: J_p(q)^T (0, 0, -m g) at the
item's centre p, i.e. m times a known vector a(q) per joint (`ArmGravity.per_kg`). m comes from a
weighted least-squares fit over the shoulder and elbow joints (1-4 by default: the wrist joints carry
little of it and more noise). A vertical offset of the item's centre below the grasp point changes
nothing (a vertical force along a vertical offset has no moment), only a horizontal one does: the
item's believed centre relative to the hand at the close is carried into the loaded pose.

Two ways to cancel what the model gets wrong (the real arm's torque offsets, the cable, the model's
masses):
- differential ("ref"): a window just before the lift (fingers closed, the table carrying the item) at
  almost the same pose. Whatever is a smooth function of the pose cancels; the model only has to get
  the 1-2 cm between the two poses right. What is left is the joints' static friction: an arm that came
  down to the grasp settles with friction holding it up, one that went up settles the other way, so the
  difference is biased up by up to 2 x the friction torque (STICTION_* below; the calibration measures
  it as the hysteresis between approaching a pose from above and from below).
- absolute ("bias"): only the loaded window, against a calibrated empty-arm bias model
  (`BiasModel`, fitted from the robot-day calibration run, roplay/runtime/g2/payload_calib.py).

Every estimate says how sure it is: each joint's residual variance = its sample noise over the window(s)
+ its systematic band (friction, the bias model's residual); the fit's std is inflated by the reduced
chi^2 when the joints disagree more than that. Never more certain than WEIGH_FLOOR_KG.

Switches (configs/motion_timing.yaml): `weigh` -- on (default): the real robot weighs (read-only: it reads
the joints in holds the plan already has); the rehearsal twin doesn't (it would only weigh its own guess, and
its recorded trajectory stays sample for sample what it was); `twin`: the twin weighs too (the bench, tests);
off. `weigh_hold_s` (default 0: no extra hold; > 0: hold this long after the lift when the lift probe is
off, so there is a loaded window). Env ROPLAY_WEIGH, ROPLAY_WEIGH_HOLD_S.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

G = 9.81
WEIGH_JOINTS = (0, 1, 2, 3)  # arm joints 1-4 (shoulder and elbow) carry the item's moment
SAMPLE_DT = 0.05  # s between readings in a window
SKIP_S = 0.1  # s at the start of a window not used (the arm settling from the move before it)
WEIGH_FLOOR_KG = 0.010  # never claims to know a mass better than this
STATIC_RAD = 0.004  # a window whose joints moved more than this isn't still: not used
# The joints' static friction (twin: g2_model.ARM_FRICTION_FIT, N*m; the calibration measures the real one as
# half the hysteresis between coming into a pose from above and from below). A joint that came to rest
# moving one way holds about FRICTION_ALPHA x its friction more torque that way (`friction_side`).
FRICTION_ALPHA = 0.8  # share of the friction band a joint keeps on the side it came to rest from (twin fit)
DIR_MIN_RAD = 0.002  # a joint that moved less than this into a pose: its friction side is unknown


def weigh_mode() -> str:
    """`weigh` in configs/motion_timing.yaml (default on), env ROPLAY_WEIGH: "on" | "twin" | "off"."""
    v = os.environ.get("ROPLAY_WEIGH")
    if v is None or not v.strip():
        from roplay.motion import timing

        v = timing._config().get("weigh", True)
    if isinstance(v, bool):
        return "on" if v else "off"
    v = str(v).strip().lower()
    return "twin" if v == "twin" else "on" if v in ("on", "1", "true", "yes") else "off"


def weigh_on(robot=None) -> bool:
    """Weigh on this robot: the real one (sees_truth False) when on; any robot with `twin`."""
    mode = weigh_mode()
    if mode == "twin":
        return True
    return mode == "on" and (robot is None or not getattr(robot, "sees_truth", True))


def weigh_hold_s() -> float:
    """`weigh_hold_s` (default 0: no hold of its own), env ROPLAY_WEIGH_HOLD_S."""
    v = os.environ.get("ROPLAY_WEIGH_HOLD_S")
    if v is None or not v.strip():
        from roplay.motion import timing

        v = timing._config().get("weigh_hold_s", 0.0)
    try:
        return max(0.0, float(v))
    except (TypeError, ValueError):
        return 0.0


# --- the model ------------------------------------------------------------------------------------
class ArmGravity:
    """The empty arm's gravity torques and the per-kg torques of a point load, from the twin's model
    (its inertias: the vendor URDF's). A scratch MjData: nothing of the caller's state is touched."""

    def __init__(self, model, joints: Sequence[str], site: str, qpos0=None):
        import mujoco

        self.m = model
        self.d = mujoco.MjData(model)
        if qpos0 is not None and len(qpos0) == model.nq:
            self.d.qpos[:] = qpos0
        self.joints = list(joints)
        self.dof = [int(model.jnt_dofadr[model.joint(n).id]) for n in self.joints]
        self.qadr = [int(model.jnt_qposadr[model.joint(n).id]) for n in self.joints]
        self.site = model.site(site).id
        self.fric = np.array([float(model.dof_frictionloss[d]) for d in self.dof])

    def _set(self, q) -> None:
        import mujoco

        self.d.qpos[self.qadr] = np.asarray(q, float)
        self.d.qvel[:] = 0.0
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def tau(self, q) -> np.ndarray:
        """Gravity torque per arm joint at arm joints q (N*m; what a still, empty arm reads)."""
        import mujoco

        self._set(q)
        mujoco.mj_comVel(self.m, self.d)
        out = np.zeros(self.m.nv)
        mujoco.mj_rne(self.m, self.d, 0, out)
        return out[self.dof].copy()

    def tcp(self, q):
        """(position, rotation matrix) of the TCP site at arm joints q."""
        self._set(q)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def per_kg(self, q, offset_tcp: Optional[Sequence[float]] = None) -> np.ndarray:
        """Torque per arm joint of 1 kg held at the TCP (plus `offset_tcp`, in the TCP's frame): J_p^T (0,0,-g)."""
        import mujoco

        p, R = self.tcp(q)
        if offset_tcp is not None:
            p = p + R @ np.asarray(offset_tcp, float)
        body = int(self.m.site_bodyid[self.site])
        jacp = np.zeros((3, self.m.nv))
        mujoco.mj_jac(self.m, self.d, jacp, None, p, body)
        # mj_rne's bias is the torque that HOLDS the arm up; a weight adds to it: + J^T (0, 0, m g)
        return (jacp[:, self.dof].T @ np.array([0.0, 0.0, G]))


# --- windows --------------------------------------------------------------------------------------
@dataclass
class Window:
    q: List[float]
    tau: List[float]
    tau_std: List[float]
    n: int
    dur_s: float
    q_span: float  # rad: the most any joint moved in the window

    @property
    def still(self) -> bool:
        return self.q_span <= STATIC_RAD


def window_of(samples: Sequence[tuple], skip_s: float = SKIP_S) -> Optional[Window]:
    """samples: (t, q[], tau[]). The ones after the first skip_s (all of them if that leaves < 2)."""
    if not samples:
        return None
    t0 = samples[0][0]
    use = [s for s in samples if s[0] - t0 >= skip_s - 1e-9]
    if len(use) < 2:
        use = list(samples)
    Q = np.array([s[1] for s in use], float)
    T = np.array([s[2] for s in use], float)
    return Window(q=Q.mean(0).tolist(), tau=T.mean(0).tolist(),
                  tau_std=(T.std(0, ddof=1) if len(T) > 1 else np.zeros(T.shape[1])).tolist(), n=len(use),
                  dur_s=float(use[-1][0] - use[0][0]), q_span=float((Q.max(0) - Q.min(0)).max()))


# --- the calibrated bias (robot day) ----------------------------------------------------------------
@dataclass
class BiasModel:
    """The real arm's effort minus the twin's gravity torque, per joint: k_i * G_i(q) + b_i (a torque
    constant's error and an offset), with its residual std and the static friction band (half the
    hysteresis between approaching a pose from above and from below). Fitted by `fit_bias`."""
    joints: List[str]
    k: List[float]
    b: List[float]
    resid_std: List[float]
    friction: List[float]
    n_poses: int = 0
    source: str = ""

    def predict(self, g: np.ndarray) -> np.ndarray:
        return np.asarray(self.k) * g + np.asarray(self.b)

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, path: Optional[Path] = None) -> Optional["BiasModel"]:
        p = Path(path) if path else bias_path()
        try:
            return cls(**json.loads(p.read_text()))
        except (OSError, ValueError, TypeError):
            return None


def bias_path() -> Path:
    return Path(os.environ.get("ROPLAY_DATA", "/data/roplay")) / "payload" / "arm_bias.json"


def fit_bias(rows: Sequence[Dict], grav: ArmGravity, source: str = "") -> BiasModel:
    """rows: one per still, empty-handed hold of the calibration run: {"q": [arm joints], "tau": [effort],
    "dir": +1 (came up into the pose) / -1 (came down)}. Per joint, least squares of
    tau - G(q) = (k - 1) G(q) + b + dir * f; f (friction) >= 0 from the up/down pairs."""
    joints = grav.joints
    n = len(joints)
    G_ = np.array([grav.tau(r["q"]) for r in rows])
    T = np.array([r["tau"] for r in rows], float)
    S = np.array([float(r.get("dir", 0)) for r in rows])
    k, b, f, sd = [], [], [], []
    for i in range(n):
        A = np.column_stack([G_[:, i], np.ones(len(rows)), S])
        x, *_ = np.linalg.lstsq(A, T[:, i], rcond=None)
        res = T[:, i] - A @ x
        k.append(float(x[0]))
        b.append(float(x[1]))
        f.append(float(abs(x[2])))
        sd.append(float(np.sqrt(np.sum(res ** 2) / max(1, len(rows) - 3))))
    return BiasModel(joints=list(joints), k=k, b=b, resid_std=sd, friction=f, n_poses=len(rows), source=source)


# --- the estimate ------------------------------------------------------------------------------------
@dataclass
class PayloadEstimate:
    mass_kg: float
    std_kg: float
    how: str  # "ref" (differential) | "bias" (calibrated absolute) | "model" (raw model, uncalibrated)
    joints: List[str]
    resid_nm: List[float]  # what the fit leaves per joint
    chi2: float
    ok: bool
    why: str = ""
    windows: Dict[str, Dict] = field(default_factory=dict)

    def as_dict(self) -> Dict:
        d = asdict(self)
        for k in ("mass_kg", "std_kg", "chi2"):
            d[k] = round(float(d[k]), 4) if math.isfinite(float(d[k])) else None
        d["resid_nm"] = [round(float(x), 3) for x in d["resid_nm"]]
        return d


def came_from(q_before: Optional[Sequence[float]], q_now: Sequence[float], min_rad: float = DIR_MIN_RAD) -> np.ndarray:
    """Per joint, which way it moved into a still pose: +1 / -1, or 0 (moved less than min_rad, or unknown)."""
    if q_before is None:
        return np.zeros(len(q_now))
    dq = np.asarray(q_now, float) - np.asarray(q_before, float)
    return np.where(np.abs(dq) >= min_rad, np.sign(dq), 0.0)


def friction_side(s: np.ndarray, fr: np.ndarray, alpha: float = FRICTION_ALPHA) -> tuple:
    """A joint that came to rest moving in direction s holds about alpha * f * s more torque than the static
    load (its motor pushed through the friction, then it stuck there). Returns (expected torque, its variance):
    a known side leaves a (1 - alpha) band, an unknown one (s = 0) the whole +-f band."""
    s = np.asarray(s, float)
    known = s != 0
    mean = alpha * fr * s
    var = np.where(known, ((1.0 - alpha) * fr) ** 2 / 3.0, fr ** 2 / 3.0)
    return mean, var


def estimate(grav: ArmGravity, loaded: Window, ref: Optional[Window] = None, bias: Optional[BiasModel] = None,
             use: Sequence[int] = WEIGH_JOINTS, offset_tcp: Optional[Sequence[float]] = None,
             friction: Optional[Sequence[float]] = None, noise_floor_nm: float = 0.0,
             s_loaded: Optional[Sequence[float]] = None, s_ref: Optional[Sequence[float]] = None,
             alpha: Optional[float] = None) -> PayloadEstimate:
    """The held mass from a loaded window, against a reference window (differential) if given, else the
    bias model, else the raw model. `friction`: each joint's static friction band (N*m; default the bias
    model's, else the twin's frictionloss). `s_loaded` / `s_ref`: the side each joint came to rest from in
    each window (`came_from`; None = unknown): the friction's expected share is taken out (`friction_side`).
    `noise_floor_nm`: a per-joint sigma floor (the effort's resolution)."""
    idx = [i for i in use if i < len(grav.joints)]
    names = [grav.joints[i] for i in idx]
    nj = len(grav.joints)
    gL = grav.tau(loaded.q)
    tL = np.asarray(loaded.tau, float)
    a = grav.per_kg(loaded.q, offset_tcp)
    fr = np.asarray(friction if friction is not None else (bias.friction if bias else grav.fric), float)
    al = FRICTION_ALPHA if alpha is None else float(alpha)
    sL = np.zeros(nj) if s_loaded is None else np.asarray(s_loaded, float)
    fL, vL = friction_side(sL, fr, al)
    var = np.asarray(loaded.tau_std, float) ** 2 / max(1, loaded.n) + vL
    if ref is not None:
        gR = grav.tau(ref.q)
        sR = np.zeros(nj) if s_ref is None else np.asarray(s_ref, float)
        fR, vR = friction_side(sR, fr, al)
        r = (tL - gL - fL) - (np.asarray(ref.tau, float) - gR - fR)
        var = var + np.asarray(ref.tau_std, float) ** 2 / max(1, ref.n) + vR
        how = "ref"
    elif bias is not None:
        r = tL - bias.predict(gL) - fL
        var = var + np.asarray(bias.resid_std, float) ** 2
        how = "bias"
    else:
        r = tL - gL - fL
        how = "model"
    var = np.maximum(var, noise_floor_nm ** 2 + 1e-8)
    ai, ri, wi = a[idx], r[idx], 1.0 / var[idx]
    info = float(np.sum(wi * ai * ai))
    def _w(w: Window, s) -> Dict:  # (the raw means too: a robot-day refit needs nothing else)
        return {"n": w.n, "dur_s": round(w.dur_s, 3), "q_span_mrad": round(w.q_span * 1e3, 2),
                "q": [round(float(x), 5) for x in w.q], "tau": [round(float(x), 4) for x in w.tau],
                "tau_std": [round(float(x), 4) for x in w.tau_std], "side": [int(x) for x in s]}

    win = {"loaded": _w(loaded, sL)}
    if ref is not None:
        win["ref"] = _w(ref, sR)
    if info <= 0 or not np.isfinite(info):
        return PayloadEstimate(0.0, math.inf, how, names, [], 0.0, False, "no lever on these joints", win)
    m = float(np.sum(wi * ai * ri) / info)
    res = ri - m * ai
    dof = max(1, len(idx) - 1)
    chi2 = float(np.sum(wi * res * res) / dof)
    std = math.sqrt(1.0 / info) * math.sqrt(max(1.0, chi2))
    std = max(std, WEIGH_FLOOR_KG)
    why, ok = "", True
    if not loaded.still or (ref is not None and not ref.still):
        ok, why = False, "the arm wasn't still in a window"
    return PayloadEstimate(m, std, how, names, res.tolist(), chi2, ok, why, win)


# --- in a grab ---------------------------------------------------------------------------------------
class Weigher:
    """Reads the arm's joints and efforts in the holds a grab already has. Never moves anything, never
    raises into the grab (a reading that fails just leaves no estimate)."""

    def __init__(self, robot, joints: Sequence[str], site: str, item: Optional[str] = None):
        self.r, self.joints, self.site, self.item = robot, list(joints), site, item
        self.samples: Dict[str, List[tuple]] = {"ref": [], "loaded": []}
        self.offset_tcp: Optional[np.ndarray] = None
        self.before: Dict[str, List[float]] = {}  # kind -> arm joints where the move into that window started
        self.errors = 0

    @staticmethod
    def able(robot) -> bool:
        return callable(getattr(robot, "joint_efforts", None)) and getattr(robot, "m", None) is not None

    def sample(self, kind: str) -> None:
        try:
            q = self.r.joint_positions(self.joints)
            tau = self.r.joint_efforts(self.joints)
            if tau is None or any(x is None for x in tau):
                return
            self.samples[kind].append((float(self.r.now()), [float(x) for x in q], [float(x) for x in tau]))
        except Exception:  # noqa: BLE001 -- weighing is a side reading: never stops a pick
            self.errors += 1

    def hold(self, kind: str, total_s: float, dt: float = SAMPLE_DT) -> None:
        """Let total_s pass (as robot.advance / wait would), reading every dt."""
        step = getattr(self.r, "advance", None) or self.r.wait
        n = max(1, int(round(total_s / dt)))
        rest = total_s - n * dt
        for _ in range(n):
            step(dt)
            self.sample(kind)
        if rest > 1e-9:
            step(rest)

    def mark(self, kind: str) -> None:
        """Where the move into a window starts (the measured joints now)."""
        try:
            self.before[kind] = [float(x) for x in self.r.joint_positions(self.joints)]
        except Exception:  # noqa: BLE001
            self.errors += 1

    def note_item(self) -> None:
        """At the ref window: the item's believed centre relative to the TCP (the mirror's / twin's body)."""
        try:
            m, d = self.r.m, self.r.d
            if self.item is None or d is None:
                return
            grav = ArmGravity(m, self.joints, self.site, qpos0=d.qpos)
            p, R = grav.tcp(self.r.joint_positions(self.joints))
            c = np.asarray(d.body(self.item).xpos, float)
            self.offset_tcp = R.T @ (c - p)
        except Exception:  # noqa: BLE001
            self.offset_tcp = None

    def estimate(self, bias: Optional[BiasModel] = None, skip_s: float = SKIP_S) -> Optional[PayloadEstimate]:
        try:
            L = window_of(self.samples["loaded"], skip_s=skip_s)
            if L is None:
                return None
            R = window_of(self.samples["ref"])
            d = getattr(self.r, "d", None)
            grav = ArmGravity(self.r.m, self.joints, self.site, qpos0=None if d is None else d.qpos)
            off = self.offset_tcp
            if off is not None:  # only the horizontal part matters; keep it, cap it (a wild belief won't swing it)
                off = np.clip(off, -0.1, 0.1)
            sR = came_from(self.before.get("ref"), R.q) if R is not None else None
            sL = came_from(self.before.get("loaded", None if R is None else R.q), L.q)
            if sR is not None:  # a joint the line in hardly moved: it came to rest as the reverse of the lift (the
                sR = np.where(sR == 0, -sL, sR)  # line in goes down, the lift up: twin 12-08, 4 of 4 joints)
            return estimate(grav, L, R, bias=bias if R is None else None, offset_tcp=off, s_loaded=sL, s_ref=sR)
        except Exception as e:  # noqa: BLE001
            self.errors += 1
            return PayloadEstimate(0.0, math.inf, "none", [], [], 0.0, False, f"{type(e).__name__}: {e}")


def width_check(reading_m: float, planned_width_m: float, stall_m: Optional[float], reading_offset_m: float = 0.0
                ) -> Dict[str, float]:
    """The item's size along the grip from the fingers' stalled reading: the finger model maps the planned width
    to the reading it should stall at (stall_m, plus the robot's reading offset); a reading off by e means the item
    is about e wider / narrower there (the model's local slope is ~1). Without a stall model: the reading itself."""
    if stall_m is None:
        w = reading_m - reading_offset_m
    else:
        w = planned_width_m + (reading_m - (stall_m + reading_offset_m))
    return {"width_m": round(float(w), 4), "planned_m": round(float(planned_width_m), 4),
            "off_m": round(float(w - planned_width_m), 4), "reading_m": round(float(reading_m), 4)}


# --- command line: the robot-day fit and the weighed-items report ------------------------------------------
def robot_model():
    """The twin's robot model alone (no scene): what the weighing's gravity model needs."""
    from roplay.sim.g2_model import load_model

    return load_model().compile()


def tcp_site(joints: Sequence[str]) -> str:
    return "left_tool_tcp" if any("_arm_l_" in j for j in joints) else "right_tool_tcp"


def fit_file(path: Path, out: Optional[Path] = None) -> BiasModel:
    """payload_calib.py's JSON -> the bias model (saved to `out`, default bias_path())."""
    cal = json.loads(Path(path).read_text())
    grav = ArmGravity(robot_model(), cal["joints"], tcp_site(cal["joints"]))
    rows = [r for r in cal["rows"] if r.get("q_span", 0.0) <= 5 * STATIC_RAD]
    bm = fit_bias(rows, grav, source=str(path))
    bm.save(Path(out) if out else bias_path())
    return bm


def report(truth: Dict[str, float], memory_path: Optional[Path] = None) -> List[Dict]:
    """Weighed (kitchen scale, grams by item name) vs the robot's estimates: per item in the item memory whose
    names match a truth name, each usable weighing's error. The rows for the report table."""
    from roplay.storage.item_memory import ItemMemory

    mem = ItemMemory(memory_path) if memory_path else ItemMemory.for_writing()
    rows: List[Dict] = []
    if mem is None:
        return rows
    for name, grams in truth.items():
        hit = mem.match([name], None)
        if hit is None:
            rows.append({"item": name, "truth_g": grams, "memory": None})
            continue
        rec = mem.get(hit[0])
        for w in rec.usable_weighings():
            est, sd = 1e3 * float(w["mass_kg"]), 1e3 * float(w["std_kg"])
            rows.append({"item": name, "truth_g": grams, "memory": rec.id, "est_g": round(est, 1),
                         "std_g": round(sd, 1), "err_g": round(est - grams, 1),
                         "z": round((est - grams) / max(1e-6, sd), 2), "how": w.get("how"), "grip": w.get("grip")})
    return rows


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="payload weighing: robot-day fit and report")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="fit the empty-arm bias model from payload_calib.py's JSON")
    f.add_argument("calib")
    f.add_argument("--out", default="")
    r = sub.add_parser("report", help="the item memory's weighings vs kitchen-scale grams (YAML {name: grams})")
    r.add_argument("truth")
    r.add_argument("--memory", default="")
    a = ap.parse_args(argv)
    if a.cmd == "fit":
        bm = fit_file(Path(a.calib), Path(a.out) if a.out else None)
        for j, k, b, f_, s in zip(bm.joints, bm.k, bm.b, bm.friction, bm.resid_std, strict=True):
            print(f"{j:22s} k {k:6.3f}  b {b:+7.3f} N*m  friction {f_:5.3f} N*m  resid {s:5.3f} N*m")
        print(f"-> {a.out or bias_path()} ({bm.n_poses} holds)")
        return 0
    import yaml

    truth = {str(k): float(v) for k, v in (yaml.safe_load(Path(a.truth).read_text()) or {}).items()}
    rows = report(truth, memory_path=Path(a.memory) if a.memory else None)
    for x in rows:
        print(json.dumps(x))
    errs = [x["err_g"] for x in rows if x.get("err_g") is not None]
    if errs:
        rms = math.sqrt(sum(e * e for e in errs) / len(errs))
        inside = sum(abs(x["z"]) <= 2 for x in rows if x.get("z") is not None) / len(errs)
        print(f"{len(errs)} weighings: RMS error {rms:.1f} g, mean {sum(errs) / len(errs):+.1f} g, "
              f"{100 * inside:.0f} % within 2 std")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
