"""What counts as good motion (character controller plan 12-12 §2.6): a gesture's played trajectory scored against the
vendor's own clips, for the factory's gate (roplay.factory.gesture.gate: every generation replay from the reference
pose is scored) and for the controller's clip check.

The criteria and their bars are the vendor's measured numbers (docs/research/vendor_vs_ours_motion_1212.md, "Good
motion criteria to enforce"; the vendor clips' own scores by this code: results/charctl/m4_good_motion.json):

    no_stop     between the first and the last movement, joint-space speed stays at or above STOP_RATIO of its peak
                (declared holds excepted): the vendor waves have 0 interior stops, ours 2 at the stage seams
    bell        each transport (the way in, the way out) has a single-peaked effector speed: less than PLATEAU_SHARE
                of it above PLATEAU_RATIO of its peak (no constant-speed plateau); and the whole gesture's LDLJ (log
                dimensionless jerk of the effector path) at or above LDLJ_MIN
    palm        a wave only: over its stroke (the hand within the top WAVE_TOP of its height range) the palm normal
                faces forward (|x| of the tool frame's x axis, the twin's right_tool_tcp) at or above PALM_MIN; the hand
                at least HAND_UP above and HAND_FWD in front of the shoulder (arm_*_link2)

The effector is the hand (the tool frame of the arm that moves most) when an arm moves, else the joint path (a
head-only nod or shake). Speeds and jerks after a LOWPASS_HZ zero-phase low-pass (the vendor comparison's filter).
Pure numbers in, a score out; the twin model is read for forward kinematics only.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[3]
MODEL = REPO / "data" / "twin" / "g2" / "mj4.0.1" / "g2.xml"  # the twin's model (the vendor comparison's FK)

# --- the bars (vendor_vs_ours_motion_1212.md "Good motion criteria"; the vendor's own values in brackets) -------------
STOP_RATIO = 0.03       # interior stop: joint-space speed under 3 % of its peak (vendor waves: 0 such stops; ours 2)
MOVE_RATIO = 0.05       # "moving": speed at or above 5 % of its peak. The gesture's moving span runs from the first to
#                         the last such sample (the vendor waveOneHand's: 2.74 s by this code, the doc's 2.76 s "moving
#                         time"); stops are looked for inside it, LDLJ is measured over it
PLATEAU_RATIO = 0.9     # a plateau: the effector above 90 % of the transport's peak speed ...
PLATEAU_SHARE = 0.2     # ... for 20 % of the transport or more (vendor raises: single-peaked bells)
LDLJ_MIN = -12.5        # whole-gesture LDLJ at or above (vendor waveOneHand -11.4, waveTwoHand -13.1; ours -14.1)
PALM_MIN = 0.9          # palm normal toward the addressee (vendor 0.96 / 0.92; ours 0.72, ~43 deg off)
HAND_UP = 0.2           # m, hand above the shoulder (vendor +0.24 / +0.27)
HAND_FWD = 0.3          # m, hand in front of the shoulder (vendor +0.44 / +0.44; ours +0.10)
LOWPASS_HZ = 8.0        # the comparison's zero-phase low-pass before velocities and jerks
WAVE_TOP = 0.8          # a wave's stroke: the hand within the top 20 % of its height range (its raise reached 80 %)
ARM_MOVES_RAD = 0.05    # an arm "moves" when one of its joints travels more than this (the vendor nod: none; any wave: >1)
MIN_SAMPLES = 8         # fewer samples than this: not scored (LDLJ and the filter need a few)
FILTER_ORDER = 4        # the low-pass's order (Butterworth, forward and back: zero phase)

TOOL = {"r": "right_tool_tcp", "l": "left_tool_tcp"}
SHOULDER = {"r": "arm_r_link2", "l": "arm_l_link2"}  # the shoulder's centre (FK 12-12: the vendor wave's hand is
#                                                      +0.41 m forward, +0.25 m up and 0.006 m lateral of it, the doc's
#                                                      "+0.44 forward, +0.24 up, in line with the shoulder")
ARM_PREFIX = {"r": "idx6", "l": "idx2"}  # the profile's arm joint names (idx61..67 right, idx21..27 left)
PALM_AXIS = 0  # the tool frame's x axis is the palm normal (FK 12-12: |x| 0.951 over the vendor wave's stroke, the
#                doc's 0.96; its z axis is the approach, 0.89 up: the doc's "hand pointing up")


def lowpass(Q: np.ndarray, dt: float) -> np.ndarray:
    """Zero-phase LOWPASS_HZ low-pass of rows `Q` (unchanged when too short or the cut is above Nyquist)."""
    from scipy.signal import butter, filtfilt

    Q = np.asarray(Q, float)
    nyq = 0.5 / float(dt)
    if len(Q) < 3 * (FILTER_ORDER + 1) * 2 or LOWPASS_HZ >= nyq:
        return Q
    b, a = butter(FILTER_ORDER, LOWPASS_HZ / nyq)
    return filtfilt(b, a, Q, axis=0)


def ldlj(P: np.ndarray, dt: float) -> float:
    """Log dimensionless jerk of a path P (n x d), the speed form: -ln(T^3 / v_peak^2 * int |jerk|^2 dt). Min-jerk
    point to point is about -6; more negative is jerkier. (This form over the moving span reproduces the vendor
    comparison: waveOneHand -11.35 here vs -11.4 there, waveTwoHand -13.3 vs -13.1; the path-length form gave -13.0.)"""
    P = np.asarray(P, float)
    if len(P) < MIN_SAMPLES:
        return float("nan")
    v = np.gradient(P, dt, axis=0)
    a = np.gradient(v, dt, axis=0)
    j = np.gradient(a, dt, axis=0)
    T = dt * (len(P) - 1)
    vp = float(np.linalg.norm(v, axis=1).max())
    if vp <= 0.0:
        return float("nan")
    return -math.log(T ** 3 / vp ** 2 * float(np.sum(j * j)) * dt)


@lru_cache(maxsize=1)
def _model():
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(MODEL))
    return m, mujoco.MjData(m)


def hand_frames(names: Sequence[str], Q: np.ndarray, side: str, fixed: Optional[Dict[str, float]] = None
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(hand positions (n, 3), tool rotation matrices (n, 3, 3), shoulder positions (n, 3)) of arm `side` along rows
    `Q` over `names`; every other joint at `fixed` (the pose the gesture played from), else the model's zero. Base
    frame: x forward, z up."""
    import mujoco

    m, d = _model()
    adr = [(int(m.jnt_qposadr[m.joint(j).id]), k) for k, j in enumerate(names) if _has_joint(m, j)]
    site, body = m.site(TOOL[side]).id, m.body(SHOULDER[side]).id
    H, R, S = [], [], []
    d.qpos[:] = 0.0
    for j, v in (fixed or {}).items():
        if j not in names and _has_joint(m, j):
            d.qpos[int(m.jnt_qposadr[m.joint(j).id])] = float(v)
    for q in np.asarray(Q, float):
        for a, k in adr:
            d.qpos[a] = q[k]
        mujoco.mj_kinematics(m, d)
        H.append(d.site_xpos[site].copy())
        R.append(d.site_xmat[site].reshape(3, 3).copy())
        S.append(d.xpos[body].copy())
    return np.array(H), np.array(R), np.array(S)


def _has_joint(m, name: str) -> bool:
    try:
        m.joint(name)
        return True
    except KeyError:
        return False


def moving_arm(names: Sequence[str], Q: np.ndarray) -> Optional[str]:
    """The arm side whose joints travel most (more than ARM_MOVES_RAD), else None (no arm moves)."""
    best, side = ARM_MOVES_RAD, None
    for s, pre in ARM_PREFIX.items():
        cols = [k for k, n in enumerate(names) if n.startswith(pre)]
        if cols:
            travel = float(np.ptp(np.asarray(Q)[:, cols], axis=0).max())
            if travel > best:
                best, side = travel, s
    return side


def _runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    out, a = [], None
    for i, b in enumerate(list(mask) + [False]):
        if b and a is None:
            a = i
        elif not b and a is not None:
            out.append((a, i))
            a = None
    return out


def score(names: Sequence[str], Q: np.ndarray, dt: float, *, transports: Optional[Tuple[int, int]] = None,
          holds: Sequence[Tuple[int, int]] = (), wave: bool = False,
          fixed: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """The §2.6 score of a played trajectory (module doc): rows `Q` (n x len(names)) every `dt` s. `transports`:
    (end of the way in, start of the way out) as row indices (None: no transports to judge -- one stroke); `holds`:
    [first, end) row spans the gesture declares still; `wave`: judge the palm and the hand's place too; `fixed`: the
    joints not in `names`, where they stayed (for the forward kinematics).
    -> {"pass", "fails": [...], "no_stop": {...}, "bell": {...}, "palm": {...} | None}."""
    Q = np.asarray(Q, float)
    if len(Q) < MIN_SAMPLES:
        return {"pass": False, "fails": ["too short to score"], "no_stop": None, "bell": None, "palm": None}
    F = lowpass(Q, dt)
    sp = np.linalg.norm(np.gradient(F, dt, axis=0), axis=1)
    peak = float(sp.max())
    fails: List[str] = []
    # 1. no stop inside the gesture
    moving = np.flatnonzero(sp >= MOVE_RATIO * peak) if peak > 0 else np.array([], int)
    stops: List[Tuple[int, int]] = []
    if len(moving):
        a, b = int(moving[0]), int(moving[-1])
        low = sp < STOP_RATIO * peak
        for h0, h1 in holds:
            low[max(0, h0):max(0, h1)] = False
        stops = [(x + a, y + a) for x, y in _runs(low[a:b + 1])]
    no_stop = {"stops": len(stops), "stop_s": round(sum(y - x for x, y in stops) * dt, 3),
               "at_s": [round(x * dt, 2) for x, _ in stops][:6], "min_share_of_peak": None}
    if len(moving):
        inner = sp[int(moving[0]):int(moving[-1]) + 1]
        no_stop["min_share_of_peak"] = round(float(inner.min() / peak), 4)
    if stops:
        fails.append(f"no_stop: {len(stops)} stop(s) inside the gesture ({no_stop['stop_s']:.2f} s under "
                     f"{STOP_RATIO:.0%} of its peak speed)")
    # 2. bell-shaped transports and a smooth whole
    side = moving_arm(names, Q)
    if side is not None:
        H, R, S = hand_frames(names, F, side, fixed)
        eff = H
        effector = f"hand ({TOOL[side]})"
    else:
        H = R = S = None
        eff = F
        effector = "joints"
    es = np.linalg.norm(np.gradient(eff, dt, axis=0), axis=1)
    bell: Dict[str, Any] = {"effector": effector, "transports": {}}
    lo, hi = (int(moving[0]), int(moving[-1]) + 1) if len(moving) else (0, len(Q))
    em = np.flatnonzero(es >= MOVE_RATIO * float(es.max())) if float(es.max()) > 0 else np.array([], int)
    e0, e1 = (int(em[0]), int(em[-1]) + 1) if len(em) else (lo, hi)
    bell["moving_s"] = round((e1 - e0 - 1) * dt, 2)
    bell["ldlj"] = round(ldlj(eff[e0:e1], dt), 2)
    if not (bell["ldlj"] >= LDLJ_MIN):
        fails.append(f"bell: LDLJ {bell['ldlj']} under {LDLJ_MIN}")
    if transports is not None:
        a, b = transports
        for label, (x, y) in (("in", (lo, max(lo + 1, int(a)))), ("out", (min(int(b), hi - 1), hi))):
            seg = es[x:y]
            if len(seg) < MIN_SAMPLES or float(seg.max()) <= 0.0:
                continue
            share = float(np.mean(seg >= PLATEAU_RATIO * float(seg.max())))
            bell["transports"][label] = {"s": round((y - x) * dt, 2), "plateau_share": round(share, 3),
                                         "peak": round(float(seg.max()), 3)}
            if share >= PLATEAU_SHARE:
                fails.append(f"bell: the way {label} plateaus ({share:.0%} of it over {PLATEAU_RATIO:.0%} of its peak)")
    # 3. a wave: palm forward, the hand high and in front
    palm = None
    if wave:
        if H is None:
            palm = {"why": "no arm moves"}
            fails.append("palm: a wave with no arm moving")
        else:
            z = H[:, 2]
            top = z >= z.min() + WAVE_TOP * (z.max() - z.min())
            rel = (H - S)[top]
            normal = np.abs(R[top][:, 0, PALM_AXIS])
            palm = {"palm_forward": round(float(np.median(normal)), 3),
                    "hand_up_m": round(float(np.median(rel[:, 2])), 3),
                    "hand_fwd_m": round(float(np.median(rel[:, 0])), 3)}
            if palm["palm_forward"] < PALM_MIN:
                fails.append(f"palm: faces {math.degrees(math.acos(min(1.0, palm['palm_forward']))):.0f} deg off "
                             f"forward ({palm['palm_forward']} < {PALM_MIN})")
            if palm["hand_up_m"] < HAND_UP or palm["hand_fwd_m"] < HAND_FWD:
                fails.append(f"palm: the hand {palm['hand_up_m']:+.2f} m up / {palm['hand_fwd_m']:+.2f} m forward of "
                             f"the shoulder (at least {HAND_UP} / {HAND_FWD})")
    return {"pass": not fails, "fails": fails, "no_stop": no_stop, "bell": bell, "palm": palm}


def bars() -> Dict[str, float]:
    return {"stop_ratio": STOP_RATIO, "plateau_ratio": PLATEAU_RATIO, "plateau_share": PLATEAU_SHARE,
            "ldlj_min": LDLJ_MIN, "move_ratio": MOVE_RATIO, "palm_min": PALM_MIN, "hand_up_m": HAND_UP, "hand_fwd_m": HAND_FWD,
            "lowpass_hz": LOWPASS_HZ}


def is_wave(name: str) -> bool:
    """A gesture judged as a wave (the palm criteria): its name says so."""
    return "wave" in str(name).lower()
