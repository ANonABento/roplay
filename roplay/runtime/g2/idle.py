"""The idle layer's motion (character controller plan 12-12 §3 M4): a small breathing-like torso and head motion around
the pose the robot rests in, while nobody gestures. Pure functions here; the session's thread that plays it and hands
the body over is roplay.social.idle_layer; the twin rehearsals are RealGestures.idle_plan.

Safety stays "only what was rehearsed plays" (plan §2.2):

1. **A cleared box.** Around the rest pose ("home": every arm, torso and head joint where the robot rests), each idle
   joint may move +-its breath amplitude (`box`). The box is cleared in the twin once per home, scene and speed class
   (RealGestures.idle_plan): a tour of every corner of it (`box_knots`, each corner reached and left at rest), every
   other joint at home, rehearsed like any gesture piece and judged by check_rehearsal (contacts, self-collision,
   clearance, the guard).
2. **The breath is rehearsed too**, rest to rest from home (`breath_knots`), and must lie inside the cleared box
   (`out_of_box`), every other joint at home.
3. **Played slower than rehearsed.** The breath is rehearsed at `rehearse_s` and played over `period_s` (`slowed`):
   slowing a cleared path sweeps the same space at lower speed (plan §2.2, "slowing down is free"); every played row
   lies between two rehearsed rows and still goes through check_plan and RealG2's per-tick checks. The point: the way
   back to home when the idle must give the body up (a gesture, the glance) runs along the rehearsed rows at up to
   their own (faster) pace -- brake.from_rest over the rehearsed plan, the M2 rewind -- so a yield takes at most half
   a rehearsed breath, not half a played one.

Numbers: configs/gestures/character.yaml `idle` (each with its source).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

IDLE = "idle"  # the idle's plans are named idle__<what> (a manifest name is [a-z0-9_]: roplay.skills.manifest)
BREATH = f"{IDLE}__breath"
BOX = f"{IDLE}__box"
# The breath's shape: a raised cosine, (1 - cos 2 pi s) / 2 for s in [0, 1] -- at rest at home at both ends (a join
# pose: the M2 rewind and a pre-emption land there), one smooth swell to the peak and back, no jerk step at the ends
# beyond what the rehearsal's own rest-to-rest ease adds (timing.ease_part).
SWELL = 0.5


class IdleRefused(ValueError):
    """No idle here: the box or the breath did not pass in the twin, or the breath leaves the box."""


@dataclass(frozen=True)
class IdleSpec:
    """character.yaml `idle` (module doc): {joint: the breath's peak, signed rad}, its period, the pace it is
    rehearsed at, and when it may resume after a person's stop."""
    joints: Dict[str, float]
    period_s: float
    rehearse_s: float
    resume_quiet_s: float
    poll_s: float
    yield_wait_s: float

    @classmethod
    def from_config(cls, char: Mapping[str, Any]) -> "IdleSpec":
        c = dict(char.get("idle") or {})
        if not c.get("joints"):
            raise ValueError("character.yaml has no idle.joints")
        return cls({str(j): float(a) for j, a in c["joints"].items()}, float(c["period_s"]), float(c["rehearse_s"]),
                   float(c["resume_quiet_s"]), float(c["poll_s"]), float(c["yield_wait_s"]))

    @property
    def stretch(self) -> float:
        """How many times slower the breath plays than it was rehearsed."""
        return self.period_s / self.rehearse_s


def names_for(home: Mapping[str, float], profile) -> List[str]:
    """The joints an idle plan sets: every arm, torso and head joint home names (skill.rest_joints)."""
    from roplay.factory.gesture.skill import rest_joints

    return [j for j in rest_joints(profile) if j in home]


def _check(home: Mapping[str, float], names: Sequence[str], spec: IdleSpec) -> None:
    if missing := [j for j in spec.joints if j not in names]:
        raise IdleRefused(f"the rest pose does not name the idle joint(s) {', '.join(missing)}")


def box(home: Mapping[str, float], spec: IdleSpec) -> Dict[str, Tuple[float, float]]:
    """{idle joint: (low, high)}: home +- the breath's amplitude (module doc, 1)."""
    return {j: (float(home[j]) - abs(a), float(home[j]) + abs(a)) for j, a in spec.joints.items()}


def _swell(n: int) -> np.ndarray:
    """n samples of the raised cosine over [0, 1] (0 at both ends, 1 at the middle)."""
    s = np.linspace(0.0, 1.0, n)
    return SWELL * (1.0 - np.cos(2.0 * math.pi * s))


def _ease(n: int) -> np.ndarray:
    """n samples of a half cosine from 0 to 1, at rest at both ends (a corner-to-corner move)."""
    s = np.linspace(0.0, 1.0, n)
    return SWELL * (1.0 - np.cos(math.pi * s))


def breath_knots(home: Mapping[str, float], names: Sequence[str], spec: IdleSpec, tape_hz: float) -> np.ndarray:
    """(K, len(names)) knots at `tape_hz` of one breath over `rehearse_s`: home, each idle joint swelled by its signed
    amplitude and back (SWELL), every other joint at home."""
    _check(home, names, spec)
    n = max(3, int(round(spec.rehearse_s * tape_hz)) + 1)
    K = np.repeat(np.array([[float(home[j]) for j in names]]), n, axis=0)
    w = _swell(n)
    for j, a in spec.joints.items():
        K[:, list(names).index(j)] += a * w
    return K


def corners(spec: IdleSpec) -> List[Tuple[float, ...]]:
    """Every corner of the box as signs (+-1 per idle joint), in Gray-code order: one joint changes side per move."""
    d = len(spec.joints)
    out = []
    for i in range(2 ** d):
        g = i ^ (i >> 1)
        out.append(tuple(1.0 if (g >> b) & 1 else -1.0 for b in range(d)))
    return out


def box_knots(home: Mapping[str, float], names: Sequence[str], spec: IdleSpec, tape_hz: float) -> np.ndarray:
    """Knots of the box's clearance tour (module doc, 1): home, then every corner in turn (`corners`), back home; each
    move a half cosine over half a rehearsed breath (rest at every corner), every other joint at home."""
    _check(home, names, spec)
    cols = [list(names).index(j) for j in spec.joints]
    amp = np.array([abs(a) for a in spec.joints.values()])
    base = np.array([float(home[j]) for j in names])
    stops = [base.copy()]
    for c in corners(spec):
        q = base.copy()
        q[cols] += amp * np.array(c)
        stops.append(q)
    stops.append(base.copy())
    n = max(3, int(round(0.5 * spec.rehearse_s * tape_hz)) + 1)
    e = _ease(n)[:, None]
    rows = [stops[0][None]]
    for a, b in zip(stops, stops[1:]):
        rows.append((a + (b - a) * e)[1:])
    return np.vstack(rows)


def out_of_box(names: Sequence[str], rows: np.ndarray, home: Mapping[str, float], spec: IdleSpec,
               tol: float) -> List[str]:
    """What in `rows` (a plan over `names`) leaves the cleared box (module doc, 2): an idle joint outside home +- its
    amplitude, or any other joint off home, by more than `tol` (rad). [] when every row is inside."""
    out = []
    Q = np.asarray(rows, float)
    lim = box(home, spec)
    for k, j in enumerate(names):
        if j not in home:
            continue
        lo, hi = lim.get(j, (float(home[j]), float(home[j])))
        a, b = float(Q[:, k].min()), float(Q[:, k].max())
        if a < lo - tol or b > hi + tol:
            out.append(f"{j} reaches [{a:.4f}, {b:.4f}] rad, outside the cleared box [{lo:.4f}, {hi:.4f}]")
    return out


def slowed(plan, factor: float):
    """`plan` (gesture_player.Plan) played `factor` times slower (module doc, 3): its rows resampled along the same
    path (brake.at_many: every row between two rehearsed rows), ending exactly on its last row. Joins at its start."""
    from roplay.runtime.g2 import brake as BR
    from roplay.runtime.g2 import gesture_player as GP

    if factor < 1.0:
        raise ValueError(f"an idle plan is never played faster than rehearsed (factor {factor:.3f})")
    n = len(plan.q)
    s = np.arange(0.0, n - 1.0, 1.0 / float(factor))
    Q = np.vstack([BR.at_many(plan.q, s), plan.q[-1:]])
    return GP.Plan(list(plan.names), plan.dt, Q, [[0, "idle"]], dict(plan.start), gesture=plan.gesture,
                   rehearsed=plan.rehearsed, source={**plan.source, "slowed": round(float(factor), 4)}, joins=[0])


def manifest(name: str, home: Mapping[str, float], names: Sequence[str], knots: np.ndarray, tape_hz: float,
             summary: str):
    """A piece manifest (skill.PieceSkill: played whole, rest to rest, from its first knot, at full size, no way out)
    for an idle tape over `names`, rehearsed from `home` like any gesture piece."""
    from roplay.factory.gesture.skill import PIECE_ENTRY, REST_PARTS, SPAN_CLIP, gesture_manifest
    from roplay.factory.gesture.timing import Tape

    dur = (len(knots) - 1) / float(tape_hz)
    tape = Tape(list(names), np.asarray(knots, float), float(tape_hz), 1.0, "none", dur)
    m = gesture_manifest(name, tape, summary=summary, parts=list(REST_PARTS), neutral={j: float(home[j]) for j in names},
                         job=f"piece:{IDLE}", min_scale=1.0, core=[0, len(knots) - 1], span=SPAN_CLIP,
                         origin={"kind": IDLE}, note=f"{summary}: the idle layer (roplay.runtime.g2.idle)")
    return m.model_copy(update={"entry": PIECE_ENTRY})


@dataclass
class IdlePlan:
    """A cleared idle for one home: the breath as played (`played`, slowed) and as rehearsed (`fast`: the yield's way
    back runs along it), when its oldest rehearsal ran (time.time()) and the box."""
    played: Any  # gesture_player.Plan
    fast: Any
    stretch: float
    rehearsed_at: float
    home: Dict[str, float]
    box: Dict[str, Tuple[float, float]]
    info: Dict[str, Any]

    def fast_s(self, s_played: float) -> float:
        """A path parameter of `played` (rows) as one of `fast`."""
        return min(float(len(self.fast.q) - 1), float(s_played) / self.stretch)


def corners_reached(names: Sequence[str], rows: np.ndarray, home: Mapping[str, float], spec: IdleSpec,
                    tol: float) -> bool:
    """Did a box tour's rows reach every corner (within `tol`)? (A rehearsal made smaller would not clear the box.)"""
    cols = [list(names).index(j) for j in spec.joints]
    amp = np.array([abs(a) for a in spec.joints.values()])
    base = np.array([float(home[j]) for j in spec.joints])
    Q = np.asarray(rows, float)[:, cols]
    for c in corners(spec):
        target = base + amp * np.array(c)
        if float(np.abs(Q - target).max(axis=1).min()) > tol:
            return False
    return True


__all__ = ["IDLE", "BREATH", "BOX", "IdleRefused", "IdleSpec", "IdlePlan", "box", "breath_knots", "box_knots",
           "corners", "corners_reached", "out_of_box", "slowed", "manifest", "names_for"]
