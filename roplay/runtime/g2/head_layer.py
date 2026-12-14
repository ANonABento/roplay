"""A head layer over a held pose (character controller plan 12-12 §2.5, M3): nod or shake the head while the arms and
torso hold a gesture's hold (e.g. nodding while in the thinking pose).

Safety stays "only what was rehearsed plays" (plan §2.2):

1. **Pre-check, once per (head clip x hold pose) pair.** The head clip's head columns, as a change from its first
   knot (`layer_deltas`), are added to the hold piece's pose (skill.layer_manifest) and the result is rehearsed in the
   twin from the hold pose like any piece (RealGestures.precheck_layers -> rehearse_in_twin): the head moves while the
   arms hold, and the rehearsal's contact, self-collision and clearance checks judge the pair -- the thinking hand
   sits near the chin. The verdict is cached per pair, pose, scene and speed class (RealGestures.layer_checks), passes
   in the piece cache. A pair that fails is never layered.
2. **One plan, one stream.** A passing layer's rehearsed rows are put INTO the held gesture's chained plan
   (`with_layers`): right after the hold span, each followed by one row of the hold pose (gesture_player.Plan.layers,
   layer_problems). check_plan then checks every layer row (limits, speed, link point) and every step into and out of
   a layer (they are steps between adjacent rows); the tube is set from all the plan's rows, layers included; every
   streamed row still goes through RealG2.servo's per-tick checks and the head stream's step check. Nothing in
   rehearsed.py, motion_gate.py or safety.py changes.
3. **At run time** the gesture runner offers a head clip asked while a gesture plays to that play (`LayerQueue.offer`):
   taken when the playing plan carries a checked layer for it and the stream has not left its hold yet; the player
   streams the layer on the next hold tick (gesture_player.ticks), then the hold goes on. A stop brakes along the
   layer's own rows (gesture_player.play) and rewinds to its first row (a join). Not checked, not carried, or the hold
   ended first: the head clip is queued and plays after the hold, as before M3 (`close` hands back what was not
   played).
"""

from __future__ import annotations

import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# The peak speed of a minimum-jerk move over its mean speed (10t^3 - 15t^4 + 6t^5: the slope at t = 1/2 is 15/8). A
# head clip that does not end where it began (the vendor nod's one-dip cut ends 48 mrad off its first knot on
# idx12_head_joint2, twin 12-12; the session plays its way out after it) is closed by a minimum-jerk return whose peak
# is no faster than the clip's own peak head speed: return time = MIN_JERK_PEAK x distance / that peak.
MIN_JERK_PEAK = 15.0 / 8.0


class LayerRefused(ValueError):
    """A head clip cannot be laid over this hold: nothing is layered (it plays after the hold)."""


def layer_deltas(knots: np.ndarray, joints: Sequence[str], heads: Sequence[str], tape_hz: float) -> np.ndarray:
    """The head clip's head columns as a change from its first knot, every other column zero, ending at no change:
    a clip that ends elsewhere gets a minimum-jerk return appended at no more than its own peak head speed
    (MIN_JERK_PEAK). LayerRefused when the clip moves no head joint."""
    K = np.asarray(knots, float)
    cols = [i for i, j in enumerate(joints) if j in set(heads)]
    if not cols or len(K) < 2:
        raise LayerRefused("the clip moves no head joint")
    D = np.zeros_like(K)
    D[:, cols] = K[:, cols] - K[0, cols]
    if not np.any(D):
        raise LayerRefused("the clip moves no head joint")
    left = D[-1].copy()
    dist = float(np.abs(left).max())
    if dist <= 0.0:
        return D
    peak = float(np.abs(np.diff(D, axis=0)).max()) * float(tape_hz)  # the clip's own peak head speed, rad/s
    n = max(1, int(np.ceil(MIN_JERK_PEAK * dist / peak * float(tape_hz))))
    t = np.arange(1, n + 1) / n
    bell = 10 * t ** 3 - 15 * t ** 4 + 6 * t ** 5
    return np.vstack([D, left[None] * (1.0 - bell)[:, None]])


def fit_share(D: np.ndarray, base: np.ndarray, ranges: Sequence[Tuple[float, float]], least: float) -> float:
    """The largest share (<= 1) of the head deltas `D` (rows x columns, zero at both ends) that keeps `base` + share x D
    inside `ranges` (per column, already narrowed by the retarget's RANGE_EDGE), as the gesture skill plays a clip
    smaller when the full one does not fit (skill.GestureSkill: smaller about its first pose). The ends stay on the
    hold pose whatever the share. LayerRefused under `least` (the clip's own min_scale: smaller reads as nothing)."""
    share = 1.0
    for c, (lo, hi) in enumerate(ranges):
        if not (lo <= base[c] <= hi):
            raise LayerRefused(f"the hold pose is outside the safe range on column {c}")
        top, bot = float(D[:, c].max()), float(D[:, c].min())
        if top > 0.0:
            share = min(share, (hi - base[c]) / top)
        if bot < 0.0:
            share = min(share, (lo - base[c]) / bot)
    if share < least:
        raise LayerRefused(f"only {share:.0%} of it fits the head's safe range over this hold (at least {least:.0%})")
    return share


def with_layers(plan, layers: Sequence[Tuple[str, Dict[str, Any]]], tol: float):
    """`plan` (a chained gesture_player.Plan with one hold span) with each passing layer's rehearsed plan dict
    [(head clip, plan)] put right after the hold span, each followed by one row of the hold pose (module doc, 2):
    a new Plan with `layers`, `joins` (each layer's first row: a stop inside it rewinds there), `holds` and stages
    moved to their new rows. A layer that does not start and end within `tol` of the hold pose on every column, or
    commands a joint the plan does not, is left out. -> (the plan, [(head clip, why it was left out)])."""
    from roplay.runtime.g2.gesture_player import Plan

    if not plan.holds or not layers:
        return plan, []
    h0, h1 = plan.holds[-1]
    pose = plan.q[h1 - 1]
    names = list(plan.names)
    rows: List[np.ndarray] = []
    spans: Dict[str, Tuple[int, int]] = {}
    left: List[Tuple[str, str]] = []
    at = h1
    for clip, lp in layers:
        try:
            L = _layer_rows(lp, names, pose, tol, plan.dt)
        except LayerRefused as e:
            left.append((clip, str(e)))
            continue
        spans[clip] = (at, at + len(L))
        rows += [L, pose[None]]
        at += len(L) + 1
    if not spans:
        return plan, left
    extra = at - h1
    q = np.vstack([plan.q[:h1], *rows, plan.q[h1:]])

    def moved(k: int) -> int:
        return k if k < h1 else k + extra
    holds = [(moved(a), moved(b)) if a >= h1 else (a, b) for a, b in plan.holds]
    joins = sorted({moved(int(j)) for j in plan.joins} | {a for a, _ in spans.values()})
    stages = [[moved(int(k)), s] for k, s in plan.stages] + [[a, f"layer:{c}"] for c, (a, _) in spans.items()]
    stages.sort(key=lambda x: x[0])
    return Plan(names, plan.dt, q, stages, dict(plan.start), gesture=plan.gesture, rehearsed=plan.rehearsed,
                source={**plan.source, "layers": sorted(spans)}, holds=holds, joins=joins, rewind=plan.rewind,
                layers=spans), left


def _layer_rows(lp: Dict[str, Any], names: Sequence[str], pose: np.ndarray, tol: float, dt: float) -> np.ndarray:
    """A layer's rehearsed rows on the plan's columns (the hold pose where it commands nothing)."""
    if abs(float(lp["dt"]) - float(dt)) > 1e-12:
        raise LayerRefused(f"rehearsed at a {lp['dt']} s tick, the plan at {dt} s")
    cols = list(lp["names"])
    if missing := [c for c in cols if c not in names]:
        raise LayerRefused(f"it commands {missing[0]}, which the held gesture does not")
    Q = np.asarray(lp.get("q") or [], float)
    if not len(Q):
        raise LayerRefused("its rehearsal commanded nothing")
    idx = [list(names).index(c) for c in cols]
    L = np.repeat(pose[None], len(Q), axis=0)
    L[:, idx] = Q
    start = np.array([float((lp.get("start") or {}).get(n, pose[i])) for i, n in enumerate(names)])
    for what, row in (("starts", start), ("starts", L[0]), ("ends", L[-1])):
        off = float(np.abs(row - pose).max())
        if off > tol:
            j = names[int(np.argmax(np.abs(row - pose)))]
            raise LayerRefused(f"it {what} {off * 1e3:.1f} mrad from the hold pose ({j}; at most {tol * 1e3:.0f})")
    return L


class LayerQueue:
    """Head clips asked while one gesture plays (module doc, 3). `offer` (the gesture runner's thread), `take` (the
    player's tick), `close` (the player: past the last hold; the play's end) -> what was offered and never played."""

    def __init__(self, carried: Sequence[str], on_left: Optional[Callable[[List[str]], None]] = None):
        self.carried = set(carried)  # the head clips the playing plan has checked layers for
        self.on_left = on_left
        self._lock = threading.Lock()
        self._asked: List[str] = []
        self.played: List[str] = []
        self.closed = False

    def offer(self, clip: str) -> bool:
        """Taken to play over the hold (True), or not: not carried, or the stream is past its hold (False)."""
        with self._lock:
            if self.closed or clip not in self.carried:
                return False
            if clip not in self._asked:  # (asked again before it played: once)
                self._asked.append(clip)
            return True

    def take(self) -> Optional[str]:
        with self._lock:
            if not self._asked:
                return None
            clip = self._asked.pop(0)
            self.played.append(clip)
            return clip

    def close(self, hand_back: bool = True) -> List[str]:
        """No more offers; what was offered and not played goes to `on_left` (queued after the hold) unless not
        `hand_back` (a stop: dropped, as the runner drops its queue). Once."""
        with self._lock:
            if self.closed:
                return []
            self.closed = True
            left, self._asked = list(self._asked), []
        if left and hand_back and self.on_left is not None:
            self.on_left(left)
        return left
