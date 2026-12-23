"""A clip's phases, BML's sync points in the shape of Unreal's montage sections (character controller plan 12-12,
§2.1, M1): `in` -> `stroke` (loopable) -> `hold` (a still pose) -> `out`, with the sync markers `ready` (in ends,
stroke starts), `stroke_peak` (the stroke's farthest point) and `relax` (stroke ends; the hold is the pose here; out
starts).

Where they come from, first that applies:
1. the manifest's own `params.phases` (GestureParams.phases: {"ready", "stroke_peak", "relax"} as knots of the
   stored tape), when a factory job wrote them;
2. a hand-picked cut in configs/gestures/character.yaml `cuts` (by the clip's manifest name);
3. found in the motion (`cut_phases`): the speed minima of the joints, at the clip's far excursion.
A manifest with none of these is one `stroke` (the whole played span): it plays as before M1 (`PhaseCut.stroke_only`).

How `cut_phases` finds them (nothing here knows a gesture):
- excursion d(k) = the worst joint's distance from the clip's first knot; speed s(k) = the joint-space speed at knot
  k (central difference over the knots);
- a cut candidate is a knot where the motion is at a speed minimum: a local minimum of s at most DIP_RATIO of the
  lower of the two speed peaks around it, or s at most STILL_RATIO of the clip's peak speed (a settled pose);
- `ready` = the first candidate where d is at least REACH_RATIO of its maximum (the transport out of the stance is
  done); `relax` = the last such candidate (the transport back starts after it); `stroke_peak` = the knot of the
  largest d between them;
- a clip whose stroke comes back near its stance (d inside the stroke falls under RETURN_RATIO of its maximum: a
  nod's dips) has no transport to cut: in and out are empty, the stroke is the whole clip.

Every index is a knot of the stored tape (`params.knots`, at `params.tape_hz` on the robot's clock).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[3]
CONFIG = REPO / "configs" / "gestures" / "character.yaml"

# The transport out of the stance is done once the clip is this share of its farthest excursion away. = the "raise
# (to 80 % height)" measure of docs/research/vendor_vs_ours_motion_1212.md (the vendor wave's raise ends there).
REACH_RATIO = 0.8
# A speed dip counts as a minimum to cut at when it is at most this share of the lower speed peak on either side
# (a 20 % dip). Vendor clips 12-12 (registry_vendor_full, knots at 20 Hz): the wave's turning points dip to 0.38-0.57
# of their peaks, its in-swing ripples to 0.96-0.99; 0.8 keeps the first and drops the second.
DIP_RATIO = 0.8
# A knot slower than this share of the clip's peak speed is a settled pose (cut anywhere in it). Vendor thinking: the
# hand at the chin moves at 2-6 % of the clip's 2.83 rad/s peak, its raise and lower at > 20 %.
STILL_RATIO = 0.1
# A stroke that comes back within this share of the farthest excursion from the stance is no transport + stroke (a
# nod's dips return to 0.24 of their depth; the wave's swings stay at >= 0.85, the bow's at >= 0.48).
RETURN_RATIO = 0.3

IN, STROKE, HOLD, OUT = "in", "stroke", "hold", "out"
PHASES = (IN, STROKE, HOLD, OUT)
MARKERS = ("ready", "stroke_peak", "relax")
AUTO, OVERRIDE, MANIFEST, NONE = "auto", "override", "manifest", "none"  # where a cut came from


@dataclass(frozen=True)
class PhaseCut:
    """The sync markers as knots of the stored tape, and the tape's last knot. in = [0, ready], stroke = [ready,
    relax], hold = the pose at relax, out = [relax, last]."""
    ready: int
    stroke_peak: int
    relax: int
    last: int
    source: str = AUTO

    @property
    def stroke_only(self) -> bool:
        """No in or out of its own: the whole clip is the stroke."""
        return self.ready == 0 and self.relax == self.last

    def span(self, phase: str) -> Tuple[int, int]:
        """[first, last] knot of a phase (the hold: the relax knot)."""
        return {IN: (0, self.ready), STROKE: (self.ready, self.relax), HOLD: (self.relax, self.relax),
                OUT: (self.relax, self.last)}[phase]

    def to_json(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def whole(cls, last: int, source: str = NONE) -> "PhaseCut":
        """A phase-less clip: one stroke."""
        return cls(0, 0, last, last, source)

    def checked(self) -> "PhaseCut":
        if not (0 <= self.ready <= self.stroke_peak <= self.relax <= self.last) or self.ready >= self.relax:
            raise ValueError(f"phase cut out of order: {self.to_json()}")
        return self


def speed_profile(knots: np.ndarray, tape_hz: float) -> np.ndarray:
    """Joint-space speed (rad/s, Euclidean over the columns) at each knot: central differences, one-sided at the
    ends."""
    K = np.asarray(knots, float)
    if len(K) < 2:
        return np.zeros(len(K))
    return np.linalg.norm(np.gradient(K, axis=0), axis=1) * float(tape_hz)


def excursion(knots: np.ndarray) -> np.ndarray:
    """The worst joint's distance from the first knot, per knot (rad)."""
    K = np.asarray(knots, float)
    return np.abs(K - K[0]).max(axis=1)


def candidates(s: np.ndarray) -> List[int]:
    """Knots at a speed minimum (module doc): a dip of at most DIP_RATIO of its neighbouring peaks, or settled."""
    n = len(s)
    peak = float(s.max()) if n else 0.0
    if peak <= 0.0:
        return []
    out = []
    for k in range(1, n - 1):
        if s[k] <= STILL_RATIO * peak:
            out.append(k)
            continue
        if not (s[k] <= s[k - 1] and s[k] <= s[k + 1]):
            continue
        left, right = float(s[:k].max()), float(s[k + 1:].max())
        if s[k] <= DIP_RATIO * min(left, right):
            out.append(k)
    return out


def cut_phases(knots: np.ndarray, tape_hz: float) -> PhaseCut:
    """The phases found in the motion (module doc)."""
    K = np.asarray(knots, float)
    last = len(K) - 1
    d, s = excursion(K), speed_profile(K, tape_hz)
    top = float(d.max()) if len(d) else 0.0
    far = [k for k in candidates(s) if d[k] >= REACH_RATIO * top] if top > 0 else []
    if len(far) < 2:
        return PhaseCut.whole(last, AUTO)
    ready, relax = far[0], far[-1]
    if float(d[ready:relax + 1].min()) < RETURN_RATIO * top:  # the stroke comes back to the stance: no transport
        return PhaseCut.whole(last, AUTO)
    peak = ready + int(np.argmax(d[ready:relax + 1]))
    return PhaseCut(ready, peak, relax, last, AUTO).checked()


# --- the stroke's cycles (character.yaml `cycles`) --------------------------------------------------------------------
def cycle_bounds(knots: np.ndarray, tape_hz: float, cut: PhaseCut) -> List[int]:
    """The stroke's cycle boundaries, knots in [ready, relax]: where the motion is at a speed minimum (`candidates`)
    AND back at the stroke's first pose (within RETURN_RATIO of the stroke's farthest excursion from it: the same bar
    that tells a nod's dips from a transport). A run of such knots is one boundary: the run the stroke starts in ends at
    its last knot (where the motion leaves), the run it ends in at its first (where the motion arrives), any other at
    its slowest knot. Cycle k is bounds[k] .. bounds[k + 1]; a stroke that never comes back has one cycle
    [ready, relax]. Nothing here knows a gesture (the vendor nod: 3 dips, bounds 13 / 39 / 63 / 90 of 96)."""
    K = np.asarray(knots, float)
    a, b = cut.span(STROKE)
    if b <= a:
        return [a, b]
    s = speed_profile(K, tape_hz)
    d = np.abs(K[a:b + 1] - K[a]).max(axis=1)
    top = float(d.max())
    back = [k for k in candidates(s) if a < k < b and top > 0 and d[k - a] <= RETURN_RATIO * top]
    runs: List[List[int]] = []
    for k in back:
        if runs and k == runs[-1][-1] + 1:
            runs[-1].append(k)
        else:
            runs.append([k])
    first, last, inner = a, b, []
    for r in runs:
        if r[0] == a + 1:  # still at the stroke's start: the cycle starts where the motion leaves
            first = r[-1]
        elif r[-1] == b - 1:  # still at its end: the last cycle ends where the motion arrives
            last = r[0]
        else:
            inner.append(min(r, key=lambda k: float(s[k])))
    return [first, *inner, last]


def cycles_in(knots: np.ndarray, tape_hz: float, cut: PhaseCut) -> int:
    """How many cycles the stroke has (`cycle_bounds`)."""
    return len(cycle_bounds(knots, tape_hz, cut)) - 1


def with_cycles(cut: PhaseCut, knots: np.ndarray, tape_hz: float, cycles: Optional[int]) -> PhaseCut:
    """The cut with its stroke cut to its first `cycles` cycles (`cycle_bounds`), the way the factory's modular clips
    play N of the person's cycles (roplay.factory.gesture.modular.cycles_played: 1 .. what the clip did). The stroke
    then starts and ends at its own boundaries (speed minima back at its first pose), so its ends still match.
    None, or as many as the clip has (or more): the cut as it is."""
    if cycles is None:
        return cut
    bounds = cycle_bounds(knots, tape_hz, cut)
    n = max(1, min(int(cycles), len(bounds) - 1))
    if n >= len(bounds) - 1:
        return cut
    ready, relax = bounds[0], bounds[n]
    K = np.asarray(knots, float)
    peak = ready + int(np.argmax(np.abs(K[ready:relax + 1] - K[ready]).max(axis=1)))  # (as cut_phases: the farthest)
    return PhaseCut(ready, peak, relax, cut.last, cut.source).checked()


def load_config(path: Path | str = CONFIG) -> Dict[str, Any]:
    import yaml

    return yaml.safe_load(Path(path).read_text()) or {}


def phases_of(manifest_name: str, params, cfg: Optional[Mapping[str, Any]] = None) -> PhaseCut:
    """The cut a manifest plays with (module doc: the manifest's own, the config's hand-picked one, else found).
    `params`: its GestureParams. Cut in the motion: a robot's own recorded trajectory (`is_recorded`: the vendor
    clips, plan 12-12 decision 3) and any clip the config lists in `phased`; any other clip is one stroke, as before
    M1."""
    from roplay.factory.gesture.timing import decode

    cfg = load_config() if cfg is None else cfg
    last = int(params.knots["shape"][0]) - 1
    if params.phases:
        p = params.phases
        return PhaseCut(int(p["ready"]), int(p.get("stroke_peak", p["ready"])), int(p["relax"]), last, MANIFEST).checked()
    cuts = (cfg.get("cuts") or {})
    if manifest_name in cuts:
        c = cuts[manifest_name]
        return PhaseCut(int(c["ready"]), int(c.get("stroke_peak", c["ready"])), int(c["relax"]), last, OVERRIDE).checked()
    if not (is_recorded(params) or manifest_name in set(cfg.get("phased") or ())):
        return PhaseCut.whole(last, NONE)
    return cut_phases(decode(params.knots), float(params.tape_hz))


def is_recorded(params) -> bool:
    """A robot's own recorded joint trajectory (a vendor clip: `origin` names the robot type it was recorded on,
    roplay.factory.gesture.vendor), not a person's motion retargeted. Its timing is the reference (plan 12-12,
    decision 2)."""
    return bool((params.origin or {}).get("robot_type"))


# --- the pieces' knots ------------------------------------------------------------------------------------------------
def anchored(knots: np.ndarray, names: Sequence[str], rest: Mapping[str, float], relative: Sequence[str],
             profile=None) -> np.ndarray:
    """The tape with the `relative` joints (torso, head: a change from where they are by nature, skill.py module doc)
    moved so its first knot is at the rest pose, the others (the arms: where the person's arms were) as they are.
    Clips join through the rest pose (plan 12-12, decision 1). With `profile`: a relative joint that would leave its
    safe range from there starts the least bit off the rest pose that keeps the whole clip in range (the way in takes
    it there), as the gesture skill's "from here" form does (skill.GestureSkill.clips); left as it is when its range
    is too narrow for the clip at all (the rehearsal then refuses it)."""
    K = np.array(knots, float)
    for c, j in enumerate(names):
        if j in relative and j in rest:
            K[:, c] += float(rest[j]) - K[0, c]
            if profile is not None:
                from roplay.factory.gesture.retarget import RANGE_EDGE

                a, b = profile.safe_range(j)
                a, b = a + RANGE_EDGE, b - RANGE_EDGE
                if K[:, c].max() - K[:, c].min() <= b - a:
                    K[:, c] += min(0.0, b - K[:, c].max()) + max(0.0, a - K[:, c].min())
    return K


# An arm that moves less than this (its largest joint excursion over the clip, rad) only carries secondary motion: its
# part is a change from the rest pose, like the torso's and head's, not the recorded stance's absolute pose. Vendor
# clips 12-12: the idle arm moves 0.17-0.36 rad (docs/research/vendor_vs_ours_motion_1212.md: "idle arm <= 0.30 rad"),
# a gesturing arm 1.33-1.74 rad. Played absolutely from the demo crouch, the wave's idle left hand went 188 mm into
# the table (the vendor's hanging-arm stance).
IDLE_ARM_RAD = 0.5


def relative_joints(knots: np.ndarray, names: Sequence[str], profile) -> List[str]:
    """The joints anchored at the rest pose (`anchored`): the torso and head, and every arm the clip only carries
    secondary motion on (IDLE_ARM_RAD)."""
    K = np.asarray(knots, float)
    out = list(profile.groups.get("body", [])) + list(profile.groups.get("head", []))
    for arm in profile.arms.values():
        cols = [c for c, j in enumerate(names) if j in arm.joints]
        if cols and float(np.ptp(K[:, cols], axis=0).max()) < IDLE_ARM_RAD:
            out += [names[c] for c in cols]
    return out


def body_cols(names: Sequence[str], profile) -> List[int]:
    """The columns of `names` on the torso (the profile's `body` group) and the head."""
    body = set(profile.groups.get("body", [])) | set(profile.groups.get("head", []))
    return [c for c, j in enumerate(names) if j in body]


def body_share(knots: np.ndarray, names: Sequence[str], profile, share: float) -> np.ndarray:
    """The tape with the torso's and the head's excursion from its first knot times `share` (0 < share <= 1), the arms'
    columns as they are: a bow made smaller where its torso pitch would carry the arms into what is in front, the arms'
    own part of it kept (roplay.runtime.g2.real_gestures: the body-share fit of a phased gesture). The same rhythm: the
    smaller excursion over the same clock is never faster."""
    if not 0.0 < float(share) <= 1.0:
        raise ValueError(f"a body share is in (0, 1], got {share}")
    K = np.array(knots, float)
    cols = body_cols(names, profile)
    if cols:
        K[:, cols] = K[0, cols] + float(share) * (K[:, cols] - K[0, cols])
    return K


def piece_knots(knots: np.ndarray, tape_hz: float, cut: PhaseCut, phase: str) -> np.ndarray:
    """A phase's knots, played rest to rest along the tape's own path (timing.ease_part: a cut at a speed minimum
    eases little). The hold: its still pose twice (one knot interval)."""
    from roplay.factory.gesture.timing import ease_part

    a, b = cut.span(phase)
    if phase == HOLD or b <= a:
        k = np.asarray(knots, float)[a]
        return np.vstack([k, k])
    out, _ = ease_part(knots, tape_hz, a, b)
    return out
