"""A gesture as parts and parameters: lead-in, N of the person's cycles, lead-out, each at a pace the robot reaches.

The person's motion, retargeted, is cut where it repeats (roplay.factory.gesture.phases). A gesture then has
parameters, declared as data the console renders as sliders (the contract with the console; keep its shape):

    params: {<name>: {min, max, default, step, unit, doc}}

    cycles      how many of the person's cycles are played (a repeated gesture only: 1 .. what the person did)
    amplitude   the size: the repeated motion scaled about its running centre (the pose averaged over one cycle,
                `scale_rhythm`: the arm's raise stays, the waving shrinks), or the whole gesture about its first
                pose (one stroke). 1 = the person's size
    tempo       the pace, as a share of the person's: of the cycles (one pace for all of them), or the fastest any
                moment of one stroke is played at. Never faster than the caps allow: asked above what they reach,
                it plays at what they reach (the receipt says what was reached)
    side        a one-arm gesture only: 0 the arm the person used, 1 the other one (the whole gesture mirrored in
                the robot's sagittal plane, roplay.factory.gesture.retarget.mirror_map; declared by the student
                stage, played by roplay.factory.gesture.skill.GestureSkill.mirrored)

Only what means something for the gesture is declared (no `cycles` for a nod). The skill takes values for them
as an argument (`params`, a JSON object; roplay.factory.gesture.skill), checked against the declaration by
`validate`: an unknown name, a value outside min..max, or off its step is refused before anything moves.

**Robot-adapted defaults** (`adapt`), per speed class, one rule for every gesture (no per-gesture numbers):
fewer cycles (CYCLES_DEFAULT of the person's), then the largest size, down to AMP_ADAPT_MIN, whose cycles (or
stroke) the caps let the robot play at most NATURAL_SLOWDOWN times slower than the person; tempo 1 (as fast as
the caps allow at that size). Lead-in and lead-out are each played as fast as the caps allow, not slowed for the
fastest moment of the cycles (one clock per phase: roplay.factory.gesture.timing.build_warped_tape).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np

from roplay.factory.gesture.phases import Phases
from roplay.factory.gesture.timing import Caps, Segment, Tape, build_warped_tape

PARAM_FIELDS = ("min", "max", "default", "step", "unit", "doc")  # the console's contract: each declared parameter
# A robot plays this many of the person's cycles by default. Stated, not fitted: two strokes read as a wave, a shake
# of the head as a "no"; the person's eight are for a person's speed
CYCLES_DEFAULT = 2
# The adaptation's bar for "looks natural": the cycles (or the stroke) at most this many times slower than the
# person. Stated, not measured: a calm, deliberate version of a gesture rather than slow motion. Where even
# AMP_ADAPT_MIN cannot reach it, the gesture is played at AMP_ADAPT_MIN as fast as the caps allow
NATURAL_SLOWDOWN = 3.0
AMP_ADAPT_MIN = 0.5  # the adaptation does not go smaller than half the person's size (stated: smaller reads as timid)
# the smallest size a caller may ask for: the skill's own floor (roplay.factory.gesture.skill.MIN_SCALE, a third:
# under it a gesture is a twitch), on the step
AMP_MIN, AMP_STEP = 0.35, 0.05
TEMPO_STEP = 0.01  # tempo is a share of the person's pace; the slowest asked for is one step
# when fewer cycles are played than the person did, the small difference between where the last played cycle ends
# and where the person's lead-out starts (the same phase of two different cycles) is blended in over this share of
# the last cycle
JOIN_BLEND_SHARE = 0.5


class ParamError(ValueError):
    """A parameter value the declaration does not allow (unknown, outside min..max, off its step)."""


@dataclass
class Composed:
    """A track made of the person's phases with parameters applied: frames at `fps`, the person's clip time of
    each frame (`src_t`), and the segments that get their own pace."""
    Q: np.ndarray
    fps: float
    src_t: np.ndarray
    segments: List[Segment]
    values: Dict[str, float]


def _round(x: float, step: float) -> float:
    d = max(0, -int(math.floor(math.log10(step)))) if step < 1 else 0
    return round(x, d + 1)


def spec(lo: float, hi: float, default: float, step: float, unit: str, doc: str) -> Dict[str, Any]:
    """One declared parameter, in the console's shape (PARAM_FIELDS)."""
    return {"min": _round(lo, step), "max": _round(hi, step), "default": _round(default, step), "step": step,
            "unit": unit, "doc": doc}


def defaults(decl: Mapping[str, Mapping[str, Any]]) -> Dict[str, float]:
    return {k: float(v["default"]) for k, v in decl.items()}


def validate(decl: Mapping[str, Mapping[str, Any]], values: Optional[Mapping[str, Any]]) -> Dict[str, float]:
    """The full set of values (the declaration's defaults where none is given), each checked against its
    declaration: known, a number, min <= v <= max, on min + k * step. ParamError otherwise."""
    out = defaults(decl)
    for k, v in (values or {}).items():
        if k not in decl:
            raise ParamError(f"unknown parameter {k!r} (this gesture has: {', '.join(decl) or 'none'})")
        d = decl[k]
        try:
            x = float(v)
        except (TypeError, ValueError):
            raise ParamError(f"{k}: {v!r} is not a number") from None
        if not math.isfinite(x) or x < float(d["min"]) - 1e-9 or x > float(d["max"]) + 1e-9:
            raise ParamError(f"{k}: {x:g} is outside {d['min']:g} .. {d['max']:g} {d['unit']}")
        steps = (x - float(d["min"])) / float(d["step"])
        if abs(steps - round(steps)) > 1e-6 and abs(x - float(d["max"])) > 1e-9:
            raise ParamError(f"{k}: {x:g} is not on its step ({d['min']:g} + k x {d['step']:g})")
        out[k] = x
    return out


def _ramp(n: int) -> np.ndarray:
    x = np.arange(n) / max(1, n - 1)
    return x * x * (3 - 2 * x)


def scale_rhythm(Q: np.ndarray, period: int, amp: float) -> np.ndarray:
    """The repeated part of a track made `amp` times its size: every frame's departure from the running centre (the
    pose averaged over one period, which a repeated motion's cycles sit on) scaled by amp. The slow part of the
    motion (raising the arm, lowering it) is the running centre and stays; the first and last frame stay exactly."""
    from scipy.ndimage import uniform_filter1d

    if amp == 1.0 or len(Q) < 3:
        return Q
    centre = uniform_filter1d(Q, size=max(1, period), axis=0, mode="nearest")
    w = np.ones(len(Q))
    r = min(len(Q) // 2, max(2, period // 2))
    w[:r], w[-r:] = _ramp(r), _ramp(r)[::-1]
    return Q + (amp - 1.0) * w[:, None] * (Q - centre)


def hold_frames(env: np.ndarray) -> Tuple[int, int]:
    """(first, last) frame where the person's motion is wholly in force: the envelope of the two holds is 1
    (roplay.factory.gesture.body.hold_ends). Before and after, the robot goes between its reference pose and the
    person's first and last pose."""
    on = np.flatnonzero(np.asarray(env) >= 1.0)
    return (int(on[0]), int(on[-1])) if len(on) else (0, len(env) - 1)


def at_amplitude(X: np.ndarray, phases: Phases, amp: float) -> np.ndarray:
    """A series of frames of the person's clip (joints, or anything that moves with them: the gate's reference of the
    person) at amplitude `amp`, by the rule `compose` plays it: a repeated motion's departures from its running centre
    (`scale_rhythm`), one stroke's from its first frame, times amp."""
    X = np.asarray(X, float)
    if phases.periodic:
        return scale_rhythm(X, max(1, int(round(float(phases.period_s) * phases.fps))), amp)
    return X[:1] + amp * (X - X[:1])


def cycles_played(phases: Phases, values: Mapping[str, float]) -> int:
    """How many of the person's cycles a repeated gesture plays at these values (CYCLES_DEFAULT when none is asked;
    1 .. what the person did)."""
    return max(1, min(int(round(values.get("cycles", min(CYCLES_DEFAULT, phases.cycles)))), phases.cycles))


def main_times(phases: Phases, holds: Tuple[int, int], values: Mapping[str, float], fps: float) -> Tuple[float, float]:
    """(first, last) moment of the person's clip, s, of the gesture's main phase at these values: the cycles played
    (a repeated gesture: from the first turning point to the last one played, `compose`), the stroke (one stroke:
    between the two holds). Always inside the two holds: what lies outside them is the robot going between its
    reference pose and the person's. The person's own lead-in and lead-out (raising the arm before the cycles,
    holding it up and lowering it after) are outside it: a robot that plays only this phase takes its own way to
    the phase's first pose and back (roplay.factory.gesture.skill, `span` main)."""
    h0, h1 = int(holds[0]), int(holds[1])
    if not phases.periodic:
        return h0 / fps, h1 / fps
    b = list(phases.bounds)
    a, z = max(h0, b[0]), min(h1, b[cycles_played(phases, values)])
    return (a / fps, z / fps) if z > a else (h0 / fps, h1 / fps)


def compose(Q: np.ndarray, fps: float, phases: Phases, holds: Tuple[int, int], values: Mapping[str, float]) -> Composed:
    """The track the robot plays for these parameter values (module doc), on the person's clock (frames at fps),
    with its segments: lead_in / cycles / lead_out for a repeated gesture, lead_in / gesture / lead_out (the two
    holds, `hold_frames`) for one stroke. The tempo becomes the floor of the cycles' (the stroke's) slowness."""
    Q = np.asarray(Q, float)
    n = len(Q)
    amp = float(values.get("amplitude", 1.0))
    floor = 1.0 / max(float(values.get("tempo", 1.0)), TEMPO_STEP)
    if not phases.periodic:
        h0, h1 = int(holds[0]), int(holds[1])
        out = at_amplitude(Q, phases, amp)
        segs = [g for g in (Segment(0, h0, "lead_in"), Segment(h0, h1, "gesture", floor), Segment(h1, n - 1, "lead_out"))
                if g.b > g.a]
        if not any(g.kind == "gesture" for g in segs):
            segs = [Segment(0, n - 1, "gesture", floor)]
        return Composed(out, fps, np.arange(n) / fps, segs, {**dict(values), "amplitude": amp})
    b = list(phases.bounds)
    N = cycles_played(phases, values)
    period = max(1, int(round(float(phases.period_s) * fps)))
    c0, cN, cL = b[0], b[N], b[-1]
    cyc = Q[c0:cN + 1].copy()
    if cN != cL:  # the lead-out starts at the person's last turning point: blend the small difference in
        blend = min(len(cyc), max(2, int(JOIN_BLEND_SHARE * period)))
        cyc[-blend:] += _ramp(blend)[:, None] * (Q[cL] - Q[cN])[None]
    out = scale_rhythm(np.vstack([Q[:c0], cyc, Q[cL + 1:]]), period, amp)
    src = np.concatenate([np.arange(c0), np.arange(c0, cN + 1), np.arange(cL + 1, n)]) / fps
    a1, a2 = c0, c0 + len(cyc) - 1
    segs = [g for g in (Segment(0, a1, "lead_in"), Segment(a1, a2, "cycles", floor, even=True),
                        Segment(a2, len(out) - 1, "lead_out")) if g.b > g.a]
    return Composed(out, fps, src, segs, {**dict(values), "cycles": float(N), "amplitude": amp})


def tape_for(names, Q: np.ndarray, fps: float, phases: Phases, holds: Tuple[int, int], values: Mapping[str, float],
             caps: Caps, link_steps: Optional[Callable] = None) -> Tuple[Tape, Composed]:
    """The tape the robot plays for these values: composed, then each segment timed under the caps."""
    c = compose(Q, fps, phases, holds, values)
    return build_warped_tape(names, c.Q, fps, caps, c.segments, c.src_t, link_steps), c


def main_segment(tape: Tape) -> Optional[Dict[str, Any]]:
    """The cycles (a repeated gesture) or the stroke (one stroke) of a composed tape: its timing row."""
    return next((g for g in tape.info.get("segments", []) if g["kind"] in ("cycles", "gesture")), None)


def reached_tempo(tape: Tape) -> Optional[float]:
    """The pace the cycles (the stroke: on average) are played at, as a share of the person's."""
    seg = main_segment(tape)
    return None if seg is None else round(1.0 / float(seg["slowness"]), 4)


def core_knots(tape: Tape, a_s: float, b_s: float) -> List[int]:
    """[first, last] knot of the tape that shows the person's clip between a_s and b_s (the gesture without the two
    holds that tie it to the reference pose); [] when there is no such stretch."""
    return knots_between(tape.source_time(np.arange(len(tape.knots)) / tape.tape_hz), a_s, b_s)


def knots_between(clock: np.ndarray, a_s: float, b_s: float) -> List[int]:
    """[first, last] knot whose moment of the person's clip (`clock`, s per knot) is between a_s and b_s; [] when
    fewer than two are."""
    src = np.asarray(clock, float)
    inside = np.flatnonzero((src >= a_s - 1e-9) & (src <= b_s + 1e-9))
    return [int(inside[0]), int(inside[-1])] if len(inside) >= 2 and inside[-1] > inside[0] else []


def phase_times(tape: Tape) -> Dict[str, float]:
    """Robot seconds per phase of a composed tape: {lead_in, cycles | gesture, lead_out}."""
    return {g["kind"]: float(g["robot_s"]) for g in tape.info.get("segments", [])}


def adapt(names, Q: np.ndarray, fps: float, phases: Phases, holds: Tuple[int, int], caps: Caps,
          link_steps: Optional[Callable] = None) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """(the declaration with the robot-adapted defaults for these caps, how they were chosen) (module doc). The
    pace looked at is the one the robot actually reaches when timed (`tape_for` at tempo 1): the cycles' one pace,
    or the stroke's average (each of its moments as fast as the caps allow there)."""
    decl: Dict[str, Dict[str, Any]] = {}
    base: Dict[str, float] = {"tempo": 1.0}
    if phases.periodic:
        nc = min(CYCLES_DEFAULT, phases.cycles)
        base["cycles"] = float(nc)
        decl["cycles"] = spec(1, phases.cycles, nc, 1, "cycles",
                              f"how many of the person's {phases.cycles} cycles ({phases.period_s:.2f} s each) are played")
    grid = [round(float(a), 4) for a in np.arange(1.0, AMP_ADAPT_MIN - 1e-9, -AMP_STEP)]
    slow: Dict[float, float] = {}
    for a in grid:  # (largest first: the first that meets the bar is the one)
        tape, _ = tape_for(names, Q, fps, phases, holds, {**base, "amplitude": a}, caps, link_steps)
        slow[a] = float(main_segment(tape)["slowness"])
        if slow[a] <= NATURAL_SLOWDOWN:
            break
    ok = [a for a, s in slow.items() if s <= NATURAL_SLOWDOWN]
    amp = max(ok) if ok else AMP_ADAPT_MIN
    what = "the cycles" if phases.periodic else "the gesture"
    tdoc = (("the pace of the cycles (one pace for all of them)" if phases.periodic else
             "the fastest pace any moment of the gesture is played at (at 1 each moment goes as fast as the caps allow "
             "there: a pause stays a pause)") + ", as a share of the person's; never faster than the robot's caps allow "
            "at the chosen size: 1 = as fast as they allow (the receipt says the pace reached)")
    decl["amplitude"] = spec(AMP_MIN, 1.0, amp, AMP_STEP, "x the person's size",
                             ("the size of the repeated motion, about its running centre (the pose averaged over a "
                              "cycle)" if phases.periodic else "the size of the whole gesture, about its first pose")
                             + " (1 = as the person did it)")
    decl["tempo"] = spec(TEMPO_STEP, 1.0, 1.0, TEMPO_STEP, "x the person's pace", tdoc)
    how = {"rule": f"the largest amplitude (>= {AMP_ADAPT_MIN}) at which the robot plays {what} at most "
                   f"{NATURAL_SLOWDOWN}x slower than the person; tempo 1: as fast as the caps allow",
           "slowness_by_amplitude": {f"{a:.2f}": round(s, 2) for a, s in slow.items()},
           "pace_at_default_size": round(1.0 / slow[amp], 4),
           "reached_bar": bool(ok), "phases": phases.to_json()}
    return decl, how


