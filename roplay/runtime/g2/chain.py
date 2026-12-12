"""Rehearsed pieces, chained at run time (character controller plan 12-12 §2.2, M1).

A phased gesture (roplay.factory.gesture.clip_phases) is played as pieces, each one rehearsed in the twin from its own
join pose like any gesture (RealGestures.rehearse_in_twin -> bench.run.run_gesture), each record passing the same
check_rehearsal a whole gesture passes:

    way in   from the live pose to the stroke's first pose   rehearsed live (cached within start_tol_rad, as M0)
    stroke   the clip's stroke phase                          rehearsed from its join pose (pre-rehearsed at rest)
    hold     the stroke's last pose, still                     rehearsed from that pose (only a clip that holds)
    way out  the stroke's last pose back to the rest pose     rehearsed from that pose

The vendor clip's own in and out phases are not played (plan 12-12, decision 1): the ways are dynamic transitions at
the clip's speed class (the gesture skill's way(): bell-shaped, jerk-limited, M0).

`chain` joins the pieces' rehearsed plans into one plan (gesture_player.Plan) and REFUSES (ChainRefused) a piece that
does not start where the chain is: every arm, torso and head joint the piece was rehearsed from must be within the
join tolerance (start_tol_rad) of where the pieces before it leave the robot. The joined plan is played by
gesture_player.play with every check of a whole gesture (check_plan over all its rows: limits, speed, link speed; the
start check; the tube set from its rows; RealG2.servo's per-tick checks).

The hold: the hold piece's still row repeated up to the hold's longest (max_hold_s), marked as a hold span
(Plan.holds). A still pose that was cleared is safe for any duration (plan §2.2); every row of the span is that one
pose, so leaving the span early (gesture_player.play's `hold`, when the event that held it ends) streams exactly a
shorter hold: the step into the way out is the step the plan checked from the span's last row.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.factory.gesture.clip_phases import HOLD

WAY_IN, STROKE, WAY_OUT = "way_in", "stroke", "way_out"
PIECES = (WAY_IN, STROKE, HOLD, WAY_OUT)  # the order a phased gesture plays them in
STILL_RAD = 0.0  # a hold span's rows are one pose exactly (they are the same row repeated)


class ChainRefused(ValueError):
    """The pieces do not join: nothing is played."""


def body_joints(profile) -> List[str]:
    """The joints a join is checked on: every arm, torso and head joint (= gesture_player.check_start's)."""
    return [j for a in profile.arms.values() for j in a.joints] + list(profile.groups.get("body", [])) \
        + list(profile.groups.get("head", []))


def join_off(state: Dict[str, float], start: Dict[str, float], names: Sequence[str]) -> Tuple[str, float]:
    """(the joint farthest from the piece's rehearsed start, how far, rad) over `names` both know."""
    common = [j for j in names if j in state and j in start]
    if not common:
        return "", 0.0
    return max(((j, abs(float(state[j]) - float(start[j]))) for j in common), key=lambda x: x[1])


def end_state(state: Dict[str, float], plan: Dict[str, Any]) -> Dict[str, float]:
    """Every joint after a piece's plan: `state`, its commanded joints at their last row."""
    q = plan.get("q") or []
    return {**state, **dict(zip(plan["names"], (float(x) for x in q[-1])))} if q else dict(state)


def chain(pieces: Sequence[Tuple[str, Dict[str, Any]]], profile, tol: float, hold_rows: int = 0,
          gesture: str = "", **plan_kw: Any):
    """One plan (gesture_player.Plan) of the pieces' rehearsed plans [(label, plan dict)], in order (module doc).
    hold_rows: how many rows the HOLD piece's still pose spans at most. ChainRefused when a piece does not start
    where the chain is, the pieces' clocks differ, or a hold piece is not one still pose."""
    from roplay.runtime.g2.gesture_player import Plan

    if not pieces:
        raise ChainRefused("no pieces to chain")
    first = pieces[0][1]
    dt = float(first["dt"])
    names: List[str] = list(dict.fromkeys(n for _, p in pieces for n in p["names"]))
    state: Dict[str, float] = {k: float(v) for k, v in (first.get("start") or {}).items()}
    body = body_joints(profile)
    rows: List[List[float]] = []
    stages: List[List[Any]] = []
    holds: List[Tuple[int, int]] = []
    joins: List[int] = []  # the row each piece begins at (Plan.joins: a stop rewinds to one, a new gesture takes over at one)
    for label, p in pieces:
        if abs(float(p["dt"]) - dt) > 1e-12:
            raise ChainRefused(f"{label} was rehearsed at a {p['dt']} s tick, the chain at {dt} s")
        j, off = join_off(state, p.get("start") or {}, body)
        if off > tol:
            raise ChainRefused(f"{label} was rehearsed from a pose {off * 1e3:.1f} mrad away from where the chain "
                               f"leaves the robot ({j}; at most {tol * 1e3:.0f}): it does not join")
        k0 = len(rows)
        joins.append(k0)
        cols = list(p["names"])
        for r in p.get("q") or []:
            state.update(zip(cols, (float(x) for x in r)))
            rows.append([state.get(n, 0.0) for n in names])
        for at, stage in p.get("stages") or []:
            stages.append([k0 + int(at), f"{label}:{stage}"])
        if label == HOLD:
            if not rows[k0:]:
                raise ChainRefused("the hold piece commanded nothing")
            span = np.asarray(rows[k0:], float)
            if float(np.ptp(span, axis=0).max()) > STILL_RAD:
                raise ChainRefused("the hold piece is not one still pose")
            rows.extend([list(rows[-1]) for _ in range(max(0, int(hold_rows) - len(span)))])
            holds.append((k0, len(rows)))
    start = {k: float(v) for k, v in (first.get("start") or {}).items()}
    return Plan(names, dt, np.asarray(rows, float), stages, start, gesture=gesture, holds=holds, joins=joins,
                **plan_kw)
