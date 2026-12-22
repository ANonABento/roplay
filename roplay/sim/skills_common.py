"""What the twin's skills share (roplay.sim.skills and its skills_*.py parts): their constants, what the hand holds
(Held), the lift's slip (LiftSlip) and small helpers. Moved here unchanged from roplay/sim/skills.py (the 12-21
split); `roplay.sim.skills` still offers every name.

A part reads a constant from here by name at import. A test that changes one sets it on the part that reads it --
except BIN_DEEP_SPOTS, which tests set on `roplay.sim.skills` and its reader (skills_drop) looks up there.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from roplay.robot.interface import Interrupted, PathBlocked

SHAPES = {"cylinder": "cylinder", "box": "box", "tray": "box", "superquadric": "superquadric"}
CARRY_XY = (0.36, 0.20)  # m, base_link: where the carrying hand waits while driving (inside the 0.40 m footprint)
REPLAY_START_TOL = 0.03  # rad: a rehearsed retreat is replayed only from within this of its start
REPLAY_HOLD_MAX_S = 2.0  # s: a pause inside a replayed segment is held at most this long
LIFT_SHARE = 0.5  # a lifted item rises with the hand: under this share of the hand's rise, it stayed behind
LIFT_MIN_M = 0.02  # m the hand must have risen before that is judged (the first mm are the pads taking the weight)
LOST_FRACTION = 0.6  # real robot: a finger reading under this share of the held item's width = it fell out
# at the top of the lift: the reading closed more than this share of the way from where the fingers settled on the
# item to the close's last command = the hand is empty (_came_up_check). A held item keeps the fingers where they
# settled (the twin 12-12: within ~0.3 mm through the lift); an empty hand closes onto the command (12-05 side25:
# 81.4 -> 67.9 mm). DESIGN VALUE 2026-12-12: half way. Robot: the lift readings of held items (grasp_steps + lift_empty)
LIFT_EMPTY_SHARE = 0.5
CARRY_MIN_Z = 1.05  # m (map z) for the TCP: a carried item's bottom clears cups standing on the 0.76-0.80 m tables
# other spots the carrying hand may wait at (base_link x, y on the holding arm's side, extra height),
# tried in order, each with the wrist turned about the vertical by CARRY_TURNS (rad, + = inward)
CARRY_SPOTS = ((CARRY_XY[0], CARRY_XY[1], 0.0), (0.30, 0.20, 0.0), (0.34, 0.12, 0.0), (0.28, 0.14, 0.05),
               (0.36, 0.20, 0.08))
CARRY_TURNS = (0.0, 0.4, 0.8, -0.4, 1.2, -0.8, 1.6)
# Straightening a leaned torso before a drive with the arms riding along (SimSkills._straighten_riding):
RIDE_LEAN_MIN = 0.02  # rad: a torso this close to upright isn't leaned
RIDE_SLACK = 0.002  # m an arm part may pass closer than it starts (or than ARM_GAP), the checks' own step size
RIDE_STEPS = 8  # poses checked along the straightening
RETREAT_FRACS = (0.5, 0.35, 0.2)  # of the way from the hand toward its shoulder (base x / y), for a retreat
CARRY_TILT = 0.5  # rad the held item may tip on a planned (not straight-line) carry path (0.3: seed 1 found no path)
# m the hand may sink below the carry height on a planned (joint-space) carry path, which starts there after a
# straight rise: the plan's clearance is the arm's alone, so a held item swung lower can be dragged over the table
# it came from (12-06: an IK restart's fresh arm shape planned the burger box back down onto its table)
CARRY_DIP = 0.01
CARRY_SPEED = 0.12  # m/s for the carry move (the speed cap still applies per joint)
# m: the commanded hand must be this close to the grasp point (the measured one: grab's gate). One rule with the
# planner's line (cartesian.PATH_TOL) and the real pre-close gate (grab.MEAS_GRASP_TOL): motion/shared (B3 handed on)
from roplay.motion.shared import GRASP_TOL_M as GRASP_TOL  # noqa: E402, F401 (re-exported: skills_pick's gate)
# Letting go (place / drop / a lost item): the fingers open the held width plus this, no wider than RELEASE_OPEN_MAX_M
# (the profile's max_width_m 0.120; the command clips at 0.1178 anyway: motion/shared.max_opening). 1.5 cm a side:
# the A2 twin's value, kept (was four literals here).
RELEASE_OPEN_MARGIN_M = 0.03
RELEASE_OPEN_MAX_M = 0.12
# The fixed waits of a drop (cycle-time cut P5, 12-21; docs/research/cycle_time_1221.md "Cuts, 12-21"). Default: as
# before (0.6 s for the fingers to open, 0.5 s after the retreat). $ROPLAY_FAST_WAITS=1 (default off): the release wait
# is the measured finger open time -- the slowest settle of the robot's opens on 12-02 (thor_logs/calib
# bench_20261202_*_open_x.json: +27 mm in 0.24-0.28 s, +35 mm in 0.37 s; a release opens the held width + 30 mm),
# rounded up to 0.4 s -- and the wait after the retreat 0.2 s (no measured basis for 0.5; arm lag 78 ms).
FAST_WAITS_ENV = "ROPLAY_FAST_WAITS"
RELEASE_WAIT_S, RELEASE_WAIT_FAST_S = 0.6, 0.4
AFTER_RETREAT_S, AFTER_RETREAT_FAST_S = 0.5, 0.2


def fast_waits_on() -> bool:
    return os.environ.get(FAST_WAITS_ENV, "0").strip().lower() in ("1", "on", "true", "yes")


def drop_waits() -> Tuple[float, float]:
    """(release wait, after-retreat wait) in s: $ROPLAY_FAST_WAITS's, else as before."""
    return (RELEASE_WAIT_FAST_S, AFTER_RETREAT_FAST_S) if fast_waits_on() else (RELEASE_WAIT_S, AFTER_RETREAT_S)
# an item (no skill for its kind) wider than the gripper's real widest opening (motion/shared.max_opening: the command's
# 0.1178 m, not the profile's 0.120) less this is refused as too wide: 5 mm a side for the fingers to close round it
WIDE_MARGIN_M = 0.01
RETREAT_UP = 0.10  # m the hand rises after letting go (at least)
FINGER_BELOW_TCP = 0.016  # m: the OmniPicker's fingertips reach this far below its TCP (pad centre)
BIN_ITEM_GAP = 0.02  # m: a drop spot keeps this (plus the held item's half size) from what's already in the bin
SQUARE_TOL = 0.02  # rad: re-square the base to the table before leaving if it's turned more than this


class LiftSlip(Interrupted):
    """The item stayed down while the hand lifted (a lift the pick left to the transport): the motion stops at the
    top of the lift, the drop reports the miss as the pick's own lift does."""


@dataclass
class Held:
    item: str
    arm: str
    bottom_in_tcp: np.ndarray  # the object's bottom centre in the gripper's own (TCP) frame, as gripped:
    #                            it doesn't change while the robot drives or turns
    width: float  # across the item where the fingers hold it
    extents: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # the item's full x / y / z size
    picked_from: Optional[np.ndarray] = None  # world point its bottom stood on: "put it back" goes there first


HELD_TURNS = (0.0, -0.4, 0.4, -0.8, 0.8)  # rad about the vertical, tried for a held item's release
BIN_TIP = 0.5  # rad the hand may also tip (about a level axis) when dropping into a bin
BIN_TIP_FAR = 1.0  # rad: and further, when even that is out of reach (an item held from the top: the
# hand points down, the wrist sits a gripper length above the item; tipped, the wrist comes back
# toward the shoulder. A short box gripped top-down missed a bin 95 cm out by 6-42 mm at 0.5 rad)
BIN_REACH = 1.0  # m from base_link: a bin this close is dropped into from where the robot stands


def bin_absent_line(item: str) -> str:
    """What the robot says when the scene's bin is a placeholder (the eyes saw no bin: BinMeas.fit.absent, EYE-39):
    the drop isn't tried and the arm stays in service. Spoken as is (VO / B5's refusals: a reason + what helps)."""
    return (f"I can't see the bin, so I won't drop {item} anywhere. Could you put the bin where I can see it, "
            f"by the table, and ask me again?")


def _receipt_on_error(fn):
    """A skill never crashes the caller: a planner or solver exception (an IK QP that won't solve, a
    drive refused mid-skill) comes back as a failed receipt with what happened and what's in the
    hand; the arm holds where it is. A safety stop (SafetyViolation) and a reflex hold (Interrupted)
    still propagate: they mean "stop", not "this didn't work"."""
    import functools

    @functools.wraps(fn)
    def run(self, *args, **kwargs):
        from roplay.robot.safety import SafetyViolation

        try:
            return fn(self, *args, **kwargs)
        except (SafetyViolation, Interrupted):
            raise
        except Exception as e:  # noqa: BLE001 -- turned into the skill's own failure receipt
            try:
                self.r.end_servo()
            except Exception:  # noqa: BLE001
                pass
            self.activity = ""
            hand = f"still holding {self.held.item}" if self.held else "hand empty"
            stage = "drive" if isinstance(e, PathBlocked) else "error"
            what = f"Couldn't step closer: something in the way ({e})" if isinstance(e, PathBlocked) else \
                f"Couldn't finish ({type(e).__name__}: {e})"
            return self._rc(fn.__name__, "failed", f"{what}; {hand}, holding still.",
                            self.r.now(), stage=stage,
                            data={"error": f"{type(e).__name__}: {e}"[:300], "holding": self.held.item if self.held else None})
    return run


def _ease(a: float) -> float:
    return a * a * (3 - 2 * a)


def _corner_dip(R: np.ndarray, extents) -> float:
    """How far (m) the low edge of an upright held item's bottom drops below its centre when the hand
    tips by R (world; a bound: the bottom's half diagonal times the sine of the tip)."""
    tip = math.acos(max(-1.0, min(1.0, float(R[2, 2]))))
    return 0.5 * float(np.hypot(extents[0], extents[1])) * math.sin(min(tip, math.pi / 2))


BIN_LOW_ABOVE_FLOOR_M = 0.010  # m: a low drop spot = the item's bottom this far above the bin's floor (+ the skill's low_z)
BIN_LOW_FINGER_M = 0.03  # m: an open finger's own thickness outside the opening (link4 + pad; twin geometry, rounded up)
BIN_LOW_SLACK_M = 0.01  # m: on top of the gate's gap, for the arm's tracking down there (design value 2026-12-12)
BIN_DEEP_SPOTS = 6  # low / mid spots offered per level once something's in the bin (the planner checks a few of them)


def bin_low_on() -> bool:
    """Drops low in the bin first (discard's deep spots): on unless env ROPLAY_BIN_LOW is 0 / off (then at the
    opening only, as before 12-12)."""
    import os

    return os.environ.get("ROPLAY_BIN_LOW", "1").strip().lower() not in ("0", "off", "false", "no")

