"""The grasp search's numbers (the candidate grid, stage 1's solver and filters, the scoring weights) and its two
environment reads, shared by its parts (moved from roplay/motion/grasp_search.py, which still offers every name).
This module never imports grasp_search.py."""

from __future__ import annotations

import os

import numpy as np

# --- the candidate grid ----------------------------------------------------------------------------------
# (a superset of the hand-made families of stance.pick_options: tilts 0 / 25 / 50, turns 0 / +-35 / +-65, the raised
# side grips of a short item, the top grips -- so whatever the old planner could find, the search can too)
SIDE_TILTS_DEG = (0.0, 10.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0)  # downward tilt of a side approach
SIDE_TURNS_DEG = (-80.0, -65.0, -50.0, -35.0, -20.0, -10.0, 0.0, 10.0, 20.0, 35.0, 50.0, 65.0, 80.0)  # off the
#                                                                    shoulder bearing (round items)
BIN_TARGET = 48  # the lazy drop check stops once this many candidates passed it
TOP_TURNS_DEG = tuple(22.5 * k for k in range(16))  # finger direction of a top-down grip off the bearing (round)
_TOP_OLD = {90.0: "a", 270.0: "a~", 0.0: "b", 180.0: "b~", 45.0: "c", 225.0: "c~", 315.0: "d", 135.0: "d~"}  # the
#                                                                    old planner's top grips' names (pick_options)
SIDE_DEPTHS = (0.0, 0.015)  # m past the item's centre along the approach (the item deep in the hand)
def _side_tilt_max() -> float:
    """ROPLAY_SIDE_TILT_MAX (deg; grip trials' probe only, unset = no cap): side grips steeper than this aren't sampled.
    Robot 12-14: the full can tipped out of every 20-30 deg side grip (0/4, head camera at the top of the lift)."""
    v = os.environ.get("ROPLAY_SIDE_TILT_MAX", "").strip()
    try:
        return float(v) if v else 1e9
    except ValueError:
        return 1e9


DEEP_MAX_TILT = 10.0  # deg: only shallow side grips go deeper (as stance.SHALLOW_TILTS)
HEIGHT_LEVELS = 4  # grasp heights on the item, from its middle up to SIDE_TOP_MIN below its top
SIDE_TOP_MIN = 0.025  # m: a side grip holds at least this far below the top (stance.SIDE_FROM_TOP's lower end)
TOP_DEPTHS = (0.03, 0.045)  # m below the top for a top-down pinch (stance.TOP_GRIP_DEPTH and a deeper one)
PRE = 0.09  # m back along the approach: the pre-grasp (stance.pick_options' `pre`)
MOUNT_BASE = (0.09, 0.0)  # base_link xy the round-item turns are measured from (stance.pick_options)
BOX_FACE_MAX_DEG = 90.0  # a box's faces offered as they face the arm's shoulder (stance.BOX_FACE_MAX_DEG)
LEAN_YAWS = (-0.15, 0.15, -0.3, 0.3)  # rad of waist turn (body_joint5) tried when the lean is on

# --- stage 1 -------------------------------------------------------------------------------------------------
IK_ITERS = 60
IK_DAMP = 0.02  # damped least squares
ROT_W = 0.25  # m per rad: a rotation error counts like this much position error in the solve
STEP_MAX = 0.25  # rad per joint per iteration
STALL_EVERY = 8  # iterations between progress checks: a row that ...
STALL_FAR = 5.0  # ... is still more than this x POS_TOL off and ...
STALL_GAIN = 0.95  # ... kept more than this share of its error since the last check stops there
NULL_GAIN = 0.05  # pull toward the arm's shape now in the null space (natural motion; ik.POSTURE_COST)
ELBOW_GAIN = 0.3  # the elbow pulled low and out in the null space, as the arm IK does (ik.ELBOW_COST)
FIELD_RES = 0.02  # m: the scene's distance field
FIELD_SLACK = FIELD_RES  # the field may read up to this much short: the filter allows it (the exact checks don't)
POINT_STEP = 0.02  # m between the robot's surface points checked against the field
KEEPOUT_SLACK = 0.005  # m: stage 1's unseen-space check (coarser points than the gate's) allows this, not the exact one
CHAIN_JUMP = 1.2  # rad: pre-grasp / grasp / lift on one arm shape (no joint swings more than this between them)
RESTARTS = 4  # random starts for a grasp the warm starts miss (ik.IK_RESTARTS: 6, one solve at a time)
RESTART_SEED = 20261208
GROUP_ITERS = 25  # iterations for a grip started from its group's solved representative (_solve_grouped)
GROUP_GIVE_UP = 0.05  # m: a representative that missed by more: its group isn't solved again from scratch
ALONG_STEPS = 3  # the pre-grasp and the lift: solved in this many steps along the line from the grasp ...
ALONG_ITERS = 15  # ... this many iterations each (twice for the last)
TOP_K = 12  # candidates handed to stage 2
EXACT_M = 24  # candidates given the exact checks (and the finger fit) in stage 1
BIN_CHUNK = 48  # candidates per batch of the (lazy, best first) drop check
GRASP_CHUNK = 768  # grips per batch of the lazy grasp IK (best first by the score before any IK)
LAZY_CHUNK = 256  # grips per batch of the lazy part of stage 1 (pre-grasp / lift, the arm's links, the drop)
MARGIN_M = 48  # candidates whose reach margin is measured (the best by the first score)
LEAN_COST = 0.2  # score: a waist turn only when it buys something
FALLBACK_OFF = os.environ.get("ROPLAY_GRASP_FALLBACK", "1") == "0"  # 0: no hand-made families after a failed search
REACH_SAMPLES = 12  # poses along the joint move out of the arm now checked against unseen space (stance.REACH_SAMPLES)
MARGIN_STEPS = (0.02, 0.04, 0.06)  # m the waypoints are pushed further out to measure the reach margin
CLOSER_STEPS = tuple(np.round(np.arange(0.02, 0.62, 0.02), 3))  # m: "move closer" search
CLOSER_BEST = 48  # candidates (nearest misses) the "move closer" search re-solves
CLOSER_COARSE = 0.06  # m: the item-closer scan's step ...
CLOSER_FINE = 0.01  # m: ... halved down to this
BIN_LOW = 0.05  # m above the bin's opening: the release (drop_in_bin's second 'on'; the item's bottom)
BIN_RISE = 0.15  # m: the empty hand's rise after it (skills.RETREAT_UP over the release); the carry's end is between
BIN_TURNS = (0.0, -0.4, 0.4, -0.8, 0.8)  # rad (skills.HELD_TURNS)
BIN_TIPS = (0.5, 1.0)  # rad (skills.BIN_TIP, BIN_TIP_FAR)

# --- scoring -------------------------------------------------------------------------------------------------
W_CLEAR = 1.0  # per CLEAR_CAP of clearance (capped)
CLEAR_CAP = 0.05
W_MARGIN = 1.0  # per MARGIN_STEPS[-1] of reach margin
W_NATURAL = 0.4  # per 3 rad of shape change from the arm now (shoulder x3: ik.shape_change)
W_TILT_ROUND = 1.2  # x (tilt / 50 deg)^2 for a round item: steep pads wedge it out (12-01 robot, 12-08 twin)
W_TOP_ROUND = 0.3  # a top-down pinch on a round item: after the level side grips
W_HEIGHT = 0.3  # x (height above the middle / half height): the higher, the more it tips in the hand
# The holding term (12-12: a full can held 36 mm above its centre, near its tapered top, slipped out at the lift):
# W_HOLD x the twist the item's weight puts on the grip line (mass x HOLD_ACCEL x the centre of mass's distance from
# the line between the pads) as a share of the pads' twisting friction (2 x pad torsion x the drive's most squeeze),
# over the share of the sliding friction its weight leaves (1 - m (g + a) / (2 mu N)): heavy items are held near
# their centre of mass, light ones barely care (hold_cost). The centre of mass = the item's middle (no better guess)
# W_HOLD: a full can held 34 mm up costs ~0.16, a 0.55 kg bottle held 50 mm up ~0.35 (W_HEIGHT gives both ~0.2-0.3).
# Kept that small on purpose (twin 12-12, docs/research/pick_fixes_1212.md section 2): the twin holds both high grips
# once the squeeze is firm, and at W_HOLD 0.5-1.0 the bottle's lower grips came first and its rehearsal ran out of tries
# on other checks (the close tipping it). The robot's grip log says whether the twist matters more
W_HOLD = 0.25
HOLD_ACCEL = 5.4  # m/s^2: the carry's accelerations + gravity across a hand tipped ~20 deg (twin guess 2026-12-12)
HOLD_SLIP_FLOOR = 0.2  # the share left is never taken below this (an item too heavy to hold: every grip equally bad)
W_PRIOR = 1.0  # x log(prior multiplier)
W_BACK = 1.0  # per BACK_REF the finger fit backed the grasp out of the hand (the item toward the fingertips)
BACK_REF = 0.02
W_LIMIT = 1.0  # a grip with a joint (or a wrist rule) inside LIMIT_MARGIN of its safe limit: down by up to this
LIMIT_MARGIN = 0.08  # rad


IK_WORK = [0, 0]  # batched IK (row-iterations, iterations) since import: a machine-independent measure of stage 1's work
ROW_MEMO = 200_000  # rows a look's batched-IK memo keeps (ArmChain.ik; cleared when full)


def row_memo_on() -> bool:
    """ArmChain.ik answers rows it solved before on this look from its memo (default on; $ROPLAY_IK_MEMO=0: off, as
    for the arm IK's memo)."""
    return os.environ.get("ROPLAY_IK_MEMO", "1") != "0"
