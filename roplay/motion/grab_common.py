"""The grab's shared numbers and small helpers (roplay/motion/grab.py's parts all read them here; `roplay.motion.grab`
still offers every one).
"""

from __future__ import annotations

from typing import Sequence

from roplay.motion.shared import GRASP_TOL_M
from roplay.robot.interface import Robot

LEAN_VEL = 0.15  # rad/s average torso speed (peak 1.5x with the ease in/out)
SHIFT_MIN = 0.01  # m / rad: smaller base shifts are inside the docking error, skip them
STAGING_BACK = 0.04  # m behind the pre-grasp where the fast lean+reach move ends
RETRY_GRASP_ERR = 0.004  # m: the hand ended further than this from the grasp point -> one more try
REACH_TOL = 0.03  # m: the hand ends the reach further than this from the staging point -> stop there
# After the grab's base move, the base's real pose against the plan's (after_base_move): how far the waypoints (fixed in
# the room) moved relative to the arm. Up to REACH_TOL the grab runs as it always ran with docking error: its moves aim
# at the room-fixed points from the arm as it is, and its own measured checks stop it safely (the reach ending more
# than REACH_TOL from its staging point, the hand landing LAND_SHORT_M short or MEAS_GRASP_TOL off). Past REACH_TOL the
# plan's pre-grasp arm shape would leave the hand further from its staging point than the grab's own reach check
# allows: a plan the grab can't run as verified, so it's checked again from where the base is before anything moves
# (twin 12-16, fry carton: a re-dock the stop cut 5 cm short ran on blind and aborted at the grasp, landed_short 90 mm).
# Not tighter: the twin's shift error (2 mm + 3 % of the move, the turn's likewise: ~5-7 mm at the hand, 1 sigma) would
# re-check about half the picks that shift, at ~0.5 s each (the IK, the reach's dry run and the lines). The real base's
# 4-6 cm overshoot (11-28) is past it: re-checked (or, a real run replaying its rehearsal, stopped).
BASE_OFF_TOL = REACH_TOL
# Before the fingers close, the hand must really be at the grasp point: the joints' readings, not the
# commands (the commanded pose always reads 0 error; real pick 2026-12-04 12:59 sat 8 mm high on the
# cube's edge, 9.5 mm off, and closed anyway). After a short settle the measured TCP (FK of the
# measured joints) is compared with the grasp point:
SETTLE_BEFORE_CLOSE_S = 0.25  # s the arm settles at the grasp point before it's measured
LAND_SHORT_M = 0.004  # m: stopped this much short along the approach = landed on something (A: a tolerance)
MEAS_GRASP_TOL = GRASP_TOL_M  # m: and never further than this from the grasp point overall (A; = cartesian.PATH_TOL)
# On top of both, the arm's own steady error at a still pose (settle_allowance): 0 in the twin; on the real robot
# the measured free-air error (gripper calib free_air_settle_err_m) or, while that is unmeasured, the static-sag
# model scaled to the logged real errors -- never more than SETTLE_ALLOW_MAX_M (A: past that it is a calibration
# problem, not something to wave through)
SETTLE_ALLOW_MAX_M = 0.006
HOLD_AFTER_CLOSE_S = 0.4  # s the closed fingers hold still before the lift (was 0.8; the stall check has settled them)
LAND_RETRIES = 1  # back off to the pre-grasp and come in again (slower) this many times, then abort
# Fingers stalled much NARROWER than the pads on the item would: a MISS since 12-12 (was a warning): let go, back off,
# report it (the pick fails at the close; the voice path's caller homes). Robot day 12-05 16:41: a 25-deg side grip
# on a 71 mm cube stalled at 68 mm against an expected ~80 mm (the twin, same grip: 76 mm) and the cube slipped out at
# the lift; 12-12 11:36: a full can planned at 72 mm stalled 10.7 mm narrower (the real can was 66 mm, held 36 mm above
# its centre) and slipped out at the lift -- the pads weren't where the finger model put them. Narrower than expected
# by more than STALL_MISS_K sigma (the item's width spread, the reading offset's on the robot: stall_gate_sigma) +
# STALL_MISS_TOL_M. DESIGN VALUES 2026-12-12 (user: -10.7 mm against today's spread is a miss): the eyes read
# cylinders +4 mm wide on average (sd ~5, physics.WIDTH_STD), so a real can read wide can trip it -- the robot's
# stall_check records (got - want per pick) say how often; widen K or fix the eyes' bias if it refuses good grips
STALL_MISS_K = 1.0

STALL_MISS_TOL_M = 0.003
# The real robot, refit 12-14 (docs/research/grip_trials_1214.md, 25 real stalls): the stall reading sits at the item's
# measured width +-7 mm on grips the eyes confirmed, and the finger model's expected reading runs 3-10 mm wider than
# that (the real pads squash ~10 mm), so "want - (sigma + 3 mm)" let go of confirmed holds at -8..-10 mm (the red can
# 3 of 3). The ~-17 mm stalls were one real miss, one crush, one cube the eyes read 13 mm wide: the stall can't tell
# them apart. On the robot a miss is a stall past the item's own width less this squash (and the same sigma + tol);
# whether it's in the hand is the hold at the top of the lift (with the effort squeeze a grip closed on nothing
# reads shut). The twin keeps the model's rule
REAL_MISS_SQUASH_M = 0.010
STALL_K = 3.0  # fingers stalled wider than the predicted pad-contact reading + this many sigma = not on the pads
# Self-check S6 (per pick): the running mean of the stall's got - want over a session's real picks. The applied
# reading offset (+4.7 mm, gripper calib) should leave it near 0; drifting past this = the offset (or the finger
# model) is off -- logged loudly (robot log `stall_drift`), the console/receipt shows it, nothing is refused.
STALL_DRIFT_WARN_M = 0.002
STALL_DRIFT_MIN_N = 3  # picks before the running mean is judged
# Lift probe (grip plan step 3; docs/research/landscape/grip_realism.md rec. 2): where the item first leaves
# the table, lift it LIFT_PROBE_UP_M, hold LIFT_PROBE_HOLD_S and watch the width reading. The servo still
# drives inward, so a slip or a pivot shows as the reading falling: by more than LIFT_PROBE_FALL_M, or down
# to the close command (robot day 12-05 16:43, the slipped side25: 81.4 -> 67.9 mm, closing on air; the held
# grips stayed ~81 mm) -> put it back down (the probe line in reverse), open, back off to the pre-grasp
# and report a slip, so the retry takes the next grip family. Switch: configs/motion_timing.yaml
# `lift_probe` (env ROPLAY_LIFT_PROBE=on|off). The rehearsal and the real run read the same switch
# (same process), so the real run replays what was rehearsed.
LIFT_PROBE_UP_M = 0.015  # m up (toward the lift point)
LIFT_PROBE_HOLD_S = 0.3  # s held there, the reading watched
LIFT_PROBE_SAMPLE_S = 0.05  # s between width readings in the hold
LIFT_PROBE_FALL_M = 0.0005  # m: the reading fell more than this from before the lift = slipping
LIFT_PROBE_AT_CMD_M = 0.001  # m: the reading within this of the close command = the fingers closed on air
LIFT_PROBE_SPEED = 0.08  # m/s mean hand speed of the probe and its put-back (the lift's own)


def stall_miss_log_only() -> bool:
    """ROPLAY_STALL_MISS=log (real-robot probe only): a stall far narrower than planned is logged, not a let-go."""
    import os

    return os.environ.get("ROPLAY_STALL_MISS", "").strip().lower() == "log"


def hold_check_log_only() -> bool:
    """ROPLAY_HOLD_CHECK=log (real-robot grip trials only): after the lift, a finger reading at the close command (the
    'closed on air' rule, EndEffector.is_holding) is logged, not called empty -- the fingers aren't shut, so the hand
    carries on and the put-back's labels (reading, head camera) say whether it held. Robot 12-14: the half-empty can
    crept 0.08 rad onto the command and sat still through the lift, held, and the rule opened the hand."""
    import os

    return os.environ.get("ROPLAY_HOLD_CHECK", "").strip().lower() == "log"


def _in_range(robot: Robot, names: Sequence[str], values: Sequence[float]) -> list:
    """Commands clipped a hair inside each joint's safe range: an IK that can't find a step (an
    infeasible QP holds the tick) or a start read a hair past the margin must not become a command the
    safety check refuses mid-move (twin demo-2 seed 23: the left wrist 12 mrad past, the whole run crashed)."""
    out = []
    for n, v in zip(names, values, strict=True):
        lo, hi = robot.profile.safe_range(n)
        out.append(min(max(float(v), lo + 1e-4), hi - 1e-4))
    return out
