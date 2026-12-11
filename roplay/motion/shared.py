"""Motion constants used in more than one place, in one place (magic-number audit 12-08, batch B3:
"Code vs config contradictions and duplicated constants"). Each had two or three hand-copied literals
that could drift apart; the modules that used them now import these (the old names stay as aliases there,
so callers and tests keep working).

Classes as in docs/research/magic_numbers_audit_1208.md: A = a safety tolerance (stays in code, named,
pinned by tests/test_motion_shared.py); B = physical / calibration (lives in a config file with
provenance: configs/robots/<profile>_gripper_calib.json, read through `roplay.motion.fingers`);
C = derived from the scene / the robot model at run time (the functions below).

Not here, on purpose: speed caps and speed classes (the robot profile + configs/motion_timing.yaml),
gate gaps (roplay.sim.gate: the rehearsal's own rules, imported by ik / clearance).
"""

from __future__ import annotations

from roplay.embodiment.profile import EmbodimentProfile

# --- A: tolerances ---------------------------------------------------------------------------------
# The hand within this of a grasp point counts as there: the rehearsed line's acceptance
# (cartesian.PATH_TOL) and the measured-hand gate before the fingers close (grab.MEAS_GRASP_TOL) are the
# same rule, so a line the planner accepts is one the execution gate accepts. (roplay/sim/skills.GRASP_TOL
# is a third copy, owned by batch B2: it should import this.)
GRASP_TOL_M = 0.006

# Non-pad gripper parts vs the item being picked. The ghost sweep (clearance) keeps GHOST_TOUCH_GAP_M;
# the IK keeps 1 mm more (IK_TOUCH_GAP_M), so a grip the ghost passed isn't refused by the IK for round-off,
# and the finger fit's no-spread side clearance (gripper calib side_min_m, 5 mm) equals the IK's.
GHOST_TOUCH_GAP_M = 0.004
IK_TOUCH_GAP_M = GHOST_TOUCH_GAP_M + 0.001

# Every joint target the motion code makes stays this far inside the profile's safe ranges and its coupled rules
# (the G2's |j6| + |j7| <= 1.92 wrist rule): the IK's QP rows (ik._SafetyLimit, the first user: 11-27), the batched
# IK's projection (grasp_search.ArmChain), the RRT's floor (jointplan.COUPLED_MIN) and any planner pose that is not a
# blend of such points (jointplan.keep_in_rules: grab.turn_on_the_way). Its job is round-off only: the IK's QP ends
# within 7e-7 rad of its row (twin 12-11, demo_table: 1.9190007 on the wrist rule) and the grab's line memo starts
# up to grab.LINE_REUSE_TOL (1e-6 rad a joint) from the planner's line, both far under it. Joint moves, corner
# Beziers and the timing's moving average only blend such points, so they stay inside (both sets are convex).
RULE_MARGIN_RAD = 1e-3

# --- the pick's geometry (one value each; were 2-3 copies) ------------------------------------------
PICK_LIFT_M = 0.12  # the pick's straight lift (stance.PICK_LIFT, pick_options, skill_grips defaults)
# Where grip bearings are measured from when the caller gives no shoulder: the arms' mount line, base_link xy
# (pick_options' and skill_grip_options' default; was a literal in both). The planner passes the real shoulder for
# box faces (pick_options face_mount); using it for every bearing (MOT-12) changes which grips are offered, so it
# waits for a rehearsal-golden review of its own.
MOUNT_BASE_XY = (0.09, 0.0)
# Opening for a grip the finger fit can't place (a pinched part, no item size): the item's width plus this.
# The finger-fit path opens by its own 2-sigma rule instead (fingers.side_clearance). 1.5 cm a side: the
# pre-fit planner's value, kept (robot runs 11-28..12-02 picked with it).
FALLBACK_OPEN_MARGIN_M = 0.03

# Grab speeds: the hand's mean speed on the lines near the item, and the reach's dry run (stance._reach_miss)
# x REACH_SPEED_X of it -- the dry run must step the same ticks as the grab it checks.
GRAB_SPEED_M_S = 0.08
REACH_SPEED_X = 1.5


# --- C: from the robot model ---------------------------------------------------------------------------
def max_opening(profile: EmbodimentProfile, end_effector: str) -> float:
    """The widest opening the gripper can really be commanded to: the profile's `max_width_m`, but never past
    its fully-open command (`m_per_unit` x (open_command - closed_command)). The G2 profile says 0.120 m while
    0.785 rad x 0.150 m/rad = 0.1178 m (audit 12-08): a plan at 0.120 would be clipped by the command."""
    return spec_max_opening(profile.end_effectors[end_effector])


def spec_max_opening(spec) -> float:
    """max_opening for a gripper spec itself (a ParallelGripperSpec)."""
    by_cmd = abs(spec.width_for_command(spec.open_command))
    return float(min(spec.max_width_m, by_cmd)) if by_cmd > 0 else float(spec.max_width_m)
