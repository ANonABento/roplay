"""Stance choice: for one grab, pick the torso pose + a small base shift that make every point of
the grab comfortable, while the robot stays stable. Then the arm does the grab with the torso
still (predictable motion).

Nothing is fixed per station: the choice comes from the reach maps (where each arm is comfy at
which angle), the robot's own mass model (centre of mass vs the wheel footprint) and the venue
(where the base may stand).

    ch = StanceChooser(profile)                         # robot-only model + both reach maps
    st = ch.choose([GripOption(waypoints=[...]), ...],  # base_link frame of where the robot is now
                   torso_now=..., arm_q=..., venue=venue, base_pose=(x, y, yaw))
    st.arm, st.torso, st.shift, st.option, st.seed, st.score, st.com_margin

`verify_in_scene()` then runs the real arm IK (collisions, other arm, items) in a twin of the
scene at that stance -- the reach maps are only the shortlist.

The search is a small cross-entropy method over (torso joints, dx, dy, dyaw): each candidate costs
two forward-kinematics passes and a few map lookups, so a few thousand candidates take ~0.3 s.
"""

from __future__ import annotations

import copy  # noqa: F401 -- (re-exported, as are the other imports marked so: this file was one module once)
import math  # noqa: F401
from dataclasses import dataclass, field, replace  # noqa: F401
from typing import Dict, List, Mapping, Optional, Sequence, Tuple  # noqa: F401

import mujoco
import numpy as np

from roplay.embodiment.profile import EmbodimentProfile
from roplay.motion.reach import ReachMap, _mount_body, reference_torso  # noqa: F401
from roplay.motion.shared import (FALLBACK_OPEN_MARGIN_M, GRAB_SPEED_M_S, MOUNT_BASE_XY, PICK_LIFT_M,  # noqa: F401
                                  REACH_SPEED_X, max_opening, spec_max_opening)
# The rest of what was this one file, in modules beside it (moved as they were; every name still importable from here):
#   stance_common.py   the plan's data (Waypoint, GripOption, Stance, Check, GrabPlan), frame helpers, shared constants
#   stance_chooser.py  StanceChooser (the stance search) and its scoring
#   stance_verify.py   verify_in_scene (the real IK in the scene), same_arm_twin, the riding arms
#   stance_clear.py    clear_options (the ghost gripper's sweep, tip back, lift cut)
#   stance_fit.py      GrabPlanner's ghost / lift_clear / fit_fingers (FitMixin)
#   stance_reach.py    GrabPlanner's reach, unseen, swept, lines, lean and nudge checks (ReachMixin)
# Kept here: the interim grasp heuristics and pick_options (tests read this file's text for them), GrabPlanner's plan /
# _plan (scripts/learn/bench_prior.py sets SHALLOW_TILTS and pick_options on this module), recheck / _verify_one (tests
# swap verify_in_scene on this module), and _fit_at / plan_with / _shortlist (they read the interim heuristics).
from roplay.motion.stance_chooser import (COM_MARGIN, GOOD_ENOUGH, MAX_SHIFT, MAX_TURN, PAYLOAD_KG,  # noqa: F401
                                          PER_GRIP, W_SHIFT, W_TORSO, W_TURN, StanceChooser, _hull, _inside_margin,
                                          smooth_score_base)
from roplay.motion.stance_clear import (LIFT_CUT_STEPS, TIP_BACK_STEP, _cut_lift, _straight_lift,  # noqa: F401
                                        _tip_back, clear_options)
from roplay.motion.stance_common import (BASE_JOINTS, CHECK_RIDING_ARMS, FIT_CHUNKS, FIT_PAR_MIN,  # noqa: F401
                                         FLOOR_MARGIN, LEAN_SAG, LIFT_CLEAR, LIFT_NEAR, OTHER_ARM_GAP,
                                         OTHER_ARM_SAMPLES, PICK_LIFT, PICK_LIFT_MAX, PICK_LIFT_MIN, REACH_GAP,
                                         REACH_SAMPLES, REFINE_MAX, REFINE_STEPS, ROBOT_BODY, TORSO_REFIT_MAX,
                                         TORSO_REFITS, UNSEEN_PLAN_MARGIN, _BODY_GEOMS, Check, GrabPlan, GripOption,
                                         Stance, Waypoint, _blend, _lift_at_least, body_clearance, floor_gap,
                                         item_frame, item_tilt_base, model_joint_names, set_gripper, shift_dir, shift_point,
                                         shifted_pose, tilt_options, turn_z_to, world_waypoints)
from roplay.motion.stance_fit import FitMixin
from roplay.motion.stance_reach import ReachMixin
from roplay.motion.stance_verify import (FREE_MISS, TWIN_ATOL, TWIN_GAP, TWIN_SAMPLES, _free_ik,  # noqa: F401
                                         _link_travel, _rides_clear, same_arm_twin, verify_in_scene)


BOX_FACE_MAX_DEG = 90.0  # square-on box approaches: every face that faces the arm's shoulder (off its bearing
#                          by less than this). A face's offer then only changes where it is side-on (90 deg),
#                          where no grip on it reaches anyway. Was 60 from the robot's centre: robot day 12-05
#                          a cube's face 1 deg past it in one look of the left arm's spot and inside in the next

# ==== INTERIM hand-tuned grasp heuristics (all of them, in one place) =====================================
# The rule is that grasps come from data (docs: no hand-tuned grasps); these are what the planner offers and
# prefers until that data exists. User decision 2026-12-08 (magic-number audit MOT-10 / MOT-39 / MOT-11): KEEP
# them for demo 1, marked interim, with provenance. Each says what would replace it. Bench day collects:
#   (a) per-grip outcomes of the grip families below on the demo items (grips.jsonl / item memory: grip key,
#       depth below the top, tilt, back_m, stall got-want, hold/slip at the lift probe), ~10 tries per family
#       per item kind -- feeds learn.real_grips.prior_weight, which then orders grips (it already can);
#   (b) the pad: its real length and where along the finger it starts (gauge / chalk test; gripper calib
#       pad_len_m), which fixes TOP_GRIP_DEPTH / SIDE_FROM_TOP from geometry (fingers.FingerProfile) instead;
#   (c) for the candidate grid: which tilts / azimuths ever win (a) -- prune or densify from those.
# Note: SIDE_FROM_TOP's "pads ~2 cm" contradicts the calib's pad_len_m 15 mm (an estimate): (b) settles it.
TOP_GRIP_DEPTH = 0.03  # m below the item's top for a top-down pinch: the pads hold the top part and the gripper's
#                        linkage stays above the item (OmniPicker throat is shallow). Provenance: A1 robot picks
#                        11-28..12-01 (can, cube). Replace: (b) pad geometry + (a) per-depth outcomes
SHORT_ITEM = 0.09  # m: items shorter than this also get side grips pinching their top part, because a side grip at
#                    mid-height of a short item puts the wrist and finger links in the table. Provenance: twin
#                    planning 12-01 (sock bundle, cube). Replace: generate the raised side grips for every item and
#                    let the ghost / IK refuse the ones that hit the table, (a) rank them
SIDE_FROM_TOP = (0.025, 0.03)  # m below the top: where those raised side grips hold. Not less: the pads are ~2 cm
#                              thick, and at 1.2 cm the fingers held only the very top of a sock bundle (robot
#                              2026-12-01) -- too little to stall them, so it read as a miss. Replace: (b) + (a)
FIT_BACK_PREFER = 0.01  # m: grips the finger fit backed out of the hand less than this are checked first. Provenance:
#                         twin tall cup 2026-12-03 (pinched high, tipped out). Replace: (a) outcome vs back_m
PART_PINCH = 0.01  # m: an item wider than the grip's width + this across the fingers is pinched by a part (no
#                    finger fit). Provenance: tray-rim grips (demo 2). Replace: the skill's own contact width
SHAPE_GRIP_DEEPER = 0.015  # m: shallow shape-only side grips aim this far past the centre (item deep in the hand).
#                            Provenance: A1 robot can tries 2026-12-01 (25 deg pads popped it out). Replace: (a)
SHALLOW_TILTS = (0.0, 10.0)  # deg: tried first for shape-only side grips (same provenance). Replace: (a) + (c)
PICK_TILTS_DEG = (0.0, 25.0, 50.0)  # deg downward tilts of the side grips (candidate grid, MOT-11). Replace: (c)
PICK_AZIMUTHS_DEG = (0.0, -35.0, 35.0, -65.0, 65.0)  # deg off the shoulder bearing (candidate grid). Replace: (c)
PRE_GRASP_M = 0.09  # m: the pre-grasp stands this far back along the approach (fingers ~8 cm + staging). Replace:
#                     finger length (FingerProfile) + k x pose_std, once (a) says what margin the real arm needs
GRIP_CONE_DEG = 15.0  # deg: how far a grip's approach may turn while checking it
# ==========================================================================================================


def pick_options(center_base, height: Optional[float] = None, item_yaw: Optional[float] = None,
                 footprint: Optional[Sequence[float]] = None,
                 tilts_deg: Sequence[float] = PICK_TILTS_DEG, azimuths_deg: Sequence[float] = PICK_AZIMUTHS_DEG,
                 top_down: bool = True, pre: float = PRE_GRASP_M, lift: float = PICK_LIFT_M,
                 cone_deg: float = GRIP_CONE_DEG, top_depth: float = TOP_GRIP_DEPTH, mount_base=MOUNT_BASE_XY,
                 deeper: float = 0.0, face_mount=None) -> List[GripOption]:
    """Grip options for picking an upright item centred at `center_base` (base_link frame), `height`
    tall:
    - side pinches across the middle, coming from the robot's side (bearing from the shoulders,
      turned by each azimuth so a blocked side has alternatives) at a few downward tilts; the
      fingers open horizontally; for a box (item_yaw given) also square to each face that
      faces the robot, so the fingers close straight across it -- with `footprint` (the box's
      x / y size in its own frame) those hold the near end, `top_depth` in from the face;
    - top-down near the top, fingers along the item's faces (item_yaw) or across the bearing.
    `deeper`: side grips aim this far past the item's centre along the approach, so an error short
    of it lands the item toward the palm (closing then pushes it in) instead of at the fingertips
    (where a round item wedges out). `face_mount`: the grabbing arm's shoulder (base_link xy): a box's
    faces are offered as they face it (default: from `mount_base`).
    Each: pre-grasp `pre` m back along the approach, grasp, lift `lift` m straight up. The checks
    hold each option's exact rotation, so offer several and let the chooser pick."""
    c = np.asarray(center_base, float)
    b = c[:2] - np.asarray(mount_base)
    bearing = math.atan2(b[1], b[0])
    up = np.array([0.0, 0.0, 1.0])
    grips = []
    heads = [(bearing + math.radians(az), f"@{az:+.0f}" if az else "", 0.0) for az in azimuths_deg]
    if item_yaw is not None:
        # a box only fits between the fingers across one face: also come in square to its faces
        # (the ones facing the robot), so the fingers close straight across the box. Only those:
        # a slanted pinch closes on two edges, holds loosely and turns the box as it closes.
        heads = []
        fb = c[:2] - np.asarray(face_mount if face_mount is not None else mount_base, float)[:2]
        face_bearing = math.atan2(fb[1], fb[0])
        for k in range(4):
            h = item_yaw + k * math.pi / 2
            off = (h - bearing + math.pi) % (2 * math.pi) - math.pi
            if abs((h - face_bearing + math.pi) % (2 * math.pi) - math.pi) < math.radians(BOX_FACE_MAX_DEG):
                half = footprint[k % 2] / 2 if footprint is not None else 0.0
                heads.append((bearing + off, f"@f{k}", max(0.0, half - top_depth)))
    lifts = [0.0]
    if height is not None and height < SHORT_ITEM:
        lifts += [height / 2 - d for d in SIDE_FROM_TOP if height / 2 - d > 0.003]
    from roplay.motion.grasp_search import _side_tilt_max  # (the grip trials' probe cap; unset = none)

    tilts_deg = [t for t in tilts_deg if t <= _side_tilt_max()]
    for (h, htag, back), dz, t in ((hd, dz, t) for hd in heads for dz in lifts for t in tilts_deg):
        ztag = f"^{dz * 1e3:.0f}" if dz else ""
        r = math.radians(t)
        a = np.array([math.cos(h) * math.cos(r), math.sin(h) * math.cos(r), -math.sin(r)])
        f = np.cross(up, a)
        f = f / np.linalg.norm(f)
        for sign, tag in ((1.0, ""), (-1.0, "~")):  # rolled 180 deg: wrist camera on the other side
            g = c - back * np.array([math.cos(h), math.sin(h), 0.0])  # near end of a long box
            g = g + deeper * np.array([math.cos(h), math.sin(h), 0.0]) + dz * up
            grips.append((f"side{t:.0f}" + htag + ztag + tag, a, sign * f, False, g))
    if top_down:
        # a box: fingers across one pair of faces or the other. A round item can be pinched from
        # above at any turn: also the diagonals, so a neighbour or a bin wall beside the fingers
        # still leaves a way in
        yaws = [item_yaw, item_yaw + math.pi / 2] if item_yaw is not None else \
            [bearing + math.pi / 2, bearing, bearing + math.pi / 4, bearing - math.pi / 4]
        for n, yw in enumerate(yaws):
            for sign, tag in ((1.0, ""), (-1.0, "~")):
                grips.append((f"top{'abcd'[n]}{tag}", np.array([0.0, 0.0, -1.0]),
                              sign * np.array([math.cos(yw), math.sin(yw), 0.0]), True, c))
    out = []
    for name, a, f, top, g in grips:
        g = np.array(g, float)
        if top and height is not None:
            g[2] = c[2] + max(0.0, height / 2 - top_depth)
        out.append(GripOption(name=name, finger=f, waypoints=[
            Waypoint(g - pre * a, a, cone_deg), Waypoint(g, a, cone_deg), Waypoint(g + lift * up, a, cone_deg)]))
    return out


class GrabPlanner(FitMixin, ReachMixin):
    """Plan a pick for one item in a twin of the scene: grip options for every arm -> drop those
    whose approach isn't clear (ghost gripper) -> stance search over the rest -> real IK check of
    the best stance per arm x grip until one passes."""

    def __init__(self, profile: EmbodimentProfile, scene_model: mujoco.MjModel, chooser: Optional[StanceChooser] = None,
                 iks: Optional[Mapping[str, "ArmIK"]] = None, allow_base: bool = True,  # noqa: F821
                 allow_torso: bool = True, arms: Optional[Sequence[str]] = None):
        """allow_base False: never shift the base (stationary demo). allow_torso False: keep the
        torso where it is. arms: the arms it may use (default all)."""
        from roplay.motion.ik import ArmIK

        self.profile, self.m = profile, scene_model
        self.allow_base, self.allow_torso = allow_base, allow_torso
        self.arms = list(arms) if arms else None
        self.chooser = chooser or StanceChooser(profile)
        self.iks = dict(iks) if iks else {a: ArmIK(profile, scene_model, a) for a in profile.arms}
        self._ghosts: Dict[Tuple[str, float], list] = {}
        self._torso_pass = False  # inside the leaning pass of plan_with
        self._prune_reach = False  # plan_with(prune_reach=True) running: checks skip provably unreachable waypoints
        # optional grip ranking from data (Track D): anything with weight(option_name, kind) in (0, 1];
        # it only reorders the stances to check within a pass, never adds or removes grips
        self.prior = None
        self._kind: Optional[str] = None
        self._shape: Optional[str] = None  # the item's shape for the prior: "box" (a yaw) / "cylinder"
        self._roundness: Optional[Tuple[float, float]] = None  # a superquadric item's (e1, e2): the finger fit's shape
        self._tilt_b: Optional[np.ndarray] = None  # the item's tilt (rotation, base_link) on a tilted top, else None
        self._near: Tuple[str, ...] = ()  # the plan's `near` (things it may come close to): the fit then keeps no floor
        self._skill_grips = False  # the plan's grips come from a skill (their width: the skill's contact width)
        self._min_lift: Optional[float] = None  # a pick's least lift (plan_with lowers a lift blocked overhead to it)
        self.keepout = None  # space the eyes didn't see (roplay.sim.keepout.KeepOut): the gate's rule, checked on the reach
        self._ko_pts: Dict[str, tuple] = {}
        self._tiks: Dict[str, "ArmIK"] = {}  # noqa: F821 -- whole-body (arm + torso) solvers, built on first use
        # optional hooks set from outside, declared here (MOT-41: a typo in a setter no longer silently disables one)
        self.leg_planner = None  # a split rehearsal's cuRobo service (roplay.sim.curobo_legs), else None
        self.fit_memo: Optional[Dict] = None  # finger fits keyed by their inputs (roplay.sim.rehearse), else None
        # the base's obstacle stop as it will see a base move from here: a callable giving the obstacles its watch sees
        # now (base frame xy, runtime.navigation.watch.ObstacleWatch.obstacles of the robot's latest sweeps), or None
        # (no LiDAR on this backend). A stance whose base move the stop would cut short is checked where it would end
        # (_fit_stop: the plan's notes say so)
        self.stop_obstacles = None
        self._stop_now = None  # (inside _verify) the obstacles for this plan's base moves
        from roplay.motion.grasp_search import attach  # (hook) shape-only picks: sampled grips, cheap filter first

        self.search = attach(self)  # None when $ROPLAY_GRASP_SEARCH=0: the hand-made grip families as before

    def plan(self, qpos: np.ndarray, item: str, center_world, height: float, width: float,
             item_yaw_world: Optional[float], base_pose, venue=None, torso_now=None, arm_q=None,
             arms: Optional[Sequence[str]] = None, max_checks: int = 6,
             footprint: Optional[Sequence[float]] = None, skill=None,
             extents: Optional[Sequence[float]] = None, ride: Sequence[str] = (),
             near: Sequence[str] = (), avoid: Sequence[str] = (), only: Optional[str] = None,
             kind: Optional[str] = None, pose_std: Optional[float] = None,
             roundness: Optional[Sequence[float]] = None, item_up: Optional[Sequence[float]] = None) -> GrabPlan:
        """qpos: the scene now (robot at base_pose); item: its body name; width: across the item
        where the fingers close (cylinder diameter / box short side); footprint: a box's x / y
        size in its own frame (lets side grips hold the near end of a long box).
        skill + extents (the item's full x / y / z): grips come from the SkillPackage's grasps
        adapted to this item (`skill_grips`); otherwise from the shape alone (`pick_options`).
        ride: things that move with the item once in contact (cups on a tray being slid): avoided
        on the way in, ignored after contact (by the IK too, via ArmIK.held).
        near: things the gripper may come within the touch gap of, like the item itself (the
        table under a low rim being pinched).
        avoid: grip families (`grip_log.grip_key`) not to use: they missed this item already, or
        keep failing on its kind. only: this exact grip and no other (the real pick runs the grip
        its rehearsal passed with). kind: the item's kind (its label), for the grip prior.
        pose_std: the item's position spread (1 sigma, m) from perception: the open fingers keep
        2 sigma from it on each side (fingers.side_clearance); None = as seen (the twin's truth).
        roundness: an upright superquadric item's (e1, e2) (sim/superquadric.py; the eyes' tier between the
        primitives and a blob): the fingers fit its surface, not its bounding box's; the grip prior takes the
        primitive it is nearest (round footprint: a cylinder, else a box). None: a box / cylinder.
        item_up: the item's own up (world unit vector) when it stands on a tilted top (the top's normal: the twin stands
        it there, venue.tilt_normal); its yaw is then about that axis. Grips are sampled, fitted and checked in that
        frame and lift along it (grasp_search). None: upright, exactly as before."""
        self._kind = kind
        self._tilt_b = item_tilt_base(item_up, base_pose[2])
        self._near = tuple(near)
        self._skill_grips = skill is not None
        self._roundness = tuple(float(e) for e in roundness) if roundness is not None else None
        self._shape = "cylinder" if item_yaw_world is None else "box"
        size = extents if extents is not None else (footprint if footprint is not None else None)
        if self._roundness is not None and size is not None:
            from roplay.sim.superquadric import nearest_primitive

            self._shape = nearest_primitive(size, self._roundness)
        try:
            return self._plan(qpos, item, center_world, height, width, item_yaw_world, base_pose, venue, torso_now,
                              arm_q, arms, max_checks, footprint, skill, extents, ride, near, avoid, only, pose_std)
        finally:
            self._kind = self._shape = self._roundness = None
            self._tilt_b = None
            self._near = ()
            self._skill_grips = False
            self._min_lift = None

    def _plan(self, qpos, item, center_world, height, width, item_yaw_world, base_pose, venue, torso_now, arm_q,
              arms, max_checks, footprint, skill, extents, ride, near, avoid, only, pose_std=None) -> GrabPlan:
        from roplay.motion.grip_log import grip_key

        def allowed(opts: List[GripOption]) -> List[GripOption]:
            if only is not None:  # (a name, or a rehearsed grip's geometry: grasp_search.RehearsedGrip, by its name here)
                return [o for o in opts if o.name == getattr(only, "name", only)]
            return [o for o in opts if grip_key(o.name) not in set(avoid)]

        d = mujoco.MjData(self.m)
        d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, d)
        base_z = float(d.body(self.profile.base_frame).xpos[2])
        x, y, yaw = base_pose
        c, s = math.cos(yaw), math.sin(yaw)
        w = np.asarray(center_world, float)
        pb = np.array([c * (w[0] - x) + s * (w[1] - y), -s * (w[0] - x) + c * (w[1] - y), w[2] - base_z])
        iy = None if item_yaw_world is None else item_yaw_world - yaw
        arms = list(arms or self.arms or self.profile.arms)
        widest = max_opening(self.profile, self.profile.arms[arms[0]].end_effector)
        if skill is not None:
            from roplay.motion.skill_grips import skill_grip_options

            if extents is None:
                raise ValueError("a skill-driven plan needs the item's extents")
            base_opts = skill_grip_options(skill, pb, extents, iy)  # (upright: turned with the item below, its lift too)
            width = max((o.width or 0.0) for o in base_opts) if base_opts else width
        grip = float(min(widest, width + FALLBACK_OPEN_MARGIN_M))  # (grips the finger fit can't place: as before)
        # the item's shape for the finger fit: a box (yaw known) or an upright round item
        if extents is not None:
            ext = tuple(float(v) for v in extents)
        elif footprint is not None:
            ext = (float(footprint[0]), float(footprint[1]), float(height or 0.0))
        else:
            ext = (float(width), float(width), float(height or 0.0))
        fit_notes: List[str] = []

        def fitted(opts: List[GripOption]) -> List[GripOption]:
            if ext[2] <= 0.0 or min(ext[:2]) <= 0.0:
                return opts  # no size to fit the fingers to
            kept, why = self.fit_fingers(opts, pb, ext, iy, pose_std, roundness=self._roundness)
            fit_notes.extend(why)
            return kept

        lift = self.lift_clear(d, item, w, height)
        self._min_lift = min(lift, PICK_LIFT_MIN)  # (a lift blocked overhead may be cut down to this, plan_with)
        if skill is None and self.search is not None:  # (hook) roplay.motion.grasp_search: two-stage search; the
            # hand-made families below only when its candidates all failed the checks (never worse than before)
            found = self.search.plan(qpos, item, w, height, width, item_yaw_world, base_pose, venue, torso_now, arm_q,
                                     arms, footprint, extents, lift, near, ride, avoid, only,
                                     lambda opts: fitted(allowed(opts)), grip, pose_std, fit_notes)
            if found.ok or not self.search.fall_back(found):
                return found
            fit_notes.clear()
        options: List[GripOption] = []
        for a in arms:
            if skill is not None:
                opts = [GripOption(_lift_at_least(o.waypoints, lift), o.name, None, o.finger, o.width) for o in base_opts]
            else:
                opts = pick_options(pb, height, iy, footprint, face_mount=self._shoulder_base(d, a, base_pose), lift=lift)
                for o in opts:
                    o.width = width
            opts = tilt_options(opts, pb, self._tilt_b)  # (on a tilted top: in the item's own frame)
            for o in opts:
                o.arm = a
                o.name = f"{a[0]}:{o.name}"
            options += opts
        push = skill is not None and bool(skill.grasps) and all(g.kind == "push" for g in skill.grasps)
        if skill is None:
            # shape-only: shallow side grips with the item deep in the hand first. Steeper pads on a
            # smooth round item wedge it out (A1 robot tries, 2026-12-01: a can at 25 deg popped out
            # every time); fall back to the full set only when nothing shallow fits
            first: List[GripOption] = []
            for a in arms:
                for o in tilt_options(pick_options(pb, height, iy, footprint, tilts_deg=SHALLOW_TILTS, top_down=False,
                                                   deeper=SHAPE_GRIP_DEEPER, face_mount=self._shoulder_base(d, a, base_pose),
                                                   lift=lift), pb, self._tilt_b):
                    o.arm, o.width, o.name = a, width, f"{a[0]}:{o.name}"
                    first.append(o)
            first = fitted(allowed(first))
            plan = self.plan_with(qpos, first, (item, *near), grip, w, base_pose, venue, torso_now, arm_q, max_checks,
                                  ride=ride) if first else None
            if plan is not None and plan.ok:
                return plan
        n_all = len(options)
        options = allowed(options)
        if not options:
            why = f"grip {only} isn't available" if only else f"all {n_all} grips already missed or keep failing"
            return GrabPlan(False, None, None, None, grip, [why])
        if not push:
            n_allowed = len(options)
            options = fitted(options)
            if not options:
                close = any("need a closer look" in n for n in fit_notes)
                why = (f"need a closer look: the item's position is only known to +-{pose_std * 1e3:.0f} mm, too "
                       f"loose for the fingers on every grip" if close else
                       f"none of the {n_allowed} grips fits the fingers around it")
                return GrabPlan(False, None, None, None, grip, list(dict.fromkeys(fit_notes))[-6:] + [why])
        plan = self.plan_with(qpos, options, (item, *near), grip, w, base_pose, venue, torso_now, arm_q, max_checks,
                              ride=ride, push=push)
        if fit_notes:
            plan.notes = list(dict.fromkeys(fit_notes))[-6:] + plan.notes
        return plan

    def _fit_at(self, o: GripOption, Rb, fp, pts, side: float, side0: float, pose_std, off: float,
                back_min: float = 0.0) -> Tuple:
        """_fit_one with the closing centre `off` m along the finger axis (calib centre_offset), backed out at least
        `back_min` (_floor_back)."""
        from roplay.motion.fingers import fit_grip

        wps = [Waypoint(np.asarray(wp.pos, float) - off * Rb[:, 1], wp.approach, wp.cone_deg) for wp in o.waypoints]
        P = (pts - np.asarray(wps[1].pos, float)) @ Rb
        ys = P[np.abs(P[:, 0]) <= fp.x_half, 1]
        span = float(ys.max() - ys.min()) if len(ys) else 0.0
        if o.width and span > o.width + PART_PINCH and (self._skill_grips or span + 2 * side0 > spec_max_opening(fp.spec)):
            # the fingers pinch a part of it (a tray's rim), not across it: no item-wide fit. A shape-only grip's width
            # is the item's narrow side: one closing across a box's long side that fits whole between the open fingers
            # is fitted as it is (12-11 mat: the 82 x 43 mm sock's long-side top grips were taken for a rim pinch, the
            # ghost opened at 73 mm onto the 82 mm box and refused every one)
            return ("pinch",)
        if not math.isfinite(back_min):
            return ("fail", f"{o.name}: level, the gripper can't keep {floor_gap() * 1e3:.0f} mm from what it "
                            f"stands on at this height")
        bands: Dict = {}  # the item's bands per depth, shared by the fits below (same points)
        f, w = fit_grip(fp, P, side, bands=bands, back_min=back_min)
        used = side
        if f is None and pose_std and side > side0 + 1e-9:
            # 2 sigma doesn't fit the opening: the widest side clearance that does, down to the
            # no-spread minimum (robot day 12-05: a 7.4 cm cube at sigma 14 mm needed 130 mm of the
            # 120 mm opening, and the tapered fingers clear it by ~11 mm a side at best; the 14 mm is
            # the eyes' guessed spread, the 12-04 pass had 7.5 mm a side). The pre-close pose gate and
            # the edge-grip back-off still catch a miss.
            for s_try in np.linspace(side, side0, 9)[1:]:
                f, w2 = fit_grip(fp, P, float(s_try), bands=bands, back_min=back_min)
                if f is not None:
                    used = float(s_try)  # (MOT-05: the clearance really planned with rides on the option: side_m)
                    break
        if f is None:
            if side > side0 + 1e-9 and fit_grip(fp, P, side0, bands=bands, back_min=back_min)[0] is not None:
                w = f"need a closer look (+-{side * 1e3:.0f} mm a side is too much: {w})"
            if back_min > 0.0:
                w += f" (backed out {back_min * 1e3:.0f} mm to keep {floor_gap() * 1e3:.0f} mm from what it stands on)"
            return ("fail", f"{o.name}: {w}")
        a = Rb[:, 2]
        return ("fit", tuple((np.array(np.asarray(wp.pos, float) - f.back_m * a, float),
                              None if wp.approach is None else np.array(wp.approach, float), wp.cone_deg) for wp in wps),
                (float(f.open_m), float(f.stall_m), float(f.back_m), float(used), float(f.out_front_m)))

    def plan_with(self, qpos: np.ndarray, options: Sequence[GripOption], touch: Sequence[str], grip: float,
                  center_world, base_pose, venue=None, torso_now=None, arm_q=None, max_checks: int = 6,
                  ride: Sequence[str] = (), push: bool = False, held: Sequence[str] = (),
                  prune_reach: bool = False) -> GrabPlan:
        """The search for given grip options (each with its arm set; base_link waypoints for the
        robot at base_pose): drop those whose approach isn't clear (ghost gripper open `grip`,
        `touch` may be touched), stance search over the rest, real IK check of the best stances
        until one passes. Used by plan() for picks, and directly for place / drop / push moves.
        prune_reach: a shortlisted stance with a waypoint provably out of the arm's reach (ArmIK.out_of_reach) fails
        its check without the IK's solves (and restarts), when nothing reads the failed check's miss (no base step,
        no lean after it: _verify_one). The same stances pass and fail, in the same order; only the note of such a
        failure says "out of the arm's reach" instead of the IK's miss."""
        if prune_reach != self._prune_reach:
            was, self._prune_reach = self._prune_reach, prune_reach
            try:
                return self.plan_with(qpos, options, touch, grip, center_world, base_pose, venue, torso_now, arm_q,
                                      max_checks, ride, push, held, prune_reach)
            finally:
                self._prune_reach = was
        if self.allow_torso and not self._torso_pass:
            # the crouch as it is first (what works from here keeps working, and the robot doesn't
            # lean for an item it can reach anyway); lean only for what that can't reach
            self.allow_torso = False
            try:
                still = self.plan_with(qpos, options, touch, grip, center_world, base_pose, venue, torso_now, arm_q,
                                       max_checks, ride, push, held, prune_reach)
            finally:
                self.allow_torso = True
            if still.ok:
                return still
            self._torso_pass = True
            try:
                leant = self.plan_with(qpos, options, touch, grip, center_world, base_pose, venue, torso_now, arm_q,
                                       max_checks, ride, push, held, prune_reach)
            finally:
                self._torso_pass = False
            leant.notes = still.notes + ["leaning:"] + leant.notes
            leant.tried += still.tried
            return leant
        from roplay.motion.clearance import Clearance

        d = mujoco.MjData(self.m)
        d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, d)
        base_z = float(d.body(self.profile.base_frame).xpos[2])
        w = np.asarray(center_world, float)
        notes: List[str] = []
        if self.arms:
            options = [o for o in options if o.arm in self.arms]
            if not options:
                return GrabPlan(False, None, None, None, grip, [f"no grip for arms {self.arms}"])
        kept: List[GripOption] = []
        # each grip's ghost is open as wide as the grab will open it (its finger fit, else `grip`)
        for a, gw, fit in dict.fromkeys((o.arm, round(o.open_m or grip, 4), o.open_m is not None) for o in options):
            cl = Clearance(self.m, d, self.ghost(a, gw, pads_only=fit), w)
            # a grasp (plan(): _min_lift set) the finger fit didn't place -- a part pinched, a tray's rim -- touches the
            # item with its fingers' faces, not end-on with its tips (a fitted grip's tips are already kept off the item
            # by the fit; places, drops and pushes as before)
            cl.tips = not push and not fit and self._min_lift is not None
            cl.held = tuple(held)  # (a place: the held item rides in the hand, wherever the twin has it now)
            opts = [o for o in options if o.arm == a and round(o.open_m or grip, 4) == gw and (o.open_m is not None) == fit]
            keep, why = clear_options(opts, cl, base_pose, base_z, tuple(touch), tuple(ride), push,
                                      min_lift=self._min_lift, tip_back=self._tip_back_max() if cl.tips else 0.0)
            kept += [opts[i] for i in keep]
            notes += why
        options = kept
        if not options:
            return GrabPlan(False, None, None, None, grip, notes + ["no grip has a clear approach"])
        # grips the finger fit had to back far out of the hand hold less of the item (a V-open finger pushes it toward
        # the tips: a tall cup pinched high and tilted tipped out, twin 2026-12-03): those that keep it where the grip
        # wanted it get the stance search to themselves first, the others only if none of them passes. Searched
        # together, the backed-out grips took the stance search's samples and changed the stance it found for the
        # rest (twin demo_booth fries 12-15: side grips the finger links back 10-32 mm out of the hand joined the
        # search, and the top grip's stance became a re-dock into the base's obstacle-stop margin, cut short)
        backed = [o for o in options if (o.back_m or 0.0) > FIT_BACK_PREFER]
        if backed and len(backed) < len(options):
            first = self._shortlist([o for o in options if (o.back_m or 0.0) <= FIT_BACK_PREFER], qpos, touch, grip,
                                    base_pose, venue, torso_now, arm_q, max_checks, ride, push, list(notes))
            if first.ok:
                return first
            rest = self._shortlist(backed, qpos, touch, grip, base_pose, venue, torso_now, arm_q, max_checks, ride,
                                   push, first.notes)
            rest.tried += first.tried
            return rest
        return self._shortlist(options, qpos, touch, grip, base_pose, venue, torso_now, arm_q, max_checks, ride, push,
                               notes)

    def _shortlist(self, options, qpos, touch, grip, base_pose, venue, torso_now, arm_q, max_checks, ride, push,
                   notes) -> GrabPlan:
        """plan_with's stance search over `options` (their approaches already clear) and the checks of its shortlist."""
        arms = list(dict.fromkeys(o.arm for o in options))
        weights = None
        if self.prior is not None and self._kind is not None:
            from roplay.learn.real_grips import prior_weight

            weights = {o.name: max(1e-3, prior_weight(self.prior, o.name, self._kind, self._shape)) for o in options}
            if all(abs(v - 1.0) < 1e-9 for v in weights.values()):
                weights = None
        cands = self.chooser.choose(options, torso_now=torso_now, arm_q=arm_q, venue=venue, base_pose=base_pose,
                                    top=max_checks, arms=arms, allow_base=self.allow_base,
                                    allow_torso=self.allow_torso, weights=weights)
        # the reach maps don't see the wrist roll, so a grip and its 180-deg-rolled twin always
        # tie and the chooser returns whichever comes first: when one fails, check the twin too
        by_name = {o.name: i for i, o in enumerate(options)}

        def twin(i: int) -> Optional[int]:
            n = options[i].name
            return by_name.get(n[:-1] if n.endswith("~") else n + "~")

        if isinstance(cands, Stance):
            cands = [cands]
        # (the grip prior, when there is one, is in the stances' scores: it ranked the shortlist itself)
        # the grips the fit backed far out of the hand checked last (plan_with: only when they're all such)
        cands = sorted(cands, key=lambda c: options[c.option].back_m > FIT_BACK_PREFER)
        lp = getattr(self, "leg_planner", None)  # (a split rehearsal's cuRobo service, step 4; else None: today's)
        if lp is not None and not ride and not push:
            # those cuRobo's batched IK finds out of reach checked last (a reorder only: each still checked)
            cands = lp.rank_grips(self, qpos, cands, options, base_pose, grip)
        saved_held = {a: ik.held for a, ik in self.iks.items()}
        for ik in self.iks.values():
            ik.held = tuple(ik.held) + tuple(ride) + (tuple(touch) if push else ())  # a push may use any finger part
        try:
            return self._verify(cands, options, qpos, touch, grip, base_pose, venue, torso_now, arm_q, notes, twin)
        finally:
            for a, ik in self.iks.items():
                ik.held = saved_held[a]

    def _verify(self, cands, options, qpos, touch, grip0, base_pose, venue, torso_now, arm_q, notes, twin) -> GrabPlan:
        """Check the shortlisted stances in order until one passes (`_verify_one`). Each check is a function of
        the scene and its candidate alone, so the next ones may be checked ahead in worker processes
        (roplay.sim.rehearse_par.ordered: the results are taken in this same order, the first pass wins as ever)."""
        from contextlib import closing

        from roplay.sim.rehearse_par import ordered

        tried = 0
        # The reach maps only rank (MOT-03, audit 12-08): 5 cm cells, sampled at the upright torso with the other
        # arm at 0 -- a reachable grip can sit in a cell the sampler never filled (the robot standing further back
        # than the maps' samples, 12-08). So grips the maps rate 0 are still checked with the real IK, after every
        # grip they rate above 0 (a pass among those is found first, exactly as before).
        todo = [c for c in cands if c.score > 0] + [c for c in cands if c.score <= 0]
        n_zero = sum(1 for c in cands if c.score <= 0)
        if n_zero and len(cands) > 1:
            notes.append(f"{n_zero} of {len(cands)} shortlisted grips are outside the reach maps' filled cells: "
                         f"checked with the IK anyway (the maps only rank)")

        def one(cand):
            return self._verify_one(cand, cands, options, qpos, touch, grip0, base_pose, venue, torso_now, arm_q, twin)

        # the obstacle stop's view of a base move from here, once per plan (read before any worker forks), only when a
        # base move may come up: a shortlisted stance shifts, or a base step may (REFINE_STEPS)
        was = getattr(self, "_stop_now", None)
        self._stop_now = GrabPlanner._stop_obs(self, todo)
        try:
            with closing(ordered(one, todo)) as results:
                for ok, cand, oi, chk, grip, n, add in results:
                    tried += n
                    notes.extend(add)
                    if ok:
                        return GrabPlan(True, cand, options[oi], chk, grip, notes, tried, touch=tuple(touch))
        finally:
            self._stop_now = was
        return GrabPlan(False, cands[0] if cands else None, None, None, grip0, notes, tried, touch=tuple(touch))

    def recheck(self, qpos, stance: Stance, option: GripOption, base_pose_then, moved, touch: Sequence[str] = (),
                grip: Optional[float] = None, ride: Sequence[str] = ()) -> Optional[Check]:
        """The planned grip checked again from where the base really is (the grab, after a base move that ended
        elsewhere): `moved` = the base's real move (dx, dy, dyaw) in the frame of `base_pose_then`, where the waypoints
        were written; qpos: the scene now (the base where it is). The same checks as the plan's (the IK at each
        waypoint, the reach's dry run, the straight lines; `ride` as plan_with's), no base move or lean. The new
        Check, or None (not from here). Nothing moves."""
        wps = [Waypoint(shift_point(w.pos, moved), shift_dir(w.approach, moved), w.cone_deg) for w in option.waypoints]
        opt = replace(option, waypoints=wps, finger=shift_dir(option.finger, moved))
        here = shifted_pose(base_pose_then, moved)
        cand = replace(stance, shift=(0.0, 0.0, 0.0))
        gw = float(grip if grip is not None else option.open_m or
                   max_opening(self.profile, self.profile.arms[stance.arm].end_effector))
        saved = {a: ik.held for a, ik in self.iks.items()}
        for ik in self.iks.values():
            ik.held = tuple(ik.held) + tuple(ride)
        try:
            chk = verify_in_scene(self.iks, qpos, cand, opt, here, touch=tuple(touch), grip_width=gw)
            if not chk.ok or self._reach_miss(qpos, cand, chk, opt, here, gw) is not None or \
                    self._lines(qpos, cand, chk, opt, here, touch, gw) is not None:
                return None
            return chk
        finally:
            for a, ik in self.iks.items():
                ik.held = saved[a]

    def _verify_one(self, cand, cands, options, qpos, touch, grip0, base_pose, venue, torso_now, arm_q, twin):
        """One shortlisted stance checked (_verify's loop body): (ok, stance, option index, check, grip opening,
        checks run, notes to add)."""
        tried = 1
        add: List[str] = []
        cand, cut = GrabPlanner._fit_stop(self, cand)  # (a base move the obstacle stop would cut short: checked where it ends)
        if cut:
            add.append(cut)
        oi = cand.option
        opt = options[oi]
        grip = opt.open_m or grip0  # the opening this grip's finger fit chose (verified as the grab runs it)
        # (a waypoint provably out of reach fails without the IK -- only when no base step or lean below reads the
        # failed check's miss: then the same checks pass and fail as with the IK's own miss)
        prune = self._prune_reach and not (REFINE_STEPS and self.allow_base) and \
            not (TORSO_REFITS and self.allow_torso and self.chooser.torso_joints)
        chk = verify_in_scene(self.iks, qpos, cand, opt, base_pose, touch=tuple(touch), grip_width=grip,
                              prune_reach=prune)
        t = twin(cand.option)
        if not chk.ok and t is not None and not any(c.option == t and c.arm == cand.arm for c in cands):
            c2 = replace(cand, option=t)
            g2 = options[t].open_m or grip0
            chk2 = verify_in_scene(self.iks, qpos, c2, options[t], base_pose, touch=tuple(touch), grip_width=g2,
                                   prune_reach=prune)
            tried += 1
            if chk2.ok:
                add.append(f"{opt.name}: " + "; ".join(chk.problems))
                cand, opt, chk, grip, oi = c2, options[t], chk2, g2, t
        # just out of reach (nothing in the way)? step the base by the shortfall and retry
        for _ in range(REFINE_STEPS if self.allow_base else 0):
            if chk.ok or chk.blocked or chk.miss is None or np.linalg.norm(chk.miss[:2]) > REFINE_MAX:
                break
            nudged = self._nudged(cand, chk.miss, base_pose, opt, torso_now, arm_q, venue, options)
            if nudged is None:
                break
            nudged, cut = GrabPlanner._fit_stop(self, nudged)  # (a step into the obstacle stop's margin: checked where it'd end)
            if cut:
                add.append(cut)
            cand = nudged
            tried += 1
            chk = verify_in_scene(self.iks, qpos, cand, opt, base_pose, touch=tuple(touch), grip_width=grip)
        # out of reach from this lean? solve arm + torso together at the waypoint that failed
        # and check the whole grab again with that lean (the reach maps only shortlist)
        # (after the base steps, when it can: a mobile robot steps first; a person at a table, or
        # in front of a shelf where stepping in doesn't help -- or the shortfall is height -- leans)
        for _ in range(TORSO_REFITS if self.allow_torso and self.chooser.torso_joints else 0):
            if chk.ok or chk.miss is None or float(np.linalg.norm(chk.miss)) > TORSO_REFIT_MAX:
                break
            c2 = self._leaned(cand, opt, chk, qpos, base_pose, touch, grip, arm_q)
            if c2 is None:
                break
            tried += 1
            chk2 = verify_in_scene(self.iks, qpos, c2, opt, base_pose, touch=tuple(touch), grip_width=grip)
            if not chk2.ok and len(chk2.q) <= len(chk.q) and chk2.miss is not None and \
                    float(np.linalg.norm(chk2.miss)) >= float(np.linalg.norm(chk.miss)):
                break  # no better: stop leaning further
            cand, chk = c2, chk2
        if chk.ok and (miss := self._reach_miss(qpos, cand, chk, opt, base_pose, grip)) is not None:
            chk = replace(chk, ok=False, problems=list(chk.problems) + [miss])
        if chk.ok and (bad := self._lines(qpos, cand, chk, opt, base_pose, touch, grip)) is not None:
            chk = replace(chk, ok=False, problems=list(chk.problems) + [bad])
        if chk.ok:
            return True, cand, oi, chk, grip, tried, add
        add.append(f"{opt.name}: " + "; ".join(chk.problems))
        return False, cand, oi, chk, grip, tried, add
