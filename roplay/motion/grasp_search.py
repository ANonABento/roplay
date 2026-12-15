"""Two-stage grasp search for a pick: many candidate grips filtered cheaply, the best few checked in full.

Why (robot day 12-08, 16:00): a can 69-79 cm out with the bin at 101 cm was refused ("Can't reach obj_8
cleanly (l:side25: waypoint 0: misses by 23.6 mm)") after ~3.5 min of rehearsal. The shape-only planner
(`stance.pick_options`) offers a few hand-made grip families -- side pinches at 0 / 25 / 50 deg tilt from
5 fixed turns off the shoulder bearing, top-down at 4 turns -- each one exact hand pose; the 12 cm can's
level side grips all held it at mid-height, where the gripper's camera sits in the table, so only the
tilted ones were left, and those slip out of a round can in the twin. Nothing in between was ever tried.

Stage 1 (`GraspSearch.propose`, numpy only, one core): sample grips around the item's fitted shape --
approach over a cone (tilt 0-60 deg, turn -80..+80 deg off the shoulder bearing, top-down at 12 turns),
the 180-deg hand roll, grasp height on the item, depth into the hand, which arm, optionally a small waist
turn -- and keep those that

- the open gripper fits at (its points against a distance field of the scene: the table, bin, other
  items, the eyes' obstacles; the item itself by its own shape),
- batched, warm-started IK reaches exactly (the same 3 mm / 2 deg the arm IK asks, inside the profile's
  safe ranges and |a|+|b| rules) at the pre-grasp, the grasp and the lift,
- whose arm links keep the 20 mm gap there (same field) and stay out of unseen space (the gate's rule),
- from which a drop over the bin is reachable with the item as held (the carry's end),

and rank them by reach margin, clearance, natural motion (`ik.shape_change` from the arm now), a level
grip on round items, and the grip prior from data (the robot's outcomes, the item memory). The best
TOP_K are then fitted to the fingers (`GrabPlanner.fit_fingers`), re-solved, and given the existing
exact checks (ghost gripper sweep, `ArmIK.min_gap`, the unseen-space rule) before stage 2.

Stage 2 (`GraspSearch.plan`): the planner's own `_verify` on those, in order, first pass wins (the arm IK
with collisions seeded from stage 1, the dry-run reach, the straight lines), then the existing MuJoCo
rehearsal with unchanged physics and gates (`roplay.sim.rehearse`). Nothing here loosens a gate: stage 1
only chooses which grips the full checks see, and in what order.

When nothing reaches (the item or the bin), `propose` says how far: `MoveCloser`, from re-solving the best
candidates with the item (bin) brought toward the robot in steps -- instead of minutes of rehearsal.

Switch: $ROPLAY_GRASP_SEARCH (default on; 0: the hand-made families as before). Waist turn as a
candidate dimension: on by default since 12-10 (the user: "waist turn enabled sure"); $ROPLAY_GRASP_LEAN=0 turns it
off (docs/research/grasp_search_1208.md). It only acts where the torso is free (`allow_torso`): the robot holds its torso
until the torso test (docs/robot_day_runbook.md, step 6) clears it, so on the robot nothing changes before that.
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import math
import os
import re
import time
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import mujoco
import numpy as np

from roplay.motion.shared import RULE_MARGIN_RAD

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


def enabled() -> bool:
    return os.environ.get("ROPLAY_GRASP_SEARCH", "1") != "0"


# a caller's own setting of the waist-turn candidates for the planning it does inside `waist_turns` (None: none)
_WAIST_TURNS: contextvars.ContextVar = contextvars.ContextVar("roplay_grasp_waist_turns", default=None)


def lean_enabled() -> bool:
    """Does stage 1 also offer grips with a small waist turn (LEAN_YAWS)? Yes unless $ROPLAY_GRASP_LEAN=0 (default on
    since 12-10), or the caller said otherwise for its own planning (`waist_turns`)."""
    own = _WAIST_TURNS.get()
    return os.environ.get("ROPLAY_GRASP_LEAN", "1") != "0" if own is None else bool(own)


@contextlib.contextmanager
def waist_turns(on: Optional[bool]):
    """Inside the block the search offers (True) or withholds (False) its waist-turn candidates whatever the
    environment says; None: as the environment says. For a caller whose setting is data, not an environment
    variable (a factory planner skill's `waist` param); a planner the block forks keeps it. The planner still needs
    the torso free (`allow_torso`) to use a turn."""
    token = _WAIST_TURNS.set(on)
    try:
        yield
    finally:
        _WAIST_TURNS.reset(token)


def attach(gp) -> Optional["GraspSearch"]:
    """The planner's grasp search (GrabPlanner.search), or None when it's switched off."""
    return GraspSearch(gp) if enabled() else None


# =========================================================================================================
# Batched kinematics of one arm (and the torso under it) from the MuJoCo model
# =========================================================================================================
def _quat_mat(q) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def _rot_axis(axis: np.ndarray, ang: np.ndarray) -> np.ndarray:
    """(N, 3, 3) rotations about a fixed unit axis by angles (N,)."""
    k = np.asarray(axis, float)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    s, c = np.sin(ang)[:, None, None], np.cos(ang)[:, None, None]
    return np.eye(3)[None] + s * K[None] + (1 - c) * (K @ K)[None]


def _rotvec(R: np.ndarray) -> np.ndarray:
    """(N, 3) rotation vectors of (N, 3, 3) rotations."""
    tr = np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1.0, 1.0)
    ang = np.arccos(tr)
    v = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1)
    s = np.sin(ang)
    small = s < 1e-6
    k = np.where(small, 0.5, ang / np.where(small, 1.0, 2 * s))
    out = v * k[:, None]
    near_pi = small & (ang > 1.0)
    if near_pi.any():  # (rare after a warm start) axis from the diagonal
        Rn = R[near_pi]
        ax = np.sqrt(np.clip((np.diagonal(Rn, axis1=1, axis2=2) + 1) / 2, 0, 1))
        ax[:, 1] *= np.where(Rn[:, 0, 1] + Rn[:, 1, 0] >= 0, 1, -1)
        ax[:, 2] *= np.where(Rn[:, 0, 2] + Rn[:, 2, 0] >= 0, 1, -1)
        out[near_pi] = ax * math.pi
    return out


class _Sink(list):
    """A list that keeps nothing (frames(stack=False): only the last body is wanted)."""

    def append(self, x) -> None:
        pass


class ArmChain:
    """One arm's kinematic chain from base_link to its TCP site, torso joints included, in numpy, batched.

    fk(Q) -> TCP positions / rotations (base_link frame); bodies(Q) -> every chain body's frame (for the
    surface points); jac. Q: (N, len(names)) with names = torso joints + arm joints."""

    def __init__(self, model: mujoco.MjModel, profile, arm: str, qpos: np.ndarray):
        m = model
        self.m, self.profile, self.arm = m, profile, arm
        spec = profile.arms[arm]
        self.arm_joints = list(spec.joints)
        self.torso_joints = list(profile.groups.get("body", []))
        self.names = self.torso_joints + self.arm_joints
        site = m.site(f"{spec.end_effector}_tcp").id
        base = m.body(profile.base_frame).id
        b = int(m.site_bodyid[site])
        chain = []
        while b != base and b > 0:
            chain.append(b)
            b = int(m.body_parentid[b])
        if b != base:
            raise ValueError(f"the {arm} TCP isn't under {profile.base_frame}")
        self.bodies = list(reversed(chain))
        idx = {n: i for i, n in enumerate(self.names)}
        self.steps = []  # per body: (pos, rot, [(joint index in names, axis, anchor)])
        for bb in self.bodies:
            js = []
            for j in range(m.njnt):
                if m.jnt_bodyid[j] != bb:
                    continue
                if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE or m.joint(j).name not in idx:
                    raise ValueError(f"unexpected joint {m.joint(j).name} on the {arm} chain")
                js.append((idx[m.joint(j).name], m.jnt_axis[j].copy(), m.jnt_pos[j].copy()))
            self.steps.append((m.body_pos[bb].copy(), _quat_mat(m.body_quat[bb]), js))
        self.site_pos = m.site_pos[site].copy()
        self.site_rot = _quat_mat(m.site_quat[site])
        self.lo = np.array([profile.safe_range(j)[0] for j in self.arm_joints]) + RULE_MARGIN_RAD
        self.hi = np.array([profile.safe_range(j)[1] for j in self.arm_joints]) - RULE_MARGIN_RAD
        self.rules = [([self.arm_joints.index(j) for j in r.joints], float(r.max))
                      for r in profile.safety_rules.sum_abs_max if all(j in self.arm_joints for j in r.joints)]
        adr = {n: int(m.jnt_qposadr[m.joint(n).id]) for n in self.names}
        self.q_now = np.array([qpos[adr[n]] for n in self.names], float)
        self.nt = len(self.torso_joints)
        # an upper bound on how far the TCP gets from the first arm joint's anchor: every offset after it, summed
        k = self._split()
        self.reach_max = float(sum(np.linalg.norm(pos) + sum(np.linalg.norm(anc) for _, _, anc in js) * 2
                                   for pos, _, js in self.steps[k + 1:]) + np.linalg.norm(self.site_pos)) + 0.01

    def shoulder(self, torso) -> np.ndarray:
        """The first arm joint's anchor (base_link) for a torso pose."""
        k = self._split()
        R0, p0, _, _, _ = self._root(torso)
        pos, rot, js = self.steps[k]
        return p0 + R0 @ pos + (R0 @ rot) @ js[0][2]

    def _walk(self, steps, R, p, Q, Rs, ps, axes):
        for pos, rot, js in steps:
            p = p + R @ pos
            R = R @ rot
            for ji, ax, anc in js:
                a_w = R @ ax
                axes[ji] = (a_w, p + R @ anc)
                if np.any(anc):
                    p = p + R @ anc
                if ax[0] == 0.0 and ax[1] == 0.0 and ax[2] == 1.0:  # (every arm joint: about its own z, the cheap way)
                    c, s = np.cos(Q[:, ji])[:, None], np.sin(Q[:, ji])[:, None]
                    x, y = R[:, :, 0], R[:, :, 1]
                    Rn = np.empty((len(R), 3, 3))  # (the very numbers np.stack gave, without its copies)
                    Rn[:, :, 0] = x * c + y * s
                    Rn[:, :, 1] = y * c - x * s
                    Rn[:, :, 2] = R[:, :, 2]
                    R = Rn
                else:
                    R = R @ _rot_axis(ax, Q[:, ji])
                if np.any(anc):
                    p = p - R @ anc
            Rs.append(R)
            ps.append(p)
        return R, p

    def _root(self, torso: np.ndarray):
        """The frames up to the arm's first joint for one torso pose (memoised: few torso poses per search)."""
        key = np.round(np.asarray(torso, float), 9).tobytes()
        memo = self.__dict__.setdefault("_roots", {})
        got = memo.get(key)
        if got is None:
            Q = np.concatenate([np.asarray(torso, float), np.zeros(len(self.arm_joints))])[None]
            Rs, ps, axes = [], [], {}
            k = self._split()
            R, p = self._walk(self.steps[:k], np.eye(3)[None], np.zeros((1, 3)), Q, Rs, ps, axes)
            got = memo[key] = (R[0], p[0], [r[0] for r in Rs], [x[0] for x in ps],
                               {j: (a[0], o[0]) for j, (a, o) in axes.items()})
            if len(memo) > 64:
                memo.clear()
        return got

    def _split(self) -> int:
        """Index of the first chain step that carries an arm joint."""
        k = getattr(self, "_k", None)
        if k is None:
            k = next(i for i, (_, _, js) in enumerate(self.steps) if any(ji >= self.nt for ji, _, _ in js))
            self._k = k
        return k

    def frames(self, Q: np.ndarray, stack: bool = True):
        """Every chain body's (R (N, nb, 3, 3), p (N, nb, 3)) and every joint's (axis, anchor) in base_link."""
        N = len(Q)
        k = self._split()
        T = Q[:, :self.nt]
        if N == 0 or np.all(T == T[0]):  # one torso pose (no lean): its root broadcast
            r = self._root(T[0] if N else self.q_now[:self.nt])
            R0, p0 = np.broadcast_to(r[0], (N, 3, 3)), np.broadcast_to(r[1], (N, 3))
            Rs = [np.broadcast_to(x, (N, 3, 3)) for x in r[2]] if stack else []
            ps = [np.broadcast_to(x, (N, 3)) for x in r[3]] if stack else []
            axes = {}
        else:
            uniq, inv = np.unique(np.round(T, 9), axis=0, return_inverse=True)
            inv = np.asarray(inv).reshape(-1)
            roots = [self._root(t) for t in uniq]
            R0 = np.stack([r[0] for r in roots])[inv]
            p0 = np.stack([r[1] for r in roots])[inv]
            Rs = [np.stack([r[2][i] for r in roots])[inv] for i in range(k)] if stack else []
            ps = [np.stack([r[3][i] for r in roots])[inv] for i in range(k)] if stack else []
            axes = {}
        if not stack:
            Rs, ps = _Sink(), _Sink()
        R, p = self._walk(self.steps[k:], R0, p0, Q, Rs, ps, axes)
        if not stack:
            return R, p, axes
        del N
        return np.stack(Rs, 1), np.stack(ps, 1), axes

    def fk(self, Q: np.ndarray):
        R, p, axes = self.frames(Q, stack=False)
        return p + R @ self.site_pos, R @ self.site_rot, axes

    def full(self, Qarm: np.ndarray, torso: np.ndarray) -> np.ndarray:
        """(N, names) from arm joints (N, 7) and torso joints ((nt,) or (N, nt))."""
        T = np.broadcast_to(np.asarray(torso, float), (len(Qarm), self.nt))
        return np.concatenate([T, Qarm], 1)

    def project(self, Qa: np.ndarray) -> np.ndarray:
        Qa = np.clip(Qa, self.lo, self.hi)
        for ids, mx in self.rules:
            s = np.abs(Qa[:, ids]).sum(1)
            over = s > mx - RULE_MARGIN_RAD
            if over.any():
                Qa[np.ix_(over, ids)] *= ((mx - RULE_MARGIN_RAD) / s[over])[:, None]
        return Qa

    @staticmethod
    def _dls(J: np.ndarray, e: np.ndarray, toward: np.ndarray) -> np.ndarray:
        """Damped least-squares step for error e, plus a null-space pull `toward` (the preferred shape)."""
        n = J.shape[2]
        JJt = J @ np.transpose(J, (0, 2, 1)) + IK_DAMP ** 2 * np.eye(J.shape[1])[None]
        X = np.linalg.solve(JJt, np.concatenate([e[:, :, None], J], 2))
        dq = np.einsum("nji,nj->ni", J, X[:, :, 0])
        Jp = np.einsum("nji,njk->nik", J, X[:, :, 1:])  # J^T (J J^T)^-1 J
        return dq + np.einsum("nik,nk->ni", np.eye(n)[None] - Jp, toward)

    def _elbow_pull(self, A: np.ndarray, O: np.ndarray) -> np.ndarray:
        """The arm IK's natural-elbow wish as a joint velocity (ik.ArmIK._tasks: the elbow -- the middle joint's body
        -- pulled ELBOW_DROP below the shoulder and ELBOW_OUT out to its side, sideways and down only), for the null
        space: stage 1's arm shapes are then the ones the planner's IK settles on (its unseen-space and clearance
        checks see the same elbow). A, O: (n, 3, 7) joint axes and anchors, base_link."""
        from roplay.motion.ik import ELBOW_DROP, ELBOW_OUT

        e_i = 3  # the middle of 7: ArmIK's elbow body (the one joint 4 turns)
        pe_, sh = O[:, :, e_i], O[:, :, 0]
        out = np.where(np.abs(sh[:, 1]) > 1e-3, np.copysign(ELBOW_OUT, sh[:, 1]), 0.0)
        err = np.stack([np.zeros(len(sh)), sh[:, 1] + out - pe_[:, 1], sh[:, 2] - ELBOW_DROP - pe_[:, 2]], 1)
        Je = np.zeros((len(sh), 3, 7))
        D = pe_[:, :, None] - O[:, :, :e_i]
        a = A[:, :, :e_i]
        Je[:, 1, :e_i] = a[:, 2] * D[:, 0] - a[:, 0] * D[:, 2]
        Je[:, 2, :e_i] = a[:, 0] * D[:, 1] - a[:, 1] * D[:, 0]
        X = np.linalg.solve(Je @ np.transpose(Je, (0, 2, 1)) + IK_DAMP ** 2 * np.eye(3)[None], err[:, :, None])
        return np.einsum("nji,nj->ni", Je, X[:, :, 0])

    row_memo: Optional[Dict] = None  # rows solved before (roplay.sim.rehearse: one per look, the tries share it)

    def ik(self, P: np.ndarray, R: np.ndarray, Qa0: np.ndarray, torso: np.ndarray, iters: int = IK_ITERS,
           q_pref: Optional[np.ndarray] = None, elbow: bool = True):
        """Batched damped-least-squares IK for TCP targets (base_link frame), arm joints only. Returns
        (Qa (N, 7), position error (N,), rotation error (N,)).

        Each row is its own solve (its own live mask, stall check and step; every product is per row), so with one
        torso pose for the whole batch a row's answer is a function of the row alone: rows `row_memo` has seen (the
        same target, start, torso, preferred shape, iterations, on this chain) are its very answers, the rest are
        solved as one batch. A batch over several torso poses (a lean) is solved whole as ever: which rows are still
        live there decides whether the chain's root is broadcast or rounded per pose."""
        memo = self.row_memo
        N = len(Qa0)
        if memo is None or not N or not row_memo_on() or (np.ndim(torso) == 2 and not np.all(torso == torso[0])):
            return self._ik(P, R, Qa0, torso, iters, q_pref, elbow)
        T = np.asarray(torso[0] if np.ndim(torso) == 2 else torso, float)
        pref = np.zeros((N, 0)) if q_pref is None else np.broadcast_to(np.asarray(q_pref, float), (N, len(self.arm_joints)))
        rows = np.ascontiguousarray(np.concatenate([np.asarray(P, float).reshape(N, -1), np.asarray(R, float).reshape(N, -1),
                                                    np.asarray(Qa0, float).reshape(N, -1), pref], 1))
        head = self._row_ident() + repr((int(iters), q_pref is None, bool(elbow))).encode() + T.tobytes()
        keys = [head + rows[i].tobytes() for i in range(N)]
        got = [memo.get(k) for k in keys]
        miss = [i for i, g in enumerate(got) if g is None]
        Q = np.empty((N, len(self.arm_joints)))
        pe, re = np.empty(N), np.empty(N)
        for i, g in enumerate(got):
            if g is not None:
                Q[i], pe[i], re[i] = g
        if miss:
            mi = np.array(miss, int)
            Qm, pem, rem = self._ik(P[mi], R[mi], Qa0[mi], torso[mi] if np.ndim(torso) == 2 else torso, iters,
                                    None if q_pref is None else pref[mi], elbow)
            Q[mi], pe[mi], re[mi] = Qm, pem, rem
            if len(memo) + len(miss) > ROW_MEMO:
                memo.clear()
            for j, i in enumerate(miss):
                memo[keys[i]] = (Qm[j].copy(), float(pem[j]), float(rem[j]))
        return Q, pe, re

    def _row_ident(self) -> bytes:
        """The chain's make-up (its kinematics, safe ranges and wrist rules): a row memo's key starts with it."""
        got = self.__dict__.get("_ident")
        if got is None:
            parts = [repr((self.arm, self.names, self.nt, self.rules)).encode(), self.site_pos.tobytes(),
                     self.site_rot.tobytes(), self.lo.tobytes(), self.hi.tobytes()]
            for pos, rot, js in self.steps:
                parts += [pos.tobytes(), rot.tobytes()] + [repr(ji).encode() + ax.tobytes() + anc.tobytes()
                                                           for ji, ax, anc in js]
            got = self._ident = hashlib.sha1(b"|".join(parts)).digest()
        return got

    def _ik(self, P: np.ndarray, R: np.ndarray, Qa0: np.ndarray, torso: np.ndarray, iters: int = IK_ITERS,
            q_pref: Optional[np.ndarray] = None, elbow: bool = True):
        """ik's batch solve (no memo)."""
        from roplay.motion.ik import POS_TOL, ROT_TOL

        Qa = self.project(np.array(Qa0, float))
        N = len(Qa)
        nt = self.nt
        pref = Qa.copy() if q_pref is None else np.broadcast_to(q_pref, Qa.shape)
        live = np.ones(N, bool)
        pe = re = None
        last = np.full(N, np.inf)  # each row's error STALL_EVERY iterations ago
        for it in range(iters):
            idx = np.flatnonzero(live)
            if not len(idx):
                break
            Q = self.full(Qa[idx], torso[idx] if np.ndim(torso) == 2 else torso)
            IK_WORK[0] += len(idx)
            IK_WORK[1] += 1
            p, Rt, axes = self.fk(Q)
            ep = P[idx] - p
            er = _rotvec(R[idx] @ np.transpose(Rt, (0, 2, 1)))
            pn, rn = np.linalg.norm(ep, axis=1), np.linalg.norm(er, axis=1)
            done = (pn < POS_TOL * 0.3) & (rn < ROT_TOL * 0.3)
            if it and it % STALL_EVERY == 0:  # settled on a miss (a joint limit, out of reach): stop that row
                e = pn + rn * ROT_W
                stuck = (e > STALL_FAR * POS_TOL) & (e > STALL_GAIN * last[idx])
                last[idx] = e
                if stuck.any():
                    live[idx[stuck]] = False
                    keep_ = ~stuck
                    idx, p, Rt, ep, er, done = idx[keep_], p[keep_], Rt[keep_], ep[keep_], er[keep_], done[keep_]
                    axes = {k: (a[keep_], o[keep_]) for k, (a, o) in axes.items()}
                    if not len(idx):
                        break
            A = np.stack([axes[nt + k][0] for k in range(7)], 2)  # (n, 3, 7) joint axes
            D = p[:, :, None] - np.stack([axes[nt + k][1] for k in range(7)], 2)  # anchor -> TCP
            J = np.empty((len(idx), 6, 7))
            J[:, 0] = A[:, 1] * D[:, 2] - A[:, 2] * D[:, 1]
            J[:, 1] = A[:, 2] * D[:, 0] - A[:, 0] * D[:, 2]
            J[:, 2] = A[:, 0] * D[:, 1] - A[:, 1] * D[:, 0]
            J[:, 3:] = A * ROT_W
            e = np.concatenate([ep, er * ROT_W], 1)
            qi = Qa[idx]
            null = NULL_GAIN * (pref[idx] - qi)
            if ELBOW_GAIN and elbow:
                O = np.stack([axes[nt + k][1] for k in range(7)], 2)
                null = null + ELBOW_GAIN * self._elbow_pull(A, O)
            dq = self._dls(J, e, null)
            # active set: a joint at its safe limit that the step pushes further is held there, the rest solve again
            # (the answer often has a wrist joint on its limit: plain clamping stalls the solve short of it)
            lock = ((qi <= self.lo + 1e-6) & (dq < 0)) | ((qi >= self.hi - 1e-6) & (dq > 0))
            rows = np.flatnonzero(lock.any(1))
            if len(rows):
                Jl = J[rows] * (~lock[rows])[:, None, :]
                dq[rows] = self._dls(Jl, e[rows], null[rows] * (~lock[rows])) * (~lock[rows])
            big = np.abs(dq).max(1)
            dq *= np.minimum(1.0, STEP_MAX / np.maximum(big, 1e-12))[:, None]
            dq[done] = 0.0
            Qa[idx] = self.project(Qa[idx] + dq)
            live[idx[done | (big < 1e-7)]] = False
        Q = self.full(Qa, torso)
        p, Rt, _ = self.fk(Q)
        pe = np.linalg.norm(P - p, axis=1)
        re = np.linalg.norm(_rotvec(R @ np.transpose(Rt, (0, 2, 1))), axis=1)
        return Qa, pe, re


# =========================================================================================================
# The scene as a distance field (stage 1's clearance proxy)
# =========================================================================================================
class WorldField:
    """Distance (m) from any point to the scene's things (everything but the robot, the floor and the item
    being picked), from a FIELD_RES grid's distance transform: cheap for thousands of points at once. It
    reads up to ~FIELD_RES short or long; stage 1 allows that (FIELD_SLACK), the exact checks don't."""

    def __init__(self, m: mujoco.MjModel, d: mujoco.MjData, skip: Sequence[str], lo, hi, res: float = FIELD_RES):
        from scipy import ndimage

        robot = ("arm_", "gripper_", "body_", "head_", "base_link", "chassis")
        self.lo, self.res = np.asarray(lo, float), res
        n = np.maximum(1, np.ceil((np.asarray(hi, float) - self.lo) / res).astype(int))
        occ = np.zeros(n, bool)
        ax = [self.lo[i] + (np.arange(n[i]) + 0.5) * res for i in range(3)]
        for g in range(m.ngeom):
            if not (m.geom_contype[g] or m.geom_conaffinity[g]) or m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
                continue
            name = m.body(m.geom_bodyid[g]).name
            if name.startswith(robot) or any(name.startswith(s) for s in skip):
                continue
            c, Rg, t = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), int(m.geom_type[g])
            size = m.geom_size[g]
            if t == mujoco.mjtGeom.mjGEOM_BOX:
                half = size.copy()
            elif t in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
                half = np.array([size[0], size[0], size[1] + (size[0] if t == mujoco.mjtGeom.mjGEOM_CAPSULE else 0)])
            elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
                half = np.full(3, size[0])
            elif t == mujoco.mjtGeom.mjGEOM_MESH:
                half = None  # its bounding box in its own frame (aabb), else the bounding sphere
                aabb = m.geom_aabb[g] if hasattr(m, "geom_aabb") else None
                if aabb is not None:
                    c = c + Rg @ aabb[:3]
                    half = aabb[3:].copy()
                else:
                    half = np.full(3, m.geom_rbound[g])
            else:
                half = np.full(3, m.geom_rbound[g])
            ext = np.abs(Rg) @ half + res
            i0 = np.clip(np.floor((c - ext - self.lo) / res).astype(int), 0, n)
            i1 = np.clip(np.ceil((c + ext - self.lo) / res).astype(int), 0, n)
            if np.any(i1 <= i0):
                continue
            X, Y, Z = np.meshgrid(ax[0][i0[0]:i1[0]], ax[1][i0[1]:i1[1]], ax[2][i0[2]:i1[2]], indexing="ij")
            L = (np.stack([X, Y, Z], -1) - c) @ Rg  # in the geom's frame
            # a cell is occupied when its centre is inside; a thin part (a bin wall) at least one cell thick
            thin = res / 2 + 1e-9
            if t in (mujoco.mjtGeom.mjGEOM_CYLINDER,):
                inside = (np.hypot(L[..., 0], L[..., 1]) <= max(size[0], thin)) & (np.abs(L[..., 2]) <= max(size[1], thin))
            else:
                inside = np.all(np.abs(L) <= np.maximum(half, thin), -1)
            occ[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]] |= inside
        self.dist = (ndimage.distance_transform_edt(~occ) * res - res / 2).astype(np.float32) if occ.any() \
            else np.full(n, np.inf, np.float32)
        self.shape = n

    def __call__(self, P: np.ndarray) -> np.ndarray:
        ijk = np.floor((np.asarray(P, float) - self.lo) / self.res).astype(int)
        ok = ((ijk >= 0) & (ijk < self.shape)).all(-1)
        out = np.full(ijk.shape[:-1], np.inf, np.float32)
        out[ok] = self.dist[tuple(ijk[ok].T)]
        return out


def _item_sdf(P: np.ndarray, centre, extents, yaw: Optional[float]) -> np.ndarray:
    """Signed distance (m) from points (..., 3) to the item's box (yaw) or upright cylinder (yaw None)."""
    L = np.asarray(P, float) - np.asarray(centre, float)
    hz = extents[2] / 2
    if yaw is None:
        r = min(extents[0], extents[1]) / 2
        dr = np.hypot(L[..., 0], L[..., 1]) - r
        dz = np.abs(L[..., 2]) - hz
        out = np.hypot(np.maximum(dr, 0), np.maximum(dz, 0))
        return np.where((dr < 0) & (dz < 0), np.maximum(dr, dz), out)
    c, s = math.cos(yaw), math.sin(yaw)
    u = c * L[..., 0] + s * L[..., 1]
    v = -s * L[..., 0] + c * L[..., 1]
    q = np.stack([np.abs(u) - extents[0] / 2, np.abs(v) - extents[1] / 2, np.abs(L[..., 2]) - hz], -1)
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)


_FIELDS: Dict[bytes, WorldField] = {}


def _field_for(m, d, item: str, lo, hi) -> WorldField:
    """The scene's field, made once per scene geometry (a rehearsal's tries rebuild the twin; the scene is the same)."""
    import hashlib

    h = hashlib.sha1()
    for a in (m.geom_type, m.geom_size, d.geom_xpos.round(4), d.geom_xmat.round(4), np.asarray(lo), np.asarray(hi)):
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(item.encode())
    key = h.digest()
    f = _FIELDS.get(key)
    if f is None:
        if len(_FIELDS) > 8:
            _FIELDS.clear()
        f = _FIELDS[key] = WorldField(m, d, (item,), lo, hi)
    return f


# =========================================================================================================
# Candidates
# =========================================================================================================
@dataclass
class Candidates:
    """Sampled grips, as arrays (base_link frame). Waypoints: pre-grasp, grasp, lift."""

    names: List[str]
    arm: np.ndarray  # index into `arms`
    R: np.ndarray  # (N, 3, 3) gripper rotation: x = y cross z, y = finger opening, z = approach
    grasp: np.ndarray  # (N, 3)
    tilt: np.ndarray  # deg below level (90 = top-down)
    top: np.ndarray  # bool
    height: np.ndarray  # m the grasp point sits above the item's middle
    lean: np.ndarray  # index into the lean options
    arms: List[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.names)

    def take(self, idx) -> "Candidates":
        idx = np.asarray(idx, int)
        return Candidates([self.names[i] for i in idx], self.arm[idx], self.R[idx], self.grasp[idx], self.tilt[idx],
                          self.top[idx], self.height[idx], self.lean[idx], self.arms)


def _frame(a: np.ndarray, f: np.ndarray) -> np.ndarray:
    z = a / np.linalg.norm(a)
    y = f - np.dot(f, z) * z
    y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], axis=1)


def sample(center_base, height: float, width: float, item_yaw: Optional[float], arms: Sequence[str],
           shoulders: Mapping[str, np.ndarray], footprint: Optional[Sequence[float]] = None,
           leans: Sequence[Mapping[str, float]] = ({},), lean_tags: Sequence[str] = ("",)) -> Candidates:
    """Grips around an upright item (round: item_yaw None; else a box turned item_yaw, footprint its x / y
    size). Names follow the planner's (`side{tilt}@{turn}^{mm}~`, `top...`) so the grip prior's families and
    the grip log read them; a waist-turned candidate carries its lean tag."""
    from roplay.motion.stance import SHORT_ITEM, SIDE_FROM_TOP

    c = np.asarray(center_base, float)
    up = np.array([0.0, 0.0, 1.0])
    b = c[:2] - np.asarray(MOUNT_BASE)
    bearing = math.atan2(b[1], b[0])
    hmax = max(0.0, height / 2 - SIDE_TOP_MIN)
    heights = sorted({round(float(v), 3) for v in np.linspace(0.0, hmax, HEIGHT_LEVELS)}) if height > 0 else [0.0]
    if 0 < height < SHORT_ITEM:  # (the old planner's raised grips on a short item, exactly)
        raised = [height / 2 - d for d in SIDE_FROM_TOP if height / 2 - d > 0.003]
        heights = sorted([v for v in heights if all(abs(v - u) > 0.0015 for u in raised)] + raised)
    names, arm_i, Rs, gs, tilts, tops, hs, li = [], [], [], [], [], [], [], []

    def add(name, ai, a, f, g, tilt, top, h, k):
        names.append(name)
        arm_i.append(ai)
        Rs.append(_frame(a, f))
        gs.append(g)
        tilts.append(tilt)
        tops.append(top)
        hs.append(h)
        li.append(k)

    for ai, arm in enumerate(arms):
        heads: List[Tuple[float, str, float]] = []  # (heading, tag, back from the centre)
        if item_yaw is None:
            heads = [(bearing + math.radians(t), f"@{t:+.0f}" if t else "", 0.0) for t in SIDE_TURNS_DEG]
        else:
            sh = np.asarray(shoulders.get(arm, MOUNT_BASE), float)[:2]
            fb = c[:2] - sh
            fbear = math.atan2(fb[1], fb[0])
            for k in range(4):
                h = item_yaw + k * math.pi / 2
                if abs((h - fbear + math.pi) % (2 * math.pi) - math.pi) < math.radians(BOX_FACE_MAX_DEG):
                    half = footprint[k % 2] / 2 if footprint is not None else 0.0
                    heads.append((h, f"@f{k}", max(0.0, half - 0.03)))
        for k, tag in enumerate(lean_tags):
            for h, htag, back in heads:
                hv = np.array([math.cos(h), math.sin(h), 0.0])
                for tilt in SIDE_TILTS_DEG:
                    if tilt > _side_tilt_max():
                        continue
                    r = math.radians(tilt)
                    a = np.array([hv[0] * math.cos(r), hv[1] * math.cos(r), -math.sin(r)])
                    f = np.cross(up, a)
                    f /= np.linalg.norm(f)
                    for deep in SIDE_DEPTHS:
                        if deep and tilt > DEEP_MAX_TILT:
                            continue
                        for dz in heights:
                            g = c - back * hv + deep * hv + dz * up
                            base = f"side{tilt:.0f}{htag}" + (f"^{dz * 1e3:.0f}" if dz else "") + \
                                   (f"d{deep * 1e3:.0f}" if deep else "") + tag
                            for sign, roll in ((1.0, ""), (-1.0, "~")):
                                add(base + roll, ai, a, sign * f, g, tilt, False, dz, k)
            if item_yaw is not None:  # a box: fingers across one pair of faces or the other (the old names)
                yaws = [(item_yaw + j * math.pi / 2, "ab"[j % 2] + ("~" if j >= 2 else "")) for j in range(4)]
            else:  # round: any turn; the old planner's four (and their rolls) keep their names
                yaws = [(bearing + math.radians(t), _TOP_OLD.get(t, f"@{t:.0f}")) for t in TOP_TURNS_DEG]
            if height > 0:
                for yw, ytag in yaws:
                    f = np.array([math.cos(yw), math.sin(yw), 0.0])
                    roll = "~" if ytag.endswith("~") else ""
                    for depth in TOP_DEPTHS:
                        g = c + np.array([0.0, 0.0, max(0.0, height / 2 - depth)])
                        add(f"top{ytag.rstrip('~')}" + (f"v{depth * 1e3:.0f}" if depth != TOP_DEPTHS[0] else "") + tag
                            + roll, ai, np.array([0.0, 0.0, -1.0]), f, g, 90.0, True, max(0.0, height / 2 - depth), k)
    return Candidates(names, np.array(arm_i, int), np.array(Rs), np.array(gs), np.array(tilts, float),
                      np.array(tops, bool), np.array(hs, float), np.array(li, int), list(arms))


_PARSE = re.compile(r"^(?:[a-z]:)?(side|top)(\d*)")


def _family(name: str) -> Tuple[str, float, float]:
    """(side / top, tilt deg, grasp height mm) of a grip name, for avoiding a failed grip's neighbours."""
    n = re.sub(r"^[a-z]:", "", name or "").rstrip("~")
    m = _PARSE.match(n)
    if not m:
        return ("", 0.0, 0.0)
    h = re.search(r"\^(\d+)", n)
    return (m.group(1), 90.0 if m.group(1) == "top" else float(m.group(2) or 0), float(h.group(1)) if h else 0.0)


def near_failed(names: Sequence[str], avoid: Sequence[str]) -> np.ndarray:
    """True for grips next to one that already failed (the same family, tilt within 7 deg and height within
    12 mm): a twin slip / a refused reach usually repeats there. Exact names in `avoid` included."""
    out = np.zeros(len(names), bool)
    if not avoid:
        return out
    from roplay.motion.grip_log import grip_key

    keys = {grip_key(a) for a in avoid}
    fams = [_family(a) for a in avoid]
    for i, n in enumerate(names):
        if grip_key(n) in keys:
            out[i] = True
            continue
        k, t, h = _family(n)
        out[i] = any(k == k2 and abs(t - t2) < 7.0 and abs(h - h2) < 12.0 for k2, t2, h2 in fams if k2)
    return out


ONLY_HEIGHT_TOL = 0.006  # m: a real run's grip may sit this far from the rehearsed one's height on the item


@dataclass
class RehearsedGrip:
    """The grip a rehearsal passed with, as geometry (base_link frame, relative to the item's centre): its three
    waypoints as fitted (pre-grasp, grasp, lift), approach and finger axes, and the finger fit's numbers. A real run
    asks for this instead of the grip's name (`only`): re-planning by name re-derives the grip from the real run's
    look, where a box's faces and top letters follow the eyes' yaw reading, so the "same" name could be another hand
    rotation (optimistic demo_table 4, 12-08: 'r:topb' rehearsed, re-planned 53 mm off the pre-grasp)."""

    name: str
    arm: str
    rel: List[List[float]]
    approach: List[float]
    finger: List[float]
    width: Optional[float] = None
    open_m: Optional[float] = None
    stall_m: Optional[float] = None
    back_m: float = 0.0
    side_m: Optional[float] = None
    width_std: Optional[float] = None
    # the arm joints the rehearsal's plan reached the pre-grasp with (its stance's seed): the real run solves from these,
    # so it lands on the rehearsed arm shape (robot 12-14: the ball's rehearsed grip, solved again from the parked arm,
    # came out another elbow 22 mm from something and the real run refused it, 3 tries in a row)
    seed: Optional[Dict[str, float]] = None

    def __str__(self) -> str:  # (said and logged as the grip's name)
        return self.name

    @classmethod
    def of(cls, opt, centre_base, seed: Optional[Mapping[str, float]] = None) -> Optional["RehearsedGrip"]:
        """From a planned GripOption (base_link waypoints) and the item's centre (base_link); None without axes."""
        a = opt.waypoints[1].approach if len(opt.waypoints) > 1 else None
        if a is None or opt.finger is None or opt.arm is None or len(opt.waypoints) != 3:
            return None
        c = np.asarray(centre_base, float)
        r6 = lambda v: [round(float(x), 6) for x in v]  # noqa: E731
        return cls(name=opt.name, arm=opt.arm, rel=[r6(np.asarray(w.pos, float) - c) for w in opt.waypoints],
                   approach=r6(a), finger=r6(opt.finger), width=opt.width, open_m=opt.open_m, stall_m=opt.stall_m,
                   back_m=float(opt.back_m or 0.0), side_m=opt.side_m, width_std=opt.width_std,
                   seed=None if not seed else {j: round(float(v), 6) for j, v in seed.items()})

    @classmethod
    def from_dict(cls, d: Mapping) -> Optional["RehearsedGrip"]:
        try:
            return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})
        except (TypeError, KeyError):
            return None

    def to_dict(self) -> Dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    def option(self, centre_base, cone_deg: float = 15.0):
        """The GripOption at the item's centre now (base_link): the rehearsed waypoints, fit and all."""
        from roplay.motion.stance import GripOption, Waypoint

        c = np.asarray(centre_base, float)
        a = np.asarray(self.approach, float)
        return GripOption(waypoints=[Waypoint(c + np.asarray(p, float), a.copy(), cone_deg) for p in self.rel],
                          name=self.name, arm=self.arm, finger=np.asarray(self.finger, float), width=self.width,
                          open_m=self.open_m, stall_m=self.stall_m, back_m=self.back_m, width_std=self.width_std,
                          side_m=self.side_m)


def only_name(only) -> Optional[str]:
    """The grip name `only` asks for (a name, or a RehearsedGrip's)."""
    return None if only is None else getattr(only, "name", only)


REPORT_LIST_MAX = 12  # entries of a list (kept grips) a pick record keeps of stage 1's report


def report_brief(rep: Mapping) -> Dict:
    """Stage 1's report for a pick record (SimSkills.pick `search`): JSON-plain, lists cut to REPORT_LIST_MAX."""
    def plain(v):
        if isinstance(v, Mapping):
            return {str(k): plain(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [plain(x) for x in list(v)[:REPORT_LIST_MAX]]
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, np.ndarray):
            return plain(v.tolist())
        if isinstance(v, (str, int, float, bool)) or v is None:
            return v
        return str(v)

    return plain(rep)


def only_match(C: "Candidates", only: str) -> List[int]:
    """The sampled grip a real run asks for by the rehearsal's name: that name, else the same grip (arm, tilt, turn,
    roll, depth, top tag) at the nearest height within ONLY_HEIGHT_TOL. The height is in the name in mm, from the
    item's measured height: a real run's look of the same item can differ by a hair (twin 12-08: 'r:side60@f0^3'
    rehearsed, '^4' sampled for the real pick, 'grip isn't available')."""
    names = [f"{C.arms[C.arm[i]][0]}:{n}" for i, n in enumerate(C.names)]
    exact = [i for i, n in enumerate(names) if n == only]
    if exact:
        return exact[:1]
    key = lambda n: re.sub(r"\^\d+", "", n)  # noqa: E731
    m = re.search(r"\^(\d+)", only)
    h = float(m.group(1)) / 1e3 if m else 0.0
    same = [i for i, n in enumerate(names) if key(n) == key(only) and abs(C.height[i] - h) <= ONLY_HEIGHT_TOL]
    return sorted(same, key=lambda i: abs(C.height[i] - h))[:1]


def _legacy(name: str) -> str:
    """The planner's own nearest family name for the grip prior (tilts 0/25/50, turns 0/+-35/+-65, top)."""
    k, t, h = _family(name)
    if k == "top":
        return "top"
    n = re.sub(r"^[a-z]:", "", name).rstrip("~")
    tilt = min((0, 25, 50), key=lambda v: abs(v - t))
    m = re.search(r"@([+-]\d+)", n)
    turn = ""
    if m:
        v = float(m.group(1))
        turn = {0: "", 35: "@+35", -35: "@-35", 65: "@+65", -65: "@-65"}[min((0, 35, -35, 65, -65), key=lambda u: abs(u - v))]
    face = re.search(r"@f\d", n)
    deep = re.search(r"d\d+", re.sub(r"@f\d", "", n))  # the depth past the middle (12-15: real_grips keeps it)
    return f"side{tilt}" + (face.group(0) if face else turn) + (f"^{h:.0f}" if h else "") + (deep.group(0) if deep else "")


# =========================================================================================================
# Results
# =========================================================================================================
@dataclass
class MoveCloser:
    """What to move, and how far (m), when nothing reaches from here."""

    what: str  # "item" or "bin"
    by_m: Optional[float]  # None: further than the search looked (CLOSER_STEPS[-1])
    arm: Optional[str] = None
    toward: Optional[Tuple[float, float]] = None  # base_link xy direction the item / bin should come
    sole: Optional[str] = None  # (the bin) the only arm that takes the item cleanly: the bin is out of ITS reach

    def say(self) -> str:
        if self.what == "bin" and self.sole:
            # (not "with the item held": 12-11 mat, an item only the left arm takes on the left of the table -- that
            # arm's empty hand misses the bin's drop spots by 7-17 cm too; the other arm doesn't reach the item)
            core = f"the bin is out of reach for the {self.sole} arm, the only one that takes it"
        elif self.what == "bin":
            core = "the bin is out of reach with the item held"
        else:
            core = "out of reach for every grip"
        if self.by_m is None:
            return f"too far: {core} (more than {CLOSER_STEPS[-1] * 100:.0f} cm off)"
        cm = int(math.ceil(self.by_m * 100))
        thing = "the bin" if self.what == "bin" else "it"
        return f"too far: {core}; move the robot ~{cm} cm closer (or {thing} ~{cm} cm toward the robot)"


@dataclass
class Proposal:
    options: list  # GripOption, best first (arm set, names with the arm prefix)
    seeds: List[Dict[str, float]]  # arm joints at the pre-grasp per option (stage 2's IK seed)
    leans: List[Dict[str, float]]  # torso per option
    scores: List[float]
    report: Dict
    move_closer: Optional[MoveCloser] = None


# =========================================================================================================
# The search
# =========================================================================================================
class GraspSearch:
    def __init__(self, gp):
        self.gp = gp
        self.top_k = TOP_K
        # the grab's reach (and the planner's dry run of it, GrabPlanner._reach_miss) take the joint move instead of the
        # straight line to the staging point when the line would pass through space the eyes didn't see -- the
        # planner's own unseen-space rule (GrabPlanner._unseen, reading its keepout when called). 12-08 looks: the
        # line from the parked arm took arm_r_link5 8 mm into unseen space for every grip; the joint move was clear
        for a, ik in (getattr(gp, "iks", None) or {}).items():
            ik.reach_unseen = (lambda arm: lambda qs, qpos, q_from: gp._unseen(arm, qs, qpos, q_from))(a)
        self._chains: Dict[Tuple[str, bytes], ArmChain] = {}
        self._points: Dict[Tuple[str, float], tuple] = {}
        self.last: Optional[Dict] = None  # the last search's report (logging)

    # --- robot surface points (in chain-body frames) at a gripper opening -----------------------------------
    def _surface(self, chain: ArmChain, qpos: np.ndarray, width: float):
        key = (chain.arm, round(width, 3))
        got = self._points.get(key)
        if got is not None:
            return got
        from roplay.motion.stance import set_gripper
        from roplay.sim.keepout import robot_surface

        m = chain.m
        d = mujoco.MjData(m)
        q = np.array(qpos, float)
        set_gripper(m, q, chain.profile, chain.profile.arms[chain.arm].end_effector, width)
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        s = chain.arm[0]
        gids, local = robot_surface(m, step=POINT_STEP, prefixes=(f"arm_{s}_link", f"gripper_{s}_"))
        # each point in the frame of the chain body it rides on (a finger: the gripper's base, at this opening)
        chain_set = {b: i for i, b in enumerate(chain.bodies)}
        Wp = np.einsum("nij,nj->ni", d.geom_xmat[gids].reshape(-1, 3, 3), local) + d.geom_xpos[gids]
        which, loc, grip = [], [], []
        for k, g in enumerate(gids):
            b = int(m.geom_bodyid[g])
            name = m.body(b).name
            while b not in chain_set:
                b = int(m.body_parentid[b])
            if name.endswith(("link1", "link2")) and name.startswith("arm_"):
                continue  # the shoulder sits on the torso (as the IK's pairs skip it)
            Rb, pb = d.xmat[b].reshape(3, 3), d.xpos[b]
            which.append(chain_set[b])
            loc.append(Rb.T @ (Wp[k] - pb))
            grip.append(name.startswith("gripper_"))
        # base_link frame of this qpos (the chain's frames are in it)
        base = m.body(chain.profile.base_frame).id
        got = (np.array(which, int), np.array(loc), np.array(grip, bool), d.xmat[base].reshape(3, 3).copy(),
               d.xpos[base].copy())
        self._points[key] = got
        return got

    def _chain(self, arm: str, qpos: np.ndarray) -> ArmChain:
        key = (arm, id(self.gp.m))
        ch = self._chains.get(key)
        if ch is None:
            ch = self._chains[key] = ArmChain(self.gp.m, self.gp.profile, arm, qpos)
            ch.row_memo = getattr(self, "row_memo", None)  # (roplay.sim.rehearse: the look's, shared by its tries)
        else:
            adr = {n: int(ch.m.jnt_qposadr[ch.m.joint(n).id]) for n in ch.names}
            ch.q_now = np.array([qpos[adr[n]] for n in ch.names], float)
        return ch

    def _gripper_points_tcp(self, chain: ArmChain, qpos, width):
        """The gripper's surface points in the TCP frame (they ride on the chain's last body)."""
        which, loc, grip, _, _ = self._surface(chain, qpos, width)
        last = len(chain.bodies) - 1
        sel = grip & (which == last)
        return chain.site_rot.T @ (loc[sel] - chain.site_pos).T

    # --- stage 1 -------------------------------------------------------------------------------------------
    def propose(self, qpos: np.ndarray, item: str, center_world, height: float, width: float,
                item_yaw_world: Optional[float], base_pose, arms: Sequence[str], grip: float,
                footprint=None, extents=None, lift: float = 0.12, avoid: Sequence[str] = (),
                only: Optional[str] = None, torso_now: Optional[Mapping[str, float]] = None,
                fit: Optional[Callable] = None, kind: Optional[str] = None, shape: Optional[str] = None,
                bin_spots: Optional[Sequence[np.ndarray]] = None, top_k: Optional[int] = None) -> Proposal:
        """Stage 1 for one item. Frames: center_world / bin_spots in the world, the rest from base_pose
        (x, y, yaw). fit: GrabPlanner's finger fit for a list of GripOptions (kept, as fit_fingers does).
        bin_spots: drop spots (world, at the bin's opening) the held item must also reach. only: just
        that grip (a real run of a rehearsed one), unfiltered."""
        from roplay.motion.stance import GripOption, Waypoint, model_joint_names  # noqa: F401

        t0 = time.perf_counter()
        gp, m = self.gp, self.gp.m
        rep: Dict = {"arms": list(arms)}
        self._bin_memo = {}
        self._reach_unseen: Dict[int, bool] = {}
        d = mujoco.MjData(m)
        d.qpos[:] = qpos
        mujoco.mj_kinematics(m, d)
        base = m.body(gp.profile.base_frame).id
        Rw, tw = d.xmat[base].reshape(3, 3).copy(), d.xpos[base].copy()
        to_b = lambda P: (np.asarray(P, float) - tw) @ Rw  # noqa: E731 -- world -> base_link
        cb = to_b(center_world)
        iy = None if item_yaw_world is None else item_yaw_world - base_pose[2]
        ext = tuple(extents) if extents is not None else ((footprint[0], footprint[1], height) if footprint is not None
                                                          else (width, width, height))
        chains = {a: self._chain(a, qpos) for a in arms}
        shoulders = {a: to_b(d.body(gp.iks[a].shoulder_body).xpos)[:2] for a in arms if a in gp.iks}
        t_now = next(iter(chains.values())).q_now[:next(iter(chains.values())).nt] if chains else np.zeros(0)
        leans, tags = [t_now], [""]
        if lean_enabled() and gp.allow_torso and only is None:
            names = next(iter(chains.values())).torso_joints
            j5 = names.index("idx05_body_joint5") if "idx05_body_joint5" in names else None
            for v in (LEAN_YAWS if j5 is not None else ()):
                tl = t_now.copy()
                tl[j5] += v
                if self._lean_ok(tl, names, qpos, arms):
                    leans.append(tl)
                    tags.append(f"w{math.degrees(v):+.0f}")
        C = sample(cb, height, width, iy, list(arms), shoulders, footprint if iy is not None else None,
                   lean_tags=tags)
        rep["sampled"] = len(C)
        if only is not None:  # a real run of the grip a rehearsal passed with: exactly it, unfiltered (stage 2 checks it)
            return self._only(C, only, cb, lift, chains, leans, width, fit, rep, t0)
        C = C.take(np.flatnonzero(~near_failed(C.names, avoid)))
        rep["after_avoid"] = len(C)
        T = np.array([leans[k] for k in C.lean]) if len(C) else np.zeros((0, len(t_now)))
        # the drop over the bin: per arm, the spots at the opening in base_link
        if bin_spots is not None and not isinstance(bin_spots, Mapping):  # (one list for every arm)
            bin_spots = {a: list(bin_spots) for a in arms}
        spots_b = {a: [to_b(s) for s in v] for a, v in (bin_spots or {}).items() if a in arms and v}

        # 1) the open gripper at the pre-grasp, the grasp and the lift (no IK needed: it's the target pose)
        lo = np.array([cb[0] - 0.9, cb[1] - 1.0, cb[2] - 0.45]) @ Rw.T + tw  # (the field's box, world)
        fld_lo = np.minimum(lo, np.array([0.0, -1.2, 0.3]))
        fld_hi = np.maximum(np.array([cb[0] + 0.6, cb[1] + 1.0, cb[2] + 0.75]) @ Rw.T + tw,
                            np.array([1.6, 1.2, 1.6]))
        if spots_b:
            sw = np.array([np.asarray(s) for v in bin_spots.values() for s in v])
            fld_lo, fld_hi = np.minimum(fld_lo, sw.min(0) - 0.4), np.maximum(fld_hi, sw.max(0) + 0.4)
        fld = _field_for(m, d, item, fld_lo, fld_hi)
        t1 = time.perf_counter()
        a_ = C.R[:, :, 2]
        up = np.array([0.0, 0.0, 1.0])
        WP = np.stack([C.grasp - PRE * a_, C.grasp, C.grasp + lift * up], 1)  # (N, 3, 3) base_link
        keep = np.ones(len(C), bool)
        gclear = np.full(len(C), np.inf)
        for ai, arm in enumerate(C.arms):
            sel = np.flatnonzero(C.arm == ai)
            if not len(sel):
                continue
            G = self._gripper_points_tcp(chains[arm], qpos, grip)  # (3, P)
            Pw = np.einsum("nij,jp->npi", C.R[sel], G)  # (n, P, 3) offsets in base_link
            for w in range(3):
                P = Pw + WP[sel, w][:, None, :]
                Pworld = P @ Rw.T + tw
                gap = fld(Pworld).min(1)
                if w == 0:  # the open fingers on the way in keep clear of the item too (the pads may touch it from the grasp on)
                    gap = np.minimum(gap, _item_sdf(Pworld, center_world, ext, item_yaw_world).min(1) - 0.0)
                gclear[sel] = np.minimum(gclear[sel], gap)
        from roplay.motion.ik import COLLISION_GAP

        keep &= gclear >= COLLISION_GAP - FIELD_SLACK
        rep["gripper_clear"] = int(keep.sum())
        self._trace(rep, C, keep, "gripper", gclear, None, None)
        idx = np.flatnonzero(keep)

        # 2) batched IK at the grasp, then the pre-grasp and the lift from it (one arm shape); a waypoint further
        #    from the shoulder than the arm is long can't be reached at all (no IK for those)
        for ai, arm in enumerate(C.arms):
            sel = idx[C.arm[idx] == ai]
            if len(sel):
                ch = chains[arm]
                far = np.zeros(len(sel), bool)
                for k_, tl in enumerate(leans):
                    s_k = C.lean[sel] == k_
                    if s_k.any():
                        far[s_k] = (np.linalg.norm(WP[sel[s_k]] - ch.shoulder(tl), axis=2) > ch.reach_max).any(1)
                keep[sel[far]] = False
        rep["in_reach"] = int(keep.sum())
        idx = np.flatnonzero(keep)
        # 3) best first, lazily: a score from what's known before any IK (the open gripper's clearance, a level grip
        #    on a round item, the grip held near the middle, the grip prior) orders the grips; chunk by chunk, the
        #    grasp IK (warm-started, grouped), then the score with the move to the grasp (natural motion: ik.
        #    shape_change from the arm now), and in that order the pre-grasp and the lift on the grasp's arm shape,
        #    the arm's links against the scene and out of unseen space at all three, and the drop over the bin with
        #    the item as held -- until BIN_TARGET pass (or every grip was tried: then nothing reaches)
        Q = np.zeros((len(C), 3, 7))
        err = np.full((len(C), 3), np.inf)
        score = np.full(len(C), -np.inf)
        from roplay.motion.ik import shape_change

        prior = getattr(gp, "prior", None)
        hold, rep["hold"] = hold_cost(m, item, C, cb)  # (per candidate: how hard its weight twists this grip line)

        def first_score(i, q_arm, clear_i):
            s = W_CLEAR * min(clear_i, CLEAR_CAP) / CLEAR_CAP
            if q_arm is not None:
                ch = chains[C.arms[C.arm[i]]]
                s -= W_NATURAL * shape_change(ch.arm_joints, dict(zip(ch.arm_joints, ch.q_now[ch.nt:])),
                                              dict(zip(ch.arm_joints, q_arm))) / 3.0
            if iy is None:  # a round item
                s -= W_TILT_ROUND * (min(C.tilt[i], 60.0) / 50.0) ** 2 if not C.top[i] else W_TOP_ROUND
            if height > 0 and not C.top[i]:
                s -= W_HEIGHT * C.height[i] / max(height / 2, 1e-3)
            s -= W_HOLD * hold[i]
            if prior is not None and kind is not None:
                from roplay.learn.real_grips import prior_weight

                w = max(1e-3, prior_weight(prior, f"{C.arms[C.arm[i]][0]}:{_legacy(C.names[i])}", kind, shape))
                s += W_PRIOR * math.log(w)
            if C.lean[i]:
                s -= LEAN_COST  # a waist turn only when it buys something
            return s

        pre = np.array([first_score(i, None, gclear[i]) for i in idx])
        order_all = idx[np.argsort(-pre, kind="stable")] if len(idx) else idx
        grasp_ok = np.zeros(len(C), bool)
        ok = np.zeros(len(C), bool)
        ok_pre_bin = np.zeros(len(C), bool)
        aclear = np.full(len(C), np.inf)
        unseen = np.full(len(C), np.inf)
        ko = getattr(gp, "keepout", None)
        counts = {"grasp_solved": 0, "checked": 0, "waypoints": 0, "arm_clear": 0, "unseen_clear": 0}
        t_ik, w0 = 0.0, IK_WORK[0]
        for g0 in range(0, len(order_all), GRASP_CHUNK):
            gsub = order_all[g0:g0 + GRASP_CHUNK]
            tg = time.perf_counter()
            for ai, arm in enumerate(C.arms):
                sel = gsub[C.arm[gsub] == ai]
                if not len(sel):
                    continue
                ch = chains[arm]
                qg, pe, re = self._solve_grouped(ch, WP[sel, 1], C.R[sel], T[sel], ch.q_now[ch.nt:])
                Q[sel, 1] = qg
                err[sel, 1] = self._err(pe, re)
            t_ik += time.perf_counter() - tg
            counts["grasp_solved"] += len(gsub)
            g_ok = gsub[err[gsub, 1] <= 1.0]
            grasp_ok[g_ok] = True
            for i in g_ok:
                score[i] = first_score(i, Q[i, 1], gclear[i])
            order0 = g_ok[np.argsort(-score[g_ok], kind="stable")]
            for c0 in range(0, len(order0), LAZY_CHUNK):
                sub = order0[c0:c0 + LAZY_CHUNK]
                counts["checked"] += len(sub)
                m1 = self._waypoints(C, sub, Q, err, T, chains, WP)
                counts["waypoints"] += int(m1.sum())
                sub1 = sub[m1]
                self._arm_clear(C, sub1, Q, T, chains, qpos, grip, fld, Rw, tw, center_world, ext, item_yaw_world, ko,
                                aclear, unseen)
                m2 = aclear[sub1] >= COLLISION_GAP - FIELD_SLACK
                counts["arm_clear"] += int(m2.sum())
                if ko is not None:
                    m2 &= unseen[sub1] >= -KEEPOUT_SLACK
                counts["unseen_clear"] += int(m2.sum())
                sub2 = sub1[m2]
                ok_pre_bin[sub2] = True
                if spots_b and len(sub2):
                    chunk = np.zeros(len(C), bool)
                    chunk[sub2] = True
                    ok |= self._bin_reach(C, chunk, Q, T, chains, spots_b, height)
                else:
                    ok[sub2] = True
                if ok.sum() >= BIN_TARGET:
                    break
            if ok.sum() >= BIN_TARGET:
                break
        rep["ik_grasp"] = int(grasp_ok.sum())
        t2 = t1 + t_ik
        rep.update(lazy=counts, bin_reach=int(ok.sum()), ik_work=IK_WORK[0] - w0)
        self._trace(rep, C, ok, "lazy", err, aclear, unseen)
        for i in np.flatnonzero(ok):  # the score again with the arm's clearance and the move to the pre-grasp
            score[i] = first_score(i, Q[i, 0], min(gclear[i], aclear[i]))
            # and a joint (or |a|+|b| wrist rule) close to its safe limit: the streamed move can step over it (twin:
            # the servo check refused a grip planned with |j6|+|j7| at 1.919 of 1.92)
            ch = chains[C.arms[C.arm[i]]]
            m_ = min(float(np.min(Q[i] - ch.lo)), float(np.min(ch.hi - Q[i])))
            for ids, mx in ch.rules:
                m_ = min(m_, float(np.min(mx - np.abs(Q[i][:, ids]).sum(1))))
            score[i] -= W_LIMIT * max(0.0, LIMIT_MARGIN - m_) / LIMIT_MARGIN
        order = np.flatnonzero(ok)
        order = order[np.argsort(-score[order], kind="stable")]
        t3 = time.perf_counter()

        mc = None
        if not ok.any():
            if ok_pre_bin.any():  # the item reaches cleanly, the bin doesn't: how far the bin must come
                mc = self._bin_closer(C, ok_pre_bin, Q, T, chains, spots_b, height)
                took = {C.arms[a] for a in np.unique(C.arm[ok_pre_bin])}
                if mc is not None and len(took) == 1 and len(C.arms) > 1:
                    mc.sole = next(iter(took))
            elif not grasp_ok.any() and rep["gripper_clear"]:  # the item doesn't reach at all: how far it must come
                # (not when no grip's open gripper cleared the scene: nothing was solved, so nothing says it's far --
                # 12-11 mat: a 10 mm screw at 0.68 m got "out of reach for every grip; move ~1 cm closer" while every
                # grip's fingers were in the table. The planner says what stopped it and its hand-made grips still try)
                mc = self._move_closer_item(cb, height, width, iy, arms, chains, shoulders,
                                            footprint if iy is not None else None, lift, t_now)
            rep.update(ms={"field": round((t1 - t0) * 1e3, 1), "ik": round((t2 - t1) * 1e3, 1),
                           "clear_bin": round((t3 - t2) * 1e3, 1), "total": round((time.perf_counter() - t0) * 1e3, 1)})
            rep["move_closer"] = None if mc is None else {"what": mc.what, "by_m": mc.by_m, "arm": mc.arm}
            self.last = rep
            return Proposal([], [], [], [], rep, mc)

        # 5) the reach margin of the best (how much further out every waypoint still reaches), into the score
        top = order[:MARGIN_M]
        margin = self._margin(C, top, Q, T, chains, WP)
        score[top] += W_MARGIN * margin / MARGIN_STEPS[-1]
        k_ = np.argsort(-score[top], kind="stable")
        order = np.concatenate([top[k_], order[MARGIN_M:]])
        rep["margin_cm"] = [round(float(v) * 100, 1) for v in margin[k_][:TOP_K]]

        # 6) the best EXACT_M: fitted to the fingers, re-solved, given the planner's exact checks
        k_out = top_k or self.top_k
        opts, seeds, lns, scs = [], [], [], []
        exact_rep = {"checked": 0, "fit_dropped": 0, "ghost": 0, "gap": 0, "unseen": 0, "jump": 0}
        from roplay.motion.stance import FIT_BACK_PREFER

        built = []
        for c0 in range(0, len(order), EXACT_M):  # chunk by chunk, best first, until k_out pass the exact checks
            if self._enough(built, k_out):
                break
            chunk = []
            for i in order[c0:c0 + EXACT_M]:
                arm = C.arms[C.arm[i]]
                Rb_ = C.R[i]
                wps = [Waypoint(WP[i, w].copy(), Rb_[:, 2].copy(), 15.0) for w in range(3)]
                o = GripOption(waypoints=wps, name=f"{arm[0]}:{C.names[i]}", arm=arm, finger=Rb_[:, 1].copy(), width=width)
                chunk.append((i, o))
            if fit is not None and chunk:
                kept = fit([o for _, o in chunk])
                kid = {id(o) for o in kept}
                exact_rep["fit_dropped"] += sum(id(o) not in kid for _, o in chunk)
                chunk = [(i, o) for i, o in chunk if id(o) in kid]
                # the finger fit's back-out into the score: a grip it had to back far out of the hand holds the item at
                # the fingertips (twin 12-08 can: 38 mm back, it squeezed out at every tilt); the planner checks those
                # last too (GrabPlanner.plan_with: back_m > FIT_BACK_PREFER after the rest)
                # A grip the floor kept short of the hold line (fingers.Fit.out_front_m) pays the same way for how much
                # wider the item is in front of where the fingers hold: it, too, has the item toward the fingertips
                for i, o in chunk:
                    score[i] -= W_BACK * (o.back_m + o.out_front_m) / BACK_REF
            chunk.sort(key=lambda t: -score[t[0]])
            for i, o in chunk:
                built.append((i, o, self._exact_one(o, i, C, Q, T, chains, qpos, item, base_pose, center_world, grip,
                                                    exact_rep)))
                if self._enough(built, k_out):
                    break
        # the crouch as it is first (what works from here keeps working: GrabPlanner.plan_with's rule), a waist turn
        # only after every grip without one; then the grips the fingers hold deep, best score first
        good = sorted([b for b in built if b[2] is not None],
                      key=lambda t: (C.lean[t[0]] > 0, self._reach_unseen.get(t[0], False),
                                     t[1].back_m > FIT_BACK_PREFER, -score[t[0]]))
        rep["back_mm"] = [round(o.back_m * 1e3) for _, o, _ in good[:TOP_K]]
        for i, o, q3 in good[:k_out]:
            ch = chains[o.arm]
            opts.append(o)
            seeds.append(dict(zip(ch.arm_joints, map(float, q3[0]))))
            lns.append(dict(zip(ch.torso_joints, map(float, T[i]))))
            scs.append(float(score[i]))
        rep["exact"] = exact_rep
        rep["kept"] = [o.name for o in opts]
        rep["ms"] = {"field": round((t1 - t0) * 1e3, 1), "ik": round((t2 - t1) * 1e3, 1),
                     "clear_bin": round((t3 - t2) * 1e3, 1), "total": round((time.perf_counter() - t0) * 1e3, 1)}
        self.last = rep
        return Proposal(opts, seeds, lns, scs, rep, None)

    def _enough(self, built, k_out: int) -> bool:
        """The exact checks can stop: k_out passed whose reach out of the arm now is clear too (or 3 x k_out passed)."""
        passed = [b for b in built if b[2] is not None]
        return len(passed) >= 3 * k_out or sum(not self._reach_unseen.get(b[0], False) for b in passed) >= k_out

    def _exact_one(self, o, i, C, Q, T, chains, qpos, item, base_pose, center_world, grip, exact_rep):
        """One fitted candidate re-solved and given the exact checks: its three arm poses, or None (counted in
        exact_rep by what failed)."""
        exact_rep["checked"] += 1
        ch = chains[o.arm]
        # the ghost gripper's sweep first, as the planner's own families get it (a pick: a straight lift blocked
        # overhead is cut to what clears, never under PICK_LIFT_MIN -- stance.clear_options(min_lift)): the lift's arm
        # pose below is then solved along the lift the grip will really make (12-13 shelf: every search grip's wrist
        # camera met the deck above at the full lift, and the shelf picks fell back to the hand-made families)
        if self._ghost(o, qpos, item, base_pose, center_world, grip, min_lift=getattr(self.gp, "_min_lift", None)) is not None:
            exact_rep["ghost"] += 1
            return None
        P3 = np.array([np.asarray(w.pos, float) for w in o.waypoints])  # (the finger fit may have moved them back)
        Ri, Ti = C.R[i][None], T[i][None]
        qg, pe1, re1 = ch.ik(P3[1:2], Ri, Q[i, 1][None], Ti, iters=30)  # the grasp from its stage-1 pose, then the
        q0, pe0, re0 = self._along(ch, P3[1:2], P3[0:1], Ri, qg, Ti)  # pre-grasp and the lift along its lines
        q2, pe2, re2 = self._along(ch, P3[1:2], P3[2:3], Ri, qg, Ti)
        q3 = np.concatenate([q0, qg, q2])
        pe, re = np.concatenate([pe0, pe1, pe2]), np.concatenate([re0, re1, re2])
        if (self._err(pe, re) > 1.0).any() or max(np.abs(q3[0] - q3[1]).max(), np.abs(q3[2] - q3[1]).max()) > CHAIN_JUMP:
            exact_rep["jump"] += 1
            return None
        why = self._exact(o, q3, T[i], qpos, item, base_pose, center_world, grip, ch)
        if why is not None:
            exact_rep[why] += 1
            return None
        # the reach out of the arm now (not modelled above): the joint move to the pre-grasp against the unseen-space
        # rule. Not a refusal (the grab's line may be clear), an order: such grips go after the rest
        self._reach_unseen[i] = False
        gp = self.gp
        if gp.keepout is not None and not C.lean[i]:
            from roplay.motion.stance import _blend

            q_from = dict(zip(ch.arm_joints, map(float, ch.q_now[ch.nt:])))
            q_pre = dict(zip(ch.arm_joints, map(float, q3[0])))
            self._reach_unseen[i] = gp._unseen(o.arm, _blend(q_from, q_pre, REACH_SAMPLES), qpos, q_from) is not None
            exact_rep["reach_unseen"] = exact_rep.get("reach_unseen", 0) + int(self._reach_unseen[i])
        return q3

    def _only(self, C: Candidates, only: str, cb, lift, chains, leans, width, fit, rep, t0) -> Proposal:
        """The one grip named `only` (fitted to the fingers; its IK solved as a seed when it reaches), no filter."""
        from roplay.motion.stance import GripOption, Waypoint

        if isinstance(only, RehearsedGrip) and only.arm in chains:
            return self._only_geom(only, cb, chains, leans, rep, t0)
        only = only_name(only)
        pick = only_match(C, only)
        opts, seeds, lns = [], [], []
        for i in pick[:1]:
            arm = C.arms[C.arm[i]]
            a_ = C.R[i][:, 2]
            P3 = np.stack([C.grasp[i] - PRE * a_, C.grasp[i], C.grasp[i] + lift * np.array([0.0, 0.0, 1.0])])
            o = GripOption(waypoints=[Waypoint(P3[w].copy(), a_.copy(), 15.0) for w in range(3)], name=only, arm=arm,
                           finger=C.R[i][:, 1].copy(), width=width)
            if fit is not None:
                kept = fit([o])
                if not kept:
                    break
                o = kept[0]
            ch = chains[arm]
            P3 = np.array([np.asarray(w.pos, float) for w in o.waypoints])
            tl = leans[C.lean[i]]
            # the seed as stage 1 makes it: the grasp solved, then the pre-grasp along its line (one arm shape). Solved
            # straight from the parked arm the pre-grasp can land in a local minimum (twin: 182 mm off, the real run
            # then refused the rehearsed grip)
            qg, pe, re = self._solve(ch, P3[1:2], C.R[i][None], tl[None], ch.q_now[ch.nt:])
            q, pe0, re0 = self._along(ch, P3[1:2], P3[0:1], C.R[i][None], qg, tl[None])
            ok_ = self._err(pe, re)[0] <= 1.0 and self._err(pe0, re0)[0] <= 1.0
            opts.append(o)
            seeds.append(dict(zip(ch.arm_joints, map(float, q[0]))) if ok_ else None)
            lns.append(dict(zip(ch.torso_joints, map(float, tl))))
        rep["kept"] = [o.name for o in opts]
        rep["ms"] = {"total": round((time.perf_counter() - t0) * 1e3, 1)}
        self.last = rep
        return Proposal(opts, seeds, lns, [0.0] * len(opts), rep, None)

    def _only_geom(self, g: RehearsedGrip, cb, chains, leans, rep, t0) -> Proposal:
        """The rehearsed grip as it was planned (RehearsedGrip: its waypoints at the item's centre now, its finger fit
        as rehearsed -- not fitted again), the IK seeded as `_only` does; stage 2 checks it as before."""
        o = g.option(cb)
        R = o.rotation()
        ch = chains[g.arm]
        tl = leans[0]  # (a real run holds the torso as rehearsed: leans are off for `only`)
        P3 = np.array([np.asarray(w.pos, float) for w in o.waypoints])
        if g.seed and all(j in g.seed for j in ch.arm_joints):  # the rehearsed arm shape, as the rehearsal reached it
            rep["kept"] = [o.name]
            rep["only"] = "rehearsed geometry + arm shape"
            rep["ms"] = {"total": round((time.perf_counter() - t0) * 1e3, 1)}
            self.last = rep
            return Proposal([o], [{j: float(g.seed[j]) for j in ch.arm_joints}],
                            [dict(zip(ch.torso_joints, map(float, tl)))], [0.0], rep, None)
        qg, pe, re = self._solve(ch, P3[1:2], R[None], tl[None], ch.q_now[ch.nt:])
        q, pe0, re0 = self._along(ch, P3[1:2], P3[0:1], R[None], qg, tl[None])
        ok_ = self._err(pe, re)[0] <= 1.0 and self._err(pe0, re0)[0] <= 1.0
        rep["kept"] = [o.name]
        rep["only"] = "rehearsed geometry"
        rep["ms"] = {"total": round((time.perf_counter() - t0) * 1e3, 1)}
        self.last = rep
        return Proposal([o], [dict(zip(ch.arm_joints, map(float, q[0]))) if ok_ else None],
                        [dict(zip(ch.torso_joints, map(float, tl)))], [0.0], rep, None)

    def _waypoints(self, C, sub, Q, err, T, chains, WP) -> np.ndarray:
        """The pre-grasp and the lift for grips `sub` (their grasp solved), along the lines from the grasp (one arm
        shape): fills Q / err; True where all three reach and no joint jumps more than CHAIN_JUMP between them."""
        for ai, arm in enumerate(C.arms):
            s = sub[C.arm[sub] == ai]
            if not len(s):
                continue
            ch = chains[arm]
            for w in (0, 2):
                live = s[err[s, 1] <= 1.0] if w == 0 else s[err[s, 0] <= 1.0]
                if not len(live):
                    continue
                q2, pe2, re2 = self._along(ch, WP[live, 1], WP[live, w], C.R[live], Q[live, 1], T[live])
                Q[live, w] = q2
                err[live, w] = self._err(pe2, re2)
        jump = np.maximum(np.abs(Q[sub, 0] - Q[sub, 1]).max(1), np.abs(Q[sub, 2] - Q[sub, 1]).max(1))
        return (err[sub] <= 1.0).all(1) & (jump <= CHAIN_JUMP)

    def _arm_clear(self, C, sub, Q, T, chains, qpos, grip, fld, Rw, tw, center_world, ext, item_yaw_world, ko,
                   aclear, unseen) -> None:
        """The arm's links (and the gripper) of grips `sub` against the scene's field and the item at the three
        waypoints, and against unseen space (the gate's rule, as GrabPlanner._unseen: a point that starts closer may
        come GAP_SLACK closer still; the plan keeps UNSEEN_PLAN_MARGIN more): fills aclear / unseen (m)."""
        for ai, arm in enumerate(C.arms):
            sel = sub[C.arm[sub] == ai]
            if not len(sel):
                continue
            ch = chains[arm]
            which, loc, isgrip, _, _ = self._surface(ch, qpos, grip)
            ko_need = None
            if ko is not None:
                from roplay.motion.stance import UNSEEN_PLAN_MARGIN
                from roplay.sim.gate import GAP_SLACK, KEEPOUT_STEP, UNSEEN_GAP

                Rb0, pb0, _ = ch.frames(ch.q_now[None])
                P0 = (np.einsum("kij,kj->ki", Rb0[0, which], loc) + pb0[0, which]) @ Rw.T + tw
                c0 = ko.clearance(P0) - KEEPOUT_STEP / 2
                per = np.full(len(ch.bodies), np.inf)
                np.minimum.at(per, which, c0)  # (per body, as the gate keeps it)
                ko_need = np.minimum(UNSEEN_GAP, per[which] - GAP_SLACK) + UNSEEN_PLAN_MARGIN
            for w in range(3):
                Rb, pb, _ = ch.frames(ch.full(Q[sel, w], T[sel]))
                P = np.einsum("nkij,kj->nki", Rb[:, which], loc) + pb[:, which]
                Pworld = P @ Rw.T + tw
                gap = fld(Pworld)
                gi = _item_sdf(Pworld, center_world, ext, item_yaw_world)
                gi = np.where(isgrip[None, :], np.inf if w else gi, gi)  # pads / fingers on the item from the grasp on
                aclear[sel] = np.minimum(aclear[sel], np.minimum(gap.min(1), gi.min(1)))
                if ko_need is not None:
                    from roplay.sim.gate import KEEPOUT_STEP

                    c = ko.clearance(Pworld.reshape(-1, 3)).reshape(Pworld.shape[:2]) - KEEPOUT_STEP / 2
                    unseen[sel] = np.minimum(unseen[sel], (c - ko_need[None, :]).min(1))

    def _trace(self, rep, C, mask, stage, a=None, b=None, c=None) -> None:
        """Debugging: where the grips named in `self.trace` (a set of names without the arm prefix) drop out."""
        names = getattr(self, "trace", None)
        if not names:
            return
        t = rep.setdefault("trace", {})
        for i, n in enumerate(C.names):
            key = f"{C.arms[C.arm[i]][0]}:{n}"
            if key in names and t.get(key, "in") == "in":
                if not mask[i]:
                    vals = [None if v is None else np.round(v[i], 4).tolist() for v in (a, b, c)]
                    t[key] = f"out at {stage} {vals}"
        for n in names:
            t.setdefault(n, "in")

    @staticmethod
    def _err(pe: np.ndarray, re: np.ndarray) -> np.ndarray:
        """<= 1: within the arm IK's tolerances (POS_TOL, ROT_TOL)."""
        from roplay.motion.ik import POS_TOL, ROT_TOL

        return np.maximum(pe / POS_TOL, re / ROT_TOL)

    def _solve_grouped(self, ch: ArmChain, P, R, T, qa_now):
        """`_solve` for many grips, hierarchically: grips held the same way (rotation, torso) differ only in where
        on the item (height, depth): one of each is solved in full, the rest start from its answer; only those that
        then miss (and whose representative came within GROUP_GIVE_UP) get the full solve too."""
        key = np.concatenate([np.round(R.reshape(len(R), 9), 4), np.round(T, 4)], 1)
        _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        if len(first) * 2 > len(P):  # (few repeats: nothing to gain)
            return self._solve(ch, P, R, T, qa_now)
        Qr, per, rer = self._solve(ch, P[first], R[first], T[first], qa_now)
        Q, pe, re = ch.ik(P, R, Qr[inv], T, iters=GROUP_ITERS, q_pref=qa_now)
        e = self._err(pe, re)
        retry = np.flatnonzero((e > 1.0) & (per[inv] < GROUP_GIVE_UP))
        retry = retry[~np.isin(retry, first)]
        if len(retry):
            Q2, pe2, re2 = self._solve(ch, P[retry], R[retry], T[retry], qa_now)
            better = self._err(pe2, re2) < e[retry]
            Q[retry[better]], pe[retry[better]], re[retry[better]] = Q2[better], pe2[better], re2[better]
        return Q, pe, re

    def _solve(self, ch: ArmChain, P, R, T, qa_now):
        """The grasp IK, warm-started: from the arm now, then the misses again from the elbow-bent start and
        from their nearest reached neighbour (approach and grasp point)."""
        from roplay.motion.ik import ELBOW_BEND

        N = len(P)
        Q0 = np.repeat(qa_now[None], N, 0)
        Q, pe, re = ch.ik(P, R, Q0, T, q_pref=qa_now)
        e = self._err(pe, re)
        miss = np.flatnonzero(e > 1.0)
        if len(miss):  # elbow bent away from its nearer limit
            bent = qa_now.copy()
            j = 3
            lo, hi = ch.lo[j], ch.hi[j]
            bent[j] = max(bent[j], lo + ELBOW_BEND) if bent[j] - lo < hi - bent[j] else min(bent[j], hi - ELBOW_BEND)
            Qb, peb, reb = ch.ik(P[miss], R[miss], np.repeat(bent[None], len(miss), 0), T[miss], q_pref=qa_now)
            eb = self._err(peb, reb)
            better = eb < e[miss]
            Q[miss[better]], pe[miss[better]], re[miss[better]] = Qb[better], peb[better], reb[better]
            e = self._err(pe, re)
        for _ in range(2):  # warm starts from reached neighbours
            miss = np.flatnonzero(e > 1.0)
            hit = np.flatnonzero(e <= 1.0)
            if not len(miss) or not len(hit):
                break
            feat = lambda k: np.concatenate([P[k] * 4.0, R[k][:, :, 2], R[k][:, :, 1] * 0.5], 1)  # noqa: E731
            Fm, Fh = feat(miss), feat(hit)
            nn = hit[np.argmin(((Fm[:, None, :] - Fh[None, :, :]) ** 2).sum(-1), 1)]
            Qn, pen, ren = ch.ik(P[miss], R[miss], Q[nn], T[miss], q_pref=qa_now)
            en = self._err(pen, ren)
            better = en < e[miss]
            if not better.any():
                break
            Q[miss[better]], pe[miss[better]], re[miss[better]] = Qn[better], pen[better], ren[better]
            e = self._err(pe, re)
        # still missing: random starts across the safe ranges, the same every time (as ArmIK.solve's restarts); of
        # those that reach, the arm shape nearest the arm now
        miss = np.flatnonzero(e > 1.0)
        if len(miss) and RESTARTS:
            rng = np.random.default_rng(RESTART_SEED)
            best_nat = np.full(len(miss), np.inf)
            # the restarts' solves don't depend on each other (only which answer is kept does): drawn as before,
            # then solved as one batch (each row of ArmChain.ik is its own solve; one call instead of RESTARTS saves
            # the per-iteration overhead, the larger part for these few rows), then kept in the same order (12-12)
            nm = len(miss)
            Q0s = [ch.project(rng.uniform(ch.lo, ch.hi, (nm, 7))) for _ in range(RESTARTS)]
            Ta = np.asarray(T)
            T_all = np.concatenate([Ta[miss]] * RESTARTS) if Ta.ndim == 2 else T
            Q_all, pe_all, re_all = ch.ik(np.concatenate([P[miss]] * RESTARTS), np.concatenate([R[miss]] * RESTARTS),
                                          np.concatenate(Q0s), T_all, q_pref=None)
            for k_ in range(RESTARTS):
                Qr, per, rer = (x[k_ * nm:(k_ + 1) * nm] for x in (Q_all, pe_all, re_all))
                er_ = self._err(per, rer)
                nat = (np.abs(Qr - qa_now) * np.array([3.0] + [1.0] * 6)).sum(1)  # (ik.shape_change)
                take = ((er_ <= 1.0) & ((e[miss] > 1.0) | (nat < best_nat))) | ((e[miss] > 1.0) & (er_ < e[miss]))
                Q[miss[take]], pe[miss[take]], re[miss[take]] = Qr[take], per[take], rer[take]
                best_nat = np.where(take & (er_ <= 1.0), nat, best_nat)
                e[miss] = self._err(pe[miss], re[miss])
        return Q, pe, re

    @staticmethod
    def _along(ch: ArmChain, P0, P1, R, Q0, T, steps: int = ALONG_STEPS):
        """IK to P1 by continuation along the straight line from P0 (where Q0 has the hand), the rotation held: one
        arm shape, as the grab's straight moves keep it (the pre-grasp -> grasp line, the lift)."""
        Q = Q0
        for k in range(1, steps + 1):
            f = k / steps
            Q, pe, re = ch.ik(P0 + f * (P1 - P0), R, Q, T, iters=ALONG_ITERS if k < steps else 2 * ALONG_ITERS,
                              q_pref=None, elbow=False)  # (a straight move keeps the arm's shape: no elbow pull)
        return Q, pe, re

    def _lean_ok(self, torso: np.ndarray, names: Sequence[str], qpos, arms) -> bool:
        """A waist turn stays stable (centre of mass margin, the payload in the hand), its trunk keeps the gate's gap
        (+ the sag) from the world on the way and there, and the trunk and head stay out of space the eyes didn't see
        (the 12-07 torso rehearsals failed on exactly these: the chest 15 mm from the table edge, body_link4 in unseen
        space -- docs/research/demo1_reach_anywhere.md). The arms riding along are stage 2's (verify_in_scene)."""
        from roplay.motion.stance import LEAN_SAG, ROBOT_BODY, body_clearance

        gp = self.gp
        tq = dict(zip(names, map(float, torso)))
        if gp.chooser.com_margin_at(tq, {}, arms[0] if arms else None) < gp.chooser.com_margin:
            return False
        m = gp.m
        d = mujoco.MjData(m)
        q = np.array(qpos, float)
        q0 = q.copy()
        ko = getattr(gp, "keepout", None)
        pts = None
        if ko is not None:
            from roplay.sim.gate import GAP_SLACK, KEEPOUT_STEP, UNSEEN_GAP
            from roplay.sim.keepout import robot_surface, world_points

            gids, local = robot_surface(m, step=KEEPOUT_STEP, prefixes=("body_", "head_"))
            d.qpos[:] = q0
            mujoco.mj_kinematics(m, d)
            pts = (gids, local, np.minimum(UNSEEN_GAP, ko.clearance(world_points(d, gids, local)) - KEEPOUT_STEP / 2
                                           - GAP_SLACK))
        for f in (0.25, 0.5, 0.75, 1.0):
            for n, v in tq.items():
                a = m.jnt_qposadr[m.joint(n).id]
                q[a] = q0[a] + f * (v - q0[a])
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            if body_clearance(m, d, ROBOT_BODY, ROBOT_BODY + ("arm_", "gripper_")) - LEAN_SAG < 0.02:
                return False
            if pts is not None and len(pts[0]):
                c = ko.clearance(world_points(d, pts[0], pts[1])) - KEEPOUT_STEP / 2
                if (c < pts[2] - 1e-6).any():
                    return False
        return True

    def _bin_reach(self, C: Candidates, ok, Q, T, chains, spots_b, height) -> np.ndarray:
        """Per candidate: does a drop over any spot reach (at the release height and the carry's end), with the
        item held as this grip holds it (turned about the vertical, or tipped, as the drop may)?"""
        sel = np.flatnonzero(ok)
        out = np.zeros(len(C), bool)
        rots = []
        for t in BIN_TURNS:
            c, s = math.cos(t), math.sin(t)
            rots.append(np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]))
        for tip in BIN_TIPS:
            for ax in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
                c_, s_ = math.cos(tip), math.sin(tip)
                K = np.array([[0.0, 0.0, ax[1]], [0.0, 0.0, -ax[0]], [-ax[1], ax[0], 0.0]])
                rots.append(np.eye(3) + s_ * K + (1 - c_) * K @ K)
        rots = np.array(rots)
        for ai, arm in enumerate(C.arms):
            s_i = sel[C.arm[sel] == ai]
            spots = spots_b.get(arm, ())
            if not len(s_i) or not len(spots):
                continue
            ch = chains[arm]
            # the held item's bottom from the TCP (upright): its middle is `height` below the grasp (minus)
            below = height / 2 + C.height[s_i]
            # grips that hold the item the same way (rotation, height in the hand, torso) drop the same way: one each
            key = np.concatenate([np.round(C.R[s_i].reshape(len(s_i), 9), 3), np.round(below, 2)[:, None],
                                  np.round(T[s_i], 3)], 1)
            _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
            inv = np.asarray(inv).reshape(-1)
            memo = self.__dict__.setdefault("_bin_memo", {})  # (this search's earlier chunks: the same holds)
            kb = [(arm, key[f].tobytes(), np.asarray(spots).round(3).tobytes()) for f in first]
            known = np.array([memo.get(k_) for k_ in kb], dtype=object)
            todo = np.flatnonzero([v is None for v in known])
            if not len(todo):
                out[s_i] = np.array(known, bool)[inv]
                continue
            first_all, first = first, first[todo]
            u = s_i[first]
            nu, nS = len(u), len(spots)
            reach_u = np.zeros(nu, bool)
            # the held rotation as it is first (most drops), then the other turns / tips for what didn't reach; each
            # phase every (grip, spot, rotation) at once: the release height, then the rise for those that reach it
            for rr in (rots[:1], rots[1:]):
                left = np.flatnonzero(~reach_u)
                if not len(left) or not len(rr):
                    continue
                nR, n_ = len(rr), len(left)
                Rt = np.einsum("rij,njk->nrik", rr, C.R[u[left]])  # (n_, nR, 3, 3)
                Rt = np.repeat(Rt[:, None], nS, 1).reshape(-1, 3, 3)
                sp = np.repeat(np.repeat(np.asarray(spots)[None], n_, 0)[:, :, None], nR, 2).reshape(-1, 3)
                b_ = np.repeat(below[first[left]], nS * nR)
                q0 = np.repeat(Q[u[left], 2], nS * nR, 0)
                Tk = np.repeat(T[u[left]], nS * nR, 0)
                # the item's bottom hangs `below` the hand along the turned / tipped item axis: a tipped hold puts the
                # hand that far beside the spot (SimSkills._release_at: tcp = spot + z - Rz @ off)
                up_k = np.tile(rr[:, :, 2], (n_ * nS, 1))  # (rows, 3): the item's axis per row
                tgt = sp + b_[:, None] * up_k
                tgt[:, 2] += BIN_LOW
                q, pe, re = ch.ik(tgt, Rt, q0, Tk, iters=40)
                good = np.flatnonzero(self._err(pe, re) <= 1.0)
                if len(good):
                    tgt = sp[good] + b_[good][:, None] * up_k[good]
                    tgt[:, 2] += BIN_RISE
                    _, pe2, re2 = ch.ik(tgt, Rt[good], q[good], Tk[good], iters=30)
                    good = good[self._err(pe2, re2) <= 1.0]
                reach_u[left[good // (nS * nR)]] = True
            for t_, v in zip(todo, reach_u):
                memo[kb[t_]] = bool(v)
                known[t_] = bool(v)
            out[s_i] = np.array(known, bool)[inv]
            del first_all
        return out

    def _margin(self, C: Candidates, sel, Q, T, chains, WP) -> np.ndarray:
        """Reach margin (m) per selected candidate: how much further out (away from its shoulder, level) all three
        waypoints still reach, in MARGIN_STEPS."""
        out = np.zeros(len(sel))
        for ai, arm in enumerate(C.arms):
            k = np.flatnonzero(C.arm[sel] == ai)
            if not len(k):
                continue
            i = sel[k]
            ch = chains[arm]
            Rb, pb, _ = ch.frames(ch.full(Q[i, 1], T[i]))
            sh = pb[:, 0, :2] if ch.nt == 0 else pb[:, ch.nt, :2]  # (the arm's first body: the shoulder)
            out_dir = WP[i, 1, :2] - sh
            out_dir /= np.maximum(np.linalg.norm(out_dir, axis=1, keepdims=True), 1e-6)
            alive = np.ones(len(i), bool)
            for step in MARGIN_STEPS:
                if not alive.any():
                    break
                j = np.flatnonzero(alive)
                good = np.ones(len(j), bool)
                for w in (0, 1, 2):
                    P = WP[i[j], w].copy()
                    P[:, :2] += step * out_dir[j]
                    _, pe, re = ch.ik(P, C.R[i[j]], Q[i[j], w], T[i[j]], iters=25)
                    good &= self._err(pe, re) <= 1.0
                out[k[j[good]]] = step
                alive[j[~good]] = False
        return out

    def _reaches_at(self, cb, height, width, iy, arms, chains, shoulders, footprint, lift, t_now) -> Optional[str]:
        """Does any grip sampled around the item at `cb` (base_link) reach (pre-grasp, grasp, lift; IK only)? The arm
        that does, else None."""
        C = sample(cb, height, width, iy, list(arms), shoulders, footprint)
        a_ = C.R[:, :, 2]
        WP = np.stack([C.grasp - PRE * a_, C.grasp, C.grasp + lift * np.array([0.0, 0.0, 1.0])], 1)
        for ai, arm in enumerate(C.arms):
            ch = chains[arm]
            sel = np.flatnonzero(C.arm == ai)
            sel = sel[(np.linalg.norm(WP[sel] - ch.shoulder(t_now), axis=2) <= ch.reach_max).all(1)]
            if not len(sel):
                continue
            T = np.repeat(t_now[None], len(sel), 0)
            qg, pe, re = self._solve(ch, WP[sel, 1], C.R[sel], T, ch.q_now[ch.nt:])
            good = np.flatnonzero(self._err(pe, re) <= 1.0)
            for w in (0, 2):
                if not len(good):
                    break
                _, pe2, re2 = ch.ik(WP[sel[good], w], C.R[sel[good]], qg[good], T[good], iters=40)
                good = good[self._err(pe2, re2) <= 1.0]
            if len(good):
                return arm
        return None

    def _move_closer_item(self, cb, height, width, iy, arms, chains, shoulders, footprint, lift, t_now
                          ) -> Optional[MoveCloser]:
        """No grip reaches the item: how far it must come toward the robot (or the robot toward it). Grips are sampled
        afresh around the item moved toward base_link's origin -- what a stand that much closer would offer -- in
        CLOSER_COARSE steps, then halved down to CLOSER_FINE. None when a grip reaches it where it is (IK alone): then
        it isn't the distance that stopped every grip, and 'move closer' would be wrong."""
        d0 = np.linalg.norm(cb[:2])
        to = -cb[:2] / max(d0, 1e-6)

        def at(s):
            c = np.array(cb, float)
            c[:2] += s * to
            return self._reaches_at(c, height, width, iy, arms, chains, shoulders, footprint, lift, t_now)

        if at(0.0) is not None:
            return None
        lo, hi, arm = 0.0, None, None
        for s in np.arange(CLOSER_COARSE, min(CLOSER_STEPS[-1], d0 - 0.25) + 1e-9, CLOSER_COARSE):
            a = at(float(s))
            if a is not None:
                hi, arm = float(s), a
                break
            lo = float(s)
        if hi is None:
            return MoveCloser("item", None)
        while hi - lo > CLOSER_FINE:
            mid = 0.5 * (lo + hi)
            a = at(mid)
            if a is not None:
                hi, arm = mid, a
            else:
                lo = mid
        return MoveCloser("item", round(hi, 3), arm, (float(to[0]), float(to[1])))

    def _move_closer(self, C, keep, err, WP, T, chains) -> Optional[MoveCloser]:
        """(Kept for a scene with no item frame at hand.) No grip reaches the item: the nearest misses re-solved with
        all three waypoints moved toward base_link's origin in CLOSER_STEPS; the first step at which one reaches."""
        cand = np.flatnonzero(keep) if keep.any() else np.arange(len(C))
        if not len(cand):
            return MoveCloser("item", None)
        worst = err[cand].max(1)
        cand = cand[np.argsort(worst)[:CLOSER_BEST]]
        for step in CLOSER_STEPS:
            for ai, arm in enumerate(C.arms):
                s = cand[C.arm[cand] == ai]
                if not len(s):
                    continue
                ch = chains[arm]
                g = WP[s, 1, :2]
                to = -g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)  # toward base_link's origin
                good = np.ones(len(s), bool)
                Qp = None
                for w in (1, 0, 2):
                    P = WP[s, w].copy()
                    P[:, :2] += step * to
                    q0 = np.repeat(ch.q_now[ch.nt:][None], len(s), 0) if Qp is None else Qp
                    q, pe, re = (self._solve(ch, P, C.R[s], T[s], ch.q_now[ch.nt:]) if Qp is None else
                                 ch.ik(P, C.R[s], q0, T[s], iters=30))
                    if Qp is None:
                        Qp = q
                    good &= self._err(pe, re) <= 1.0
                if good.any():
                    j = s[np.flatnonzero(good)[0]]
                    g0 = WP[j, 1, :2]
                    return MoveCloser("item", float(step), arm, tuple(map(float, -g0 / max(np.linalg.norm(g0), 1e-6))))
        return MoveCloser("item", None)

    def _bin_closer(self, C, cand_mask, Q, T, chains, spots_b, height) -> Optional[MoveCloser]:
        """The item reaches but the drop doesn't: how far the bin must come toward the robot (the drop spots moved
        toward base_link's origin in CLOSER_STEPS, re-solved from the grips' lifts)."""
        cand = np.flatnonzero(cand_mask)[:CLOSER_BEST]
        ok = np.zeros(len(C), bool)
        ok[cand] = True
        for step in CLOSER_STEPS:
            moved = {}
            for a, v in spots_b.items():
                moved[a] = []
                for sp in v:
                    q = sp.copy()
                    q[:2] += step * (-sp[:2] / max(np.linalg.norm(sp[:2]), 1e-6))
                    moved[a].append(q)
            got = self._bin_reach(C, ok, Q, T, chains, moved, height)
            if got.any():
                i = int(np.flatnonzero(got)[0])
                sp = spots_b[C.arms[C.arm[i]]][0]
                return MoveCloser("bin", float(step), C.arms[C.arm[i]],
                                  tuple(map(float, -sp[:2] / max(np.linalg.norm(sp[:2]), 1e-6))))
        return MoveCloser("bin", None)

    def _ghost(self, o, qpos, item, base_pose, center_world, grip, min_lift=None) -> Optional[str]:
        """The ghost gripper's sweep for one candidate (stance.clear_options; `min_lift`: a blocked straight lift cut
        to what clears, the candidate's lift waypoint set). None if it is clear, else "ghost" (why: _ghost_why)."""
        from roplay.motion.clearance import Clearance
        from roplay.motion.stance import clear_options

        gp, m = self.gp, self.gp.m
        cls = getattr(self, "_cl", None)
        if cls is None or cls[0] is not qpos:
            d = mujoco.MjData(m)
            d.qpos[:] = qpos
            mujoco.mj_kinematics(m, d)
            cls = self._cl = (qpos, {}, d, float(d.body(gp.profile.base_frame).xpos[2]))
        d, base_z = cls[2], cls[3]
        gw = round(o.open_m or grip, 4)
        key = (o.arm, gw, o.open_m is not None)
        cl = cls[1].get(key)
        if cl is None:
            cl = cls[1][key] = Clearance(m, d, gp.ghost(o.arm, gw, pads_only=o.open_m is not None), center_world)
        keep, why = clear_options([o], cl, base_pose, base_z, (item,), (), min_lift=min_lift)
        if not keep:
            self._ghost_why = why
            return "ghost"
        return None

    def _exact(self, o, q3, torso, qpos, item, base_pose, center_world, grip, ch) -> Optional[str]:
        """The planner's own checks for one candidate (exact, MuJoCo): the ghost gripper's sweep, the arm's gap at the
        three waypoints (ArmIK.min_gap: the IK's COLLISION_GAP, the item only for the pads from the grasp on), the
        unseen-space rule. None if it passes, else which failed."""
        from roplay.motion.ik import COLLISION_GAP, GAP_TOL
        from roplay.motion.stance import set_gripper

        gp, m = self.gp, self.gp.m
        if self._ghost(o, qpos, item, base_pose, center_world, grip) is not None:
            return "ghost"
        gw = round(o.open_m or grip, 4)
        ik = gp.iks[o.arm]
        saved = ik.cfg.q.copy()
        try:
            q2 = np.array(qpos, float)
            set_gripper(ik.m, q2, gp.profile, gp.profile.arms[o.arm].end_effector, gw)
            for n, v in zip(ch.torso_joints, torso):
                q2[ik.m.jnt_qposadr[ik.m.joint(n).id]] = v
            ik.sync(q2)
            for w in range(3):
                ik.set_joints(dict(zip(ch.arm_joints, map(float, q3[w]))))
                if ik.min_gap((item,) if w else ()) < COLLISION_GAP - GAP_TOL:
                    return "gap"
        finally:
            ik.cfg.update(saved)
        if gp.keepout is not None:
            qs = [dict(zip(ch.arm_joints, map(float, q3[w]))) for w in range(3)]
            q_from = dict(zip(ch.arm_joints, map(float, ch.q_now[ch.nt:])))
            q_at = np.array(qpos, float)  # (a waist-turned candidate: its arm poses on the turned torso)
            for n, v in zip(ch.torso_joints, torso):
                q_at[m.jnt_qposadr[m.joint(n).id]] = v
            if gp._unseen(o.arm, qs, q_at, q_from) is not None:
                return "unseen"
        return None

    def fall_back(self, plan) -> bool:
        """After a failed search plan: should the planner still try its hand-made families (stance.pick_options)?
        Yes, unless stage 1 showed nothing can reach (the item, or the bin with it held): that answer ('move closer')
        stands, fast. Otherwise the old families get their usual chance, so the search is never worse than before
        (a look whose candidates all failed a check stage 1 only approximates: the reach out of a parked arm
        through unseen space, the drop planner's collisions)."""
        rep = getattr(plan, "search", None) or {}
        if FALLBACK_OFF:
            return False
        return not rep.get("move_closer")

    # --- stage 2 -------------------------------------------------------------------------------------------
    def plan(self, qpos, item, center_world, height, width, item_yaw_world, base_pose, venue, torso_now, arm_q,
             arms, footprint, extents, lift, near, ride, avoid, only, fit, grip, pose_std=None, fit_notes=None):
        """Stage 1, then the planner's own checks (`GrabPlanner._verify`: the arm IK with collisions seeded from
        stage 1, the dry-run reach, the straight lines) on its best, in order; the first that passes is the plan."""
        from roplay.motion.stance import GrabPlan, Stance

        gp = self.gp
        touch = (item, *near)
        t0 = time.perf_counter()
        spots = getattr(self, "bin_spots", None)
        prop = self.propose(qpos, item, center_world, height, width, item_yaw_world, base_pose, arms, grip,
                            footprint=footprint, extents=extents, lift=lift, avoid=avoid, only=only,
                            torso_now=torso_now, fit=fit, kind=gp._kind, shape=gp._shape,
                            bin_spots=spots(qpos) if callable(spots) else spots)
        notes: List[str] = []
        if not prop.options:
            r = prop.report
            ex = r.get("exact") or {}
            if prop.move_closer is not None:
                why = prop.move_closer.say()
            elif ex and ex.get("fit_dropped") and ex.get("checked", 0) == 0 and \
                    any("need a closer look" in n for n in (fit_notes or [])):
                why = (f"need a closer look: the item's position is only known to +-{(pose_std or 0) * 1e3:.0f} mm, too "
                       f"loose for the fingers on every grip")
            elif r.get("sampled") and not r.get("gripper_clear"):
                why = (f"no grip's open gripper clears what's around it (the table, the items, the bin) at any of the "
                       f"{r['sampled']} grips sampled")
            else:  # (the counts by the report's own keys: 'ik_reach' / 'arm_clear' were never in it and read None)
                lz = r.get("lazy") or {}
                why = (f"no grip of {r.get('sampled', 0)} sampled reaches cleanly (gripper clear {r.get('gripper_clear')}, "
                       f"IK {r.get('ik_grasp')}, arm clear {lz.get('arm_clear')}, bin {r.get('bin_reach')}"
                       + (f", exact checks {r['exact']}" if 'exact' in r else "") + ")")
            plan = GrabPlan(False, None, None, None, grip, list(dict.fromkeys(fit_notes or []))[-6:] + [why])
            plan.search = r
            return plan
        torso_q = {j: float(qpos[gp.m.jnt_qposadr[gp.m.joint(j).id]]) for j in gp.chooser.torso_joints}
        cands = []
        for i, (o, seed, ln, sc) in enumerate(zip(prop.options, prop.seeds, prop.leans, prop.scores, strict=True)):
            cands.append(Stance(arm=o.arm, torso={**torso_q, **ln}, shift=(0.0, 0.0, 0.0), option=i, score=1.0,
                                com_margin=0.0, cost=sc, seed=seed, moved=any(abs(ln[j] - torso_q.get(j, ln[j])) > 1e-6
                                                                            for j in ln)))
        saved_held = {a: ik.held for a, ik in gp.iks.items()}
        for ik in gp.iks.values():
            ik.held = tuple(ik.held) + tuple(ride)
        try:
            plan = gp._verify(cands, prop.options, qpos, touch, grip, base_pose, venue, torso_now, arm_q, notes,
                              lambda i: None)
        finally:
            for a, ik in gp.iks.items():
                ik.held = saved_held[a]
        prop.report["stage2_ms"] = round((time.perf_counter() - t0) * 1e3 - prop.report["ms"]["total"], 1)
        prop.report["passed"] = plan.option.name if plan.ok else None
        plan.search = prop.report
        return plan


BIN_SPOT_MARGIN = 0.05  # m: the nearest drop spot is this far inside the opening's edge toward the robot


def hold_cost(m: mujoco.MjModel, item: str, C: "Candidates", centre_base) -> Tuple[np.ndarray, Dict]:
    """Per candidate: the twisting load the item's weight puts on the grip (about the line between the two pads) as a
    share of what the pads' friction resists, over the share of the sliding friction its weight leaves (W_HOLD's
    note). 0 for a grip line through the centre of mass. The item's mass and friction are the twin's (the scene's best
    guess, as the rehearsal holds it); the squeeze is the drive's most (roplay.motion.squeeze.drive). Also a summary
    for the search report. No such body (a test without a scene): zeros."""
    from roplay.motion.squeeze import G, LIFT_ACCEL_M_S2, drive
    from roplay.sim.g2_model import current_grip, grip_mu

    try:
        b = m.body(item).id
    except KeyError:
        return np.zeros(len(C)), {}
    mass = float(m.body_mass[b])
    geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
    mu = grip_mu(float(m.geom_friction[geoms[0], 0]) if geoms else None)
    _, most = drive()
    slip = mass * (G + LIFT_ACCEL_M_S2) / (2.0 * mu * most)
    left = max(1.0 - slip, HOLD_SLIP_FLOOR)
    twist_max = 2.0 * float(current_grip().pad_torsion) * most
    info = {"mass_kg": round(mass, 3), "slip_share": round(slip, 3), "twist_max_nm": round(twist_max, 3)}
    if not len(C):
        return np.zeros(0), info
    f = C.R[:, :, 1]
    r = np.asarray(centre_base, float)[None, :] - C.grasp
    d = np.linalg.norm(r - (r * f).sum(1)[:, None] * f, axis=1)  # the centre of mass off the grip line
    return mass * HOLD_ACCEL * d / max(twist_max, 1e-9) / left, info


def bin_spots_of(robot) -> Optional[Dict[str, List[np.ndarray]]]:
    """Drop spots (world) at a twin's bin opening for stage 1's drop check, per arm: its centre and toward that arm's
    shoulder, as `SimSkills.discard` lays them out (that one also knows the held item's size: this keeps
    BIN_SPOT_MARGIN). At the opening's height: a reach check only. The drop itself tries the same spots just above
    the bin's floor first (discard's deep spots, 12-12) and these after, so a grip that reaches these can always drop."""
    venue = getattr(robot, "venue", None)
    b = getattr(venue, "bin", None) if venue is not None else None
    if b is None:
        return None
    try:
        top = float(robot.d.site("bin_opening").xpos[2])
    except KeyError:
        top = float(b.z + b.size[2])
    m = robot.m
    out = {}
    for arm, spec in robot.profile.arms.items():
        sh = robot.d.xpos[int(m.jnt_bodyid[m.joint(spec.joints[0]).id])][:2]
        to = np.array([sh[0] - b.pose.x, sh[1] - b.pose.y])
        to /= max(np.linalg.norm(to), 1e-6)
        foot = b.size[:2] if getattr(b, "bottom", None) is None else [v - 2 * b.wall for v in b.bottom]
        hx, hy = foot[0] / 2 - BIN_SPOT_MARGIN, foot[1] / 2 - BIN_SPOT_MARGIN
        cb, sb = math.cos(b.pose.yaw), math.sin(b.pose.yaw)
        du, dv = cb * to[0] + sb * to[1], -sb * to[0] + cb * to[1]
        lims = [h / abs(c) for h, c in ((hx, du), (hy, dv)) if abs(c) > 1e-6]
        inner = max(0.0, min(lims)) if lims and hx > 0 and hy > 0 else 0.0
        out[arm] = [np.array([b.pose.x + k * to[0], b.pose.y + k * to[1], top]) for k in (inner, inner / 2, 0.0)]
    return out


__all__ = ["bin_spots_of", "ArmChain", "WorldField", "GraspSearch", "MoveCloser", "Proposal", "attach", "enabled", "lean_enabled", "waist_turns",
           "near_failed", "sample"]
