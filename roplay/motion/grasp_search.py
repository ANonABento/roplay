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
import hashlib  # noqa: F401 -- (re-exported, as are the other imports marked so: this file was one module once)
import math
import os
import re as re  # (re-exported, in the form that says so: the solves' local `re` is a rotation error)
import time
from dataclasses import dataclass, field  # noqa: F401
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import mujoco
import numpy as np

from roplay.motion.shared import RULE_MARGIN_RAD  # noqa: F401

# The rest of what was this one file, in modules beside it (moved as they were; every name still importable from here):
from roplay.motion.grasp_search_common import (BACK_REF, BIN_TARGET, CLEAR_CAP, EXACT_M, FALLBACK_OFF, FIELD_SLACK,
                                               GRASP_CHUNK, IK_WORK, KEEPOUT_SLACK, LAZY_CHUNK, LEAN_COST, LEAN_YAWS,
                                               LIMIT_MARGIN, MARGIN_M, MARGIN_STEPS, PRE, RESTART_SEED, RESTARTS,
                                               TOP_K, W_BACK, W_CLEAR, W_HEIGHT, W_HOLD, W_LIMIT, W_MARGIN,
                                               W_NATURAL, W_PRIOR, W_TILT_ROUND, W_TOP_ROUND)
from roplay.motion.grasp_search_common import (ALONG_ITERS, ALONG_STEPS, BIN_CHUNK, BIN_LOW, BIN_RISE,  # noqa: F401
                                               BIN_TIPS, BIN_TURNS, BOX_FACE_MAX_DEG, CHAIN_JUMP, CLOSER_BEST,
                                               CLOSER_COARSE, CLOSER_FINE, CLOSER_STEPS, DEEP_MAX_TILT, ELBOW_GAIN,
                                               FIELD_RES, GROUP_GIVE_UP, GROUP_ITERS, HEIGHT_LEVELS, HOLD_ACCEL,
                                               HOLD_SLIP_FLOOR, IK_DAMP, IK_ITERS, MOUNT_BASE, NULL_GAIN, POINT_STEP,
                                               REACH_SAMPLES, ROT_W, ROW_MEMO, SIDE_DEPTHS, SIDE_TILTS_DEG,
                                               SIDE_TOP_MIN, SIDE_TURNS_DEG, STALL_EVERY, STALL_FAR, STALL_GAIN,
                                               STEP_MAX, TOP_DEPTHS, _TOP_OLD, TOP_TURNS_DEG, row_memo_on,
                                               _side_tilt_max)
from roplay.motion.grasp_search_chain import ArmChain
from roplay.motion.grasp_search_chain import _Sink, _quat_mat, _rot_axis, _rotvec  # noqa: F401
from roplay.motion.grasp_search_field import _field_for, _item_sdf
from roplay.motion.grasp_search_field import _FIELDS, WorldField  # noqa: F401
from roplay.motion.grasp_search_candidates import hold_cost, _legacy, near_failed, sample
from roplay.motion.grasp_search_candidates import (ONLY_HEIGHT_TOL, _PARSE, Candidates, _family,  # noqa: F401
                                                   _frame, only_match)
from roplay.motion.grasp_search_results import Proposal
from roplay.motion.grasp_search_results import (REPORT_LIST_MAX, MoveCloser, RehearsedGrip, only_name,  # noqa: F401
                                                report_brief)
from roplay.motion.grasp_search_clear import ClearMixin
from roplay.motion.grasp_search_solve import SolveMixin
from roplay.motion.grasp_search_exact import ExactMixin
from roplay.motion.grasp_search_bin import BinMixin
from roplay.motion.grasp_search_bin import BIN_SPOT_MARGIN, bin_spots_of  # noqa: F401
from roplay.motion.grasp_search_closer import CloserMixin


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
# The search
# =========================================================================================================
class GraspSearch(ClearMixin, SolveMixin, ExactMixin, BinMixin, CloserMixin):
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
        self._tilt: Optional[Tuple[np.ndarray, np.ndarray]] = None  # the item's tilt (base_link, world), propose's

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
        from roplay.motion.stance import GripOption, Waypoint, item_frame, model_joint_names  # noqa: F401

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
        # standing on a tilted top (GrabPlanner.plan's item_up): the item's own frame, base_link and world; its up is
        # the lift's direction (it slides out along its neighbours' sides, as it stands); level: None, as before
        tilt_b, self._tilt, up_item = item_frame(gp, Rw)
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
                   lean_tags=tags, item_tilt=tilt_b)
        rep["sampled"] = len(C)
        if only is not None:  # a real run of the grip a rehearsal passed with: exactly it, unfiltered (stage 2 checks it)
            return self._only(C, only, cb, lift, chains, leans, width, fit, rep, t0, up_item)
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
        WP = np.stack([C.grasp - PRE * a_, C.grasp, C.grasp + lift * up_item], 1)  # (N, 3, 3) base_link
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
                    gap = np.minimum(gap, _item_sdf(Pworld, center_world, ext, item_yaw_world,
                                                    None if self._tilt is None else self._tilt[1]).min(1) - 0.0)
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


__all__ = ["bin_spots_of", "ArmChain", "WorldField", "GraspSearch", "MoveCloser", "Proposal", "attach", "enabled", "lean_enabled", "waist_turns",
           "near_failed", "sample"]
