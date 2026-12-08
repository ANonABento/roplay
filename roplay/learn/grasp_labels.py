"""Labels for the offline grasp proposer (docs/research/grasp_proposer_warp_design.md). OFFLINE, TWIN ONLY.

For one look (a TabletopMeas, the robot's start joints, the item to pick) this runs the pick exactly as the rehearsal
sets it up (SimRobot + SimSkills + the gate's unseen space + the bin spots + the eyes' spread) up to the grasp search's
`plan`, and there, instead of planning, labels the whole grid:

- stage 1 as the runtime runs it (lazy, BIN_TARGET, top 12): its time, its kept grips in order (today's hand order);
- stage 1 on the full grid (the lazy stop off, the exact checks on every grip that passes the filter): per grip its
  features (arm, tilt, turn, roll, height, depth, top, the hand's pre-IK score) and where it dropped out
  (gripper / reach / grasp IK / waypoints / arm clear / unseen / bin / finger fit / exact checks), with the numbers
  each check computed (clearance, IK error, unseen margin, back-out);
- stage 2 (the planner's own `_verify`, unchanged) on every grip stage 1 keeps (up to `max_stage2`, in the hand's
  order) plus a sample of grips stage 1 dropped (`n_neg`: stage 1's false refusals, if any);
- nothing changes in the runtime: the label search is a subclass used only here, the module constants it lifts
  (BIN_TARGET) are put back after each call.

The physics hold label (close -> lift -> carry under the nominal and the pessimistic contact draws) is a second
pass (`pinned_segments` on the CPU, then roplay.sim.warp_grips.run_batch on the GPU), see
scripts/analysis/grasp_labels.py.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

# stage-1 outcome codes (where a grip dropped out; 0 = kept through the exact checks)
STAGES = ("kept", "gripper", "reach", "grasp_ik", "waypoints", "arm_clear", "unseen", "bin", "fit", "jump", "ghost",
          "gap", "exact_unseen", "not_reached")
S = {n: i for i, n in enumerate(STAGES)}
KINDS = ("can", "bottle", "paper cup", "cube", "sock roll", "other")


class _Done(BaseException):  # (past the skills' own error receipts)
    def __init__(self, rec):
        super().__init__("labelled")
        self.rec = rec


# ---------------------------------------------------------------------------------------------------------------
# scenes
# ---------------------------------------------------------------------------------------------------------------
def gen_scene(table: str, seed: int, sigma: Tuple[float, float] = (0.006, 0.018)):
    """A realistic-bench scene (roplay.orchestrator.realistic_twin: 5 kinds, size jitter, 1-2 clutter items, the bin
    moved), with the head's view of the table it was taken from (unseen space; demo_table has none: the 12-02 voice
    look at that table is used) and an eyes' position spread per item drawn from the robot days' range."""
    from roplay.orchestrator.realistic_twin import Realism
    from roplay.orchestrator.three_twin import TABLES
    from roplay.sim.tabletop import load

    meas, joints = Realism().scene(table, seed)
    src = load(TABLES[table][0])
    views = list(src.views or [])
    if not views:
        views = list(load(ROOT / "data/robot/a4/voice_1533/scene.yaml").views or [])
    rng = np.random.default_rng(91000 + seed + 977 * sorted(TABLES).index(table))
    items = []
    for it in meas.items:
        s = float(rng.uniform(*sigma))
        items.append(it.model_copy(update={"pose_std": [s, 0.05]}))
    meas = meas.model_copy(update={"items": items, "views": views})
    asked = [it.name for it in items[:3]]
    return meas, joints, asked


# the robot days' looks (scene files from the eyes): item, start joints file (None: the look's own view joints)
LOOKS = {
    "can_1208_155643": ("can_1208_155643/scene.yaml", "obj_8", None),
    "can_1208_155505": ("can_1208_155505/scene.yaml", "obj_7", None),
    "cube_1205": ("cube_1205/scene.yaml", "obj_4", None),
    "cube_right_1641": ("cube_right_1641/scene.yaml", "obj_2", "cube_right_1641/start_joints.json"),
    "cube_left_1446": ("cube_left_1305/scene_mirror_1446.yaml", "obj_4", "cube_left_1305/start_joints.json"),
}


def recorded_look(name: str):
    from roplay.sim.tabletop import load

    sf, item, jf = LOOKS[name]
    a1 = ROOT / "data/robot/a1"
    meas = load(a1 / sf)
    joints = json.loads((a1 / jf).read_text()) if jf else dict(meas.views[0].joints)
    return meas, joints, [item]


# ---------------------------------------------------------------------------------------------------------------
# the label search (offline only)
# ---------------------------------------------------------------------------------------------------------------
def _label_search_cls():
    from roplay.motion import grasp_search as gs

    class LabelSearch(gs.GraspSearch):
        """GraspSearch with its stage-1 arrays captured and plan() replaced by the labelling (offline)."""

        max_stage2 = 400
        n_neg = 8
        rng = np.random.default_rng(0)

        def _trace(self, rep, C, mask, stage, a=None, b=None, c=None):
            cap = getattr(self, "cap", None)
            if cap is None:
                return
            if stage == "gripper":
                cap.update(C=C, gclear=np.array(a, float))
            elif stage == "lazy":
                cap.update(ok=np.array(mask, bool), err=np.array(a, float), aclear=np.array(b, float),
                           unseen=np.array(c, float))

        def _waypoints(self, C, sub, Q, err, T, chains, WP):
            cap = getattr(self, "cap", None)
            if cap is not None:
                cap["Q"], cap["WP"] = Q, WP
                cap.setdefault("wp_ok", np.zeros(len(C), bool))
                cap.setdefault("checked", np.zeros(len(C), bool))
            m1 = super()._waypoints(C, sub, Q, err, T, chains, WP)
            if cap is not None:
                cap["checked"][sub] = True
                cap["wp_ok"][sub] = m1
            return m1

        def _bin_reach(self, C, ok, Q, T, chains, spots_b, height):
            got = super()._bin_reach(C, ok, Q, T, chains, spots_b, height)
            cap = getattr(self, "cap", None)
            if cap is not None:
                cap.setdefault("bin_checked", np.zeros(len(C), bool))
                cap["bin_checked"] |= np.asarray(ok, bool)
            return got

        def _exact_one(self, o, i, C, Q, T, chains, qpos, item, base_pose, center_world, grip, exact_rep):
            before = dict(exact_rep)
            q3 = super()._exact_one(o, i, C, Q, T, chains, qpos, item, base_pose, center_world, grip, exact_rep)
            cap = getattr(self, "cap", None)
            if cap is not None:
                why = None
                if q3 is None:
                    why = next((k for k in ("jump", "ghost", "gap", "unseen") if exact_rep.get(k, 0) > before.get(k, 0)),
                               "exact")
                cap.setdefault("exact", {})[int(i)] = (why, o, q3, bool(self._reach_unseen.get(i, False)))
            return q3

        def plan(self, qpos, item, center_world, height, width, item_yaw_world, base_pose, venue, torso_now, arm_q,
                 arms, footprint, extents, lift, near, ride, avoid, only, fit, grip, pose_std=None, fit_notes=None):
            if only is not None or getattr(self, "label_off", False):
                return super().plan(qpos, item, center_world, height, width, item_yaw_world, base_pose, venue,
                                    torso_now, arm_q, arms, footprint, extents, lift, near, ride, avoid, only, fit,
                                    grip, pose_std, fit_notes)
            rec = self.label(qpos, item, center_world, height, width, item_yaw_world, base_pose, venue, torso_now,
                             arm_q, arms, footprint, extents, lift, near, ride, avoid, fit, grip, pose_std)
            raise _Done(rec)

        # -----------------------------------------------------------------------------------------------
        def label(self, qpos, item, center_world, height, width, item_yaw_world, base_pose, venue, torso_now, arm_q,
                  arms, footprint, extents, lift, near, ride, avoid, fit, grip, pose_std):
            gp = self.gp
            spots = getattr(self, "bin_spots", None)
            spots = spots(qpos) if callable(spots) else spots
            kw = dict(footprint=footprint, extents=extents, lift=lift, avoid=avoid, torso_now=torso_now,
                      kind=gp._kind, shape=gp._shape, bin_spots=spots)
            fit_log: Dict[str, Optional[float]] = {}

            def fit_spy(opts):
                kept = fit(opts)
                kid = {id(o) for o in kept}
                for o in opts:
                    fit_log[o.name] = None
                for o in kept:
                    fit_log[o.name] = float(o.back_m)
                return [o for o in opts if id(o) in kid]

            rec: Dict = {"item": item, "kind": gp._kind, "shape": gp._shape, "pose_std": pose_std}
            # 1) stage 1 as the runtime runs it (today's order)
            self.cap = None
            t0 = time.perf_counter()
            prop_rt = self.propose(qpos, item, center_world, height, width, item_yaw_world, base_pose, arms, grip,
                                   fit=fit, **kw)
            rec["rt_stage1_s"] = time.perf_counter() - t0
            rec["rt_kept"] = [o.name for o in prop_rt.options]
            rec["rt_report"] = {k: v for k, v in prop_rt.report.items() if k in ("sampled", "gripper_clear", "in_reach",
                                                                                 "ik_grasp", "bin_reach", "lazy", "exact",
                                                                                 "ik_work", "ms")}
            rec["rt_move_closer"] = None if prop_rt.move_closer is None else prop_rt.move_closer.say()
            # 2) the full grid: no lazy stop, every kept grip through the exact checks
            self.cap = cap = {}
            bt = gs.BIN_TARGET
            gs.BIN_TARGET = 10 ** 9
            t0 = time.perf_counter()
            try:
                prop = self.propose(qpos, item, center_world, height, width, item_yaw_world, base_pose, arms, grip,
                                    fit=fit_spy, top_k=10 ** 6, **kw)
            finally:
                gs.BIN_TARGET = bt
                self.cap = None
            rec["full_stage1_s"] = time.perf_counter() - t0
            rec["full_report"] = {k: v for k, v in prop.report.items() if k in ("sampled", "gripper_clear", "in_reach",
                                                                                "ik_grasp", "bin_reach", "lazy", "exact",
                                                                                "ik_work", "ms")}
            C = cap.get("C")
            if C is None:  # nothing sampled
                rec["n"] = 0
                return rec
            n = len(C)
            # features in the item's frame (turn = heading of the approach off the bearing from the arm mount)
            d = __import__("mujoco").MjData(gp.m)
            d.qpos[:] = qpos
            __import__("mujoco").mj_kinematics(gp.m, d)
            base = gp.m.body(gp.profile.base_frame).id
            Rw, tw = d.xmat[base].reshape(3, 3), d.xpos[base]
            cb = (np.asarray(center_world, float) - tw) @ Rw
            bearing = math.atan2(cb[1] - gs.MOUNT_BASE[1], cb[0] - gs.MOUNT_BASE[0])
            a_ = C.R[:, :, 2]
            f_ = C.R[:, :, 1]
            heading = np.arctan2(a_[:, 1], a_[:, 0])
            turn = (heading - bearing + np.pi) % (2 * np.pi) - np.pi
            fturn = np.arctan2(f_[:, 1], f_[:, 0]) - bearing
            iy = None if item_yaw_world is None else item_yaw_world - base_pose[2]
            depth = np.array([float(mm.group(1)) / 1e3 if nm.startswith("side") and (mm := re.search(r"d(\d+)", nm[4:]))
                              else 0.0 for nm in C.names])
            # the hand's pre-IK score (first_score with no IK; the grip prior is off in these runs)
            gclear = cap["gclear"]
            pre = gs.W_CLEAR * np.minimum(gclear, gs.CLEAR_CAP) / gs.CLEAR_CAP
            if iy is None:
                pre -= np.where(C.top, gs.W_TOP_ROUND, gs.W_TILT_ROUND * (np.minimum(C.tilt, 60.0) / 50.0) ** 2)
            if height > 0:
                pre -= np.where(C.top, 0.0, gs.W_HEIGHT * C.height / max(height / 2, 1e-3))
            pre -= gs.LEAN_COST * (C.lean > 0)
            # where each grip dropped out
            from roplay.motion.ik import COLLISION_GAP

            err = cap.get("err", np.full((n, 3), np.inf))
            aclear = cap.get("aclear", np.full(n, np.inf))
            unseen = cap.get("unseen", np.full(n, np.inf))
            ok = cap.get("ok", np.zeros(n, bool))
            wp_ok = cap.get("wp_ok", np.zeros(n, bool))
            checked = cap.get("checked", np.zeros(n, bool))
            in_reach_grip = gclear >= COLLISION_GAP - gs.FIELD_SLACK
            out = np.full(n, S["not_reached"], np.int8)
            grasp_ok = err[:, 1] <= 1.0
            ko = gp.keepout is not None
            arm_ok = aclear >= COLLISION_GAP - gs.FIELD_SLACK
            uns_ok = (unseen >= -gs.KEEPOUT_SLACK) if ko else np.ones(n, bool)
            out[~in_reach_grip] = S["gripper"]
            m_ = in_reach_grip & ~np.isfinite(err[:, 1])
            out[m_] = S["reach"]  # (too far for the arm: no IK solved)
            m_ = in_reach_grip & np.isfinite(err[:, 1]) & ~grasp_ok
            out[m_] = S["grasp_ik"]
            m_ = grasp_ok & checked & ~wp_ok
            out[m_] = S["waypoints"]
            m_ = grasp_ok & wp_ok & ~arm_ok
            out[m_] = S["arm_clear"]
            m_ = grasp_ok & wp_ok & arm_ok & ~uns_ok
            out[m_] = S["unseen"]
            m_ = grasp_ok & wp_ok & arm_ok & uns_ok & ~ok
            out[m_] = S["bin"]
            exact = cap.get("exact", {})
            back = np.full(n, np.nan)
            reach_unseen = np.zeros(n, bool)
            names_full = [f"{C.arms[C.arm[i]][0]}:{C.names[i]}" for i in range(n)]
            for i in np.flatnonzero(ok):
                b = fit_log.get(names_full[i], "missing")
                if b is None:
                    out[i] = S["fit"]
                    continue
                if b != "missing":
                    back[i] = b
                e = exact.get(int(i))
                if e is None:
                    out[i] = S["not_reached"]  # (never reached the exact checks)
                    continue
                why, o, q3, ru = e
                reach_unseen[i] = ru
                out[i] = S["kept"] if why is None else S.get({"unseen": "exact_unseen"}.get(why, why), S["not_reached"])
            rec.update(n=n, names=names_full, arm=np.array([C.arms[a][0] == "r" for a in C.arm], np.int8),
                       tilt=C.tilt.astype(np.float32), top=C.top.astype(np.int8), height=C.height.astype(np.float32),
                       lean=C.lean.astype(np.int8), turn=turn.astype(np.float32), fturn=fturn.astype(np.float32),
                       depth=depth.astype(np.float32), roll=np.array([nm.endswith("~") for nm in C.names], np.int8),
                       gclear=gclear.astype(np.float32), err=err.astype(np.float32), aclear=aclear.astype(np.float32),
                       unseen=unseen.astype(np.float32), back=back.astype(np.float32),
                       reach_unseen=reach_unseen.astype(np.int8), stage1=out, pre_score=pre.astype(np.float32),
                       grasp_b=C.grasp.astype(np.float32), approach_b=a_.astype(np.float32),
                       finger_b=f_.astype(np.float32), center_b=cb.astype(np.float32), bearing=bearing)
            # 3) stage 2 (_verify, unchanged) on the kept grips in the hand's order, then a negative sample
            kept_opts = list(prop.options)
            kept_idx = [names_full.index(o.name) for o in kept_opts]
            rec["hand_order"] = kept_idx  # (stage 2's order today: the hand's final score, the planner's sort)
            seeds = list(prop.seeds)
            leans = list(prop.leans)
            todo = list(zip(kept_idx, kept_opts, seeds, leans))[:self.max_stage2]
            # the runtime's own top 12 are in the full set (the same grid); a negative sample from stage 1's refusals
            # (rebuilt as stage 1 builds options: the finger fit decides their opening)
            from roplay.motion.stance import GripOption, Waypoint

            neg_pool = [i for i in range(n) if out[i] not in (S["kept"], S["gripper"], S["reach"])]
            if neg_pool and self.n_neg:
                pick = self.rng.choice(neg_pool, size=min(self.n_neg, len(neg_pool)), replace=False)
                for i in pick:
                    arm = C.arms[C.arm[i]]
                    Rb_ = C.R[i]
                    WP = cap["WP"][i] if "WP" in cap else None
                    if WP is None:
                        continue
                    o = GripOption(waypoints=[Waypoint(WP[w].copy(), Rb_[:, 2].copy(), 15.0) for w in range(3)],
                                   name=names_full[i], arm=arm, finger=Rb_[:, 1].copy(), width=width)
                    kept = fit([o])
                    if not kept:
                        continue
                    todo.append((int(i), kept[0], None, {}))
            s2 = np.full(n, -1, np.int8)  # -1 unknown, 0 refused, 1 passed
            s2_why: Dict[int, str] = {}
            s2_ms = np.full(n, np.nan, np.float32)
            from roplay.motion.stance import Stance

            torso_q = {j: float(qpos[gp.m.jnt_qposadr[gp.m.joint(j).id]]) for j in gp.chooser.torso_joints}
            saved_held = {a: ik.held for a, ik in gp.iks.items()}
            for ik in gp.iks.values():
                ik.held = tuple(ik.held) + tuple(ride)
            touch = (item, *near)
            t_s2 = time.perf_counter()
            try:
                for i, o, seed, ln in todo:
                    cand = Stance(arm=o.arm, torso={**torso_q, **(ln or {})}, shift=(0.0, 0.0, 0.0), option=0, score=1.0,
                                  com_margin=0.0, cost=0.0, seed=seed,
                                  moved=any(abs(v - torso_q.get(j, v)) > 1e-6 for j, v in (ln or {}).items()))
                    notes: List[str] = []
                    t1 = time.perf_counter()
                    try:
                        plan = gp._verify([cand], [o], qpos, touch, grip, base_pose, venue, torso_now, arm_q, notes,
                                          lambda k: None)
                        s2[i] = 1 if plan.ok else 0
                        s2_why[int(i)] = "" if plan.ok else "; ".join(notes)[-300:]
                    except Exception as e:  # noqa: BLE001 -- a label, not a crash
                        s2[i] = 0
                        s2_why[int(i)] = f"error: {type(e).__name__}: {e}"[:300]
                    s2_ms[i] = (time.perf_counter() - t1) * 1e3
            finally:
                for a, ik in gp.iks.items():
                    ik.held = saved_held[a]
            rec["stage2_s"] = time.perf_counter() - t_s2
            rec["stage2_n"] = len(todo)
            rec.update(stage2=s2, stage2_ms=s2_ms, stage2_why=s2_why, neg_idx=[int(t[0]) for t in todo[len(kept_idx[:self.max_stage2]):]])
            return rec

    return LabelSearch


def label_look(meas, joints, item: str, arms: Optional[Sequence[str]] = None, max_stage2: int = 400, n_neg: int = 8,
               seed: int = 0) -> Dict:
    """Stage-1 and stage-2 labels for `item` in one look, set up as roplay.sim.rehearse.rehearse sets up its twin."""
    os.environ.setdefault("ROPLAY_REHEARSAL_PAR", "0")
    from roplay.motion.grasp_search import bin_spots_of
    from roplay.sim.gate import ClearanceGate
    from roplay.sim.rehearse import _keepout
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import pose_stds, to_scene

    t0 = time.perf_counter()
    scene = to_scene(meas)
    r = SimRobot(scene=scene, start_joints=joints, sensor_noise=False)
    sk = SimSkills(r, stationary=True, allow_torso=False, arms=arms)
    t_ko = time.perf_counter()
    ko = _keepout(meas, r)
    t_ko = time.perf_counter() - t_ko
    gate = ClearanceGate(r, item=item, stage=lambda: "", held=lambda: None, keepout=ko)
    sk.gp.keepout = gate.keepout
    LS = _label_search_cls()
    ls = LS(sk.gp)
    ls.max_stage2, ls.n_neg, ls.rng = max_stage2, n_neg, np.random.default_rng(seed)
    ls.bin_spots = bin_spots_of(r)
    sk.gp.search = ls
    sk.gp.prior = None
    sk.pose_std = dict(pose_stds(meas))
    sk.at = "table"
    t_setup = time.perf_counter() - t0
    rec: Dict = {"item": item, "status": "no_plan"}
    t1 = time.perf_counter()
    try:
        _, objs = sk.look("table")
        obj = next((x for x in objs if x.object_id == item), None)
        if obj is None:
            rec["status"] = "not_seen"
        else:
            res = sk.pick(obj)
            rec["status"] = f"pick_returned:{res.status}:{(res.say or '')[:200]}"
    except _Done as e:
        rec = e.rec
        rec["status"] = "ok"
    rec["setup_s"] = t_setup
    rec["keepout_s"] = t_ko
    rec["look_pick_s"] = time.perf_counter() - t1
    it = next((x for x in meas.items if x.name == item), None)
    if it is not None:
        rec["item_meas"] = {"kind": it.kind, "shape": it.shape, "dims": list(it.dims), "x": it.x, "y": it.y,
                            "yaw": it.yaw, "sigma": float(it.pose_std[0]) if it.pose_std else 0.0}
        others = [o for o in meas.items if o.name != item]
        rec["clutter_min_m"] = min((math.hypot(o.x - it.x, o.y - it.y) for o in others), default=9.0)
        rec["n_items"] = len(meas.items)
    if meas.bin is not None:
        rec["bin"] = [meas.bin.x, meas.bin.y]
    rec["has_keepout"] = ko is not None
    return rec


# ---------------------------------------------------------------------------------------------------------------
# physics: the grip's close -> lift -> carry recorded from a pinned CPU rehearsal (the rehearsal's own verdict too)
# ---------------------------------------------------------------------------------------------------------------
def pinned_rehearsal(meas, joints, item: str, grip: str) -> Tuple[Optional[object], Dict]:
    """The full CPU rehearsal (roplay.sim.rehearse.rehearse: pick + drop into the bin, the gate, unchanged physics)
    with the pick pinned to `grip` (SimSkills.only_grip); its close -> lift -> carry recorded (grip_draws.Segment).
    Returns (segment or None, the rehearsal's verdict)."""
    from roplay.sim import grip_draws, rehearse as R
    from roplay.sim.skills import SimSkills

    got: List = []
    Base = grip_draws.SegmentRecorder

    class Rec(Base):  # noqa: D401 -- keeps the recorder the rehearsal makes
        def attach(self):
            got.append(self)
            return super().attach()

    o_init = SimSkills.__init__

    def init(self, *a, **k):
        o_init(self, *a, **k)
        self.only_grip = grip

    grip_draws.SegmentRecorder, SimSkills.__init__ = Rec, init
    t0 = time.perf_counter()
    try:
        out = R.rehearse(meas, item, joints, arms=["right" if grip.startswith("r:") else "left"], prior=False,
                         draws=(R.default_draw(),), merge_lift=False)
    finally:
        grip_draws.SegmentRecorder, SimSkills.__init__ = Base, o_init
    wall = time.perf_counter() - t0
    seg = got[0].segment() if got else None
    pick = out.get("pick") or {}
    why = str(out.get("why") or "")
    say = str(pick.get("say") or "")
    txt = (why + " " + say).lower()
    lost = any(w in txt for w in ("slipped", "dropped", "lost", "missed"))
    v = {"grip": grip, "ok": bool(out.get("ok")), "why": why[:300], "pick": pick.get("status"), "say": say[:200],
         "grip_used": (pick.get("data") or {}).get("grip"), "drop": (out.get("drop") or {}).get("status"),
         "lost_text": lost, "wall_s": wall, "t_sim_s": out.get("t_sim_s"), "timing": out.get("timing"),
         "grip_draws": out.get("grip_draws"), "segment": seg is not None,
         "seg_steps": None if seg is None else len(seg.ctrl)}
    return seg, v
