"""cuRobo before the skills (step 4): the split rehearsal's free-space legs planned by the cuRobo service
*first*, so the skills stream cuRobo's path and plan themselves only when it has none (or our checks refuse
it). Behind the existing flags: only with split on and this planner passed (`rehearse(split=..., planner=
ServiceLegs())`); without the service every leg is today's (each ask fails fast and falls through).

    from roplay.sim.curobo_legs import ServiceLegs
    legs = ServiceLegs()                                     # connects to roplay.sim.curobo_service
    out = rehearse_grips(meas, item, joints, split=True, planner=legs)
    legs.asks                                                # every ask: where from, cuRobo's word, ours, times

Where it plans (each one arm, the torso and the other arm still; a holding arm never: the carry stays today's):
- the pick's reach, in grip choice (GrabPlanner._reach_miss: the dry run of the reach for each candidate) and in
  the grab itself (grab(): the same start and goal, the path grip choice accepted) -- in place of the hand line
  (line_reach: an IK solve per cm), the straight joint move and the RRT;
- the retreat after the drop (SimSkills._retreat_path) -- in place of the hand line home;
- every call of today's RRT joint planner (jointplan.plan_joint_path, after its straight-line check: the reach
  around an obstacle, the planned way home, bringing a free arm in), through plan_joint_path's hook.

The checks a cuRobo path must pass, each the one the path it replaces passes today:
- the servo's own position rule on every sample (CuroboLegs.plan_arm: safe ranges, the wrist rule);
- every pose EDGE_STEP apart clear of everything by the planners' gap on the IKs' own models, less where an end
  itself is closer (jointplan.path_clear / plan_joint_path's edge(): the RRT's rule), the caller's own `valid`;
- for the reach and the retreat: the gate's unseen-space rule (GrabPlanner._unseen, as for every grip's reach);
- before the grab streams the reach: our trajectory gate on its samples (TrajectoryGate trial: snapshot, check,
  restore), the rule the split rehearsal then applies to the leg as it ran.
Our gate judges every leg as it ran, as in every split rehearsal; this planner never touches it otherwise.
"""

from __future__ import annotations

import time
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from roplay.sim.curobo_service import CuroboLegs, ServiceCfg

SUB_STEP = 0.04  # rad: cuRobo's dense samples (10 ms) thinned to waypoints this far apart (largest joint): the
#                  streamed path is the polyline through them, and that polyline is what the checks see
CACHE_TOL = 2e-3  # rad: a reach asked again from within this of an accepted one's start reuses its path
RANK_MISS = 0.01  # m: grip ranking: cuRobo's best IK this far off a waypoint = out of reach (ranked last)
RANK_ROT = 0.1  # cuRobo's rotation error (its own measure) past which the same


def thin(Q: np.ndarray, step: float = SUB_STEP) -> np.ndarray:
    """Waypoints along a dense path: the first, every sample once the largest joint has moved `step` since the
    last kept one, the last."""
    keep = [0]
    for k in range(1, len(Q) - 1):
        if float(np.abs(Q[k] - Q[keep[-1]]).max()) >= step:
            keep.append(k)
    keep.append(len(Q) - 1)
    return Q[keep]


class ServiceLegs(CuroboLegs):
    """The split rehearsal's planner, planning before the skills (see the module doc). Its SplitRun hooks only
    keep the books (no leg is replaced after the fact). Thread: the rehearsal's own."""

    fallback = True

    def __init__(self, client=None, cfg: ServiceCfg = ServiceCfg(), end_fix: float = 0.01, log=None,
                 reach: bool = True, retreat: bool = True, rrt: bool = True, gate_trial: bool = True,
                 memo: bool = True, rank: bool = True):
        super().__init__(client, cfg, end_fix, log)
        self.use = {"reach": reach, "retreat": retreat, "rrt": rrt, "rank": rank}
        self.ranks: List[Dict] = []  # every grip ranking: the order before / after, cuRobo's word per grip
        self.gate_trial = gate_trial
        # one planner per look: what its tries share (the same scene, item and grips): the finger fits
        # (GrabPlanner.fit_memo) and the unseen space (keepout_for). Pure functions of their inputs: a hit is the
        # same answer as computing it again
        self.memo = memo
        self._fit_memo: Dict = {}
        self._ko: Dict = {}
        self._put_thread = None
        self.puts: List[Dict] = []
        self.asks: List[Dict] = []  # every ask (where, outcome, times)
        self._reach: Dict[Tuple, Optional[List[Dict[str, float]]]] = {}  # this run's reaches asked: path or None
        self._failed: set = set()  # this run's (arm, start, goal) cuRobo had no acceptable path for: not asked again
        self._gp = None
        self._robot = None

    # --- SplitRun's hooks -----------------------------------------------------------------------------------
    def bind(self, sr) -> None:
        super().bind(sr)
        from roplay.motion import jointplan

        self._reach, self._failed = {}, set()
        self._robot, self._gp = sr.r, sr.sk.gp
        sr.r.leg_planner = self
        sr.sk.gp.leg_planner = self
        sr.sk.leg_planner = self
        if self.memo:
            sr.sk.gp.fit_memo = self._fit_memo
        jointplan.set_hook(self._rrt_hook if self.use["rrt"] else None)
        self._put_voxel_early()

    def _put_voxel_early(self) -> None:
        """The look's unseen-space grid to the service now, on a connection of its own, so the service builds its
        ESDF (~0.7 s) while the rehearsal looks and chooses a grip; the first plan waits for it (_join_put)."""
        from roplay.sim.curobo_service import Client

        c = self.client
        key = self.voxel_key
        if key is None or key in c.sent_voxel or not isinstance(c, Client) or self._put_thread is not None:
            return
        import threading

        msg = {"op": "put", "mesh": {}, "voxel": {key: self._voxel_msg()}}
        box: Dict = {}

        def put():
            t0 = time.perf_counter()
            c2 = Client(c.path, c.timeout)
            try:
                r = c2.send(msg)
                box["ok"] = bool(r and r.get("ok"))
                box["ms"] = r.get("ms") if r else None
            finally:
                c2.close()
                box["wall_ms"] = round((time.perf_counter() - t0) * 1e3, 1)

        self._put_thread = (threading.Thread(target=put, daemon=True), key, box)
        self._put_thread[0].start()

    def _join_put(self) -> None:
        if self._put_thread is None:
            return
        th, key, box = self._put_thread
        t0 = time.perf_counter()
        th.join()
        self._put_thread = None
        if box.get("ok"):
            self.client.sent_voxel.add(key)
        self.puts.append({"look": self.look, "run": self.run, "wait_ms": round((time.perf_counter() - t0) * 1e3, 1),
                          **box})

    def plan_arm(self, *a, **kw):
        self._join_put()
        return super().plan_arm(*a, **kw)

    def keepout_for(self, meas, r, build):
        """The look's unseen space, built once and kept for its next tries (rehearse(): same scene, same grid)."""
        if not self.memo:
            return build(meas, r)
        hit = self._ko.get(id(meas))
        if hit is None or hit[0] is not meas:
            hit = self._ko[id(meas)] = (meas, build(meas, r))
        return hit[1]

    def unbind(self, sr=None) -> None:
        from roplay.motion import jointplan

        jointplan.set_hook(None)
        for o in (self._robot, self._gp, getattr(sr, "sk", None)):
            if o is not None and getattr(o, "leg_planner", None) is self:
                o.leg_planner = None
        if self._gp is not None and getattr(self._gp, "fit_memo", None) is self._fit_memo:
            self._gp.fit_memo = None
        self._join_put()
        self._robot = self._gp = None

    def __call__(self, leg) -> None:
        """At a leg's end: nothing to replace (the skills already ran cuRobo's path, or today's); the books."""
        rec = {"look": self.look, "run": self.run, "stage": leg.stage, "t_sim": round(leg.t0, 2),
               "skills_samples": len(leg.samples),
               "skills_s": round(leg.samples[-1][0] - leg.samples[0][0], 3) if leg.samples else 0.0}
        self.records.append(rec)
        return None

    def judged(self, leg) -> None:
        if self.records:
            self.records[-1]["gate_ok"] = bool(leg.check.get("ok"))

    # --- the asks -------------------------------------------------------------------------------------------
    def _mine(self, iks) -> bool:
        """Only this rehearsal's planner (its own IKs): a stale hook never plans for anything else."""
        gp = self._gp
        return gp is not None and any(ik is mine for ik in iks.values() for mine in gp.iks.values())

    def _one_arm(self, iks, names: Sequence[str], a: np.ndarray, b: np.ndarray) -> Optional[str]:
        """The one arm that moves from a to b (names), when nothing else does and it holds nothing; else None."""
        P = self.sr.r.profile
        moving = {n for n, x, y in zip(names, a, b) if abs(float(y) - float(x)) > 1e-9}
        for arm, sp in P.arms.items():
            if moving and moving <= set(sp.joints) and all(j in names for j in sp.joints):
                ik = iks.get(arm)
                if ik is None or tuple(ik.held):
                    return None
                return arm
        return None

    def _ask(self, where: str, arm: str, qpos: np.ndarray, start: Mapping[str, float], goal: Mapping[str, float],
             mode: str) -> Tuple[Optional[np.ndarray], Dict]:
        """cuRobo's dense plan (rows: the arm's joints) start -> goal in twin state qpos, or None; and the ask's
        record (appended to self.asks)."""
        import mujoco

        t0 = time.perf_counter()
        sr = self.sr
        m, P = sr.r.m, sr.r.profile
        joints = list(P.arms[arm].joints)
        rec: Dict = {"look": self.look, "run": self.run, "where": where, "arm": arm}
        self.asks.append(rec)
        d = mujoco.MjData(m)
        d.qpos[:] = qpos
        mujoco.mj_kinematics(m, d)
        try:
            Q, _dt = self.plan_arm(m, P, d, arm, [start[j] for j in joints], [goal[j] for j in joints], mode, None, rec,
                                   stage=where)
        except Exception as e:  # noqa: BLE001 -- the planner can only ever fall back, never break a rehearsal
            rec["curobo"] = f"error {type(e).__name__}: {e}"
            Q = None
        if Q is not None:
            rec["curobo"] = "planned"
            rec["samples"] = len(Q)
        rec["client_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
        return Q, rec

    def _accept(self, rec: Dict, iks, names: Sequence[str], W: np.ndarray, qpos, ignore=(), valid=None,
                gap: Optional[float] = None) -> bool:
        """The RRT's own rule on the thinned path (jointplan.path_clear); the outcome in rec."""
        from roplay.motion.jointplan import GAP, path_clear

        t0 = time.perf_counter()
        why = path_clear(iks, [dict(zip(names, map(float, w))) for w in W], qpos, GAP if gap is None else gap, valid,
                         ignore, self.sr.r.profile)
        rec["check_ms"] = round(rec.get("check_ms", 0.0) + (time.perf_counter() - t0) * 1e3, 2)
        if why is not None:
            rec["ours"] = f"refused: {why}"
            return False
        rec["ours"] = "pass"
        return True

    # --- the RRT's first try (jointplan.plan_joint_path) ---
    def _rrt_hook(self, iks, names, a, b, edge, lo, hi, sync_qpos, ignore, valid):
        if not self._mine(iks) or self.sr is None:
            return None
        arm = self._one_arm(iks, names, a, b)
        if arm is None:
            return None
        P = self.sr.r.profile
        joints = list(P.arms[arm].joints)
        qpos = np.array(sync_qpos if sync_qpos is not None else self.sr.r.d.qpos, float)
        A, B = dict(zip(names, map(float, a))), dict(zip(names, map(float, b)))
        fk = self._fkey(arm, A, B)
        if fk in self._failed:
            return None
        Q, rec = self._ask("rrt", arm, qpos, A, B, self._mode_now())
        if Q is None:
            self._failed.add(fk)
            return None
        W = thin(Q)
        rows = []
        for w in W:  # the whole pose (the still joints where they are)
            x = np.array(a, float).copy()
            for j, v in zip(joints, w):
                x[names.index(j)] = v
            rows.append(x)
        rows[0], rows[-1] = np.array(a, float), np.array(b, float)
        t0 = time.perf_counter()
        R = np.array(rows)
        ok = not ((R < lo - 1e-9).any() or (R > hi + 1e-9).any()) and all(edge(x, y) for x, y in zip(rows[:-1], rows[1:]))
        rec["check_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
        rec["ours"] = "pass" if ok else "refused: the RRT's own rule (edge / safe range)"
        rec["waypoints"] = len(rows)
        if not ok:
            self._failed.add(fk)
            return None
        rec["used"] = "in place of the RRT"
        return rows

    def _fkey(self, arm: str, a: Mapping[str, float], b: Mapping[str, float]) -> Tuple:
        js = self.sr.r.profile.arms[arm].joints
        return arm, tuple(round(float(a[j]), 4) for j in js), tuple(round(float(b[j]), 4) for j in js)

    def _mode_now(self) -> str:
        """What the picked item is to the world now: before the grasp it's on the table ("reach": shrunk by the
        gap, our checks hold it to the full gap); after the release it's dropped ("drop", ours ignore it as the
        skills do); in the hand: not planned here."""
        if getattr(self.sr.sk, "held", None) is None and not self.sr.gate.released:
            return "reach"
        return "drop" if self.cfg.released_item == "drop" else "keep"

    # --- the pick's reach (grip choice's dry run and the grab) ---
    def _unseen(self, arm: str, path, qpos, q_from) -> Optional[str]:
        """The gate's unseen-space rule on the arm's way (GrabPlanner._unseen, as for every grip's reach)."""
        gp = self._gp
        return gp._unseen(arm, path, qpos, q_from) if gp is not None and getattr(gp, "keepout", None) is not None \
            else None

    def reach(self, iks, arm: str, q_from: Mapping[str, float], q_to: Mapping[str, float], qpos, grip_width: float,
              where: str) -> Optional[List[Dict[str, float]]]:
        """A reach for `arm` q_from -> q_to (its joints; any torso joints in them must not move) with the hand open
        to grip_width, in twin state qpos: cuRobo's path, thinned, through the RRT's rule (the gripper open, every
        arm) and the gate's unseen-space rule, or None. The same reach asked again
        (grip choice, then the grab) is answered from this run's cache."""
        if not self.use["reach"] or self.sr is None or not self._mine(iks):
            return None
        if any(abs(q_to[j] - q_from[j]) > 1e-9 for j in q_to if j not in iks[arm].joints):
            return None  # (a lean: the torso moves)
        if tuple(iks[arm].held) or any(tuple(ik.held) for ik in iks.values()):
            return None
        joints = list(iks[arm].joints)
        key = (arm, round(float(grip_width), 4), tuple(round(float(q_to[j]), 5) for j in joints))
        for (k, start), path in self._reach.items():
            if k == key and max(abs(start[i] - q_from[j]) for i, j in enumerate(joints)) <= CACHE_TOL:
                self.asks.append({"look": self.look, "run": self.run, "where": where, "arm": arm, "curobo": "cached",
                                  "ours": "pass" if path is not None else "refused (cached)", "client_ms": 0.0})
                if path is None:
                    return None
                return self._from_here(path, q_from, joints)
        from roplay.motion.stance import set_gripper

        P = self.sr.r.profile
        qg = np.array(qpos, float)
        set_gripper(self.sr.r.m, qg, P, P.arms[arm].end_effector, grip_width)
        Q, rec = self._ask(where, arm, qg, q_from, q_to, "reach")
        path = None
        if Q is not None:
            W = thin(Q)
            if self._accept(rec, iks, joints, W, qg):
                cand = [dict(zip(joints, map(float, w))) for w in W]
                why = self._unseen(arm, cand, qg, q_from)
                if why is not None:
                    rec["ours"] = f"refused: {why}"
                else:
                    path = cand
                    rec["waypoints"] = len(cand)
        self._reach[(key, tuple(float(q_from[j]) for j in joints))] = path
        if path is None:
            self._failed.add(self._fkey(arm, q_from, q_to))
        return None if path is None else self._from_here(path, q_from, joints)

    @staticmethod
    def _from_here(path: List[Dict[str, float]], q_from: Mapping[str, float], joints) -> List[Dict[str, float]]:
        """The path started exactly at q_from (within CACHE_TOL of its own start): the offset faded out over the
        first waypoints."""
        off = np.array([q_from[j] - path[0][j] for j in joints])
        if float(np.abs(off).max()) < 1e-12:
            return [dict(p) for p in path]
        n = min(len(path) - 1, 3)
        out = []
        for k, p in enumerate(path):
            w = max(0.0, 1.0 - k / n) if n else 0.0
            out.append({j: p[j] + w * off[i] for i, j in enumerate(joints)})
        return out

    def trial(self, path: Sequence[Mapping[str, float]], stage: Optional[str] = None) -> Optional[str]:
        """Our trajectory gate on a path about to run from the twin's state now (its first pose set over it), as
        the split rehearsal will check the leg (stage: default the skills' activity now; the open hand's fingers
        at their command, as SplitRun samples them), undone after: None if it passes, else why not. Without a
        bound rehearsal (or gate_trial off): None."""
        if not self.gate_trial or self.sr is None:
            return None
        from roplay.motion.jointplan import EDGE_STEP

        sr = self.sr
        tg = sr.tg
        qpos0 = sr.r.d.qpos.copy()
        for j, v in path[0].items():
            qpos0[tg._qadr(j)] = v
        stage = stage if stage is not None else (getattr(sr.sk, "activity", "") or "")
        fingers = {j: float(sr.r.d.ctrl[a]) for j, a in sr._drivers.items()}
        names = list(path[0])
        P = np.array([[p[n] for n in names] for p in path], float)
        S = [P[0]]
        for x, y in zip(P[:-1], P[1:]):
            n = max(1, int(np.ceil(float(np.abs(y - x).max()) / EDGE_STEP)))
            S += [x + (k / n) * (y - x) for k in range(1, n + 1)]
        samples = [(0.01 * k, {**fingers, **dict(zip(names, map(float, q)))}, stage) for k, q in enumerate(S)]
        t0 = time.perf_counter()
        snap = tg.snapshot()
        try:
            chk = tg.check_leg(qpos0, samples)
        finally:
            tg.restore(snap)
        ms = round((time.perf_counter() - t0) * 1e3, 2)
        if self.asks:
            self.asks[-1]["trial_ms"] = ms
        if chk["ok"]:
            return None
        v = chk["violations"][0] if chk["violations"] else {}
        return f"our gate refuses it ({v.get('pair') or v.get('what') or v})"

    # --- the retreat after the drop ---
    def retreat(self, iks, arm: str, q_from: Mapping[str, float], q_to: Mapping[str, float], qpos,
                ignore=()) -> Optional[List[Dict[str, float]]]:
        """The empty hand back from q_from to q_to (the rest or ready pose): cuRobo's path through the RRT's rule
        (`ignore`: the item just let go of) and the unseen-space rule, or None."""
        if not self.use["retreat"] or self.sr is None or not self._mine(iks):
            return None
        joints = list(iks[arm].joints)
        if tuple(iks[arm].held):
            return None
        Q, rec = self._ask("retreat", arm, np.array(qpos, float), q_from, q_to,
                           "drop" if self.cfg.released_item == "drop" else "keep")
        if Q is None:
            return None
        W = thin(Q)
        if not self._accept(rec, iks, joints, W, np.array(qpos, float), ignore=ignore):
            return None
        path = [dict(zip(joints, map(float, w))) for w in W]
        why = self._unseen(arm, path, np.array(qpos, float), q_from)
        if why is None:  # our gate, as the leg will be checked (a retreat merged with the rise: from the rise's end)
            why = self.trial(path, stage=(getattr(self.sr.sk, "activity", "") or "").replace(":rise:", ":retreat:"))
        if why is not None:
            rec["ours"] = f"refused: {why}"
            return None
        rec["waypoints"] = len(path)
        rec["used"] = "retreat"
        return path

    # --- grip choice's order (GrabPlanner.plan_with: before today's IK check of each shortlisted grip) ---
    def rank_grips(self, gp, qpos, cands: Sequence, options: Sequence, base_pose, grip0: float) -> List:
        """The shortlist `cands` (Stances, best first) in the order today's IK checks them, with every grip cuRobo's
        batched IK can't bring the hand to (any waypoint: no collision-free solution and the best one still
        RANK_MISS / RANK_ROT off the pose -- out of reach, as most grips today's check refuses are) moved behind the
        rest, each part in its own order. Only reorders: every grip is still checked by today's IK, and the first
        that passes is the grip, so a look's verdict can't change -- its grip can (a grip today's check passes,
        ranked behind one it also passes). One request per arm (all its grips' waypoints in one batch). Grips
        cuRobo can't judge here (a base shift or a lean: the arm base moves; an open approach) keep their places
        in the first part. Without the service, or a holding arm, or one grip: `cands` as they are."""
        cands = list(cands)
        if not self.use["rank"] or self.sr is None or gp is not self._gp or len(cands) < 2:
            return cands
        if any(tuple(ik.held) for ik in gp.iks.values()):
            return cands
        import math

        import mujoco

        from roplay.motion.stance import set_gripper, world_waypoints
        from roplay.sim import gate as G
        from roplay.sim.curobo_service import _T, _pose7, _side, leg_world

        t0 = time.perf_counter()
        m, P = self.sr.r.m, self.sr.r.profile
        q0 = np.array(qpos, float)
        adr = lambda n: int(m.jnt_qposadr[m.joint(n).id])  # noqa: E731
        c, s = math.cos(base_pose[2]), math.sin(base_pose[2])
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        groups: Dict[str, List[int]] = {}
        for i, cd in enumerate(cands):
            opt = options[cd.option]
            if cd.arm not in P.arms or max(abs(float(x)) for x in cd.shift) > 1e-9 or opt.rotation() is None \
                    or any(abs(float(v) - q0[adr(n)]) > 1e-6 for n, v in cd.torso.items()):
                continue
            groups.setdefault(cd.arm, []).append(i)
        word: Dict[int, Dict] = {}
        rec: Dict = {"look": self.look, "run": self.run, "where": "grip_rank", "grips": len(cands)}
        self.asks.append(rec)
        erode = G.REHEARSE_GAP - G.SELF_GAP if self.cfg.erode is None else self.cfg.erode
        ms = []
        for arm, idx in groups.items():
            ee = P.arms[arm].end_effector
            qg = q0.copy()  # the hand open as wide as the widest of these grips opens it
            set_gripper(m, qg, P, ee, max(float(options[cands[i].option].open_m or grip0) for i in idx))
            d = mujoco.MjData(m)
            d.qpos[:] = qg
            mujoco.mj_kinematics(m, d)
            base_z = float(d.body(P.base_frame).xpos[2])
            sid, lid = m.site(f"{ee}_tcp").id, m.body(f"gripper_{_side(arm)}_base_link").id
            T_ls = np.linalg.inv(_T(d.xpos[lid], d.xmat[lid])) @ _T(d.site_xpos[sid], d.site_xmat[sid])
            T_sl = np.linalg.inv(T_ls)
            meshes: Dict = {}
            # the item left out (the grasp's pads touch it; today's check holds the approach to it)
            world, Tbw, _ = leg_world(m, d, arm, self.item, "drop", self.cfg.act_dist, erode, meshes)
            fingers = {m.joint(j).name: float(d.qpos[m.jnt_qposadr[j]]) for j in range(m.njnt)
                       if m.joint(j).name.startswith("idx") and f"gripper_{_side(arm)}_" in m.joint(j).name}
            poses, owner = [], []
            for i in idx:
                opt = options[cands[i].option]
                R = Rz @ opt.rotation()
                for p, _a in world_waypoints(opt.waypoints, base_pose, base_z):
                    poses.append(_pose7(Tbw @ _T(p, R) @ T_sl))
                    owner.append(i)
            req = {"arm": arm, "poses": poses, "fingers": fingers, "world": world, "held": None, "voxel": None}
            if self.voxel_key is not None:
                req["voxel"] = {"key": self.voxel_key, "lo": [float(x) for x in self.keepout.lo],
                                "T_base_world": Tbw.tolist()}
            self._join_put()
            try:
                resp = self._send_plan(req, meshes, op="ik")
            except Exception as e:  # noqa: BLE001 -- ranking can only ever leave the order as it was
                resp = {"ok": False, "why": f"{type(e).__name__}: {e}"}
            if not resp or not resp.get("ok"):
                rec.setdefault("curobo", {})[arm] = (resp or {}).get("why") or f"no service: {self.client.error}"
                continue
            ms.append(resp.get("ms"))
            for k, i in enumerate(owner):
                w = word.setdefault(i, {"ok": True, "out": False, "pos_mm": 0.0, "rot": 0.0})
                ok = bool(resp["success"][k])
                pe = float(resp["pos_err"][k] if resp["pos_err"][k] is not None else 0.0)
                re_ = float(resp["rot_err"][k] if resp["rot_err"][k] is not None else 0.0)
                w["ok"] &= ok
                w["pos_mm"] = max(w["pos_mm"], pe * 1e3)
                w["rot"] = max(w["rot"], re_)
                if not ok and (pe > RANK_MISS or re_ > RANK_ROT):
                    w["out"] = True
        first = [cd for i, cd in enumerate(cands) if not word.get(i, {}).get("out")]
        later = [cd for i, cd in enumerate(cands) if word.get(i, {}).get("out")]
        out = first + later
        name = lambda cd: options[cd.option].name  # noqa: E731
        rec.update({"curobo": rec.get("curobo") or "ranked", "ik_ms": ms, "client_ms": round((time.perf_counter() - t0) * 1e3, 2),
                    "before": [name(cd) for cd in cands], "after": [name(cd) for cd in out],
                    "word": {name(cands[i]): {k: (round(v, 3) if isinstance(v, float) else v) for k, v in w.items()}
                             for i, w in word.items()},
                    "used": "reordered" if out != cands else None})
        self.ranks.append(rec)
        return out

    def used(self, where: str, how: str) -> None:
        """The skills say which path they ran (the books)."""
        for r in reversed(self.asks):
            if r.get("where") == where:
                r["used"] = how
                return

    # --- the books ---
    def summary(self) -> Dict:
        A = self.asks
        by: Dict[str, Dict[str, int]] = {}
        for r in A:
            b = by.setdefault(r["where"], {"asked": 0, "planned": 0, "passed": 0, "used": 0})
            b["asked"] += 1
            b["planned"] += r.get("curobo") == "planned"
            b["passed"] += r.get("ours") == "pass"
            b["used"] += bool(r.get("used"))
        lat = [r["ms"]["server"] for r in A if r.get("ms")]
        cl = [r["client_ms"] for r in A]
        return {"asks": len(A), "by": by,
                "server_ms_p50": round(float(np.median(lat)), 1) if lat else None,
                "server_ms_p95": round(float(np.percentile(lat, 95)), 1) if lat else None,
                "client_ms_p50": round(float(np.median(cl)), 1) if cl else None,
                "client_ms_p95": round(float(np.percentile(cl, 95)), 1) if cl else None,
                "client_s": round(sum(cl) / 1e3, 3),
                "check_s": round(sum(r.get("check_ms", 0.0) for r in A) / 1e3, 3),
                "trial_s": round(sum(r.get("trial_ms", 0.0) for r in A) / 1e3, 3)}


__all__: List[str] = ["ServiceLegs", "thin"]
