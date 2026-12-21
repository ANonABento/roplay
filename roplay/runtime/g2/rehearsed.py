"""The brain's skills on the real robot, each real pick rehearsed first (A4).

`SimSkills` runs unchanged on `RealG2`, but on the robot nothing may move that hasn't passed in the
twin. Before every real pick, the scene the robot believes now (the items still on the table, where
it last put them) is rebuilt in a fresh twin at the robot's live joints, and the whole pick -> bin ->
home runs there (`roplay.sim.rehearse`). Only a clean pass (every step done, nothing but the item
touched) moves the real arm; otherwise the brain hears "couldn't do it safely" and nothing moves.

Grips learn from the robot (A3): every real try goes to the grip log ($ROPLAY_DATA/a3/grips.jsonl).
A grip that missed an item isn't rehearsed for it again, nor one that keeps failing on its kind,
and the real arm runs exactly the grip its rehearsal passed with.

After a real miss the item may have been pushed: its twin position is stale, so it's "lost". The
next pick of it first looks again (`look_again`: the eyes, returning a TabletopMeas of the table now)
and moves it in the twin to where it's seen; with no eyes wired in, or not seen near where it was,
the pick is refused (planning a retry at the old spot would reach into empty air or clip it).

A put-back (`place` on the table, after a change of mind) may only go to the spot the item was just
picked from: the arm reached it a moment ago and nothing else stood there. Any other spot on the
real table would be unrehearsed, so it's refused.

With the eyes in the loop (roplay.voice.table_live, a fresh look per pick) the pick runs as
`pick_place --real` does: the rehearsal is of the look itself (`look_meas`, the TabletopMeas, so the
unseen space is kept out too), the arm must still be at the rehearsal's start (START_TOL), then
`before_real()` (the look still fresh, no pause since it) has the last word, and the real pick and
drop stay within the tube around the rehearsed joint path (RealG2.set_tube) until the drop is done.
`on_stage(what)` hears "rehearsing" / "moving" (the session says a short line).
"""

from __future__ import annotations

import os
from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from roplay.sim.skills import SimSkills
from roplay.storage.schemas import Receipt


START_TOL = 0.01  # rad, worst arm joint: the live joints still at the rehearsal's start
FIND_NEAR_M = 0.15  # a lost item is looked for this far from where it was (same kind)
MISSES = ("close", "lift")  # receipt stages where the fingers met the item (it may have moved)
REFUSED_NEAR_M = 0.05  # a fresh look's item this close to the refused one's spot is the same item
GRIP_FAMILIES_MAX = 12  # grip families refused for an item before a retry has nothing new left for its arm


def _timing_line(item: str, ok: bool, timing: Optional[Dict], wall: float) -> Dict:
    """The rehearsal's time split (rehearse_grips' `timing`: the grip planner's calls = plan, the rest of the twin
    run = rehearse), logged as one line for the console's look timing and the session log:
    `[voice] arm     rehearsal obj_3 PASS plan=3.10 rehearse=6.20 total=9.40 tries=1`. Logging only."""
    import logging

    t = dict(timing or {})
    plan = float(t.get("plan_s") or 0.0)
    out = {"plan_s": round(plan, 2), "rehearse_s": round(max(0.0, wall - plan), 2), "total_s": round(wall, 2),
           "tries": int(t.get("tries") or 1)}
    logging.getLogger("roplay.voice").info("[voice] arm     rehearsal %s %s plan=%.2f rehearse=%.2f total=%.2f tries=%d",
                                           item, "PASS" if ok else "FAIL", out["plan_s"], out["rehearse_s"],
                                           out["total_s"], out["tries"])
    return out


def joint_swing(traj: Optional[Dict], profile) -> Dict:
    """How far each arm's first (shoulder) joint swings in a recorded rehearsal (rad: max - min over the run, and per
    stage kind: pick / discard / home), and the torso's largest change. Logging only (natural_motion.md: a flipped
    shoulder is the unnatural move people notice)."""
    if not traj or not traj.get("q"):
        return {}
    names = list(traj["names"])
    q = np.asarray(traj["q"], float)
    t = np.asarray(traj["t"], float)
    st = traj.get("stages") or []
    out: Dict = {}
    for arm in profile.arms.values():
        j = arm.joints[0]
        if j not in names:
            continue
        col = q[:, names.index(j)]
        out[j] = {"run": round(float(col.max() - col.min()), 3)}
        for k, (t0, name) in enumerate(st):
            t1 = st[k + 1][0] if k + 1 < len(st) else float("inf")
            m = (t >= t0) & (t < t1)
            if m.sum() > 1 and name:
                key = str(name).split(":")[0]
                out[j][key] = max(out[j].get(key, 0.0), round(float(col[m].max() - col[m].min()), 3))
    body = [n for n in profile.groups.get("body", []) if n in names]
    if body:
        out["torso_max"] = round(max(float(np.abs(q[:, names.index(n)] - q[0, names.index(n)]).max()) for n in body), 3)
    return out


def _span(robot, what: str):
    """The real robot's pick span (RealG2.pick_span, pick_guard: the vendor's contact detection watched on every tick,
    the payload back to 0 on an abort); nothing on the twin."""
    import contextlib

    fn = getattr(robot, "pick_span", None)
    return fn(what) if fn is not None else contextlib.nullcontext()


def _starts_at_rest_of(seg, prefix: str) -> bool:
    """A rehearsed segment that begins in an earlier stage (`prefix`): its stage was blended into that motion (the
    reach ran on into the lines in), so the reach's own replay already covers it."""
    return bool(seg) and str(seg[0].get("_stage", "")).startswith(prefix)


class RehearsedSkills(SimSkills):
    # the ready pose between an order's items (roplay.motion.ready); False ($ROPLAY_READY_POSE=0): back to the start each time
    use_ready = os.environ.get("ROPLAY_READY_POSE", "1") != "0"
    # a pick the session's arm(s) can't rehearse is rehearsed with the other arm(s) of `retry_arms` on the same
    # look, at once: no fresh look and no retry used up for it (the widened retry did that after a re-look: a
    # look's time, and a look can lose the item). Nothing new moves: the real arm runs what passed, as ever
    arm_fallback = os.environ.get("ROPLAY_ARM_FALLBACK", "1") != "0"

    def __init__(self, robot, *a, arms=("right",), look_again: Optional[Callable[[], object]] = None, **kw):
        super().__init__(robot, *a, arms=list(arms), **kw)
        self.look_again = look_again  # () -> TabletopMeas of the table now (the eyes); None: no re-look
        self.lost: Set[str] = set()  # items a real miss may have moved: twin position not trusted
        self.arm_names = list(arms)
        self.rehearsals: List[Dict] = []  # every rehearsal's summary, for the run log
        self.look_meas = None  # the fresh eyes look (TabletopMeas) the next pick rehearses on; None: the mirror
        self.before_real: Optional[Callable[[], Optional[str]]] = None  # why not to move now (None: go)
        self.on_stage: Optional[Callable[[str], None]] = None  # "rehearsing" / "moving"
        # logging only (the console's plan view: table_live writes a4/picks/ like pick_place's a1 logs):
        # on_rehearsed(item, out, rec, scene) after each rehearsal, with its twin trajectory (out["traj"]);
        # on_real(tool, item, receipt) after the real pick / drop that followed it. Never a reason to fail
        self.on_rehearsed: Optional[Callable[[str, Dict, Dict, object], None]] = None
        self.on_real: Optional[Callable[[str, str, Receipt], None]] = None
        self.tube_rad: Optional[float] = None  # the tube's width (None: RealG2's default)
        # the session's start pose (arm joints): every rehearsal ends there -- or, with `then_ready` (more items of
        # the request to come; the toolbox sets it per fetch), at a ready pose by the table (roplay.motion.ready)
        # when one passes. None: where the rehearsal started (as before)
        self.home_pose: Optional[Dict[str, float]] = None
        self.then_ready = False
        # the item last refused: where it stands, and the arms and grip families its rehearsals tried (`widen`)
        self._refused: Optional[Dict] = None
        self._widen = False  # the next rehearsal (of that item) is a widened retry
        # the arms a widened retry may use besides `arms` (default: every arm of the robot; the real arm runs only
        # what its rehearsal passed with, gated and tubed as ever)
        self.retry_arms: List[str] = list(self.P.arms)
        # the plan rehearsed ahead that the session's look step claimed for the next pick (roplay.runtime.g2.
        # ready_plans): rehearse_pick uses it instead of rehearsing only when every input matches; taken once
        self.ready_plan = None
        self.binned: List[Dict] = []  # what this session let go of over the bin, where (the rehearsals' bin contents)
        from roplay.motion.grip_log import GripLog, robot_log_path

        self.grip_log = GripLog(robot_log_path(), source="robot")
        # every real grasp into the item memory (roplay.storage.item_memory: outcome per grip family, the weighing,
        # the width): the next look of the same item rehearses with what was measured. $ROPLAY_ITEM_MEMORY_WRITE=0: off
        self.remember = os.environ.get("ROPLAY_ITEM_MEMORY_WRITE", "1") != "0"
        self.remembered: List[Dict] = []  # what this session wrote (id, result), for the run log
        self._last_bin_drop: Optional[Dict] = None
        self._pending_drop_invalid = False

    @property
    def torso_on(self) -> bool:
        """The session may lean / turn the torso (allow_torso=True). Then a pick is rehearsed with every arm the torso
        held first, and only when none passes, again with the torso free (the planner still tries the crouch as it
        is first, and leans only for what that can't reach); the real pick and drop plan as the rehearsal that
        passed did (`_torso_for_real`). Off by default: on the robot it needs RealG2(torso=True) and the robot-day
        torso check (docs/robot_day_runbook.md, step 6)."""
        return bool(getattr(self, "_torso_allowed", getattr(self.gp, "allow_torso", False)))

    def _torso_for_real(self, torso: bool) -> None:
        """The real pick and drop plan with the torso as the rehearsal that passed did (held, or free), until the
        item is dropped or put back (`_arms_back`)."""
        if not hasattr(self, "_torso_allowed"):
            self._torso_allowed = bool(self.gp.allow_torso)
        self.gp.allow_torso = bool(torso) and self._torso_allowed

    def perceive(self, place: str):
        """The items as the robot believes them: from an eyes look (a camera), never the twin's truth."""
        return [o.model_copy(update={"source": "camera"}) for o in super().perceive(place)
                if not o.object_id.startswith("binned_")]  # (in the bin: _with_binned's, not on the table)

    def _scene_now(self):
        """The scene as the robot believes it now: items still on the table, at their mirror poses."""
        sc = self.r.scene
        tb = next(iter(sc.venue.tables.values()))
        items = []
        for it in sc.items:
            if it.name.startswith("binned_"):
                continue  # (in the bin: _with_binned adds them)
            p = self.r.d.body(it.name).xpos
            if abs(p[2] - (float(tb.top_at(p[0], p[1])) + (it.dims[1] if it.shape == "cylinder" else it.dims[2]) / 2)) > 0.03:
                continue  # not standing on the table (in the hand, in the bin): not part of this rehearsal
            items.append(it.model_copy(update={"pos": (float(p[0]), float(p[1]), float(p[2]))}))
        return sc.model_copy(update={"items": items})

    def rehearsal_inputs(self, item: str, avoid=(), look="session", joints: Optional[Dict[str, float]] = None,
                         ready: Optional[bool] = None) -> Dict:
        """Everything a rehearsal of picking `item` runs from (`run_rehearsal`): the scene (the look, with what this
        session dropped in the bin), the robot's joints (now, unless given), the position spreads, the arms / grip
        families / torso runs, the session cap, where the hand ends. `look`: "session" (the look the next pick
        rehearses on, else the mirror) or a TabletopMeas. A ready plan is used only when the inputs it was rehearsed
        from match these (roplay.runtime.g2.ready_plans.mismatch)."""
        from roplay.sim.rehearse import session_cap_rad_s

        names = list(self.P.joints)
        if joints is None:
            self.head_settled()
            joints = dict(zip(names, self.r.joint_positions(names), strict=True))
        if isinstance(look, str):
            look = self.look_meas
        scene = self._with_binned(look if look is not None else self._scene_now())
        if look is not None:  # the look's position spreads: the rehearsal and the real pick fit the fingers alike
            from roplay.sim.tabletop import pose_stds

            pose_std = pose_stds(look)
        else:
            pose_std = dict(self.pose_std or {})
        xy = self._xy_of(item, scene)
        runs = [(list(arms), list(avoid_k), torso) for torso in ((False, True) if self.torso_on else (False,))
                for arms, avoid_k in self._rehearsal_plans(xy, avoid)]
        return {"item": item, "scene": scene, "look": look, "joints": dict(joints), "pose_std": pose_std, "xy": xy,
                "runs": runs, "avoid": sorted(avoid), "cap_rad_s": session_cap_rad_s(self.P, robot=self.r),
                "rest": dict(self.home_pose) if self.home_pose else None,
                "ready": bool(self.then_ready and self.use_ready) if ready is None else bool(ready)}

    def head_settled(self) -> Optional[str]:
        """Before reading the joints a rehearsal starts from: wait while an eyes look's head is still turning back
        (motion_gate.head_busy / wait_head, 12-11; as pick_place does), so the twin's head isn't planned mid-turn
        beside the arms. Returns why it couldn't wait (the joints are read anyway: START_TOL / a ready plan's joint
        check catch a head that moved on), else None."""
        gate = getattr(self.r, "gate", None)
        busy = getattr(gate, "head_busy", None)
        if busy is None or busy() is None:
            return None
        try:
            gate.wait_head(gate=False)
            return None
        except Exception as e:  # noqa: BLE001 -- MotionStopped after its bound: said, never a crash
            import logging

            logging.getLogger("roplay.voice").warning("[voice] arm     the head is still turning back: %s", e)
            return str(e)

    def run_rehearsal(self, inp: Dict, memo=None) -> Tuple[Dict, List[Dict], List[Tuple]]:
        """The rehearsal runs of `inp` (rehearsal_inputs), one after another until one passes: (the last run's
        rehearse_grips result, each run's summary, the refusals to note). No bookkeeping here (rehearse_pick does it):
        the background planner calls this too."""
        from roplay.sim.rehearse import rehearse_grips

        item = inp["item"]
        out: Dict = {}
        plans: List[Dict] = []  # each rehearsal run for this pick (more than one: a widened retry)
        notes: List[Tuple] = []
        for arms, avoid_k, torso in inp["runs"]:
            try:
                out = rehearse_grips(inp["scene"], item, inp["joints"], torso=torso, arms=arms, avoid=avoid_k,
                                     cap_rad_s=inp["cap_rad_s"],  # S9: the gap this session needs
                                     record=True, pose_std=inp["pose_std"], merge_lift=False,  # (pick and drop are
                                     # separate tools here: the real pick lifts on its own, so the rehearsal's does too)
                                     rest=inp["rest"], ready=inp["ready"], memo=memo)
            except Exception as e:  # noqa: BLE001 -- a rehearsal that crashes is a failed one: nothing moves
                import logging

                logging.getLogger("roplay.voice").exception("rehearsal of %s crashed", item)
                out = {"item": item, "ok": False, "why": f"the rehearsal crashed ({type(e).__name__}: {e})"}
            out["arms"] = list(arms)
            out["torso_free"] = torso
            plans.append({"arms": list(arms), "torso": torso, "avoided": list(avoid_k), "ok": bool(out.get("ok")),
                          "why": str(out.get("why"))[:200], "tries": out.get("tries", [])})
            notes.append((inp["xy"], list(arms), out))
            if out.get("ok"):
                break
        return out, plans, notes

    def plan_ahead(self, look, item: str, joints: Dict[str, float], memo=None, ready: bool = False) -> Tuple[Dict, Tuple]:
        """A rehearsal of picking `item` on the look `look` (TabletopMeas) from `joints`, worked out ahead
        (roplay.runtime.g2.ready_plans): the very rehearsal rehearse_pick would run on that look from those joints,
        ending at the start pose (`ready` False: a request of one item) or at a ready pose by the table when one
        passes (`ready`: more of an order to come), with the grip families this item / kind must avoid now. Nothing
        noted, logged or recorded (that happens when a pick uses it). Returns (inputs, run_rehearsal's)."""
        it = next((i for i in look.items if i.name == item), None)
        kind = it.kind.replace("_", " ") if it is not None else item
        avoid = set(self.missed.get(item, ())) | set(self.grip_log.bad(kind))
        inp = self.rehearsal_inputs(item, avoid, look=look, joints=joints, ready=bool(ready and self.use_ready))
        return inp, self.run_rehearsal(inp, memo)

    def rehearse_pick(self, item: str, avoid=()) -> Tuple[bool, str, Dict]:
        from roplay.sim.rehearse import summary

        look = self.look_meas
        inp = self.rehearsal_inputs(item, avoid)
        if look is not None:
            self.pose_std = inp["pose_std"]
        scene = inp["scene"]
        if not any(i.name == item for i in scene.items):
            self.ready_plan = None
            return False, f"{item} isn't standing on the table as far as I know", {}
        import time

        t_wall = time.perf_counter()
        xy = inp["xy"]
        cands, self.ready_plan = getattr(self, "ready_plan", None), None
        cands = [] if cands is None else list(cands) if isinstance(cands, (list, tuple)) else [cands]
        # (the one ending where this pick should end first: a ready pose with more to come, else the start pose)
        cands.sort(key=lambda p: bool(p.inputs.get("ready")) != bool(inp["ready"]))
        used: Optional[Dict] = None
        plan = None
        not_used: List[str] = []  # why each plan rehearsed ahead wasn't this rehearsal (the run log)
        for cand in cands:  # rehearsed ahead on this table, if nothing it was rehearsed from has changed since
            from roplay.runtime.g2 import ready_plans

            why = ready_plans.mismatch(cand, inp, self)
            if why is None:
                plan = cand
                out, plans, notes = plan.result
                used = plan.receipt()
                if self.on_stage is not None:
                    self.on_stage("ready")
                break
            import logging

            logging.getLogger("roplay.voice").info("[voice] arm     ready plan for %s not used (%s)", item, why)
            not_used.append(str(why)[:200])
        if used is None:
            if self.on_stage is not None:
                self.on_stage("rehearsing")
            out, plans, notes = self.run_rehearsal(inp, self._look_memo(look))
        for n_xy, n_arms, n_out in notes:
            self._note_refusal(n_xy, n_arms, n_out)
        self._widen = False
        grip = ((out.get("pick") or {}).get("data") or {}).get("grip")
        geom = ((out.get("pick") or {}).get("data") or {}).get("grip_geom")
        search = ((out.get("pick") or {}).get("data") or {}).get("search")  # stage 1's report (grasp search)
        drop = ((out.get("drop") or {}).get("data") or {}).get("spot")
        rec = {"item": item, "ok": bool(out.get("ok")), "why": out.get("why"), "hits": out.get("hits", []),
               "grip": grip, **({"grip_geom": geom} if geom else {}), **({"search": search} if search else {}),
               "drop": drop, "avoided": sorted(avoid), "summary": summary(out),
               "violations": list(((out.get("clearance") or {}).get("violations") or [])[:5]),
               "on": "the eyes look" if look is not None else "the mirror", "arms": out.get("arms"),
               "torso": bool(out.get("torso_free")),
               **({"gap": out["gap"]} if out.get("gap") else {}),  # S9: gap_m, the session cap, the track error
               **({"plans": plans} if len(plans) > 1 else {}),
               "ends": "ready" if self.then_ready and out.get("rest") and self.home_pose and any(
                   abs(v - self.home_pose.get(j, v)) > 0.01 for j, v in out["rest"].items()) else "start"}
        if not_used:
            rec["ready_plan_not_used"] = not_used
        if used is not None:  # rehearsed ahead: what this pick waited for is the check, not the rehearsal
            rec["ready_plan"] = used
            rec["timing"] = _timing_line(item, rec["ok"], {"plan_s": 0.0, "tries": 0}, time.perf_counter() - t_wall)
            rec["timing"]["ahead_s"] = used.get("rehearse_s")
        else:
            rec["timing"] = _timing_line(item, rec["ok"], out.get("timing"), time.perf_counter() - t_wall)
        if rec["ok"]:
            rec["swing"] = joint_swing(out.get("traj"), self.P)
        self.rehearsals.append(rec)
        self.r._record("rehearsal", **rec)
        self._log_hook(self.on_rehearsed, item, out, rec, look if look is not None else scene)
        # (not in the log: the start pose, the path for the tube and where the empty hand ends after the drop). A
        # ready plan's start is the pose it was rehearsed from: pick's START_TOL check holds the live joints to it
        start = dict(plan.inputs["joints"]) if used is not None else inp["joints"]
        rec = dict(rec, start=start, traj=out.get("traj"), rest=out.get("rest"))
        return rec["ok"], str(out.get("why")), rec

    @staticmethod
    def _log_hook(fn, *a) -> None:
        if fn is None:
            return
        try:
            fn(*a)
        except Exception:  # noqa: BLE001 -- a log for the console: never the pick's business
            import logging

            logging.getLogger("roplay.voice").exception("[voice] arm     plan-view log not written")

    def _look_memo(self, look) -> Optional[Dict]:
        """The memo every rehearsal of this eyes look shares (rehearse's `memo`: finger fits, unseen space -- pure
        functions of the scene, worked out once): a widened retry, the ready pose's refusal rehearsed again from the
        start. A new look, a new memo; on the mirror (no look) None: rehearse_grips keeps one per call."""
        from roplay.sim.rehearse import memo_on

        if look is None or not memo_on():
            return {} if memo_on() else None
        if getattr(self, "_memo_look", None) is not look:
            self._memo_look, self._memo = look, {}
        return self._memo

    def widen(self, label: str = "") -> bool:
        """The next rehearsal of the item just refused (a retry after a refusal, roplay.orchestrator.tools.
        _pick_again) tries what the refused ones didn't: the other arm(s) with every grip family, then this arm
        with the grip families not rehearsed yet. True if there is anything left to try (nothing refused:
        False). The item is known by where it stands (REFUSED_NEAR_M), not by its words or a look's id: the
        eyes' kinds and ids change from look to look. `label`: the person's word (for the log only)."""
        tried = self._refused
        if tried is None:
            return False
        others = [a for a in self.P.arms if a not in tried["arms"] and a in self.retry_arms]
        if not others and len(tried["grips"]) >= GRIP_FAMILIES_MAX:
            return False
        self._widen = True
        return True

    def _rehearsal_plans(self, xy, avoid) -> List[Tuple[List[str], List[str]]]:
        """(arms, grip families to avoid) per rehearsal to run, in order, until one passes."""
        tried = self._refused if self._widen and self._same(xy) else None
        if tried is None:
            plans = [(list(self.arm_names), sorted(avoid))]
            if getattr(self, "arm_fallback", False):  # the other arm(s) on the same look, before any re-look
                plans += [([a], sorted(avoid)) for a in self.P.arms if a not in self.arm_names and a in self.retry_arms]
            return plans
        plans = [([a], sorted(avoid)) for a in self.P.arms if a not in tried["arms"] and a in self.retry_arms]
        plans.append((list(self.arm_names), sorted(set(avoid) | tried["grips"])))
        return plans

    def _same(self, xy) -> bool:
        r = self._refused
        return r is not None and xy is not None and r["xy"] is not None and \
            float(np.hypot(xy[0] - r["xy"][0], xy[1] - r["xy"][1])) <= REFUSED_NEAR_M

    def _note_refusal(self, xy, arms, out: Dict) -> None:
        """What the rehearsals of the item at `xy` tried and were refused (for `widen`); a pass forgets it."""
        if out.get("ok"):
            self._refused = None
            return
        from roplay.motion.grip_log import grip_key

        if not self._same(xy):
            self._refused = {"xy": xy, "arms": set(), "grips": set()}
        self._refused["arms"].update(arms)
        self._refused["grips"].update(grip_key(t["grip"]) for t in out.get("tries", []) if t.get("grip"))

    def _use_arm_of(self, grip: str) -> None:
        """The planner may use the arm of `grip` (its "l:" / "r:" prefix) until that item is dropped or put
        back (`_arms_back`): a widened retry's rehearsal passed with an arm outside `arm_names`."""
        arm = next((a for a in self.P.arms if grip.startswith(f"{a[0]}:")), None)
        arms = self.gp.arms
        if arm is None or arms is None or arm in arms:
            return
        self._arms0 = list(arms)
        self.gp.arms = list(arms) + [arm]

    def _arms_back(self) -> None:
        if getattr(self, "_arms0", None) is not None:
            self.gp.arms, self._arms0 = self._arms0, None
        if hasattr(self, "_torso_allowed"):
            self.gp.allow_torso = self._torso_allowed

    @staticmethod
    def _xy_of(item: str, scene):
        """Where the item stands (x, y; a TabletopMeas's or a Scene's item), or None."""
        it = next((i for i in getattr(scene, "items", []) if i.name == item), None)
        if it is None:
            return None
        if hasattr(it, "x"):
            return (float(it.x), float(it.y))
        return (float(it.pos[0]), float(it.pos[1])) if getattr(it, "pos", None) is not None else None

    def act(self, clip: str) -> Receipt:
        """A body clip on the real robot: nothing here plays one (the twin's SimSkills.act only records it). Only the
        real gesture player (roplay.runtime.g2.real_gestures, which wraps these skills) moves the robot for a
        gesture; any clip that reaches here is refused, so the brain never claims a gesture it didn't make (live
        12-15: act(open_hand_present) came back "done in 0.0 s" and the robot said "I just showed you my hand",
        nothing moved)."""
        t0 = self.r.now()
        return self._rc("act", "refused", f"Nothing moved: {clip} isn't a gesture this robot can play. Don't say you "
                                          f"did it.", t0, data={"why": "no player for this clip"})

    def go_to(self, place: str) -> Receipt:
        """The robot stands still (demo 1): going to where it already is is done at once; anywhere
        else is refused as a receipt. RealG2 raises on any drive (a safety stop), and the brain
        does call go_to(table) when it's already there (robot 2026-12-01: the run stopped)."""
        t0 = self.r.now()
        if place == self.at:
            return self._rc("go_to", "done", f"Already at the {place}.", t0, data={"at": place})
        return self._rc("go_to", "refused", f"Can't go to {place}: I stay at the {self.at} (I don't drive yet).", t0)

    def find_again(self, item: str) -> Tuple[bool, str]:
        """Look again for a lost item and move it in the twin to where it's seen now."""
        if self.look_again is None:
            return False, "I may have pushed it when I missed, and I can't look again yet to see where it went"
        try:
            meas = self.look_again()
        except Exception as e:  # noqa: BLE001 -- the eyes failing is a receipt, not a crash
            return False, f"looking again failed ({type(e).__name__}: {e})"
        it = next(i for i in self.r.scene.items if i.name == item)
        was = self.r.d.body(item).xpos
        near = sorted(((float(np.hypot(m.x - was[0], m.y - was[1])), m) for m in meas.items if m.kind == it.kind),
                      key=lambda dm: dm[0])
        if not near or near[0][0] > FIND_NEAR_M:
            return False, f"I looked again and can't see the {it.kind} near where it was"
        d, m = near[0]
        self.r.believe_item_at(item, (m.x, m.y, float(meas.table.top_at(m.x, m.y))), yaw=m.yaw)
        self.lost.discard(item)
        self.r._record("found_again", item=item, x=m.x, y=m.y, moved_m=round(d, 3))
        return True, f"found it {d * 100:.0f} cm from where it was"

    def pick(self, obj) -> Receipt:
        t0 = self.r.now()
        if obj.object_id in self.lost:
            found, why = self.find_again(obj.object_id)
            if not found:
                return self._rc("pick", "failed", f"Didn't try {obj.object_id} again: {why}. Nothing moved.", t0,
                                stage="look", data={"lost": True})
            obj = next((o for o in self.perceive(self.at) if o.object_id == obj.object_id), obj)
        ok, why, rec = self.rehearse_pick(obj.object_id, self._avoid(obj))
        start, traj, rest = rec.pop("start", None), rec.pop("traj", None), rec.pop("rest", None)
        if not ok and rec and (home := self._back_to_start(why)):
            # it didn't rehearse from the ready pose: the arm is back at the start pose (that way rehearsed first),
            # and the fetch looks again (the arm moved: the look is stale) and tries from there, as before ready poses
            return self._rc("pick", "failed", f"Couldn't reach {obj.object_id} from where the arm waited; it's back "
                                              f"at its start pose now, to look again and try from there.", t0,
                            stage="look", data={"rehearsal": rec, "back_to_start": home})
        if not ok:  # the reason in plain words first (the brain relays it), the rehearsal's own after
            from roplay.sim.explain import plain_reason, tell_line

            reason = plain_reason(rec, obj.object_id)
            return self._rc("pick", "failed", f"Not started: {reason['plain']}. {tell_line(reason)} Nothing moved. "
                                              f"(The twin rehearsal of picking {obj.object_id} failed: {why}.)", t0,
                            stage="plan", data={"rehearsal": rec, "reason": reason})
        if not rec.get("grip"):
            return self._rc("pick", "failed", f"The rehearsal of {obj.object_id} names no grip to run, so the real arm "
                                              f"didn't try. Nothing moved.", t0, stage="plan", data={"rehearsal": rec})
        moving = [j for j in (start or {}) if j in set(getattr(self.r, "arm_joints", []) or self._arm_q())]
        if moving:
            off = max(abs(a - start[j]) for j, a in zip(moving, self.r.joint_positions(moving)))
            if off > START_TOL:  # something moved the arm while it rehearsed: that rehearsal isn't this run
                return self._rc("pick", "failed", f"The arm moved {off * 1e3:.0f} mrad while I rehearsed, so the real "
                                                  f"arm didn't try. Nothing moved.", t0, stage="look",
                                data={"rehearsal": rec, "moved_mrad": round(off * 1e3)})
        if self.before_real is not None and (no := self.before_real()):
            return self._rc("pick", "failed", f"Didn't start the real pick of {obj.object_id}: {no}. Nothing moved.",
                            t0, stage="look", data={"rehearsal": rec, "not_now": no})
        # the real arm runs the grip that passed, nothing else: as its geometry when the rehearsal recorded it (a name
        # is planned again from this look, and a box's top grip can come out another hand rotation), else its name
        from roplay.motion.grasp_search import RehearsedGrip

        geom = RehearsedGrip.from_dict(rec["grip_geom"]) if isinstance(rec.get("grip_geom"), dict) else None
        self.only_grip = geom if geom is not None and geom.name == rec["grip"] else rec["grip"]
        self._use_arm_of(rec["grip"])  # (a widened retry's other arm: its pick and drop plan with it)
        if self.torso_on:
            self._torso_for_real(rec.get("torso", False))  # (held, or free: as the rehearsal that passed)
        self._pending_drop_invalid = False
        self.next_drop = rec.get("drop")  # ... and, if it goes in the bin, the drop spot that passed
        from roplay.sim.rehearse import rehearsed_segment

        self.next_retreat = rehearsed_segment(traj, "discard:retreat", to_end=True)  # ... and the way home after it
        self.replay_reach = rehearsed_segment(traj, "pick:reach")  # its own reach (planned again: another arm shape)
        # ... and its lines in, when they were motions of their own (the fingers opened on the way: grab.open_here)
        self.replay_lines = {lb: seg for lb in ("pre", "grasp")
                             if (seg := rehearsed_segment(traj, f"pick:{lb}")) and not _starts_at_rest_of(seg, "pick:reach")}
        self.next_carry = rehearsed_segment(traj, "discard:carry")  # ... and its carry to the bin
        self.next_lower = rehearsed_segment(traj, "discard:lower")  # ... and its lower into it (when a motion of its own)
        if start:  # after the drop the empty hand goes back where the rehearsal's did (its start pose, the session's
            # start pose, or the ready pose); without it the real retreat searched a carry spot and left the tube
            self.rest = {**start, **(self.home_pose or {}), **(rest or {})}
        try:
            self._tube(traj)
            if self.on_stage is not None:
                self.on_stage("moving")
            with _span(self.r, "pick"):
                r = super().pick(obj)
        except BaseException:
            self._invalidate_pending_drop()
            self._tube(None)
            self._arms_back()
            raise
        r.data = dict(r.data or {}, rehearsal=rec)
        if rec.get("ready_plan") and r.status == "failed" and r.stage == "plan" and self.held is None:
            # the real arm's planner refused the grip a ready plan rehearsed, before anything moved (twin bench 12-10:
            # once in 30, "grip ... isn't available"; never seen with a fresh rehearsal): today's path on the same look
            # -- a fresh rehearsal from the joints now, then the real pick -- once
            import logging

            logging.getLogger("roplay.voice").warning("[voice] arm     the real pick refused the ready plan's grip (%s): "
                                                      "rehearsing afresh", r.say)
            self.ready_fallbacks = getattr(self, "ready_fallbacks", 0) + 1
            self._tube(None)
            self._arms_back()
            return self.pick(obj)
        self._remember(obj, "pick")
        self._log_hook(self.on_real, "pick", obj.object_id, r)
        if not r.ok:
            self._invalidate_pending_drop()
            self._tube(None)  # what comes next (a put-back, a recovery) isn't the rehearsed path
            if self.held is None:
                self._arms_back()
        if r.status == "failed" and r.stage in MISSES:
            self.lost.add(obj.object_id)  # the fingers met it: it may not be where the twin thinks
        return r

    def _back_to_start(self, why: str) -> Optional[str]:
        """The arm waits at a ready pose and the pick didn't rehearse from there: take it back to the session's start
        pose -- the way rehearsed first in a twin of the robot as it is now (rehearse_recover: up, then home, under
        the gate), as an error's way home is -- so the next try starts where every pick used to. None: not at a
        ready pose, or the way back didn't rehearse (nothing moved). Never for a reason the start pose won't fix
        (an operator stop, a crashed rehearsal)."""
        if not self.home_pose or "crashed" in str(why):
            return None
        names = [j for j in self.home_pose if "_arm_" in j]
        if not names or max(abs(v - self.home_pose[j]) for j, v in zip(names, self.r.joint_positions(names))) < 0.05:
            return None
        from roplay.runtime.g2.pick_place import rehearse_recover_now
        from roplay.sim.rehearse import recover

        joints = dict(zip(list(self.P.joints), self.r.joint_positions(list(self.P.joints)), strict=True))
        scene = self._with_binned(self.look_meas if self.look_meas is not None else self._scene_now())
        rr = rehearse_recover_now(scene, joints, self.home_pose, torso=self.torso_on, arms=self.arm_names)
        self.r._record("back_to_start", ok=bool(rr.get("ok")), why=rr.get("why"))
        if not rr.get("ok"):
            return None
        self._tube(None)
        out: Dict = {}
        recover(self.r, self, self.home_pose, out)
        err = (out.get("recover") or {}).get("error")
        if err:  # (recover keeps going quietly; a stop on the way is the operator's: the session must hear it)
            from roplay.robot.safety import SafetyViolation

            raise SafetyViolation(f"going back to the start pose: {err}")
        return "back at the start pose" if (out.get("recover") or {}).get("home_ok") else None

    def _tube(self, traj) -> None:
        """Real commands stay near the rehearsed path (RealG2.set_tube) from the pick to the drop."""
        if hasattr(self.r, "set_tube"):
            if traj is None:
                self.r.set_tube(None)
            else:
                self.r.set_tube(traj, **({"rad": self.tube_rad} if self.tube_rad is not None else {}))

    def _invalidate_pending_drop(self) -> None:
        self.next_drop = self.next_carry = self.next_lower = self.next_retreat = None
        self._pending_drop_invalid = True

    def discard(self, obj) -> Receipt:
        if self.held is not None and self.held.item == obj.object_id and self._pending_drop_invalid:
            return self._rc("discard", "refused", "The pick failed and I need a rehearsal to discard the item.",
                            self.r.now(), stage="plan", data={"holding": obj.object_id})
        self._last_bin_drop = None
        self.only_drop, self.next_drop = getattr(self, "next_drop", None), None
        self.replay_retreat, self.next_retreat = getattr(self, "next_retreat", None), None
        self.replay_carry, self.next_carry = getattr(self, "next_carry", None), None
        self.replay_lower, self.next_lower = getattr(self, "next_lower", None), None
        weighed = self._weigh_at_rest(obj)  # (a pick weighed nowhere yet: the arm at rest, the item in the hand)
        try:
            with _span(self.r, "discard"):
                r = super().discard(obj)
        finally:
            self._tube(None)  # the rehearsed run ends with the drop (and the hand back at rest)
            if self.held is None:
                self._arms_back()
        if weighed is not None:
            r.data = dict(r.data or {}, payload=weighed)
        if r.status == "failed" and r.stage == "carry" and "holding" in (r.data or {}):
            self._remember(obj, "carry", result="slipped")  # it fell out on the way: the grip didn't hold it
        self._log_hook(self.on_real, "discard", obj.object_id, r)
        spot = (r.data or {}).get("spot_xyz")
        if r.ok and spot:  # provisional occupancy if no camera evidence arrives
            self._last_bin_drop = self._remember_bin_spot(obj, (float(spot[0]), float(spot[1])))
        return r

    def _remember_bin_spot(self, obj, xy: Tuple[float, float]) -> Optional[Dict]:
        item = next((i for i in self.r.scene.items if i.name == obj.object_id), None)
        if item is None:
            return None
        spot = {"kind": item.kind, "shape": item.shape, "dims": list(item.dims), "x": xy[0], "y": xy[1],
                "mass": float(item.mass)}
        self.binned.append(spot)
        return spot

    def observe_bin_drop(self, obj, xy: Tuple[float, float]) -> None:
        """Record where the camera saw the current discard land for subsequent rehearsals."""
        if self._last_bin_drop is None:
            self._last_bin_drop = self._remember_bin_spot(obj, xy)
        else:
            self._last_bin_drop.update(x=xy[0], y=xy[1])

    def _weigh_at_rest(self, obj) -> Optional[Dict]:
        """The pick's weighing when it had no loaded window of its own (lift probe off, no weigh hold): a few quick
        readings now, with the arm at rest and the item in the hand (grab.weigh_at_rest: no hold, no motion), into
        the item memory under the memory the pick was remembered as. None when nothing was pending."""
        try:
            from roplay.motion.grab import weigh_at_rest

            if self.held is None or self.held.item != obj.object_id:
                return None
            rec = weigh_at_rest(self.r, obj.object_id)
            if rec is None:
                return None
            mid = next((x["memory_id"] for x in reversed(self.remembered) if x["item"] == obj.object_id
                        and x.get("memory_id")), None)
            if self.remember and mid and rec.get("ok"):
                from roplay.storage.item_memory import ItemMemory

                mem = ItemMemory.for_writing()
                g = next((x for x in reversed(self.grip_log.records) if x.get("item") == obj.object_id), {})
                if mem is not None:
                    mem.record_weighing(mid, rec, grip=g.get("grip", ""))
            return rec
        except Exception as e:  # noqa: BLE001 -- weighing is a side reading: never fails a drop
            import logging

            logging.getLogger("roplay.voice").warning("weighing at rest failed for %s: %s", obj.object_id, e)
            return None

    def _remember(self, obj, phase: str, result: Optional[str] = None) -> None:
        """The last real grasp of `obj` into the item memory, under the names and the look the eyes gave it (the
        look's ItemMeas: its aka names, size, colour, and the memory it was matched to). Never fails a pick."""
        if not self.remember:
            return
        try:
            from roplay.storage.item_memory import ItemMemory, signature

            g = next((x for x in reversed(self.grip_log.records) if x.get("item") == obj.object_id), None)
            if g is None or not g.get("grip"):
                return
            res = result or g.get("result")
            if res not in ("held", "slipped", "missed"):
                return
            it = next((i for i in getattr(self.look_meas, "items", None) or [] if i.name == obj.object_id), None)
            if it is not None:
                names = list(dict.fromkeys([*(it.aka or []), it.kind]))
                sig, mid, pose = signature(it.shape, it.dims, it.rgba), it.memory_id, [it.x, it.y]
            else:
                e = list(obj.extents)
                dims = [e[0] / 2, e[2]] if obj.shape == "cylinder" else e
                names, sig, mid, pose = [obj.label], signature(obj.shape, dims, None), None, list(obj.pose[:2])
            mem = ItemMemory.for_writing()
            if mem is None:
                return
            cond = {k: g.get(k) for k in ("arm", "shape", "extents", "gap_m", "item_width_m", "grasp_err_m",
                                           "stall_warning", "torso_moved") if g.get(k) is not None}
            if (g.get("probe") or {}).get("fall_m") is not None:
                cond["probe_fall_m"] = g["probe"]["fall_m"]
            picked = phase == "pick"
            iid = mem.record_pick(names, sig, grip=g["grip"], result=res, payload=g.get("payload") if picked else None,
                                  width=g.get("width_check") if picked else None, pose=pose if picked else None,
                                  conditions=cond, item_id=mid, phase=phase)
            self.remembered.append({"item": obj.object_id, "memory_id": iid, "result": res, "phase": phase})
            self.r._record("item_memory", item=obj.object_id, memory_id=iid, result=res, phase=phase,
                           mass_kg=(g.get("payload") or {}).get("mass_kg") if picked else None)
        except Exception as e:  # noqa: BLE001 -- memory is a side record: never fails a pick
            import logging

            logging.getLogger("roplay.voice").warning("item memory not written for %s: %s", obj.object_id, e)

    def _with_binned(self, scene):
        """The scene a rehearsal runs on, with this session's drops standing on the bin floor at the camera's
        observed position or the release position. The eyes' look leaves the bin's contents out, so every drop
        planned the same spot and the items stacked up: the third one perched on top, above the rim (twin 12-06)."""
        if not self.binned:
            return scene
        from roplay.sim.tabletop import ItemMeas, TabletopMeas

        if isinstance(scene, TabletopMeas):
            extra = [ItemMeas(name=f"binned_{k}", kind=b["kind"], shape=b["shape"] if b["shape"] in ("cylinder", "box")
                              else "box", dims=b["dims"] if b["shape"] in ("cylinder", "box") else b["dims"][:3],
                              x=b["x"], y=b["y"], mass=b["mass"]) for k, b in enumerate(self.binned)]
            return scene.model_copy(update={"items": list(scene.items) + extra})
        z0 = float(self.r.venue.bin.z)
        extra = []
        for k, b in enumerate(self.binned):
            src = next((i for i in self.r.scene.items if i.kind == b["kind"]), None)
            if src is None:
                continue
            h = b["dims"][1] if b["shape"] == "cylinder" else b["dims"][2]
            extra.append(src.model_copy(update={"name": f"binned_{k}", "pos": (b["x"], b["y"], z0 + h / 2 + 0.002)}))
        return scene.model_copy(update={"items": list(scene.items) + extra})

    def place(self, obj, where, skill_id) -> Receipt:
        self._tube(None)  # a put-back isn't the rehearsed path (it goes only where the item came from)
        try:
            with _span(self.r, "place"):
                return super().place(obj, where, skill_id)
        finally:
            if self.held is None:
                self._arms_back()

    def _surface_spots(self, where: str):
        spots, touch, what = super()._surface_spots(where)
        if where == "tray":
            return spots, touch, what
        back: Optional[np.ndarray] = self.held.picked_from if self.held is not None else None
        if back is None or not spots or not np.allclose(spots[0], back):
            return [], touch, what  # only where it came from: any other real spot is unrehearsed
        return [spots[0]], touch, what
