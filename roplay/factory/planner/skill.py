"""The planner as a registry skill: plan and rehearse in a private twin, then give the robot the rehearsed commands.

This is the code-skill form of the skill manifest (`kind: scripted`, `Skill.run(ctx) -> Receipt`,
roplay.skills.manifest), with the action library's `rehearse` safety mode. One run:

1. Read the scene the caller believes in (`ctx.scene`, manifest `needs.scene`: the TabletopMeas of a look, or a
   Scene) and the robot's joints now.
2. Plan and rehearse the whole pick -> bin -> home in a fresh twin of that scene at those joints
   (`roplay.sim.rehearse.rehearse_grips`: grips, torso and IK, the clearance gate on every physics step, the next
   grip family when the gate refuses one). The rehearsal's twin is the skill's own; the robot it was handed has not
   moved. A rehearsal that does not pass ends the run there: "failed", stage "plan", nothing moved, with the reason.
3. Give the handed robot the part of the rehearsed commands that is this skill's task (roplay.factory.planner.tasks:
   pick / place / pick_place), tick for tick on the rehearsal's clock (roplay.factory.planner.tape.play). The robot
   is the registry's GuardedRobot: every tick is checked there before it is sent.

A refusal says why as data, and where it would work. A run that ends at step 2 carries in its receipt's data:
`cause` (roplay.factory.planner.stand.refusal_cause: which limit bound: the item's reach, the bin's reach with the
item held, no clear grip, the grip's hold, clearance, ...) and `stand` (stand.suggest_stand: the nearest base step
toward what was out of reach at which this same skill's rehearsal passes, found by rehearsing there; `step` is
None, with the reason, when none was found). The skill never steps: the registry's guard refuses a base command in
a skill. The suggestion is for the layer that can move the base (or system 2) to act on: step, look again, call
the skill again. `stand_tries: 0` in the params switches the search off (a refusal is then as quick as before).

A task that ends before the rehearsed run does (pick) keeps the rest of its plan; the task that follows (place)
plays it, but only when the arm is still commanded where that rest starts (roplay.sim.skills.REPLAY_START_TOL, the
planner's own rule for replaying a rehearsed motion). It never plans from a hand that already holds something.

What this is not: on the real robot, grasp and release are closed-loop in `RehearsedSkills` (finger stall, lift
probe, the tube round the rehearsed path). Playing a tape open-loop is right in the twin, where the robot is the
rehearsal's twin again; the manifests this module writes are verified for the twin only, and the skill itself
refuses a real robot (`ctx.real`) until its manifest says `real_ok` for that embodiment: nothing moves.

    m = planner_manifest("planner_pick", "pick", job="handwritten")
    reg.register(m); reg.run("planner_pick", robot, {"item": obj}, {"item": "can_0"}, scene=meas)
"""

from __future__ import annotations

import datetime as _dt
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

from roplay.factory.planner.stand import refusal_cause, suggest_stand
from roplay.factory.planner.tape import SERVO, CommandTape, TapeEvent, cut, duration_s, play, pose_before
from roplay.factory.planner.tasks import PlannerTask, task as task_named
from roplay.skills.manifest import SkillContext, SkillManifest, parse_manifest
from roplay.storage.schemas import Receipt

ENTRY = "roplay.factory.planner.skill:PlannerSkill"
PLANNER = "roplay.sim.rehearse:rehearse_grips"  # provenance.teacher: the code that plans and rehearses
PROFILE = "agibot_g2_omnipicker"
# s: commands.timeout_s. The longest planner run measured in the twin is 43 s (a random table, 12-09); a run twice
# that long is not the plan any more. (Also roplay.factory.gate.student_manifest's limit.)
RUN_TIMEOUT_S = 120.0
# the action library's guards a rehearsed planner run is under (configs/library/actions/_guards.yaml, mode rehearse)
GUARDS = ("twin_rehearsal", "fail_safe_physics", "planner_clearance", "speed_cap", "joint_limits")
PLAN_STAGE = "plan"  # the receipt stage of a run that ended before anything moved


class PlannerParams(BaseModel):
    """The manifest's `params` for a planner skill (strict: an unknown setting is an error, not ignored)."""
    model_config = ConfigDict(extra="forbid")

    task: str  # roplay.factory.planner.tasks.TASKS
    torso: bool = False  # the torso may lean / change its crouch for the pick (rehearse(torso=True))
    # with the torso free, the grasp search also offers grips with a small waist turn (roplay.motion.grasp_search
    # waist_turns; the planner's own option, off by default there). In the twin it answers about half of the
    # "out of reach" refusals from where the robot stands (docs/research/skill_factory_runner.md, "Reach refusals:
    # causes, a base step, the suggestion"); on real looks it was not shown safe (grasp_search_1208.md, "Waist lean")
    waist: bool = False
    arms: Optional[List[str]] = None  # the arms the planner may use (None: every arm)
    prior: bool = False  # rank grips by the real robot's grip log (False: no prior, the same plan every time)
    tries: Optional[int] = Field(default=None, ge=1)  # grips rehearsed before it says no (None: rehearse_grips' own)
    # a refusal's "stand here instead" (roplay.factory.planner.stand.suggest_stand): rehearsals it may spend on
    # finding a stance (None: stand_tries_default; 0: no suggestion), and the furthest stance it may name, m (None:
    # stand_max_default)
    stand_tries: Optional[int] = Field(default=None, ge=0)
    stand_max_m: Optional[float] = Field(default=None, gt=0)


@dataclass
class Plan:
    """A rehearsal that passed: its commands, and where the robot was commanded when it started."""
    item: str
    events: List[TapeEvent]
    start: Dict[str, float]  # commanded joints at the rehearsal's start
    rehearsal: Dict[str, Any] = field(default_factory=dict)  # what the rehearsal said (grip, tries, timing)
    cause: Optional[Dict[str, Any]] = None  # why it did not pass, as data (stand.refusal_cause); None: it passed
    joints: Dict[str, float] = field(default_factory=dict)  # measured joints the rehearsal started from


class PlanStore:
    """The rest of a rehearsed plan, kept between the task that planned it and the task that finishes it (pick ->
    place), by item. In this process only: a plan is commands for the twin it was rehearsed in, not a record."""

    def __init__(self) -> None:
        self._plans: Dict[str, Plan] = {}

    def keep(self, plan: Plan, limit: int) -> None:
        """`limit`: how many held items there can be (one per arm); older plans go."""
        self._plans.pop(plan.item, None)
        self._plans[plan.item] = plan
        while len(self._plans) > max(1, limit):
            self._plans.pop(next(iter(self._plans)))

    def get(self, item: str) -> Optional[Plan]:
        return self._plans.get(item)

    def drop(self, item: str) -> None:
        self._plans.pop(item, None)

    def __contains__(self, item: str) -> bool:
        return item in self._plans


PLANS = PlanStore()


def rehearsal_note(out: Mapping[str, Any], wall_s: float) -> Dict[str, Any]:
    """What a rehearsal said, small enough for a receipt: verdict, reason, its bucket (the bench's), grip, tries."""
    from roplay.sim.grasp_bench import reason

    pick = (out.get("pick") or {}).get("data") or {}
    return {"ok": bool(out.get("ok")), "why": str(out.get("why", ""))[:300], "label": reason(dict(out)),
            "grip": pick.get("grip"), "tries": [dict(t, why=str(t.get("why"))[:160]) for t in out.get("tries", [])],
            "hits": list(out.get("hits", []))[:5], "t_sim_s": out.get("t_sim_s"), "wall_s": round(wall_s, 2)}


def rehearsal(scene, item: str, joints: Mapping[str, float], params: PlannerParams, viewer=None) -> Dict[str, Any]:
    """The planner's rehearsal of the whole run for `item` in a fresh twin of `scene` with the robot at `joints`,
    under a planner skill's settings (rehearse_grips' own result). The one place those settings become planner
    arguments: the skill plans through it, and so does anything that asks "would this skill's rehearsal pass
    there" (roplay.factory.planner.stand). A rehearsal that crashes is one that did not pass."""
    from roplay.motion.grasp_search import waist_turns
    from roplay.sim.rehearse import rehearse_grips

    kw: Dict[str, Any] = {"torso": params.torso, "arms": params.arms, "viewer": viewer,
                          "merge_lift": task_named(params.task).merge_lift}
    if not params.prior:
        kw["prior"] = False
    if params.tries is not None:
        kw["tries"] = params.tries
    try:
        with waist_turns(True if params.waist else None):  # (None: the planner's own default, as before)
            return rehearse_grips(scene, item, dict(joints), **kw)
    except Exception as e:  # noqa: BLE001 -- nothing moves on a rehearsal that did not finish
        return {"item": item, "ok": False, "why": f"the rehearsal crashed ({type(e).__name__}: {e})"}


def stand_words(stand: Optional[Mapping[str, Any]]) -> str:
    """A suggestion as a clause for the refusal's sentence ('' when there is none to give)."""
    step = (stand or {}).get("step")
    if not step:
        return ""
    side = "left" if step["dy"] >= 0 else "right"
    return (f". From {abs(step['dx']) * 100:.0f} cm {'ahead' if step['dx'] >= 0 else 'back'} and "
            f"{abs(step['dy']) * 100:.0f} cm to the {side} of here the rehearsal passes")


class PlannerSkill:
    """The registry entry (module doc). One instance per manifest; it holds no state between runs (the rest of a
    plan lives in PLANS)."""

    def __init__(self, manifest: SkillManifest):
        self.params = PlannerParams.model_validate(manifest.params)
        self.task: PlannerTask = task_named(self.params.task)

    # --- planning -----------------------------------------------------------------------------------------------
    def plan(self, ctx: SkillContext, item: str) -> Plan:
        """Rehearse the whole run for `item` in a fresh twin of ctx.scene at the robot's joints now. The Plan's
        `rehearsal["ok"]` says whether it passed; its events are the commands of the last grip tried."""
        r = ctx.robot
        names = list(r.profile.joints)
        joints = dict(zip(names, r.joint_positions(names), strict=True))
        start = dict(zip(names, r.commanded_positions(names), strict=True))
        tape = CommandTape()
        t0 = time.perf_counter()
        out = rehearsal(ctx.scene, item, joints, self.params, viewer=tape)
        return Plan(item, list(tape.events), start, rehearsal_note(out, time.perf_counter() - t0),
                    cause=refusal_cause(out), joints=joints)

    def stand(self, ctx: SkillContext, plan: Plan) -> Optional[Dict[str, Any]]:
        """Where the robot should stand instead for a plan that did not pass (stand.suggest_stand), with the wall
        time the search took; None when the params switch it off."""
        p = self.params
        if p.stand_tries == 0:
            return None
        t0 = time.perf_counter()
        out = suggest_stand(ctx.scene, plan.item, plan.joints, p, plan.cause, tries=p.stand_tries,
                            max_step_m=p.stand_max_m)
        return {**out, "wall_s": round(time.perf_counter() - t0, 2)}

    # --- the run ------------------------------------------------------------------------------------------------
    def run(self, ctx: SkillContext) -> Receipt:
        t, name = self.task, ctx.manifest.name
        obj = next(iter(ctx.objects.values()), None)
        if obj is None:
            return ctx.receipt("failed", f"{name} was given no item. Nothing moved.", PLAN_STAGE)
        item = obj.object_id

        def not_started(why: str, **data: Any) -> Receipt:
            return ctx.receipt("failed", f"Not started: {why}. Nothing moved.", PLAN_STAGE, moved=False, **data)

        ver = ctx.manifest.verified_on(ctx.robot.profile.embodiment_id)
        if ctx.real and not (ver is not None and ver.real_ok):
            return not_started(f"{name} gives the robot its rehearsed commands open-loop, which is verified in the "
                               f"twin only; it is not cleared for the real robot (real_ok)")
        if t.plans:
            if not any(getattr(i, "name", None) == item for i in getattr(ctx.scene, "items", [])):
                return not_started(f"{item} is not in the scene I was given")
            ctx.doing("rehearse")
            plan = self.plan(ctx, item)
            if not plan.rehearsal["ok"]:
                ctx.doing("stand")
                stand = self.stand(ctx, plan)
                return not_started(f"the twin rehearsal of {item} did not pass ({plan.rehearsal['why']})"
                                   + stand_words(stand), rehearsal=plan.rehearsal, cause=plan.cause, stand=stand)
        else:
            plan = PLANS.get(item)
            if plan is None:
                return not_started(f"there is no rehearsed plan for {item} in the hand; it must be picked up by "
                                   f"the planner's {t.after} skill just before")
        try:
            a, b = cut(plan.events, t.from_tool, t.until_tool)
        except LookupError as e:
            return not_started(str(e), rehearsal=plan.rehearsal)
        part = plan.events[a:b]
        if off := self._start_off(ctx, plan, a, part):
            return not_started(off, rehearsal=plan.rehearsal)
        ticks = play(part, ctx.robot, ctx.doing)
        if t.leaves_rest:
            PLANS.keep(plan, limit=len(ctx.robot.profile.arms))
        else:
            PLANS.drop(item)  # (played to its end: a plan is never played twice)
        grip = plan.rehearsal.get("grip") or ""
        arm = next((n for n in ctx.robot.profile.arms if grip.startswith(f"{n[0]}:")), None)
        dt = 1.0 / ctx.robot.profile.control.joint_servo_rate_hz
        say = (f"Holding {item}." if t.holds_after else f"{item} is in the bin; the arm is back.")
        return ctx.receipt("done", say, None, holding=item if t.holds_after else None, arm=arm, grip=grip or None,
                           moved=True, ticks=ticks, played_s=round(duration_s(part, dt), 2), task=t.name,
                           rehearsal=plan.rehearsal)

    @staticmethod
    def _start_off(ctx: SkillContext, plan: Plan, index: int, part: Sequence[TapeEvent]) -> Optional[str]:
        """Why the part from `index` may not be played from where the arm is commanded now (None: it may): every
        joint the part moves must be within REPLAY_START_TOL of where the rehearsal had it then."""
        from roplay.sim.skills import REPLAY_START_TOL

        want = {**plan.start, **pose_before(plan.events, index)}
        names = sorted({n for e in part if e.kind == SERVO for n in e.names if n in want})
        if not names:
            return None
        now = ctx.robot.commanded_positions(names)
        j, off = max(((n, abs(q - want[n])) for n, q in zip(names, now, strict=True)), key=lambda x: x[1])
        if off > REPLAY_START_TOL:
            return (f"the arm is not where the rehearsed plan starts ({j} is {off * 1e3:.0f} mrad off, limit "
                    f"{REPLAY_START_TOL * 1e3:.0f})")
        return None


def planner_manifest(name: str, task: str, *, job: str = "handwritten", torso: bool = False, waist: bool = False,
                     arms: Optional[Sequence[str]] = None, tries: Optional[int] = None, prior: bool = False,
                     stand_tries: Optional[int] = None, stand_max_m: Optional[float] = None, profile: str = PROFILE, version: str = "0", dataset: Optional[str] = None,
                     commit: Optional[str] = None, note: Optional[str] = None) -> SkillManifest:
    """The manifest of the planner registered for `task` (roplay.factory.planner.tasks): a scripted skill whose
    entry is the planner itself, rehearse mode, on the twin's profile, with nothing measured yet (the register
    stage adds the gate's rates). It may command every arm the planner may use, the torso and those arms' grippers.
    waist, stand_tries / stand_max_m: PlannerParams' (waist-turn grips; a refusal's "stand here instead")."""
    from roplay.embodiment.profile import load_profile

    t, P = task_named(task), load_profile(profile)
    use = list(arms) if arms else list(P.arms)
    if bad := [a for a in use if a not in P.arms]:
        raise ValueError(f"arms {bad} are not arms of {profile} ({', '.join(P.arms)})")
    # (the planner also streams the arm it does not use, to hold it: every arm is in the commands)
    return parse_manifest({
        "name": name, "version": version, "summary": t.summary, "kind": "scripted", "entry": ENTRY,
        "action": t.action, "args": [{"name": "item", "kind": "item", "desc": t.item_desc}],
        "needs": {"hand": t.hand, "scene": True},
        "safety": {"mode": "rehearse", "guards": list(GUARDS)},
        "commands": {"joints": [f"arm:{a}" for a in P.arms] + list(P.groups["body"]),
                     "end_effectors": [P.arms[a].end_effector for a in use], "timeout_s": RUN_TIMEOUT_S},
        "params": PlannerParams(task=t.name, torso=torso, waist=waist, arms=list(arms) if arms else None,
                                prior=prior, tries=tries, stand_tries=stand_tries,
                                stand_max_m=stand_max_m).model_dump(exclude_none=True),
        "verified_embodiments": {P.embodiment_id: {"note": "twin only; not gated yet"}},
        "provenance": {"job": job, "made": _dt.date.today().isoformat(), "teacher": PLANNER, "dataset": dataset,
                       "commit": commit,
                       "note": note or "planner skill: nothing was trained; the implementation is the planner itself "
                                       "(plan + twin rehearsal, then the rehearsed commands)"}},
        f"planner_manifest({name})")
