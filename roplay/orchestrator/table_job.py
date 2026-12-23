"""Demo 1 (A4): the brain at a table, putting what it's asked for into the bin.

The same Brain / ToolBox / personas as every job, on the A1 arm path: `SimSkills` drives the twin
(`SimRobot` built from a measured or random tabletop) or the real robot (`RealG2`, same code). The
job is the `cleanup` scenario's (configs/scenarios/cleanup.yaml); its menu is filled here from what's on the table (each
item's kind: "sock roll", "can"), so nothing names items in advance. The reflex lane holds the arm
when the person speaks mid-move (a change of mind), exactly as at the counter.

    from roplay.orchestrator.table_job import table_session
    from roplay.sim.tabletop import random_tabletop
    s = table_session(random_tabletop(3), "rookie", script=[(0.0, "Put the can in the bin, please.")])
    s.run()
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

from roplay.orchestrator.brain import Brain
from roplay.orchestrator.decider import Decider
from roplay.orchestrator.reflex import Ears, Reflex, ScriptedCustomer, Trigger
from roplay.orchestrator.session import Session
from roplay.orchestrator.tools import ToolBox
from roplay.orchestrator.world import WorldState
from roplay.persona import load_persona
from roplay.role import load_role

STATION = "table"  # the robot stands here; the bin is on the table too


class TableToolBox(ToolBox):
    """The table job's toolbox: when the person cuts in mid-move, what's left to do is to hear them
    out first (update the job), not to carry on with what they may no longer want (holding it:
    put it back; mid-reach: "stop, leave it" was followed by "I misunderstood!" and the can binned). The plain hint said "discard <it>" there, since the job hadn't changed yet, and the decider
    binned the sock right after "wait, not the sock!" (twin, 2026-12-01)."""

    def todo(self) -> str:
        w = self.world
        last = next((r for r in reversed(self.log) if r.tool not in ("say", "act")), None)
        if last is not None and last.status == "stopped":  # cut in, and the job hasn't been updated since
            who = self.words["who"]
            if w.holding:
                return (f"the {who} cut in while you hold {w.holding}: if they changed what they want, call order "
                        f"with the new list first; if {w.holding} is no longer wanted, place it back (where: "
                        f"{STATION}); if they still want it, carry on")
            return (f"the {who} cut in before you picked anything up: if they called it off, call order with "
                    f"\"nothing\"; if they changed it, call order with the new list; carry on only if they still "
                    f"want the same")
        return super().todo()


def table_menu(meas) -> dict:
    """word -> label for what's on the table: each item's kind, as the eyes report it."""
    return {it.kind.replace("_", " "): it.kind.replace("_", " ") for it in meas.items}


READBACK_RULE = ("- Each new order is read back to the {who} for you, and nothing that moves runs before their yes. "
                 "If they correct it, call order again with the whole corrected list.")


# With eyes in the loop (TableLive: an open menu, a fresh look per pick) the brain's table is a past look's -- its
# things unnamed ("thing") until a look names one, and things move -- so it may not deny a named thing from memory: it
# orders it and the fetch's look says (live 12-15: "Can you pick up the ball next?" -> no call, "I can't see a ball").
# The twin's closed menu is the table's truth, and the scenario's own rule (say so) stands there (table_bench `missing`).
MISSING_RULE = "If they name something that isn't on the table, say so"  # configs/scenarios/cleanup.yaml rules
EYES_MISSING_RULE = ("Your eyes, not your memory, say what's on the table: when they name something, call `order` "
                     "with it even if your state doesn't show it -- the fetch looks fresh and tells you if it isn't "
                     "there; only then say so")
EYES_STATE_NOTE = ("(Known is from your last look: it may be out of date, and 'thing' means not named yet. Anything "
                   "the {who} names may be there: order it, the fetch looks.)")


def use_eyes(brain) -> None:
    """The brain of a session whose eyes decide what is on the table (TableLive._use_eyes): the scenario's "say so"
    rule becomes EYES_MISSING_RULE and the state block carries EYES_STATE_NOTE (Brain._state, open menu only)."""
    who = brain.role.words.get("who", "person")
    if EYES_MISSING_RULE in brain.system:
        pass
    elif MISSING_RULE in brain.system:
        brain.system = brain.system.replace(MISSING_RULE, EYES_MISSING_RULE)
    else:  # (a job without that rule: the eyes' rule is added, never lost)
        brain.system += f"\n- {EYES_MISSING_RULE}."
    brain.tb.state_note = EYES_STATE_NOTE.format(who=who)


def table_brain(meas, persona, skills, decider: Decider, ears: Ears, role: str = "cleanup",
                readback: bool = False) -> Brain:
    """A Brain for the table job on any backend's skills (twin or robot). `readback`: every new order is read
    back and needs the person's yes before anything moves (roplay.orchestrator.readback; the live session's
    default, TableLive.open)."""
    p = persona if hasattr(persona, "behaviour") else load_persona(persona)
    menu = table_menu(meas)
    rl = load_role(role).model_copy(update={"menu": menu})
    w = WorldState([STATION], p, skills.lib)
    w.at = STATION
    skills.at = STATION
    tb = TableToolBox(w, skills, clips=p.body.clips.all(), stock={lab: STATION for lab in menu.values()}, job=rl,
                 tray_at=STATION)
    b = Brain(tb, decider, rl, p, ears=ears)
    if readback:
        from roplay.orchestrator.readback import ReadBack

        tb.readback = ReadBack(p)  # (wall clock: a person's silence, not the twin's time)
        b.system += "\n" + READBACK_RULE.format(who=rl.words.get("who", "person"))
    return b


def table_session(meas, persona: str, script: Sequence[Tuple[Trigger, str]], decider: Optional[Decider] = None,
                  robot=None, arms: Sequence[str] = ("right",), seed: int = 0,
                  start_joints: Optional[dict] = None, look_again=None) -> Session:
    """A scripted table job: the twin of `meas` (or `robot`, e.g. RealG2: then every pick is rehearsed
    in a fresh twin first, `RehearsedSkills`), the brain, the reflex lane.
    start_joints: the twin's start pose (default: the real robot's crouch, as A1 rehearses from).
    look_again: on the robot, () -> TabletopMeas from the eyes, to find an item again after a miss."""
    from roplay.sim.skills import SimSkills

    if robot is None:
        from roplay.runtime.g2.pick_place import SNAPSHOT, _snapshot_joints
        from roplay.sim.robot import SimRobot
        from roplay.sim.tabletop import to_scene

        robot = SimRobot(seed=seed, scene=to_scene(meas, seed), sensor_noise=False,
                         start_joints=start_joints or _snapshot_joints(SNAPSHOT))
    if getattr(robot, "sees_truth", True):  # the twin
        sk = SimSkills(robot, stationary=True, allow_torso=False, arms=list(arms))
    else:  # the real robot: every pick rehearsed in a fresh twin first
        from roplay.runtime.g2.rehearsed import RehearsedSkills

        sk = RehearsedSkills(robot, stationary=True, allow_torso=False, arms=list(arms), look_again=look_again)
    from roplay.sim.tabletop import pose_stds

    sk.pose_std = pose_stds(meas)  # the eyes' position spreads per item (none in a hand-made scene)
    customer = ScriptedCustomer(list(script), Ears())
    if decider is None:
        from roplay.orchestrator.decider import OpenAIDecider

        decider = OpenAIDecider()
    brain = table_brain(meas, persona, sk, decider, customer.ears)
    from roplay.orchestrator.next.failure_log import attach as log_failures
    log_failures(brain.tb)  # failed / refused receipts -> the factory's failure log ($ROPLAY_FAILURE_LOG=0: off)
    p, w = brain.persona, brain.tb.world

    def on_hold(line):  # body language right away, no LLM
        c = p.body.clips
        clip = c.escalated if w.memory.is_escalated(p) else c.interrupted
        if clip:
            sk.act(clip)

    reflex = Reflex(customer, activity=lambda: sk.activity, on_hold=on_hold)
    robot.reflex = reflex
    s = Session(brain, customer, reflex, sk, robot)
    from roplay.orchestrator.sight import attach_twin
    attach_twin(s, robot, meas)  # twin only (configs/social/sight.yaml switches)
    return s
