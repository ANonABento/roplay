"""The tasks the planner can be registered for: which part of its rehearsed run each one is, and how it is judged.

The planner's unit is one rehearsed run (roplay.sim.rehearse): look -> pick -> drop in the bin -> home. A task is a
part of that run, named by the planner tools at its ends (the skills' own activity names on the command tape,
roplay.factory.planner.tape.cut), with what the hand must hold when it starts and the state check that says it
worked. Nothing here knows an item: a new task is a new entry, and the skill, the stages and the gate read it.

    pick        from the start up to the drop: ends holding the item off the table
    place       the drop and the way home: starts holding the item (the pick ran just before), ends with it in the bin
    pick_place  the whole run
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

from roplay.factory.episodes.check import judge_held, judge_state

Check = Callable[[Any, str, Dict[str, Any]], Dict[str, Any]]  # (robot, item, start poses) -> {"ok", "why", ...}
PICK_TOOL, DROP_TOOL = "pick", "discard"  # the planner tools' activity names (roplay.sim.skills.SimSkills)


@dataclass(frozen=True)
class PlannerTask:
    name: str
    summary: str  # the tool description the decider reads
    item_desc: str  # ... and its item argument's
    from_tool: Optional[str]  # the tape part starts at this tool's last run (None: at the tape's start)
    until_tool: Optional[str]  # ... and ends where this tool's last run begins (None: at the tape's end)
    hand: str  # manifest needs.hand: what the hand holds when the task starts
    holds_after: bool  # the item is in the hand when the task ends
    check: Check  # the task's success check on the twin's state (roplay.factory.episodes.check)
    success_words: str  # that check in words (the report and the registered rate's scope)
    # the pick lifts the item itself (False: the drop's carry starts with the lift; only right when the task plays
    # the pick and the drop in one go: roplay.sim.rehearse.run_pick_place)
    merge_lift: bool
    action: Optional[str] = None  # the action-library entry it implements (configs/library/actions/<action>.yaml)
    after: Optional[str] = None  # the task that must have run just before (its rehearsal is this one's plan)

    @property
    def plans(self) -> bool:
        """It starts from a look and plans (rehearses) itself; False: it plays the rest of an earlier task's plan."""
        return self.after is None

    @property
    def leaves_rest(self) -> bool:
        """Its part ends before the rehearsed run does: the rest is kept for the task that follows."""
        return self.until_tool is not None


TASKS: Dict[str, PlannerTask] = {t.name: t for t in (
    PlannerTask("pick", "Pick up an item from the table and hold it (planned and rehearsed in the twin first).",
                "the item to pick up", None, DROP_TOOL, hand="empty", holds_after=True, check=judge_held,
                success_words="the item ends held off the table, nothing else moved", merge_lift=False, action="pick"),
    PlannerTask("place", "Put the item in the hand into the bin and bring the arm back (the rest of the rehearsed "
                         "plan the pick was made with).",
                "the item in the hand", DROP_TOOL, None, hand="holding", holds_after=False, check=judge_state,
                success_words="the item ends in the bin, nothing else moved", merge_lift=False, action="discard",
                after="pick"),
    PlannerTask("pick_place", "Pick up an item from the table, put it into the bin and bring the arm back (planned "
                              "and rehearsed in the twin first).",
                "the item to put into the bin", None, None, hand="empty", holds_after=False, check=judge_state,
                success_words="the item ends in the bin, nothing else moved", merge_lift=True),
)}
TASK_NAMES: Tuple[str, ...] = tuple(TASKS)


def task(name: str) -> PlannerTask:
    if name not in TASKS:
        raise KeyError(f"no planner task {name!r} (tasks: {', '.join(TASKS)})")
    return TASKS[name]
