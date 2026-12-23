"""Routines as data, and the executor that runs one through a ToolBox without the LLM (prototype).

    from roplay.orchestrator.next.routine import load_routines, RoutineRunner, RoutineToolBox
    routines = load_routines()                               # configs/routines/*.yaml
    tb = RoutineToolBox(world, skills, routines=routines, ...)   # a ToolBox whose `fetch` runs the data
    tb.call("fetch", {"item": "fries"})

A routine is a list of named steps. Each step is a tool from the brain's tool list (run through `ToolBox.call`,
so the tool's own guards, world updates and log stay as they are) or a named effect. Per step: when to skip it,
what to remember after it, and what to try when it fails (`on_fail`: named rules, in order). A step that still
has not finished ends the routine with one receipt naming the step (`failed` / `stopped` templates); the end
receipt carries the list of steps and the last receipt's check fields.

What a routine may name is a small vocabulary kept here (BINDERS, CONDITIONS, EFFECTS, RULES): the routine file
says which and in what order; `check` refuses a file that names anything else, listing the valid names.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from roplay.orchestrator.next.receipts import MISSING, dig
from roplay.orchestrator.tools import TRAY, ToolBox, dest_words
from roplay.storage.schemas import Receipt

ROUTINE_DIR = Path(__file__).resolve().parents[3] / "configs" / "routines"
VAR = "$"  # a step argument starting with this is a variable ("$station")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Fallback(_Strict):
    """What to try when a step failed: a rule from RULES, applied when the receipt matches `when`."""
    rule: str
    when: Dict[str, Any] = Field(default_factory=dict)  # stage / status / data.<path>: a value, or a list of them
    steps: List[str] = Field(default_factory=list)  # ids of earlier steps the rule runs again first
    times: int = Field(default=1, ge=1)


class Step(_Strict):
    id: str
    tool: Optional[str] = None  # a tool from the brain's list
    effect: Optional[str] = None  # or a name in EFFECTS (no receipt)
    args: Dict[str, str] = Field(default_factory=dict)  # literal, or "$variable"
    skip_if: Optional[str] = None  # names in CONDITIONS
    only_if: Optional[str] = None
    keep: Dict[str, str] = Field(default_factory=dict)  # variable -> what to read after the step (READINGS)
    on_fail: List[Fallback] = Field(default_factory=list)

    @model_validator(mode="after")
    def _one_kind(self):
        if (self.tool is None) == (self.effect is None):
            raise ValueError(f"step {self.id!r}: exactly one of tool / effect")
        return self


class Refusal(_Strict):
    if_: str = Field(alias="if")  # a name in CONDITIONS
    say: str


class Note(_Strict):
    """A tail for the end line, chosen by the last receipt's data."""
    when: Dict[str, Any] = Field(default_factory=dict)  # data key -> the exact value
    has: Optional[str] = None  # a data key that must be set
    add: str


class Done(_Strict):
    say: str
    notes: List[Note] = Field(default_factory=list)
    carry: List[str] = Field(default_factory=list)  # the last receipt's data keys copied into the routine's


class Routine(_Strict):
    name: str
    summary: str
    args: List[str] = Field(default_factory=list)
    bind: Optional[str] = None  # a name in BINDERS: the routine's variables from its arguments and the state
    refuse: List[Refusal] = Field(default_factory=list)
    steps: List[Step] = Field(min_length=1)
    done: Done
    failed: str
    stopped: str

    @model_validator(mode="after")
    def _ids(self):
        ids = [s.id for s in self.steps]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate step ids {ids}")
        for k, s in enumerate(self.steps):
            for f in s.on_fail:
                if bad := [x for x in f.steps if x not in ids[:k]]:
                    raise ValueError(f"step {s.id!r}: on_fail names steps that don't come before it: {bad}")
        return self

    def step(self, sid: str) -> Step:
        return next(s for s in self.steps if s.id == sid)


class RoutineError(ValueError):
    """A routine file that doesn't load or names something outside the vocabulary."""


def parse_routine(data: Any, where: str = "routine") -> Routine:
    try:
        return Routine.model_validate(data)
    except ValueError as e:
        raise RoutineError(f"{where}: {e}") from None


def load_routines(directory: str | Path = ROUTINE_DIR) -> Dict[str, Routine]:
    out: Dict[str, Routine] = {}
    for p in sorted(Path(directory).glob("*.yaml")):
        if p.name.startswith("_"):
            continue
        r = parse_routine(yaml.safe_load(p.read_text()), str(p))
        if r.name != p.stem:
            raise RoutineError(f"{p}: name {r.name!r} != file name {p.stem!r}")
        out[r.name] = r
    return out


# --- a run's state ------------------------------------------------------------------------------------------------
@dataclass
class Run:
    """One run of a routine: its variables, the step list for the end receipt, the toolbox it runs on."""
    tb: ToolBox
    routine: Routine
    vars: Dict[str, Any]
    steps: List[str] = field(default_factory=list)

    def call(self, name: str, args: Mapping[str, str]) -> Receipt:
        """One tool step through the toolbox (the `step` of ToolBox._fetch)."""
        r = self.tb.call(name, dict(args))
        self.steps.append(f"{name}: {r.status}")
        return r

    def args_of(self, step: Step) -> Dict[str, str]:
        return {k: (self.vars[v[len(VAR):]] if v.startswith(VAR) else v) for k, v in step.args.items()}

    def run_step(self, step: Step) -> Receipt:
        r = self.call(step.tool, self.args_of(step))
        self.remember(step)
        return r

    def remember(self, step: Step) -> None:
        for var, reading in step.keep.items():
            self.vars[var] = READINGS[reading](self)


# --- the vocabulary -------------------------------------------------------------------------------------------------
def _stocked_item(tb: ToolBox, args: Mapping[str, str]) -> Dict[str, Any]:
    """item -> the menu word, its label, the object remembered (or None), the station it is at or kept at, and
    where the job delivers (ToolBox._fetch's first lines)."""
    item = args["item"]
    word = tb._menu_word(item)
    label = tb.menu.get(word, item) if word else item
    known, _ = tb.world.resolve(label, tb.skills.now())
    station = known.station if known is not None else tb.stock.get(label)
    return {"item": item, "word": word, "label": label, "known": known, "station": station, "deliver": tb.deliver,
            "dest": tb.tray_at if tb.deliver == TRAY else tb.deliver, "dest_words": dest_words(tb.deliver)}


BINDERS: Dict[str, Callable[[ToolBox, Mapping[str, str]], Dict[str, Any]]] = {"stocked_item": _stocked_item}

CONDITIONS: Dict[str, Callable[[Run], bool]] = {
    "holding": lambda run: bool(run.tb.world.holding),
    "no_station": lambda run: run.vars.get("station") is None,
    "at_station": lambda run: run.tb.world.at == run.vars["station"],
    "remembers": lambda run: run.tb.world.persona.behaviour.takes_shortcuts and run.vars.get("known") is not None,
    "to_bin": lambda run: run.tb.deliver == "bin",
}

READINGS: Dict[str, Callable[[Run], Any]] = {"holding": lambda run: run.tb.world.holding}


def _more_to_come(run: Run) -> None:
    """Tell a backend that has the hint whether more of the request follows this item."""
    sk = run.tb.skills
    if hasattr(sk, "then_ready"):
        rest = list(run.tb._missing())
        if run.vars.get("word") in rest:
            rest.remove(run.vars["word"])
        sk.then_ready = bool(rest)


EFFECTS: Dict[str, Callable[[Run], None]] = {"more_to_come": _more_to_come}


def _other_candidate(run: Run, step: Step, fb: Fallback, r: Receipt) -> Receipt:
    """The next item of the same kind seen at the station (surest first, sure enough), until one works or none
    is left."""
    w, label, station = run.tb.world, run.vars["label"], run.vars["station"]
    tried = {r.args.get("item")}
    while r.status == "failed" and matches(r, fb.when):
        o = next((ob for oid, ob, c in w.known(run.tb.skills.now()) if ob.label == label and oid not in tried
                  and ob.station == station and c >= w.persona.memory.forget_threshold), None)
        if o is None:
            break
        tried.add(o.object_id)
        r = run.call(step.tool, {**run.args_of(step), "item": o.object_id})
    return r


def _toolbox_pick_again(run: Run, step: Step, fb: Fallback, r: Receipt) -> Receipt:
    """The robot's own retry policy, kept in one place: ToolBox._pick_again."""
    return run.tb._pick_again(r, run.vars["label"], run.vars["station"], run.call)


def _redo(run: Run, step: Step, fb: Fallback, r: Receipt) -> Receipt:
    """Run the named earlier steps again (plain, without their own fallbacks), then this step again; up to
    `times`. An earlier step that doesn't finish is the routine's last receipt."""
    left = fb.times
    while left and r.status == "failed" and matches(r, fb.when):
        left -= 1
        for sid in fb.steps:
            r = run.run_step(run.routine.step(sid))
            if not r.ok:
                return r
        r = run.run_step(step)
    return r


RULES: Dict[str, Callable[[Run, Step, Fallback, Receipt], Receipt]] = {
    "other_candidate": _other_candidate, "toolbox_pick_again": _toolbox_pick_again, "redo": _redo}


def matches(r: Receipt, when: Mapping[str, Any]) -> bool:
    """Does the receipt match every `when` entry? Keys: stage, status, data.<path>; a list = any of its values."""
    for key, want in when.items():
        got = dig(r.data or {}, key[len("data."):]) if key.startswith("data.") else getattr(r, key, MISSING)
        if got is MISSING or (got not in want if isinstance(want, list) else got != want):
            return False
    return True


def check(routine: Routine, tools: Sequence[str]) -> List[str]:
    """What the routine names that doesn't exist (empty: it may run), each with the valid names."""
    bad: List[str] = []

    def known(kind: str, name: Optional[str], valid) -> None:
        if name is not None and name not in valid:
            bad.append(f"No {kind} {name!r}. Choose: {', '.join(sorted(valid))}.")

    known("binder", routine.bind, BINDERS)
    for rf in routine.refuse:
        known("condition", rf.if_, CONDITIONS)
    for s in routine.steps:
        known("tool", s.tool, tools)
        known("effect", s.effect, EFFECTS)
        known("condition", s.skip_if, CONDITIONS)
        known("condition", s.only_if, CONDITIONS)
        for reading in s.keep.values():
            known("reading", reading, READINGS)
        for f in s.on_fail:
            known("rule", f.rule, RULES)
    return bad


# --- the executor -------------------------------------------------------------------------------------------------
class RoutineRunner:
    def __init__(self, tb: ToolBox):
        self.tb = tb

    def run(self, routine: Routine, args: Mapping[str, str]) -> Receipt:
        """Run `routine`; returns its one receipt (the tool steps' own receipts are in the toolbox's log)."""
        tb, args = self.tb, {k: str(v) for k, v in args.items()}
        if bad := check(routine, list(tb.specs)):
            return Receipt(tool=routine.name, args=args, status="refused", say=" ".join(bad))
        if miss := [a for a in routine.args if a not in args]:
            return Receipt(tool=routine.name, args=args, status="refused", say=f"{routine.name} needs {miss[0]!r}.")
        run = Run(tb, routine, {**args, "routine": routine.name})
        if routine.bind:
            run.vars.update(BINDERS[routine.bind](tb, args))
        for rf in routine.refuse:
            if CONDITIONS[rf.if_](run):
                return Receipt(tool=routine.name, args=args, status="refused", say=self._fill(rf.say, run))
        r: Optional[Receipt] = None
        for step in routine.steps:
            if (step.skip_if and CONDITIONS[step.skip_if](run)) or (step.only_if and not CONDITIONS[step.only_if](run)):
                continue
            if step.effect:
                EFFECTS[step.effect](run)
                continue
            r = run.call(step.tool, run.args_of(step))
            for fb in step.on_fail:
                if r.status == "failed" and matches(r, fb.when):
                    r = RULES[fb.rule](run, step, fb, r)
            if not r.ok:
                return self._unfinished(run, args, r)
            run.remember(step)
        return self._done(run, args, r)

    def _fill(self, text: str, run: Run, **more: Any) -> str:
        return text.format(**{**run.vars, "holding": self.tb.world.holding, **more})

    def _unfinished(self, run: Run, args: Dict[str, str], r: Receipt) -> Receipt:
        """A step that was stopped (the person cut in) or failed: one receipt naming the step, for the decider."""
        stopped = r.status == "stopped"
        text = run.routine.stopped if stopped else run.routine.failed
        return Receipt(tool=run.routine.name, args=args, status="stopped" if stopped else "failed", stage=r.tool,
                       say=self._fill(text, run, tool=r.tool, say=r.say), data={"steps": run.steps})

    def _done(self, run: Run, args: Dict[str, str], last: Optional[Receipt]) -> Receipt:
        done, d = run.routine.done, (last.data or {}) if last is not None else {}
        tail = next((n.add for n in done.notes
                     if all(k in d and d[k] is v if isinstance(v, bool) else d.get(k) == v for k, v in n.when.items())
                     and (n.has is None or d.get(n.has))), "")
        say = self._fill(done.say, run) + tail.format(**d)
        return Receipt(tool=run.routine.name, args=args, status="done", say=say,
                       data={"steps": run.steps, **{k: d[k] for k in done.carry if k in d}})


class RoutineToolBox(ToolBox):
    """A ToolBox whose `fetch` runs the routine file instead of the hand-written `_fetch`. The fetch tool's own
    checks before the routine (the menu word, the order on record, the try cap: ToolBox._call) are unchanged."""

    def __init__(self, *a, routines: Optional[Mapping[str, Routine]] = None, **kw):
        super().__init__(*a, **kw)
        self.routines = dict(routines if routines is not None else load_routines())
        self.runner = RoutineRunner(self)

    def _fetch(self, item: str) -> Receipt:
        return self.runner.run(self.routines["fetch"], {"item": item})
