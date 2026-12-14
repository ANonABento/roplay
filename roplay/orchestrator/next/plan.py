"""Plan once: the decider writes ONE short plan, the harness checks it and runs it without the LLM (prototype).

    plan(steps="fetch item=fries; fetch item=soda; hand_over")

The plan is a list of named steps with named arguments. Steps are tools from the brain's list that the settings
allow in a plan. `validate` refuses a plan that names an unknown step or argument, a value outside the current
choices, or something the state rules out, and lists the valid ones (as the tools do for a bad name); nothing
moves. `PlanRunner` then runs the steps through `ToolBox.call` and hands back ONE receipt: at the end, or at the
first step that did not finish, with what was done and what was left.

Guards:
- the world changed (a stale plan): before each step the order's change count is compared with the plan's start
  and the step is checked again against the choices as they are now; each tool's own guards still run;
- the person spoke (the reflex lane): a `stopped` receipt ends the plan at that step, and `interrupted()` is
  asked before every step, so nothing new starts once someone is talking;
- a model that can't write a valid plan: each bad plan is a refusal listing the valid steps, and after
  `max_bad_plans` of them the plan tool is no longer offered (the single-step tools always are).
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from roplay.orchestrator.tools import PERSONA_ARGS, Arg, ToolBox, ToolSpec
from roplay.storage.schemas import Receipt

PLAN_TOOL = "plan"
STEP_SEP = re.compile(r"[;\n]+")  # between steps
ARG = re.compile(r"(\w+)\s*=\s*")  # "name=" starts an argument; its value runs to the next one
FORMAT = "step arg=value, arg=value; next step ...  (e.g. fetch item=fries; fetch item=soda; hand_over)"
FREE_KINDS = ("item", "text")  # argument kinds with no fixed list: the tool resolves them when it runs


@dataclass(frozen=True)
class PlanSettings:
    """What a plan may hold (a job or a session sets it; nothing here names a job)."""
    steps: Tuple[str, ...]  # tools a plan may name, in the order they are listed to the decider
    max_steps: int  # the most steps in one plan
    max_bad_plans: int  # refused plans in a row before the plan tool is withdrawn


@dataclass(frozen=True)
class PlanStep:
    name: str
    args: Dict[str, str] = field(default_factory=dict)

    def __str__(self) -> str:
        return self.name + ("" if not self.args else " " + ", ".join(f"{k}={v}" for k, v in self.args.items()))


def parse(steps: Any) -> Tuple[List[PlanStep], str]:
    """The decider's `steps` -> (plan, "") or ([], why). Takes the text form (FORMAT) or a JSON list of
    {"step": name, <arg>: value} (a model that writes structured arguments)."""
    if isinstance(steps, str) and steps.lstrip().startswith("["):
        try:
            steps = json.loads(steps)
        except ValueError:
            try:  # ToolBox.call turns every argument into str(): a list arrives as its Python spelling
                steps = ast.literal_eval(steps)
            except (ValueError, SyntaxError) as e:
                return [], f"Not a plan (bad list: {e}). Write: {FORMAT}"
    if isinstance(steps, list):
        out = []
        for s in steps:
            if not isinstance(s, Mapping) or not isinstance(s.get("step"), str):
                return [], f"Not a plan: each step is {{\"step\": name, argument: value}}; got {s!r}. Or write: {FORMAT}"
            out.append(PlanStep(s["step"], {k: str(v) for k, v in s.items() if k != "step"}))
        return (out, "") if out else ([], f"An empty plan. Write: {FORMAT}")
    out = []
    for part in (p.strip() for p in STEP_SEP.split(str(steps))):
        if not part:
            continue
        if part.endswith(")") and "(" in part:  # "fetch(item=fries)", as some models write a call
            part = part[:-1].replace("(", " ", 1).strip()
        name, _, rest = part.partition(" ")
        marks = list(ARG.finditer(rest))
        if rest.strip() and (not marks or rest[:marks[0].start()].strip()):
            return [], f"Not a plan step: {part!r}. Write: {FORMAT}"
        args = {m.group(1): rest[m.end():(marks[k + 1].start() if k + 1 < len(marks) else len(rest))].strip().rstrip(",").strip()
                for k, m in enumerate(marks)}
        out.append(PlanStep(name.strip(), args))
    return (out, "") if out else ([], f"An empty plan. Write: {FORMAT}")


def _asked(spec: ToolSpec) -> List[Arg]:
    """The arguments the decider fills in (the persona's are filled by the toolbox)."""
    return [a for a in spec.args if a.kind not in PERSONA_ARGS]


def allowed_steps(tb: ToolBox, settings: PlanSettings) -> List[str]:
    return [s for s in settings.steps if s in tb.specs]


def validate(plan: Sequence[PlanStep], tb: ToolBox, settings: PlanSettings) -> List[str]:
    """Why the plan may not run (empty: it may). Every problem names the valid choices."""
    steps = allowed_steps(tb, settings)
    bad: List[str] = []
    if len(plan) > settings.max_steps:
        bad.append(f"A plan has at most {settings.max_steps} steps; this one has {len(plan)}.")
    left = list(tb._missing()) if tb.world.order.items and not tb.world.order.served else None
    for k, st in enumerate(plan, 1):
        if st.name not in steps:
            bad.append(f"Step {k}: no step {st.name!r}. Steps: {', '.join(steps)}.")
            continue
        asked = _asked(tb.specs[st.name])
        names = [a.name for a in asked]
        takes = f"{st.name} takes {', '.join(names) or 'no arguments'}"
        if unknown := [a for a in st.args if a not in names]:
            bad.append(f"Step {k}: {takes}; not {', '.join(unknown)}.")
        if missing := [a for a in names if a not in st.args]:
            bad.append(f"Step {k}: {takes}; missing {', '.join(missing)}.")
        for a in asked:
            v = st.args.get(a.name)
            if v is None:
                continue
            ch = tb.choices(a.kind)
            if a.kind == "menu":
                word = tb._menu_word(v) if not tb.open_menu else v
                if word is None:
                    bad.append(f"Step {k}: {tb._not_listed(v)}")
                elif left is not None and not tb.open_menu:
                    if word in left:
                        left.remove(word)
                    else:  # the state rules it out: not (or no longer) wanted
                        bad.append(f"Step {k}: {word} is not left to {st.name}. Still wanted: {', '.join(left) or 'nothing'}.")
            elif ch is not None and a.kind not in FREE_KINDS and v not in ch:
                bad.append(f"Step {k}: no {a.kind.replace('_', ' ')} {v!r}. Choose: {', '.join(ch)}.")
        rb = tb.readback
        if rb is not None and (why := rb.block(st.name, tb.words["who"])):
            bad.append(f"Step {k}: {why}")
    return bad


@dataclass
class PlanRunner:
    tb: ToolBox
    settings: PlanSettings
    interrupted: Callable[[], bool] = lambda: False  # someone is talking / the reply was cancelled

    def _stamp(self) -> int:
        return len(self.tb.world.order.changes)

    def run(self, plan: Sequence[PlanStep]) -> Receipt:
        """Run the steps in order; ONE receipt back. Stops at the first step that doesn't finish (its status and
        sentence are passed on), when the person speaks, or when the order changed under the plan."""
        ran: List[str] = []
        stamp = self._stamp()
        last: Optional[Receipt] = None
        for k, st in enumerate(plan):
            left = [str(s) for s in plan[k:]]
            if self.interrupted():
                return self._back("stopped", st.name, ran, left, f"Plan paused before {st}: the "
                                  f"{self.tb.words['who']} is talking. Nothing new started.")
            if self._stamp() != stamp:
                return self._back("failed", st.name, ran, left, f"Plan dropped before {st}: the "
                                  f"{self.tb.words['request']} changed since it was made. Decide again.")
            if bad := validate([st], self.tb, self.settings):
                return self._back("failed", st.name, ran, left, f"Plan dropped before {st}: {' '.join(bad)}")
            last = self.tb.call(st.name, st.args)
            ran.append(f"{st}: {last.status}")
            if not last.ok:
                status = "stopped" if last.status == "stopped" else "failed"
                return self._back(status, st.name, ran, left[1:], f"Plan stopped at step {k + 1} ({st}): {last.say}",
                                  last)
            if (last.data or {}).get("readback"):  # the harness must speak and wait: the rest is not run
                return self._back("done", None, ran, left[1:], f"Plan paused after {st}: {last.say}", last)
        return self._back("done", None, ran, [], f"Plan done ({len(ran)} steps). {last.say if last else ''}".strip(), last)

    def _back(self, status: str, stage: Optional[str], ran: List[str], left: List[str], say: str,
              last: Optional[Receipt] = None) -> Receipt:
        data: Dict[str, Any] = {"steps": ran, "left": left}
        if last is not None:  # what the brain's loop reads off a receipt (brain.py hear: readback)
            data.update({k: last.data[k] for k in ("readback",) if k in (last.data or {})})
        if left:
            say += f" Not run: {'; '.join(left)}."
        return Receipt(tool=PLAN_TOOL, status=status, stage=stage, say=say, data=data)


class PlanToolBox(ToolBox):
    """A ToolBox with one more tool, `plan`. Everything a plan runs goes through the same `call` as a single
    step, so receipts, the log and the world state are the same either way."""

    def __init__(self, *a, plan: PlanSettings, interrupted: Callable[[], bool] = lambda: False, **kw):
        super().__init__(*a, **kw)
        self.plan_settings, self.bad_plans = plan, 0
        self.planner = PlanRunner(self, plan, interrupted)
        steps = allowed_steps(self, plan)
        self.specs[PLAN_TOOL] = ToolSpec(
            PLAN_TOOL, f"Do several steps in a row without being asked again (at most {plan.max_steps}); you hear "
                       f"back once, at the end or where it stopped. Steps: {', '.join(steps)}.",
            (Arg("steps", "text", FORMAT),))

    @property
    def plan_offered(self) -> bool:
        return self.bad_plans < self.plan_settings.max_bad_plans

    def schemas(self, exclude: Sequence[str] = ("say",)) -> List[dict]:
        return super().schemas(tuple(exclude) + (() if self.plan_offered else (PLAN_TOOL,)))

    def _call(self, name: str, args: Dict[str, str]) -> Receipt:
        if name != PLAN_TOOL:
            return super()._call(name, args)
        if not self.plan_offered:
            return self._refuse(name, args, f"No tool {name!r}. Tools: {', '.join(n for n in self.specs if n != PLAN_TOOL)}.")
        steps, why = parse(args.get("steps", ""))
        bad = [why] if why else validate(steps, self, self.plan_settings)
        if bad:
            self.bad_plans += 1
            return self._refuse(name, args, "Plan not started (nothing moved). " + " ".join(bad))
        self.bad_plans = 0
        return self.planner.run(steps)
