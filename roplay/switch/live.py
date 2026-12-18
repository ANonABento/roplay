"""The voice side of scenario switching: one general start, the voice loop talks to whichever scenario is active.

Two ways to run (docs/research/scenario_switch.md 2; scenario_vs_tasks.md):
- **pinned** (a human picked the scenario in the console: today's path, unchanged): only that scenario's tools and
  prompt; no switch tool, no scenario list. Nothing here runs.
- **auto** ($ROPLAY_SCENARIO_SWITCH=auto; default off): the session starts in `social` (or $ROPLAY_SWITCH_FIRST)
  and every scenario's brain also gets `switch_scenario(to, when)` plus a short list of the scenarios (name + one
  line). "Let's play ping pong" -> switch_scenario(ping_pong); "finish cleaning the table, then follow me" ->
  the cleanup calls + switch_scenario(follow, when=after) (queued until the table is done).

    SwitchingVoice   the `respond` the voice loop holds: forwards to the active scenario's BrainVoice; a stop phrase
                     (final, or partial while a controller runs) goes to the switcher first (no LLM)
    SwitchingBrain   `respond.brain` (system_state.follow binds it once): forwards to the active brain; PAUSE /
                     STOP also stop the controllers
    SwitchingTable   run.py's `table` (reflex.trip on a barge-in, item words, close): forwards to the active session;
                     close() closes every live session the switcher built
"""

from __future__ import annotations

import copy
import logging
import os
from typing import Any, Dict, List

from roplay.switch.registry import BACK, ScenarioSpec, registry
from roplay.switch.switcher import ScenarioSwitcher, Slot

log = logging.getLogger("roplay.voice")
ENV = "ROPLAY_SCENARIO_SWITCH"
FIRST_ENV = "ROPLAY_SWITCH_FIRST"
TOOL = "switch_scenario"
CONTEXT_MARK = "\n\n[mode] "
# the parts a call moves (the one-controller rule for calls: refused while a managed controller holds one)
TOOL_PARTS = {"play_point": ("r_arm",), "play_rally": ("r_arm",), "rest": ("r_arm",),
              "fetch": ("r_arm", "l_arm", "torso"), "pick": ("r_arm", "l_arm", "torso"),
              "place": ("r_arm", "l_arm", "torso"), "discard": ("r_arm", "l_arm", "torso"),
              "hand_over": ("r_arm", "l_arm", "torso"), "go_to": ("base",), "follow": ("base",),
              "find": ("base",), "come_back": ("base",), "pass_me": ("base",), "go_around": ("base",)}


def mode() -> str:
    """The selector: off (default: today's start, untouched) | auto | a registry scenario id (pinned to it: only its
    calls, prompt, models and default process; no switch tool)."""
    v = os.environ.get(ENV, "").strip().lower()
    if v in ("auto", "1", "on"):
        return "auto"
    if v and v not in ("0", "off", "false", "no"):
        return registry().resolve(v) or "off"
    return "off"


def scenario_list(reg=None, ids=None) -> str:
    reg = reg or registry()
    return "\n".join(f"- {s.id}: {s.display}" for s in reg.specs.values() if ids is None or s.id in ids)


def tool_spec(sw: ScenarioSwitcher):
    from roplay.orchestrator.tools import Arg, ToolSpec

    return ToolSpec(TOOL, "Change what you are doing (your mode): load another scenario's tools. when=now switches "
                          "at once (what you were doing is kept to come back to); when=after runs it once the current "
                          "work is finished ('finish X, then Y'). to=back returns to what you did before.",
                    (Arg("to", "scenario", "the scenario"), Arg("when", "switch_when", "now or after")))


def _allowed(name: str, allow) -> bool:
    if allow is None or name in ("say", TOOL):
        return True
    return "tool:*" in allow or f"tool:{name}" in allow or (name == "act" and any(a.startswith("gesture:") for a in allow))


def activate(sw: ScenarioSwitcher, slot: Slot, spec: ScenarioSpec, auto: bool = True) -> None:
    """The scenario's face on its session's brain: its allow list over the session's tools, its context line, and
    (auto) the switch tool + the scenario list. Called on every switch into it."""
    brain = getattr(slot.session, "brain", None) or getattr(slot.respond, "brain", None)
    tb = getattr(brain, "tb", None)
    if brain is None or tb is None:
        return
    if slot.base_system is None:
        slot.base_system = str(getattr(brain, "system", ""))
        slot.full_specs = dict(getattr(tb, "offered", None) or tb.specs)
    if not slot.wired:
        _wire(sw, tb)
        slot.wired = True
    full = dict(slot.full_specs or {})
    for k, v in (getattr(tb, "offered", None) or {}).items():  # (nav places taught since: the newest spec)
        full.setdefault(k, v)
    specs = {n: s for n, s in full.items() if _allowed(n, spec.allow)}
    if auto:
        specs[TOOL] = tool_spec(sw)
    tb.specs = specs
    line = spec.context.strip()
    if auto:
        line += f"\nYou can switch mode with {TOOL}:\n{scenario_list(sw.reg, sw.choices())}"
        if sw.stash:
            sid, note = sw.stash[-1]
            line += f"\nBefore this you were {sw.reg.specs[sid].display}" + (f" ({note})" if note else "") + \
                    f"; {TOOL}(to=back) returns there."
    brain.system = slot.base_system + (CONTEXT_MARK + line if line else "")


def _wire(sw: ScenarioSwitcher, tb) -> None:
    inner_call, inner_choices = tb._call, tb.choices

    def _call(name, args):
        if name == TOOL:
            a = dict(args or {})
            return sw.request(a.get("to", ""), a.get("when", "now") or "now")
        parts = TOOL_PARTS.get(name)
        why = sw.manager.holds(parts) if parts else None
        if why:
            from roplay.storage.schemas import Receipt

            return Receipt(tool=name, args=dict(args or {}), status="refused", say=f"Not now: {why}.")
        return inner_call(name, args)

    def choices(kind):
        if kind == "scenario":
            return sw.choices()
        if kind == "switch_when":
            return ["now", "after"]
        return inner_choices(kind)

    tb._call, tb.choices = _call, choices


# --- the proxies ------------------------------------------------------------------------------------------------------
class _Forward:
    """Attribute reads go to the active object; writes are kept and applied to every object, now and later."""

    def __init__(self, sw: ScenarioSwitcher):
        object.__setattr__(self, "_sw", sw)
        object.__setattr__(self, "_sticky", {})

    def _target(self):  # pragma: no cover -- overridden
        raise NotImplementedError

    def _all(self) -> List[Any]:  # pragma: no cover -- overridden
        return []

    def __getattr__(self, name):
        t = self._target()
        if t is None:
            raise AttributeError(name)
        return getattr(t, name)

    def __setattr__(self, name, value):
        self._sticky[name] = value
        for t in self._all():
            try:
                setattr(t, name, value)
            except Exception:  # noqa: BLE001
                pass

    def apply_sticky(self, obj) -> None:
        for k, v in self._sticky.items():
            try:
                setattr(obj, k, v)
            except Exception:  # noqa: BLE001
                pass


class SwitchingBrain(_Forward):
    def _target(self):
        r = self._sw.respond()
        return getattr(r, "brain", None)

    def _all(self):
        return [getattr(s.respond, "brain", None) for s in self._sw.slots.values() if getattr(s.respond, "brain", None)]

    def on_system(self, what: str) -> None:
        self._sw.on_system(what)
        fn = getattr(self._target(), "on_system", None)
        if callable(fn):
            fn(what)


class SwitchingVoice(_Forward):
    def __init__(self, sw: ScenarioSwitcher):
        super().__init__(sw)
        object.__setattr__(self, "brain", SwitchingBrain(sw))

    def _target(self):
        return self._sw.respond()

    def _all(self):
        return [s.respond for s in self._sw.slots.values()]

    def _stop(self, text: str, partial: bool) -> bool:
        from roplay.voice.loop import is_stop

        if not text or not is_stop(text):
            return False
        if partial and not self._sw.manager.controllers():
            return False  # (a partial only matters while a controller runs: today's paths do the rest)
        self._sw.on_stop_word(text, partial=partial)
        return True

    def prepare(self, partial: str) -> None:
        self._stop(partial, True)
        fn = getattr(self._target(), "prepare", None)
        if callable(fn):
            fn(partial)

    def stream(self, text: str, stop=None):
        if self._stop(text, False):
            pass  # (the loop drops a bare stop phrase before stream; a stop inside a longer line still goes on)
        return self._target().stream(text, stop) if stop is not None else self._target().stream(text)

    def stop_heard(self, text: str = "stop") -> None:
        self._sw.on_stop_word(text)
        fn = getattr(self._target(), "stop_heard", None)
        if callable(fn):
            fn(text)

    def __call__(self, text: str):
        return self._target()(text)


class SwitchingTable(_Forward):
    def _target(self):
        return self._sw.session()

    def _all(self):
        return [s.session for s in self._sw.slots.values()]

    def close(self, respond=None, join_s: float = 20.0) -> Dict[str, Any]:
        return self._sw.close(respond, join_s)


def wire_voice(sw: ScenarioSwitcher, auto: bool = True):
    """(SwitchingVoice, SwitchingTable) over a switcher; each switch applies the scenario's face and the kept
    attribute writes (blocked, on_receipt, known_words ...) to the new session's objects."""
    voice, table = SwitchingVoice(sw), SwitchingTable(sw)
    sw.auto = auto

    def on_activate(s, slot, spec):
        activate(s, slot, spec, auto=auto)
        voice.apply_sticky(slot.respond)
        voice.brain.apply_sticky(getattr(slot.respond, "brain", None))
        table.apply_sticky(slot.session)
    sw.on_activate = on_activate
    return voice, table


def build_switching(args, prof, face, ending, build_brain, close_on_exit):
    """run.py's general start (auto): the first scenario's session built through run.py's own `_build_brain` (each
    scenario's session is exactly what its pinned start builds), the others built on their first switch."""
    reg = registry()
    m = mode()
    auto = m == "auto"
    first = (os.environ.get(FIRST_ENV, "").strip() or "social") if auto else m

    def build(spec: ScenarioSpec):
        a = copy.copy(args)
        a.scenario = a.role = spec.session
        a._switch_inner = True
        if spec.nav:
            os.environ.setdefault("ROPLAY_NAV", "1")
        try:
            return build_brain(a, prof, face, None)
        except SystemExit as e:  # its step's fail line is logged
            raise RuntimeError(f"{spec.session} session did not start: {e}") from None

    sw = ScenarioSwitcher(reg, build)
    voice, table = wire_voice(sw, auto=auto)
    rep = sw.enter(first)
    if not rep.ok:
        raise SystemExit(f"scenario switch: {first} refused: {rep.refused}")
    log.info("[voice] switch  %s: started in %s (%.2f s)%s", "auto" if auto else "pinned", first, rep.total_s,
             f"; scenarios: {', '.join(reg.ids())}" if auto else "")
    if ending is not None:
        close_on_exit(table, voice, ending)
    return voice, table
