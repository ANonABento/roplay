"""Plan once: parsing, validation (unknown steps / arguments refused with the valid ones), the runner's guards,
and the decider calls a task takes with and without a plan (the real Brain loop, a scripted decider)."""

from roplay.orchestrator.brain import Brain
from roplay.orchestrator.decider import Decision, ScriptedDecider
from roplay.orchestrator.next.plan import PLAN_TOOL, PlanSettings, PlanStep, PlanToolBox, parse, validate
from roplay.orchestrator.next.routine import RoutineToolBox, load_routines
from roplay.orchestrator.tools import ToolBox
from roplay.orchestrator.world import WorldState
from roplay.persona import load_all
from roplay.role import load_role
from roplay.skills import load_library
from tests.test_brain_next_routine import CLOSE, STOCK, STOP, Scripted
from tests.test_tools import PLACES

ROLE = load_role()
SETTINGS = PlanSettings(steps=("fetch", "place", "discard", "hand_over"), max_steps=6, max_bad_plans=2)
PATIENT = PlanSettings(steps=SETTINGS.steps, max_steps=SETTINGS.max_steps, max_bad_plans=100)
TWO = "fetch item=fries; fetch item=soda; hand_over"


def _box(cls=PlanToolBox, script=None, persona="rookie", **kw):
    sk = Scripted(script)
    w = WorldState(PLACES, load_all()[persona], load_library())
    if issubclass(cls, PlanToolBox):
        kw.setdefault("plan", SETTINGS)
    return cls(w, sk, menu=ROLE.menu, stock=STOCK, **kw), sk, w


def D(say="", tool=None, **args):
    return Decision(say, tool, args)


class Counting(ScriptedDecider):
    calls = 0

    def decide(self, messages, tools):
        self.calls += 1
        return super().decide(messages, tools)


# --- parsing ---------------------------------------------------------------------------------------------------
def test_a_plan_is_named_steps_with_named_arguments():
    want = [PlanStep("fetch", {"item": "fries"}), PlanStep("fetch", {"item": "soda"}), PlanStep("hand_over")]
    assert parse(TWO) == (want, "")
    assert parse("fetch(item=fries)\nfetch(item=soda)\nhand_over()") == (want, "")
    assert parse('[{"step": "fetch", "item": "fries"}, {"step": "fetch", "item": "soda"}, {"step": "hand_over"}]') == (want, "")
    assert parse(str([{"step": "fetch", "item": "fries"}]))[0] == want[:1]  # a list as ToolBox.call spells it
    assert parse("place item=white cube, where=tray")[0] == [PlanStep("place", {"item": "white cube", "where": "tray"})]
    for bad in ("", " ; ", "fetch the fries", "[1, 2]", "[oops"):
        steps, why = parse(bad)
        assert steps == [] and "fetch item=fries" in why, bad  # the refusal shows the format


# --- validation --------------------------------------------------------------------------------------------------
def test_a_valid_plan_is_accepted():
    tb, _, _ = _box()
    tb.call("order", {"items": "fries, soda"})
    assert validate(parse(TWO)[0], tb, SETTINGS) == []


def test_unknown_steps_and_arguments_are_refused_with_the_valid_ones_and_nothing_moves():
    tb, sk, _ = _box(plan=PATIENT)  # (many bad plans in a row here: the tool must stay offered)
    tb.call("order", {"items": "fries, soda"})
    r = tb.call(PLAN_TOOL, {"steps": "fetch item=fries; juggle item=soda; hand_over style=slide"})
    assert r.status == "refused" and not sk.calls
    assert "Step 2: no step 'juggle'. Steps: fetch, place, discard, hand_over." in r.say
    assert "Step 3: hand_over takes no arguments; not style." in r.say  # the persona's argument is not the decider's
    r = tb.call(PLAN_TOOL, {"steps": "fetch thing=fries"})
    assert "Step 1: fetch takes item; not thing." in r.say and "Step 1: fetch takes item; missing item." in r.say
    r = tb.call(PLAN_TOOL, {"steps": "fetch item=milkshake"})
    assert "Not on the menu: milkshake. Menu: burger, fries, soda." in r.say
    r = tb.call(PLAN_TOOL, {"steps": "place item=fries, where=moon"})
    assert "Step 1: no where 'moon'. Choose: tray, counter, drinks, fries, burgers, trash." in r.say
    r = tb.call(PLAN_TOOL, {"steps": "go_to place=fries"})  # a real tool, but not one a plan may hold
    assert "no step 'go_to'. Steps: fetch, place, discard, hand_over." in r.say and not sk.calls
    r = tb.call(PLAN_TOOL, {"steps": "; ".join(["fetch item=fries"] * 7)})
    assert "at most 6 steps; this one has 7" in r.say


def test_a_plan_the_state_rules_out_is_refused():
    tb, sk, _ = _box()
    tb.call("order", {"items": "fries"})
    r = tb.call(PLAN_TOOL, {"steps": "fetch item=fries; fetch item=soda"})  # soda was never ordered
    assert r.status == "refused" and "Step 2: soda is not left to fetch. Still wanted: nothing." in r.say and not sk.calls
    r = tb.call(PLAN_TOOL, {"steps": "fetch item=fries; fetch item=fries"})  # one ordered, two planned
    assert r.status == "refused" and "Step 2: fries is not left to fetch" in r.say


# --- running -----------------------------------------------------------------------------------------------------
def test_a_plan_runs_the_same_steps_as_the_single_calls():
    one, sk1, w1 = _box(ToolBox)
    for name, args in (("order", {"items": "fries, soda"}), ("fetch", {"item": "fries"}), ("fetch", {"item": "soda"}),
                       ("hand_over", {})):
        one.call(name, args)
    tb, sk, w = _box()
    tb.call("order", {"items": "fries, soda"})
    r = tb.call(PLAN_TOOL, {"steps": TWO})
    assert r.ok and r.data == {"steps": ["fetch item=fries: done", "fetch item=soda: done", "hand_over: done"], "left": []}
    assert r.say == "Plan done (3 steps). Tray slid to the customer."
    assert sk.calls == sk1.calls and w.order.served and w1.order.served
    assert [(x.tool, x.status) for x in tb.log if x.tool != PLAN_TOOL] == [(x.tool, x.status) for x in one.log]


def test_a_failed_step_hands_back_at_once_with_what_was_left():
    tb, sk, w = _box(script={"pick": [None, CLOSE, CLOSE]})
    tb.call("order", {"items": "fries, soda"})
    r = tb.call(PLAN_TOOL, {"steps": TWO})
    assert (r.status, r.stage) == ("failed", "fetch")
    assert r.say.startswith("Plan stopped at step 2 (fetch item=soda): Unsure: fetch soda stopped at pick")
    assert r.say.endswith("Not run: hand_over.") and r.data["left"] == ["hand_over"]
    assert w.on_tray == ["fry_carton_0"] and not w.order.served and ("hand_over", "slide_tray_forward") not in sk.calls


def test_the_reflex_lane_ends_a_plan_mid_step_and_between_steps():
    tb, sk, w = _box(script={"pick": [STOP]})
    tb.call("order", {"items": "fries, soda"})
    r = tb.call(PLAN_TOOL, {"steps": TWO})
    assert (r.status, r.stage) == ("stopped", "fetch") and r.data["left"] == ["fetch item=soda", "hand_over"]
    assert w.holding == "fry_carton_0"  # the receipt's own truth, as with a single fetch
    # someone starts talking while a step runs, with no hold (nothing was moving): nothing new starts
    talking = []
    tb, sk, w = _box(interrupted=lambda: bool(talking))
    tb.call("order", {"items": "fries, soda"})
    real = sk.place
    sk.place = lambda *a: (talking.append(1), real(*a))[1]
    r = tb.call(PLAN_TOOL, {"steps": TWO})
    assert r.status == "stopped" and r.say.startswith("Plan paused before fetch item=soda: the customer is talking.")
    assert r.data["steps"] == ["fetch item=fries: done"] and [c[0] for c in sk.calls].count("pick") == 1


def test_a_stale_plan_is_dropped_when_the_order_changes_under_it():
    tb, sk, w = _box()
    tb.call("order", {"items": "fries, soda"})
    real = sk.place

    def place(*a):  # the order is rewritten while the first item is being placed (the read-back's edit)
        tb.write_order(["fries", "burger"])
        return real(*a)
    sk.place = place
    r = tb.call(PLAN_TOOL, {"steps": TWO})
    assert r.status == "failed" and "the order changed since it was made. Decide again." in r.say
    assert r.data["steps"] == ["fetch item=fries: done"] and [c[0] for c in sk.calls].count("pick") == 1


def test_a_model_that_cant_plan_loses_the_plan_tool_and_keeps_the_single_steps():
    tb, _, _ = _box()
    names = lambda: [s["function"]["name"] for s in tb.schemas()]
    assert PLAN_TOOL in names()
    tb.call(PLAN_TOOL, {"steps": "do it all"})
    assert PLAN_TOOL in names()
    tb.call(PLAN_TOOL, {"steps": "juggle"})
    assert PLAN_TOOL not in names() and "fetch" in names()
    r = tb.call(PLAN_TOOL, {"steps": "fetch item=fries"})
    assert r.status == "refused" and "No tool 'plan'" in r.say and "plan" not in r.say.split("Tools:")[1]


# --- decider calls per task ----------------------------------------------------------------------------------------
def _task(cls, script, **kw):
    tb, sk, w = _box(cls, **kw)
    d = Counting(script)
    Brain(tb, d, ROLE, load_all()["rookie"]).hear("Fries and a soda, please.")
    return d.calls, sk, w


def test_decider_calls_for_a_two_item_order_with_and_without_a_plan():
    today = [D("Sure.", "order", items="fries, soda"), D("", "fetch", item="fries"), D("", "fetch", item="soda"),
             D("Here you go.", "hand_over"), D("Enjoy!")]
    planned = [D("Sure.", "order", items="fries, soda"), D("", PLAN_TOOL, steps=TWO), D("Enjoy!")]
    n_today, sk_today, w_today = _task(ToolBox, today)
    n_plan, sk_plan, w_plan = _task(PlanToolBox, planned)
    assert (n_today, n_plan) == (5, 3)  # N items: N + 3 calls today, 3 with a plan
    assert sk_plan.calls == sk_today.calls and w_plan.order.served and w_today.order.served


def test_plans_and_the_routine_file_work_together():
    class Both(PlanToolBox, RoutineToolBox):
        pass

    n, sk, w = _task(Both, [D("Sure.", "order", items="fries, soda"), D("", PLAN_TOOL, steps=TWO), D("Enjoy!")],
                     routines=load_routines())
    assert n == 3 and w.order.served and [c[0] for c in sk.calls].count("place") == 2
