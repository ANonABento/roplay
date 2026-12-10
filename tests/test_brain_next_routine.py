"""The fetch routine as data (configs/routines/fetch.yaml) against the hand-written ToolBox._fetch: the same
scripted backend under both, compared call for call and receipt for receipt."""

from types import SimpleNamespace

import pytest

from roplay.orchestrator.next.routine import (CONDITIONS, RULES, RoutineError, RoutineToolBox, check, load_routines,
                                              parse_routine)
from roplay.orchestrator.tools import PICK_CAP, RETRY_WHERE, ToolBox
from roplay.orchestrator.world import WorldState
from roplay.persona import load_all
from roplay.role import load_role
from roplay.skills import load_library
from roplay.storage.schemas import Receipt
from tests.test_tools import PLACES, FakeSkills

ROLE = load_role()
STOCK = {"fry carton": "fries", "soda cup": "drinks", "burger box": "burgers"}
ROUTINES = load_routines()
BIN_JOB = SimpleNamespace(menu=dict(ROLE.menu), deliver="bin", finish="none", words={}, actions={})
SHELF_JOB = SimpleNamespace(menu=dict(ROLE.menu), deliver="burgers", finish="none", words={}, actions={})


class Scripted(FakeSkills):
    """FakeSkills with scripted outcomes: per tool, a list consumed call by call; each entry is None (the fake's
    own result) or the fields of the receipt to give back instead (status, stage, say, data)."""

    def __init__(self, script=None, **attrs):
        super().__init__()
        self.script = {k: list(v) for k, v in (script or {}).items()}
        for k, v in attrs.items():
            setattr(self, k, v)

    def _next(self, tool, default: Receipt) -> Receipt:
        q = self.script.get(tool)
        o = q.pop(0) if q else None
        if o is None:
            return default
        return Receipt(tool=tool, status=o.get("status", "failed"), stage=o.get("stage"),
                       say=o.get("say", f"{tool} went wrong."), data=dict(o.get("data", {})))

    def go_to(self, place):
        return self._next("go_to", super().go_to(place))

    def look(self, place):
        r, objs = super().look(place)
        r = self._next("look", r)
        return r, (objs if r.ok else [])

    def pick(self, obj):
        return self._next("pick", super().pick(obj))

    def place(self, obj, where, skill_id):
        return self._next("place", super().place(obj, where, skill_id))

    def discard(self, obj):
        return self._next("discard", super().discard(obj))


PLAN = {"status": "failed", "stage": "plan", "say": "Can't reach it cleanly."}
CLOSE = {"status": "failed", "stage": "close", "say": "Missed at close: gripper shut empty."}
STOP = {"status": "stopped", "stage": "lift", "say": "Customer started talking mid-lift.",
        "data": {"holding": "fry_carton_0", "at": "fries"}}
MISS = {"status": "failed", "stage": "check", "say": "Dropped, but it is back on the table.", "data": {"where": "table"}}


def _widen(label):
    return True


# name -> (backend script, backend attributes, persona, job, the calls made in order)
CASES = {
    "happy_tray": ({}, {}, "rookie", None, [("fetch", "fries")]),
    "two_items": ({}, {"then_ready": None}, "rookie", None, [("order", "fries, soda"), ("fetch", "fries"), ("fetch", "soda")]),
    "second_fetch_same_station": ({}, {}, "rookie", None, [("fetch", "fries"), ("order", "fries"), ("fetch", "fries")]),
    "shortcut_skips_look": ({}, {}, "burnout", None, [("look", "fries"), ("fetch", "fries")]),
    "pick_misses_twice": ({"pick": [CLOSE, CLOSE]}, {}, "rookie", None, [("fetch", "fries")]),
    "pick_misses_once": ({"pick": [CLOSE]}, {}, "hothead", None, [("fetch", "fries")]),
    "cant_reach_first": ({"pick": [PLAN]}, {}, "hothead", None, [("fetch", "fries")]),
    "cant_reach_any": ({"pick": [PLAN, PLAN, PLAN]}, {}, "rookie", None, [("fetch", "fries")]),
    "cant_reach_any_widen": ({"pick": [PLAN, PLAN, PLAN, PLAN]}, {"widen": _widen}, "rookie", None, [("fetch", "fries")]),
    "back_to_start_is_free": ({"pick": [dict(CLOSE, data={"back_to_start": True}), CLOSE]}, {}, "rookie", None,
                              [("fetch", "fries")]),
    "relook_fails": ({"pick": [CLOSE], "look": [None, {"say": "Camera gave no frame."}]}, {}, "rookie", None,
                     [("fetch", "fries")]),
    "drive_fails": ({"go_to": [{"stage": "drive", "say": "Path blocked."}]}, {}, "rookie", None, [("fetch", "fries")]),
    "look_fails": ({"look": [{"say": "Camera gave no frame."}]}, {}, "rookie", None, [("fetch", "fries")]),
    "stopped_mid_pick": ({"pick": [STOP]}, {}, "rookie", None, [("fetch", "fries")]),
    "carry_fails": ({"go_to": [None, {"stage": "drive", "say": "Path blocked."}]}, {}, "rookie", None, [("fetch", "fries")]),
    "place_fails": ({"place": [{"stage": "lower", "say": "Tray not found."}]}, {}, "rookie", None, [("fetch", "fries")]),
    "place_checked": ({"place": [{"status": "done", "say": "On the tray.", "data": {"checked": True, "check": "seen"}}]},
                      {}, "rookie", None, [("fetch", "fries")]),
    "already_holding": ({}, {}, "rookie", None, [("go_to", "fries"), ("look", "fries"), ("pick", "fries"), ("fetch", "soda")]),
    "nothing_seen_at_the_station": ({}, {}, "rookie", None, [("fetch", "burger")]),
    "already_at_the_station": ({}, {}, "rookie", None, [("go_to", "fries"), ("fetch", "fries")]),
    "not_on_menu": ({}, {}, "rookie", None, [("fetch", "milkshake")]),
    "gives_up_at_the_cap": ({"pick": [CLOSE] * (2 * PICK_CAP)}, {}, "rookie", None, [("fetch", "fries")] * (PICK_CAP // 2 + 2)),
    "bin_happy": ({}, {}, "rookie", BIN_JOB, [("fetch", "fries")]),
    "bin_partly_checked": ({"discard": [{"status": "done", "say": "In the bin.", "data": {"checked": "partly"}}]}, {},
                           "rookie", BIN_JOB, [("fetch", "fries")]),
    "bin_truth": ({"discard": [{"status": "done", "say": "In the bin.", "data": {"truth": "unchecked"}}]}, {},
                  "rookie", BIN_JOB, [("fetch", "fries")]),
    "bin_missed_then_in": ({"discard": [MISS]}, {}, "rookie", BIN_JOB, [("fetch", "fries")]),
    "bin_missed_twice": ({"discard": [MISS, MISS]}, {}, "rookie", BIN_JOB, [("fetch", "fries")]),
    "bin_missed_then_pick_fails": ({"discard": [MISS], "pick": [None, CLOSE]}, {}, "rookie", BIN_JOB, [("fetch", "fries")]),
    "bin_missed_then_look_fails": ({"discard": [MISS], "look": [None, {"say": "No frame."}]}, {}, "rookie", BIN_JOB,
                                   [("fetch", "fries")]),
    "bin_lost_elsewhere": ({"discard": [dict(MISS, data={"where": "floor"})]}, {}, "rookie", BIN_JOB, [("fetch", "fries")]),
    "bin_plan_fail": ({"discard": [{"stage": "plan", "say": "Bin out of reach."}]}, {}, "rookie", BIN_JOB, [("fetch", "fries")]),
    "deliver_to_a_place": ({}, {}, "rookie", SHELF_JOB, [("fetch", "fries")]),
}
ARG_OF = {"fetch": "item", "order": "items", "look": "place", "go_to": "place", "pick": "item"}


def _run(cls, case, **kw):
    script, attrs, persona, job, calls = CASES[case]
    sk = Scripted(script, **attrs)
    w = WorldState(PLACES, load_all()[persona], load_library())
    tb = cls(w, sk, stock=STOCK, **({"job": job} if job is not None else {"menu": ROLE.menu}), **kw)
    out = [tb.call(name, {ARG_OF[name]: value}) for name, value in calls]
    return tb, sk, w, out


def _line(r: Receipt):
    return (r.tool, dict(r.args), r.status, r.stage, r.say, r.data, r.t_start, r.t_end)


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_routine_file_matches_the_hand_written_fetch_step_for_step(case):
    old_tb, old_sk, old_w, old_out = _run(ToolBox, case)
    new_tb, new_sk, new_w, new_out = _run(RoutineToolBox, case, routines=ROUTINES)
    assert new_sk.calls == old_sk.calls  # what the backend was asked to do, in order
    assert [_line(r) for r in new_tb.log] == [_line(r) for r in old_tb.log]  # every receipt, steps and fetch alike
    assert [_line(r) for r in new_out] == [_line(r) for r in old_out]
    for a in ("holding", "at", "on_tray", "put_away"):
        assert getattr(new_w, a) == getattr(old_w, a), a
    assert (new_w.order.items, new_w.order.served) == (old_w.order.items, old_w.order.served)
    assert new_tb.failed_picks == old_tb.failed_picks and new_tb.delivered == old_tb.delivered
    assert getattr(new_sk, "then_ready", None) == getattr(old_sk, "then_ready", None)


def test_an_item_with_no_known_station_is_refused_the_same():
    for cls, kw in ((ToolBox, {}), (RoutineToolBox, {"routines": ROUTINES})):
        sk = Scripted()
        tb = cls(WorldState(PLACES, load_all()["rookie"], load_library()), sk, menu=ROLE.menu, stock={}, **kw)
        r = tb.call("fetch", {"item": "burger"})
        assert (r.status, r.say, sk.calls) == ("refused", "Don't know where burger is kept.", []), cls


def test_the_cases_cover_every_way_fetch_ends():
    """The comparison means something only if the scripted cases reach each branch of _fetch."""
    seen = set()
    for case in CASES:
        tb, _, _, out = _run(ToolBox, case)
        r = next(x for x in reversed(out) if x.tool == "fetch")
        seen.add((r.status, r.stage))
        seen.update(("step", x.split(":")[0]) for x in (r.data.get("steps") or []))
    for want in (("done", None), ("refused", None), ("stopped", "pick"), ("failed", "pick"), ("failed", "go_to"),
                 ("failed", "look"), ("failed", "place"), ("failed", "discard"), ("step", "discard"), ("step", "place")):
        assert want in seen, want


def test_the_retry_rule_in_the_file_is_the_toolboxs_own():
    step = ROUTINES["fetch"].step("discard")
    assert tuple(step.on_fail[0].when["data.where"]) == RETRY_WHERE  # the file's copy of tools.RETRY_WHERE
    assert [f.rule for f in ROUTINES["fetch"].step("pick").on_fail] == ["other_candidate", "toolbox_pick_again"]


def test_a_routine_naming_something_unknown_is_refused_with_the_valid_names():
    data = ROUTINES["fetch"].model_dump(by_alias=True)
    data["steps"][0]["tool"] = "teleport"
    data["steps"][1]["skip_if"] = "feels_lucky"
    data["steps"][3]["on_fail"][0]["rule"] = "pray"
    bad = check(parse_routine(data), ["go_to", "look", "pick", "discard", "place"])
    assert any("No tool 'teleport'" in b and "go_to" in b for b in bad)
    assert any("No condition 'feels_lucky'" in b and all(c in b for c in CONDITIONS) for b in bad)
    assert any("No rule 'pray'" in b and all(r in b for r in RULES) for b in bad)
    tb, sk, _, _ = _run(RoutineToolBox, "happy_tray", routines={"fetch": parse_routine(data)})
    assert tb.log[-1].status == "refused" and "teleport" in tb.log[-1].say and not sk.calls  # nothing moved


def test_a_bad_routine_file_says_what_is_wrong():
    data = ROUTINES["fetch"].model_dump(by_alias=True)
    data["steps"][4]["on_fail"][0]["steps"] = ["place"]  # a step that comes later
    with pytest.raises(RoutineError, match="don't come before"):
        parse_routine(data)
    data = ROUTINES["fetch"].model_dump(by_alias=True)
    data["steps"][0]["effect"] = "more_to_come"  # a tool and an effect
    with pytest.raises(RoutineError, match="exactly one of tool / effect"):
        parse_routine(data)
