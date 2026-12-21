"""The next item rehearsed while its own look runs (table_live NEXT_AHEAD_ENV, cycle time 12-21): off by default, started
only for exactly one item of the word's kind on the last look (the item that look was for left out), and handed to the
pick only for the item the fresh look chose with nothing moved since -- the pick then holds it to ready_plans.mismatch."""

import threading
import types

from roplay.voice import table_live
from roplay.voice.table_live import TableLive


def _item(name, kind):
    return types.SimpleNamespace(name=name, kind=kind)


class _Look:
    def __init__(self, items):
        self.items = items

    def model_copy(self, update):
        return _Look(update["items"])


def _session(look, prev_oid="cube_0"):
    t = object.__new__(TableLive)
    t._ahead_prev = (prev_oid, look)
    t.skills = types.SimpleNamespace(plan_ahead=lambda *a, **k: None, activity="")
    t.ready = None
    t.down = False
    t._moves = 3
    t._closed = False
    t.t0 = 0.0
    t.out = {}
    t.brain = types.SimpleNamespace(tb=types.SimpleNamespace(world=types.SimpleNamespace(holding=None)),
                                    cancel=threading.Event())
    return t


def test_off_by_default(monkeypatch):
    monkeypatch.delenv(table_live.NEXT_AHEAD_ENV, raising=False)
    assert not table_live.next_ahead_on()
    t = _session(_Look([_item("cube_0", "cube"), _item("can_0", "can")]))
    assert t._next_ahead_start("can") is None


def test_needs_exactly_one_of_the_kind(monkeypatch):
    monkeypatch.setenv(table_live.NEXT_AHEAD_ENV, "1")
    t = _session(_Look([_item("cube_0", "cube"), _item("can_0", "can"), _item("can_1", "can")]))
    assert t._next_ahead_start("can") is None  # two cans: which one is the look's to say
    t = _session(_Look([_item("cube_0", "cube")]))
    assert t._next_ahead_start("cube") is None  # the only cube is the one just picked


def test_claim_only_for_the_chosen_item_and_nothing_moved():
    t = _session(None)
    done = threading.Event()
    done.set()
    plan = types.SimpleNamespace(ok=True, rehearse_s=1.0)
    ap = {"word": "can", "oid": "can_0", "moves": 3, "t0": 0.0, "done": done, "plan": plan, "error": None,
          "stop": [False]}
    rec = {}
    assert t._next_ahead_claim(dict(ap), "can", types.SimpleNamespace(chosen="can_0"), rec) == [plan]
    assert rec["next_ahead"]["handed"]
    other = dict(ap, stop=[False])
    assert t._next_ahead_claim(other, "can", types.SimpleNamespace(chosen="can_1"), {}) is None
    assert other["stop"][0]  # called off
    t._moves = 4
    assert t._next_ahead_claim(dict(ap, stop=[False]), "can", types.SimpleNamespace(chosen="can_0"), {}) is None
    t._moves = 3
    bad = types.SimpleNamespace(ok=False, rehearse_s=1.0)
    assert t._next_ahead_claim(dict(ap, plan=bad, stop=[False]), "can", types.SimpleNamespace(chosen="can_0"), {}) is None
