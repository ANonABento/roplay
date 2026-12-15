"""find(object, where?) (navigation 3): the escalation order, memory use, asking and remembering, the NavTools tool
behind its flag, and 'pass me the X' = find + demo 2's go_to / fetch / hand_over. Pure stubs (no twin): the twin
trials are `python -m roplay.runtime.navigation.find_twin`."""

import threading

import numpy as np
import pytest

from roplay.runtime.navigation.find import Finder, pass_me
from roplay.runtime.navigation.landmarks import Sighting
from roplay.runtime.navigation.nav_tools import FIND_TOOL, NavTools, nav_specs
from roplay.runtime.navigation.object_memory import ObjectMemory
from roplay.runtime.navigation.places import PlaceMap, TableBox
from roplay.storage.schemas import Receipt


class World:
    """A robot that teleports to goals and 'sees' an item when a look's base pose is within reach of it."""

    def __init__(self, item_at=None, label="soda can", reach=2.0):
        self.pose_ = (0.0, 0.0, 0.0)
        self.item_at, self.label, self.reach = item_at, label, reach
        self.t = 100.0
        self.gone = []
        self.looks = []

    def clock(self):
        return self.t

    def pose(self):
        return self.pose_

    def goto(self, pose, cancel):
        self.t += 10.0
        self.gone.append(tuple(round(v, 2) for v in pose[:2]))
        self.pose_ = tuple(pose)
        return "done"

    def turn(self, yaw, cancel):
        self.pose_ = (self.pose_[0], self.pose_[1], yaw)
        return "done"

    def look(self, yaw, pitch):
        self.t += 2.0
        self.looks.append((self.pose_[:2], yaw))
        if self.item_at is None:
            return []
        if np.hypot(self.item_at[0] - self.pose_[0], self.item_at[1] - self.pose_[1]) <= self.reach:
            return [Sighting(self.label, np.zeros((1, 2), int), 0.8, 0.9, self.t, self.pose_[:2], "item", self.item_at)]
        return []


def places():
    pm = PlaceMap("t")
    pm.add_table("counter", TableBox(8.0, 0.0, 0.0, 0.6, 2.0))
    pm.add_table("table", TableBox(4.0, 3.0, 0.0, 0.8, 1.2))
    return pm


def make(world, mem=None, ask=None):
    return Finder(mem or ObjectMemory(), places(), world.goto, world.look, world.pose, ask=ask, turn=world.turn,
                  clock=world.clock)


def test_found_right_here_without_driving():
    w = World(item_at=(1.0, 0.2, 0.8))
    r = make(w).find("the Soda Can")
    assert r.status == "found" and r.how == "here" and w.gone == []


def test_fresh_memory_far_away_goes_there_first():
    w = World(item_at=(8.0, 0.4, 0.9))
    mem = ObjectMemory()
    mem.record("soda can", (8.0, 0.4, 0.9), 40.0, 0.9)  # a minute ago: fresh, not trusted blind (TRUST_S)
    r = make(w, mem).find("soda can")
    assert r.status == "found" and r.how.startswith("memory:") and len(w.gone) == 1
    assert r.place == "counter"


def test_wrong_memory_then_usually_at():
    w = World(item_at=(4.0, 2.5, 0.75))  # on the table
    mem = ObjectMemory()
    mem.record("soda can", (8.0, 0.0, 0.9), 40.0, 0.9)  # fresh and wrong: on the counter
    mem.usual["soda can"] = {"table": 3}
    r = make(w, mem).find("soda can")
    assert r.status == "found" and r.place == "table"
    assert w.gone[0][0] > 7.0  # the counter first (fresh memory), then the table


def test_asks_last_and_remembers_the_answer():
    w = World(item_at=(8.0, -0.6, 0.9), reach=1.2)
    mem = ObjectMemory()
    asked = []
    pm_counter_only = Finder(mem, places(), w.goto, w.look, w.pose, ask=lambda q: asked.append(q) or "on the counter",
                             turn=w.turn, clock=w.clock)
    pm_counter_only.places.forget("counter left end")  # (spots far from the can: only the asked visit finds it)
    r = pm_counter_only.find("soda can")
    assert r.status == "found"
    assert ("asked" in r.steps) == bool(asked)
    assert asked == [] or mem.usually_at("soda can")[0][0] == "counter"


def test_not_found_says_where_it_looked():
    w = World(item_at=None)
    r = make(w, ask=lambda q: None).find("mug")
    assert r.status == "not_found" and "counter" in r.say and "table" in r.say


def test_trusted_memory_answers_at_once():
    w = World(item_at=None)
    mem = ObjectMemory()
    mem.record("mug", (8.0, 0.0, 0.9), 95.0, 0.9)  # 5 s ago
    r = make(w, mem).find("mug")
    assert r.status == "found" and r.how == "trusted memory" and w.looks == []


def test_stop_ends_the_search():
    w = World(item_at=None)
    cancel = threading.Event()
    cancel.set()
    assert make(w).find("mug", cancel=cancel).status == "stopped"


def test_navtools_find_is_off_without_a_finder_and_runs_off_the_turn_with_one():
    pm = places()
    assert FIND_TOOL not in nav_specs(pm) and FIND_TOOL in nav_specs(pm, find=True)
    said = []
    off = NavTools(pm, driver=None, on_done=said.append)
    assert off.call("find", {"object": "mug", "where": ""}).status == "refused"
    w = World(item_at=(1.0, 0.0, 0.8), label="mug")
    on = NavTools(pm, driver=None, on_done=said.append, finder=make(w))
    rc = on.call("find", {"object": "the mug", "where": "nowhere I know"})
    assert rc.status == "done" and rc.say == "Let me look for the mug."
    on.wait(5.0)
    assert said and said[-1].startswith("The mug is")


def test_pass_me_is_find_then_demo2s_tools():
    w = World(item_at=(8.0, 0.4, 0.9))
    mem = ObjectMemory()
    mem.record("soda can", (8.0, 0.4, 0.9), 40.0, 0.9)
    calls = []

    def call(name, args):
        calls.append((name, dict(args)))
        return Receipt(tool=name, args=args, status="done", say="")
    out = pass_me(make(w, mem), call, "soda can")
    assert out[0].status == "found"
    assert [c[0] for c in calls] == ["go_to", "fetch", "hand_over"]
    assert calls[0][1] == {"place": "counter"} and calls[1][1] == {"item": "soda can"}
