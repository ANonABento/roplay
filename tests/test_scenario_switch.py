"""Scenario switching (roplay.switch; docs/research/scenario_switch.md): the registry, the model pool, the control
manager's admission and stop path, the switcher's stash / back / queue, the rally stack's dry stages, the voice
proxies. No robot, no twin, no LLM (the twin rehearsal: scripts/rehearse_scenario_switch.py)."""

from __future__ import annotations

import threading
import time

import pytest

from roplay.processes.control import ControlManager
from roplay.storage.schemas import Receipt
from roplay.switch import live as L
from roplay.switch.models import ModelPool
from roplay.switch.procs import RallyStackProcess
from roplay.switch.registry import Budget, ModelSpec, ProcSpec, registry
from roplay.switch.switcher import ScenarioSwitcher


def _wait(cond, t=3.0):
    end = time.monotonic() + t
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


# --- registry ---------------------------------------------------------------------------------------------------------
def test_registry_loads_every_scenario_and_resolves_words():
    reg = registry()
    assert set(reg.ids()) >= {"demo1_tabletop", "follow", "find", "go_to", "ping_pong", "social"}
    assert reg.resolve("let's play ping pong") == "ping_pong"
    assert reg.resolve("follow me") == "follow"
    assert reg.resolve("cleanup") == "demo1_tabletop"
    assert reg.resolve("idle") == "social"
    assert reg.resolve("make me a sandwich") is None
    assert reg.get("follow").session_key == reg.get("find").session_key == "social+nav"
    assert reg.budget.gpu_mem_gb > 0 and reg.budget.resident


# --- the pool ---------------------------------------------------------------------------------------------------------
def test_pool_keeps_warm_evicts_for_room_and_refuses_what_cannot_fit():
    b = Budget(gpu_mem_gb=10.0)
    pool = ModelPool(b, measure_rss=False)
    a = ModelSpec(name="a", device="gpu", mem_gb=6, keep_warm=True)
    c = ModelSpec(name="c", device="gpu", mem_gb=6)
    assert pool.ensure([a])["loaded"][0]["name"] == "a"
    pool.leave([a])
    assert "a" in pool.loaded  # kept warm
    assert pool.ensure([a])["kept"] == ["a"]
    rep = pool.ensure([c])  # a is not needed and is in the way: evicted
    assert rep["evicted"] == ["a"] and "c" in pool.loaded
    big = ModelSpec(name="big", device="gpu", mem_gb=11)
    rep = pool.ensure([big])
    assert rep["refused"] and "c" in pool.loaded  # nothing changed


# --- the control manager ----------------------------------------------------------------------------------------------
class FakeCtl:
    kind = "control"

    def __init__(self, name, parts):
        self.name, self.parts, self.outcome, self.stopped = name, frozenset(parts), None, None

    def start(self, args):
        return Receipt(tool=self.name, status="done", say="started")

    def stop(self, reason):
        self.stopped = reason
        self.outcome = Receipt(tool=self.name, status="stopped", say=reason)

    def status(self):
        return "running"

    def events(self):
        return []


def test_one_arm_controller_head_beside_it_holds_and_the_stop_path():
    m = ControlManager("t", writer=False)
    ended = []
    m.on_end.append(lambda n, r: ended.append((n, r.status)))
    rally = FakeCtl("rally", ["r_arm", "torso"])
    assert m.start(rally).status == "done"
    assert m.start(FakeCtl("follow", ["base"])).status == "refused"  # one controller at a time
    assert m.start(FakeCtl("look", ["head"])).status == "done"  # head-only beside it
    assert m.start(FakeCtl("wipe", ["torso"])).status == "refused"  # a held part
    assert "rally holds your r arm" in m.holds(["r_arm"])
    out = m.stop_controllers("stop word")
    assert set(out) == {"rally", "look"} and all(ms < 50 for ms in out.values())
    m._poll()
    assert sorted(ended) == [("look", "stopped"), ("rally", "stopped")] and not m.managed
    m.close()


# --- the rally stack (dry) --------------------------------------------------------------------------------------------
def test_rally_stack_dry_runs_its_stages_and_stops_fast():
    spec = ProcSpec(name="rally", how="rally_stack", parts=["r_arm"], stages=["setup", "stance", "rally"],
                    dry_stage_s={"setup": 0.05, "stance": 0.05, "rally": 30})
    p = RallyStackProcess(spec, mode="dry")
    assert p.start({}).status == "done"
    assert _wait(lambda: p.stage == "rally")
    assert "rally (3/3" in p.status()
    t0 = time.perf_counter()
    p.stop("stop word")
    assert (time.perf_counter() - t0) < 0.05
    assert _wait(lambda: p.outcome is not None)
    assert p.outcome.status == "stopped" and p.outcome.data["stages"] == ["setup", "stance"]


def test_rally_stack_real_is_refused_without_its_flag(monkeypatch):
    monkeypatch.delenv("ROPLAY_SWITCH_RALLY_REAL", raising=False)
    p = RallyStackProcess(ProcSpec(name="rally", how="rally_stack", stages=["rally"]), mode="real")
    assert p.start({}).status == "refused"


# --- the switcher with fake sessions ----------------------------------------------------------------------------------
class FakeTB:
    def __init__(self, names):
        from roplay.orchestrator.tools import ToolSpec

        self.specs = {n: ToolSpec(n, n) for n in names}
        self.missing = []
        self.calls = []

    def _call(self, name, args):
        self.calls.append(name)
        return Receipt(tool=name, status="done", say="ok")

    def call(self, name, args=None):
        return self._call(name, args or {})

    def choices(self, kind):
        return None

    def _missing(self):
        return list(self.missing)


class FakeBrain:
    def __init__(self, names):
        self.tb, self.system, self.cancel = FakeTB(names), "base prompt", threading.Event()


class FakeRespond:
    def __init__(self, brain):
        self.brain, self._worker = brain, None

    def tool_running(self):
        return None


class FakeSession:
    def __init__(self, kind):
        self.brain = FakeBrain({"table": ["order", "fetch", "act"], "social": ["act", "follow", "go_to"],
                                "rally": ["play_point", "rest"]}[kind])
        self.nav = None
        self.closed = False

    def close(self, respond=None, join_s=0):
        self.closed = True


def _switcher():
    built = []

    def build(spec):
        s = FakeSession(spec.kind)
        built.append(spec.session_key)
        return FakeRespond(s.brain), s
    sw = ScenarioSwitcher(registry(), build, manager=ControlManager("t", period_s=0.02), measure_rss=False,
                          proc_kw={"rally_stack": {"mode": "dry", "speed": 100.0}})
    voice, table = L.wire_voice(sw, auto=True)
    return sw, voice, table, built


def test_switch_now_stash_back_by_stop_word_and_tools_per_scenario():
    sw, voice, table, built = _switcher()
    sw.enter("demo1_tabletop")
    tb = table.brain.tb
    assert L.TOOL in tb.specs and "[mode]" in table.brain.system
    assert "ping_pong: playing ping pong" in table.brain.system
    r = tb.call(L.TOOL, {"to": "ping pong", "when": "now"})  # what the brain's call does
    assert r.status == "done" and sw.wait_idle()
    assert sw.active.id == "ping_pong" and sw.stash[-1][0] == "demo1_tabletop"
    assert _wait(lambda: "rally" in sw.manager.managed)
    rally_tb = table.brain.tb
    assert rally_tb.call("play_point", {"zone": "middle"}).status == "refused"  # the stack holds r_arm
    assert "Before this you were cleaning up the table" in table.brain.system
    voice.stop_heard("stop")  # no LLM: the rally stops, back to the table
    assert _wait(lambda: sw.active.id == "demo1_tabletop") and sw.wait_idle()
    assert not sw.manager.managed
    assert built.count("cleanup") == 1  # the table session was kept, not rebuilt
    assert sw.reports[-1].steps["session"] < 0.05
    sw.close()


def test_social_scenarios_share_one_session_and_get_their_own_allow_list():
    sw, voice, table, built = _switcher()
    sw.enter("social")
    assert set(table.brain.tb.specs) == {"act", L.TOOL}
    sw.request("go_to")
    assert sw.wait_idle() and sw.active.id == "go_to"
    assert set(table.brain.tb.specs) == {"go_to", L.TOOL}
    assert built == ["social+nav"]
    sw.close()


def test_finish_then_follow_waits_for_the_table_to_be_done():
    sw, voice, table, built = _switcher()
    sw.enter("demo1_tabletop")
    tb = table.brain.tb
    tb.missing = ["cube", "can"]
    r = tb.call(L.TOOL, {"to": "follow", "when": "after"})
    assert r.data.get("queued") and sw.pending
    time.sleep(0.3)
    assert sw.active.id == "demo1_tabletop"  # work left: still at the table
    tb.missing = []
    assert _wait(lambda: sw.active.id == "follow") and sw.wait_idle()
    # follow's process needs a nav lane; the fake session has none: refused in the report, said, nothing moved
    assert sw.reports[-1].started[0]["status"] == "refused"
    sw.close()


def test_a_stop_word_drops_a_queued_switch():
    sw, voice, table, built = _switcher()
    sw.enter("demo1_tabletop")
    table.brain.tb.missing = ["cube"]
    sw.request("follow", when="after")
    sw.on_stop_word("stop")
    assert not sw.pending and sw.active.id == "demo1_tabletop"
    sw.close()


def test_refused_targets():
    sw, voice, table, built = _switcher()
    sw.enter("ping_pong")
    assert sw.request("find").status == "refused"  # not in ping_pong's switch_to
    assert sw.request("bake a cake").status == "refused"
    sw.close()


def test_switching_off_by_default(monkeypatch):
    monkeypatch.delenv(L.ENV, raising=False)
    assert L.mode() == "off"
    monkeypatch.setenv(L.ENV, "auto")
    assert L.mode() == "auto"


@pytest.mark.parametrize("partial", [True, False])
def test_partial_stop_only_counts_while_a_controller_runs(partial):
    sw, voice, table, built = _switcher()
    sw.enter("social")
    seen = []
    sw.on_stop_word = lambda text, partial=False: seen.append(text)
    voice.prepare("stop") if partial else voice.stop_heard("stop")
    assert seen == ([] if partial else ["stop"])
    sw.close()
