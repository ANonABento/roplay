"""Demo 1's bar: three items in a row, each checked in the bin, from one request.

- the toolbox: the arm waits at a ready pose while more of the order is to come; a drop the check saw
  land back on the table is looked for and picked again, once; "clear the table" is an order;
- the ready pose: solved from the arm after the drop, quicker than the way back, hides no more of the bin
  and the items than the start pose, and the rehearsal ends there (its gate passed);
- the live session: one fetch runs the whole order, a fresh look per item, one line per item, and stops
  when the person speaks."""

import json
from pathlib import Path
from typing import List

import pytest

from roplay.orchestrator.decider import Decision, ScriptedDecider
from roplay.orchestrator.reflex import Ears
from roplay.orchestrator.table_job import table_brain
from roplay.orchestrator.tools import CLEAR_WORD, is_clear
from roplay.skills import load_library
from roplay.storage.schemas import PerceivedObject, Receipt

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "data" / "robot" / "a4" / "demo_table.yaml"
START = ROOT / "data" / "robot" / "a4" / "voice_1533" / "start_joints.json"


def _meas(kinds=("cube", "can", "sock roll")):
    from roplay.sim.tabletop import KINDS, ItemMeas, load

    base = load(SCENE)
    items = []
    for k, kind in enumerate(kinds):
        shape, dims, mass = KINDS[kind]
        items.append(ItemMeas(name=f"{kind.replace(' ', '_')}_0", kind=kind, shape=shape, dims=list(dims),
                              x=0.62 + 0.04 * k, y=-0.18 + 0.14 * k, mass=mass))
    return base.model_copy(update={"items": items})


class TableFake:
    """The arm's tools on a table: looks see what's left; `drops` says where each drop lands."""

    def __init__(self, meas, drops=None):
        self.lib = load_library()
        self.t = 0.0
        self.left = {it.name: it.kind for it in meas.items}
        self.drops = list(drops or [])
        self.calls: List[tuple] = []
        self.then_ready = False
        self.ready_at_pick: List[bool] = []
        self.at = None

    def now(self):
        return self.t

    def wait(self, dt):
        self.t += dt

    def _r(self, tool, say, status="done", **kw):
        self.t += 1.0
        return Receipt(tool=tool, status=status, say=say, **kw)

    def perceive(self, place):
        return [PerceivedObject(object_id=n, label=k, station="table", pose=(0.7, 0.0, 0.8, 0.0),
                                extents=(0.05, 0.05, 0.05), shape="box", source="camera") for n, k in self.left.items()]

    def look(self, place):
        self.calls.append(("look",))
        return self._r("look", "Seen."), self.perceive(place)

    def go_to(self, place):
        return self._r("go_to", "Already there.", data={"at": place})

    def pick(self, obj):
        self.calls.append(("pick", obj.object_id))
        self.ready_at_pick.append(self.then_ready)
        return self._r("pick", f"Holding {obj.object_id}.")

    def discard(self, obj):
        self.calls.append(("discard", obj.object_id))
        where = self.drops.pop(0) if self.drops else "bin"
        if where == "bin":
            self.left.pop(obj.object_id, None)
            return self._r("discard", f"{obj.object_id} in the bin (checked).", data={"checked": True})
        return self._r("discard", f"Let go over the bin, but {obj.object_id} landed: {where}.", "failed", stage="check",
                       data={"where": where, "checked": True, "holding": None})

    def say(self, text):
        return self._r("say", "ok")

    def act(self, clip):
        return self._r("act", "ok")


def _brain(meas, sk):
    return table_brain(meas, "rookie", sk, ScriptedDecider([Decision()]), Ears())


def test_the_arm_waits_by_the_table_while_more_is_to_come():
    meas = _meas()
    sk = TableFake(meas)
    tb = _brain(meas, sk).tb
    assert tb.call("order", {"items": "cube, can, sock roll"}).ok
    for w in ("cube", "can", "sock roll"):
        r = tb.call("fetch", {"item": w})
        assert r.status == "done" and "checked" in r.say, r.say
    assert sk.ready_at_pick == [True, True, False]  # the last item goes back to the start pose
    assert tb.world.order.served


def test_a_drop_seen_back_on_the_table_is_picked_again_once():
    meas = _meas(("cube",))
    sk = TableFake(meas, drops=["table", "bin"])
    tb = _brain(meas, sk).tb
    tb.call("order", {"items": "cube"})
    r = tb.call("fetch", {"item": "cube"})
    assert r.status == "done", r.say
    assert [c[0] for c in sk.calls] == ["look", "pick", "discard", "look", "pick", "discard"]
    sk2 = TableFake(meas, drops=["table", "table"])  # twice: no third go, the brain is told where it is
    tb2 = _brain(meas, sk2).tb
    tb2.call("order", {"items": "cube"})
    r2 = tb2.call("fetch", {"item": "cube"})
    assert r2.status == "failed" and "fell" not in r2.say and "table" in r2.say and tb2.world.holding is None
    assert [c[0] for c in sk2.calls].count("pick") == 2


def test_a_drop_not_seen_anywhere_is_said_not_retried():
    meas = _meas(("cube",))
    sk = TableFake(meas, drops=["unseen"])
    tb = _brain(meas, sk).tb
    tb.call("order", {"items": "cube"})
    r = tb.call("fetch", {"item": "cube"})
    assert r.status == "failed" and [c[0] for c in sk.calls].count("pick") == 1
    assert not tb.world.order.served


def test_clear_the_table_is_an_order():
    assert is_clear("Everything.") and is_clear("all of it") and is_clear("the whole table") and not is_clear("cube")
    meas = _meas()
    tb = _brain(meas, TableFake(meas)).tb
    tb.open_menu = True
    r = tb.call("order", {"items": "everything on the table"})
    assert r.ok and tb.world.order.items == [CLEAR_WORD], r.say
    assert tb._menu_word("all of it") == CLEAR_WORD


# --- the ready pose, in the twin ---------------------------------------------------------------------
def test_the_rehearsal_ends_at_a_ready_pose_that_keeps_the_view_and_is_quicker():
    from roplay.motion.ready import READY_HIDDEN_SLACK, hidden_px
    from roplay.sim.rehearse import rehearse
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import load, to_scene

    meas = load(SCENE)
    home = json.loads(START.read_text())
    ready = rehearse(meas, "can_0", home, arms=["right"], record=True, draws=(), merge_lift=False, rest=home, ready=True)
    assert ready["ok"], ready["why"]
    back = rehearse(meas, "can_0", home, arms=["right"], record=True, draws=(), merge_lift=False, rest=home)
    assert back["ok"], back["why"]
    rq, arm = ready["rest"], [j for j in ready["rest"]]
    assert max(abs(rq[j] - home[j]) for j in arm) > 0.1  # not the start pose
    assert max(abs(back["rest"][j] - home[j]) for j in arm) < 1e-6  # without `ready`: the start pose, as before
    assert ready["t_sim_s"] < back["t_sim_s"] - 2.0, (ready["t_sim_s"], back["t_sim_s"])  # the way back is shorter
    r = SimRobot(scene=to_scene(meas.model_copy(update={"items": [i for i in meas.items if i.name != "can_0"]})),
                 start_joints=home, sensor_noise=False)
    assert hidden_px(r, rq)["keep"] <= hidden_px(r, {j: home[j] for j in arm})["keep"] + READY_HIDDEN_SLACK


# --- the live session's queue ------------------------------------------------------------------------
@pytest.fixture
def live(monkeypatch, tmp_path):
    from roplay.sim.skills import SimSkills
    from roplay.voice import table_live
    from roplay.voice.table_live import TableLive

    monkeypatch.setattr(table_live, "DATA", tmp_path)
    monkeypatch.setenv("ROPLAY_DATA", str(tmp_path))
    moves, hooks = [], {}

    def pick(self, obj, _again=True):  # stand-ins: the twin's items leave the table when "dropped"
        moves.append(("pick", obj.object_id))
        self.held = type("H", (), {"item": obj.object_id, "arm": "right", "extents": (0.05, 0.05, 0.05),
                                   "picked_from": None})()
        return self._rc("pick", "done", f"Holding {obj.object_id}.", self.r.now())

    def discard(self, obj):
        moves.append(("discard", obj.object_id))
        b = self.r.venue.bin
        j = next(k for k in range(self.r.m.njnt) if self.r.m.jnt_bodyid[k] == self.r.m.body(obj.object_id).id)
        a = int(self.r.m.jnt_qposadr[j])
        n = sum(1 for m in moves if m[0] == "discard") - 1  # each one to its own spot in the bin, standing
        self.r.d.qpos[a:a + 3] = [b.pose.x - 0.04, b.pose.y + 0.09 * (n - 1), b.z + 0.075]
        self.r.d.qpos[a + 3:a + 7] = [1, 0, 0, 0]
        self.r.advance(0.8)
        self.held = None
        if hooks.get("after_drop"):
            hooks["after_drop"]()
        return self._rc("discard", "done", f"{obj.object_id} in the bin.", self.r.now())

    monkeypatch.setattr(SimSkills, "pick", pick)
    monkeypatch.setattr(SimSkills, "discard", discard)
    return TableLive, moves, hooks


def _decide(order):
    def decide(m):
        k = len([x for x in m if x["role"] == "assistant"])
        return [Decision("Sure.", "order", {"items": order}), Decision("", "fetch", {"item": order.split(",")[0]}),
                Decision("All done.")][min(k, 2)]
    return decide


def test_one_fetch_runs_the_order_with_a_fresh_look_each_and_checks_each_drop(live, tmp_path):
    from roplay.voice.brain_link import BrainVoice

    TableLive, moves, _ = live
    scene = tmp_path / "scene.yaml"
    import yaml

    scene.write_text(yaml.safe_dump(_meas().model_dump()))
    t = TableLive.open(str(scene), "rookie", ScriptedDecider(_decide("cube, can, sock roll")), arm="twin", eyes="twin")
    looks = []
    look0 = t.eyes.look
    t.eyes.look = lambda p: looks.append(p) or look0(p)
    bv = BrainVoice(t.brain, progress_after_s=1e9)
    said = "".join(x or "" for x in bv.stream("Put the cube, the can and the sock roll in the bin."))
    bv._worker.join(120)
    fetches = [s for s in t.brain.turns[-1].steps if s.decision.tool == "fetch"]
    assert len(fetches) == 1 and fetches[0].receipt.status == "done", [s.receipt.say for s in fetches]
    assert [m[0] for m in moves] == ["pick", "discard"] * 3
    assert looks == ["the cube", "the can", "the sock roll"]  # a fresh look per item, nothing reused
    assert [d["where"] for d in t.drops] == ["bin"] * 3 and all(d.get("truth_in_bin") for d in t.drops), t.drops
    assert said.count("Let me take a look.") == 1 and "The cube is in." in said and "The can is in." in said
    assert t.brain.tb.world.order.served
    t.close(bv)


def test_the_queue_stops_when_the_person_speaks(live, tmp_path):
    from roplay.voice.brain_link import BrainVoice

    TableLive, moves, hooks = live
    scene = tmp_path / "scene.yaml"
    import yaml

    scene.write_text(yaml.safe_dump(_meas().model_dump()))
    t = TableLive.open(str(scene), "rookie", ScriptedDecider(_decide("cube, can, sock roll")), arm="twin", eyes="twin")
    hooks["after_drop"] = t.brain.cancel.set  # the person says "stop" while the first item goes in
    bv = BrainVoice(t.brain, progress_after_s=1e9)
    list(bv.stream("Put the cube, the can and the sock roll in the bin."))
    bv._worker.join(60)
    assert [m[0] for m in moves] == ["pick", "discard"]  # the can and the sock never started
    q = t.out.get("queues") or []
    assert q and q[-1]["stopped"] == "the person spoke", q
    t.close(bv)


def test_queue_distinguishes_verified_unchecked_and_simulated_drops():
    from types import SimpleNamespace

    from roplay.storage.schemas import Receipt
    from roplay.voice.table_live import TWIN_TRUTH, TableLive

    session = object.__new__(TableLive)
    session.brain = SimpleNamespace(tb=object())
    session.queue, session.t0, session.out, session._skip = True, 0, {}, set()
    items = iter(("can", "sock roll", None))
    session._next_queued = lambda: next(items)
    session._queue_stop = lambda: None
    spoken = []
    session._say = spoken.append
    evidence = {"cube": {"checked": "partly"}, "can": {"checked": True},
                "sock roll": {"checked": False, "truth": TWIN_TRUTH}}

    def fetch(args):
        return Receipt(tool="fetch", args=args, status="done", say="released", data=evidence[args["item"]])

    session._fetch_one = fetch
    receipt = session._eyes_fetch({"item": "cube"})
    assert spoken == ["I released the cube over the bin. I couldn't confirm where it landed.", "The can is in."]
    assert receipt.data["queue_done"] == ["the can"]
    assert receipt.data["queue_unchecked"] == ["the cube"]
    assert receipt.data["queue_simulated"] == ["the sock roll"]
    assert receipt.data["checked"] is False
    assert "each one checked: the can." in receipt.say
    assert "landing unconfirmed: the cube." in receipt.say


def test_bin_occupancy_uses_the_drop_verdict(monkeypatch):
    from types import SimpleNamespace

    from roplay.storage.schemas import Receipt
    from roplay.voice.table_live import TableLive

    session = object.__new__(TableLive)
    recorded = []
    obj = SimpleNamespace(object_id="cube", pose=[0.6, 0.0, 0.75])
    release = Receipt(tool="discard", args={}, status="done", say="released",
                      data={"spot_xyz": [0.9, 0, 0.8]})
    session.skills = SimpleNamespace(pick=lambda o: None, place=lambda o: None, discard=lambda o: release,
                                     remember_bin_drop=lambda *args: recorded.append(args))
    session.wrap_drop_check()
    for status, checked in (("failed", True), ("done", "partly"), ("done", False), ("done", True)):
        verdict = release.model_copy(update={"status": status, "data": {"checked": checked,
                                                                 "check": {"bin_x_mm": 920, "bin_y_mm": -40}}})
        monkeypatch.setattr(session, "_checked", lambda *args: verdict)
        assert session.skills.discard(obj) is verdict
    assert recorded == [(obj, (0.92, -0.04))]


def test_the_bench_runs_on_the_kept_12_06_tables(tmp_path):
    """The optimistic bench's 10 tables are files (data/bench/three_twin_scenes_1206): copied into <out>/scenes so a
    run doesn't draw a table afresh (drawn today, demo_table 1 is another table); a scene already there is kept."""
    from roplay.orchestrator.three_twin import KEPT_SCENES, seed_kept

    assert sorted(p.name for p in KEPT_SCENES.glob("*.json")) == [f"{t}_{s}.json" for t in ("cube_right", "demo_table")
                                                                 for s in range(5)]
    (tmp_path / "scenes").mkdir()
    (tmp_path / "scenes" / "demo_table_0.json").write_text("{}")  # (a run's own scene is never replaced)
    assert seed_kept(tmp_path, "demo_table", [0, 1, 7]) == ["demo_table_1.json"]
    assert (tmp_path / "scenes" / "demo_table_0.json").read_text() == "{}"
    k = json.loads((tmp_path / "scenes" / "demo_table_1.json").read_text())
    assert set(k) == {"meas", "start"} and len(k["meas"]["items"]) >= 3
