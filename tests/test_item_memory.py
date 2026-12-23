"""Item memory (roplay/storage/item_memory.py) and the physics tiers it tops (eyes/physics.py: measured > typical >
catalogue > VLM > default): identity by name + look, the fold of weighings (never surer than measured), the
per-item grip prior on the retry and next time, the real pick's write, and nothing changed without a memory."""

import json
import types

import pytest

CAN = ("cylinder", [0.033, 0.122])
RED = [0.85, 0.1, 0.1, 1.0]
BLUE = [0.1, 0.2, 0.85, 1.0]


@pytest.fixture
def mem(tmp_path, monkeypatch):
    from roplay.storage.item_memory import ItemMemory

    p = tmp_path / "items" / "memory.jsonl"
    monkeypatch.setenv("ROPLAY_ITEM_MEMORY", str(p))
    return ItemMemory(p)


def _sig(shape=CAN[0], dims=CAN[1], rgba=RED):
    from roplay.storage.item_memory import signature

    return signature(shape, dims, rgba)


def _weigh(mem, mass, std=0.03, names=("the red can", "can"), sig=None, grip="r:side0@+35"):
    return mem.record_pick(list(names), sig or _sig(), grip=grip, result="held",
                           payload={"mass_kg": mass, "std_kg": std, "how": "ref", "ok": True})


def test_identity_by_name_and_look(mem):
    iid = _weigh(mem, 0.37)
    assert iid and mem.match(["red can"], _sig()) == (iid, mem.match(["red can"], _sig())[1])
    assert mem.match(["the can"], _sig(dims=[0.034, 0.118]))[0] == iid  # the eyes' fit a bit off: same can
    assert mem.match(["can"], _sig(rgba=BLUE)) is None  # another colour: another item
    assert mem.match(["can"], _sig(dims=[0.05, 0.2])) is None  # another size
    assert mem.match(["cube"], _sig()) is None  # nothing in common by name
    assert mem.match([], _sig())[0] == iid  # no name at all: a very close look only
    assert mem.match([], _sig(dims=[0.038, 0.14])) is None
    assert mem.identify(["thing"], _sig(rgba=BLUE)) is None  # never a nameless new memory


def test_file_round_trip_and_a_torn_line(mem):
    from roplay.storage.item_memory import ItemMemory

    iid = _weigh(mem, 0.37)
    mem.record_pick(["red can"], _sig(), grip="r:top", result="slipped")
    with open(mem.path, "a") as f:
        f.write('{"item": "x", "kind": "gr')  # power cut mid-write
    again = ItemMemory(mem.path)
    assert set(again.items) == {iid}
    s = again.get(iid).summary()
    assert s["grasps"] == 2 and s["held"] == 1 and s["slipped"] == 1 and s["success_rate"] == 0.5
    assert s["weighed_n"] == 1 and s["mass_kg"] == pytest.approx(0.37)
    assert s["last_seen"] is None  # no pose given


def test_fold_never_surer_than_measured(mem):
    from roplay.perception.eyes.physics import Physics
    from roplay.storage.item_memory import MIN_TIGHTEN_N

    prior = Physics(0.2, 0.09, 0.4, 0.08, "catalogue", "can via 'can'")  # (wide: can't tell full from empty)
    iid = _weigh(mem, 0.36, std=0.02)
    one = mem.physics(iid, prior)
    assert one.source == "measured" and one.mass == pytest.approx(0.36) and one.memory_id == iid
    assert one.mass_std >= prior.mass_std  # one weighing: no narrower than the prior
    assert one.mass + one.mass_std >= prior.mass + prior.mass_std - 1e-9  # the heavy end never lighter
    for m in (0.37, 0.365)[: MIN_TIGHTEN_N - 1]:
        _weigh(mem, m, std=0.02)
    tight = mem.physics(iid, prior)
    assert tight.mass_std < prior.mass_std and tight.mass_std >= 0.01  # enough that agree: tighter, not below floor
    assert tight.mass == pytest.approx(0.365, abs=0.006)
    assert tight.provenance["mass"] == f"measured n={MIN_TIGHTEN_N}" and tight.provenance["friction"] == "catalogue"
    # a can that got drunk: the weighings disagree -> stays wide
    for m in (0.03, 0.02, 0.025):
        _weigh(mem, m, std=0.02)
    wide = mem.physics(iid, prior)
    assert not mem.get(iid).mass()["consistent"] and wide.mass_std >= prior.mass_std


def test_a_useless_weighing_is_not_used(mem):
    iid = mem.record_pick(["mug"], _sig("cylinder", [0.04, 0.1], BLUE), grip="r:top", result="held",
                          payload={"mass_kg": 0.05, "std_kg": 0.2, "ok": True})
    assert mem.physics(iid) is None  # less sure than its own mean: no measured tier
    iid2 = mem.record_pick(["cup"], _sig("cylinder", [0.04, 0.09], RED), grip="r:top", result="slipped",
                           payload={"mass_kg": 0.05, "std_kg": 0.01, "ok": True})
    assert mem.get(iid2).weighings == []  # a weighing only from a grasp that held


def test_tier_precedence_and_provenance(mem):
    from roplay.perception.eyes.physics import item_physics

    base = item_physics(["red can"], {}, *CAN)
    assert base.source == "catalogue" and base.memory_id is None
    assert item_physics(["red can"], {}, *CAN, memory=mem, sig=_sig()) == base  # empty memory: as before
    iid = mem.record_pick(["red can"], _sig(), grip="r:top", result="held")  # remembered, nothing weighed
    linked = item_physics(["red can"], {}, *CAN, memory=mem, sig=_sig())
    assert linked.source == "catalogue" and linked.memory_id == iid and linked.mass == base.mass
    _weigh(mem, 0.371)
    got = item_physics(["red can"], {}, *CAN, memory=mem, sig=_sig())
    assert got.source == "measured" and got.memory_id == iid and "weighed 1x" in got.note
    assert got.provenance["prior"] == "catalogue"
    # another can (blue) isn't this one: the tiers below answer
    assert item_physics(["blue can"], {}, *CAN, memory=mem, sig=_sig(rgba=BLUE)).source == "catalogue"


def test_typical_tier(monkeypatch):
    from roplay.perception.eyes.physics import item_physics, stated_volume_ml

    assert stated_volume_ml("a 330 ml can") == pytest.approx(330) and stated_volume_ml("12 oz can") == pytest.approx(354.9, abs=0.5)
    p = item_physics(["the 330 ml can"], {}, "cylinder", [0.033, 0.115])
    assert p.source == "typical" and p.note.startswith("eu_can_330") and "source" in p.provenance
    full = item_physics(["a full 355ml soda can"], {}, *CAN)
    assert full.source == "typical" and full.mass == pytest.approx(0.375) and full.mass_std < 0.02
    assert item_physics(["red can"], {}, *CAN).source == "catalogue"  # the catalogue's sourced match: as before
    assert item_physics(["tennis ball"], {}, "cylinder", [0.033, 0.066]).source == "catalogue"  # (sourced there too)
    gb = item_physics(["golf ball"], {}, "cylinder", [0.0214, 0.0428])  # the catalogue only knows "ball" (an estimate)
    assert gb.source == "typical" and gb.mass == pytest.approx(0.0459)
    assert item_physics(["golf ball"], {}, "cylinder", [0.0214, 0.0428], typical=False).source == "catalogue"
    assert item_physics(["golf ball"], {}, "cylinder", [0.06, 0.12]).source == "catalogue"  # far off its size
    apple = item_physics(["an apple"], {}, "cylinder", [0.038, 0.076])
    assert apple.source in ("typical", "catalogue")  # (typical when the catalogue's apple is only an estimate)
    monkeypatch.setenv("ROPLAY_TYPICAL", "0")
    assert item_physics(["the 330 ml can"], {}, "cylinder", [0.033, 0.115]).source == "catalogue"


def test_typical_table_has_a_source_per_entry():
    import yaml

    from roplay.perception.eyes.physics import TYPICAL_FILE, typical_table

    raw = yaml.safe_load(TYPICAL_FILE.read_text())["items"]
    assert len(raw) >= 15 and all(e.get("source") for e in raw.values())
    assert set(typical_table()) == set(raw)


def test_item_grip_prior_turns_a_slipped_family_down_on_this_item_only(mem):
    from roplay.learn.real_grips import ItemGripPrior, Priors, prior_weight

    iid = mem.record_pick(["red can"], _sig(), grip="r:side25@f1^12~", result="slipped")
    mem.record_pick(["red can"], _sig(), grip="r:side0@+35", result="held", item_id=iid)
    p = ItemGripPrior.for_item(mem, iid, kind="can")
    assert p.weight("l:side25@f3^14", "can") < 1.0  # the same family (face label, arm, roll do not matter; the raise in 10 mm bands does)
    assert p.weight("r:side0@+35~", "can") > 1.0
    assert p.weight("r:top", "can") == 1.0  # no data: as before
    assert p.weight("r:side25@f1^12~", "cube") == 1.0  # another item
    both = Priors(None, p)
    assert prior_weight(both, "r:side25@f1^12~", "can", "cylinder") == pytest.approx(p.weight("r:side25@f1^12~", "can"))
    assert ItemGripPrior.for_item(mem, "nope") is None and ItemGripPrior.for_item(None, iid) is None


def test_a_carry_slip_turns_the_held_grasp_into_a_slip(mem):
    iid = mem.record_pick(["red can"], _sig(), grip="r:top", result="held")
    mem.record_pick(["red can"], _sig(), grip="r:top", result="slipped", item_id=iid, phase="carry")
    assert mem.grip_outcomes(iid) == {"top": (0, 1)}


def test_rehearsal_reads_the_items_memory(mem, monkeypatch):
    """The retry / next look: an ItemMeas the eyes matched to a memory rehearses with that item's grip prior on
    top of the robot's, and its measured mass (the fail-safe heavy end of it)."""
    from roplay.perception.eyes.physics import item_physics
    from roplay.sim import rehearse as R
    from roplay.sim.tabletop import ItemMeas, TabletopMeas, conservative_meas, load

    iid = mem.record_pick(["red can"], _sig(), grip="r:side25@f1^12~", result="slipped")
    for m in (0.36, 0.37, 0.365):
        _weigh(mem, m, std=0.02)
    ph = item_physics(["can", "red can"], {}, *CAN, memory=mem, sig=_sig())
    assert ph.source == "measured" and ph.memory_id == iid
    meas = load(__import__("pathlib").Path(__file__).resolve().parents[1] / "data" / "robot" / "a1" / "live16" / "scene.yaml")
    it = meas.items[0]
    it.mass, it.mass_std, it.physics_source, it.memory_id = ph.mass, ph.mass_std, "measured", iid
    prior = R._item_prior(meas, it.name)
    assert prior is not None and prior.weight("r:side25@f2^14", it.kind) < 1.0
    heavy = next(i for i in conservative_meas(meas)[0].items if i.name == it.name)
    assert heavy.mass == pytest.approx(ph.mass + ph.mass_std)
    it.memory_id = None
    assert R._item_prior(meas, it.name) is None  # no memory: the ranking as before
    assert isinstance(meas, TabletopMeas) and isinstance(it, ItemMeas)


def test_item_meas_dumps_unchanged_without_memory_fields():
    from roplay.sim.tabletop import ItemMeas

    a = ItemMeas(name="can_0", kind="can", shape="cylinder", dims=[0.033, 0.122], x=0.5, y=0.0)
    d = a.model_dump()
    assert "aka" not in d and "memory_id" not in d
    b = a.model_copy(update={"aka": ["can", "the red can"], "memory_id": "red_can_abc"})
    assert b.model_dump()["memory_id"] == "red_can_abc"


def test_real_pick_is_remembered(mem, monkeypatch):
    """RehearsedSkills._remember: the last real grasp of the item, under the look's names and signature, with its
    weighing, width and where it was."""
    from roplay.runtime.g2.rehearsed import RehearsedSkills
    from roplay.sim.tabletop import ItemMeas
    from roplay.storage.item_memory import ItemMemory

    logged = []
    it = ItemMeas(name="obj_1", kind="can", shape="cylinder", dims=[0.033, 0.122], x=0.6, y=-0.05, rgba=RED,
                  aka=["can", "the red can"], mass=0.2)
    fake = types.SimpleNamespace(
        remember=True, remembered=[], look_meas=types.SimpleNamespace(items=[it]),
        grip_log=types.SimpleNamespace(records=[{"item": "obj_1", "grip": "r:side0@+35", "result": "held",
                                                 "payload": {"mass_kg": 0.372, "std_kg": 0.03, "how": "ref", "ok": True},
                                                 "width_check": {"width_m": 0.067, "planned_m": 0.066},
                                                 "probe": {"fall_m": 0.0001}, "arm": "right"}]),
        r=types.SimpleNamespace(_record=lambda kind, **d: logged.append((kind, d))))
    obj = types.SimpleNamespace(object_id="obj_1", label="can", shape="cylinder", extents=[0.066, 0.066, 0.122],
                                pose=[0.6, -0.05, 0.8, 0.0])
    RehearsedSkills._remember(fake, obj, "pick")
    m = ItemMemory(mem.path)
    (iid,) = list(m.items)
    s = m.get(iid).summary()
    assert s["held"] == 1 and s["weighed_n"] == 1 and s["mass_kg"] == pytest.approx(0.372)
    assert s["width_m"] == pytest.approx(0.067) and s["last_seen"]["pose"] == [0.6, -0.05]
    assert "the red can" in s["names"] and logged[0][0] == "item_memory" and fake.remembered[0]["memory_id"] == iid
    assert m.object_memory_entry(iid).item_id == iid
    fake.remember = False
    RehearsedSkills._remember(fake, obj, "pick")
    assert len(ItemMemory(mem.path).lines) == len(m.lines)
    lines = [json.loads(x) for x in mem.path.read_text().splitlines()]
    assert {x["kind"] for x in lines} == {"grasp", "weighed", "width", "seen"}


def test_weighing_at_rest_goes_to_the_picks_memory(mem, monkeypatch):
    """Probe off: the pick is remembered without a mass; the weighing at the drop's start joins that memory."""
    from roplay.motion import grab
    from roplay.runtime.g2.rehearsed import RehearsedSkills
    from roplay.storage.item_memory import ItemMemory

    iid = mem.record_pick(["red can"], _sig(), grip="r:side0@+35", result="held")
    monkeypatch.setattr(grab, "weigh_at_rest", lambda r, item: {"mass_kg": 0.36, "std_kg": 0.02, "how": "ref",
                                                                "ok": True, "at": "rest"})
    fake = types.SimpleNamespace(held=types.SimpleNamespace(item="obj_1"), remember=True,
                                 remembered=[{"item": "obj_1", "memory_id": iid, "result": "held", "phase": "pick"}],
                                 grip_log=types.SimpleNamespace(records=[{"item": "obj_1", "grip": "r:side0@+35"}]), r=None)
    obj = types.SimpleNamespace(object_id="obj_1")
    rec = RehearsedSkills._weigh_at_rest(fake, obj)
    assert rec["at"] == "rest"
    assert ItemMemory(mem.path).get(iid).mass()["mass_kg"] == pytest.approx(0.36)
    fake.held = None
    assert RehearsedSkills._weigh_at_rest(fake, obj) is None  # nothing in the hand: nothing to weigh


def test_memory_off(monkeypatch, tmp_path):
    from roplay.storage.item_memory import ItemMemory, memory_path

    monkeypatch.setenv("ROPLAY_ITEM_MEMORY", "off")
    assert memory_path() is None and ItemMemory.default() is None and ItemMemory.for_writing() is None
    monkeypatch.setenv("ROPLAY_ITEM_MEMORY", str(tmp_path / "none.jsonl"))
    assert ItemMemory.default() is None  # no file yet: every tier as before
