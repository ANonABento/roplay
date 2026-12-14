"""Item physics for the eyes' twin (roplay/perception/eyes/physics.py, the object library configs/library/objects/):
catalogue by name -> the VLM's guess -> the default, each with a spread; old scene files still load;
one world drawn from the spreads. No hardware, no network."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from roplay.perception.eyes.physics import item_physics, load, match_kind, pose_std, words
from roplay.sim.tabletop import ItemMeas, TabletopMeas, load as load_meas, sample_meas, to_scene

CAN = ("cylinder", [0.033, 0.122])


def kind(name, shape="", dims=()):
    hit = match_kind(name, shape, dims)
    return hit[0] if hit else None


def test_words_normalise():
    assert words("The Red Soda Cans") == ["soda", "can"]
    assert words("french fries") == ["french", "fry"]
    assert words("") == [] and words(None) == []


@pytest.mark.parametrize("name,want", [("can", "can"), ("red can", "can"), ("the Soda Cans", "can"), ("tin", "can"),
                                       ("coke", "can"), ("white cube", "cube"), ("wooden block", "cube"),
                                       ("paper cup", "paper_cup"), ("coffee mug", "mug"), ("black sock roll", "sock_roll"),
                                       ("tennis ball", "tennis_ball"), ("ball", "ball"), ("water bottle", "bottle"),
                                       ("thing", None), ("unknown object", None), ("", None), ("laptop", None)])
def test_label_to_kind(name, want):
    assert kind(name) == want


def test_size_picks_between_kinds_and_rejects_far_off():
    assert kind("cup", "cylinder", [0.040, 0.095]) == "paper_cup"
    assert kind("cup", "cylinder", [0.044, 0.150]) == "soda_cup"
    assert kind("can", *CAN) == "can"
    assert kind("can", "cylinder", [0.20, 0.50]) is None  # a 40 cm "can" is not a drink can
    assert kind("cube", "box", [0.075, 0.075, 0.075]) == "cube"  # the 7.5 cm cube


def test_catalogue_mass_band_and_empty_full():
    p = item_physics(["red can"], {}, *CAN)
    assert p.source == "catalogue" and "can via" in p.note
    assert p.mass == pytest.approx((0.015 + 0.385) / 2) and p.mass_std == pytest.approx((0.385 - 0.015) / 4)
    assert p.friction == pytest.approx(0.40) and p.friction_std > 0
    e = item_physics(["empty can"], {}, *CAN)
    f = item_physics(["full can"], {}, *CAN)
    assert e.mass == pytest.approx(0.015) and f.mass == pytest.approx(0.385) and e.mass_std < p.mass_std
    # the VLM's hollow / liquid is a guess from the outside (12-15: it called the full can hollow -> 15 g): it
    # never narrows a band; only the words do
    for hl in ("liquid", "hollow"):
        g = item_physics(["can"], {"hollow_or_liquid": hl}, *CAN)
        assert g.mass == pytest.approx(p.mass) and g.mass_std == pytest.approx(p.mass_std)
    s = item_physics(["tennis ball"], {}, "cylinder", [0.033, 0.066])  # a single value: modest relative spread
    assert s.mass == pytest.approx(0.058) and s.mass_std == pytest.approx(0.15 * 0.058)


def test_names_in_order_label_then_phrase_then_vlm():
    # unnamed by the detector, the person said "the cube": catalogue
    assert item_physics(["", "the cube", ""], {}, "box", [0.075] * 3).note.startswith("cube")
    # only the VLM's name: still the catalogue
    p = item_physics(["", "", "white paper cup"], {"name": "white paper cup", "material_class": "metal"}, "cylinder", [0.04, 0.09])
    assert p.source == "catalogue" and p.note.startswith("paper_cup")


def test_vlm_tier_material_table_not_raw_mu():
    a = {"name": "odd gadget", "material_class": "Rubber", "estimated_mass_kg": 0.2, "hollow_or_liquid": "solid",
         "friction": 0.01}
    p = item_physics(["odd gadget"], a, "box", [0.05, 0.05, 0.05])
    assert p.source == "vlm" and p.friction == pytest.approx(0.90)  # from the table, not the model's 0.01
    assert p.mass == pytest.approx(0.2) and p.mass_std == pytest.approx(0.1)


@pytest.mark.parametrize("about,mass", [({"material_class": "metal", "estimated_mass_kg": "0.3"}, 0.3),
                                        ({"material_class": "plastic", "estimated_mass_kg": "350 g"}, 0.35),
                                        ({"material": "glass", "mass_g": 120}, 0.12),  # describe()'s older fields
                                        ({"material_class": "aluminium can stuff", "estimated_mass_kg": "lots"}, None),
                                        ({"estimated_mass_kg": 0.5}, 0.5)])
def test_vlm_tier_tolerates_formats(about, mass):
    p = item_physics(["gizmo"], about, "box", [0.06, 0.06, 0.06])
    assert p.source == "vlm"
    if mass is not None:
        assert p.mass == pytest.approx(mass)
    else:  # material only: density x volume, wide spread
        assert 0 < p.mass < 1 and p.mass_std >= 0.7 * p.mass and p.friction == pytest.approx(0.40)


@pytest.mark.parametrize("about", [{}, {"name": "gizmo"}, {"material_class": "unobtainium"},
                                   {"estimated_mass_kg": "heavy-ish"}, {"estimated_mass_kg": -3},
                                   {"estimated_mass_kg": float("nan")}, {"estimated_mass_kg": True}])
def test_default_tier_when_nothing_usable(about):
    d = load()["default"]  # the object library's estimation.yaml (density, relative spread)
    p = item_physics(["thing"], about, "box", [0.07, 0.06, 0.08])
    assert p.source == "default"
    assert p.mass == pytest.approx(d["density_kg_m3"] * 0.07 * 0.06 * 0.08, abs=1e-3)
    assert p.mass_std == pytest.approx(d["mass_rel_std"] * p.mass, abs=1e-3)
    assert p.friction == pytest.approx(0.6) and p.friction_std == pytest.approx(0.25)
    assert item_physics([], None, "box", [0.001] * 3).mass == pytest.approx(0.02)  # clipped
    assert item_physics([], None, "box", [1.0] * 3).mass == pytest.approx(0.6)


def test_missing_config_falls_to_default(tmp_path, monkeypatch):
    monkeypatch.setenv("ROPLAY_ITEM_PHYSICS", str(tmp_path / "nope.yaml"))
    assert load()["kinds"] == {}
    p = item_physics(["red can"], {"material_class": "metal"}, *CAN)
    assert p.source == "default"


def test_pose_std():
    """Measured per shape on the 12-11 mat (P1): the fit rms no longer widens it; the terms add."""
    assert pose_std("cylinder", 0.002) == [pytest.approx(0.007), 0.0]
    assert pose_std("box")[0] == pytest.approx(0.005) and pose_std("points")[0] == pytest.approx(0.012)
    assert pose_std("box", 0.004) == pose_std("box")
    xy, yaw = pose_std("points", 0.0, occluded=True)
    assert xy == pytest.approx(0.027) and yaw > 0.1
    assert pose_std("cylinder", outside_calib=True)[0] == pytest.approx(0.012)
    assert pose_std("box", occluded=True, flat=True, outside_calib=True)[0] == pytest.approx(0.035)
    assert pose_std("something new")[0] == pose_std("box")[0]


# --- scene.yaml -----------------------------------------------------------------------------------------
OLD = """
table: {near_x: 0.40, height: 0.77, depth: 0.6, length: 1.2, y: 0.0}
bin: {x: 0.9, y: -0.3, size: [0.3, 0.3, 0.1], z: 0.77}
items:
- {name: can_0, kind: can, shape: cylinder, dims: [0.033, 0.122], x: 0.6, y: 0.0, mass: 0.05, friction: 0.6}
- {name: cube_0, kind: cube, shape: box, dims: [0.057, 0.057, 0.057], x: 0.65, y: 0.1}
"""


def test_old_scene_yaml_loads_unchanged(tmp_path):
    f = tmp_path / "scene.yaml"
    f.write_text(OLD)
    m = load_meas(f)
    assert m.items[0].mass == 0.05 and m.items[0].mass_std is None and m.items[0].physics_source is None
    # no mass given: the object library's band for the kind (was a flat 50 g), spread and source with it
    cube = m.items[1]
    assert cube.physics_source == "catalogue" and cube.mass_std > 0 and 0.01 <= cube.mass <= 0.2, cube
    to_scene(m)
    rng = np.random.default_rng(0)
    assert sample_meas(m, rng).items[0].model_dump() == m.items[0].model_dump()  # no spreads: nothing drawn
    for p in sorted(Path(__file__).resolve().parents[1].glob("data/robot/a1/*/scene.yaml"))[:5]:  # the tape scenes
        load_meas(p)


def test_new_fields_round_trip(tmp_path):
    m = load_meas_from(OLD)
    m.items[0] = m.items[0].model_copy(update=dict(mass=0.2, mass_std=0.09, friction_std=0.08, pose_std=[0.01, 0.0],
                                                   physics_source="catalogue", physics_note="can via 'can'"))
    f = tmp_path / "s.yaml"
    f.write_text(yaml.safe_dump(m.model_dump(), sort_keys=False))
    assert load_meas(f).items[0] == m.items[0]


def load_meas_from(text):
    return TabletopMeas.model_validate(yaml.safe_load(text))


def test_sample_meas_draws_from_the_bands():
    it = ItemMeas(name="can_0", kind="can", shape="cylinder", dims=[0.033, 0.122], x=0.6, y=0.0, mass=0.2, mass_std=0.09,
                  friction=0.4, friction_std=0.08, pose_std=[0.01, 0.0], physics_source="catalogue")
    m = load_meas_from(OLD)
    m.items = [it, m.items[0].model_copy(update={"name": "can_9"})]  # (no band: mass given, no spread)
    a = sample_meas(m, np.random.default_rng(1))
    assert a.model_dump() == sample_meas(m, np.random.default_rng(1)).model_dump()  # same seed, same world
    assert m.items[0].mass == 0.2  # the original is untouched
    assert a.items[1].model_dump() == m.items[1].model_dump()
    assert a.items[0].mass_std is None and a.items[0].pose_std is None  # a drawn world is exact
    rng = np.random.default_rng(2)
    draws = [sample_meas(m, rng).items[0] for _ in range(3000)]
    assert m.items[0].mass_std == 0.09
    ms = np.array([d.mass for d in draws])
    assert (ms > 0).all() and ms.mean() == pytest.approx(0.2, rel=0.05) and ms.std() == pytest.approx(0.09, rel=0.1)
    assert np.std([d.x for d in draws]) == pytest.approx(0.01, rel=0.1)
    assert all(d.yaw == 0.0 for d in draws)  # a cylinder's yaw spread is 0
    assert min(d.friction for d in draws) >= 0.05


# --- the VLM's answer ------------------------------------------------------------------------------------
def test_choose_seen_with_and_without_physics():
    from roplay.perception.eyes.vlm import CHOOSE, SEEN_PHYS, SEEN_PHYS_HOW, SEEN_PLAIN, _json, _keep_seen

    for eg, how in ((SEEN_PHYS, SEEN_PHYS_HOW), (SEEN_PLAIN, "")):  # the prompt formats either way
        assert '"ids"' in CHOOSE.format(n=3, phrase="the can", seen_eg=eg, seen_how=how)
    objs = [SimpleNamespace(about={}) for _ in range(4)]
    raw = ('Here: {"seen": {"1": ["red soda can", "metal", 0.35, "liquid"], "2": "white cube", '
           '"3": {"name": "mug", "material": "ceramic", "mass_kg": "0.3"}, "4": [null, "", "garbage"], "9": "x"}, '
           '"ids": [1], "why": "red can"}')
    _keep_seen(_json(raw), objs)
    assert objs[0].about == {"name": "red soda can", "material_class": "metal", "estimated_mass_kg": 0.35,
                             "hollow_or_liquid": "liquid"}
    assert objs[1].about == {"name": "white cube"}
    assert objs[2].about["material_class"] == "ceramic" and objs[2].about["estimated_mass_kg"] == "0.3"
    assert objs[3].about == {"estimated_mass_kg": "garbage"}
    p = item_physics(["", "", objs[3].about.get("name", "")], objs[3].about, "box", [0.05] * 3)
    assert p.source == "default"  # garbled: no tier but the default
    # the old answer (no "seen", or seen as plain words): nothing breaks
    objs = [SimpleNamespace(about={}) for _ in range(2)]
    _keep_seen({"ids": [1]}, objs)
    _keep_seen({"seen": "a can and a cup"}, objs)
    _keep_seen({"seen": [{"id": 2, "name": "cup"}]}, objs)
    assert objs[0].about == {} and objs[1].about == {"name": "cup", "id": 2}


# --- the single rehearsal fails safe --------------------------------------------------------------------
def test_conservative_meas_heavy_and_slippery_end():
    from roplay.sim.tabletop import FAIL_SAFE_MU_FLOOR, conservative_meas

    m = load_meas_from(OLD)
    m.items[0] = m.items[0].model_copy(update=dict(mass=0.2, mass_std=0.09, friction=0.4, friction_std=0.08,
                                                   physics_source="catalogue"))
    m.items.append(ItemMeas(name="x", kind="thing", shape="box", dims=[0.05] * 3, x=0.7, y=0, mass=0.03, mass_std=0.024,
                            friction=0.6, friction_std=0.5, physics_source="default"))
    m.items.append(ItemMeas(name="y", kind="thing", shape="box", dims=[0.05] * 3, x=0.7, y=0.2, mass=0.05,
                            friction=0.1, friction_std=0.05))
    m.items[1] = m.items[1].model_copy(update=dict(mass=0.05, mass_std=None, friction=0.6, friction_std=None,
                                                   physics_source=None))  # a tape item: no band
    c, said = conservative_meas(m)
    assert c.items[0].mass == pytest.approx(0.29) and c.items[0].friction == pytest.approx(0.32)
    assert c.items[1].model_dump() == m.items[1].model_dump()  # no band (tape scene): as given
    assert c.items[2].friction == pytest.approx(FAIL_SAFE_MU_FLOOR)  # floored
    assert c.items[3].friction == pytest.approx(0.1)  # never above its own mean
    assert len(said) == 2 and said[0].startswith("can_0: mass 0.200 -> 0.290")
    assert m.items[0].mass == 0.2  # the original untouched
    # the gate rehearsal / mirror path: the best guess by default since 12-10 (safety review D2), the worst case on ask
    sc = {i.name: i for i in to_scene(m, fail_safe=True).items}
    assert sc["can_0"].mass == pytest.approx(0.29) and sc["can_0"].friction == pytest.approx(0.32)
    assert {i.name: i for i in to_scene(m).items}["can_0"].mass == pytest.approx(0.2)
    old = load_meas_from(OLD)  # a tape item with its mass given builds exactly as before
    assert [(i.mass, i.friction) for i in to_scene(old).items][:1] == [(i.mass, i.friction) for i in old.items][:1]


# --- one small VLM call about the chosen item -------------------------------------------------------------
class FakeVlm:
    def __init__(self, text, fail=False):
        self.text, self.fail, self.calls = text, fail, []

    def ask(self, image, prompt, max_tokens=300):
        self.calls.append(prompt)
        if self.fail:
            raise TimeoutError("slow")
        return self.text


def _ov(label="", about=None, shape="box", extents=(0.06, 0.06, 0.06)):
    o = SimpleNamespace(oid="obj_2", label=label, about=dict(about or {}), shape=shape, extents=extents)
    return SimpleNamespace(objects=[o]), o


@pytest.fixture
def no_marks(monkeypatch):
    import roplay.perception.eyes.vlm as V

    monkeypatch.setattr(V, "marked", lambda ov, objs: (None, list(objs)))
    monkeypatch.delenv("ROPLAY_VLM_PHYSICS", raising=False)
    return V


def test_physics_for_chosen_asks_only_when_needed(no_marks, monkeypatch):
    V = no_marks
    js = '{"name": "rubber duck", "material_class": "rubber", "estimated_mass_kg": 0.04, "hollow_or_liquid": "hollow"}'
    ov, o = _ov()
    f = FakeVlm("Sure: " + js)
    r = V.physics_for_chosen(ov, f, "obj_2", "the duck")
    assert r["asked"] and r["why"] == "ok" and r["secs"] >= 0 and len(f.calls) == 1 and '"the duck"' in f.calls[0]
    assert o.about["material_class"] == "rubber"
    p = item_physics([o.label, "the duck", o.about["name"]], o.about, "box", [0.06] * 3)
    assert p.source == "vlm" and p.friction == pytest.approx(0.9) and p.mass == pytest.approx(0.04)
    # the catalogue knows it (phrase, label or the VLM's earlier name): no call
    for kw, named in ((dict(), "the red can"), (dict(label="cube"), ""), (dict(about={"name": "paper cup"}), "")):
        ov, o = _ov(**kw)
        f = FakeVlm(js)
        assert not V.physics_for_chosen(ov, f, "obj_2", named)["asked"] and not f.calls
    # choose already gave its physics: no call
    ov, o = _ov(about={"name": "gadget", "material_class": "metal"})
    f = FakeVlm(js)
    assert V.physics_for_chosen(ov, f, "obj_2", "the gadget")["why"] == "choose already said" and not f.calls
    # switched off, no VLM, a text-only one, nothing chosen
    ov, o = _ov()
    monkeypatch.setenv("ROPLAY_VLM_PHYSICS", "0")
    assert not V.physics_for_chosen(ov, FakeVlm(js), "obj_2", "the gadget")["asked"]
    monkeypatch.delenv("ROPLAY_VLM_PHYSICS")
    assert not V.physics_for_chosen(ov, None, "obj_2", "the gadget")["asked"]
    assert not V.physics_for_chosen(ov, SimpleNamespace(text_only=True), "obj_2", "x")["asked"]
    assert not V.physics_for_chosen(ov, FakeVlm(js), None, "x")["asked"]


def test_physics_for_chosen_survives_bad_answers(no_marks):
    V = no_marks
    for f, why in ((FakeVlm("no idea"), "no usable answer"), (FakeVlm("", fail=True), "failed")):
        ov, o = _ov()
        r = V.physics_for_chosen(ov, f, "obj_2", "the gadget")
        assert r["asked"] and r["why"].startswith(why) and o.about == {}
        assert item_physics(["the gadget"], o.about, "box", [0.06] * 3).source == "default"


# --- the props answer key scores the priors (eval only) ---------------------------------------------------
def test_physics_cover_and_props_score():
    from roplay.perception.eyes.twin import physics_cover, score_priors_on_props

    b = ItemMeas(name="c", kind="can", shape="cylinder", dims=[0.033, 0.122], x=0, y=0, mass=0.2, mass_std=0.09,
                 friction=0.4, friction_std=0.08)
    c = physics_cover(b, 0.369, 0.5)
    assert c["mass_ok"] and c["friction_ok"] and c["ok"] and c["mass_z"] == pytest.approx(1.88, abs=0.01)
    assert not physics_cover(b, 0.9, None)["ok"]
    exact = b.model_copy(update=dict(mass_std=None, friction_std=None))
    assert physics_cover(exact, 0.2, 0.4)["ok"] and not physics_cover(exact, 0.21, 0.4)["ok"]
    rows = score_priors_on_props()
    by_name = {r["name"]: r for r in rows}
    for name in ("drink can", "soda cup", "burger box", "fry carton"):  # named by what they are: covered
        assert by_name[name]["source"] == "catalogue" and by_name[name]["ok"], by_name[name]
    for name in ("ginger ale", "tonic water", "sparkling water", "root beer"):  # a drink word: the can category
        assert by_name[name]["source"] == "catalogue" and by_name[name]["ok"], by_name[name]
    assert by_name["sprite"]["source"] == "default" and by_name["sprite"]["ok"]  # brand only: the default band covers it
    assert all(r["ok"] for r in rows), [r for r in rows if not r["ok"]]


@pytest.mark.parametrize("said,unit,want", [("1,200 g", "kg", 1.2), ("1,200 g", "g", 1200.0), ("350 g", "kg", 0.35),
                                            ("about 0.3 kg", "kg", 0.3), ("0,35 kg", "kg", 0.35), ("300-400 g", "kg", 0.35),
                                            ("1.5 lbs", "kg", 0.680), ("120", "g", 120.0), ("0.12 kg", "g", 120.0),
                                            (0.35, "kg", 0.35), ("n/a", "kg", None)])
def test_mass_numbers_the_vlm_writes(said, unit, want):
    """'1,200 g' read 0.002 kg (the '1' before the comma, then a gram conversion twice through mass_g)."""
    from roplay.perception.eyes.physics import _num

    got = _num(said, unit)
    assert got == (None if want is None else pytest.approx(want, rel=1e-3))
