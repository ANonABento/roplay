"""The object and action libraries (configs/library/, roplay/library): every file validates, the
eyes' physics tiers read the object library, every action / implementation named exists in code,
and the loader never touches the venues' answer key (configs/venues/props.yaml)."""

import ast
import builtins
import io
from pathlib import Path

import pytest

import roplay.library as L
from roplay.library import (ACTIONS_DIR, OBJECTS_DIR, ROOT, item_physics_config, load_actions, load_guards,
                            load_objects, load_objects_from)


def test_object_library_validates():
    lib = load_objects_from(OBJECTS_DIR)
    assert len(lib.categories) >= 20 and lib.materials
    for k, c in lib.categories.items():
        assert c.names == [n.lower() for n in c.names], k
        for s in c.states.values():  # a state's mass sits inside the category's band
            if s.mass_kg is not None and c.mass_kg.range is not None:
                assert c.mass_kg.range[0] <= s.mass_kg.value <= c.mass_kg.range[1], k
        if c.geometry.mesh:
            assert (ROOT / c.geometry.mesh).exists(), (k, c.geometry.mesh)
    assert set(lib.categories["can"].states) == {"empty", "full"}


def test_band_needs_one_of_value_or_range():
    with pytest.raises(Exception):
        L.Band(provenance="estimate")
    with pytest.raises(Exception):
        L.Band(value=1.0, range=(0.0, 2.0), provenance="estimate")
    with pytest.raises(Exception):
        L.Band(value=1.0, provenance="a guess")  # not a provenance


def test_eyes_physics_reads_the_library():
    from roplay.perception.eyes.physics import PHYSICS_DIR, load

    assert Path(PHYSICS_DIR).resolve() == OBJECTS_DIR.resolve()
    cfg = load()
    assert set(cfg["kinds"]) == set(load_objects().categories)
    assert cfg["kinds"]["can"]["mass_kg"] == [0.015, 0.385] and cfg["kinds"]["can"]["states"] == {"empty": 0.015, "full": 0.385}
    assert cfg["default"] == {**cfg["default"], **item_physics_config()["default"]}


def test_actions_validate_and_cover_the_skills():
    acts = load_actions()
    assert {"pick", "place", "discard", "hand_over", "home", "go_to", "look"} <= set(acts)
    for a in acts.values():
        assert a.implementations, a.name
        for i in a.implementations:
            assert i.twin_eval is not None and isinstance(i.pre_check, bool)


def _defined(path: Path, qual: str) -> bool:
    """`qual` (a function, class or Class.method) is defined at the top of `path` (parsed, not imported)."""
    body = ast.parse(path.read_text()).body
    for part in qual.split("."):
        hit = next((n for n in body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    and n.name == part), None)
        if hit is None:
            return False
        body = hit.body
    return True


def _code_refs():
    for a in load_actions().values():
        for i in a.implementations:
            yield from ((a.name, i.key, c) for c in i.code)
    for g, guard in load_guards().items():
        yield from (("guard", g, c) for c in guard.code)


@pytest.mark.parametrize("action,impl,ref", list(_code_refs()))
def test_every_named_implementation_exists_in_code(action, impl, ref):
    f, _, qual = ref.partition(":")
    assert (ROOT / f).is_file(), ref
    assert _defined(ROOT / f, qual), ref


def test_named_tools_packages_profiles_and_categories_exist():
    from roplay.orchestrator.tools import TOOLS
    from roplay.skills import load_library

    tools = {t.name for t in TOOLS}
    skills = load_library()
    cats = set(load_objects().categories)
    for a in load_actions().values():
        assert a.tool is None or a.tool in tools, a.name
        for i in a.implementations:
            assert (ROOT / "configs" / "robots" / f"{i.gripper_profile}.yaml").exists(), i.key
            assert set(i.skill_packages) <= set(skills), (i.key, i.skill_packages)
        for r in a.grasp_rules:
            assert (ROOT / "configs" / "robots" / f"{r.gripper_profile}.yaml").exists()
            assert set(r.categories) <= cats | {"any"}, (a.name, r.categories)


def test_loader_never_reads_the_answer_key(monkeypatch):
    """configs/venues/props.yaml is the twin's answer key: no robot code path (this loader, the eyes'
    physics tiers) may read it."""
    from roplay.perception.eyes import physics

    seen = []
    real_open, real_read = builtins.open, Path.read_text

    def spy_open(f, *a, **k):
        seen.append(str(f))
        return real_open(f, *a, **k)

    def spy_read(self, *a, **k):
        seen.append(str(self))
        return real_read(self, *a, **k)

    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.setattr(io, "open", spy_open)
    monkeypatch.setattr(Path, "read_text", spy_read)
    L._objects_cached.cache_clear()
    physics._load.cache_clear()
    load_objects()
    load_actions()
    item_physics_config()
    physics.item_physics(["sprite"], {}, "cylinder", [0.033, 0.122])
    assert seen, "the spy saw no reads"
    assert not [p for p in seen if "props" in Path(p).name or "venues" in Path(p).parts], seen
    with pytest.raises(ValueError):
        load_objects_from(ROOT / "configs" / "venues")
    L._objects_cached.cache_clear()
    physics._load.cache_clear()
