"""The shape step of the asset stage: bodies, providers, and a mesh body on a job's tables."""

from __future__ import annotations

import json

import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")

from roplay.factory.assets import body as B  # noqa: E402
from roplay.factory.assets import shapes as S  # noqa: E402


def _ring_parts(r_out=0.045, r_in=0.038, h=0.09, n=8):
    """A hollow cylinder as n convex wedges (no decomposition needed: each wedge's hull is its own part)."""
    parts = []
    for k in range(n):
        a0, a1 = 2 * np.pi * k / n, 2 * np.pi * (k + 1) / n
        ring = [(r * np.cos(a), r * np.sin(a), z) for a in (a0, a1) for r in (r_in, r_out) for z in (-h / 2, h / 2)]
        hull = trimesh.Trimesh(np.array(ring), process=False).convex_hull
        parts.append((np.asarray(hull.vertices), np.asarray(hull.faces)))
    return parts


def test_primitive_is_the_old_body():
    p = S.PrimitiveShape()
    q = lambda dims, side: p.propose(S.ShapeQuery("x", dims, side))  # noqa: E731
    assert (q((0.122, 0.066, 0.065), "cylinder").shape, q((0.122, 0.066, 0.065), "cylinder").dims) == ("cylinder", [0.0328, 0.122])
    assert q((0.16, 0.158, 0.03), "cylinder").dims == [0.0795, 0.03]  # a disc
    assert q((0.171, 0.019, 0.018), "cylinder").shape == "box"  # a rod lies
    b = q((0.15, 0.09, 0.06), "box")
    assert (b.shape, b.dims, b.provider, b.confidence) == ("box", [0.15, 0.09, 0.06], "primitive", 1.0)
    assert b.sorted_dims() == [0.15, 0.09, 0.06] and "mesh" not in b.kind_entry("x", "video")


def test_dims_on_axes_and_stretch():
    assert S.dims_on_axes([0.08, 0.12, 0.09], [0.106, 0.094, 0.082]) == [0.082, 0.106, 0.094]
    assert S.stretch([0.1, 0.1, 0.1], [0.1, 0.1, 0.1]) == pytest.approx(1.0)
    assert S.stretch([0.1, 0.1, 0.1], [0.2, 0.1, 0.1]) == pytest.approx(2.0)


def test_laid_down_puts_the_long_axis_along_x_and_the_narrow_side_up():
    rod = trimesh.creation.box(extents=[0.036, 0.025, 0.164])  # a remote standing on its end
    out, lying = B.laid_down(rod)
    assert lying and np.ptp(out.vertices, axis=0) == pytest.approx([0.164, 0.036, 0.025])
    assert out.volume == pytest.approx(rod.volume)  # (a turn, not a mirror image: the winding is kept)
    mug = trimesh.creation.cylinder(radius=0.045, height=0.09)
    assert B.laid_down(mug)[1] is False


def test_write_asset_and_cached_body(tmp_path):
    meta = B.write_asset(_ring_parts(), tmp_path / "ring", {"source": "test"})
    assert meta["parts"] == 8 and meta["size_m"] == pytest.approx([0.09, 0.09, 0.09], abs=1e-3)
    from roplay.sim.mesh_items import asset

    a = asset(str((tmp_path / "ring").resolve()))  # an asset folder by its absolute path
    assert len(a["parts"]) == 8
    # a mesh file is decomposed once and read back after that
    path = tmp_path / "models" / "set" / "block.obj"
    path.parent.mkdir(parents=True)
    trimesh.creation.box(extents=[0.06, 0.05, 0.04]).export(path)
    b1 = B.cached_mesh_body(path, tmp_path / "cache", provider="t")
    stamp = (tmp_path / "cache" / B.asset_key(path) / "item.yaml").stat().st_mtime_ns
    b2 = B.cached_mesh_body(path, tmp_path / "cache", provider="t")
    assert b1.dims == pytest.approx([0.06, 0.05, 0.04], abs=1e-3) and b2.dims == b1.dims and b2.mesh == b1.mesh
    assert (tmp_path / "cache" / B.asset_key(path) / "item.yaml").stat().st_mtime_ns == stamp


def test_mesh_file_provider_and_order(tmp_path):
    d = tmp_path / "generated"
    d.mkdir()
    trimesh.creation.box(extents=[1.0, 0.8, 0.5]).export(d / "white_mug.obj")  # a generator's mesh has no real size
    (d / "white_mug.json").write_text(json.dumps({"confidence": 0.8, "source": "a generator"}))
    q = S.ShapeQuery("white mug", [0.106, 0.094, 0.082])
    got = S.choose_body(q, {"order": ["mesh_file", "primitive"], "mesh_file": {"dir": str(d)}})
    assert got.body.shape == "mesh" and got.body.provider == "mesh_file" and got.body.confidence == 0.8
    assert got.body.dims == pytest.approx([0.106, 0.094, 0.082]) and got.tried[0]["taken"] is True
    # under its bar: recorded, and the primitive is used
    low = S.choose_body(q, {"order": ["mesh_file"], "mesh_file": {"dir": str(d), "min_confidence": 0.9}})
    assert low.body.provider == "primitive" and low.tried[0]["taken"] is False and low.tried[-1]["provider"] == "primitive"
    # no file for the item, or a provider that breaks: the primitive, with the reason kept
    none = S.choose_body(S.ShapeQuery("green toy", [0.05, 0.05, 0.05]), {"order": ["mesh_file"], "mesh_file": {"dir": str(d)}})
    assert none.body.provider == "primitive" and none.tried[0] == {"provider": "mesh_file", "body": None}
    (d / "red_toy.obj").write_text("not a mesh")
    bad = S.choose_body(S.ShapeQuery("red toy", [0.05, 0.05, 0.05]), {"order": ["mesh_file"], "mesh_file": {"dir": str(d)}})
    assert bad.body.provider == "primitive" and "error" in bad.tried[0]
    with pytest.raises(ValueError, match="shape provider"):
        S.provider("nope")
    assert S.choose_body(q).body.provider == "primitive"  # a job that says nothing gets the bodies it got before


def test_a_mesh_body_stands_on_a_jobs_tables(tmp_path):
    """A measured kind with convex parts goes through scene_kinds onto a stationary table and into the twin."""
    pytest.importorskip("mujoco")
    from roplay.factory.sim_build import check_table
    from roplay.factory.tables import scene_kinds, tables_for
    from roplay.sim.tabletop import KIND_MESHES, KINDS, ItemMeas

    B.write_asset(_ring_parts(), tmp_path / "ring")
    body = B.Body("mesh", [0.09, 0.09, 0.09], "test", 1.0, str((tmp_path / "ring").resolve()))
    recipe = {"measured_kinds": {"white mug": body.kind_entry("white mug", "video")}}
    with scene_kinds(recipe):
        assert KIND_MESHES["white mug"] == body.mesh
        meas, _, _ = tables_for(1000, "stationary", ["white mug"])
        mugs = [i for i in meas.items if i.kind == "white mug"]
        assert mugs and all(i.shape == "mesh" and i.mesh == body.mesh for i in mugs)
        assert len({round(i.yaw, 3) for i in mugs}) == len(mugs)  # (each one turned its own way)
        back = type(meas).model_validate(json.loads(meas.model_dump_json()))  # the scene a skill is handed
        assert back.items[0].mesh == body.mesh
        c = check_table(1000, ["white mug"], 0.5, "stationary")
        assert c["ok"], c["problems"]
    assert "white mug" not in KIND_MESHES and not dict.__contains__(KINDS, "white mug")
    with pytest.raises(ValueError, match="needs its asset"):
        ItemMeas(name="m_0", kind="no such kind", shape="mesh", dims=[0.1, 0.1, 0.1], x=0.6, y=0.0)
