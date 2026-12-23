"""Item sizes from clips in the factory: the clip folder provider, the evidence stage carrying clips, and the
sim-build stage measuring items (a new body for an item with no twin kind, a delta for one with a kind, and the
named need when the clip has no good frames). Clips are the ray-cast shapes of test_factory_assets.py."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("trimesh")
pytest.importorskip("rtree")
cv2 = pytest.importorskip("cv2")

from roplay.factory import Runner, create_job  # noqa: E402
from roplay.factory.assets import metrics as M  # noqa: E402
from roplay.factory.assets import provider as PV  # noqa: E402
from roplay.factory.evidence import TakesEvidence, clip_folders  # noqa: E402
from roplay.factory.sim_build import TwinSimBuild, body_of, measure_items, scene_kinds, sorted_dims_of  # noqa: E402
from roplay.factory.spec import TaskSpec  # noqa: E402
from tests.test_factory_assets import K, can, carton, render  # noqa: E402

FRAMES = 4
SIZE_TOL_MM = 6.0  # the clip estimator's own test tolerance (5 mm) plus rounding of the body to 0.1 mm


def write_clip(folder, items, hand_on=(), wrong_scale=1.0):
    """A clip folder: FRAMES frames per item (each item rendered alone on the table; one frame set per item, so a
    frame holds one item), stored points, masks, a hand mask (touching the items in `hand_on`)."""
    folder.mkdir(parents=True)
    frames, truth = [], {}
    for name, mesh in items.items():
        key = name.replace(" ", "_")
        truth[name] = list(M.truth_dims_m(mesh))
        for i in range(FRAMES):
            pts, mask = render(mesh, noise_m=0.001, seed=i)
            fid = f"{key}_{i}"
            d = folder / fid
            d.mkdir()
            cv2.imwrite(str(d / "rgb.jpg"), np.full((*mask.shape, 3), 128, np.uint8))
            cv2.imwrite(str(d / f"mask_{key}.png"), mask.astype(np.uint8) * 255)
            hand = np.zeros_like(mask)
            if name in hand_on:
                ys, xs = np.nonzero(mask)
                hand[ys.min():ys.max(), xs.max() + 1:xs.max() + 30] = True  # a hand closed around the item:
                hand[ys.min():ys.max(), max(0, xs.min() - 30):xs.min()] = True  # fingers on one side, thumb on the other
            cv2.imwrite(str(d / "hand.png"), hand.astype(np.uint8) * 255)
            np.save(d / "points.npy", (pts * wrong_scale).astype(np.float32))
            (d / "frame.json").write_text(json.dumps({"K": list(K)}))
            frames.append(fid)
    (folder / "clip.json").write_text(json.dumps({"source": "synthetic", "frames": frames, "truth_dims_m": truth,
                                                  "items": {n: n.replace(" ", "_") for n in items}}))
    return folder


def job_spec(clip, items, **assets):
    return TaskSpec(task_id="clear", request="clear the table into the tub", items=list(items), success_check="all in the tub",
                    route="sim", route_reason="rigid",
                    stage_options={"evidence": {"clips": [str(clip)], "min_takes": 0},
                                   "sim_build": {"seeds": 1, **({"assets": assets} if assets else {})}})


def test_clip_folder_provider(tmp_path):
    clip = write_clip(tmp_path / "c", {"red can": can(), "juice carton": carton()})
    src = PV.ClipFolder(clip)
    assert src.items() == ["red can", "juice carton"] and len(src.frames()) == 2 * FRAMES
    assert src.key("red can") == "red_can" and src.key("can") == "red_can" and src.key("mug") is None
    assert src.matches("green can") == ["red can"] and src.matches("green can", exact=True) == []
    assert src.truth_dims_m("can") == pytest.approx(M.truth_dims_m(can()))
    obs = PV.observations(src, PV.make_depth("stored"), "juice carton", cache={})
    assert len(obs) == FRAMES and obs[0].hand is not None and not obs[0].hand.any() and obs[0].points_map.shape[2] == 3
    assert clip_folders(str(tmp_path)) == [clip] and clip_folders([str(clip)]) == [clip]
    with pytest.raises(ValueError):
        PV.make_depth("nope")
    with pytest.raises(FileNotFoundError):
        PV.ClipFolder(tmp_path)


def test_body_of_and_sorted_dims():
    assert body_of((0.122, 0.066, 0.065), "cylinder") == ("cylinder", [0.0328, 0.122])  # tall: radius, height
    assert body_of((0.16, 0.158, 0.03), "cylinder") == ("cylinder", [0.0795, 0.03])  # a disc
    assert body_of((0.15, 0.09, 0.06), "box") == ("box", [0.15, 0.09, 0.06])
    assert body_of((0.171, 0.019, 0.018), "cylinder") == ("box", [0.171, 0.019, 0.018])  # a marker lies; it is not a pin
    assert sorted_dims_of("cylinder", [0.033, 0.122]) == pytest.approx([0.122, 0.066, 0.066])


def test_measure_items_with_and_without_anchor(tmp_path):
    clip = write_clip(tmp_path / "c", {"red can": can(), "juice carton": carton()}, wrong_scale=1.2)
    plain = measure_items(["can", "juice carton", "mug"], [str(clip)], {})
    assert set(plain) == {"can", "juice carton"}  # the mug is in no clip: nothing is made up for it
    c = plain["juice carton"]
    assert c["estimate"]["ok"] and c["depth"] == "stored" and c["frames"] == FRAMES and max(c["error_mm"]) > 15  # 20 % too large
    assert c["uncertainty"]["scale_off_median"] == 0.09 and c["uncertainty"]["scale_off_p90"] == 0.20
    assert all(s >= sp for s, sp in zip(c["uncertainty"]["dims_sigma_mm"], c["uncertainty"]["dims_spread_mm"]))
    known = measure_items(["juice carton"], [str(clip)], {"known_item": {"item": "red can", "dims_m": list(M.truth_dims_m(can()))}})
    k = known["juice carton"]
    assert k["estimate"]["anchor"] == "known_item" and "red can" in k["anchor_note"] and max(k["error_mm"]) < 10
    assert k["uncertainty"]["scale_off_median"] == 0.06


@pytest.mark.slow
def test_sim_build_measures_a_new_item_and_checks_a_known_one(tmp_path):
    pytest.importorskip("mujoco")
    from roplay.sim.tabletop import KINDS

    before = sorted(KINDS.keys())
    clip = write_clip(tmp_path / "c", {"red can": can(), "juice carton": carton()})
    job = create_job(job_spec(clip, ["can", "juice carton"]), root=tmp_path / "jobs")
    Runner(job, {"evidence": TakesEvidence, "sim_build": TwinSimBuild}).run()
    assert job.result("evidence").verdict == "pass", job.result("evidence").reason
    r = job.result("sim_build")
    assert r.verdict == "pass", r.reason
    a = r.outputs["item_assets"]
    # the carton had no twin kind: it is a new box of the measured size
    assert r.outputs["item_kinds"]["juice carton"] == "juice carton" and r.outputs["measured_kinds"]["juice carton"]["shape"] == "box"
    assert max(a["juice carton"]["body_error_mm"]) < SIZE_TOL_MM and "juice carton" in r.outputs["kinds"]
    # the can keeps its twin kind; the measured size sits next to the catalogue's
    assert a["can"]["twin_kind"] == "can" and a["can"]["catalogue_dims_mm"] == [122.0, 66.0, 66.0]
    assert max(abs(x) for x in a["can"]["delta_mm"]) < SIZE_TOL_MM and "body" not in a["can"]
    assert r.outputs["tables"] == "stationary" and r.outputs["tables_ok"] == 1  # (a kind of table that draws the task's kinds)
    scene = json.loads((job.stage_dir("sim_build") / "scene.json").read_text())
    built = [b for c in scene["checked"] for b in c["bodies"].values() if b["kind"] == "juice carton"]
    assert built and built[0]["shape"] == "box"
    assert sorted(built[0]["dims"], reverse=True) == pytest.approx(M.truth_dims_m(carton()), rel=0.12)  # such tables vary sizes by 8 %
    assert sorted(KINDS.keys()) == before  # the measured kind did not stay in the twin's registry
    with scene_kinds(scene) as added:
        assert added == ["juice carton"] and "juice carton" in KINDS.keys()
    assert sorted(KINDS.keys()) == before


@pytest.mark.slow
def test_sim_build_takes_a_mesh_file_for_a_new_item(tmp_path):
    """The shape step: a mesh somebody put in a folder for the item becomes its body, at the measured size."""
    pytest.importorskip("mujoco")
    pytest.importorskip("coacd")
    clip = write_clip(tmp_path / "c", {"juice carton": carton()})
    meshes = tmp_path / "meshes"
    meshes.mkdir()
    carton().export(meshes / "juice_carton.obj")
    (meshes / "juice_carton.json").write_text(json.dumps({"confidence": 0.9, "source": "test"}))
    shape = {"order": ["mesh_file", "primitive"], "mesh_file": {"dir": str(meshes)}}
    job = create_job(job_spec(clip, ["juice carton"], shape=shape), root=tmp_path / "jobs")
    Runner(job, {"evidence": TakesEvidence, "sim_build": TwinSimBuild}).run()
    r = job.result("sim_build")
    assert r.verdict == "pass", r.reason
    kind = r.outputs["measured_kinds"]["juice carton"]
    assert kind["shape"] == "mesh" and kind["provider"] == "mesh_file" and kind["confidence"] == 0.9
    body = r.outputs["item_assets"]["juice carton"]["body"]
    assert body["shape_tried"][0]["taken"] is True and max(r.outputs["item_assets"]["juice carton"]["body_error_mm"]) < SIZE_TOL_MM
    scene = json.loads((job.stage_dir("sim_build") / "scene.json").read_text())
    built = [b for c in scene["checked"] for b in c["bodies"].values() if b["kind"] == "juice carton"]
    assert built and built[0]["shape"] == "mesh"


def test_sim_build_names_the_need_when_the_clip_has_no_good_frames(tmp_path):
    clip = write_clip(tmp_path / "c", {"juice carton": carton()}, hand_on=("juice carton",))
    job = create_job(job_spec(clip, ["juice carton"]), root=tmp_path / "jobs")
    Runner(job, {"evidence": TakesEvidence, "sim_build": TwinSimBuild}).run()
    r = job.result("sim_build")
    assert r.verdict == "needs_human"
    assert r.outputs["need"] == [{"item": "juice carton", "need": "frames of the item at rest with no hand on it",
                                  "reason": f"not enough good frames: 0 of {FRAMES} (need 3)"}]
    assert "juice carton: need frames of the item at rest" in r.reason and r.outputs["no_twin_kind"] == ["juice carton"]
    rejected = r.outputs["item_assets"]["juice carton"]["estimate"]["frames_rejected"]
    assert len(rejected) == FRAMES and all("hand on the item" in v[0] for v in rejected.values())


def test_sim_build_without_clips_is_as_before(tmp_path):
    spec = TaskSpec(task_id="clear", request="x", items=["marker"], success_check="y", route="sim", route_reason="rigid",
                    stage_options={"evidence": {"clips": [], "specs": str(tmp_path / "none")}, "sim_build": {"seeds": 1}})
    job = create_job(spec, root=tmp_path / "jobs")
    r = TwinSimBuild().run(job)
    assert r.verdict == "fail" and "no twin item for: marker" in r.reason and "item_assets" not in r.outputs
