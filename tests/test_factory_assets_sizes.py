"""Size sources and their ranking in the item memory, the robot-look size, and the video -> clip-folder writer."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("trimesh")
pytest.importorskip("rtree")
cv2 = pytest.importorskip("cv2")

from roplay.factory.assets import metrics as M  # noqa: E402
from roplay.factory.assets import provider as PV  # noqa: E402
from roplay.factory.assets import robot_look as RL  # noqa: E402
from roplay.storage import item_memory as IM  # noqa: E402
from tests.test_factory_assets import K, can, render  # noqa: E402

CAN = (0.122, 0.066, 0.066)


# --- the ranking rule -------------------------------------------------------------------------------------------
def test_ranking_is_one_table_best_first():
    ranks = [v["rank"] for v in IM.SIZE_SOURCES.values()]
    assert sorted(ranks) == list(range(1, len(ranks) + 1))  # a strict order, no ties
    order = sorted(IM.SIZE_SOURCES, key=lambda k: IM.SIZE_SOURCES[k]["rank"])
    assert order == ["robot_depth", "catalogue", "video_anchored", "video", "default"]
    assert all(0 < v["rel_sigma"] < 1 and v["what"] for v in IM.SIZE_SOURCES.values())


@pytest.mark.parametrize("better,worse", [("robot_depth", "catalogue"), ("catalogue", "video_anchored"),
                                          ("video_anchored", "video"), ("video", "default")])
def test_a_better_source_wins_whenever_it_was_measured(better, worse):
    b, w = IM.size_entry(CAN, better, t="2026-12-01 10:00:00"), IM.size_entry((0.2, 0.1, 0.1), worse, t="2026-12-09 10:00:00")
    assert IM.size_of_record([b, w]) is b and IM.size_of_record([w, b]) is b  # rank, not order or recency


def test_same_source_latest_wins_and_unknown_sources_are_skipped():
    a, b = IM.size_entry(CAN, "video"), IM.size_entry((0.13, 0.07, 0.07), "video")
    assert IM.size_of_record([a, b]) is b
    assert IM.size_of_record([{"dims_m": [1, 1, 1], "source": "a rumour"}]) is None and IM.size_of_record([]) is None


def test_size_entry_carries_source_sigma_and_time():
    e = IM.size_entry((0.066, 0.122, 0.066), "video")
    assert e["dims_m"] == [0.122, 0.066, 0.066] and e["source"] == "video" and len(e["t"]) == 19
    assert e["sigma_m"] == pytest.approx([0.0244, 0.0132, 0.0132])  # the source's rel_sigma when none is given
    assert IM.size_entry(CAN, "robot_depth", sigma_m=(0.003, 0.002, 0.002))["sigma_m"] == [0.003, 0.002, 0.002]
    with pytest.raises(ValueError):
        IM.size_entry(CAN, "guess")
    with pytest.raises(ValueError):
        IM.size_entry((0.1, 0.1), "video")


def test_a_higher_ranked_measurement_replaces_the_record_and_keeps_the_delta():
    sizes, first = IM.with_size([], IM.size_entry((0.130, 0.070, 0.064), "video", t="2026-12-08 12:00:00"))
    assert "replaces" not in first  # nothing before it
    sizes, second = IM.with_size(sizes, IM.size_entry(CAN, "robot_depth"))
    assert second["replaces"] == {"source": "video", "dims_m": [0.13, 0.07, 0.064], "t": "2026-12-08 12:00:00"}
    assert second["delta_mm"] == [-8.0, -4.0, 2.0]
    sizes, third = IM.with_size(sizes, IM.size_entry((0.2, 0.1, 0.1), "video"))  # a worse source later: remembered, not used
    assert "replaces" not in third and IM.size_of_record(sizes)["source"] == "robot_depth" and len(sizes) == 3


def test_item_memory_remembers_sizes_and_older_readers_are_not_broken(tmp_path):
    mem = IM.ItemMemory(tmp_path / "memory.jsonl")
    iid = mem.identify(["the soup can"])
    line = mem.record_size(iid, (0.130, 0.070, 0.064), "video", names=["the soup can"], detail={"clip": "take_1"})
    assert line["kind"] == "size" and "replaces" not in line
    assert mem.get(iid).size()["source"] == "video" and mem.get(iid).summary()["size_source"] == "video"
    line2 = mem.record_size(iid, CAN, "robot_depth", sigma_m=(0.004, 0.003, 0.003))
    assert line2["replaces"]["source"] == "video" and line2["delta_mm"] == [-8.0, -4.0, 2.0]
    again = IM.ItemMemory(tmp_path / "memory.jsonl")  # a fresh read of the file gives the same record
    rec = again.get(iid)
    assert rec.size()["dims_m"] == [0.122, 0.066, 0.066] and rec.size()["source"] == "robot_depth" and len(rec.sizes) == 2
    assert rec.summary()["size_m"] == [0.122, 0.066, 0.066] and rec.mass() is None and rec.sig == {}  # the rest untouched
    assert again.match(["soup can"])[0] == iid  # still found by name
    with pytest.raises(ValueError):
        mem.record_size(iid, CAN, "hearsay")
    # a memory file from before sizes existed reads as it did; a size line of an unknown source is ignored
    old = IM.ItemMemory(lines=[{"item": "x_1", "names": ["red can"], "kind": "seen", "pose": [0, 0, 0]},
                               {"item": "x_1", "kind": "size", "dims_m": [1, 1, 1], "source": "from the future"}])
    assert old.get("x_1").sizes == [] and old.get("x_1").size() is None and old.get("x_1").summary()["size_m"] is None


# --- the robot's depth camera -----------------------------------------------------------------------------------
def _depth_look(seed=0, hand=True):
    pts, mask = render(can(), noise_m=0.001, seed=seed)
    depth = np.where(np.isfinite(pts[..., 2]), pts[..., 2], 0.0)
    return RL.look_observation(depth, K, mask, None, np.zeros_like(mask) if hand else None, f"look_{seed}")


def test_size_from_one_robot_look():
    out = RL.size_from_looks([_depth_look()])
    assert out["ok"] and out["source"] == "robot_depth" and out["looks_used"] == ["look_0"]
    assert max(M.dimension_errors_mm(out["dims_m"], M.truth_dims_m(can()))) < 5.5
    assert out["sigma_m"] == pytest.approx([RL.DEPTH_CAMERA_REL * d for d in out["dims_m"]])  # one look: no spread yet
    IM.size_entry(out["dims_m"], out["source"], out["sigma_m"])  # it is a valid size measurement as it stands


def test_size_from_several_looks_and_unusable_ones():
    out = RL.size_from_looks([_depth_look(i) for i in range(4)] + [_depth_look(9, hand=False)])
    assert out["ok"] and len(out["looks_used"]) == 4 and out["looks_rejected"] == {"look_9": ("no hand information",)}
    assert all(s >= RL.DEPTH_CAMERA_REL * d for s, d in zip(out["sigma_m"], out["dims_m"]))
    none = RL.size_from_looks([_depth_look(1, hand=False)])
    assert not none["ok"] and "dims_m" not in none and "not enough good frames: 0 of 1 (need 1)" in none["reason"]


# --- the video -> clip folder writer -----------------------------------------------------------------------------
class FakeSegmenter:
    """The eyes segmenter's interface, answering from masks the test knows (keyed by the frame's top-left pixel)."""

    def __init__(self, answers):
        self.answers = answers  # frame tag -> phrase -> [(mask, score)]

    def encode(self, rgb):
        return {"tag": int(rgb[0, 0, 0]), "shape": rgb.shape[:2]}

    def text(self, enc, phrase, threshold=0.3):
        from roplay.perception.eyes.segment import Mask, _tight_box

        hits = [(m, s) for m, s in self.answers.get(enc["tag"], {}).get(phrase, []) if s >= threshold]
        return [Mask(m, s, _tight_box(m), phrase) for m, s in sorted(hits, key=lambda h: -h[1])]


def _blob(x0, y0, w=20, h=30, shape=(120, 160)):
    m = np.zeros(shape, dtype=bool)
    m[y0:y0 + h, x0:x0 + w] = True
    return m


def test_write_clip_folder_from_frames(tmp_path):
    frames = []
    for i in range(3):
        rgb = np.full((120, 160, 3), 90, np.uint8)
        rgb[0, 0, 0] = i  # the fake segmenter's frame tag
        frames.append((f"f{i}", rgb))
    left, right = _blob(20, 40), _blob(110, 40)
    seg = FakeSegmenter({
        0: {"red can": [(left, 0.9)], "hand": []},
        1: {"red can": [(right, 0.95), (_blob(24, 42), 0.6)], "hand": [(_blob(60, 10), 0.8)]},  # two cans: keep the one tracked
        2: {"red can": [(_blob(30, 44), 0.2)], "white cup": [(_blob(70, 60), 0.7)]},  # the can only below the threshold
    })
    meta = PV.write_clip_folder(frames, ["Red Can", "white cup"], seg, tmp_path / "clip", source="video:test.mp4", K=(100, 100, 80, 60))
    assert meta["frames"] == ["f0", "f1", "f2"] and meta["items"] == {"red can": "red_can", "white cup": "white_cup"}
    assert meta["mask_notes"] == {"red can": {"frames_found": 2, "frames_with_several": 1},
                                  "white cup": {"frames_found": 1, "frames_with_several": 0}}
    src = PV.ClipFolder(tmp_path / "clip")
    f0, f1, f2 = src.frames()
    assert f0.K == (100, 100, 80, 60) and f0.rgb().shape == (120, 160, 3)
    m1 = src.masks(f1, "red can")
    assert m1[0][42:72, 24:44].all() and not m1[0][:, 100:].any()  # the instance near the one of the frame before, not the best-scored
    assert m1[2].any() and not src.masks(f0, "can")[2].any()  # a hand in frame 1; frame 0's hand.png exists and is empty
    assert src.masks(f2, "red can") is None and src.masks(f2, "cup")[0].any()
    assert src.matches("can") == ["red can"] and src.key("mug") is None


def test_reexport_replaces_masks_and_intrinsics_for_rewritten_frames(tmp_path):
    rgb = np.zeros((120, 160, 3), dtype=np.uint8)
    frames = [(f"f{i}", rgb) for i in range(3)]
    old = FakeSegmenter({0: {"red can": [(_blob(20, 40), 0.9)], "white cup": [(_blob(60, 40), 0.9)]}})
    PV.write_clip_folder(frames, ["red can", "white cup"], old, tmp_path, source="first", K=(100, 100, 80, 60))
    frame_dir = tmp_path / "f0"
    meta_path = frame_dir / "frame.json"
    meta_path.write_text(json.dumps({"K": [100, 100, 80, 60], "source": "test frame"}))
    np.save(frame_dir / "points.npy", np.zeros((1, 1, 3)))
    np.save(frame_dir / "depth_render.npy", np.ones((1, 1)))
    (frame_dir / "notes.txt").write_text("keep")
    unrelated_mask = _blob(10, 10)
    assert cv2.imwrite(str(frame_dir / "mask_other.png"), unrelated_mask.astype(np.uint8) * 255)

    new = FakeSegmenter({0: {"blue cup": [(_blob(110, 40), 0.9)]}})
    meta = PV.write_clip_folder(frames[:2], ["red can", "blue cup"], new, tmp_path, source="retry")
    assert meta["mask_notes"]["red can"]["frames_found"] == 0
    clip = PV.ClipFolder(tmp_path)
    f0, f1 = clip.frames()
    assert f0.K is None and f1.K is None
    assert clip.masks(f0, "red can") is None
    assert np.array_equal(clip.masks(f0, "blue cup")[1], unrelated_mask)
    assert json.loads(meta_path.read_text()) == {"source": "test frame"}
    assert not (f1.folder / "frame.json").exists()
    assert (np.load(frame_dir / "points.npy") == 0).all()
    assert (np.load(frame_dir / "depth_render.npy") == 1).all()
    assert (frame_dir / "notes.txt").read_text() == "keep"
    assert (tmp_path / "f2" / "mask_red_can.png").is_file()


def test_big_frames_are_scaled_down_with_their_intrinsics(tmp_path):
    rgb = np.zeros((2048, 1536, 3), np.uint8)
    seg = FakeSegmenter({0: {"can": [(_blob(100, 100, 300, 500, shape=(1024, 768)), 0.9)]}})
    PV.write_clip_folder([("f0", rgb)], ["can"], seg, tmp_path / "c", source="x", K=(1400.0, 1400.0, 768.0, 1024.0))
    fr = PV.ClipFolder(tmp_path / "c").frames()[0]
    assert fr.rgb().shape == (1024, 768, 3) and fr.K == pytest.approx((700.0, 700.0, 384.0, 512.0))


def test_video_frames_and_spec_items(tmp_path):
    import sys
    from pathlib import Path

    path = tmp_path / "take.mp4"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    if not vw.isOpened():
        pytest.skip("no mp4 writer in this OpenCV build")
    for i in range(30):
        vw.write(np.full((48, 64, 3), i * 8, np.uint8))
    vw.release()
    got = list(PV.video_frames(path, 4))
    assert len(got) == 4 and got[0][0] == "f00000" and got[-1][0] == "f00029" and got[0][1].shape == (48, 64, 3)
    assert [fid for fid, _ in PV.video_frames(path, 3, start_s=1.0, end_s=2.0)] == ["f00010", "f00015", "f00020"]
    with pytest.raises(FileNotFoundError):
        list(PV.video_frames(tmp_path / "none.mp4", 2))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "factory"))
    from asset_clip_from_video import spec_items

    spec = tmp_path / "take.json"
    spec.write_text(json.dumps({"take": {"steps": [{"action": "pick", "item": "Red  can"}, {"action": "place", "item": "red can"},
                                                   {"action": "pick", "item": "white cup"}]}}))
    assert spec_items(str(spec)) == ["red can", "white cup"]
