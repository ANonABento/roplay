"""roplay_episodes/1 -> LeRobot v2.1 for RLDX-1.1, the fast part (no twin): the converter and the checker on tiny
synthetic datasets written with the real EpisodeWriter, the recorder's image-size / rate options, and the G2
modality config template. The twin run is tests/test_factory_lerobot21_twin.py."""

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from roplay.factory.episodes import lerobot21 as L
from roplay.factory.episodes.adapter import G2_NAMES
from roplay.factory.episodes.dataset import EpisodeWriter
from roplay.factory.episodes.recorder import (COLOR_CAMS, DEPTH_CAMS, EpisodeRecorder, camera_sizes, fit_image,
                                              fit_scale, parse_image_size)
from roplay.factory.episodes.teacher import task_words

REPO = Path(__file__).resolve().parents[1]
try:
    import pyarrow  # noqa: F401

    HAVE_PA = True
except ImportError:
    HAVE_PA = False
PARQUET = "require" if HAVE_PA else "stage"


def _episode(T, rng, hw=None, depth=True, fps=10.0):
    color, dcams = camera_sizes(hw)
    cmd = rng.uniform(-1, 1, (T, 21)).astype(np.float32)
    cmd[:, 14:16] = rng.uniform(0, 1, (T, 2))
    a = {"timestamp": (np.arange(T) / fps).astype(np.float32), "frame_index": np.arange(T),
         "observation.state": rng.uniform(-1, 1, (T, 21)).astype(np.float32), "observation.commanded": cmd,
         "action": np.concatenate([cmd[1:], cmd[-1:]]), "observation.head_joints": np.zeros((T, 3), np.float32),
         "observation.gripper_effort": np.zeros((T, 2), np.float32),
         "privileged.item_pose": np.zeros((T, 7), np.float32), "stage_index": np.zeros(T, np.int16),
         "stage_names": [""]}
    a["observation.state"][:, 16:21] = 0.0  # waist still (as torso-off data): q01 == q99 there
    for k, (_, (h, w)) in color.items():
        img = np.full((T, h, w, 3), 90, np.uint8)
        for t in range(T):  # a moving bar, so frames differ
            img[t, :, (7 * t) % w:(7 * t) % w + 20, 1] = 230
        a[k] = img
    if depth:
        for k, (_, (h, w)) in dcams.items():
            a[k] = rng.integers(0, 3000, (T, h, w)).astype(np.uint16)
    return a


# (seed, item, teacher ok, state ok, length)
EPISODES = [(0, "cube_0", True, True, 14), (0, "can_0", False, False, 6), (1, "cube_0", True, False, 11),
            (2, "bottle_0", False, True, 9), (3, "cube_0", True, True, 12)]


def make_source(root, hw=(192, 320), fps=10.0, episodes=EPISODES, depth=True):
    rng = np.random.default_rng(0)
    w = EpisodeWriter(root, fps=fps, config={"synthetic": True, "image_size": hw})
    for seed, item, ok, sok, T in episodes:
        kind = item.rsplit("_", 1)[0]
        w.add(_episode(T, rng, hw, depth, fps),
              {"task": task_words(kind), "item": item, "kind": kind, "seed": seed, "ok": ok,
               "label": "ok" if ok else "missed (shut empty)",
               "judge": {"ok": sok, "why": "in the bin, nothing else moved" if sok else "not in the bin"}})
    return Path(root)


@pytest.fixture(scope="module")
def src(tmp_path_factory):
    return make_source(tmp_path_factory.mktemp("src") / "ds")


@pytest.fixture(scope="module")
def conv(src, tmp_path_factory):
    out = tmp_path_factory.mktemp("out") / "g2"
    rep = L.convert(src, out, parquet=PARQUET)
    return rep, out


def _cols(out, i):
    p = out / "data" / "chunk-000" / f"episode_{i:06d}.parquet"
    if HAVE_PA:
        return L.read_parquet(p)
    with np.load(p.with_suffix(".npz")) as z:
        return {k: z[k] for k in z.files}


# --- the recorder's options ---------------------------------------------------------------------------------------
def test_camera_sizes_and_fit():
    c, d = camera_sizes(None)
    assert c == COLOR_CAMS and d == DEPTH_CAMS  # the default is unchanged
    c, d = camera_sizes((192, 320))
    assert {hw for _, hw in c.values()} == {(192, 320)} and d["observation.images.head_depth"][1] == (192, 320)
    assert c["observation.images.wrist_left"][0] == "left_wrist_color"
    c, _ = camera_sizes({"observation.images.head": (192, 320)})
    assert c["observation.images.wrist_left"][1] == (264, 320)
    with pytest.raises(ValueError):
        camera_sizes({"observation.images.nose": (1, 1)})
    assert parse_image_size("192x320") == (192, 320) and parse_image_size(None) is None
    # same aspect: squash == crop; another aspect: squash keeps the whole view, crop cuts the centre
    assert fit_scale((1280, 1056), (264, 320), "squash") == fit_scale((1280, 1056), (264, 320), "crop")
    sx, sy, ox, oy = fit_scale((1280, 1056), (192, 320), "squash")
    assert (sx, sy, ox, oy) == (0.25, 192 / 1056, 0.0, 0.0)
    sx, sy, ox, oy = fit_scale((1280, 1056), (192, 320), "crop")
    assert sx == sy == 0.25 and ox == 0 and oy == 36.0
    img = np.zeros((264, 320, 3), np.uint8)
    img[:10] = 255  # a white band along the top edge
    assert fit_image(img, (192, 320), "squash").shape == (192, 320, 3)
    assert fit_image(img, (192, 320), "squash")[:5].mean() > 200  # still there
    assert fit_image(img, (192, 320), "crop")[:5].mean() == 0  # cut off
    with pytest.raises(ValueError):
        EpisodeRecorder(image_fit="stretch")


def test_rate_sampling_steps():
    """30 Hz on the 500 Hz physics: sample k at the step nearest k / 30 (16 or 17 steps apart, <= 1 ms off);
    10 Hz: every 50th step exactly."""
    r = EpisodeRecorder(fps=30)
    r.steps_per_frame = 1.0 / (30 * 0.002)
    steps = [r.frame_step(k) for k in range(31)]
    assert steps[:4] == [0, 17, 33, 50] and steps[30] == 500
    assert set(np.diff(steps)) == {16, 17}
    assert max(abs(s * 0.002 - k / 30) for k, s in enumerate(steps)) <= 0.001 + 1e-12
    r10 = EpisodeRecorder(fps=10)
    r10.steps_per_frame = 1.0 / (10 * 0.002)
    assert [r10.frame_step(k) for k in range(1000)] == [50 * k for k in range(1000)]
    # every 3rd 30 Hz sample is a 10 Hz sample's step: the same physics state
    assert all(r.frame_step(3 * k) == r10.frame_step(k) for k in range(1000))


def test_writer_records_image_shapes(tmp_path):
    ds = make_source(tmp_path / "ds", episodes=EPISODES[:1])
    info = json.loads((ds / "meta" / "info.json").read_text())
    assert info["features"]["observation.images.wrist_left"]["shape"] == [192, 320, 3]
    assert info["features"]["observation.images.head_depth"]["shape"] == [192, 320]
    w = EpisodeWriter(ds, fps=10, config={"synthetic": True, "image_size": [192, 320]})
    with pytest.raises(ValueError, match=r"observation.images.head: \[200, 320, 3\]"):
        w.add(_episode(5, np.random.default_rng(1), None), {"task": "t", "item": "x", "seed": 9})


# --- the converter -------------------------------------------------------------------------------------------------
def test_convert_layout_and_check(conv, src):
    rep, out = conv
    assert rep["kept"] == 3 and rep["dropped"] == {"teacher failed (missed (shut empty))": 2}, rep
    t = rep["train"]
    assert t["episodes"] == 3 and t["frames"] == 14 + 11 + 12
    assert t["videos_copied"] == 9 and t["videos_encoded"] == 0  # already 192x320 H.264: copied
    assert t["rldx_fits"] and rep["heldout"] is None
    c = L.check_dataset(out)
    assert c["ok"], c["errors"]
    assert c["checked"]["parquet_read"] == HAVE_PA and c["checked"]["videos_decoded"]
    assert any("waist_0" in w for w in c["warnings"])  # the constant waist is flagged
    info = json.loads((out / "meta" / "info.json").read_text())
    assert info["codebase_version"] == "v2.1" and info["fps"] == 10 and info["total_videos"] == 9
    assert info["features"]["observation.state"]["names"] == list(G2_NAMES)
    assert info["features"]["action"]["names"] == list(G2_NAMES)
    assert info["features"]["observation.images.head"]["shape"] == [192, 320, 3]
    assert "observation.images.head_depth" not in info["features"]  # depth dropped
    assert info["data_path"] == "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    mod = json.loads((out / "meta" / "modality.json").read_text())
    assert mod["state"] == mod["action"] == {"left_arm": {"start": 0, "end": 7}, "right_arm": {"start": 7, "end": 14},
                                             "grippers": {"start": 14, "end": 16}, "waist": {"start": 16, "end": 21}}
    assert mod["video"]["wrist_left"] == {"original_key": "observation.images.wrist_left"}
    assert mod["annotation"] == {"human.task_description": {"original_key": "task_index"}}
    tasks = L.read_jsonl(out / "meta" / "tasks.jsonl")
    assert [t["task"] for t in tasks] == [task_words("cube")]  # only the kept episodes' tasks, re-indexed
    stats = json.loads((out / "meta" / "stats.json").read_text())
    for k in ("observation.state", "action"):
        assert set(stats[k]) >= {"mean", "std", "min", "max", "q01", "q99", "count"} and len(stats[k]["q01"]) == 21
    assert np.asarray(stats["observation.images.head"]["mean"]).shape == (3, 1, 1)
    epst = L.read_jsonl(out / "meta" / "episodes_stats.jsonl")
    assert len(epst) == 3 and epst[1]["stats"]["action"]["count"] == [11]


def test_convert_values(conv, src):
    """The columns are the source's arrays: state / action as recorded, nominal timestamps, a running index;
    stats.json's q01 / q99 / mean are those of the kept frames."""
    rep, out = conv
    from roplay.factory.episodes.dataset import EpisodeDataset

    s = EpisodeDataset(src)
    index0 = 0
    allA = []
    for new_i, old_i in enumerate([0, 2, 4]):
        ep, c = s.load(old_i, images=False), _cols(out, new_i)
        assert np.array_equal(c["observation.state"], ep["observation.state"])
        assert np.array_equal(c["action"], ep["action"])
        T = len(ep["action"])
        assert np.allclose(c["timestamp"], np.arange(T) / 10) and c["timestamp"].dtype == np.float32
        assert np.array_equal(c["index"], index0 + np.arange(T)) and set(c["episode_index"]) == {new_i}
        assert set(c["task_index"]) == {0}
        index0 += T
        allA.append(ep["action"])
    A = np.concatenate(allA).astype(np.float64)
    stats = json.loads((out / "meta" / "stats.json").read_text())
    assert np.allclose(stats["action"]["q01"], np.quantile(A, 0.01, axis=0))
    assert np.allclose(stats["action"]["q99"], np.quantile(A, 0.99, axis=0))
    assert np.allclose(stats["action"]["mean"], A.mean(0))
    src_meta = json.loads((out / "meta" / "roplay_source.json").read_text())
    assert [e["source_index"] for e in src_meta["episodes_from"]] == [0, 2, 4]


def test_success_labels_and_failed(src, tmp_path):
    for label, kept in (("teacher", [0, 2, 4]), ("state", [0, 3, 4]), ("both", [0, 4])):
        rep = L.convert(src, tmp_path / label, success=label, parquet=PARQUET, image_size=None)
        got = [e["source_index"] for e in json.loads((tmp_path / label / "meta" / "roplay_source.json").read_text())
               ["episodes_from"]]
        assert got == kept, (label, got)
        assert rep["kept"] == len(kept)
    rep = L.convert(src, tmp_path / "all", include_failed=True, parquet=PARQUET)
    assert rep["kept"] == 5 and not rep["dropped"]
    assert L.success_of({"ok": True}, "state") == (False, "no state check recorded (judge)")


def test_heldout_split_by_seed(src, tmp_path):
    rep = L.convert(src, tmp_path / "g2", holdout_seeds=L.parse_seeds("3"), parquet=PARQUET)
    tr = json.loads((tmp_path / "g2" / "meta" / "roplay_source.json").read_text())
    ho = json.loads((tmp_path / "g2_heldout" / "meta" / "roplay_source.json").read_text())
    assert {e["seed"] for e in tr["episodes_from"]} == {0, 1} and {e["seed"] for e in ho["episodes_from"]} == {3}
    assert ho["split"] == "heldout" and rep["heldout"]["episodes"] == 1
    assert L.check_dataset(tmp_path / "g2_heldout")["ok"]
    # a fraction of the seeds, drawn reproducibly; never a seed on both sides
    a = L.split_by_seed([{"seed": s} for s in range(20) for _ in range(2)], holdout_frac=0.2, split_seed=7)
    b = L.split_by_seed([{"seed": s} for s in range(20) for _ in range(2)], holdout_frac=0.2, split_seed=7)
    assert a == b and len(a[2]) == 4 and len(a[1]) == 8 and not set(a[0]) & set(a[1])
    assert L.parse_seeds("1000-1002,5") == {5, 1000, 1001, 1002}
    with pytest.raises(FileExistsError):
        L.convert(src, tmp_path / "g2", parquet=PARQUET)


def test_reencode_from_default_sizes(tmp_path):
    """A dataset recorded at the default sizes (head 200x320, wrists 264x320) is fitted to 192x320 and re-encoded
    (frame count kept, the image close to a squash of the source); 'source' keeps the sizes and copies."""
    ds = make_source(tmp_path / "ds", hw=None, episodes=EPISODES[:1])
    rep = L.convert(ds, tmp_path / "g2", parquet=PARQUET)
    assert rep["train"]["videos_encoded"] == 3 and rep["train"]["videos_copied"] == 0
    c = L.check_dataset(tmp_path / "g2")
    assert c["ok"], c["errors"]
    v = L.read_video(tmp_path / "g2" / "videos" / "chunk-000" / "observation.images.wrist_left" / "episode_000000.mp4")
    s = L.read_video(ds / "videos" / "observation.images.wrist_left" / "episode_000000.mp4")
    assert v.shape == (14, 192, 320, 3) and s.shape == (14, 264, 320, 3)
    assert np.abs(v.astype(int) - np.stack([fit_image(f, (192, 320)) for f in s])).mean() < 3
    rep = L.convert(ds, tmp_path / "keep", image_size=None, parquet=PARQUET)
    assert rep["train"]["videos_copied"] == 3 and not rep["train"]["rldx_fits"]
    c = L.check_dataset(tmp_path / "keep")
    assert c["ok"] and any("264x320" in w for w in c["warnings"])


def test_checker_finds_errors(conv, tmp_path):
    _, good = conv
    bad = tmp_path / "bad"
    shutil.copytree(good, bad)
    m = bad / "meta"
    mod = json.loads((m / "modality.json").read_text())
    mod["state"]["waist"]["start"] = 15  # overlaps the grippers
    mod["action"].pop("waist")  # 0..16 only
    (m / "modality.json").write_text(json.dumps(mod))
    info = json.loads((m / "info.json").read_text())
    info["total_frames"] += 1
    (m / "info.json").write_text(json.dumps(info))
    vp = bad / "videos" / "chunk-000" / "observation.images.head" / "episode_000001.mp4"
    L.encode_video(L.read_video(vp)[:-2], vp, 10)  # 2 frames short
    c = L.check_dataset(bad)
    errs = "\n".join(c["errors"])
    assert not c["ok"]
    assert "modality.json state: overlap at 15" in errs
    assert "modality.json action: covers 0..16" in errs
    assert "total_frames" in errs
    assert "episode_000001.mp4: 9 frames, episode length 11" in errs, errs
    (bad / "meta" / "stats.json").unlink()
    assert "missing meta/stats.json" in L.check_dataset(bad)["errors"]


@pytest.mark.skipif(HAVE_PA, reason="pyarrow is installed here")
def test_parquet_needs_pyarrow(src, tmp_path):
    """Without pyarrow: a clear error by default, 'stage' writes npz tables + a marker, finish_parquet says what to do."""
    with pytest.raises(L.ParquetUnavailable, match="--parquet stage"):
        L.convert(src, tmp_path / "g2")
    assert not (tmp_path / "g2").exists()
    L.convert(src, tmp_path / "g2", parquet="stage")
    assert (tmp_path / "g2" / L.STAGED_MARKER).is_file()
    assert sorted(p.name for p in (tmp_path / "g2" / "data" / "chunk-000").iterdir()) == [
        "episode_000000.npz", "episode_000001.npz", "episode_000002.npz"]
    c = L.check_dataset(tmp_path / "g2")
    assert c["ok"] and c["checked"]["staged_npz"] == 3 and any("staged" in w for w in c["warnings"])
    with pytest.raises(L.ParquetUnavailable, match="pyarrow"):
        L.finish_parquet(tmp_path / "g2")


@pytest.mark.skipif(not HAVE_PA, reason="pyarrow is not installed here")
def test_finish_parquet_round_trip(src, tmp_path):
    L.convert(src, tmp_path / "g2", parquet="stage")
    staged = {i: dict(np.load(tmp_path / "g2" / "data" / "chunk-000" / f"episode_{i:06d}.npz")) for i in range(3)}
    assert L.finish_parquet(tmp_path / "g2") == {"written": 3}
    for i, cols in staged.items():
        back = L.read_parquet(tmp_path / "g2" / "data" / "chunk-000" / f"episode_{i:06d}.parquet")
        for k, v in cols.items():
            assert np.array_equal(back[k], v) and back[k].dtype == v.dtype, k
    c = L.check_dataset(tmp_path / "g2")
    assert c["ok"] and c["checked"]["parquet_read"]


def test_scripts(src, tmp_path, capsys):
    def load(name):
        spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / "factory" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    conv, check = load("episodes_to_lerobot21"), load("check_lerobot21")
    rc = conv.main(["--src", str(src), "--out", str(tmp_path / "g2"), "--parquet", PARQUET,
                    "--holdout-seeds", "3", "--success", "both"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert (tmp_path / "g2_heldout" / "meta" / "info.json").is_file()
    assert check.main([str(tmp_path / "g2"), str(tmp_path / "g2_heldout")]) == 0
    assert "OK" in capsys.readouterr().out
    if not HAVE_PA:
        assert conv.main(["--src", str(src), "--out", str(tmp_path / "x")]) == 2
        assert conv.main(["--finish-parquet", str(tmp_path / "g2")]) == 2
    (tmp_path / "g2" / "meta" / "modality.json").write_text("{}")
    assert check.main([str(tmp_path / "g2")]) == 1


# --- the RLDX config template -------------------------------------------------------------------------------------
def test_g2_config_matches_modality(conv):
    _, out = conv
    with pytest.warns(UserWarning, match="NOT registered"):
        spec = importlib.util.spec_from_file_location("g2_config_t", REPO / "roplay/factory/rldx/g2_config.py")
        cfg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cfg)
    assert cfg.REGISTERED is False  # no RLDX on this Mac
    mod = json.loads((out / "meta" / "modality.json").read_text())
    assert cfg.STATE_KEYS == list(mod["state"]) and cfg.ACTION_KEYS == list(mod["action"])
    assert cfg.VIDEO_KEYS == list(mod["video"])
    assert cfg.LANGUAGE_KEYS == ["annotation." + k for k in mod["annotation"]]
    assert cfg.EMBODIMENT_TAG == "GENERAL_EMBODIMENT"
    m = cfg.G2_MODALITY
    assert m["action"]["delta_indices"] == list(range(16)) and m["video"]["delta_indices"] == [0]
    reps = dict(zip(m["action"]["modality_keys"], m["action"]["action_configs"], strict=True))
    assert {k: c["rep"] for k, c in reps.items()} == {"left_arm": "RELATIVE", "right_arm": "RELATIVE",
                                                      "grippers": "ABSOLUTE", "waist": "RELATIVE"}
    assert {c["type"] for c in reps.values()} == {"NON_EEF"}
    assert len(m["action"]["action_configs"]) == len(m["action"]["modality_keys"])
    # the groups tile the adapter's 21-d vector in order
    spans = [(v["start"], v["end"]) for v in mod["state"].values()]
    assert spans[0][0] == 0 and spans[-1][1] == len(G2_NAMES) and all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
