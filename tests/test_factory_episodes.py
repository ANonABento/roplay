"""Episode logging, the fast part (no twin): the G2 action adapter both ways, the dataset writer/reader, the
receipt of an episode. The twin runs are in tests/test_factory_episodes_twin.py."""

import json

import numpy as np
import pytest

from roplay.embodiment.profile import load_profile
from roplay.factory.episodes.adapter import DIM, G2_NAMES, G2Adapter
from roplay.factory.episodes.dataset import FEATURES, EpisodeDataset, EpisodeWriter
from roplay.factory.episodes.recorder import COLOR_CAMS, DEPTH_CAMS
from roplay.factory.episodes.teacher import episode_receipt, summarise, task_words


@pytest.fixture(scope="module")
def ad():
    return G2Adapter(load_profile("agibot_g2_omnipicker"))


def test_layout_matches_agibot_world(ad):
    assert DIM == 21 and len(G2_NAMES) == 21
    assert G2_NAMES[:7] == tuple(f"left_arm_j{i}" for i in range(1, 8)) and G2_NAMES[14:16] == ("left_gripper", "right_gripper")
    assert ad.joints[:7] == [f"idx2{i}_arm_l_joint{i}" for i in range(1, 8)]
    assert ad.joints[7:14] == [f"idx6{i}_arm_r_joint{i}" for i in range(1, 8)]
    assert ad.joints[14:] == [f"idx0{i}_body_joint{i}" for i in range(1, 6)]


def test_gripper_mapping(ad):
    s = ad.grippers["right_tool"]
    assert ad.grip_unit("right_tool", s.open_command) == 0.0  # -0.785 open -> 0
    assert ad.grip_unit("right_tool", s.closed_command) == 1.0  # 0.0 closed -> 1
    assert ad.grip_command("right_tool", 0.0) == pytest.approx(-0.785)
    assert ad.grip_command("right_tool", 1.0) == pytest.approx(0.0)
    assert ad.grip_command("right_tool", 1.7) == pytest.approx(0.0)  # clipped into the range
    assert ad.grip_unit("left_tool", -0.3925) == pytest.approx(0.5)


def test_adapter_round_trip(ad):
    rng = np.random.default_rng(0)
    for _ in range(20):
        joints = {n: float(rng.uniform(-2, 2)) for n in ad.joints}
        grips = {g: float(rng.uniform(-0.785, 0.0)) for g in ("left_tool", "right_tool")}
        v = ad.to_vector(joints, grips)
        assert v.shape == (21,) and v.dtype == np.float32
        j2, ee = ad.from_vector(v)
        assert set(j2) == set(joints)
        assert max(abs(j2[n] - joints[n]) for n in joints) < 1e-6  # float32
        assert max(abs(ee[g][0] - grips[g]) for g in grips) < 1e-6
        assert np.allclose(ad.to_vector(j2, {g: c[0] for g, c in ee.items()}), v, atol=1e-6)


def test_chunk_round_trip(ad):
    """(K, 21) model output -> ActionChunk (what run_policy streams) -> (K, 21)."""
    rng = np.random.default_rng(1)
    K = 8
    q = rng.uniform(-1, 1, (K, 21)).astype(np.float32)
    q[:, 14:16] = np.repeat([[0.0, 0.0]], K, 0)
    q[5:, 15] = 1.0  # the right gripper closes at step 5
    ch = ad.to_chunk(q, last_grip={"left_tool": 0.0, "right_tool": 0.0}, done=False)
    assert list(ch.joints) == ad.joints and ch.q.shape == (K, 19)
    assert all(c is None for c in ch.ee["left_tool"])  # never changes: never sent
    assert [k for k, c in enumerate(ch.ee["right_tool"]) if c is not None] == [5]
    assert ch.ee["right_tool"][5] == [pytest.approx(0.0)]
    back = ad.from_chunk(ch, grip_now={"left_tool": -0.785, "right_tool": -0.785},
                         joints_now={n: 0.0 for n in ad.joints})
    assert np.allclose(back, q, atol=1e-6)


def _fake_episode(T=12, cams=True):
    rng = np.random.default_rng(2)
    cmd = rng.uniform(-1, 1, (T, 21)).astype(np.float32)
    a = {"timestamp": np.arange(T, dtype=np.float32) / 10, "frame_index": np.arange(T),
         "observation.state": rng.uniform(-1, 1, (T, 21)).astype(np.float32), "observation.commanded": cmd,
         "action": np.concatenate([cmd[1:], cmd[-1:]]), "observation.head_joints": np.zeros((T, 3), np.float32),
         "observation.gripper_effort": np.zeros((T, 2), np.float32),
         "privileged.item_pose": np.zeros((T, 7), np.float32), "stage_index": np.zeros(T, np.int16),
         "stage_names": ["", "pick:reach:can_0"]}
    if cams:
        for k, (_, (h, w)) in COLOR_CAMS.items():
            a[k] = np.full((T, h, w, 3), 128, np.uint8)
            a[k][:, :, : w // 2, 0] = 220  # something to see after the lossy video
        for k, (_, (h, w)) in DEPTH_CAMS.items():
            a[k] = rng.integers(0, 3000, (T, h, w)).astype(np.uint16)
    return a


def test_writer_reader_round_trip(tmp_path):
    w = EpisodeWriter(tmp_path / "ds", fps=10, config={"x": 1})
    a = _fake_episode()
    line = w.add(a, {"task": task_words("can"), "item": "can_0", "seed": 3, "ok": True, "label": "ok"})
    assert line["length"] == 12 and line["bytes"] > 0 and line["video_codec"] in ("avc1", "mp4v")
    w.add(_fake_episode(cams=False), {"task": task_words("cube"), "item": "cube_0", "seed": 4, "ok": False,
                                      "label": "missed (shut empty)"})
    ds = EpisodeDataset(tmp_path / "ds")
    assert len(ds) == 2 and ds.fps == 10 and ds.info["total_frames"] == 24
    assert ds.tasks == ["Pick up the can and put it into the bin.", "Pick up the cube and put it into the bin."]
    ep = ds.load(0)
    for k in ("observation.state", "action", "observation.commanded", "timestamp", "stage_index"):
        assert np.array_equal(ep[k], a[k]), k
    for k in COLOR_CAMS:
        assert ep[k].shape == a[k].shape and ep[k].dtype == np.uint8
        assert np.abs(ep[k].astype(int) - a[k]).mean() < 4  # lossy H.264, close
    for k in DEPTH_CAMS:
        assert np.array_equal(ep[k], a[k])  # depth is lossless (npz)
    assert ep["stage_names"] == ["", "pick:reach:can_0"] and ep["task"].startswith("Pick up the can")
    assert not ds.episodes[1]["ok"] and ds.episodes[1]["label"] == "missed (shut empty)"
    # every per-frame key in the info's features, with its shape
    for k, f in ds.info["features"].items():
        if k in ep and f["dtype"] != "video":
            assert list(ep[k].shape[1:]) == (f["shape"] if f["shape"] != [1] else []), k
    # a resumed writer keeps the episodes; another config is refused
    assert len(EpisodeWriter(tmp_path / "ds", fps=10, config={"x": 1}).episodes) == 2
    with pytest.raises(ValueError):
        EpisodeWriter(tmp_path / "ds", fps=10, config={"x": 2})
    assert len(EpisodeWriter(tmp_path / "ds", fps=10, config={"x": 2}, fresh=True).episodes) == 0


def test_writer_refuses_misaligned(tmp_path):
    a = _fake_episode(cams=False)
    a["action"] = a["action"][:-1]
    with pytest.raises(ValueError, match="action"):
        EpisodeWriter(tmp_path / "ds", fps=10).add(a, {"task": "t", "item": "x", "seed": 0})


def test_features_cover_the_shared_abw_keys():
    for k in ("observation.state", "action", "observation.images.head", "observation.images.wrist_left",
              "observation.images.wrist_right"):
        assert k in FEATURES
    assert FEATURES["observation.images.head"]["shape"] == [200, 320, 3]  # abw_to_lerobot.py CAMS
    assert FEATURES["observation.images.wrist_left"]["shape"] == [264, 320, 3]


def test_episode_receipt_labels():
    ok = episode_receipt({"ok": True, "why": "done", "pick": {"status": "done"}, "drop": {"status": "done"}}, "can_0")
    assert ok.status == "done" and ok.data["label"] == "ok"
    miss = episode_receipt({"ok": False, "why": "pick failed: shut empty",
                            "pick": {"status": "failed", "stage": "close", "say": "x"}}, "can_0")
    assert miss.status == "failed" and miss.stage == "pick:close" and miss.data["label"] == "missed (shut empty)"
    drop = episode_receipt({"ok": False, "why": "drop failed: Can't reach the bin", "pick": {"status": "done"},
                            "drop": {"status": "failed", "stage": "plan"}}, "cube_0")
    assert drop.stage == "drop:plan" and drop.data["label"] == "drop failed"
    gate = episode_receipt({"ok": False, "why": "touched", "hits": ["arm_r|bin_wall"], "pick": {"status": "done"},
                            "drop": {"status": "done"}}, "can_0")
    assert gate.stage == "gate"
    crash = episode_receipt({"ok": False, "why": "crash: ValueError: x"}, "can_0")
    assert crash.status == "failed" and crash.data["label"].startswith("crash")
    s = summarise([{"ok": True, "length": 5, "bytes": 10, "wall_s": 2}, {"ok": False, "label": "drop failed",
                                                                         "length": 3, "bytes": 6, "wall_s": 4}])
    assert s["success_rate"] == 0.5 and s["failures"] == {"drop failed": 1} and s["frames"] == 8
    json.dumps(s)


def test_teacher_stage_gate(tmp_path, monkeypatch):
    """The PlannerTeacher's gate (no twin: the episodes are faked): below min_success the stage fails, with the
    failures counted by label in the reason; at or above it passes. The dataset lands in the teacher folder."""
    from roplay.factory import Runner, TaskSpec, create_job
    from roplay.factory.episodes import teacher as T

    def fake(root, episodes, fresh, **kw):
        w = EpisodeWriter(root, fps=10, config={"fake": True}, fresh=fresh)
        for k in range(episodes):
            ok = k == 0
            w.add(_fake_episode(T=5, cams=False), {"task": task_words("can"), "item": f"can_{k}", "seed": 0, "ok": ok,
                                                   "label": "ok" if ok else "missed (shut empty)", "wall_s": 1.0})
        return summarise(w.episodes)

    monkeypatch.setattr(T, "record_teacher_episodes", fake)

    def run(min_success):
        spec = TaskSpec.model_validate({
            "task_id": "pick_bin", "request": "put it in the bin", "items": ["can"], "success_check": "in the bin",
            "route": "sim", "route_reason": "rigid", "stage_options": {"teacher": {"episodes": 3, "min_success": min_success}}})
        job = create_job(spec, root=tmp_path, job_id=f"j{min_success}")
        st = Runner(job, stages={"teacher": T.PlannerTeacher}).run()
        return job, next(r for r in st["stages"] if r["stage"] == "teacher")

    job, row = run(0.5)
    assert row["state"] == "fail" and "1/3" in row["reason"] and "missed (shut empty) x2" in row["reason"], row
    assert EpisodeDataset(job.stage_dir("teacher") / "dataset").episodes[2]["label"] == "missed (shut empty)"
    job, row = run(0.3)
    assert row["state"] == "pass" and not row["stub"], row
    assert job.result("teacher").outputs["failures"] == {"missed (shut empty)": 2}
