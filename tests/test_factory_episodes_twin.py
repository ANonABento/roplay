"""Episode logging in the twin (slow: a few planner pick-and-places, kept small for the shared Mac).

- two teacher episodes with cameras write a dataset that loads back with aligned lengths, the expected keys and
  shapes, and a receipt + label per episode (a failure is kept, not dropped);
- open-loop replay of a recorded episode's actions on the same seed ends where the recording ended
  (tolerance: replay.JOINT_TOL_RAD / ITEM_TOL_M, same in-the-bin outcome);
- the PlannerTeacher stage runs inside a factory job (tmp dir) and writes the dataset into the teacher folder;
  its episode (no cameras) equals the fixture's first (cameras on): the recorder and rendering only read.
"""

import numpy as np
import pytest

from roplay.factory.episodes.adapter import G2_NAMES
from roplay.factory.episodes.dataset import EpisodeDataset
from roplay.factory.episodes.recorder import COLOR_CAMS, DEPTH_CAMS
from roplay.factory.episodes.replay import ITEM_TOL_M, JOINT_TOL_RAD, replay_episode
from roplay.factory.episodes.teacher import record_teacher_episodes

pytestmark = pytest.mark.slow

# demo tables (the real table + bin), seed 0: its first two items, cube_0 (succeeds, 443 frames) and sock_roll_0
# (fails at once: "plan: no reachable grip"), so both a success and a kept failure are recorded. ~4 min here.
TABLES, SEED, N = "demo", 0, 2


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    root = tmp_path_factory.mktemp("teacher") / "ds"
    s = record_teacher_episodes(root, episodes=N, seed0=SEED, tables=TABLES, cameras=True, depth=True)
    assert s["episodes"] == N
    return EpisodeDataset(root)


def test_dataset_loads_with_aligned_keys(ds):
    assert len(ds) == N and ds.fps == 10
    for i, e in enumerate(ds.episodes):
        ep = ds.load(i)
        T = e["length"]
        assert T > (50 if e["ok"] else 0)  # a grip that can't be planned fails at once: a few frames
        for k in ("timestamp", "frame_index", "observation.state", "observation.commanded", "action",
                  "observation.head_joints", "observation.gripper_effort", "privileged.item_pose", "stage_index",
                  *COLOR_CAMS, *DEPTH_CAMS):
            assert len(ep[k]) == T, k
        assert ep["observation.state"].shape == (T, len(G2_NAMES)) and ep["action"].shape == (T, 21)
        assert ep["observation.images.head"].shape == (T, 200, 320, 3)
        assert ep["observation.images.wrist_right"].shape == (T, 264, 320, 3)
        assert ep["observation.images.head_depth"].shape == (T, 200, 320)
        assert ep["observation.images.head_depth"].dtype == np.uint16
        assert (ep["observation.images.head_depth"] > 0).mean() > 0.5  # it sees the table
        assert ep["observation.images.head"].std() > 5  # not a blank image
        if T > 1:
            assert np.allclose(np.diff(ep["timestamp"]), 0.1, atol=1e-5)  # a fixed rate
        assert np.array_equal(ep["action"][:-1], ep["observation.commanded"][1:])
        grip = ep["action"][:, 14:16]
        assert grip.min() >= 0 and grip.max() <= 1
        if e["ok"]:
            assert any(s.startswith("pick:") for s in ep["stage_names"])
            assert any(s.startswith("discard:") for s in ep["stage_names"])
        rc = e["receipt"]
        assert rc["status"] in ("done", "failed", "stopped") and e["label"] and e["ok"] == (rc["status"] == "done")
        assert e["task"].startswith("Pick up the") and e["seed"] == SEED and e["item"]
        if not e["ok"]:
            assert rc["stage"], "a failure says where it failed"


def test_replay_reaches_the_recorded_end_state(ds):
    oks = [i for i, e in enumerate(ds.episodes) if e["ok"]]
    assert oks, "no successful teacher episode to replay"
    rep = replay_episode(ds, oks[0])
    print(rep)
    assert rep["start_cmd_gap"] < 1e-6
    assert rep["same_outcome"], rep
    assert rep["joint_err_end_rad"] <= JOINT_TOL_RAD, rep
    assert rep["item_err_m"] <= ITEM_TOL_M, rep


def test_teacher_stage_in_a_factory_job(ds, tmp_path):
    from roplay.factory import Runner, TaskSpec, create_job

    spec = TaskSpec.model_validate({
        "task_id": "pick_bin", "request": "put the items in the bin", "items": ["can"],
        "success_check": "the item is in the bin", "route": "sim", "route_reason": "rigid items",
        "stage_options": {"teacher": {"episodes": 1, "seed0": SEED, "tables": TABLES, "cameras": False,
                                      "min_success": 0.0}}})
    job = create_job(spec, root=tmp_path, job_id="j")
    st = Runner(job, stages={"teacher": "roplay.factory.episodes.teacher:PlannerTeacher"}).run()
    row = next(r for r in st["stages"] if r["stage"] == "teacher")
    assert row["state"] == "pass" and not row["stub"], row
    r = job.result("teacher")
    assert r.outputs["episodes"] == 1 and "success_rate" in r.outputs and r.outputs["format"] == "roplay_episodes/1"
    d = EpisodeDataset(job.stage_dir("teacher") / "dataset")
    assert len(d) == 1 and d.episodes[0]["receipt"]["status"] in ("done", "failed", "stopped")
    # the gate: an impossible bar fails the stage with the count in the reason (failures are not dropped)
    assert "failures kept and labelled" in r.reason
    # the recorder and the cameras do not change the run: this episode (no cameras) is the fixture's first
    # (cameras on), state for state
    a, b = ds.load(0, images=False), d.load(0, images=False)
    assert len(a["timestamp"]) == len(b["timestamp"])
    assert np.array_equal(a["observation.state"], b["observation.state"])
    assert np.array_equal(a["privileged.item_pose"], b["privileged.item_pose"])
