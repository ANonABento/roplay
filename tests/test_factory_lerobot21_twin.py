"""Teacher episodes -> LeRobot v2.1 in the twin (slow: 3 planner runs, ~3-4 min on the shared Mac).

- two demo-table teacher episodes (seed 0: cube_0 succeeds, sock_roll_0 fails at once) recorded at 30 Hz with all
  three cameras at 192x320, no depth, shadows off: the recorder's fractional rate keeps timestamps within 1 ms of
  k / 30 and action[k] == commanded[k + 1];
- the same cube_0 run at 10 Hz without cameras has the very same state at every 3rd 30 Hz frame (the rate and the
  cameras only read);
- converted (success-only: 1 episode; --include-failed: 2) and checked by check_dataset with no errors.
"""

import json

import numpy as np
import pytest

from roplay.factory.episodes import lerobot21 as L
from roplay.factory.episodes.dataset import EpisodeDataset
from roplay.factory.episodes.teacher import record_teacher_episodes, run_teacher_episode, tables_for

pytestmark = pytest.mark.slow

try:
    import pyarrow  # noqa: F401

    PARQUET = "require"
except ImportError:
    PARQUET = "stage"


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    root = tmp_path_factory.mktemp("teacher30") / "ds"
    s = record_teacher_episodes(root, episodes=2, seed0=0, tables="demo", fps=30, cameras=True, depth=False,
                                shadows=False, image_size=(192, 320))
    print(json.dumps(s))
    assert s["episodes"] == 2
    return EpisodeDataset(root)


def test_30hz_192x320_recording(ds):
    assert ds.fps == 30 and ds.info["config"]["image_size"] == [192, 320]
    assert ds.info["features"]["observation.images.wrist_right"]["shape"] == [192, 320, 3]
    ok = [i for i, e in enumerate(ds.episodes) if e["ok"]]
    assert len(ok) == 1, [e["label"] for e in ds.episodes]
    for i, e in enumerate(ds.episodes):
        ep = ds.load(i)
        T = e["length"]
        assert "observation.images.head_depth" not in ep
        for k in ("observation.images.head", "observation.images.wrist_left", "observation.images.wrist_right"):
            assert ep[k].shape == (T, 192, 320, 3), k
        assert np.abs(ep["timestamp"].astype(np.float64) - np.arange(T) / 30).max() <= 0.001 + 1e-6
        if T > 2:
            assert set(np.round(np.diff(ep["timestamp"].astype(np.float64)), 4)) <= {0.032, 0.034}
        assert np.array_equal(ep["action"][:-1], ep["observation.commanded"][1:])
    e = ds.episodes[ok[0]]
    assert e["length"] > 1000  # ~44 s at 30 Hz


def test_30hz_states_equal_10hz(ds):
    i = next(i for i, e in enumerate(ds.episodes) if e["ok"])
    e = ds.episodes[i]
    meas, start, arms = tables_for(e["seed"], "demo")
    a10, m10 = run_teacher_episode(meas, e["item"], seed=e["seed"], start_joints=start, arms=arms, fps=10,
                                   cameras=False, depth=False)
    a30 = ds.load(i, images=False)
    n10, n30 = len(a10["timestamp"]), len(a30["timestamp"])
    assert m10["ok"] and abs(n30 - (3 * (n10 - 1) + 1)) <= 2, (n10, n30)
    m = min(n10, (n30 - 1) // 3 + 1)  # 30 Hz frame 3k is 10 Hz frame k (the same physics step)
    for k in ("observation.state", "observation.commanded", "privileged.item_pose"):
        assert np.array_equal(a30[k][: 3 * m : 3], a10[k][:m]), k


def test_convert_and_check(ds, tmp_path):
    rep = L.convert(ds.root, tmp_path / "g2", parquet=PARQUET)
    print(json.dumps(rep))
    t = rep["train"]
    assert rep["kept"] == 1 and t["episodes"] == 1 and t["videos_copied"] == 3 and t["fps"] == 30
    assert t["max_timestamp_jitter_s"] <= 0.001 + 1e-6
    c = L.check_dataset(tmp_path / "g2")
    print(json.dumps(c))
    assert c["ok"], c["errors"]
    info = json.loads((tmp_path / "g2" / "meta" / "info.json").read_text())
    assert info["fps"] == 30 and info["total_frames"] == next(e["length"] for e in ds.episodes if e["ok"])
    rep = L.convert(ds.root, tmp_path / "all", include_failed=True, parquet=PARQUET)
    assert rep["train"]["episodes"] == 2
    c = L.check_dataset(tmp_path / "all")
    assert c["ok"], c["errors"]
    stats = json.loads((tmp_path / "all" / "meta" / "stats.json").read_text())
    g = np.asarray(stats["action"]["max"])[14:16]
    assert g.max() <= 1.0 and np.asarray(stats["action"]["min"])[14:16].min() >= 0.0
