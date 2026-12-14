"""Quick tests of scripts/teleop/vendor_to_lerobot.py on a tiny synthetic vendor session: pieces -> attempts, the
21-d arrays and frames of one attempt, the label loader, and one small end-to-end conversion (staged parquet)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("vendor_to_lerobot", REPO / "scripts/teleop/vendor_to_lerobot.py")
V = importlib.util.module_from_spec(_spec)
sys.modules["vendor_to_lerobot"] = V  # (dataclasses look their module up)
_spec.loader.exec_module(V)

NAMES = ([f"idx0{i}_body_joint{i}" for i in range(1, 6)] + [f"idx1{i}_head_joint{i}" for i in range(1, 4)]
         + V.ARM_L + V.ARM_R)
T0 = 1_797_237_000_000_000_000
JUMP = "W1214 [teleop][vr utils] VR jump detected, disabling takeover. left_pos_delta=0.666m (thresh=0.15)"
RESET = "W1214 [teleop][cosbus_base]enable_takeover -> false: reset in progress"


def piece(root: Path, name: str, start_s: float, seconds: float, end_line: str, move: bool = True) -> Path:
    import cv2

    d = root / name
    n = int(seconds * 50) + 1
    t_ns = T0 + ((start_s + np.arange(n) / 50.0) * 1e9).astype(np.int64)
    pos = np.zeros((n, len(NAMES)))
    if move:  # the right arm's first joint ramps at 1 rad/s (over our cap)
        pos[:, NAMES.index("idx61_arm_r_joint1")] = np.arange(n) / 50.0
    grip = np.full(n, V.OPEN_RAD)
    eff = np.zeros(n)
    if move:
        grip[n // 3: 2 * n // 3] = -0.4  # a grasp at 60 mm, effort 22
        eff[n // 3: 2 * n // 3] = 22.0
    d.mkdir(parents=True)
    np.savez_compressed(d / "joints.npz", t_ns=t_ns, names=np.array(NAMES), position=pos, velocity=pos * 0,
                        effort=pos * 0, grip_left_position=np.full(n, V.OPEN_RAD), grip_left_effort=np.zeros(n),
                        grip_right_position=grip, grip_right_effort=eff)
    for cam in V.CAMS:
        (d / "cams" / cam).mkdir(parents=True)
        for k in range(int(seconds * 10) + 1):
            img = np.full((52, 64, 3), (k * 9) % 255, np.uint8)
            cv2.imwrite(str(d / "cams" / cam / f"{T0 + int((start_s + k / 10.0) * 1e9)}.jpg"), img)
    meta = {"start_ns": int(t_ns[0]), "end_ns": int(t_ns[-1]), "end_line": end_line, "ended_by": "takeover ended",
            "seconds": seconds}
    (d / "meta.json").write_text(json.dumps(meta))
    return d


@pytest.fixture()
def session(tmp_path: Path) -> Path:
    s = tmp_path / "session"
    piece(s, "ep_001_100000", 0.0, 1.0, JUMP, move=False)  # cut by a VR jump ...
    piece(s, "ep_002_100003", 2.5, 2.0, RESET)  # ... control back 1.5 s later: the same attempt
    piece(s, "ep_003_100010", 10.0, 1.0, RESET)  # a new attempt
    return s


def attempts(session: Path):
    return V.group_attempts([V.load_piece(p) for p in V.find_pieces(session)])


def test_pieces_join_into_attempts(session):
    a = attempts(session)
    assert [x.episodes for x in a] == [["ep_001_100000", "ep_002_100003"], ["ep_003_100010"]]
    assert a[0].gaps_s == [1.5] and a[1].gaps_s == []
    assert [p.end for p in a[0].pieces] == ["jump", "reset"]
    assert V.motion_span(a[0])[0] == pytest.approx(2.5, abs=0.05)  # the still first piece is not in the span


def test_attempt_arrays_shapes(session):
    a = attempts(session)[0]
    arrays, m = V.attempt_arrays(a, (0.0, 4.5), fps=10.0, image_size=(32, 64))
    T = len(arrays["timestamp"])
    assert T == 11 + 21  # 1 s + 2 s at 10 Hz, the 1.5 s gap skipped
    S, A = arrays["observation.state"], arrays["action"]
    assert S.shape == A.shape == (T, 21) and S.dtype == np.float32
    np.testing.assert_array_equal(A[:-1], S[1:])  # action = the next measured state
    np.testing.assert_array_equal(A[-1], S[-1])
    assert S[:, 14].max() == 0.0  # left gripper open -> 0
    assert S[:, 15].max() == pytest.approx((-0.4 - V.OPEN_RAD) / -V.OPEN_RAD, abs=1e-5)  # 0 open .. 1 closed
    for key in V.CAMS.values():
        assert arrays[key].shape == (T, 32, 64, 3) and arrays[key].dtype == np.uint8
    assert m["peak_right_arm_rad_s"] == pytest.approx(1.0, abs=0.01)  # recorded, not retimed
    g = V.grasp(*(a.joined()[k] for k in ("t", "grip_right_position", "grip_right_effort")))
    assert g["width_mm"] == pytest.approx(60.0) and g["effort_median"] == 22.0


def _labels(path: Path, rows) -> Path:
    path.write_text(json.dumps({"attempts": rows}))
    return path


GOOD = [{"attempt": "A01", "label": "success", "item": "full red cola can", "episodes": ["ep_001_100000", "ep_002_100003"],
         "span_s": [0.0, 4.5]},
        {"attempt": "A02", "label": "idle", "item": None, "episodes": ["ep_003_100010"], "span_s": None}]


def test_label_loader(tmp_path):
    rows = V.load_labels(_labels(tmp_path / "l.json", GOOD))
    assert [r["label"] for r in rows] == ["success", "idle"]
    with pytest.raises(ValueError, match="label"):
        V.load_labels(_labels(tmp_path / "b1.json", [{**GOOD[0], "label": "great"}]))
    with pytest.raises(ValueError, match="span_s"):
        V.load_labels(_labels(tmp_path / "b2.json", [{**GOOD[0], "span_s": None}]))
    with pytest.raises(ValueError, match="two attempts"):
        V.load_labels(_labels(tmp_path / "b3.json", [GOOD[0], {**GOOD[1], "episodes": ["ep_002_100003"]}]))


def test_convert_small(session, tmp_path):
    out = tmp_path / "lerobot"
    V.convert(session, _labels(tmp_path / "l.json", GOOD), out, fps=10.0, image_size=(32, 64), parquet="stage",
              progress=lambda *_: None)
    eps = [json.loads(x) for x in (out / "meta/episodes.jsonl").read_text().splitlines()]
    assert len(eps) == 1 and eps[0]["label"] == "success" and eps[0]["length"] == 32  # the idle attempt is skipped
    assert eps[0]["episodes"] == ["ep_001_100000", "ep_002_100003"] and eps[0]["retimed"] is False
    assert eps[0]["peak_right_arm_rad_s"] == pytest.approx(1.0, abs=0.01)
    with np.load(out / "data/chunk-000/episode_000000.npz") as z:
        assert z["observation.state"].shape == z["action"].shape == (32, 21)
    info = json.loads((out / "meta/info.json").read_text())
    assert info["codebase_version"] == "v2.1" and info["total_episodes"] == 1
