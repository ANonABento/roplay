"""The eyes bench's helpers (scripts/eyes_bench.py): mask run-length codes, IoU, the gate, the labels."""

import importlib.util
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("eyes_bench", REPO / "scripts" / "eyes_bench.py")
eb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eb)


def test_rle_round_trip():
    rng = np.random.default_rng(0)
    for m in (np.zeros((4, 5), bool), np.ones((4, 5), bool), rng.random((40, 64)) > 0.7):
        r = eb.rle_encode(m)
        assert sum(r["counts"]) == m.size
        assert np.array_equal(eb.rle_decode(json.loads(json.dumps(r))), m)
    m = np.zeros((3, 3), bool)
    m[0, 0] = True  # starts with a 1: a leading zero-length run
    assert eb.rle_encode(m)["counts"][0] == 0 and np.array_equal(eb.rle_decode(eb.rle_encode(m)), m)


def test_iou():
    a = np.zeros((10, 10), bool)
    b = np.zeros((10, 10), bool)
    a[:5], b[:, :5] = True, True
    assert abs(eb.iou(a, b) - 25 / 75) < 1e-9
    assert eb.iou(a, None) == 0.0 and eb.iou(np.zeros((2, 2), bool), np.zeros((2, 2), bool)) == 0.0


def test_gate():
    ok = dict(target_right=1.0, items_recall=1.0, bin_found=0.95, extra_per_look=0.0, table_err_max=0.001,
              centre_err_max=0.002, cube_size_err_mean=0.002, bin_rim_err_mean=0.01, target_iou_mean=0.99)
    assert eb.gate(ok) == []
    bad = dict(ok, target_right=0.5, centre_err_max=0.05)
    assert len(eb.gate(bad)) == 2


def test_labels_load():
    labs = eb.load_labels(eb.LABELS)
    assert len(labs) == 26
    for lab in labs.values():
        assert lab["items"] and lab["phrase"] and lab["table"]["height_m"] > 0.7
        t = lab["items"][lab["target"]]
        assert t["mask_arr"].shape == (400, 640) and t["mask_arr"].any()
        if lab.get("bin") and "mask_arr" in lab["bin"]:
            assert lab["bin"]["mask_arr"].shape == (400, 640)
    assert sum(1 for x in labs.values() if x.get("grasp")) == 2
