"""The eyes' offline gate (scripts/eyes_score.py) on the 12-05 labels: matching, the cube's size, the gate,
and one real look (data/robot/eyes/looks_1205) scored end to end from its saved masks."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("eyes_score", ROOT / "scripts" / "eyes_score.py")
es = importlib.util.module_from_spec(spec)
spec.loader.exec_module(es)


def test_labels_are_whole():
    lab = es.load_labels(es.LABELS)
    assert len(lab["looks"]) == 43 and lab["ignore_y_min"] == 0.45
    for stamp, lk in lab["looks"].items():
        assert lk["look"].startswith(stamp + "/") and lk["phrase"]
        t = lk["target"]
        assert t is None or 0 <= t < len(lk["items"])
        assert all(len(i["xy"]) == 2 and i["xy"][1] < lab["ignore_y_min"] for i in lk["items"])
        if "grasp" in lk:
            assert t is not None and es._dist(lk["grasp"]["xy"], lk["items"][t]["xy"]) < 0.02


def test_matching_size_and_gate():
    pred = [{"xy": [0.60, 0.0]}, {"xy": [0.70, 0.0]}, {"xy": [1.5, 0.0]}]
    truth = [{"xy": [0.69, 0.01]}, {"xy": [0.61, 0.0]}]
    assert sorted((i, j) for i, j, _ in es._match(pred, truth, 0.05)) == [(0, 1), (1, 0)]
    assert es.cube_size_err([0.074, 0.075, 0.073], 0.073, 0.076) == 0.0
    assert es.cube_size_err([0.0583, 0.0513, 0.0791], 0.073, 0.076) == pytest.approx(0.0217)
    ok = dict(items_recall=1.0, extra_per_look=0.0, bin_found=1.0, target_right=1.0, centre_err_max=0.005,
              cube_size_err_mean=0.001, bin_rim_err_mean=0.005)
    assert es.gate(ok) == []
    assert es.gate({**ok, "target_right": 0.5, "centre_err_max": 0.02})[0].startswith("target_right")


@pytest.mark.slow
def test_a_real_look_scores_its_cube_and_bin():
    from roplay.sim.g2_model import G2_SRC

    if not G2_SRC.exists():
        pytest.skip("third_party/genie_sim_robot_model not cloned")
    lab = es.load_labels(es.LABELS)
    cfg = dict(cube_size_m=lab["cube_size_m"], bin_rim_m=lab["bin_rim_m"], ignore_y_min=lab["ignore_y_min"])
    r = es.score_look(ROOT / "data/robot/eyes/looks_1205/20261205_165715", lab["looks"]["20261205_165715"], cfg)
    assert r["found"] == r["truth"] == 1 and r["extra"] == [] and r["missed"] == []  # the bag at the far left: not scored
    assert r["target_ok"] and r["bin_found"] and r["cube_size_err"] < 0.01  # (6.8 cm on its narrow side here: 5 mm under)
    assert 0.0 <= r["holes"] < 0.5 and r["live_secs"] is None  # (the fixture has no result.json)
