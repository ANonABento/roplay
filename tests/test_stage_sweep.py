"""The stage sweep's own logic (scripts/stage_sweep.py): refusal buckets and the report over a small made-up run."""

import json
import sys
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import stage_sweep as ss  # noqa: E402


def test_buckets_from_real_refusal_texts():
    assert ss.bucket("Can't reach obj_8 cleanly (r:topb~: the reach takes the arm_r_link5 20 mm into space the eyes didn't see)") == "unseen space"
    assert ss.bucket("Can't reach obj_7 cleanly (too far: out of reach for every grip; move the robot ~2 cm closer)") == "too far"
    assert ss.bucket("too far: the bin is out of reach with the item held") == "bin too far"
    assert ss.bucket("Can't reach obj_8 cleanly (l:side25: waypoint 0: misses by 23.6 mm)") == "reach"
    assert ss.bucket("Missed obj_8 at lift: it slipped out") == "slip"
    assert ss.bucket("I can't see the bin (no bin seen)") == "no bin"
    assert ss.bucket(None) == "ok"


def _look(d: Path, name: str, height: float, std_mm: float, picks):
    d.mkdir(parents=True)
    st = {
        "capture": ss._row("ok", holes=0.1),
        "segment": ss._row("ok", found=1, masked=2, total=2, missed=["cup"], why_missed={"cup": "tidied away: out of reach"},
                           map={"cube": "obj_1"}, secs=1.0),
        "naming": ss._row("failed", phrases=[dict(say="the cube", want="cube", got=["cube"], grade="pass", kind="name", offered=True),
                                              dict(say="the cup", want="cup", got=[], grade="fail", kind="name", offered=False)]),
        "3d": ss._row("ok", "table", height=height, bin_seen=True),
        "twin": ss._row("ok", bin="seen"),
        "fit": ss._row("ok", items=[dict(item="white cube", oid="obj_1", shape="box" if std_mm < 15 else "cylinder", pose_std_mm=std_mm,
                                         in_scene=True, ok=True, why="", xy=[0.6 + std_mm * 1e-4, 0.0], px=[320, 200])]),
        "rehearse": ss._row("pending"),
    }
    (d / "stages.json").write_text(json.dumps(dict(name=name, stamp=d.name, key_items={"cube": "obj_1"}, joints={}, stages=st)))
    (d / "rehearse.json").write_text(json.dumps(dict(picks=picks)))


def test_report_scores_each_stage_against_its_bar(tmp_path):
    ok = dict(item="cube", oid="obj_1", ok=True, why=None, bucket="ok", grip="side25", secs=20.0)
    no = dict(item="cube", oid="obj_1", ok=False, why="waypoint 0: misses by 30 mm", bucket="?", grip=None, secs=90.0)
    _look(tmp_path / "eyes" / "20261130_100000", "a", 0.767, 9.0, [ok])
    _look(tmp_path / "eyes" / "20261130_100100", "b", 0.768, 20.0, [no])
    _look(tmp_path / "eyes" / "20261130_100200", "c", 0.800, 9.0, [ok])
    assert ss.report(Namespace(out=str(tmp_path))) == 0
    s = json.loads((tmp_path / "summary.json").read_text())["stages"]
    assert (s["segment"]["passed"], s["segment"]["total"], s["segment"]["offered"]["passed"]) == (6, 6, 3)
    assert s["segment"]["buckets"] == {"tidied away: out of reach": 3}
    assert s["naming"]["rate"] == 0.5 and s["naming"]["offered"]["rate"] == 1.0
    assert s["3d"]["passed"] == 2  # look c's table is 32 mm off the set's median
    assert s["fit"]["passed"] == 2 and s["fit"]["buckets"] == {"shape cylinder, is a box": 1}  # judged in the report
    assert s["fit"]["repeat"]["n"] == 3 and s["fit"]["repeat"]["shape_flips"] == 1 and 0 < s["fit"]["repeat"]["max_mm"] < 1
    assert s["rehearse"]["passed"] == 2 and s["rehearse"]["buckets"] == {"reach": 1} and s["rehearse"]["slow"] == 1
    assert s["rehearse"]["state"] == "failed" and s["capture"]["state"] == "ok"
    assert "| rehearse | 2/3 picks | 67 % | 80 % |" in (tmp_path / "summary.md").read_text()


def test_sizes_come_from_the_keys_kinds():
    can = dict(shape="cylinder", diameter_cm=6.6, height_cm=12.2)
    got, err = ss._size_check([0.067, 0.065, 0.121], can)
    assert got == [6.6, 12.1] and err < 0.0015
    assert ss._size_check([0.067, 0.065, 0.090], can)[1] > 0.03  # a short fit is caught by its height
    box = dict(shape="box", size_cm=[12, 24, 9])  # sides in any order
    assert ss._size_check([0.241, 0.119, 0.091], box)[1] < 0.002
    assert ss._size_check([0.07, 0.07, 0.07], dict(shape="box")) is None  # nothing measured
    assert ss._kind("red can 2", {"red can": can}) == can and ss._kind("white cube", None)["shape"] == "box"


def test_centre_error_takes_out_one_shared_offset(tmp_path):
    # four taped items; the eyes see all of them 20 mm further ahead (calibration or tape origin), one 6 mm off besides
    tape = {"a": (0.60, 0.10), "b": (0.65, -0.10), "c": (0.55, 0.0), "d": (0.70, 0.05)}
    items = [dict(item=n, shape="box", xy=[x + 0.020 + (0.006 if n == "d" else 0.0), y], at=[x, y], origin="|0.000,0.000")
             for n, (x, y) in tape.items()]
    looks = [dict(stages={"fit": {"items": items}})]
    c = ss.centre_error(looks)
    assert c["n"] == 4 and c["offset_mm"]["|0.000,0.000"] == [20.0, 0.0]  # the median of 20, 20, 20, 26
    assert c["max_mm"] == 6.0 and c["absolute"]["median_mm"] == 20.0 and items[3]["centre_mm"] == 6.0
    assert c["by_shape"]["box"]["n"] == 4
    # an origin nobody measured: no absolute error, the offset still comes out
    for i in items:
        i["origin"] = "|unknown"
    assert not ss.centre_error(looks)["absolute"] and ss.centre_error(looks)["n"] == 4


def test_side_paths_are_the_frames_own_sweep_shots(tmp_path):
    d = tmp_path / "L03_sweep"
    d.mkdir()
    for n in ("look", "look_yaw+0.60", "look_yaw-0.60", "other_yaw+0.60"):
        (d / f"{n}.json").write_text("{}")
    assert ss.side_paths(d / "look") == [d / "look_yaw+0.60", d / "look_yaw-0.60"]
    assert ss.side_paths(tmp_path / "L03_00") == []


def test_grip_geom_brief_reads_the_finger_fit_in_mm():
    r = {"pick": {"data": {"grip": "l:side10", "grip_geom": dict(name="l:side10", back_m=0.03, side_m=0.0287, open_m=0.1175,
                                                                 stall_m=0.0599, width=0.071)}}}
    assert ss.grip_geom_brief(r) == dict(grip="l:side10", back_mm=30.0, side_mm=28.7, open_mm=117.5, stall_mm=59.9, width_mm=71.0)
    assert ss.grip_geom_brief({"pick": {"data": {"grip": "l:topa"}}}) is None
    assert ss.grip_geom_brief({}) is None
