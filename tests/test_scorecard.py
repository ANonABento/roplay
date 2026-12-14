"""The scorecard's own logic (scripts/scorecard.py): grading a made-up stage sweep, the 12-05 rows and the twin cases,
the paired diff and its flags, the code state, the cache and the lock. Nothing here runs the eyes or the twin."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import scorecard as sc  # noqa: E402


def _look(root: Path, stamp: str, name: str, height: float, picks, offered=("coke can",), missed=("rubiks cube",)):
    d = root / "eyes" / stamp
    d.mkdir(parents=True)
    st = dict(name=name, secs=9.5, stages={
        "capture": dict(state="ok", detail=""),
        "segment": dict(state="failed", map={n: f"obj_{i}" for i, n in enumerate(offered)}, missed=list(missed),
                        why_missed={n: "no mask" for n in missed}),
        "naming": dict(state="failed", phrases=[
            dict(say="the coke can", want="coke can", got=["coke can"], grade="pass", kind="name"),
            dict(say="the red can", want="coke can", got=[], grade="fail", kind="name"),
            dict(say="the apple", want="none", got=[], grade="pass", kind="absent")]),
        "3d": dict(state="ok", height=height, bin_seen=True, detail="table"),
        "fit": dict(state="ok", items=[dict(item="coke can", shape="cylinder", shape_wanted="cylinder", size_cm=7.0,
                                            size_err_mm=3.4, xy=[0.70, 0.01], at=[0.70, 0.0], in_scene=True)]),
    })
    (d / "stages.json").write_text(json.dumps(st))
    if picks is not None:
        (d / "rehearse.json").write_text(json.dumps(dict(picks=picks)))


def test_a_sweep_grades_per_item_kind(tmp_path):
    _look(tmp_path, "20261211_100000", "L01_00", 0.80, [dict(item="coke can", ok=True, why=None, secs=8.0)])
    _look(tmp_path, "20261211_100100", "L01_01", 0.80,
          [dict(item="coke can", ok=False, why="Can't reach the bin with obj_2 (l:spot3t12: waypoint 0: misses by 42.0 mm)", secs=12.0)])
    _look(tmp_path, "20261211_100200", "L02_00", 0.85, None)  # 5 cm off the set's table, not rehearsed
    card = sc.Card()
    assert sc.grade_sweep(card, tmp_path, ["L01_00", "L01_01"]) == 2  # only the run's own looks
    s = {lv: {m: {k: sc.summarize(v) for k, v in ks.items()} for m, ks in ms.items()} for lv, ms in card.metrics.items()}
    assert (s["l1"]["offered"]["coke can"]["k"], s["l1"]["offered"]["coke can"]["n"]) == (2, 2)
    assert (s["l1"]["offered"]["rubiks cube"]["k"], s["l1"]["offered"]["rubiks cube"]["n"]) == (0, 2)
    assert (s["l1"]["named"]["coke can"]["k"], s["l1"]["named"]["coke can"]["n"]) == (2, 4)
    assert s["l1"]["named"]["(absent)"]["k"] == 2
    assert s["l1"]["fit"]["coke can"]["k"] == 2 and s["l1"]["shape"]["coke can"]["k"] == 2  # 3.4 mm: within 5
    assert s["l1"]["centre_mm"]["coke can"]["median"] == 10.0
    assert (s["l2"]["rehearse"]["coke can"]["k"], s["l2"]["rehearse"]["coke can"]["n"]) == (1, 2)
    assert s["l2"]["rehearse"]["coke can"]["why"] == {"reach": 1}
    # the cube the eyes never offered fails eyes -> bin, not the rehearsal
    assert (s["l2"]["eyes_to_bin"]["rubiks cube"]["k"], s["l2"]["eyes_to_bin"]["rubiks cube"]["n"]) == (0, 2)
    assert "rubiks cube" not in s["l2"]["rehearse"]

    card = sc.Card()
    sc.grade_sweep(card, tmp_path, None)
    tab = card.metrics["l1"]["table"]["(table)"]["cases"]
    assert tab == {"L01_00": True, "L01_01": True, "L02_00": False}  # one table per set: 5 cm off the median fails


def test_the_1205_rows_grade_by_the_labelled_kind():
    labels = {"looks": {"s1": {"items": [{"name": "red can", "kind": "can"}, {"name": "cube", "kind": "cube"}],
                               "target": 1, "bin": {"xy": [0.9, 0.0]}},
                        "s2": {"items": [{"name": "cube", "kind": "cube"}], "target": None}}}
    scores = {"looks": [dict(stamp="s1", found=1, truth=2, missed=["red can"], target_ok=True, centre_err=0.0042,
                             cube_size_err=0.001, bin_found=True),
                        dict(stamp="s2", found=1, truth=1, missed=[], target_ok=False, target_why="chose obj_3"),
                        dict(stamp="s3", why="no label")]}
    card = sc.Card()
    assert sc.grade_1205(card, scores, labels) == 2
    m = card.metrics["l1"]
    assert m["found_1205"]["can"]["cases"] == {"s1:0": False}
    assert m["found_1205"]["cube"]["cases"] == {"s1:1": True, "s2:0": True}
    assert m["target_1205"]["cube"]["cases"] == {"s1": True}
    assert m["target_1205"]["(nothing meant)"]["cases"] == {"s2": False}
    assert m["centre_mm_1205"]["cube"]["cases"] == {"s1": 4.2}


def test_twin_verdicts_against_known_outcomes():
    rows = {("as_run", "t1"): dict(kind="can", twin_held=True, real_held=False),
            ("as_run", "t2"): dict(kind="can", twin_held=False, real_held=False),
            ("as_run", "t3"): dict(kind="can", twin_held=None, real_held=True, twin_say="Can't reach"),
            ("as_run", "t4"): dict(kind="cube", twin_held=True, real_held=True)}
    card = sc.Card()
    sc.grade_agree(card, rows)
    can = card.metrics["agree"]["as_run"]["can"]
    assert can["cases"] == {"t1": False, "t2": True, "t3": False}
    assert can["why"]["t1"] == "twin held, robot didn't"  # the dangerous kind, named
    assert can["why"]["t3"].startswith("no verdict")
    assert card.metrics["agree"]["as_run"]["cube"]["cases"] == {"t4": True}


def _m(cases, typ="count"):
    return dict(type=typ, cases=cases, why={})


def test_diff_flags_only_flips_beyond_noise():
    base = {f"c{i}": True for i in range(12)}
    # 2 lost, 1 won: within noise
    c = sc.compare_metric(_m(base), _m({**base, "c0": False, "c1": False, "c11": True}))
    assert (len(c["lost"]), len(c["won"]), c["flag"]) == (2, 0, "")  # c11 passed in both
    some = {**{f"c{i}": True for i in range(10)}, **{f"d{i}": False for i in range(10)}}
    c = sc.compare_metric(_m(some), _m({**some, "c0": False, "c1": False, "d0": True}))
    assert (len(c["lost"]), len(c["won"]), c["flag"]) == (2, 1, "")
    # 8 lost, none won: worse beyond noise (exact McNemar p = 2 / 2^8)
    c = sc.compare_metric(_m(base), _m({**base, **{f"c{i}": False for i in range(8)}}))
    assert c["flag"] == "WORSE" and c["p"] < 0.01 and c["change"] < 0
    c = sc.compare_metric(_m({**base, **{f"c{i}": False for i in range(8)}}), _m(base))
    assert c["flag"] == "BETTER"
    # unpaired (different cases): only non-overlapping intervals flag
    c = sc.compare_metric(_m({f"a{i}": True for i in range(30)}), _m({f"b{i}": i < 3 for i in range(30)}))
    assert c["paired"] == 0 and c["flag"] == "WORSE"
    # a quick run against a full one: only the shared cases count on both sides
    full = {f"c{i}": i % 2 == 0 for i in range(20)}
    c = sc.compare_metric(_m(full), _m({k: full[k] for k in ("c0", "c1", "c2")}))
    assert c["only_shared"] and (c["a"]["k"], c["a"]["n"]) == (2, 3) and c["change"] == 0 and c["flag"] == ""


def test_diff_of_measurements_uses_the_tolerance():
    a = _m({f"c{i}": 3.0 for i in range(10)}, "value")
    c = sc.compare_metric(a, _m({f"c{i}": 4.5 for i in range(10)}, "value"), tol=2.0)
    assert c["flag"] == "" and not c["lost"]  # 1.5 mm worse each: inside the tolerance
    c = sc.compare_metric(a, _m({f"c{i}": 9.0 for i in range(10)}, "value"), tol=2.0)
    assert c["flag"] == "WORSE" and len(c["lost"]) == 10 and c["change"] == 6.0
    c = sc.compare_metric(a, _m({f"c{i}": 90.0 for i in range(10)}, "value"), tol=None)
    assert c["flag"] == ""  # times: reported, never flagged


def test_diff_docs_and_text_name_the_worse_kind():
    def doc(name, cases):
        return dict(name=name, code_state="x", metrics={"l2": {"grid": {"coke can": _m(cases),
                                                                       "rubiks cube": _m({"A1": True})}}})

    a = doc("a", {s: True for s in sc.SPOTS})
    b = doc("b", {s: s.startswith(("C", "D")) for s in sc.SPOTS})
    d = sc.diff_docs(a, b)
    assert d["l2"]["grid"]["coke can"]["flag"] == "WORSE"
    assert d["l2"]["grid"]["rubiks cube"]["flag"] == ""
    txt = sc.diff_text(a, b, d)
    assert "**Worse beyond noise:** l2 grid coke can" in txt and "fails unless" in txt


def test_code_state_follows_the_code_not_git(tmp_path):
    (tmp_path / "roplay").mkdir()
    (tmp_path / "configs").mkdir()
    (tmp_path / "roplay" / "a.py").write_text("x = 1\n")
    (tmp_path / "roplay" / "__pycache__").mkdir()
    (tmp_path / "roplay" / "__pycache__" / "a.cpython.pyc").write_bytes(b"junk")
    s1 = sc.code_state(tmp_path)
    (tmp_path / "roplay" / "__pycache__" / "a.cpython.pyc").write_bytes(b"other junk")
    assert sc.code_state(tmp_path) == s1  # bytecode doesn't count
    (tmp_path / "roplay" / "a.py").write_text("x = 2\n")
    assert sc.code_state(tmp_path) != s1


def test_cache_round_trip_and_the_lock(tmp_path):
    p = tmp_path / "c.jsonl"
    sc.put_cache("k1", {"ok": True}, p)
    sc.put_cache("k1", {"ok": False}, p)  # the newest wins
    p.open("a").write("not json\n")
    assert sc.load_cache(p) == {"k1": {"ok": False}}
    lock = tmp_path / "sweep.lock"
    sc.take_lock(lock)
    assert lock.is_dir()
    with pytest.raises(FileExistsError):
        lock.mkdir()
    sc.release_lock(lock)
    assert not lock.exists()


def test_quick_frames_are_a_subset_of_the_full_run():
    if not sc.CAPTURE_KEY.exists():
        pytest.skip("capture_1211 not here")
    sw, num = sc.capture_frames(quick=False)
    qs, qn = sc.capture_frames(quick=True)
    assert len(sw) == 10 and len(num) == 50 and qs == sw and len(qn) == 10 and set(qn) <= set(num)


def test_real_outcomes_are_labelled_with_a_source():
    import yaml

    tries = yaml.safe_load((sc.BENCH / "real_outcomes.yaml").read_text())["tries"]
    assert len(tries) == 14
    for name, t in tries.items():
        assert isinstance(t["held"], bool) and t["kind"] and t["source"], name
    assert tries["20261212_113747_obj_3"]["held"] is False  # said "done (unchecked)"; the can had slipped
