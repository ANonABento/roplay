"""The grip library (roplay.learn.grip_library) and its dreaming (roplay.factory.grip_dream): quick tests, no twin."""

import json
import math
import time

import pytest

from roplay.learn import grip_library as gl

CAN = {"shape": "cylinder", "dims": [0.033, 0.122], "mass": 0.2, "kind": "can", "pos": [0.65, -0.1, 0.84], "yaw": 0.0}
CUBE = {"shape": "box", "dims": [0.055, 0.055, 0.055], "mass": 0.1, "kind": "cube", "pos": [0.6, 0.0, 0.8], "yaw": 0.3}


def recs(item, grip, result, n, draws=None, **kw):
    return [gl.make_record(item=item, grip=grip, result=result, draws=draws, code_hash="H",
                           meta={"rid": f"{grip}:{result}:{k}:{kw.get('tag', '')}"}) for k in range(n)]


def test_family_matches_the_hook_names():
    # the dream logs sampled names; the ranking hook asks with grasp_search._legacy names: the same family
    from roplay.motion.grasp_search import _legacy

    for sampled in ("r:side20@+10^23", "l:side10@+50^13~", "r:side0@-65^31d15", "r:side25@f1^12~", "r:topbv45w+9",
                    "r:top@22"):
        hook = f"{sampled[0]}:{_legacy(sampled[2:])}"
        assert gl.family(sampled, "cylinder", [0.033, 0.122]) == gl.family(hook, "cylinder", [0.033, 0.122]), sampled
    assert gl.family("r:topb~") == "top"
    assert gl.family("r:side20@+10^23") == "side25^20"


def test_box_span_is_part_of_the_family_only_for_long_boxes():
    long_box = [0.04, 0.12, 0.05]
    assert gl.family("r:side0@f0", "box", long_box).endswith(":L")  # approach along the box's x: fingers across y
    assert gl.family("r:side0@f1", "box", long_box).endswith(":S")
    assert gl.family("r:side0@f1", "box", long_box) != gl.family("r:side0@f0", "box", long_box)
    assert ":" not in gl.family("r:side0@f0", "box", [0.055, 0.055, 0.055])  # a cube: every face alike


def test_record_is_in_the_item_frame_and_versioned():
    geom = {"name": "r:side0@f0", "arm": "right", "rel": [[-0.09, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.12]],
            "approach": [1.0, 0.0, 0.0], "finger": [0.0, 1.0, 0.0], "seed": {"j": 0.1}}
    item = dict(CUBE, yaw=math.pi / 2)
    r = gl.make_record(item=item, grip="r:side0@f0", result="held", geom=geom, draws={"n": 6, "held": 5},
                       base_pose=(0.0, 0.0, 0.0))
    assert r["v"] == gl.RECORD_VERSION and r["version"]["grip_code"] == gl.grip_code_hash()
    assert r["class"].startswith("box:55x55x55")
    # approach +x in base_link with the box turned 90 deg is -y in the box's frame
    assert r["grip_obj"]["approach"] == pytest.approx([0.0, -1.0, 0.0], abs=1e-6)
    assert r["grip_obj"]["symmetry"] == "box_4"
    assert gl.score_of(r) == pytest.approx(5 / 6)
    with pytest.raises(ValueError):
        gl.make_record(item=CAN, grip="x", result="bogus")


def test_ranking_prefers_what_held_for_a_like_item():
    rs = recs(CAN, "r:side0@+35^20", "held", 12, draws={"n": 6, "held": 6}) + \
        recs(CAN, "r:side50", "slipped", 12) + recs(CAN, "r:side25^10", "refused", 4) + recs(CAN, "r:side25^10", "held", 4)
    lib = gl.GripLibrary(rs, code_hash="H")
    like = dict(CAN, dims=[0.034, 0.118])  # the eyes' fit of another can: a few mm off
    pr = lib.prior_for(like)
    assert pr is not None
    good, bad, mid = (pr.weight(n, "can") for n in ("l:side0@+35^23", "r:side50@-10", "r:side25^14"))
    assert good > mid > bad and good <= gl.W_MAX and bad >= gl.W_MIN
    assert pr.weight("r:side0@-65", "can") == 1.0  # no evidence: as before
    # another shape family, or a much bigger round item: nothing
    assert lib.prior_for(CUBE) is None
    assert lib.prior_for(dict(CAN, dims=[0.06, 0.30])) is None


def test_stale_repeats_and_held_out_kinds_are_left_out():
    rs = recs(CAN, "r:side0", "held", 5)
    stale = [dict(r, version={"grip_code": "OLD"}, rid=r["rid"] + "o") for r in recs(CAN, "r:side50", "held", 5)]
    lib = gl.GripLibrary(rs + rs + stale, code_hash="H")  # the same rids twice: once
    assert lib.n_records == 5 and lib.n_stale == 5
    assert gl.GripLibrary(rs + stale, code_hash="H", any_version=True).n_records == 10
    assert gl.GripLibrary(rs, code_hash="H", exclude_kinds=["can"]).n_records == 0


def test_real_outcomes_join_and_outweigh_the_twin(tmp_path):
    rs = recs(CAN, "r:side0@+35^20", "held", 6)
    log = tmp_path / "grips.jsonl"
    with log.open("w") as f:
        for k in range(4):
            f.write(json.dumps({"source": "robot", "kind": "coke can", "shape": "cylinder", "extents": [0.066, 0.066, 0.122],
                                "grip": "r:side0@+35^23", "result": "slipped"}) + "\n")
        f.write(json.dumps({"source": "twin", "kind": "can", "shape": "cylinder", "extents": [0.066, 0.066, 0.122],
                            "grip": "r:side0", "result": "held"}) + "\n")  # not the robot's: ignored
    real = gl.real_records(log)
    assert len(real) == 4 and real[0]["family"] == gl.family("r:side0@+35^20", "cylinder", [0.033, 0.122])
    lib = gl.GripLibrary(rs + real, code_hash="H")
    assert lib.n_real == 4
    pr = lib.prior_for({k: v for k, v in CAN.items() if k != "pos"})
    # 6 twin holds vs 4 real slips x REAL_W: the real evidence wins, the family goes down
    assert pr.weight("r:side0@+35^20", "can") < 1.0


def test_load_is_cached_and_the_lookup_is_fast(tmp_path, monkeypatch):
    p = tmp_path / "lib.jsonl"
    rows = []
    for k in range(3000):
        it = dict(CAN, dims=[0.02 + 0.00001 * k, 0.1 + 0.00002 * k], pos=[0.5 + (k % 7) * 0.03, -0.2 + (k % 11) * 0.03, 0.8])
        rows.append(gl.make_record(item=it, grip=f"r:side{(k % 3) * 25}@+{(k % 2) * 35}^{(k % 4) * 10}",
                                   result="held" if k % 3 else "slipped", meta={"rid": str(k)}))
    gl.append(rows, p)
    monkeypatch.setenv(gl.REAL_LOG_ENV, "0")
    t0 = time.perf_counter()
    lib = gl.GripLibrary.load(p)
    t_load = time.perf_counter() - t0
    assert (tmp_path / ("lib.jsonl" + gl.INDEX_SUFFIX)).is_file()  # the index, written on the first load
    gl._CACHE.clear()
    t0 = time.perf_counter()
    from_index = gl.GripLibrary.load(p)
    t_index = time.perf_counter() - t0
    full = gl.GripLibrary(gl.read(p))
    a, b = from_index.prior_for(CAN), full.prior_for(CAN)
    assert a.N == pytest.approx(b.N) and a.S == pytest.approx(b.S)  # the index gives the very same evidence
    assert t_index < 0.2, t_index
    lib = from_index
    t0 = time.perf_counter()
    assert gl.GripLibrary.load(p) is lib  # cached
    pr = lib.prior_for(CAN)
    t_bind = time.perf_counter() - t0
    names = [f"r:side{t}@+{u}^{h}" for t in (0, 10, 20, 25, 30, 40, 50) for u in (0, 10, 35, 50, 65) for h in (0, 12, 23, 31)]
    t0 = time.perf_counter()
    for _ in range(20):
        for n in names:
            pr.weight(n, "can")
    t_w = (time.perf_counter() - t0) / (20 * len(names))
    assert t_load < 2.0 and t_bind < 0.05 and t_w < 2e-5, (t_load, t_bind, t_w)


def test_flag_is_off_by_default(monkeypatch):
    monkeypatch.delenv(gl.FLAG, raising=False)
    assert not gl.enabled()

    class Boom:
        items = property(lambda self: (_ for _ in ()).throw(AssertionError("read the scene with the flag off")))

    assert gl.prior_for_scene(Boom(), "x") is None
    monkeypatch.setenv(gl.FLAG, "1")
    assert gl.enabled()
    assert gl.prior_for_scene(Boom(), "x") is None  # a broken scene never fails a rehearsal


def test_default_path_is_outside_the_repo(monkeypatch, tmp_path):
    monkeypatch.delenv(gl.PATH_ENV, raising=False)
    monkeypatch.setenv("ROPLAY_DATA", str(tmp_path))
    assert gl.default_path() == tmp_path / "grip_library" / "library.jsonl"
    monkeypatch.setenv(gl.PATH_ENV, str(tmp_path / "x.jsonl"))
    assert gl.default_path() == tmp_path / "x.jsonl"


def test_dream_classifies_failed_tries():
    from roplay.factory.grip_dream import classify

    assert classify({"why": "can_0 slipped out of the hand at the lift"}) == "slipped"
    assert classify({"why": "x", "grips": [{"result": "missed"}]}) == "missed"
    assert classify({"why": "x", "pick": {"stage": "plan", "say": "Can't reach can_0 cleanly"}}) == "no_reach"
    assert classify({"why": "gate: arm_r_link5 | table 12 mm"}) == "refused"


def test_dream_jobs_resume(tmp_path):
    from roplay.factory import grip_dream as gd

    d = gd.new_job({"n_tasks": 3}, root=str(tmp_path))
    gd._log(d, "task_end", task=1, records=2, held=1)
    assert gd.done_tasks(d) == {1}
    assert gd.status(d)["tasks"] == "1/3"


def _look(root, stamp, chosen="obj_1", twin=False, items=True, joints=True):
    import yaml

    d = root / "eyes" / stamp
    (d / "raw").mkdir(parents=True)
    meas = {"table": {"near_x": 0.39, "height": 0.766, "depth": 0.7, "length": 1.65, "pitch": 0.02},
            "bin": {"x": 1.0, "y": -0.05, "size": [0.38, 0.3, 0.11], "z": 0.766},
            "items": [{"name": "obj_1", "kind": "thing", "shape": "box", "dims": [0.06, 0.06, 0.07], "x": 0.62,
                       "y": -0.1, "yaw": 0.2, "pose_std": [0.011, 0.08]},
                      {"name": "obj_2", "kind": "thing", "shape": "cylinder", "dims": [0.033, 0.12], "x": 0.7,
                       "y": 0.1}] if items else []}
    head = f"# eyes_scene.py {stamp}: 'the cube' -> {chosen}. Robot frame, metres.{' (twin)' if twin else ''}\n"
    (d / "scene.yaml").write_text(head + yaml.safe_dump(meas))
    if joints:
        (d / "raw" / "look.json").write_text(json.dumps({"joints": {"idx21_arm_l_joint1": 1.29,
                                                                    "idx61_arm_r_joint1": -1.38}}))
    return d


def test_dream_finds_the_robots_own_looks_but_not_the_scorecards(tmp_path):
    from roplay.factory import grip_dream as gd

    _look(tmp_path, "20261222_101500")
    _look(tmp_path, "20261211_101500")  # the scorecard's capture day
    _look(tmp_path, "20261222_101600", twin=True)
    _look(tmp_path, "20261222_101700", items=False)
    _look(tmp_path, "20261223_090000", joints=False)
    assert gd.find_looks(tmp_path) == ["eyes/20261222_101500", "eyes/20261223_090000"]
    assert gd.find_looks(tmp_path, days=["20261223"]) == ["eyes/20261223_090000"]


def test_a_look_seeds_the_table_as_seen_then_jittered(tmp_path):
    from roplay.factory import grip_dream as gd

    _look(tmp_path, "20261222_101500", chosen="obj_2")
    looks = gd.find_looks(tmp_path)
    spec = {**gd.DEFAULT_SPEC, "tables": ["look"], "looks_root": str(tmp_path), "looks": looks}
    meas, start, _, sid, _, names, lead = gd.task_scene(spec, 0)
    assert sid == "look:20261222_101500:0" and lead and names[0] == "obj_2"
    assert start == {"idx21_arm_l_joint1": 1.29, "idx61_arm_r_joint1": -1.38}  # the joints at the look
    it = meas.item("obj_1")
    assert (it.x, it.y, it.yaw, it.dims, meas.table.pitch) == (0.62, -0.1, 0.2, [0.06, 0.06, 0.07], 0.02)
    assert it.pose_std == [0.011, 0.08]  # the eyes' own spread is kept
    meas2, *_ = gd.task_scene(spec, 1)  # the second pass: jittered within the eyes' noise
    j = meas2.item("obj_1")
    assert (j.x, j.y) != (it.x, it.y) and abs(j.x - it.x) <= gd.LOOK_JITTER_M and abs(j.yaw - it.yaw) <= gd.LOOK_TURN
    assert all(abs(a / b - 1) <= gd.LOOK_DIM + 1e-9 for a, b in zip(j.dims, it.dims))
    assert abs(meas2.table.pitch - 0.02) <= gd.LOOK_TILT and abs(meas2.table.height - 0.766) <= gd.LOOK_HEIGHT_M


def test_a_move_only_layout_change_keeps_the_records(monkeypatch):
    """SAME_CODE: a record made before a checked move-only change (grab.py's split) still counts, and only under
    the exact hash that change produced: the next real change makes it stale again."""
    monkeypatch.setattr(gl, "SAME_CODE", {"BEFORE": "AFTER"})
    old = [dict(r, version={"grip_code": "BEFORE"}) for r in recs(CAN, "r:side50", "held", 5)]
    assert gl.GripLibrary(old, code_hash="AFTER").n_records == 5
    lib = gl.GripLibrary(old, code_hash="LATER")
    assert lib.n_records == 0 and lib.n_stale == 5
    assert not gl.same_code(None, "AFTER") and gl.same_code("AFTER", "AFTER")
