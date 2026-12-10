"""The skill bench (roplay/factory/bench): the run spec and its key, the declared-params contract, the catalog over
registry folders, speed per class, and one twin run of a small hand-made gesture (a head nod) in a gesture world."""

import json

import numpy as np
import pytest

from roplay.factory.bench import catalog
from roplay.factory.bench.spec import (OBSTACLE_PREFIX, ParamSpec, RunSpec, as_args, declared_params, param_values,
                                       run_key)

NOD_S = 1.5  # the hand-made nod's length on its source's clock
NOD_RAD = 0.25  # how far the head dips


def _twin_or_skip():
    pytest.importorskip("mujoco")
    pytest.importorskip("mink")
    from roplay.sim.g2_model import G2_SRC

    if not G2_SRC.exists():
        pytest.skip("third_party/genie_sim_robot_model not cloned")


# --- the spec and the params contract ---------------------------------------------------------------------------
def test_spec_key_changes_with_every_setting_and_the_manifest():
    a = RunSpec(skill="x/wave", scene="table")
    assert run_key(a, "d1") == run_key(RunSpec(skill="x/wave", scene="table"), "d1")
    others = [a.model_copy(update=u) for u in ({"scene": "tight"}, {"time_scale": 30.0}, {"speed_class": "transit"},
                                                {"params": {"amp": 0.5}}, {"start": "turned"})]
    keys = {run_key(s, "d1") for s in others} | {run_key(a, "d2"), run_key(a, "d1")}
    assert len(keys) == len(others) + 2
    with pytest.raises(ValueError):
        RunSpec(skill="x/wave", scene="table", obstacles=[{"name": "b", "x": 9, "y": 0, "z": 1, "size": [0.1, 0.1, 0.1]}])
    with pytest.raises(ValueError):
        RunSpec(skill="x/wave", scene="table", unknown=1)
    two = [{"name": "b", "x": 0.5, "y": 0, "z": 1, "size": [0.1, 0.1, 0.1]}] * 2
    with pytest.raises(ValueError):
        RunSpec(skill="x/wave", scene="table", obstacles=two)


def test_declared_params_are_found_where_a_manifest_keeps_them_and_checked():
    m = {"params": {"gesture": "wave", "amplitude": {"min": 0.2, "max": 1.0, "default": 0.8, "step": 0.05, "unit": "",
                                                       "doc": "share of the full gesture"},
                    "tunables": {"hold_s": {"min": 0, "max": 2}, "bad": {"min": 3, "max": 1}},
                    "knots": {"shape": [2, 3], "data": "x"}}}
    got, problems = declared_params(m)
    assert set(got) == {"amplitude", "hold_s"} and got["hold_s"].default == 0
    assert len(problems) == 1 and problems[0].startswith("bad")
    vals, bad = param_values(got, {"amplitude": 0.5})
    assert vals == {"amplitude": 0.5, "hold_s": 0.0} and not bad
    assert param_values(got, {"amplitude": 1.5})[1] and param_values(got, {"nope": 1})[1]  # refused, never clipped
    assert as_args({"amplitude": 0.5}) == {"amplitude": "0.5"}
    assert declared_params({"params": {"task": "pick", "torso": True}}) == ({}, [])  # none declared: none drawn
    with pytest.raises(ValueError):
        ParamSpec(min=0, max=1, default=2)


# --- a small gesture to run -------------------------------------------------------------------------------------
def _nod_manifest(name="bench_nod", declared=None):
    """A head nod made by hand and timed under the NEAR caps (as the gesture student stage times a tape)."""
    from roplay.embodiment.profile import load_profile
    from roplay.factory.gesture import timing as T
    from roplay.factory.gesture import worlds as W
    from roplay.factory.gesture.skill import gesture_manifest
    from roplay.factory.planner.skill import PROFILE

    P = load_profile(PROFILE)
    names = list(P.groups["head"])
    neutral = W.neutral_pose()
    fps = 30.0
    t = np.arange(int(NOD_S * fps) + 1) / fps
    Q = np.array([[neutral[j] for j in names]] * len(t))
    Q[:, 1] += NOD_RAD * np.sin(np.pi * t / NOD_S) ** 2
    tape = T.build_tape(names, Q, fps, T.caps_of(P))
    m = gesture_manifest(name, tape, summary="Nod (test).", parts=["head"], neutral=neutral, job="test",
                         measures=declared, core=[2, len(tape.knots) - 3])
    # (a gesture's params are strict today: the fixture's declaration rides in its free `measures` mapping, one level
    # down in params, where the contract's reader looks too)
    return m


@pytest.fixture
def registry(tmp_path, monkeypatch):
    """A registry folder the bench reads (as $ROPLAY_BENCH_REGISTRIES names it) with the nod in it."""
    _twin_or_skip()
    from roplay.factory.planner.stages import write_manifest

    d = tmp_path / "reg"
    d.mkdir()
    write_manifest(d / "bench_nod.yaml", _nod_manifest())
    write_manifest(d / "bench_nod_params.yaml", _nod_manifest("bench_nod_params", {
        "amplitude": {"min": 0.2, "max": 1.0, "default": 1.0, "step": 0.1, "unit": "", "doc": "test parameter"}}))
    (d / "broken.yaml").write_text("name: broken\n")
    monkeypatch.setenv(catalog.ENV_REGISTRIES, f"test={d}")
    monkeypatch.setenv("ROPLAY_GESTURE_DATA", str(tmp_path / "no_gestures"))
    return d


def test_catalog_lists_every_registry_and_says_what_does_not_load(registry):
    rows = {r["id"]: r for r in catalog.skills()}
    assert {"test/bench_nod", "test/bench_nod_params", "test/broken"} <= set(rows)
    assert rows["test/broken"]["error"] and not rows["test/broken"]["runnable"]
    nod = rows["test/bench_nod"]
    assert nod["kind"] == catalog.GESTURE and nod["runnable"] and nod["params"] == {} and not nod["real_ok"]
    assert rows["test/bench_nod_params"]["params"]["amplitude"]["max"] == 1.0
    assert rows["repo/planner_pick"]["kind"] == catalog.ACTION
    s = catalog.scenes()
    assert "tight" in [w["id"] for w in s[catalog.GESTURE]] and "demo" in [k["id"] for k in s[catalog.ACTION]]
    with pytest.raises(catalog.UnknownSkill):
        catalog.find("test/../../etc")


def test_speed_info_says_what_binds_per_class(registry):
    info = catalog.skill_detail("test/bench_nod")["speed_info"]
    near = next(c for c in info["classes"] if c["name"] == "near")
    transit = next(c for c in info["classes"] if c["name"] == "transit")
    assert near["robot"] and not transit["robot"] and info["robot_class"] == "near"
    # timed under near, it is (close to) as fast as near allows; transit allows it faster
    assert near["fastest_time_scale"] == pytest.approx(info["time_scale"], rel=0.1)
    assert transit["fastest_time_scale"] < near["fastest_time_scale"] and near["binds"] in ("speed", "acc", "link")


def test_a_gesture_run_in_the_twin_streams_frames_and_says_what_happened(registry):
    from roplay.factory.bench import run as R

    msgs = []
    spec = RunSpec(skill="test/bench_nod", scene="table", obstacles=[
        {"name": "box", "x": 1.4, "y": 0.0, "z": 0.5, "size": [0.2, 0.2, 0.2]}])
    res = R.run(spec, msgs.append)
    kinds = [m["t"] for m in msgs]
    assert kinds[0] == "key" and kinds[1] == "scene" and "frames" in kinds
    scene = msgs[1]
    assert not any(b["name"].startswith(OBSTACLE_PREFIX) for b in scene["bodies"])  # the page draws the added box
    assert "table_work" in [b["name"] for b in scene["bodies"]] and len(scene["q0"]) == len(scene["names"])
    frames = [m for m in msgs if m["t"] == "frames"]
    n = sum(len(f["time"]) for f in frames)
    assert n == res["frames"] and all(len(q) == len(scene["names"]) for f in frames for q in f["q"])
    assert res["verdict"] == "pass" and res["ran"] and res["scale"] == 1.0 and not res["unsafe"]
    assert res["clearance_violations"] == 0 and res["guard"]["top_speed_rad_s"] <= res["guard"]["cap_rad_s"]
    tm = res["timing"]
    assert tm["robot_caps"] and tm["binds"] in ("speed", "acc", "link") and not tm["over"]
    # half the time scale: over the class's caps, and the skill refuses it whole before anything moves
    fast = R.run(spec.model_copy(update={"time_scale": tm["time_scale"] / 2}), lambda m: None)
    assert fast["timing"]["over"] and fast["verdict"] == "refused" and fast["guard"]["ticks"] == 0
    # a faster class plays it faster, in a twin that enforces that class (never the robot's caps)
    tr = R.run(spec.model_copy(update={"speed_class": "transit"}), lambda m: None)
    assert tr["verdict"] == "pass" and not tr["timing"]["robot_caps"] and tr["timing"]["duration_s"] < tm["duration_s"]


def test_declared_params_reach_the_skill_as_arguments(registry):
    from roplay.factory.bench import run as R

    res = R.run(RunSpec(skill="test/bench_nod_params", scene="open", params={"amplitude": 0.5}), lambda m: None)
    assert res["params"] == {"amplitude": 0.5} and res["args"] == {"amplitude": "0.5"}
    with pytest.raises(R.BenchError):
        R.run(RunSpec(skill="test/bench_nod_params", scene="open", params={"amplitude": 5.0}), lambda m: None)
    with pytest.raises(R.BenchError):
        R.run(RunSpec(skill="test/bench_nod", scene="nowhere"), lambda m: None)


def test_the_runner_answers_on_stdout_as_json_lines(registry):
    import os
    import subprocess
    import sys

    p = subprocess.run([sys.executable, "-m", "roplay.factory.bench.run"], input=json.dumps({"mode": "skills"}),
                       capture_output=True, text=True, env={**os.environ}, timeout=120, check=False)
    last = json.loads(p.stdout.strip().splitlines()[-1])
    assert last["t"] == "result" and any(s["id"] == "test/bench_nod" for s in last["skills"])
    p = subprocess.run([sys.executable, "-m", "roplay.factory.bench.run"], input=json.dumps({"mode": "skill", "id": "nope/x"}),
                       capture_output=True, text=True, timeout=120, check=False)
    assert p.returncode == 2 and json.loads(p.stdout.strip().splitlines()[-1])["t"] == "error"


def test_the_detected_scene_is_an_eyes_look_from_the_console_data_folder(registry, tmp_path):
    import yaml

    from roplay.factory.bench import run as R
    from roplay.factory.gesture import worlds as W

    stamp = "20261210_120000"
    look = tmp_path / "data" / "eyes" / stamp
    look.mkdir(parents=True)
    meas = W.table_meas("table_items").model_dump(mode="json")
    (look / "scene.yaml").write_text("# eyes_scene.py test look\n" + yaml.safe_dump(meas))
    got = catalog.looks(str(tmp_path / "data"))
    assert got[0]["stamp"] == stamp and got[0]["items"] and not got[0]["joints"]
    with pytest.raises(ValueError):
        RunSpec(skill="test/bench_nod", scene="detected")  # a detected scene names its look
    msgs = []
    res = R.run(RunSpec(skill="test/bench_nod", scene="detected", look=stamp), msgs.append, data=str(tmp_path / "data"))
    assert res["verdict"] == "pass" and msgs[1]["start"]["look"] == stamp
    assert {i["name"] for i in msgs[1]["items"]} == set(got[0]["items"])
    with pytest.raises(catalog.UnknownSkill):
        R.run(RunSpec(skill="test/bench_nod", scene="detected", look="20000101_000000"), lambda m: None,
              data=str(tmp_path / "data"))
