"""The closer look before a pick (roplay/runtime/g2/closer_look.py): when, where the head looks, how a closer look is
folded into the first, its bound and timing, the session's hook, and the eyes' plumbing for it. TWIN / offline only."""

import json
import math
import threading
import time
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
from roplay.sim.g2_model import G2_SRC, OUT_DIR  # noqa: E402

pytestmark = pytest.mark.skipif(not (G2_SRC.exists() or (OUT_DIR / "g2.xml").exists()), reason="no twin model")

ROOT = Path(__file__).resolve().parents[1]
CAN_69 = ROOT / "data" / "robot" / "a1" / "can_1208_155643" / "scene.yaml"  # the 12-08 red can at 69 cm


@pytest.fixture(scope="module")
def model_profile():
    from roplay.embodiment.profile import load_profile
    from roplay.sim.robot import SimRobot

    return SimRobot(sensor_noise=False).m, load_profile("agibot_g2_omnipicker")


def _item(shape="cylinder", dims=(0.0315, 0.12), spread=0.0179, x=0.69, y=-0.157, name="obj_8"):
    from roplay.sim.tabletop import ItemMeas

    return ItemMeas(name=name, kind="thing", shape=shape, dims=list(dims), x=x, y=y, mass=0.3,
                    pose_std=None if spread is None else [spread, 0.0 if shape == "cylinder" else 0.08])


# --- when ------------------------------------------------------------------------------------------------------
def test_the_tolerance_comes_from_the_finger_fit(model_profile):
    """The 12-08 can: the grip takes ~9 mm (level side grip, the fit's own back-out rule; ~12 mm before the 12-11 hold
    line, which keeps a can deep in the hand instead of backing it out toward the tips: docs/research/can_slip_1211.md),
    above the eyes' 8 mm floor and below the 15-18 mm the robot's eyes gave -> a closer look. Tighter spread: none
    needed."""
    from roplay.motion.fingers import calibration, finger_profile, fit_grip, item_points, side_clearance
    from roplay.motion.stance import FIT_BACK_PREFER
    from roplay.runtime.g2 import closer_look as cl

    m, P = model_profile
    it = _item()
    tol = cl.spread_tolerance(m, P, it)
    assert 0.008 < tol < 0.015, tol
    # it is the fit's own edge: at the tolerance the grip sits within FIT_BACK_PREFER of where it does at no spread,
    # 1 mm past it it doesn't (or doesn't fit at all)
    fp = finger_profile(m, P, "right")
    pts = item_points((0, 0, 0), (0.063, 0.063, 0.12), None) @ cl._level_rotation()
    f0, _ = fit_grip(fp, pts, side_clearance(P, None))
    f, _ = fit_grip(fp, pts, side_clearance(P, tol))
    assert f is not None and f.back_m <= f0.back_m + FIT_BACK_PREFER + 1e-9
    f2, _ = fit_grip(fp, pts, side_clearance(P, tol + 0.001))
    assert f2 is None or f2.back_m > f0.back_m + FIT_BACK_PREFER
    assert calibration()["sigma_k"] == 2.0  # (what the fit keeps: 2 sigma a side)

    from roplay.sim.tabletop import BinMeas, TableMeas, TabletopMeas

    meas = TabletopMeas(table=TableMeas(near_x=0.55, height=0.76, depth=0.7, length=1.6),
                        bin=BinMeas(x=1.0, y=0.0, size=(0.3, 0.2, 0.1)), items=[it])
    nd = cl.need(meas, "obj_8", m, P)
    assert nd["need"] and nd["tol"] == pytest.approx(tol, abs=1e-4) and nd["floor"] == 0.007  # (a cylinder: 12-11 mat)
    meas.items[0].pose_std = [tol - 0.0002, 0.0]  # (a spread just under what the grip takes: 0.009 before the 12-11 hold line)
    assert not cl.need(meas, "obj_8", m, P)["need"]


def test_no_closer_look_where_it_cant_help(model_profile):
    """An 88 mm cube: even its tightest grip can't take the eyes' floor (5 mm for a box, measured 12-11) -> no
    look (the planner as before); no spread at all -> no look. (Under 12-03's 8 mm floor this was a 74 mm cube; its
    ~7.7 mm tolerance is now above the box floor, so a closer look can help it.)"""
    from roplay.runtime.g2 import closer_look as cl
    from roplay.sim.tabletop import BinMeas, TableMeas, TabletopMeas

    m, P = model_profile
    cube = _item("box", (0.088, 0.088, 0.088), 0.016, name="cube")
    meas = TabletopMeas(table=TableMeas(near_x=0.55, height=0.76, depth=0.7, length=1.6),
                        bin=BinMeas(x=1.0, y=0.0, size=(0.3, 0.2, 0.1)), items=[cube, _item(spread=None)])
    nd = cl.need(meas, "cube", m, P)
    assert not nd["need"] and (nd["tol"] is None or nd["tol"] < nd["floor"]), nd
    assert not cl.need(meas, "obj_8", m, P)["need"]


# --- where -----------------------------------------------------------------------------------------------------
def test_the_head_aims_at_the_item_within_its_safe_ranges():
    from roplay.perception.eyes.scene import PROFILE, _Robot
    from roplay.runtime.g2 import closer_look as cl
    from roplay.sim.tabletop import load

    meas = load(CAN_69)
    j = dict(meas.views[0].joints)
    it = meas.item("obj_8")
    tgt = cl.item_centre(meas, it)
    aim = cl.head_aim(j, tgt)
    R = _Robot.get(PROFILE)
    for name, v in zip(cl.HEAD, (aim["yaw"], aim["pitch"])):
        lo, hi = R.P.safe_range(name)
        assert lo - 1e-9 <= v <= hi + 1e-9
    assert aim["yaw"] < -0.1  # the can is on the robot's right
    # (pitch is at its safe limit here: what is left off-centre is said)
    j2 = dict(j, idx11_head_joint1=aim["yaw"], idx13_head_joint3=aim["pitch"])
    T = R.to_floor(R.geo.pose("head_color", j2))
    d = (tgt - T[:3, 3]) / np.linalg.norm(tgt - T[:3, 3])
    assert math.degrees(math.acos(float(d @ T[:3, 2]))) == pytest.approx(aim["off_deg"], abs=0.5)
    # a target the head can centre: centred
    j3 = dict(j, idx13_head_joint3=0.2)
    T0 = R.to_floor(R.geo.pose("head_color", j))
    easy = T0[:3, 3] + 0.8 * T0[:3, 2] + np.array([0.0, -0.05, 0.0])
    assert cl.head_aim(j3, easy)["off_deg"] < 0.5


# --- folding it in ---------------------------------------------------------------------------------------------
def _meas(items):
    from roplay.sim.tabletop import BinMeas, TableMeas, TabletopMeas

    return TabletopMeas(table=TableMeas(near_x=0.55, height=0.76, depth=0.7, length=1.6),
                        bin=BinMeas(x=1.0, y=0.0, size=(0.3, 0.2, 0.1)), items=list(items))


def test_merge_takes_the_surer_same_shape_and_keeps_the_rest():
    from roplay.runtime.g2 import closer_look as cl

    other = _item("box", (0.07, 0.07, 0.07), 0.016, x=0.78, y=0.06, name="obj_5")
    first = _meas([_item(), other])
    closer = _meas([_item(dims=(0.030, 0.121), spread=0.009, x=0.692, y=-0.155, name="obj_2"),
                    _item("box", (0.07, 0.07, 0.07), 0.009, x=0.78, y=0.06, name="obj_1")])
    out, rep = cl.merge(first, closer, "obj_8")
    assert rep["why"] == "merged" and rep["matched"] == "obj_2"
    it = out.item("obj_8")
    assert (it.x, it.y, it.dims, it.pose_std) == (0.692, -0.155, [0.030, 0.121], [0.009, 0.0])
    assert out.item("obj_5") == first.item("obj_5")  # only the asked item changes
    assert first.item("obj_8").pose_std == [0.0179, 0.0]  # (the first look itself untouched)


@pytest.mark.parametrize("closer,why", [
    (_item("box", (0.055, 0.054, 0.12), 0.013, name="obj_2"), "reads a box"),  # 12-08 twin, the 69 cm can (findings)
    (_item(spread=0.019, name="obj_2"), "no surer"),
    (_item(spread=0.009, x=0.80, name="obj_2"), "mm off"),
])
def test_merge_keeps_the_first_look_when_the_closer_one_is_no_help(closer, why):
    from roplay.runtime.g2 import closer_look as cl

    first = _meas([_item()])
    out, rep = cl.merge(first, _meas([closer]), "obj_8")
    assert why in rep["why"] and out.item("obj_8") == first.item("obj_8")


class _FakeEyes:
    """A look that writes the closer scene (the first, the item surer) after `delay` s; records what it was asked."""

    def __init__(self, root: Path, first: Path, item: str, spread=0.009, delay=0.0):
        self.root, self.first, self.item, self.spread, self.delay = root, first, item, spread, delay
        self.asked = []

    def look(self, phrase, aim=None, frames=None, timeout_s=None, sweep=None):
        import yaml

        from roplay.runtime.g2.eyes_look import LookResult
        from roplay.sim.tabletop import load

        self.asked.append(dict(phrase=phrase, aim=aim, frames=frames, timeout_s=timeout_s, sweep=sweep))
        time.sleep(self.delay)
        m = load(self.first)
        m.item(self.item).pose_std = [self.spread, 0.0]
        m.item(self.item).x += 0.003
        d = self.root / "closer"
        d.mkdir(parents=True, exist_ok=True)
        (d / "scene.yaml").write_text(yaml.safe_dump(m.model_dump(), sort_keys=False))
        return LookResult("chosen", phrase, scene=str(d / "scene.yaml"), chosen=self.item, secs=self.delay)


def _first_look(tmp_path) -> Path:
    import shutil

    d = tmp_path / "20261208_160000"
    (d / "raw").mkdir(parents=True)
    shutil.copy(CAN_69, d / "scene.yaml")
    (d / "raw" / "look.json").write_text(json.dumps({"t": 1765209600.0}))
    return d / "scene.yaml"


def test_take_merges_beside_the_first_look_bounded_and_timed(tmp_path, model_profile):
    from roplay.runtime.g2 import closer_look as cl
    from roplay.runtime.g2.freshlook import capture_time
    from roplay.sim.tabletop import load

    m, P = model_profile
    first = _first_look(tmp_path)
    eyes = _FakeEyes(tmp_path, first, "obj_8")
    rep = cl.take(eyes, str(first), "obj_8", "the red can", m, P, look_s=8.0, aim_ok=True)
    assert rep["took"] and rep["why"] == "merged"
    assert Path(rep["scene"]).parent == first.parent  # beside the first: its capture time is the first look's
    assert capture_time(rep["scene"]) == capture_time(str(first)) == 1765209600.0
    assert load(rep["scene"]).item("obj_8").pose_std == [0.009, 0.0]
    a = eyes.asked[0]
    assert a["frames"] == cl.FRAMES and a["aim"] == (rep["aim"]["yaw"], rep["aim"]["pitch"])
    assert a["sweep"] is False  # no second side sweep (12-11): the merge keeps the first look's views
    # bounded: SLOW_LOOK_X x a look's time + the head there and back at its speed cap (+ settling)
    from roplay.voice.table_live import SLOW_LOOK_X

    head = 2 * (rep["aim"]["move_rad"] / cl.HEAD_VEL_RAD_S + cl.HEAD_SETTLE_S)
    assert a["timeout_s"] == pytest.approx(SLOW_LOOK_X * 8.0 + head, abs=0.06)
    assert rep["secs"] >= 0.0 and rep["budget_s"] == round(a["timeout_s"], 1)
    # no aim (the real robot's default): the same head, nothing moves; the bound has no head time
    eyes2 = _FakeEyes(tmp_path, first, "obj_8")
    rep2 = cl.take(eyes2, str(first), "obj_8", "the red can", m, P, look_s=8.0, aim_ok=False)
    assert eyes2.asked[0]["aim"] is None and eyes2.asked[0]["timeout_s"] == pytest.approx(SLOW_LOOK_X * 8.0)
    assert rep2["aim"] is None


def test_a_slow_closer_look_says_a_short_line_once(tmp_path, model_profile):
    from roplay.runtime.g2 import closer_look as cl

    m, P = model_profile
    first = _first_look(tmp_path)
    said = []
    cl.take(_FakeEyes(tmp_path, first, "obj_8", delay=0.4), str(first), "obj_8", "the red can", m, P, look_s=0.1,
            aim_ok=False, say=said.append)
    assert said == [cl.CLOSER_LINE]
    said.clear()
    cl.take(_FakeEyes(tmp_path, first, "obj_8"), str(first), "obj_8", "the red can", m, P, look_s=5.0,
            aim_ok=False, say=said.append)
    assert said == []


def test_a_failed_closer_look_leaves_the_first(tmp_path, model_profile):
    from roplay.runtime.g2 import closer_look as cl
    from roplay.runtime.g2.eyes_look import LookResult

    m, P = model_profile
    first = _first_look(tmp_path)

    class Broken:
        def look(self, phrase, **k):
            return LookResult("error", phrase, why="the eyes took over 20 s")

    rep = cl.take(Broken(), str(first), "obj_8", "the red can", m, P, aim_ok=False)
    assert rep["took"] and rep["scene"] == str(first) and "took over" in rep["why"]


def test_off_switch(tmp_path, model_profile, monkeypatch):
    from roplay.runtime.g2 import closer_look as cl

    m, P = model_profile
    monkeypatch.setattr(cl, "ENABLED", False)
    first = _first_look(tmp_path)
    eyes = _FakeEyes(tmp_path, first, "obj_8")
    rep = cl.take(eyes, str(first), "obj_8", "the red can", m, P)
    assert not rep["took"] and rep["scene"] == str(first) and not eyes.asked


# --- the session's hook ------------------------------------------------------------------------------------------
def test_the_session_takes_it_before_adopting_the_look(tmp_path, model_profile):
    """TableLive._closer_look (real arm): the look's scene becomes the merged one; the record and the session's
    out say what happened; the aim only with $ROPLAY_CLOSER_AIM=1."""
    from types import SimpleNamespace

    from roplay.runtime.g2 import closer_look as cl
    from roplay.runtime.g2.eyes_look import LookResult
    from roplay.voice.table_live import TableLive

    m, P = model_profile
    first = _first_look(tmp_path)
    t = TableLive.__new__(TableLive)
    t.real, t.eyes, t.look_secs, t.out, t.t0 = True, _FakeEyes(tmp_path, first, "obj_8"), [], {}, time.time()
    t._eyes_lock = threading.Lock()
    t._say = lambda line: None
    t.skills = SimpleNamespace(gp=SimpleNamespace(m=m, arms=["right"]), P=P)
    res = LookResult("chosen", "the red can", scene=str(first), chosen="obj_8", secs=9.0)
    rec = {}
    t._closer_look(res, "the red can", rec)
    assert res.scene.endswith("scene_closer.yaml") and rec["first_scene"] == str(first)
    assert rec["closer"]["took"] and t.out["closer_looks"][0]["item"] == "obj_8"
    assert t.eyes.asked[0]["aim"] is None if not cl.AIM_REAL else t.eyes.asked[0]["aim"] is not None
    # the twin arm plans on the twin's own items: nothing to do
    t.real = False
    res2 = LookResult("chosen", "the red can", scene=str(first), chosen="obj_8", secs=9.0)
    t._closer_look(res2, "the red can", {})
    assert res2.scene == str(first)


# --- the eyes' plumbing -------------------------------------------------------------------------------------------
def test_capture_flags_reach_the_capture():
    import importlib.util

    from roplay.runtime.g2.eyes_look import capture_flags

    assert capture_flags() == [] and capture_flags(frames=1) == []
    assert capture_flags((-0.3312, 0.4886), 9) == ["--aim=-0.3312,0.4886", "--frames", "9"]
    spec = importlib.util.spec_from_file_location("eyes_scene_t", ROOT / "scripts" / "eyes_scene.py")
    es = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(es)
    a = es.parser().parse_args(["--local"] + capture_flags((-0.3312, 0.4886), 9) + ["the red can"])
    assert a.aim == "-0.3312,0.4886" and a.frames == 9 and a.args == ["the red can"]
    assert es.capture_args(a.aim, a.frames) == " --aim=-0.3312,0.4886 --frames 9"
    assert es.capture_args() == ""
    # + the side sweep (12-10); + the first look's side shots and where it is written (12-11)
    assert set(es.REQUEST_FLAGS) == {"--aim", "--frames", "--sweep", "--side", "--out"}
    a = es.parser().parse_args(["--local"] + capture_flags(None, None, "0.6,-0.6") + ["the red can"])
    assert a.sweep == "0.6,-0.6" and a.args == ["the red can"]
    a = es.parser().parse_args(["--local", "--side=/l/side_yaw+0.60", "--side=/l/side_yaw-0.60", "--out=/o", "the can"])
    assert a.side == ["/l/side_yaw+0.60", "/l/side_yaw-0.60"] and a.out == "/o" and a.args == ["the can"]


def test_twin_look_takes_several_depth_frames():
    from roplay.perception.eyes.twin import look_pose, twin_look
    from roplay.sim.tabletop import load

    meas = load(CAN_69)
    _, fr = twin_look(meas, look_pose(), frames=3)
    assert len(fr.depths) == 3
    assert not np.array_equal(fr.depths[0], fr.depths[1])  # each its own sensor noise
    assert fr.depth_median().shape == fr.depths[0].shape


FAKE_EYES = '''
import json, os, sys
sys.path.insert(0, os.environ["REPO"])
OUT = os.environ["FAKE_OUT"]

def look(tag, what):
    d = os.path.join(OUT, tag)
    os.makedirs(d, exist_ok=True)
    json.dump(what, open(os.path.join(d, "asked.json"), "w"))
    open(os.path.join(d, "scene.yaml"), "w").write("items: []\\n")
    return 0, "scene: " + os.path.join(d, "scene.yaml") + "\\n"

if "--serve" in sys.argv:
    from roplay.runtime.g2.eyes_server import serve
    k = sys.argv.index("--serve")
    serve(sys.argv[k + 1], lambda req: look("served", req), flags=sys.argv[1:k] + sys.argv[k + 2:], idle_s=20)
else:
    rc, out = look("oneshot", sys.argv[1:])
    print(out)
    sys.exit(rc)
'''


@pytest.mark.parametrize("served", [True, False])
def test_the_eyes_process_passes_a_closer_looks_capture_and_bound(tmp_path, monkeypatch, served):
    """EyesProcess.look(aim, frames, timeout_s): the warm worker gets them as the request's `more` (eyes_scene.py
    appends them to its flags, REQUEST_FLAGS only), a one-shot look as flags before the phrase."""
    import os
    import sys
    import tempfile

    from roplay.runtime.g2.eyes_look import EyesProcess, capture_flags

    script = tmp_path / "fake_eyes.py"
    script.write_text(FAKE_EYES)
    monkeypatch.setenv("FAKE_OUT", str(tmp_path))
    monkeypatch.setenv("REPO", str(ROOT))
    sock = os.path.join(tempfile.mkdtemp(prefix="rpc"), "w.sock") if served else None
    e = EyesProcess(python=sys.executable, script=str(script), server=sock, timeout_s=30)
    try:
        r = e.look("the red can", aim=(-0.29, 0.49), frames=9, timeout_s=12.0)
    finally:
        if served:
            e.stop_worker()
    asked = json.loads((tmp_path / ("served" if served else "oneshot") / "asked.json").read_text())
    want = capture_flags((-0.29, 0.49), 9)
    if served:
        assert asked["more"] == want and asked["phrase"] == "the red can" and e.served == 1
    else:
        assert asked[-len(want) - 1:] == want + ["the red can"]
    assert r.scene and r.scene.endswith("scene.yaml")
