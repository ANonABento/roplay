"""The look's fast path without the robot: the capture subprocess surviving a GDK crash after its shot
was saved (robot day 12-05: an abort and a segfault in capture_view.py's teardown killed two looks),
the warm worker's warm-up and kept VLM check, and the work a look no longer repeats (the table
rectangle, the robot's surface points and their tree)."""

import importlib.util
import json
import stat
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _eyes_scene():
    spec = importlib.util.spec_from_file_location("eyes_scene_cap", ROOT / "scripts" / "eyes_scene.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# a stand-in for `python3 capture_view.py <out> <label> --note eyes_scene`: what it does per run is read
# from a plan file (one word per run): "crash_after" saves the shot then segfaults (12-05), "crash_before"
# segfaults with nothing saved, "ok" saves and exits 0
FAKE = r'''
import json, os, signal, sys, time
plan, counter = sys.argv[1], sys.argv[2]
out, label = sys.argv[4], sys.argv[5]
n = int(open(counter).read() or 0) if os.path.exists(counter) else 0
open(counter, "w").write(str(n + 1))
what = open(plan).read().split()[min(n, len(open(plan).read().split()) - 1)]
if what == "crash_before":
    os.kill(os.getpid(), signal.SIGSEGV)
os.makedirs(out, exist_ok=True)
open(os.path.join(out, label + "_head_color.jpg"), "wb").write(b"jpg")
open(os.path.join(out, label + "_head_depth.npy"), "wb").write(b"npy")
json.dump({"label": label, "t": time.time(), "joints": {"idx11_head_joint1": 0.0},
           "head_color": {"w": 640, "h": 400}, "head_depth": {"w": 640, "h": 400}},
          open(os.path.join(out, label + ".json"), "w"))
print("saved", label, {"head_color": "640x400"}, flush=True)
if what == "crash_after":
    os.kill(os.getpid(), signal.SIGSEGV)
'''


@pytest.fixture
def fake_capture(tmp_path, monkeypatch):
    script = tmp_path / "fake_capture.py"
    script.write_text(FAKE)
    plan, counter = tmp_path / "plan.txt", tmp_path / "runs.txt"
    py = tmp_path / "fakepy.sh"  # called as `<py> capture_view.py <out> <label> --note eyes_scene`
    py.write_text(f'#!/bin/bash\nexec {sys.executable} {script} {plan} {counter} "$@"\n')
    py.chmod(py.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("ROPLAY_CAPTURE_PY", str(py))

    def run(*whats):
        plan.write_text(" ".join(whats))
        if counter.exists():
            counter.unlink()
        return lambda: int(counter.read_text())
    return run


def test_a_capture_that_crashes_after_saving_is_kept_not_retaken(tmp_path, fake_capture):
    es = _eyes_scene()
    runs = fake_capture("crash_after")
    look = es.grab_local(tmp_path / "raw")
    assert look == tmp_path / "raw" / "look" and runs() == 1  # one process: its frames were whole
    assert es.captured(tmp_path / "raw", "look")


def test_a_capture_that_crashes_before_saving_is_retried_in_a_fresh_process(tmp_path, fake_capture):
    es = _eyes_scene()
    runs = fake_capture("crash_before", "crash_before", "ok")
    assert es.grab_local(tmp_path / "raw") == tmp_path / "raw" / "look" and runs() == 3
    runs = fake_capture("crash_before")
    with pytest.raises(SystemExit, match="capture here failed"):
        es.grab_local(tmp_path / "raw2")
    assert runs() == es.CAPTURE_TRIES


def test_captured_wants_a_whole_record_from_this_attempt(tmp_path):
    es = _eyes_scene()
    d = tmp_path
    assert not es.captured(d, "look")
    (d / "look_head_color.jpg").write_bytes(b"x")
    (d / "look_head_depth.npy").write_bytes(b"x")
    rec = {"t": time.time(), "joints": {"j": 0.0}, "head_color": {"w": 1}, "head_depth": {"w": 1}}
    (d / "look.json").write_text(json.dumps(rec))
    assert es.captured(d, "look", since=time.time() - 5)
    assert not es.captured(d, "look", since=time.time() + 60)  # an older attempt's record
    (d / "look.json").write_text(json.dumps(dict(rec, head_depth="no image")))
    assert not es.captured(d, "look")
    (d / "look.json").write_text(json.dumps(dict(rec, joints={})))
    assert not es.captured(d, "look")
    (d / "look.json").write_text('{"t": 1')  # cut short
    assert not es.captured(d, "look")


def test_capture_view_ends_before_the_gdk_teardown():
    src = (ROOT / "roplay" / "runtime" / "g2" / "capture_view.py").read_text()
    main = src[src.index("def main"):src.index("def done")]
    assert "done()" in main and "os._exit" in src and "ROPLAY_CAPTURE_RELEASE" in src
    # the sweep moved the head: it returns before done() (full teardown, as before)
    assert main.index("return  # it moved the head") < main.index("done()")
    # the record goes in last and whole (a reader takes a capture whose record is there)
    assert "os.replace(tmp" in src and "os.fsync" in src


class _Seg:
    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def encode(self, rgb):
        if self.fail:
            raise RuntimeError("no GPU")
        self.calls.append(("encode", rgb.shape))
        return {"shape": rgb.shape[:2]}

    def text(self, enc, phrase, threshold=0.3):
        self.calls.append(("text", phrase))
        return []

    def boxes(self, enc, boxes, points=None):
        self.calls.append(("boxes", len(boxes)))
        return []


def test_warm_up_calls_each_model_once_and_never_raises(monkeypatch):
    es = _eyes_scene()
    import roplay.perception.eyes.obstacles as ob

    monkeypatch.setattr(ob, "robot_points", lambda joints, step=0.02: np.zeros((0, 3)))
    seg, said = _Seg(), []
    out = es.warm_up(seg, None, log=said.append)
    assert [c[0] for c in seg.calls] == ["encode", "text", "boxes"] and seg.calls[0][1] == (400, 640, 3)
    assert "seg_s" in out and "robot_points_s" in out
    out = es.warm_up(_Seg(fail=True), None, log=said.append)
    assert "seg_s" not in out and any("segmenter call failed" in s for s in said)


def test_the_vlm_check_is_kept_while_the_vlm_answers(monkeypatch):
    es = _eyes_scene()
    asked = []
    up = {"v": object()}

    def make_vlm(kind):
        asked.append(kind)
        return (up["v"], "images") if up["v"] is not None else (None, "SKIPPED")
    monkeypatch.setattr(es, "make_vlm", make_vlm)
    v1, s1 = es.make_vlm_kept("edge")
    v2, s2 = es.make_vlm_kept("edge")
    assert v1 is v2 and asked == ["edge"] and "checked before" in s2
    monkeypatch.setattr(es, "VLM_RECHECK_S", 0.0)  # stale: checked again
    up["v"] = None
    assert es.make_vlm_kept("edge")[0] is None and asked == ["edge", "edge"]
    monkeypatch.setattr(es, "VLM_RECHECK_S", 600.0)
    es.make_vlm_kept("edge")  # a failed check isn't kept
    assert asked == ["edge", "edge", "edge"]


def test_table_rect_is_computed_once_per_view(monkeypatch):
    import roplay.perception.eyes.obstacles as ob

    calls = []
    monkeypatch.setattr(ob, "_table_rect", lambda v, square=False: calls.append(1) or {"near_x": 0.5, "far_x": 1.0})
    view = SimpleNamespace(cloud=np.zeros((5, 3)), work_surface=object(), frames=SimpleNamespace(joints={"a": 0.1}))
    r1 = ob.table_rect(view)
    r1["near_x"] = 9.0  # a caller's copy
    assert ob.table_rect(view)["near_x"] == 0.5 and len(calls) == 1
    view.cloud = np.zeros((6, 3))  # another cloud: computed again
    ob.table_rect(view)
    view.frames.joints = {"a": 0.2}
    ob.table_rect(view)
    assert len(calls) == 3


def test_robot_points_and_tree_once_per_joints(monkeypatch):
    import roplay.perception.eyes.obstacles as ob

    calls = []
    monkeypatch.setattr(ob, "_rp_key", lambda joints, step: (step, tuple(sorted(joints.items()))))
    monkeypatch.setattr(ob, "_robot_points", lambda joints, step=0.02: calls.append(dict(joints))
                        or np.random.default_rng(len(calls)).random((50, 3)))
    monkeypatch.setattr(ob, "_LAST_RP", {})
    a = ob.robot_points({"j": 0.1})
    t = ob.robot_tree({"j": 0.1})
    assert ob.robot_points({"j": 0.1}) is a and ob.robot_tree({"j": 0.1}) is t and len(calls) == 1
    assert t.n == 50
    b = ob.robot_points({"j": 0.2})
    assert b is not a and ob.robot_tree({"j": 0.2}) is not t and len(calls) == 2
    # a look with side views: the look ahead's joints and each side look's, in turn -- the look ahead's kept
    ob.robot_tree({"j": 0.25})
    assert ob.robot_tree({"j": 0.1}) is t and ob.robot_points({"j": 0.2}) is b and len(calls) == 3
    for k in range(ob.RP_KEEP + 1):  # but only the last RP_KEEP
        ob.robot_points({"j": 1.0 + k})
    assert len(ob._LAST_RP) == ob.RP_KEEP and ob.robot_points({"j": 0.1}) is not a
    monkeypatch.setattr(ob, "_robot_points", lambda joints, step=0.02: np.zeros((0, 3)))
    assert ob.robot_tree({"j": 0.3}) is None


def test_the_robot_model_stands_on_the_floor_in_the_eyes():
    """The model's world is the floor frame (wheels at z = 0, base_link at base_z): the robot's surface points
    must not get base_z added again -- the robot stood 41 mm too high and things just above a hand were
    taken as the hand (from g2-review-fixes 01fbe1b)."""
    pytest.importorskip("mujoco")
    import roplay.perception.eyes.obstacles as ob
    from roplay.perception.eyes.scene import _Robot

    p = ob._robot_points({})
    assert len(p) and abs(float(p[:, 2].min())) < 0.005, p[:, 2].min()
    assert _Robot.get().base_z > 0.02  # (so the old offset would have failed the line above)


def test_the_head_view_is_the_depth_camera_without_its_unread_borders():
    """The view the rehearsal's gate trusts as seen: the depth camera's pose and intrinsics, less the image
    borders where the registered depth read nothing (up to 10 % a side; a bigger hole is the scene)."""
    import roplay.perception.eyes.obstacles as ob

    h, w = 480, 640
    depth = np.ones((h, w), np.float32)
    depth[:, :12] = 0  # columns each side with no depth
    depth[:, -15:] = 0
    depth[:1] = 0  # the top row, the bottom 5
    depth[-5:] = 0
    depth[100:300, 200:400] = 0  # a hole in the middle: not a border
    T = np.eye(4)
    T[:3, 3] = (0.1, 0.0, 1.4)
    frames = SimpleNamespace(color=np.zeros((h, w, 3), np.uint8), joints={"j": 0.2}, depth_median=lambda: depth)
    view = SimpleNamespace(depth_cam=SimpleNamespace(T=T, intrinsics=(600.0, 601.0, 320.0, 240.0)),
                           T_color=np.eye(4), frames=frames)
    v = ob.head_view(view)
    assert tuple(v.size) == (w - 27, h - 6) and tuple(v.intrinsics) == (600.0, 601.0, 308.0, 239.0)
    assert np.allclose(np.asarray(v.T), T)
    depth[:, : w // 2] = 0  # half the image unread: a hole in the scene -- the view loses at most 10 % a side
    assert ob.head_view(view).size[0] == (w - 15) - int(0.1 * w)


# --- the side sweep (eyes_scene.py --sweep): the head turns for side shots while the look is processed -----------
# a stand-in for `python3 capture_view.py <out> side --note eyes_scene --sweep=<yaws> --sweep-only`: after `delay` s
# per yaw it saves <label>_yaw<yaw:+.2f> as capture_view's head_sweep names them; argv kept in <out>/argv.json
FAKE_SWEEP = r'''
import json, os, sys, time
delay = float(sys.argv[1])
args = sys.argv[3:]
out, label = args[0], args[1]
os.makedirs(out, exist_ok=True)
json.dump(args, open(os.path.join(out, "argv.json"), "w"))
yaws = [float(y) for y in next(a for a in args if a.startswith("--sweep=")).split("=", 1)[1].split(",")]
for y in yaws:
    time.sleep(delay)
    lb = f"{label}_yaw{y:+.2f}"
    open(os.path.join(out, lb + "_head_color.jpg"), "wb").write(b"jpg")
    open(os.path.join(out, lb + "_head_depth.npy"), "wb").write(b"npy")
    json.dump({"label": lb, "t": time.time(), "joints": {"idx11_head_joint1": y},
               "head_color": {"w": 640, "h": 400}, "head_depth": {"w": 640, "h": 400}},
              open(os.path.join(out, lb + ".json"), "w"))
    print("saved", lb, flush=True)
'''


@pytest.fixture
def fake_sweep(tmp_path, monkeypatch):
    script = tmp_path / "fake_sweep.py"
    script.write_text(FAKE_SWEEP)

    def use(delay=0.0):
        py = tmp_path / f"fakesweep_{delay}.sh"
        py.write_text(f'#!/bin/bash\nexec {sys.executable} {script} {delay} "$@"\n')
        py.chmod(py.stat().st_mode | stat.S_IEXEC)
        monkeypatch.setenv("ROPLAY_CAPTURE_PY", str(py))
    return use


def test_the_side_sweep_runs_beside_the_look_and_its_shots_join_as_side_looks(tmp_path, fake_sweep):
    es = _eyes_scene()
    fake_sweep(0.05)
    p, since = es.sweep_local(tmp_path / "raw", "0.6,-0.6")
    assert p.poll() is None or p.returncode == 0  # started, not waited for: the look goes on meanwhile
    shots, note = es.sweep_finish(p, tmp_path / "raw", since, wait_s=10)
    assert [s.name for s in shots] == ["side_yaw+0.60", "side_yaw-0.60"] and "2 shot(s)" in note
    argv = json.loads((tmp_path / "raw" / "argv.json").read_text())
    assert "--sweep=0.6,-0.6" in argv and "--sweep-only" in argv  # no second shot ahead: the look ahead was just taken
    # an old sweep's shots in the folder are not this sweep's
    assert es.sweep_shots(tmp_path / "raw", time.time() + 60) == []


def test_a_slow_sweep_is_not_killed_and_the_look_uses_what_it_has(tmp_path, fake_sweep):
    """Killed mid-move the head would stay turned: a sweep past the wait is left to bring the head back itself."""
    es = _eyes_scene()
    fake_sweep(1.0)
    p, since = es.sweep_local(tmp_path / "raw", "0.6,-0.6")
    try:
        shots, note = es.sweep_finish(p, tmp_path / "raw", since, wait_s=0.2)
        assert shots == [] and "still running" in note and p.poll() is None
    finally:
        p.communicate(timeout=10)
    assert p.returncode == 0 and len(es.sweep_shots(tmp_path / "raw", since)) == 2


def test_the_look_takes_each_side_shot_as_it_lands_and_does_not_wait_for_the_head_back(tmp_path, monkeypatch):
    """12-11: the look waited for the sweep process to exit (the head back: ~0.6 rad at the 0.3 rad/s peak, ~4-5 s)
    before building the side scenes. Now each shot is handed on as it lands, and the wait ends with the last one."""
    es = _eyes_scene()
    raw = tmp_path / "raw"
    raw.mkdir()
    # the stand-in sweep: shots after 0.1 s each, then a slow 'head back' (sleeps 3 s before exiting)
    slow = tmp_path / "slow_back.py"
    slow.write_text(FAKE_SWEEP + "\ntime.sleep(3.0)\n")
    py = tmp_path / "slowback.sh"
    py.write_text(f'#!/bin/bash\nexec {sys.executable} {slow} 0.1 "$@"\n')
    py.chmod(py.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("ROPLAY_CAPTURE_PY", str(py))
    p, since = es.sweep_local(raw, "0.6,-0.6")
    try:
        got = []
        t0 = time.time()
        shots, note = es.sweep_finish(p, raw, since, wait_s=10, n=2, on_shot=lambda s: got.append((s.name, time.time())))
        took = time.time() - t0
        assert [s.name for s in shots] == ["side_yaw+0.60", "side_yaw-0.60"] and [g[0] for g in got] == [s.name for s in shots]
        assert took < 2.5 and p.poll() is None and "on its way back" in note  # the head still turning: not waited for
        assert got[0][1] < got[1][1] - 0.05  # the first shot handed on before the second landed
    finally:
        p.communicate(timeout=10)


FAKE_GRAB_SWEEP = r'''
import json, os, sys, time
delay, back, plan = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
args = sys.argv[5:]
out, label = args[0], args[1]
os.makedirs(out, exist_ok=True)
json.dump(args, open(os.path.join(out, "argv.json"), "w"))
runs = os.path.join(out, "runs.txt")
n = int(open(runs).read()) if os.path.exists(runs) else 0
open(runs, "w").write(str(n + 1))
if n < int(plan):  # dies before the shot ahead
    sys.exit(139)
side = args[args.index("--side-label") + 1] if "--side-label" in args else label
def shot(lb, y):
    open(os.path.join(out, lb + "_head_color.jpg"), "wb").write(b"jpg")
    open(os.path.join(out, lb + "_head_depth.npy"), "wb").write(b"npy")
    json.dump({"label": lb, "t": time.time(), "joints": {"idx11_head_joint1": y},
               "head_color": {"w": 640, "h": 400}, "head_depth": {"w": 640, "h": 400}},
              open(os.path.join(out, lb + ".json"), "w"))
    print("saved", lb, flush=True)
shot(label, 0.0)
for y in [float(v) for v in next(a for a in args if a.startswith("--sweep=")).split("=", 1)[1].split(",")]:
    time.sleep(delay)
    shot(f"{side}_yaw{y:+.2f}", y)
time.sleep(back)
print("head back", flush=True)
'''


def _fake_grab_sweep(tmp_path, monkeypatch, delay, back, die_first=0):
    script = tmp_path / "fake_grab_sweep.py"
    script.write_text(FAKE_GRAB_SWEEP)
    py = tmp_path / "fakegs.sh"
    py.write_text(f'#!/bin/bash\nexec {sys.executable} {script} {delay} {back} {die_first} "$@"\n')
    py.chmod(py.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("ROPLAY_CAPTURE_PY", str(py))


def test_the_shot_ahead_and_the_sweep_are_one_capture_process_and_the_look_goes_on_at_the_shot(tmp_path, monkeypatch):
    """12-11: one GDK start for the shot ahead and the sweep (the sweep's own process started ~2.5 s later); the look
    has its frame as soon as the shot ahead is whole, the side shots land while it works, and it doesn't wait for
    the head to come back (the head-moving record does: motion_gate.wait_head)."""
    es = _eyes_scene()
    _fake_grab_sweep(tmp_path, monkeypatch, delay=0.3, back=3.0, die_first=1)
    raw = tmp_path / "raw"
    t0 = time.time()
    look, p, since = es.grab_sweep_local(raw, "0.6,-0.6")
    assert look == raw / "look" and time.time() - t0 < 2.0 and p.poll() is None  # one retry, then the shot
    argv = json.loads((raw / "argv.json").read_text())
    assert "--sweep=0.6,-0.6" in argv and "--sweep-only" not in argv and argv[argv.index("--side-label") + 1] == "side"
    shots, note = es.sweep_finish(p, raw, since, wait_s=10, n=2)
    assert [s.name for s in shots] == ["side_yaw+0.60", "side_yaw-0.60"] and "on its way back" in note
    assert p.poll() is None and time.time() - t0 < 3.0  # the head still coming back: not waited for
    p.wait(10)
    assert "head back" in (raw / es.SWEEP_LOG).read_text()  # its output in a file: it outlives the look


def test_capture_view_can_sweep_without_a_second_shot_ahead():
    src = (ROOT / "roplay" / "runtime" / "g2" / "capture_view.py").read_text()
    main = src[src.index("def main"):src.index("def done")]
    assert "--sweep-only" in main and "if not args.sweep_only:" in main
    es = _eyes_scene()
    assert "--sweep" in es.REQUEST_FLAGS  # the warm worker takes it per look


def test_the_session_sweeps_unless_switched_off_and_never_on_an_aimed_look(monkeypatch):
    from roplay.runtime.g2 import eyes_look as el

    monkeypatch.delenv("ROPLAY_EYES_SWEEP", raising=False)
    assert el.sweep_yaws() == el.SWEEP_YAWS  # on by default since 12-10 (robot-checked)
    monkeypatch.setenv("ROPLAY_EYES_SWEEP", "0")
    assert el.sweep_yaws() is None and el.capture_flags(None, None, el.sweep_yaws()) == []
    assert el.sweep_yaws("1") == el.SWEEP_YAWS
    assert el.sweep_yaws("0.5, -0.5") == "0.500,-0.500"
    assert el.sweep_yaws("left") is None and el.sweep_yaws("2.0,-0.6") is None and el.sweep_yaws("0") is None
    assert el.capture_flags(None, None, "0.6,-0.6") == ["--sweep=0.6,-0.6"]
    assert el.capture_flags((0.3, 0.5), None, "0.6,-0.6") == ["--aim=0.3000,0.5000"]  # a closer look keeps the views
    monkeypatch.setenv("ROPLAY_EYES_SWEEP", "1")
    assert el.capture_flags(None, None, el.sweep_yaws()) == [f"--sweep={el.SWEEP_YAWS}"]


def test_a_looker_with_its_own_env_takes_the_sweep_from_it(monkeypatch):
    """12-11: the console's LOOK NOW gives EyesProcess env ROPLAY_EYES_SWEEP=0 (the head stays: nothing moves, the
    gate isn't asked), but look() read the console's own os.environ (default on) and passed --sweep anyway."""
    from roplay.runtime.g2 import eyes_look as el

    cmds = []

    class P:
        returncode = 2

        def __init__(self, cmd, **kw):
            cmds.append(cmd)

        def communicate(self, timeout=None):
            return "NOT CHOSEN (nothing matches): ask the person.\n", None

        def poll(self):
            return 2

    monkeypatch.setattr(el.subprocess, "Popen", P)
    monkeypatch.setattr(el, "data_dir", lambda: Path(__import__("tempfile").mkdtemp()))
    monkeypatch.setenv("ROPLAY_EYES_SWEEP", "1")
    el.EyesProcess(python="py", script="s.py", env={"ROPLAY_EYES_SWEEP": "0"}).look("the cube")
    el.EyesProcess(python="py", script="s.py").look("the cube")  # no env of its own: the process's (on)
    assert not any(c.startswith("--sweep") for c in cmds[0])
    assert f"--sweep={el.SWEEP_YAWS}" in cmds[1]
