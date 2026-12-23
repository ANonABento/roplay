"""The cycle-time cuts of 12-21 (docs/research/cycle_time_1221.md "Cuts, 12-21"): every one default OFF and exactly as
before when off; on, each does only what it says. Quick: no rehearsal or bench run here (the bench is
scripts/analysis/cycle_time_bench.py)."""

import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from roplay.runtime.g2 import ready_plans as rp
from roplay.sim.tabletop import TabletopMeas

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "data" / "bench" / "three_twin_scenes_1206" / "demo_table_0.json"
FLAGS = ("ROPLAY_NEAR_ACCEL", "ROPLAY_APPROACH_ACCEL", "ROPLAY_NEXT_AHEAD", "ROPLAY_FAST_WAITS", "ROPLAY_EARLY_LOOK")


@pytest.fixture(autouse=True)
def _flags_off(monkeypatch):
    for k in FLAGS:
        monkeypatch.delenv(k, raising=False)


def _meas() -> TabletopMeas:
    return TabletopMeas.model_validate(json.loads(SCENE.read_text())["meas"])


def _with(meas, name, **kw):
    return meas.model_copy(update={"items": [it.model_copy(update=kw) if it.name == name else it for it in meas.items]})


# -- P1 / P2: the acceleration settings -------------------------------------------------------------------------------
def test_accel_settings_default_off_and_bounded(monkeypatch):
    import yaml

    from roplay.embodiment.profile import ROBOT_CONFIG_DIR, EmbodimentProfile, load_profile

    name = "agibot_g2_omnipicker"
    raw = EmbodimentProfile.model_validate(yaml.safe_load((ROBOT_CONFIG_DIR / f"{name}.yaml").read_text()))
    assert load_profile(name).model_dump() == raw.model_dump()  # off: the file, byte for byte
    monkeypatch.setenv("ROPLAY_NEAR_ACCEL", "2.0")
    p = load_profile(name)
    assert p.speed_classes.near_accel_rad_s2 == 2.0
    assert p.speed_classes.approach.accel_rad_s2 == raw.speed_classes.approach.accel_rad_s2  # P1 alone: NEAR only
    assert p.speed_classes.transit == raw.speed_classes.transit and p.control == raw.control
    assert p.speed_caps == raw.speed_caps  # the link limit, the stop model: untouched
    monkeypatch.setenv("ROPLAY_APPROACH_ACCEL", "2")
    assert load_profile(name).speed_classes.approach.accel_rad_s2 == 2.0
    for bad in ("0", "-1", "2.5", "fast"):  # above the transit class's 2.0, or not a number: loud
        monkeypatch.setenv("ROPLAY_NEAR_ACCEL", bad)
        with pytest.raises(ValueError):
            load_profile(name)


def test_near_timing_runs_the_near_accel(monkeypatch):
    from roplay.embodiment.profile import load_profile
    from roplay.robot import speed_policy

    p0 = load_profile("agibot_g2_omnipicker")
    monkeypatch.setenv("ROPLAY_NEAR_ACCEL", "2")
    p1 = load_profile("agibot_g2_omnipicker")
    near = p0.control.max_joint_vel_rad_s
    a0 = speed_policy.class_limits(p0, near)
    a1 = speed_policy.class_limits(p1, near)
    assert a0["transit"][1] == 0.5 and a1["transit"][1] == 2.0  # NEAR: min(class, near accel)
    assert a1["approach"][1] == 1.0 and a1["contact"][1] == 1.0  # their own class accel still bounds them
    assert all(a0[k][0] == a1[k][0] for k in a0)  # speeds unchanged


# -- P5: the drop's waits -------------------------------------------------------------------------------------------
def test_drop_waits(monkeypatch):
    from roplay.sim import skills

    assert skills.drop_waits() == (0.6, 0.5)
    monkeypatch.setenv("ROPLAY_FAST_WAITS", "1")
    assert skills.drop_waits() == (0.4, 0.2)


def test_release_wait_covers_the_measured_opens():
    """The release opens the held width + 30 mm; the robot's 12-02 opens settled in <= 0.374 s (+35 mm, the widest)."""
    from roplay.sim import skills

    calib = ROOT / "data" / "robot" / "thor_logs" / "calib"
    files = sorted(calib.glob("bench_*_open_x.json")) if calib.is_dir() else []
    if not files:
        pytest.skip("thor_logs not linked here")
    worst = 0.0
    for f in files:
        d = json.loads(f.read_text())
        tr, t0 = d["trace"], d["cmds"][0][0]
        wf = tr[-1][2]
        i = next(i for i in range(len(tr)) if all(abs(x[2] - wf) <= 0.001 for x in tr[i:]))
        if wf - tr[0][2] <= skills.RELEASE_OPEN_MARGIN_M + 0.006:  # opens as wide as a release, or wider
            worst = max(worst, tr[i][0] - t0)
    assert 0.0 < worst <= skills.RELEASE_WAIT_FAST_S


# -- P3: the ready-plan rule's bookkeeping tolerances ---------------------------------------------------------------
def test_signature_tolerance_only_when_on(monkeypatch):
    a = _meas()
    can = next(i for i in a.items if i.name == "can_0")
    b = _with(a, "can_0", mass=can.mass * 1.0013)  # 0.13 %: the probe's re-derived mass
    assert "differently" in rp.scene_diff(a, b, item="can_0")  # off: exact
    monkeypatch.setenv("ROPLAY_NEXT_AHEAD", "1")
    assert rp.scene_diff(a, b, item="can_0") is None
    assert "differently" in rp.scene_diff(a, _with(a, "can_0", mass=can.mass * 2), item="can_0")  # catalogue vs default
    assert "differently" in rp.scene_diff(a, _with(a, "can_0", mass=can.mass + 0.0015), item="can_0")  # > 1 g
    assert "differently" in rp.scene_diff(a, _with(a, "can_0", friction=can.friction * 1.05), item="can_0")
    assert "differently" in rp.scene_diff(a, _with(a, "can_0", physics_source="vlm"), item="can_0")  # exact
    assert "differently" in rp.scene_diff(a, _with(a, "can_0", kind="cup"), item="can_0")


def test_identity_by_position_only_when_on(monkeypatch):
    a = _meas()
    b = a.model_copy(update={"items": [it.model_copy(update={"name": it.name.replace("_0", "_9")}) for it in a.items]})
    monkeypatch.setenv("ROPLAY_NEXT_AHEAD", "1")
    assert rp.scene_diff(a, b, item="can_0", item_b="can_9") is None  # renumbered, same place: the same thing
    far = b.model_copy(update={"items": [it.model_copy(update={"x": it.x + 0.006}) if it.name == "can_9" else it
                                         for it in b.items]})
    assert "moved" in rp.scene_diff(a, far, item="can_0", item_b="can_9")  # beyond the eyes' repeat: not


def test_tilt_report_skipped_only_when_on(monkeypatch):
    a = _meas()
    t = a.table.model_copy(update={"tilt_fit": {"points": 100, "fitted_tilt_deg": 0.30}})
    u = a.table.model_copy(update={"tilt_fit": {"points": 651, "fitted_tilt_deg": 0.31}})
    a1, b1 = a.model_copy(update={"table": t}), a.model_copy(update={"table": u})
    assert "the table" in rp.scene_diff(a1, b1, item="can_0")
    monkeypatch.setenv("ROPLAY_NEXT_AHEAD", "1")
    assert rp.scene_diff(a1, b1, item="can_0") is None
    tilted = a.model_copy(update={"table": u.model_copy(update={"pitch": 0.02})})
    assert "the table" in rp.scene_diff(a1, tilted, item="can_0")  # the tilt the twin gets: still compared


class _Skills:
    def __init__(self):
        self.P = SimpleNamespace(model_dump=lambda: {"name": "g2"})
        self.grip_log = SimpleNamespace(records=[])


def test_mismatch_other_id_only_when_on(monkeypatch):
    m = _meas()
    inp = {"item": "can_0", "scene": m, "look": m, "joints": {"a": 0.1}, "pose_std": {"can_0": [0.009, 0.0]},
           "xy": (0.6, -0.1), "runs": [(["right"], [], False)], "avoid": [], "cap_rad_s": 1.5, "rest": None, "ready": False}
    sk = _Skills()
    monkeypatch.setenv("ROPLAY_NEXT_AHEAD", "1")  # (the fingerprint holds every ROPLAY_* setting: set before it)
    plan = rp.ReadyPlan(word="can", phrase="the can", oid="can_0", look_id="next_ahead", look_t=time.time(), scene_path="",
                        meas=m, inputs=inp, result=({"ok": True}, [], []), fp=rp.fingerprint(sk), rehearse_s=1.0)
    m9 = m.model_copy(update={"items": [it.model_copy(update={"name": "obj_7"}) if it.name == "can_0" else it
                                        for it in m.items]})
    now = dict(inp, item="obj_7", scene=m9, pose_std={"obj_7": [0.009, 0.0]})
    assert rp.mismatch(plan, now, sk) is None
    assert "spread" in rp.mismatch(plan, dict(now, pose_std={"obj_7": [0.02, 0.0]}), sk)
    assert "moved" in rp.mismatch(plan, dict(now, joints={"a": 0.2}), sk)
    monkeypatch.delenv("ROPLAY_NEXT_AHEAD")
    assert rp.mismatch(plan, now, sk) is not None  # off: another id is another item (and another fingerprint)


def test_named_as_gives_what_a_look_named_for_it_gives(tmp_path):
    """The next-ahead rehearsal names its item with the person's word as the eyes do: on a look named for another
    thing, `named_as` gives the item the physics the look named for it gives (the twin eyes, one frame)."""
    from roplay.sim import gl

    if not gl.available():
        pytest.skip("no rendering here")
    from roplay.perception.eyes.physics import named_as
    from roplay.runtime.g2.eyes_look import TwinEyes
    from roplay.sim.tabletop import load

    eyes = TwinEyes(lambda: _meas(), out=str(tmp_path))
    first = eyes.look("the cube")
    later = eyes.look_kept("the can")
    a, b = load(first.scene), load(later.scene)
    can_a = next(i for i in a.items if np.hypot(i.x - b.item(later.chosen).x, i.y - b.item(later.chosen).y) < 1e-3)
    assert not rp._same_sig(can_a, b.item(later.chosen), tolerant=True)  # unnamed: other physics
    assert rp._same_sig(named_as(can_a, "the can"), b.item(later.chosen), tolerant=False)  # named: the same, exactly


# -- P6: the view-clear window and the frustum ----------------------------------------------------------------------
@pytest.fixture
def gate(tmp_path, monkeypatch):
    from roplay.runtime.g2 import motion_gate

    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path))
    monkeypatch.setattr(motion_gate, "_active_t", 0.0)
    monkeypatch.setattr(motion_gate, "_vc", None)
    return motion_gate


def test_moved_since_is_the_old_rule_when_off(gate):
    gate.view_clear_open()  # (off: no window is kept)
    assert gate.view_clear() is None
    t = time.time()
    assert not gate.moved_since(t, lm=t - 1.0)
    assert gate.moved_since(t, lm=t) and gate.moved_since(t, lm=t + 1.0)
    assert not gate.moved_since(t, lm=None) or gate.last_motion_time() is not None


def test_view_clear_window_covers_only_what_it_saw(gate, monkeypatch):
    monkeypatch.setenv("ROPLAY_EARLY_LOOK", "1")
    gate.active("servo", force=True)  # an in-view motion before the window
    gate.view_clear_open()
    t_capture = time.time() + 1e-4
    time.sleep(0.002)
    gate.active("servo")  # the window's own ticks (out of view)
    gate.view_clear_extend()
    gate.view_clear_close()
    lm = gate.last_motion_time()
    assert lm >= t_capture and not gate.moved_since(t_capture)  # covered: the frame counts
    assert gate.moved_since(gate.view_clear()[0] - 0.01)  # a frame from before the window: not covered
    gate.active("servo")  # any motion after the window closed drops it
    assert gate.view_clear() is None and gate.moved_since(t_capture)
    gate.view_clear_open()
    gate.active("gripper", force=True, until=time.time() + 0.6)  # a gripper command inside it: dropped
    assert gate.view_clear() is None


def test_frustum_test():
    from roplay.runtime.g2.early_look import frustum_planes, spheres_in_view

    pl = frustum_planes((600.0, 600.0, 320.0, 240.0), (640, 480))
    T = np.eye(4)  # camera at the origin looking along +z
    c = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 1.0], [0.56, 0.0, 1.0], [0.5, 0.0, 1.0]])
    r = np.array([0.05, 0.05, 0.05, 0.05, 0.01])
    # ahead: in; behind: out; far right: out; just past the edge (x/z 0.533) but within its radius: in; inside: in
    assert spheres_in_view(c, r, T, pl).tolist() == [True, False, False, True, True]


def test_view_watch_opens_after_the_lag_and_drops_back_in_view(gate, monkeypatch):
    monkeypatch.setenv("ROPLAY_EARLY_LOOK", "1")
    from roplay.runtime.g2.early_look import ViewWatch

    w = object.__new__(ViewWatch)
    seen = {"in": True}
    w.gate, w.active, w.log, w.lag_ticks, w._run = gate, (lambda: True), (lambda s: None), 3, 0
    w.fired, w.ticks, w.clear_ticks, w.dropped, w.fired_tick = False, 0, 0, 0, None
    fired = []
    w.on_clear = lambda: fired.append(w.ticks)
    w.in_view = lambda names, q: seen["in"]
    w.tick([], [])
    assert gate.view_clear_state() is None
    seen["in"] = False
    for _ in range(3):
        w.tick([], [])
    assert gate.view_clear_state() is None and not fired  # the arm trails its command: not yet
    w.tick([], [])
    assert gate.view_clear_state() == "open" and fired == [5]
    seen["in"] = True
    w.tick([], [])
    assert gate.view_clear_state() is None and w.dropped == 1  # back in view: the window is gone


def test_start_pose_arm_is_in_the_head_view():
    """Why P6 never fires on demo 1's tables: with the arm at the session's start pose the hand is in the head camera's
    view (the bin too: the eyes must see it), so the arm never leaves the view on its way back."""
    from roplay.runtime.g2.early_look import ViewWatch
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import ViewMeas, to_scene

    k = json.loads(SCENE.read_text())
    meas, start = TabletopMeas.model_validate(k["meas"]), k["start"]
    # the head view the twin eyes report for these tables (TwinEyes, demo_table 0: camera at 1.47 m, pitched down)
    T = np.eye(4)
    z = np.array([0.641, -0.033, -0.767])
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    x = -x
    y = np.cross(z, x)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, [0.293, 0.028, 1.474]
    view = ViewMeas(T=T.tolist(), intrinsics=(606.0, 606.0, 320.0, 240.0), size=(640, 480))
    hw = SimRobot(scene=to_scene(meas), start_joints=start)
    names = [n for n in hw.profile.joints if "arm_r" in n]
    js = dict(zip(hw.profile.joints, hw.joint_positions(list(hw.profile.joints))))
    w = ViewWatch(hw.m, [view], js, None, lambda: True, lambda: None)
    assert w.in_view(names, [js[n] for n in names])
