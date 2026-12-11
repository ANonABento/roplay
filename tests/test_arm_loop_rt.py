"""The arm stream's own priority (servo_rt) and the logging-only contact watch (contact_watch), on the Mac:
RealG2 over a stubbed GDK arm and over the twin (SimRobot as the hardware). docs/research/arm_loop_rt.md."""

import gc
import json
import sys
import threading
import types
from pathlib import Path

import numpy as np
import pytest

from tests._sim_clock import patch_sleep

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "data" / "robot" / "a4" / "demo_table.yaml"


# --- servo_rt ---------------------------------------------------------------------------------------
def test_segment_guard_turns_gc_off_and_restores_exactly(monkeypatch):
    from roplay.runtime.g2 import servo_rt

    monkeypatch.setenv("ROPLAY_SERVO_RT", "auto")
    sw = sys.getswitchinterval()
    assert gc.isenabled()
    g = servo_rt.SegmentGuard()
    info = g.enter()
    try:
        assert not gc.isenabled() and sys.getswitchinterval() == pytest.approx(servo_rt.SWITCH_S)
        assert info["gc_frozen"] and gc.get_freeze_count() > 0
        g.enter()  # reentrant: the inner exit restores nothing
        g.exit()
        assert not gc.isenabled()
        before = gc.get_stats()[2]["collections"]
        junk = []
        for i in range(200_000):  # enough allocations to trigger collections if the collector were on
            a = {}
            a["a"] = a
            junk.append(a)
        assert gc.get_stats()[2]["collections"] == before
    finally:
        g.exit()
    assert gc.isenabled() and sys.getswitchinterval() == pytest.approx(sw) and gc.get_freeze_count() == 0
    g.exit()  # an extra exit is harmless
    assert gc.isenabled()


def test_segment_guard_off_policy_changes_nothing(monkeypatch):
    from roplay.runtime.g2 import servo_rt

    monkeypatch.setenv("ROPLAY_SERVO_RT", "off")
    g = servo_rt.SegmentGuard()
    g.enter()
    assert gc.isenabled() and sys.getswitchinterval() == pytest.approx(0.005)
    g.exit()


def test_two_segment_guards_overlapping_restore_the_process_state(monkeypatch):
    # two RealG2s (or two threads) each with its own guard: the second used to save "GC off" (the first's)
    # as what to restore, and the GC stayed off after both exited (12-06 full run)
    from roplay.runtime.g2 import servo_rt

    monkeypatch.setenv("ROPLAY_SERVO_RT", "auto")
    sw = sys.getswitchinterval()
    a, b = servo_rt.SegmentGuard(), servo_rt.SegmentGuard()
    a.enter()
    b.enter()
    a.exit()  # a leaves first: b still streams, the GC stays off
    assert not gc.isenabled() and servo_rt.guards_active() == 1
    b.exit()
    assert gc.isenabled() and gc.get_freeze_count() == 0 and sys.getswitchinterval() == pytest.approx(sw)
    assert servo_rt.guards_active() == 0


def test_segment_guard_keeps_gc_off_if_it_was_off(monkeypatch):
    from roplay.runtime.g2 import servo_rt

    monkeypatch.setenv("ROPLAY_SERVO_RT", "auto")
    gc.disable()
    try:
        g = servo_rt.SegmentGuard()
        g.enter()
        g.exit()
        assert not gc.isenabled()
    finally:
        gc.enable()


def test_gap_summary_counts_late_and_watchdog_gaps():
    from roplay.runtime.g2 import servo_rt

    t = [0.0]
    for gap in [0.010] * 97 + [0.012, 0.016, 0.030]:
        t.append(t[-1] + gap)
    g = servo_rt.gap_summary(t, [0.0, 0.006])
    assert g["ticks"] == 101 and g["gap_p50_ms"] == pytest.approx(10.0)
    assert g["gaps_over_11ms"] == 3 and g["gaps_over_15ms"] == 2 and g["gap_max_ms"] == pytest.approx(30.0)
    assert g["late_max_ms"] == pytest.approx(6.0)
    m = servo_rt.merge_gaps([g, g])
    assert m["moves"] == 2 and m["gaps_over_15ms"] == 4


def test_motion_thread_runs_work_there_and_hands_back_results_and_errors():
    from roplay.runtime.g2.servo_rt import MotionThread

    mt = MotionThread(name="motion-test")
    assert mt.run(lambda: threading.current_thread().name) == "motion-test"
    assert mt.run(lambda: mt.run(lambda: 7)) == 7  # from the motion thread itself: just called
    with pytest.raises(ValueError, match="nope"):
        mt.run(lambda: (_ for _ in ()).throw(ValueError("nope")))
    assert mt.run(lambda: 1 + 1) == 2  # still serving after an error
    mt.close()
    assert not mt.thread.is_alive()


def test_boot_off_starts_nothing(monkeypatch):
    from roplay.runtime.g2 import servo_rt

    monkeypatch.setenv("ROPLAY_SERVO_RT", "off")
    monkeypatch.setattr(servo_rt, "_MOTION", None)
    info = servo_rt.boot(5)
    assert info["policy"] == "off" and servo_rt.motion_thread() is None


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="per-thread nice is Linux only")
def test_boot_lowers_every_thread_but_the_motion_thread(monkeypatch):  # pragma: no cover (the Thor)
    import os

    from roplay.runtime.g2 import servo_rt

    monkeypatch.setenv("ROPLAY_SERVO_RT", "auto")
    monkeypatch.setattr(servo_rt, "_MOTION", None)
    base = servo_rt.thread_nice()
    info = servo_rt.boot(base + 5)
    assert info["motion_nice"] == base
    assert servo_rt.thread_nice() == base + 5
    assert servo_rt.motion_thread().run(servo_rt.thread_nice) == base
    os.setpriority(os.PRIO_PROCESS, 0, base + 5)  # (this test thread stays low; nothing to undo)


# --- RealG2 over a stubbed arm (tests/test_real_g2.py's fixture: a lag arm, simulated clock) ----------
from tests.test_real_g2 import FakeArm, _joints, g2  # noqa: E402,F401  (g2: the fixture)


def _robot(real_g2, arm, log=lambda *a: None):
    from roplay.sim.tabletop import load, to_scene

    return real_g2.RealG2(arm, to_scene(load(str(SCENE))), log=log)


def test_each_move_logs_its_gaps_and_the_gc_is_back_on_after(g2):
    arm, real_g2, gate = g2
    lines = []
    r = _robot(real_g2, arm, lines.append)
    names = r.profile.arms["right"].joints
    q0 = r.joint_positions(names)
    seen = []
    arm.on_send = lambda a: seen.append(gc.isenabled())
    r.move_joints(names, [q + 0.05 for q in q0], 0.3)
    assert seen and not any(seen)  # the collector was off on every tick of the move
    assert gc.isenabled()  # ...and back on after it
    rec = r.receipt()
    assert rec["ok"], rec
    assert rec["servo_gaps"]["moves"] == 1 and rec["moves"][0]["ticks"] == len(arm.sent)
    assert {"gap_p50_ms", "gap_p99_ms", "gap_max_ms", "gaps_over_11ms", "gaps_over_15ms"} <= set(rec["moves"][0])
    assert any(x.startswith("[servo] move right") for x in lines)
    assert rec["contact"]["logging_only"] and rec["contact"]["moves"] == 1
    # a free move: the lag arm follows the lag model (its effort reads 0, so only tracking is meaningful here)
    assert rec["contact"]["track_max_mrad"] < 30.0
    now = r.receipt_now()
    assert "servo_gaps" in now and "contact" in now


def test_contact_watch_never_changes_a_command(g2, monkeypatch):
    """The same move with the watch off and on: the same commands, tick for tick."""
    _, real_g2, gate = g2
    sent = {}
    for on in ("0", "1"):
        monkeypatch.setenv("ROPLAY_CONTACT_WATCH", on)
        arm = FakeArm(_joints())
        r = _robot(real_g2, arm)
        names = r.profile.arms["right"].joints
        q0 = r.joint_positions(names)
        r.move_joints(names, [q + 0.08 for q in q0], 0.3)
        r.release()
        assert (r.contact is None) == (on == "0")
        sent[on] = arm.sent
    assert len(sent["1"]) > 50 and sent["0"] == sent["1"]


def test_rt_idle_lets_go_of_a_stream_left_open(g2):
    arm, real_g2, gate = g2
    r = _robot(real_g2, arm)
    names = r.profile.arms["right"].joints
    q0 = r.joint_positions(names)
    r.servo(names, [q + 0.001 for q in q0])  # a stream left open (no end_servo)
    assert not gc.isenabled()
    r.rt_idle()
    assert gc.isenabled()
    r.servo(names, [q + 0.002 for q in q0])  # the same stream goes on: the guard is taken again
    assert not gc.isenabled()
    r.end_servo()
    assert gc.isenabled()


def test_tool_runs_on_the_motion_thread_and_lets_the_guard_go(monkeypatch):
    """TableLive._on_motion: the real arm's tool on the motion thread, the segment guard released after."""
    from roplay.runtime.g2 import servo_rt
    from roplay.voice.table_live import TableLive

    mt = servo_rt.MotionThread(name="motion-tl")
    monkeypatch.setattr(servo_rt, "_MOTION", mt)
    idle = []
    t = TableLive.__new__(TableLive)
    t.real = True
    t.robot = types.SimpleNamespace(rt_idle=lambda: idle.append(threading.current_thread().name))
    assert t._on_motion(lambda x: (threading.current_thread().name, x), 3) == ("motion-tl", 3)
    assert idle == ["motion-tl"]
    t.real = False  # the twin: here, no motion thread
    assert t._on_motion(lambda: threading.current_thread().name) == threading.current_thread().name
    mt.close()


# --- the twin: an obstruction in the arm's path ------------------------------------------------------
def _twin(monkeypatch, tmp_path):
    from tests.test_a1 import G2

    fake = types.ModuleType("agibot_gdk")
    fake.JointServoControlReq = lambda: types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "agibot_gdk", fake)
    monkeypatch.syspath_prepend(G2)
    for m in ("g2common", "motion_gate", "g2math", "real_g2"):
        sys.modules.pop(m, None)
    import g2common
    import motion_gate
    import real_g2

    from roplay.runtime.g2 import motion_gate as pkg_gate

    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path))
    monkeypatch.setattr(pkg_gate, "DIR", str(tmp_path))
    monkeypatch.setenv("ROPLAY_NO_DEADMAN", "1")
    monkeypatch.setenv("ROPLAY_DATA", str(tmp_path))
    return g2common, motion_gate, real_g2


DELTA = [0.5, 0.0, 0.0, 0.4, 0.0, 0.0, 0.0]  # right shoulder + elbow: the hand sweeps up and out ~15 cm
TIP = "gripper_r_inner_link4"


def _twin_move(monkeypatch, g2common, motion_gate, real_g2, obstacle=None):
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import load, to_scene
    from tests.test_a1 import _SimGDK, _snap_joints

    meas = load(SCENE)
    sc = to_scene(meas)
    if obstacle is not None:  # in the twin's physics only: the mirror (what RealG2 believes) doesn't have it
        sc = sc.model_copy(update={"obstacles": list(sc.obstacles) + [obstacle]})
    hw = SimRobot(scene=sc, start_joints=_snap_joints(), sensor_noise=False)
    gdk = _SimGDK(hw)
    patch_sleep(monkeypatch, g2common, lambda s: None)
    patch_sleep(monkeypatch, real_g2, gdk.sleep)
    sent, tip = [], []
    jsc = gdk.joint_servo_control

    def record(req):
        sent.append(list(req.joint_positions))
        out = jsc(req)
        tip.append(hw.d.body(TIP).xpos.copy())
        return out

    gdk.joint_servo_control = record
    lines = []
    try:
        r = real_g2.RealG2(gdk, to_scene(meas), log=lines.append)
        names = r.profile.arms["right"].joints
        q0 = r.joint_positions(names)
        r.move_joints(names, [q + d for q, d in zip(q0, DELTA)], 0.3)
        rec = r.receipt()
    finally:
        motion_gate.release_motion()
    return rec, lines, sent, tip, hw


def test_twin_obstruction_flags_would_stop_and_changes_nothing_else(monkeypatch, tmp_path):
    from roplay.sim.scene import Box

    g2common, motion_gate, real_g2 = _twin(monkeypatch, tmp_path)
    try:
        free, free_lines, free_sent, tip, free_hw = _twin_move(monkeypatch, g2common, motion_gate, real_g2)
        c = free["contact"]
        assert c["would_stop_ticks"] == 0
        assert c["track_max_mrad"] < 30.0 and c["torque_max_nm"] is not None and c["torque_max_nm"] < 3.0
        # a 4 cm block where the fingertips will be 70 % of the way along (not touching at the start)
        at = tuple(float(x) for x in tip[int(0.7 * (len(tip) - 1))])
        blocked, lines, sent, tip2, hw = _twin_move(monkeypatch, g2common, motion_gate, real_g2,
                                                    Box(name="block", pos=at, size=(0.04, 0.04, 0.04)))
        b = blocked["contact"]
        assert b["would_stop_ticks"] > 10 and b["moves_that_would_stop"] == 1
        assert b["torque_max_nm"] > 8.0 and b["track_max_mrad"] > 30.0
        assert any("would have stopped" in x for x in lines)
        # ...and nothing else changed: the same commands tick for tick, nothing refused, nothing faulted
        assert sent == free_sent
        assert np.linalg.norm(tip2[-1] - tip[-1]) > 0.01  # the block really held the hand back
        assert not hw.faults and blocked["violations"] == [] and blocked["ok"] == free["ok"]
        print(json.dumps({"free": {k: c[k] for k in ("track_max_mrad", "torque_max_nm")},
                          "blocked": {k: b[k] for k in ("track_max_mrad", "torque_max_nm", "would_stop_ticks")},
                          "first": b["per_move"][0]["first_would_stop"]}))
    finally:
        for m in ("g2common", "motion_gate", "g2math", "real_g2"):
            sys.modules.pop(m, None)
