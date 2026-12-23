"""Bounded restarts of the rally's sensor processes (roplay.rally.sense_restart, pp-robotpath2 12-22): a dead watch
child is a stop at once, stays a stop while it restarts and until each of its sources sent a frame taken after the
restart, then clears; the mask it learned is reloaded, not re-learned; the budget runs out into a permanent stop; a
hung child is killed and restarted; a dead tracker child comes back and balls arrive again."""

import json
import os
import signal
import time

import numpy as np
import pytest

from roplay.rally import sense_procs as SP
from roplay.rally import sense_restart as SR
from roplay.rally.geometry import TableFrame


def _now():
    t0 = time.monotonic()
    return lambda: time.monotonic() - t0


def _wait(cond, secs=20.0):
    t_end = time.monotonic() + secs
    while time.monotonic() < t_end:
        if cond():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def fast_backoff(monkeypatch):
    monkeypatch.setattr(SR, "BACKOFF_S", (0.2, 0.4))
    monkeypatch.setattr(SR, "HUNG_KILL_S", 1.0)


def _watch(tmp_path, restarts=3, capture_s=None, sources=("head_depth", "lidar_front")):
    from roplay.rally.robot_rig import paddle_geometry

    table = TableFrame(np.eye(3), np.array([-2.2, 0.0, -0.76]))
    _, _, gate = paddle_geometry({}, table)
    now = _now()
    spec = {"sensors": "rally_chaos_stubs:chaos_sensors", "sensors_kw": {"ctl": str(tmp_path)},
            "table": (table.R.tolist(), table.t.tolist()), "keep_s": {"head_depth": 0.16, "lidar_front": 0.35},
            "sources": list(sources), "restarts": restarts}
    if capture_s is not None:
        spec["capture_s"] = capture_s
    return SP.WatchProc(spec, gate.shoulder_table, now).start(timeout=120), now


def test_restart_budget_and_backoff_log():
    r = SR.Restarts("x", max_n=2, backoff=(0.5, 2.0))
    r.died(10.0, "boom")
    r.died(10.1, "boom again")  # one death: one schedule
    assert r.at == 10.5 and not r.due(10.4) and r.due(10.5)
    r.spawned(10.5)
    r.recovered(11.0)
    r.died(12.0, "boom")
    assert r.at == 14.0
    r.spawned(14.0)
    r.died(15.0, "boom")
    assert r.gave_up and r.at is None and not r.due(99.0)
    assert [e["event"] for e in r.events][-1].startswith("dead, no restarts left")


def test_the_mask_round_trips(tmp_path):
    from roplay.rally.scene_mask import SceneMask

    m = SceneMask({"head_depth": np.array([3, 1, 7], np.int64), "lidar_front": np.zeros(0, np.int64)}, voxel=0.05)
    SR.save_mask(str(tmp_path / "m.npz"), m)
    got = SR.load_mask(str(tmp_path / "m.npz"))
    assert got.voxel == 0.05 and np.array_equal(got.keys["head_depth"], m.keys["head_depth"])
    assert SR.load_mask(str(tmp_path / "none.npz")) is None


def test_a_killed_watch_child_is_a_stop_until_its_restart_sends_fresh_frames(tmp_path, fast_backoff):
    wp, now = _watch(tmp_path, capture_s=0.5)
    try:
        assert wp.scene_mask is not None and wp.scene_mask[0], wp.scene_mask
        assert _wait(lambda: wp.points(now()) == [])
        kid = next(k for k in wp.kids if k.sources == ["lidar_front"])
        pid0 = kid.child.proc.pid
        os.kill(pid0, signal.SIGKILL)
        assert _wait(lambda: not kid.child.alive(), 5)
        pts = wp.points(now())
        assert len(pts) == 1 and np.allclose(pts[0].pos_table_m, wp.shoulder)
        # every read until the new child's fresh frames: a stop (dead, then restarting)
        seen, t_end = set(), time.monotonic() + 60
        while time.monotonic() < t_end:
            p = wp.points(now())
            if not p:
                break
            assert len(p) == 1 and np.allclose(p[0].pos_table_m, wp.shoulder), p
            seen.add(p[0].name.split(" (")[0])
            time.sleep(0.01)
        assert wp.points(now()) == [] and kid.child.proc.pid != pid0
        assert {"watch process dead", "watch process restarting"} <= seen, seen
        s = wp.restart_summary()["lidar_front"]
        assert s["restarts"] == 1 and [e["event"] for e in s["events"]] == ["dead", "restarted", "fresh data again"]
        assert kid.scene_mask == (True, "reloaded after a restart")  # never re-learned with somebody near
        others = [k for k in wp.kids if k is not kid]
        assert all(k.restarts.n == 0 for k in others)
    finally:
        wp.stop()


def test_a_restarted_child_with_stuck_stamps_stays_a_stop(tmp_path, fast_backoff):
    wp, now = _watch(tmp_path, sources=("head_depth",))
    try:
        assert _wait(lambda: wp.points(now()) == [])
        (tmp_path / "freeze_head_depth").write_text(str(now() - 0.5))  # a driver stuck on an old frame
        os.kill(wp.child.proc.pid, signal.SIGKILL)
        time.sleep(3.0)  # restarted (0.2 s) and running, but its stamps never move past the restart
        k = wp.kids[0]
        assert k.restarts.n == 1 and k.child.alive() and not k.fresh
        pts = wp.points(now())
        assert len(pts) == 1 and pts[0].name == "watch process restarting (head_depth)", pts
        (tmp_path / "freeze_head_depth").unlink()
        assert _wait(lambda: wp.points(now()) == [])
    finally:
        wp.stop()


def test_the_budget_spent_the_watch_stays_a_stop(tmp_path, fast_backoff):
    wp, now = _watch(tmp_path, restarts=1, sources=("head_depth",))
    try:
        assert _wait(lambda: wp.points(now()) == [])
        os.kill(wp.child.proc.pid, signal.SIGKILL)
        assert _wait(lambda: wp.kids[0].restarts.n == 1 and wp.points(now()) == [], 60)
        os.kill(wp.child.proc.pid, signal.SIGKILL)
        time.sleep(1.5)
        assert wp.kids[0].restarts.gave_up and not wp.child.alive()
        pts = wp.points(now())
        assert len(pts) == 1 and pts[0].name == "watch process dead (head_depth)"
    finally:
        wp.stop()


def test_a_hung_child_is_killed_and_restarted(tmp_path, fast_backoff):
    wp, now = _watch(tmp_path, sources=("head_depth",))
    try:
        assert _wait(lambda: wp.points(now()) == [])
        pid0 = wp.child.proc.pid
        os.kill(pid0, signal.SIGSTOP)
        time.sleep(0.4)  # past its keep: a stop already
        assert len(wp.points(now())) == 1
        assert _wait(lambda: wp.kids[0].restarts.n == 1, 10)
        assert _wait(lambda: wp.points(now()) == [], 60) and wp.child.proc.pid != pid0
        ev = wp.restart_summary()["head_depth"]["events"]
        assert "killed" in ev[0]["why"], ev
    finally:
        wp.stop()


def test_no_restarts_keeps_the_old_behaviour(tmp_path):
    wp, now = _watch(tmp_path, restarts=0, sources=("head_depth",))
    try:
        assert _wait(lambda: wp.points(now()) == [])
        assert wp._sup is None
        os.kill(wp.child.proc.pid, signal.SIGKILL)
        time.sleep(1.0)
        assert wp.points(now())[0].name == "watch process dead (head_depth)"
    finally:
        wp.stop()


def test_a_dead_tracker_child_comes_back(tmp_path, fast_backoff):
    from rally_chaos_stubs import write_flight

    from roplay.rally.stereo_sim import EXTRINSICS, SIM_K

    now = _now()
    calib = {"intrinsics": {"left": SIM_K, "right": SIM_K}, "extrinsics": json.loads(EXTRINSICS.read_text()),
             "source": "twin"}
    tp = SP.TrackerProc({"calib": calib, "T_head": np.eye(4).tolist(), "source": "rally_chaos_stubs:tick_stereo",
                         "tracker": "rally_chaos_stubs:FlightTracker", "tracker_kw": {"ctl": str(tmp_path)},
                         "restarts": 2}, now).start()
    try:
        ts = np.linspace(0, 30.0, 300)
        write_flight(str(tmp_path), now(), ts, np.column_stack([ts, 0 * ts, 0 * ts + 0.2]))
        assert _wait(lambda: len(tp.poll(now())) > 0, 10)
        pid0 = tp.child.proc.pid
        os.kill(pid0, signal.SIGKILL)
        assert _wait(lambda: tp.restarts.n == 1 and tp.child.proc.pid != pid0, 10)
        tp.poll(now())
        assert _wait(lambda: len(tp.poll(now())) > 0, 30)
        assert [e["event"] for e in tp.summary()["restarts"]["events"]] == ["dead", "restarted", "fresh data again"]
    finally:
        tp.stop()
