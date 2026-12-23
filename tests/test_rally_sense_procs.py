"""The tracker and the person watch in their own processes (roplay.rally.sense_procs, 12-16): the same results as
in-process, a dead or silent watch reads as a stop, the handoff is small and fast; and the CPU budget's helpers."""

import json
import os
import signal
import time

import numpy as np
import pytest

from roplay.rally import sense_procs as SP
from roplay.rally.geometry import TableFrame


def _now():
    t0 = time.monotonic()
    return lambda: time.monotonic() - t0


def _table():
    return TableFrame(np.eye(3), np.array([-2.2, 0.0, -0.76]))  # the robot ~2.2 m behind the table's centre


def _watch(tmp_path, keep_s=0.3):
    from roplay.rally.robot_rig import paddle_geometry

    table = _table()
    _, _, gate = paddle_geometry({}, table)
    now = _now()
    wp = SP.WatchProc({"sensors": "roplay.rally.sense_procs:synthetic_sensors",
                       "sensors_kw": {"person_file": str(tmp_path / "person.txt")},
                       "table": (table.R.tolist(), table.t.tolist()), "keep_s": keep_s,
                       "sources": ["head_depth", "lidar_front", "lidar_rear"]}, gate.shoulder_table, now)
    return wp.start(timeout=120), now, table


def _wait(cond, secs=5.0):
    t_end = time.monotonic() + secs
    while time.monotonic() < t_end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_the_watch_process_reports_people_and_fails_closed_when_it_dies_or_hangs(tmp_path):
    wp, now, table = _watch(tmp_path)
    try:
        assert _wait(lambda: all(np.isfinite(s) for s, _ in wp.latest.values()))
        assert wp.points(now()) == []  # nobody: no points, no stop
        # a person 0.6 m in front of the base (base_link), inside the reach: points near the shoulder
        (tmp_path / "person.txt").write_text("0.6 -0.3 0.4")
        assert _wait(lambda: any(np.linalg.norm(p.pos_table_m - wp.shoulder) < 1.1 for p in wp.points(now())))
        assert all(p.name == "body" for p in wp.points(now()))
        (tmp_path / "person.txt").unlink()
        assert _wait(lambda: wp.points(now()) == [])
        s = wp.summary()
        assert s["updates"] > 10 and s["handoff_ms_p90"] is not None
        # hung (stopped, alive): a stop once its heartbeat is older than keep_s
        os.kill(wp.child.proc.pid, signal.SIGSTOP)
        time.sleep(wp.keep_s + 0.15)
        pts = wp.points(now())
        assert len(pts) == 1 and np.allclose(pts[0].pos_table_m, wp.shoulder), pts
        os.kill(wp.child.proc.pid, signal.SIGCONT)
        assert _wait(lambda: wp.points(now()) == [])
        # dead: a stop at once, and every source reads as never heard
        wp.child.proc.kill()
        wp.child.proc.join(2)
        pts = wp.points(now())
        assert len(pts) == 1 and pts[0].name == "watch process dead (head_depth)"
        assert all(not np.isfinite(s) for s, _ in wp.latest.values())
    finally:
        wp.stop()


def test_each_source_has_its_own_process():
    """12-16 robot budget: one process per source, so no source's update waits behind another's."""
    assert SP.watch_groups(["head_depth", "lidar_front", "lidar_rear"]) == [["head_depth"], ["lidar_front"],
                                                                         ["lidar_rear"]]
    with pytest.raises(ValueError):
        SP.WatchProc({"sources": ["head_depth", "lidar_front"], "groups": [["head_depth"]],
                      "table": (np.eye(3).tolist(), [0, 0, 0])}, np.zeros(3), _now())


@pytest.mark.parametrize("victim", ["head_depth", "lidar_front"])
def test_a_dead_or_hung_source_process_is_a_stop(tmp_path, victim):
    """Any one source's process dead = a stop at once; hung (alive, silent) = a stop once its heartbeat is older than
    its own source's keep (head depth: 0.16 s, not the loosest), while the other processes run on."""
    wp, now, _ = _watch(tmp_path, keep_s={"head_depth": 0.16, "lidar_front": 0.35, "lidar_rear": 0.35})
    try:
        kid = next(k for k in wp.kids if k.sources == [victim])
        assert len(wp.kids) == 3 and len({k.child.proc.pid for k in wp.kids}) == 3
        assert _wait(lambda: wp.points(now()) == [])
        os.kill(kid.child.proc.pid, signal.SIGSTOP)
        time.sleep(wp.keep[victim] + 0.1)
        pts = wp.points(now())
        assert len(pts) == 1 and np.allclose(pts[0].pos_table_m, wp.shoulder), pts
        assert victim in pts[0].name and (pts[0].name.startswith("watch process silent")
                                          or pts[0].name == f"no {victim}"), pts
        os.kill(kid.child.proc.pid, signal.SIGCONT)
        assert _wait(lambda: wp.points(now()) == [])
        kid.child.proc.kill()
        kid.child.proc.join(2)
        pts = wp.points(now())
        assert len(pts) == 1 and pts[0].name == f"watch process dead ({victim})"
        assert all(not np.isfinite(s) for s, _ in wp.latest.values())
        others = [k for k in wp.kids if k is not kid]
        assert all(k.child.alive() for k in others)
    finally:
        wp.stop()


def slow_lidar_sensors(now, sources=None, lidar_sleep_s=0.25, **kw):
    """Synthetic sensors whose LiDAR read takes lidar_sleep_s (a LiDAR process starved or slow)."""
    s = SP.SyntheticSensors(now, **kw)
    real = s.lidar

    def lidar(name):
        r = real(name)
        time.sleep(lidar_sleep_s)  # the sweep is held this long before the watch gets it (its stamp keeps its age)
        return r
    s.lidar = lidar
    return s


def test_a_slow_lidar_process_does_not_age_head_depth(tmp_path):
    """Per-source ages are independent: a LiDAR process that takes 0.25 s a sweep (in one process it held head depth
    back by as much) leaves head depth as fresh as its own frames (synthetic age 0.02 s + one 33 ms frame)."""
    from roplay.rally.robot_rig import paddle_geometry

    table = _table()
    _, _, gate = paddle_geometry({}, table)
    wp = SP.WatchProc({"sensors": "test_rally_sense_procs:slow_lidar_sensors",
                       "table": (table.R.tolist(), table.t.tolist()), "keep_s": None,
                       "sources": ["head_depth", "lidar_front"]}, gate.shoulder_table, _now())
    wp.start(timeout=120)
    try:
        time.sleep(2.0)
        wp.reset_stats()
        t_end = time.monotonic() + 2.0
        while time.monotonic() < t_end:  # read as the control loop does (every tick): age = stamp -> received here
            wp.step()
            time.sleep(0.01)
        age = wp.age
        hd, lf = np.array(age["head_depth"]), np.array(age["lidar_front"])
        assert len(hd) > 30 and len(lf) >= 4
        assert np.percentile(hd, 90) < 0.02 + 1 / 30 + 0.05, np.percentile(hd, 90)
        assert np.percentile(lf, 50) > 0.2  # the LiDAR's own slowness stays its own
    finally:
        wp.stop()


def test_old_sensor_stamps_still_read_as_a_stop(tmp_path):
    """The stamps cross unchanged, so PersonWatch's keep_s rule holds: frames older than keep_s = a stop."""
    from roplay.rally.robot_rig import paddle_geometry

    table = _table()
    _, _, gate = paddle_geometry({}, table)
    wp = SP.WatchProc({"sensors": "roplay.rally.sense_procs:synthetic_sensors", "sensors_kw": {"age_s": 0.5},
                       "table": (table.R.tolist(), table.t.tolist()), "keep_s": 0.3,
                       "sources": ["head_depth", "lidar_front"]}, gate.shoulder_table, _now())
    wp.start(timeout=120)
    try:
        assert _wait(lambda: wp.step() or all(np.isfinite(s) for s, _ in wp._latest.values()))
        pts = wp.points(wp.now())
        assert len(pts) == 1 and pts[0].name.startswith("no "), pts
    finally:
        wp.stop()


PP1215 = os.environ.get("ROPLAY_PP1215", "/Users/bentomac/roplay/data/robot/pp_1215")
EMPTY_RUN = os.path.join(PP1215, "20261216_151856_watchrec_empty")


def test_a_person_during_the_capture_refuses_the_mask_and_stays_seen_through_the_split(tmp_path):
    """pp6-watch's empty-scene step runs in the watch process (spec capture_s) before it is ready: a person-sized still
    thing near the arm refuses the mask, and the person is still read (nothing hidden), with the age pull applied on
    the parent's side and the joint record's spacing reported for the registration line."""
    from roplay.rally.robot_rig import paddle_geometry
    from roplay.rally.watch_timing import PERSON_SPEED_M_S

    table = _table()
    _, _, gate = paddle_geometry({}, table)
    (tmp_path / "person.txt").write_text("0.6 -0.3 0.4")
    age = 0.1
    wp = SP.WatchProc({"sensors": "roplay.rally.sense_procs:synthetic_sensors",
                       "sensors_kw": {"person_file": str(tmp_path / "person.txt"), "age_s": age, "person_h_m": 1.7},
                       "table": (table.R.tolist(), table.t.tolist()), "keep_s": None, "capture_s": 2.0,
                       "sources": ["head_depth", "lidar_front", "lidar_rear"]}, gate.shoulder_table, _now())
    wp.start(timeout=120)
    try:
        assert wp.scene_mask is not None and wp.scene_mask[0] is False, wp.scene_mask
        assert wp.keep == {"head_depth": pytest.approx(0.16, abs=0.02), "lidar_front": pytest.approx(0.35, abs=0.03),
                           "lidar_rear": pytest.approx(0.35, abs=0.03)}
        assert _wait(lambda: any(np.linalg.norm(p.pos_table_m - wp.shoulder) < 1.1 for p in wp.points(wp.now())))
        def _both():  # the latest points and the aged ones, read together (either can be empty between updates)
            pts = wp.points(wp.now())
            raw = [p for _, ps in wp._latest.values() for p in ps]
            return (pts, raw) if pts and raw else None
        got_both = []
        assert _wait(lambda: got_both.append(_both()) or got_both[-1] is not None)
        pts, raw_pts = got_both[-1]
        raw = min(float(np.linalg.norm(p.pos_table_m - wp.shoulder)) for p in raw_pts)
        got = min(float(np.linalg.norm(p.pos_table_m - wp.shoulder)) for p in pts)
        assert got < raw - 0.8 * PERSON_SPEED_M_S * age  # each point paid for its age (>= the synthetic age)
        assert _wait(lambda: np.isfinite(wp.record.gap_s()))
        # each source's process sends its first update on its own time after READY (until then: "no <source>", a stop)
        assert _wait(lambda: set(wp.age) == {"head_depth", "lidar_front", "lidar_rear"}), (wp.age.keys(), wp.errors)
    finally:
        wp.stop()


@pytest.mark.skipif(not os.path.isdir(EMPTY_RUN), reason="the 12-15 empty-scene recording isn't here (untracked)")
def test_the_real_empty_scene_is_clear_through_the_split_after_its_capture():
    """The 12-15 empty room (the table's end frame + the cable read as a person in 100 % of frames before the mask),
    replayed into the watch process: after its own capture, nobody within the 1.1 m stop, and the mask was learned."""
    from roplay.rally.robot_rig import paddle_geometry

    meta = json.loads(open(os.path.join(EMPTY_RUN, "meta.json")).read())
    table = TableFrame(np.array(meta["table_R"]), np.array(meta["table_t"]))
    _, _, gate = paddle_geometry(meta["joints"], table)
    wp = SP.WatchProc({"sensors": "roplay.rally.sense_procs:replay_sensors",
                       "sensors_kw": {"run": EMPTY_RUN, "secs": 14.0},
                       "table": (table.R.tolist(), table.t.tolist()), "keep_s": None, "capture_s": 5.0,
                       "sources": ["head_depth", "lidar_front", "lidar_rear"]}, gate.shoulder_table, _now())
    wp.start(timeout=180)
    try:
        assert wp.scene_mask is not None and wp.scene_mask[0], wp.scene_mask
        assert _wait(lambda: all(np.isfinite(s) for s, _ in wp.latest.values()), 10)
        checks, near, stops = 0, 0, 0
        t_end = time.monotonic() + 6.0
        while time.monotonic() < t_end:
            pts = wp.points(wp.now())
            checks += 1
            stops += any(p.name != "body" for p in pts)
            near += any(np.linalg.norm(p.pos_table_m - wp.shoulder) < 1.1 for p in pts if p.name == "body")
            time.sleep(0.05)
        assert near / checks <= 0.02, (near, checks)
        assert stops / checks <= 0.05, (stops, checks, wp.summary())  # loaded Mac: a late frame is a stop, never a pass
    finally:
        wp.stop()


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    from roplay.rally.stereo_sim import RenderedStereo
    from roplay.rally.twin import RallyTwin

    tw = RallyTwin(seed=2, vel_override=3.6, stand_name="rally_stand")
    try:
        e = RenderedStereo(tw, seed=2)
    except Exception as ex:  # no offscreen GL here
        pytest.skip(f"no renderer: {ex}")
    Ls, Rs = [], []
    for p in ([0.9, 0.1, 0.3], [-0.2, -0.4, 0.2], [-1.0, 0.3, 0.35], [1.0, -0.4, 0.35]):
        tw.scene.launch(p, [0, 0, 0])
        L, R = e.renderer.render((2.0, 0.2))
        Ls.append(L)
        Rs.append(R)
    f = tmp_path_factory.mktemp("st") / "frames.npz"
    np.savez(f, L=np.stack(Ls), R=np.stack(Rs))
    return f, tw.head_pose_table(), e


def test_the_tracker_process_gives_what_the_tracker_gives_in_process(frames):
    from roplay.rally.stereo import StereoTracker
    from roplay.rally.stereo_sim import EXTRINSICS, SIM_K

    f, head, e = frames
    # the twin's rendered frames: its calib says so, else from_calib applies the robot's stored yaw (pp9-bounce)
    calib = {"intrinsics": {"left": SIM_K, "right": SIM_K}, "extrinsics": json.loads(EXTRINSICS.read_text()),
             "source": "twin"}
    tp = SP.TrackerProc({"calib": calib, "T_head": head.tolist(), "source": "roplay.rally.sense_procs:frame_list_stereo",
                         "source_kw": {"frames_npz": str(f), "dt": 0.15}}, _now())
    tp.start()
    try:
        assert _wait(lambda: tp.pairs >= 4, 20)
    finally:
        tp.stop()
    from roplay.rally.stereo import StereoRig

    ref = StereoTracker(StereoRig.from_robot(calib["intrinsics"], calib["extrinsics"]), head, transport_s=0.0)
    z = np.load(f)
    want = [ref.submit(SP.z_stamp(k, 0.15), z["L"][k], z["R"][k]) for k in range(len(z["L"]))]
    got = [o for _, o in tp.seen]
    assert len(got) == len(want) == 4 and tp.found == sum(w is not None for w in want) >= 3
    for g, w in zip(got, want):
        assert (g is None) == (w is None)
        if w is not None:
            assert g.stamp_s == w.stamp_s and np.array_equal(g.pos_table_m, w.pos_table_m)
            assert np.array_equal(g.cov_m2, w.cov_m2)
    # every found pair comes out of poll once it is ready
    assert len(tp.poll(1e9)) == tp.found and tp.poll(1e9) == []


def test_parallel_decode_gives_the_same_observations(frames):
    from roplay.rally.stereo import StereoTracker
    from roplay.rally.stereo_sim import jpeg

    _, head, e = frames
    z = np.load(frames[0])
    out = []
    for par in (False, True):
        tr = StereoTracker(e.rig, head, parallel_decode=par)
        res = []
        for k in range(len(z["L"])):
            tr.last = None
            r = tr.locate(float(k), jpeg(z["L"][k]), jpeg(z["R"][k]))
            res.append(None if r is None else r[0])
        out.append(res)
    for a, b in zip(*out):
        assert (a is None) == (b is None) and (a is None or np.array_equal(a, b))


def test_the_compiled_orange_mask_is_the_numpy_one_bit_for_bit():
    from roplay.rally import stereo as S

    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (97, 131, 3), dtype=np.uint8)
    img[10:30, 10:30] = (230, 140, 40)  # orange
    assert S._hue_mask_np(img, S.BALL_VAL_MIN, S.BALL_SAT_MIN, S.BALL_HUE)[15, 15]
    if S._mask_jit() is None:
        pytest.skip("numba missing: the numpy mask is the only one")
    assert np.array_equal(S.orange_mask(img), S._hue_mask_np(img, S.BALL_VAL_MIN, S.BALL_SAT_MIN, S.BALL_HUE))
    assert np.array_equal(S.orange_mask_near(img), S._hue_mask_np(img, S.TRACK_VAL_MIN, S.TRACK_SAT_MIN, S.TRACK_HUE))
    assert np.array_equal(S.orange_mask(img[5:60, 7:90]), S._hue_mask_np(img[5:60, 7:90], S.BALL_VAL_MIN,
                                                                          S.BALL_SAT_MIN, S.BALL_HUE))  # a window


def test_the_pipe_handoff_is_atomic_and_fast():
    r = SP.measure_pipe(n=100, gap_s=0.002)
    assert r["n"] == 100 and r["record_bytes"] <= 512
    assert r["p90_ms"] < 5.0  # ~0.07 ms on the Mac (12-16); generous for a loaded test machine


PAUSE_S = 3.0  # s the parent doesn't read: a prompt (the pipe alone holds ~1 s of these records: 64 KiB / 326 B at 5 ms)


def test_a_parent_that_stops_reading_still_gets_the_newest_records():
    """12-16 robot: during a stage's prompt the pipe filled, the child's newest records were dropped, and the first read
    after found only stale ones ("watch process silent" stopped take's glide). The pump keeps the pipe drained."""
    t0 = time.monotonic()
    now = lambda: time.monotonic() - t0  # noqa: E731
    ch = SP._Child(SP._pipe_main, {"n": int(2 * PAUSE_S / 0.005), "gap_s": 0.005}, now, "pipe-pause")
    try:
        time.sleep(PAUSE_S)
        recs = ch.records()
        newest_sent = max(SP.HDR.unpack(r[:SP.HDR.size])[3] for k, r, _ in recs if k == SP.K_WATCH)
        assert now() - newest_sent < 0.5, (now(), newest_sent, len(recs))
    finally:
        ch.stop()


def test_cpu_accounting_helpers():
    from roplay.rally import cpu_budget as CB

    assert CB.parse_cpus("0,2,9-10") == {0, 2, 9, 10} and CB.parse_cpus("11-13") == {11, 12, 13}
    assert CB._fmt({11, 12, 13, 2}) == "2,11-13"
    assert CB.proc_cpu_s(os.getpid()) is not None
    w = CB.Window({"me": os.getpid()}).start()
    t = time.perf_counter()
    while time.perf_counter() - t < 0.3:
        pass
    r = w.end()
    assert r["ours_pct_core"]["me"] is not None and r["ours_pct_core"]["me"] > 30


def test_budget_lines_name_every_bar():
    from roplay.rally import budget as B

    def line(v, need, ok):
        return {"value": v, "need": need, "ok": bool(ok)}

    res = {"plan_procs": 2, "cpu": {"secs": 1.0, "ours_pct_core": {"control": 10.0}, "ours_total_pct_core": 10.0},
           "loop": {"gap_ms_p99": 10.2, "gap_ms_max": 11.0, "over_watchdog": 0, "watch_stale_frac": 0.0,
                    "watch_age_s_p90": {"head_depth": 0.05}},
           "plan_ms": {"n": 10, "p50": 30.0, "p90": 45.0, "max": 60.0},
           "tracker": {"track_ms_p50": 10.0, "track_ms_p90": 20.0, "pairs_per_s": 25.0},
           "watch": {"watch_ms_p50": 20.0, "watch_ms_p90": 30.0, "handoff_ms_p90": 6.0}}
    ls = B.lines(res, 0.05, line)
    assert all(v["ok"] for v in ls.values()), ls
    assert {k.split("] ")[1] for k in ls} == {"track_ms_p90", "pairs_per_s", "watch_ms_p90", "watch_fresh",
                                             "watch_handoff_ms_p90", "plan_ms_p90", "loop_watchdog"}
    res["plan_ms"]["p90"] = 70.0
    assert not B.lines(res, 0.05, line)["[2 plan procs] plan_ms_p90"]["ok"]
    assert "plan procs 2" in B.table(res)


def test_the_watch_rate_cap_holds_frames_back_but_keeps_their_stamps():
    class S:
        t = 0.0

        def joints(self):
            return {}

        def head_depth(self):
            return S.t, "frame"

        def lidar(self, name):
            return None

    th = SP.Throttled(S(), max_hz=10.0)
    got = []
    for k in range(31):  # 30 Hz frames for 1 s
        S.t = k / 30
        got.append(th.head_depth()[0])
    assert len(set(got)) == 11  # 10 Hz (+ the first)
    assert all(b - a >= 0.1 - 1e-3 for a, b in zip(sorted(set(got)), sorted(set(got))[1:]))
    assert th.lidar("lidar_front") is None
