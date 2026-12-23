"""real_nav.py split into the real_nav_* modules (12-21): what must not change. Written against the one-file real_nav
first (it passes there), then the code was moved.

- every name the module had is still importable from it (other modules, scripts and open branches use them);
- RealNavDriver has every method and attribute it had;
- the two settings other code sets on the module at run time are still read there when used: `real_nav.TWIST_GAIN`
  (speed_truth's S1 run) and `real_nav.STOP_MARGIN` (nav_simbench's margin sweep).
"""

from __future__ import annotations

import pytest

from roplay.runtime.navigation import real_nav
from roplay.runtime.navigation.fake_vendor import Box, fake_driver
from test_real_nav import WalkerSource, _run, _until

NAMES = """
    AIM_BAND AIM_END_IN AIM_EXPECT_TOL AIM_HALF_MAX AIM_MAX_SHIFT AIM_MAX_TURN AIM_SWEEPS APPROACH_K_YAW ARC_K
    ARC_V_MIN ARRIVE_POS ARRIVE_YAW Any BACKOFF_SPEED BACKOUT_M BACKOUT_MIN_M BACKOUT_S BARE_KTH BLEND_BEARING
    BLEND_DESIRE BLEND_ENV BRAKE_WAIT_S BUDGET_KEEP Budget CMD_KEEP CRUISE_MIN CRUISE_S CRUISE_TOL Callable
    DATA_DEFAULT DATA_ENV DETOUR_MAX_M DETOUR_MAX_S Deque Dict FOLLOWING FOLLOW_LIDAR_ALONE_S FOOTPRINT_FRONT
    FollowController GIVING_WAY GO_AROUND_ENV GO_AROUND_S HALT_END HALT_HOLD HANDOVER HOLDING HOLD_PROGRESS_M HOME
    HOME_POSE K_TURN_DETOUR LIDAR_ALONE_ENV LOC_CONF_MIN LOC_LOST_S LOC_OK LOST LOST_LINE LidarGuard Limits List
    MAPS_DIR MIN_BACKOFF NAVI_MIN_SPEED NAVI_SPEED_WHY NAVI_VX_ENV NEW_TASK_S NOT_LOCALISED NavResult OVERSPEED_STOP
    Optional PAUSE_CONFIRM_S PED_ABORT_S PED_RESUME PED_STOP PERSON_BODY_R PERSON_CLEAR_M PLAIN_MODE POLL_S POSE_HZ
    POSE_STALE_S Pose PoseSample PoseTrack PoseWatch RESEND_S REV_BRAKE_S REV_END_M RealNavDriver SETTLE_S
    SMART_MODE SMART_TIMEOUT_S SPEED_FIT_S SPEED_GAP_S SPEED_GUARD_S SPEED_HOLD_S SPEED_WINDOW_S STANDOFF_BAND
    STANDOFF_RANGE START_S STILL_SPEED STOP_MARGIN SUPERVISED_ENV Sequence THROTTLE_TOL TICK_DT_MAX TICK_KEEP
    TURN_GUARD_MIN TURN_STUCK_S TURN_SWEEP_R TWIST_DT TWIST_GAIN TWIST_GAIN_ENV TrackerSource Tuple TwistLink
    VENDOR_VX VendorNav WATCHDOG_STALL_S WATCH_DIR_SPEED WATCH_EVERY WATCH_HOLD_S WATCH_RESENDS _DockBase
    _ShiftFailed _UNCHECKED _off annotations arms_in_carry arms_in_carry_joints backing base_link_z blend_on
    collections compose_pose dataclass detect_people drive_posture field fit_speed fit_velocity g2base gdk_scans
    go_around_on goto2 goto3 head_lidar_detect home_pose maps_root math navi_vx np os overspeed_stop robot_driver
    robot_places smooth supervised_env threading time vendor_pad wrap
""".split()

DRIVER = """
    _ahead _aim _approach _arrive_end _arrived _base_why _cancel _cap _costmap _curvature _depart _dock_at
    _drive_smart _end_remote _enrolled_at _find_new _follow_planned _follow_pose _follow_resend _follow_smart
    _gate_closed _goto3_leg _goto3_obstacles _goto_leg _halt _hold_pause _in_flight _navigate _note _on_face
    _overspeed _own _person_row _replan_loop _replan_room _rev_beyond _rev_evidence _route_heading _send
    _squeeze_mode _squeeze_points _squeeze_switch _squeeze_tick _standoff_obstacles _standstill _sweep_hold
    _sweep_w_now _task _tick _turn_ok _turn_points _vel_mode _wait_clear _wait_state _wait_terminal _watch approach
    arrive_at back_off can_follow close drive_path follow go_around go_to kind navigate_to pose preflight
    standoff_for status status_pose takes_place
""".split()


@pytest.fixture
def made():
    out = []

    def make(**kw):
        d, w, g = fake_driver(**kw)
        out.append((d, w))
        return d, w, g
    yield make
    for d, w in out:
        d.close()
        w.close()


def test_every_name_real_nav_had_is_still_there():
    assert [n for n in NAMES if not hasattr(real_nav, n)] == []
    assert real_nav.RealNavDriver.__module__ == real_nav.__name__  # (the class itself is defined here)


def test_the_driver_has_every_method_it_had():
    assert [n for n in DRIVER if not hasattr(real_nav.RealNavDriver, n)] == []


class _Vendor:
    def __init__(self):
        self.sent = []

    def twist(self, vx, vy, wz):
        self.sent.append((vx, vy, wz))


def test_a_twist_gain_set_on_real_nav_is_what_the_twist_link_divides_by(monkeypatch):
    monkeypatch.setattr(real_nav, "TWIST_GAIN", 2.0)
    v = _Vendor()
    link = real_nav.TwistLink(v)
    try:
        link.send(0.2, 0.1, 0.3)
    finally:
        link.close()
    assert v.sent[0] == pytest.approx((0.1, 0.05, 0.3))  # (the turn rate is sent as meant)
    assert link.last_cmd == (0.0, 0.0, 0.0) and v.sent[-1] == (0.0, 0.0, 0.0)  # close() zeroes


def test_a_twist_gain_set_on_real_nav_is_in_the_drive_log(made, monkeypatch):
    monkeypatch.setattr(real_nav, "TWIST_GAIN", 2.0)
    d, w, g = made()
    d.poses.begin_drive()
    d.poses.note_cmd(0.2, 0.0, 0.0)
    d.poses.poll()
    assert d.poses._drive[-1]["cmd"] == pytest.approx(0.2)
    assert d.poses._drive[-1]["raw"]["sent"] == pytest.approx(0.1)


class _Margin(float):
    """A stop margin that counts each time a loop takes it off the room ahead (`distance - STOP_MARGIN`)."""

    reads = 0

    def __rsub__(self, other):
        self.reads += 1
        return float(other) - float(self)


@pytest.mark.parametrize("planner", [False, True])
def test_a_stop_margin_set_on_real_nav_is_what_the_follow_loops_use(made, monkeypatch, planner):
    """Both velocity loops (the direct follow, and the planner's replanning loop) with something ahead on the line."""
    from roplay.runtime.navigation import replan

    monkeypatch.setenv(replan.FLAG_ENV, "1" if planner else "0")
    margin = _Margin(real_nav.STOP_MARGIN)
    monkeypatch.setattr(real_nav, "STOP_MARGIN", margin)
    d, w, g = made(speedup=10)
    w.obstacles.append(Box(4.0, 0.0))
    d.person = WalkerSource(w, d, walk_s=2.0)
    th, ev, box = _run(d.follow)
    seen = _until(w, lambda: margin.reads > 0, 15)
    ev.set()
    th.join(10)
    assert seen and box["r"].status == "stopped", (margin.reads, box.get("r"))
    assert any(("plan ms" in e) for e in box["r"].events) == planner  # (which loop ran)
