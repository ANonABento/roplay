"""real_nav's settings: the timings, speeds, bands and flags of the robot's base driver (split out of real_nav.py;
real_nav re-exports every name, so `real_nav.X` and `from ...real_nav import X` work as before)."""

from __future__ import annotations

import math
import os

from roplay.runtime.g2 import g2base
from roplay.runtime.navigation.base_limits import PED_ABORT_S, VENDOR_VX

# --- timing ------------------------------------------------------------------------------------------------------
POSE_HZ = 10.0  # Hz, map pose poll (plan §2 watches loc at 5 Hz; 10 Hz for the map dot and the arrival check)
POSE_STALE_S = 0.5  # s: a pose older than this (5 missed polls) is no pose
POLL_S = g2base.POLL_S  # s, the nav loop's tick: the gate is read every 50 ms (as g2base)
TWIST_DT = 0.05  # s, follow's twist period (20 Hz; plan §5: renewed every 50 ms)
WATCHDOG_STALL_S = 0.15  # s: our twist loop silent this long -> the watchdog sends zero (inside SMART_TIMEOUT_S 0.2)
WATCH_EVERY = 2  # nav ticks per LiDAR watch check: 10 Hz, the Mid-360's sweep rate (profile lidars.rate_hz)
SETTLE_S = g2base.SETTLE_S  # s: the parking roll after a task ends (11-28: ~3-4 cm) before the arrival is judged
NEW_TASK_S = g2base.NEW_TASK_POLLS * g2base.POLL_S  # s a just-sent task gets to show in the task state
START_S = 10.0  # s: a task's fixed allowance (set-up of the wheels, the planner; ours)
NAVI_MIN_SPEED = 0.1  # m/s: the slowest average a navigation may take before it times out (ours: a third of 0.3)
PAUSE_CONFIRM_S = 1.0  # s: pause_task / resume_task must show in the task state within this, else cancel / re-send
BRAKE_WAIT_S = 3.0  # s a cancel gets to bring the base to a standstill (0.7 m/s at 1.0 m/s^2: 0.7 s, plus the task)
STILL_SPEED = 0.05  # m/s: slower than this is standing still: ~3x the speed noise a 3 mm pose scatter gives over
#                     SPEED_WINDOW_S (sqrt(2) x 3 mm / 0.3 s = 0.014 m/s per axis; the SLAM's real scatter: N2)
WATCH_DIR_SPEED = 0.1  # m/s: slower than this the measured heading is noise: the watch looks toward the goal instead
SPEED_WINDOW_S = 0.3  # s of pose history a speed is measured over (3 polls)
SPEED_FIT_S = 1.0  # s of poses a drive log's speed is fitted over (10 polls: a least-squares slope, the read-time
#                    jitter averages out; nav4 speed truth)
# speed truth 12-17 (robot S1: the map pose repeated on consecutive reads, then jumped; no stamp came back, so `map`
# and `map_read` were one estimator and peaked at 2x their median): a pose read twice is one sample (PoseTrack), a new
# one is placed between the read that didn't have it and the read that did, and the speed is a least-squares fit over
# the window, not two points
SPEED_GUARD_S = 0.5  # s the live speed (`PoseWatch.speed`: the watch, the stand-still checks, the brake tests) is
#                     fitted over: on the fake with the robot's shape (output held 0.1-0.25 s, reads late) its peaks
#                     are 1.15-1.25 x the true speed, where SPEED_WINDOW_S's two points gave 1.3-2 x; 0.1 s more lag
SPEED_HOLD_S = 0.5  # s an unchanged pose may repeat before it counts as a sample (the base is still, or the SLAM froze);
#                     shorter, a normal output gap (12-17: up to ~0.3 s) read as a stop and pulled the speed down
SPEED_GAP_S = 0.5  # s: a read further than this after the previous one is placed at its own time (no midpoint)
CRUISE_S = SPEED_FIT_S + 0.3  # s the command must have held (within CRUISE_TOL) for a tick to count as steady cruise:
#                               the 1 s fit's window plus the base's response
CRUISE_TOL = 0.03  # relative: commands within 3 % are the same speed
CRUISE_MIN = 0.1  # m/s: slower commands are not a speed test (the 3 mm pose scatter is a large share of them)
CMD_KEEP = 64  # commands kept (TWIST_DT 50 ms: 3.2 s, over CRUISE_S)
LOC_LOST_S = 1.0  # s of loc_state != 0 while driving before the drive is cancelled
LOC_CONF_MIN = 50.0  # loc_confidence below this = not localised (navigation_plan_1211 test 2: ">= 50, to calibrate")
WATCH_HOLD_S = PED_ABORT_S  # s an obstacle may stay in the way before the drive gives up (vendor hold-then-abort)
WATCH_RESENDS = 3  # goals sent again after the watch cleared, per go_to
OVERSPEED_STOP = 1.25  # x the vendor's own top speed: faster than this is something wrong -> cancel
RESEND_S = 1.0  # s between follow's fallback goals (plan §5: Nav2's follow_point pattern, ~1 Hz)
BUDGET_KEEP = 2000  # samples kept per budget
TICK_KEEP = 12000  # velocity ticks kept for the stage summaries (10 min at 20 Hz)
BARE_KTH = 2  # nav-smooth: bare_gap's order statistic (the 3rd nearest contact: one or two stray returns don't count)
HOLD_PROGRESS_M = 0.10  # m moved since a hold began before its wait starts over (nav-smooth: a stall retried and held
#                         again in place is the same hold: "blocked" comes after WATCH_HOLD_S, not never)
TURN_SWEEP_R = 0.53  # m: a turn on the spot sweeps the footprint's corners to hypot(0.40, 0.33) = 0.519 m (+1 cm; the
#                      planner keeps 0.58 where it turns: a wall there with the Mid-360's 2 cm range noise puts < 1 % of
#                      its points under 0.53 -- at 0.55 enough did to hold every turn by a wall, twin 12-15)
BACKOFF_SPEED = 0.10  # m/s reversing after a blocked drive (a third of the ceiling: the rear watch's strip is short)
MIN_BACKOFF = 0.02  # m/s: the slowest reverse command short of stopping
TURN_GUARD_MIN = math.radians(10)  # rad: a smaller turn left (a heading trim at a table spot) moves a corner < 9 cm: unguarded
STANDOFF_BAND = (0.05, 1.80)  # m over the floor: what a stand-off keeps clear of (explore.OBST_BAND: the base and the
#                               carried arms; the vendor's costmap holds table tops, robot 12-15: refused at a table edge)
AIM_BAND = (0.05, 1.00)  # m over the floor: the face fit before the final approach (_aim): the legs and the top's edge
AIM_SWEEPS = 3  # LiDAR sweeps merged for it (dock.SWEEPS)
AIM_EXPECT_TOL = 0.15  # m: the face within this of where the place says (dock.EXPECT_TOL 0.10 + the eyes' 5 cm)
AIM_MAX_SHIFT = 0.15  # m: a fit moving the goal more than this isn't the place's face (a wall behind, a box beside)
AIM_END_IN = 0.10  # m: the face's ends kept out of the fit (a corner, a leg)
AIM_HALF_MAX = 0.60  # m either side of the spot measured at most (a 3 m conveyor: the part in front)
AIM_MAX_TURN = math.radians(12)  # rad: same for the heading (the room-1 twin's far shelf: 8 deg off)
FOOTPRINT_FRONT = 0.40  # m base_link -> the bumper (watch.FOOTPRINT[0])
STANDOFF_RANGE = 3.0  # m: LiDAR points this near count for a stand-off (lidar.OBSTACLE_RANGE)
APPROACH_K_YAW = 1.0  # 1/s: the approach's heading trim gain (capped at arrive.APPROACH_WZ)
HALT_END, HALT_HOLD = "end", "hold"
_UNCHECKED = object()  # drive_path's turn guard before its first LiDAR check  # _halt: the velocity loop ends (its result filled) / holds (paused)

SUPERVISED_ENV = "ROPLAY_NAV_SUPERVISED"  # "1": someone at the e-stop; normal_navi (0.7 m/s) allowed under the ceiling
NAVI_SPEED_WHY = ("go_to drives through the vendor's normal_navi at its own 0.7 m/s (it has no speed input), and our "
                  f"ceiling is 0.3 m/s until the N4 braking test: run it supervised ({SUPERVISED_ENV}=1, someone at the "
                  "e-stop) or switch the speed setting to `vendor` after N4")
NOT_LOCALISED = "I'm not sure where I am; drive me to home and relocalise first"


NAVI_VX_ENV = "ROPLAY_NAV_NAVI_VX"


def navi_vx(env=None) -> float:
    """nav-goto3: normal_navi's top speed as the vendor is configured (ROPLAY_NAV_NAVI_VX, m/s: set it when the
    vendor's MPPI vx_max is changed; unset = VENDOR_VX 0.7): the speed our watch's stop band assumes while it drives."""
    v = (os.environ if env is None else env).get(NAVI_VX_ENV, "").strip()
    try:
        return min(VENDOR_VX, max(0.05, float(v))) if v else VENDOR_VX
    except ValueError:
        return VENDOR_VX


def supervised_env(env=None) -> bool:
    return (os.environ if env is None else env).get(SUPERVISED_ENV, "").strip().lower() in ("1", "true", "on", "yes")


# follow's tracker keeps the person on a LiDAR torso clump alone (in the gate of the track) this long after the head
# last saw them: person_tracker.LIDAR_ALONE_S, the one setting (nav_gaze's floor looks use the same). 12-17 robot 1
# follow (follow_replay): 31 % of the ticks were 'searching' and in 95 % of those the head saw nobody while a torso clump
# sat within 0.6 m of the track -- the drive pitch's view cuts a person off at 1.2-2 m (head people in 56 % of frames at
# 1.2-1.6 m, 33 % at 1.6-2 m); the longest such stretch was 4.3 s, standing 1.9 m out
from roplay.runtime.navigation.person_tracker import LIDAR_ALONE_S as FOLLOW_LIDAR_ALONE_S  # noqa: E402, F401
GO_AROUND_ENV = "ROPLAY_FOLLOW_GO_AROUND"  # =0: the direct follow holds at what's in the way (before nav-follow2)
BLEND_ENV = "ROPLAY_FOLLOW_BLEND"  # "0": turn on the spot as before (A/B)
BLEND_BEARING = 0.6  # rad: the person this far off the heading at most for the blended arc (cos 0.83 of the speed)
BLEND_DESIRE = 0.05  # m/s: the controller wants to drive
ARC_K = 2.0  # 1/m: the tightest arc while blending (0.5 m radius: the front wheels steer ~42 deg at any speed)
ARC_V_MIN = 0.02  # m/s: slower than this the arc is no turn (a held start waits with the wheels straight)
TICK_DT_MAX = 0.12  # s: the longest tick the follow's ramp counts (12-18 robot ticks: p50 ~0.08 s)
THROTTLE_TOL = 0.02  # m/s: sent this much under the controller's desire = throttled (the tick's `held` names why)
PERSON_CLEAR_M = 0.80  # m: the followed person's middle at least this far from base_link is clear of the turning
#                       footprint (corners sweep 0.52 m + the 0.05 margin; their front is ~0.15 m nearer than their middle)
PERSON_BODY_R = 0.30  # m round their middle: their own body / legs / feet, left out of the turn guard's points then
BACKOUT_M = 1.0  # m a boxed-in follow backs out along its trail at most before the planner's follow takes over
BACKOUT_MIN_M = 0.30  # m of trail needed behind to start backing out (and backed before a detour may start)
BACKOUT_S = 12.0  # s a back-out may take
REV_END_M = 0.03  # m of evidence room left behind that ends a back-out (nav-giveway2, ROPLAY_GIVEWAY_SEEN=1: the trail's
#                   end was OFF_TRAIL_M; the reverse there is held anyway, so the planner's follow takes over)
REV_BRAKE_S = 0.6  # s after our last reverse command the base's backward drift still counts as ours (nav-giveway2's
#                    measure: LAT_CMD + the 0.15 m/s reverse braked at 0.5 m/s^2; follow_replay's 0.6 s window)
TURN_STUCK_S = 1.5  # s the turn guard may hold a needed turn (bearing past 0.35 rad) before backing out
DETOUR_MAX_S = 8.0  # s a step round may take before follow goes back to straight at the person
DETOUR_MAX_M = 1.5  # m it may cover
K_TURN_DETOUR = 2.0  # 1/s, turn rate per radian toward the detour heading (the turn ceiling caps it)
GO_AROUND_S = 0.6  # s the direct follow may be held / crawl short of something on the line to the person before the
#                    planner's follow takes over (12-17 run c: a box 0.4 m ahead, 10 s at 0-0.04 m/s, person lost)
HANDOVER = "handover"  # _follow_smart's result status for that (follow() goes on with _follow_planned)


def blend_on(env=None) -> bool:
    return (os.environ if env is None else env).get(BLEND_ENV, "1") != "0"


def go_around_on(env=None) -> bool:
    return (os.environ if env is None else env).get(GO_AROUND_ENV, "1") != "0"


LIDAR_ALONE_ENV = "ROPLAY_FOLLOW_LIDAR_ALONE_S"  # another value (0: the head alone, as before nav-follow2: A/B benches)


def tuned():
    """The real_nav module, looked up when called. Its TWIST_GAIN and STOP_MARGIN are set at run time (speed_truth's
    S1 run sets real_nav.TWIST_GAIN, nav_simbench's margin sweep real_nav.STOP_MARGIN), so the code in the real_nav_*
    modules that reads them goes through here instead of importing a copy that would not follow."""
    from roplay.runtime.navigation import real_nav

    return real_nav
