"""nav-follow2 (12-17 robot 1 follow-me): the replay bench, the tracker's LiDAR keep, the swept-turn guard, the enrolment
stamp, the vendor-hold wait, the robot-caused closest."""

import json
import math

import numpy as np
import pytest

from roplay.runtime.navigation import follow_replay as F
from roplay.runtime.navigation import turn_guard
from roplay.runtime.navigation.follow import FollowController, PersonTrack
from roplay.runtime.navigation.person_tracker import PersonTracker


def _box(cx, cy, hx, hy, step=0.02):
    xs, ys = np.arange(cx - hx, cx + hx + 1e-9, step), np.arange(cy - hy, cy + hy + 1e-9, step)
    return np.vstack([np.c_[xs, np.full_like(xs, cy - hy)], np.c_[xs, np.full_like(xs, cy + hy)],
                      np.c_[np.full_like(ys, cx - hx), ys], np.c_[np.full_like(ys, cx + hx), ys]])


# --- the swept-turn guard ------------------------------------------------------------------------------------------
def test_turn_guard_blocks_a_turn_into_a_box_at_the_flank_and_lets_the_other_way_go():
    box = _box(0.05, 0.55, 0.15, 0.12)  # beside the front-left corner (0.40, 0.33): outside the footprint now
    assert turn_guard.turn_blocked(box, 0.0, 0.4)  # left on the spot: the front-left corner swings into it
    assert not turn_guard.turn_blocked(box, 0.0, -0.4)  # right: away
    assert turn_guard.turn_blocked(box, 0.2, 0.4)  # an arc to the left too
    assert not turn_guard.turn_blocked(box, 0.2, 0.0)  # straight on: the forward watch's job, not the turn's


def test_turn_guard_ignores_far_things_points_inside_the_footprint_and_specks():
    assert not turn_guard.turn_blocked(_box(1.5, 0.0, 0.2, 0.2), 0.0, 0.5)  # ahead, out of the corners' reach
    assert not turn_guard.turn_blocked(np.array([[0.1, 0.1]] * 20), 0.0, 0.5)  # inside the footprint: own / touching
    assert not turn_guard.turn_blocked(np.array([[0.05, 0.5], [0.06, 0.5]]), 0.0, 0.5)  # 2 points < MIN_HITS
    assert not turn_guard.turn_blocked(None, 0.0, 0.5)
    assert not turn_guard.turn_blocked(_box(0.05, 0.55, 0.15, 0.12), 0.0, 0.0)  # no turn
    assert not turn_guard.enabled({"ROPLAY_NAV_TURN_GUARD": "0"}) and turn_guard.enabled({})


# --- the tracks ----------------------------------------------------------------------------------------------------
def test_person_track_update_right_after_enrolment_keeps_a_sane_speed():
    tr = PersonTrack(2.0, (1.5, 0.0))
    assert tr.update(2.001, (1.55, 0.0))  # 1 ms later, 5 cm off (the enrolment frame's scatter)
    assert math.hypot(tr.vx, tr.vy) < 0.5  # (before: 0.2 * 0.05 / 0.001 = 10 m/s and the track ran away)


def test_tracker_keeps_the_person_on_a_lidar_clump_while_the_head_misses_then_lets_go():
    tr = PersonTracker(lidar_alone_s=6.0)
    assert tr.start(0.0, [(1.6, 0.0)], (1.5, 0.0))
    pose = (0.0, 0.0, 0.0)
    t, x = 0.0, 1.6
    for _ in range(40):  # 4 s at 10 Hz: the head sees nobody, the torso clump walks away at 0.3 m/s
        t += 0.1
        x += 0.03
        out = tr.update(t, pose, [], [(x, 0.01, 40)])
        assert out.seen and out.source == "lidar"
    assert abs(out.xy[0] - x) < 0.1
    out = tr.update(t + 0.1, pose, [(x + 0.03, 0.0)], [(x + 0.03, 0.0, 40)])
    assert out.source == "head+lidar"
    # a clump outside the gate is not them; past lidar_alone_s without the head: predicted (searching)
    assert not tr.update(t + 0.2, pose, [], [(x + 1.5, 1.5, 40)]).seen
    t2 = t + 0.1 + 6.5
    assert not tr.update(t2, pose, [], [(x + 0.03, 0.0, 40)]).seen
    # the tracker's own default stays the head alone (nav_gaze turns it on for a floor look)
    assert PersonTracker().lidar_alone_s == 0.0


def test_tracker_source_stamps_the_enrolment_when_the_person_was_really_seen(monkeypatch):
    from roplay.runtime.navigation import real_nav

    clock = {"t": 100.0}
    looks = iter([[], [], [], [(1.5, 0.0)]])  # nobody in the first three looks (12-17: the first frame was empty)
    src = real_nav.TrackerSource(lambda pose: (next(looks), []), clock=lambda: clock["t"],
                                 sleep=lambda s: clock.__setitem__("t", clock["t"] + s))
    assert src.start(0.0, (0.0, 0.0, 0.0))
    assert src.last_seen() == pytest.approx(0.3, abs=1e-6)  # (before: 0.0 -- "unseen 0.3 s" on the first tick)


def test_follow_waits_for_the_person_to_move_off_after_a_vendor_hold():
    ctl = FollowController()
    ctl.start(0.0, (1.7, 0.0))
    pose = (0.0, 0.0, 0.0)
    t = 0.0
    for _ in range(5):
        t += 0.05
        cmd = ctl.step(t, 0.05, pose, (1.7, 0.0))
    assert cmd.state == "following"
    ctl.vendor_held()  # the base didn't move for our forward command: the vendor holds for them
    for _ in range(5):
        t += 0.05
        cmd = ctl.step(t, 0.05, pose, (1.75, 0.0))
    assert cmd.state == "holding"
    for _ in range(20):  # they walk on past gap + VENDOR_RESUME: follow again
        t += 0.05
        cmd = ctl.step(t, 0.05, pose, (2.0, 0.0))
    assert cmd.state == "following" and ctl.resume_at is None


# --- the replay bench's measures ------------------------------------------------------------------------------------
def _ticks(robot_x, person_x, dt=0.07):
    return [{"t": i * dt, "wall": 1000.0 + i * dt, "cmd": [0.0, 0.0, 0.0], "pose": [rx, 0.0, 0.0],
             "person": [px, 0.0], "gap": px - rx, "state": "holding"} for i, (rx, px) in enumerate(zip(robot_x, person_x))]


def test_closest_robot_caused_counts_the_robot_closing_in_not_the_person_stepping_in():
    n = 40
    still = _ticks([0.0] * n, list(np.linspace(2.0, 0.7, n)))  # the person walks up to a still robot
    assert F.closest_robot_caused(still) is None
    drive = _ticks(list(np.linspace(0.0, 0.7, n)), [2.0] * n)  # the robot drives up to a still person
    for tk in drive:
        tk["cmd"] = [0.2, 0.0, 0.0]  # (under our forward command)
    assert F.closest_robot_caused(drive) == pytest.approx(1.3, abs=0.03)


def test_stood_gaps_only_once_the_person_stood_long_enough():
    times = [i * 0.1 for i in range(60)]
    xy = [(1.0 + 0.5 * min(t, 2.0), 0.0) for t in times]  # walks 2 s, then stands
    gaps = [p[0] for p in xy]
    got = F.stood_gaps(times, xy, gaps)
    assert got and all(g == pytest.approx(2.0) for g in got)
    assert len(got) <= 60 - 20 - int(F.STAND_MIN_S / 0.1) + 2


def test_align_recovers_the_recording_clock_from_lidar_walls(tmp_path):
    """A robot turning in a 6 x 6 m room; its LiDAR sweeps (base frame) recorded on a clock `off` s behind the wall
    clock: align finds `off` from the walls' sharpness alone."""
    off = 1.234e3
    w0 = 5000.0
    times = np.arange(0.0, 12.0, 0.07)
    ticks = []
    for t in times:
        th = 0.4 * t
        ticks.append({"t": float(t), "wall": w0 + t, "cmd": [0.0, 0.0, 0.4], "pose": [0.3 * math.sin(th), 0.0, th],
                      "odom": [0.3 * math.sin(th), 0.0, th], "odom_t": w0 + t, "odom_stamped": True})
    s = np.arange(-3.0, 3.0, 0.03)
    room = np.vstack([np.c_[s, np.full_like(s, 3.0)], np.c_[s, np.full_like(s, -3.0)], np.c_[np.full_like(s, 3.0), s],
                      np.c_[np.full_like(s, -3.0), s]])
    (tmp_path / "meta.json").write_text(json.dumps({"joints": {}}))
    for k, t in enumerate(np.arange(0.5, 11.5, 0.1)):
        th = 0.4 * t
        x = 0.3 * math.sin(th)
        c, si = math.cos(th), math.sin(th)
        d = room - [x, 0.0]
        base = np.c_[c * d[:, 0] + si * d[:, 1], -si * d[:, 0] + c * d[:, 1], np.full(len(d), 0.5)]
        st = w0 + t - off
        np.savez(tmp_path / f"lidar_front_{k + 1:05d}.npz", stamp=st, arrival=st + 0.02, joints=json.dumps({}),
                 points=base.astype(np.float32))
    rec = F.Recording(str(tmp_path), sources=("lidar_front",))
    got = F.align(ticks, rec, guess=off + 0.8, span=1.5)
    assert got == pytest.approx(off, abs=0.05)


def test_lidar_column_confirms_a_person_and_not_a_low_thing():
    """12-17 run c: a person 2 m out behind a 0.5 m box -- the head never saw them; their torso clump's LiDAR column
    (top 1.2-1.6 m) confirms them, so LIDAR_ALONE_S doesn't run out; a chair-height clump (top ~0.9 m) doesn't, nor a
    shelf (returns over 2.1 m), and the ceiling (over COLUMN_CEIL) is ignored."""
    from roplay.runtime.navigation.person_tracker import lidar_people, lidar_person

    rng = np.random.default_rng(0)

    def column(cx, cy, z0, z1, n=400):
        return np.c_[cx + rng.uniform(-0.15, 0.15, n), cy + rng.uniform(-0.15, 0.15, n), rng.uniform(z0, z1, n)]
    ceiling = np.c_[rng.uniform(0.5, 4, 3000), rng.uniform(-2, 2, 3000), np.full(3000, 3.1)]
    pts = np.vstack([column(2.0, 0.0, 0.3, 1.6), column(2.0, 1.2, 0.3, 0.95), column(2.0, -1.2, 0.3, 2.3), ceiling])
    got = {round(c[1]): lidar_person(c) for c in lidar_people(pts, 0.0, (0.0, 0.0, 0.0))}
    assert got == {0: True, 1: False, -1: False}

    tr = PersonTracker(lidar_alone_s=6.0)
    assert tr.start(0.0, [(2.1, 0.0)], (1.5, 0.0))
    for k in range(1, 120):  # 12 s, head blind, the person's column every sweep: kept all along
        out = tr.update(0.1 * k, (0.0, 0.0, 0.0), [], [(2.1, 0.0, 60, 1.4)])
        assert out.seen and out.source == "lidar"
    tr = PersonTracker(lidar_alone_s=6.0)
    assert tr.start(0.0, [(2.1, 0.0)], (1.5, 0.0))
    seen = [tr.update(0.1 * k, (0.0, 0.0, 0.0), [], [(2.1, 0.0, 60, 0.9)]).seen for k in range(1, 120)]
    assert all(seen[:55]) and not any(seen[65:])  # a low column: the 6 s limit as before


def test_detour_steps_round_a_box_on_the_line_to_the_person_toward_their_side():
    """12-17 run c: a 0.3 m box 0.4 m ahead of the bumper, a bit off-centre; the person 2 m out behind it."""
    from roplay.runtime.navigation import follow_avoid

    box = _box(0.95, -0.08, 0.15, 0.15)  # off to the right a little: round its left side is shorter
    assert not follow_avoid.line_clear(box, 0.0, 0.8)
    h = follow_avoid.detour(box, 0.0)
    assert h is not None and 0.2 < h < 1.2  # left, not a U-turn
    assert follow_avoid._free(box, h) >= follow_avoid.DETOUR_CLEAR
    assert follow_avoid.detour(None, 0.3) == pytest.approx(0.3)  # nothing in the way: straight at them
    wall = np.vstack([np.c_[np.full(200, 0.7), np.linspace(-3, 3, 200)]])
    assert follow_avoid.detour(wall, 0.0) is None  # a wall: no heading clears it (the planner's follow then)


def test_follow_steps_round_a_box_in_front_and_catches_up_in_the_twin():
    """The robot's own follow loop (fake vendor, smart-mode hold modelled): before, it held / crawled at the box until
    the person was lost (12-17 run c); now it steps round within a second and stands at the gap, no contact."""
    from roplay.runtime.navigation import smooth_twin

    m = smooth_twin.run("follow_box_front", 0)
    assert m["contact"] == 0 and m["min_clear"] > 0.03, m
    assert m["end_gap_person"] < 1.6 and m["searching"] == 0.0, m


def test_follow_stops_at_once_when_the_person_comes_in_fast():
    """12-17 gaze run: someone crossing back in at ~1.2 m/s; the command must not ramp down over the lag while the
    robot still closes in (the 1.15 m robot-caused bar)."""
    ctl = FollowController()
    ctl.start(0.0, (2.0, 0.0))
    pose, t = (0.0, 0.0, 0.0), 0.0
    for k in range(30):  # following one walking away: up to speed
        t += 0.05
        ctl.step(t, 0.05, pose, (2.0 + 0.3 * t, 0.0))
        ctl.v = min(ctl.v, 0.3)
    assert ctl.v > 0.2
    x = 2.0 + 0.3 * t
    out = []
    for k in range(20):  # they turn and come straight back at 1.2 m/s
        t += 0.05
        x -= 0.06
        cmd = ctl.step(t, 0.05, pose, (x, 0.0))
        out.append((round(x, 2), cmd.v))
    assert all(v == 0.0 for x_, v in out if x_ < 1.5), out


# --- backing (docs/research/nav_backing.md) -------------------------------------------------------------------------
def test_follow_gives_way_to_a_person_walking_in_back_to_the_stand_off():
    """They walk in from 1.3 m and stop 0.85 m from it: it backs (<= 0.15 m/s) facing them, on to the ~1.2 m stand-off
    (12-18 R1b: it stopped at 1.0 m; the user expected the stand-off back), then holds."""
    from roplay.runtime.navigation.base_limits import PED_STOP
    from roplay.runtime.navigation.follow import GIVING_WAY

    ctl = FollowController()
    ctl.start(0.0, (1.3, 0.0))
    rx, t, x = 0.0, 0.0, 1.3
    states, vmin = [], 0.0
    for _ in range(200):
        t += 0.05
        x = max(0.85 + rx * 0, x - 0.02) if t < 1.0 else x  # walk in at 0.4 m/s for ~1 s, then stand
        cmd = ctl.step(t, 0.05, (rx, 0.0, 0.0), (x, 0.0))
        rx += cmd.v * 0.05
        states.append(cmd.state)
        vmin = min(vmin, cmd.v)
    assert GIVING_WAY in states and -0.15 - 1e-9 <= vmin < -0.05
    assert cmd.state != GIVING_WAY and cmd.v == 0.0
    assert abs((x - rx) - PED_STOP) < 0.08, x - rx


def test_trail_room_is_the_driven_floor_behind_and_ages_out():
    from roplay.runtime.navigation import backing

    tr = backing.Trail()
    for k in range(60):  # drove 3 m along +x, now at x = 2.95 facing +x
        tr.add(float(k) * 0.2, (0.05 * k, 0.0, 0.0))
    t_now = 12.0
    room = tr.room(t_now, (2.95, 0.0, 0.0))
    assert 2.3 < room < 2.8  # back to the trail's start, less the footprint behind base_link, + the off-trail step
    assert tr.room(t_now, (2.95, 0.0, math.pi / 2)) == pytest.approx(backing.OFF_TRAIL_M)  # turned: nothing driven behind
    assert tr.room(t_now + backing.TRAIL_AGE_S + 13.0, (2.95, 0.0, 0.0)) == pytest.approx(backing.OFF_TRAIL_M)  # stale
    assert backing.reverse_speed(2.0, None) == pytest.approx(backing.REV_MAX)
    assert backing.reverse_speed(2.0, 0.05) == 0.0 and backing.reverse_speed(0.0, None) == 0.0


def test_robot_caused_closest_counts_only_our_forward_commands():
    n = 40
    ticks = _ticks(list(np.linspace(0.0, 0.5, n)), [1.6] * n)  # the base rolls in 0.5 m ...
    assert F.closest_robot_caused(ticks) is None  # ... with no forward command of ours (the vendor's own motion)
    assert F.closest_uncommanded(ticks) == pytest.approx(1.1, abs=0.03)
    for tk in ticks:
        tk["cmd"] = [0.2, 0.0, 0.0]
    assert F.closest_robot_caused(ticks) == pytest.approx(1.1, abs=0.03) and F.closest_uncommanded(ticks) is None


@pytest.mark.parametrize("scene", ["follow_walk_in", "follow_walk_in_box"])
def test_follow_backs_along_its_trail_and_the_rear_watch_holds_it_in_the_twin(scene):
    from roplay.runtime.navigation import smooth_twin

    m = smooth_twin.run(scene, 0)
    assert m["contact"] == 0 and m["rev_max"] <= 0.15 + 0.02, m
    if scene == "follow_walk_in":
        # (nav-overnight: the person walks back past the robot's own start; it backs to its trail's end + the 10 cm
        # step and holds there -- ~0.95 m -- instead of on blind past it, as the unbounded trail let it before)
        assert m["reversed_m"] > 1.0 and m["end_gap_person"] > 0.9, m
    else:  # a box put down behind it: the reverse stops short of it
        assert 0.1 < m["reversed_m"] < 1.0 and m["min_clear"] > 0.03, m


def test_self_mask_learns_what_rides_with_the_robot_through_a_probe_turn_not_the_world():
    """12-18 R1: a strap 1-4 cm outside the footprint's left side blocked 79 % of the turns. A blocked turn whose hits
    all sit on the skin for 3 s may probe 0.12 rad; returns that keep their base-frame spot through it are the robot's
    own; a world thing there shifts and stays an obstacle."""
    strap = np.array([[x, y] for x in np.arange(0.04, 0.11, 0.01) for y in (0.345, 0.355)])
    for attached in (True, False):
        m = turn_guard.SelfMask()
        th, t = 0.0, 0.0
        for k in range(60):  # 3 s still, then the probe turn at 0.4 rad/s
            t += 0.1
            c, s = math.cos(th), math.sin(th)
            pts = strap if attached else np.c_[c * strap[:, 0] + s * strap[:, 1], -s * strap[:, 0] + c * strap[:, 1]]
            m.update(t, (0.0, 0.0, th), pts)
            hits = turn_guard.sweep_hit_points(m.filter(pts), 0.0, 0.4)
            if len(hits) >= turn_guard.MIN_HITS:
                if m.probe(t, (0.0, 0.0, th), hits):
                    th += 0.04
            elif attached:
                break
        if attached:
            assert m.cells and not len(turn_guard.sweep_hit_points(m.filter(strap), 0.0, 0.4)), (th, len(m.cells))
        else:
            assert not m.cells and th <= turn_guard.PROBE_MAX + 0.05, th  # the probe stopped; the world point stays


def test_self_mask_never_takes_a_wall_alongside_for_the_robot():
    """Driving along a wall 3 cm off its side: the wall looks the same in the base frame all the way (it slides along
    itself), but it runs past the skin region: never the robot's own."""
    m = turn_guard.SelfMask()
    xs = np.arange(-2.0, 2.0, 0.02)
    for k in range(80):
        x0 = 0.03 * k  # forward at 0.3 m/s, 10 Hz
        wall = np.c_[xs - (x0 % 0.02), np.full(len(xs), 0.36)]
        m.update(0.1 * k, (x0, 0.0, 0.0), wall)
    assert not m.cells


def test_turn_points_ask_the_floor_watch_now_not_the_last_forward_check():
    """12-18 clear_r1b: turning on the spot runs no forward check, so `last_floor` (the person's feet seen beside the
    front at 47 s) stayed in the turn guard's points for 12 s of 'turn' holds; the floor watch asked now has let go."""
    from types import SimpleNamespace

    from roplay.runtime.navigation.real_nav import Budget, LidarGuard

    g = object.__new__(LidarGuard)
    g.watch = SimpleNamespace(obstacles=lambda scans: np.zeros((0, 2)))
    g.scans = lambda: []
    g.budget = Budget()
    g.last_floor = _box(0.3, 0.45, 0.1, 0.1)  # stale: beside the front-left corner
    g.floor = SimpleNamespace(obstacles=lambda direction, speed: np.zeros((0, 2)))  # now: nothing there
    assert not turn_guard.turn_blocked(g.turn_points(), 0.0, 0.4)
    g.floor = SimpleNamespace(obstacles=lambda direction, speed: _box(0.3, 0.45, 0.1, 0.1))
    assert turn_guard.turn_blocked(g.turn_points(), 0.0, 0.4)


def test_follow_turns_to_face_a_person_who_walks_round_behind_it_in_the_twin():
    """12-18 clear_r1b: the user walked round to its left-rear at 0.8-1.5 m and it froze ('turn' held, 'searching').
    Twin: the head can't see past its reach, the LiDAR keeps them; it turns (and gives way) to face them."""
    from roplay.runtime.navigation import smooth_twin

    m = smooth_twin.run("person_behind_close", 0)
    assert m["contact"] == 0 and m["end_bearing"] < 0.5 and m["searching"] < 0.1, m


def _merged_counter_scan(person_xy=(-1.0, 0.0)):
    """Base-frame LiDAR points: a 1.6 m counter top at 0.9 m along y = person's y + 0.25 behind the robot, and a person
    pressed against it (their torso merges with the counter's edge in the torso band; only they reach the chest band)."""
    px, py = person_xy
    pts = []
    for x in np.arange(px - 0.8, px + 0.8, 0.02):  # the counter's face and top, 0.80-0.95 m over the floor
        for z in np.arange(0.80, 0.96, 0.03):
            pts.append((x, py - 0.25, z))
    for a in np.linspace(0, 2 * np.pi, 40, endpoint=False):  # the person: a 0.18 m torso ring 0.85-1.45 m up
        for z in np.arange(0.85, 1.46, 0.05):
            pts.append((px + 0.18 * np.cos(a), py + 0.12 * np.sin(a), z))
    return np.array(pts) - [0.0, 0.0, 0.067]


def test_a_person_pressed_against_a_counter_keeps_the_track_by_the_chest_band_only(monkeypatch):
    """nav-overnight fix 2: the merged torso clump (too wide) gives a KEEP-only chest piece: it keeps an existing track
    within KEEP_M, never confirms one (head_seen) and never starts one."""
    from roplay.runtime.navigation import person_tracker as pt

    assert not [c for c in pt.lidar_people(_merged_counter_scan(), 0.067, (0.0, 0.0, 0.0)) if pt.keep_only(c)]  # off
    monkeypatch.setenv(pt.KEEP_ENV, "1")
    cl = pt.lidar_people(_merged_counter_scan(), 0.067, (0.0, 0.0, 0.0))
    keep = [c for c in cl if pt.keep_only(c)]
    assert keep and all(not (len(c) > 4 and c[4]) or math.dist(c[:2], (-1.0, 0.0)) < 0.2 for c in cl)
    assert not [c for c in cl if not pt.keep_only(c) and math.dist(c[:2], (-1.0, 0.0)) < 0.5]  # merged: no torso clump
    tr = pt.PersonTracker(lidar_alone_s=6.0)
    assert not tr.start(0.0, [], (-1.0, 0.0))  # a keep piece never starts a track (start takes the head's people)
    assert tr.start(0.0, [(-1.05, 0.02)], (-1.0, 0.0))
    seen0 = tr.head_seen
    out = tr.update(0.5, (0.0, 0.0, 0.0), [], cl)
    assert out.seen and out.source == "keep"  # kept by the chest piece
    assert tr.head_seen == seen0  # never confirmed by it
    far = [(c[0] + 0.6, c[1], c[2], c[3], True) for c in keep]  # a piece 0.6 m off the track: not theirs
    tr2 = pt.PersonTracker(lidar_alone_s=6.0)
    tr2.start(0.0, [(-1.05, 0.02)], (-1.0, 0.0))
    assert not tr2.update(0.5, (0.0, 0.0, 0.0), [], far).seen


def test_follow_drives_blended_arcs_in_open_space_without_turn_on_the_spot_swivels():
    """nav-overnight fix 3: in the empty room (12-18 run 140957's scene) the follow blends turn and drive -- no turn on
    the spot right before a drive (the steerable wheels' re-steer), drives at what the person asks for."""
    from roplay.runtime.navigation.smooth_twin import run

    m = run("follow_empty", 0)
    assert m["contact"] == 0 and m["swivels"] <= 2, m
    assert m["following_open"] >= 0.9 and m["cmd_desire_open"] >= 0.88, m
    assert m["closest_robot"] is None or m["closest_robot"] >= 1.15


def test_keep_pieces_never_shut_the_gate_on_the_person_or_creep_along_a_rail():
    """nav-overnight fix 2 (the 12-17 gaze run): a keep piece holds the track where they were last seen, never renews
    the sighting -- the gate keeps growing, so the head takes the person back 0.8 m away -- and a piece further than
    KEEP_M from that sighting (the next post of a rail) is not taken."""
    from roplay.runtime.navigation import person_tracker as pt

    tr = pt.PersonTracker(lidar_alone_s=6.0)
    assert tr.start(0.0, [(-1.0, 0.0)], (-1.0, 0.0))
    piece = (-1.05, 0.05, 20, math.nan, True, (-1.9, -0.3, -0.1, 0.3))
    for k in range(1, 6):
        assert tr.update(0.1 * k, (0.0, 0.0, 0.0), [], [piece]).source == "keep"
    assert tr.gate(0.5) > pt.GATE0 + 0.5  # still growing: unseen since t = 0
    out = tr.update(0.6, (0.0, 0.0, 0.0), [(-1.0, 0.8)], [piece])  # the head sees them 0.8 m off: taken back
    assert out.seen and out.source == "head" and math.dist(out.xy, (-1.0, 0.8)) < 0.4
    tr2 = pt.PersonTracker(lidar_alone_s=6.0)
    tr2.start(0.0, [(-1.0, 0.0)], (-1.0, 0.0))
    assert tr2.update(0.2, (0.0, 0.0, 0.0), [], [(-1.5, 0.35, 20, math.nan, True)]).source != "keep"  # 0.6 m on
    out = tr2.update(0.3, (0.0, 0.0, 0.0), [], [(-1.1, 0.1, 20, math.nan, True, (-1.9, 0.5, -0.1, 0.9))])
    assert out.source != "keep"  # they aren't inside that merged clump: not pressed against it


def test_the_off_trail_step_is_measured_from_the_trail_not_granted_again_each_tick():
    """nav-overnight (simbench procthor 0): a follow that never drove forward backed away 1.5 m blind, OFF_TRAIL_M at a
    time -- the reverse's own poses stretched the trail and a short trail re-granted the step from every pose."""
    from roplay.runtime.navigation import backing

    tr = backing.Trail()
    tr.add(0.0, (0.0, 0.0, 0.0))  # enrolled here, never drove forward
    assert tr.room(1.0, (0.0, 0.0, 0.0)) == pytest.approx(backing.OFF_TRAIL_M)
    assert tr.room(1.0, (-0.11, 0.0, 0.0)) < backing.OFF_TRAIL_M - 0.005  # 11 cm back: the step is being used up
    assert tr.room(1.0, (-0.21, 0.0, 0.0)) == 0.0  # used up: no more reversing off the driven floor
