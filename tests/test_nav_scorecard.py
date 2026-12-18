"""nav-overnight: the navigation scorecard (nav_card) and the follow shadow replay (follow_shadow)."""

import math
import os
import threading

import pytest

from roplay.runtime.navigation import nav_card as C
from roplay.runtime.navigation.follow_shadow import VClock


def _tk(t, state="following", cmd=0.3, desire=0.3, gap=2.0, held=None, w=0.0, person=(2.0, 0.0), **kw):
    d = {"t": t, "state": state, "cmd": [cmd, 0.0, w], "desire": desire, "gap": gap, "person": list(person)}
    if held:
        d["held"] = held
    d.update(kw)
    return d


def test_tick_metrics_open_share_unnamed_and_the_gaze_start_hold():
    ticks = [_tk(i * 0.05) for i in range(20)]
    ticks += [_tk(1.0 + i * 0.05, cmd=0.0, held="gaze", throttle=["gaze"]) for i in range(10)]  # a 0.5 s start hold
    ticks += [_tk(1.5 + i * 0.05, cmd=0.1) for i in range(5)]  # unnamed throttle
    ticks += [_tk(1.75 + i * 0.05, state="holding", desire=0.0, cmd=0.0, gap=1.3) for i in range(5)]  # not open
    m = C.tick_metrics(ticks)
    assert m["open_ticks"] == 35 and m["following_open"] == 1.0
    assert m["unnamed"] == 5
    assert m["gaze_start_holds"] == 1 and abs(m["gaze_start_max_s"] - 0.5) < 1e-6
    assert m["cmd_desire_open"] < 0.75


def test_tick_metrics_track_jumps_and_cable_turn_holds_apart():
    ticks = [_tk(0.0, det=[2.0, 0.0]), _tk(0.05, person=(2.0, 0.2), det=[2.0, 0.3]),  # a walker: no jump
             _tk(0.1, person=(2.0, 0.62), held="turn", cable=True),
             _tk(0.15, held="turn", person=(3.0, 0.62), det=[3.1, 0.7])]  # 1 m in 0.1 s: someone / something else
    m = C.tick_metrics(ticks, clear=True)
    assert m["track_jumps"] == 1 and m["turn_holds"] == 1 and m["turn_holds_cable"] == 1


def test_phantom_holds_count_only_obstacles_short_of_the_person():
    person_legs = _tk(0.0, held="hold gap", ahead=1.4, gap=2.0)  # the strip meets them (~1.6 m from base_link)
    phantom = _tk(0.05, held="hold gap", ahead=0.5, gap=2.0)
    m = C.tick_metrics([person_legs, phantom], clear=True)
    assert m["phantom_holds"] == 1


def test_give_way_settle_reads_the_gap_after_backing_ends():
    ticks = [_tk(i * 0.1, state="giving way", cmd=-0.1, gap=0.9 + 0.03 * i) for i in range(10)]
    ticks += [_tk(1.0 + i * 0.1, state="holding", cmd=0.0, desire=0.0, gap=1.2) for i in range(15)]
    assert C.settle_gaps(ticks) == [1.2]


def test_compare_flags_worse_beyond_noise_and_the_gate():
    base = {"real": {"following_open": 0.95, "unnamed": 0}, "twin": {"room1": {"t1_done": "24/24"}}}
    new = {"real": {"following_open": 0.94, "unnamed": 2}, "twin": {"room1": {"t1_done": "23/24"}}}
    rows = {r["key"]: r for r in C.compare(base, new)}
    assert not rows["real.following_open"]["worse"]  # within 0.02
    assert rows["real.unnamed"]["worse"] and rows["twin.room1.t1_done"]["worse"]
    ok, bad = C.gate(list(rows.values()))
    assert not ok and "real.unnamed" in bad


def test_vclock_steps_to_the_robots_own_tick_times_in_its_thread_only():
    c = VClock(0.0, [0.08, 0.16, 0.30])
    ev = threading.Event()
    c.wait(ev, 0.05)
    assert abs(c() - 0.08) < 1e-9
    c.wait(ev, 0.05)
    c.wait(ev, 0.05)
    assert abs(c() - 0.30) < 1e-9
    c.wait(ev, 0.05)  # past the last tick: TWIST_DT steps
    assert abs(c() - 0.35) < 1e-9
    out = []
    th = threading.Thread(target=lambda: out.append(c.wait(ev, 0.05)))
    th.start()
    th.join()
    assert abs(c() - 0.35) < 1e-9  # another thread doesn't move the replay's time


def _recording(name):
    try:
        root = C.data_root()
    except FileNotFoundError:
        return None
    run = next(r for r in C.RUNS if r.name == name)
    nav = os.path.join(root, "robot", C.DAY, "nav", run.nav)
    rec = os.path.join(root, "robot", C.DAY, "ping_pong", run.rec)
    return (nav, rec) if os.path.isdir(rec) else None


@pytest.mark.skipif(_recording("behind_r1b") is None, reason="needs data/robot/nav_1217")
def test_shadow_runs_todays_follow_loop_on_run_140957_and_names_every_throttle(monkeypatch):
    from roplay.runtime.navigation.follow_replay import load_ticks
    from roplay.runtime.navigation.follow_shadow import shadow

    monkeypatch.setenv("ROPLAY_NAV_GAZE", "1")
    nav, rec = _recording("behind_r1b")
    ticks = load_ticks(nav)[:160]
    r = shadow(nav, rec, ticks=ticks, offset=1797574188.24)
    rows = r["ticks"]
    assert len(rows) >= 150 and r["status"] == "stopped"
    assert all(math.isfinite(x["cmd"][0]) for x in rows)
    assert C.tick_metrics(rows)["unnamed"] == 0
    assert max(x["cmd"][0] for x in rows) <= 0.3 + 1e-9  # the ceiling
