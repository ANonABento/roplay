"""nav-follow3: the bench's walker as a person walks (never into a robot that stands, a leader doesn't lead back to
it), contacts split by cause, the follow walker's routes, and follow's hold lapse (ROPLAY_FOLLOW_HOLD_LAPSE=1). No sim."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

from roplay.runtime.navigation import follow as F
from roplay.runtime.navigation.simbench_rooms import WALKER, PersonSpec, person_solids, procedural
from roplay.runtime.navigation.simbench_world import CAUSE_WIN, MON_DT, Monitor, Walker, body_clear

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def _walk(wk: Walker, robot, secs: float, dt: float = 0.05):
    clears = []
    t = 0.0
    wk.advance(t, robot)
    while t < secs:
        t += dt
        wk.advance(t, robot)
        clears.append(body_clear(robot, wk.xy))
    return clears


@pytest.mark.parametrize("heading", [0.0, 0.7, 1.57, 2.6])
def test_walker_passes_a_standing_robot_without_touching(heading):
    """A person walking straight at a robot that stands (any heading) goes round it, never nearer its footprint than
    WALK_CLEAR, and gets where they were going (before: KEEP 0.75 m centre to centre let a torso meet a corner)."""
    assert Walker.WALK2
    robot = (0.0, 0.0, heading)
    for mode in ("polite", "lead"):
        wk = Walker(PersonSpec(WALKER, -2.5, 0.05, walk=[(3.0, 0.0)], speed=0.8), mode)
        clears = _walk(wk, robot, 20.0)
        assert min(clears) >= Walker.WALK_CLEAR - 0.03, (mode, min(clears))
        assert wk.k == 1, (mode, wk.xy)  # (got past: the waypoint behind the robot reached)


def test_lead_walker_skips_a_waypoint_at_the_robot():
    """proc 7: the route's first waypoint 0.11 m from home -- the leader circled the robot for 40 s. Now skipped."""
    robot = (0.0, 0.0, 0.0)
    wk = Walker(PersonSpec(WALKER, 1.6, 0.0, walk=[(0.1, 0.05), (2.5, 1.5)], speed=0.5), "lead")
    _walk(wk, robot, 12.0)
    assert wk.k == 2 and math.dist(wk.xy, (2.5, 1.5)) < 0.05


def test_walker_cause():
    """The walker stepping into a base that stands is the walker's; the base turning a corner into them is the
    robot's (a turn on the spot counts: its corners sweep 0.52 m)."""
    mon = object.__new__(Monitor)
    body = person_solids(WALKER, 0.62, 0.36)
    mon.cats = {"walker": body}
    n = int(CAUSE_WIN / MON_DT) + 2
    mon._phist = [(k * MON_DT, (0.0, 0.0, 0.0)) for k in range(n)]
    assert mon._walker_cause(n * MON_DT, (0.0, 0.0, 0.0)) == "walker"  # stood still
    # turning on the spot, clockwise: the front-left corner swings toward them (clearance 0.10 -> 0.02 m)
    mon._phist = [(k * MON_DT, (0.0, 0.0, -0.3 * k / n)) for k in range(n)]
    assert mon._walker_cause(n * MON_DT, (0.0, 0.0, -0.3)) == "robot"
    mon._phist = [(k * MON_DT, (0.03 * (n - k), 0.0, 0.0)) for k in range(n)]  # backing away from them
    assert mon._walker_cause(n * MON_DT, (0.0, 0.0, 0.0)) == "walker"


@pytest.mark.parametrize("seed", [0, 2, 7])
def test_follow_route_leads_away(seed):
    import nav_simbench as NS
    from roplay.runtime.navigation.simbench_rooms import Occ

    class _Rig:  # (_place_walker reads rig.sc only)
        sc = procedural(seed)

    occ = Occ(_Rig.sc.house, skip=lambda s: s.group == WALKER)
    rng = NS._rng(seed, "follow")
    home = _Rig.sc.house.home[:2]
    _, start = NS._place_walker(_Rig, rng, occ, 1.6)
    route = NS._walker_route(occ, rng, start, avoid=home)
    assert route
    assert all(math.dist(q, home) >= 1.0 for q in route)


def test_hold_lapse(monkeypatch):
    """A vendor hold with the person 2 m+ off lapses after VENDOR_LAPSE_S (flag on); with them near (the vendor holding
    for them) the bar stays; flag off: as before."""
    def run(flag: bool, gap: float) -> bool:
        monkeypatch.setattr(F, "HOLD_LAPSE_ON", flag)
        c = F.FollowController()
        c.start(0.0, (gap, 0.0))
        t = 0.0
        for _ in range(3):
            t += 0.05
            c.step(t, 0.05, (0.0, 0.0, 0.0), (gap, 0.0))
        c.vendor_held()
        moved = False
        for _ in range(int(5.0 / 0.05)):
            t += 0.05
            cmd = c.step(t, 0.05, (0.0, 0.0, 0.0), (gap, 0.0))
            moved |= cmd.state == F.FOLLOWING
        return moved

    assert run(True, 3.0)
    assert not run(False, 3.0)
    assert not run(True, 1.6)


def test_give_way_faces_a_person_beside_or_behind_instead_of_backing_into_them(monkeypatch):
    """simbench procthor 14: giving way, it backed straight at 0.15 m/s with the person at 105 -> 175 deg (beside, then
    behind it): the gap fell 0.92 -> 0.73 m. Now: no reverse past GIVE_WAY_BEARING, it turns to face them; in front,
    it backs off as before. ROPLAY_FOLLOW_GIVEWAY_FACE=0: as before."""
    def cmd(face: bool, bearing_deg: float):
        monkeypatch.setattr(F, "GIVE_WAY_FACE_ON", face)
        c = F.FollowController()
        b = math.radians(bearing_deg)
        xy = (0.8 * math.cos(b), 0.8 * math.sin(b))
        c.start(0.0, xy)
        out = None
        for k in range(1, 6):
            out = c.step(0.05 * k, 0.05, (0.0, 0.0, 0.0), xy)
        return out

    ahead, beside, behind = cmd(True, 10.0), cmd(True, 110.0), cmd(True, 170.0)
    assert ahead.state == F.GIVING_WAY and ahead.v < 0.0
    for c_ in (beside, behind):
        assert c_.state == F.GIVING_WAY and c_.v == 0.0 and c_.w > 0.0
    assert cmd(False, 170.0).v < 0.0
