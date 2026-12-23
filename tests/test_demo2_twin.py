"""Demo 2 in the twin (B0/B1): tray packing, venue checks, props catalogue."""

import math

import numpy as np

from roplay.sim.placement import Footprint, held_radius, tray_spots

TRAY_C, TRAY_YAW = (1.17, 0.11), 0.0
INNER = (0.3252 - 0.016, 0.2439 - 0.016)  # seed 8's small tray, between the rims
TOP = 0.80
ROBOT = (0.44, 0.0)  # the counter stand: the tray's -x rim is the near one
CUP_R = held_radius((0.0924, 0.0924, 0.14), "cylinder")


def _inside(p, fp: Footprint, r):
    return fp.distance(np.array([p[:2]]))[0] < r


def test_cup_fits_beside_a_burger_set_in_the_middle():
    """Seed 8 (twin sweep 2026-12-01): the burger landed in the middle, the 6-spot grid found no
    room for the cup. There's 11 cm free along the tray."""
    burger = Footprint(xy=(1.166, 0.147), yaw=0.0, size=(0.0933, 0.0904))
    spots = tray_spots(TRAY_C, TRAY_YAW, INNER, TOP, CUP_R, [burger], ROBOT)
    assert spots, "no spot for the cup"
    for p in spots:
        assert not _inside(p, burger, CUP_R + 0.01)
        assert abs(p[0] - TRAY_C[0]) <= INNER[0] / 2 - CUP_R + 1e-6
        assert abs(p[1] - TRAY_C[1]) <= INNER[1] / 2 - CUP_R + 1e-6


def test_first_item_goes_to_a_far_corner_and_leaves_room():
    """An empty tray: the burger goes into a corner (not the middle), away from the push rim, and
    the cup still has spots after it."""
    box_r = held_radius((0.10, 0.10, 0.075), "box")
    spots = tray_spots(TRAY_C, TRAY_YAW, INNER, TOP, box_r, [], ROBOT)
    first = spots[0]
    assert first[0] > TRAY_C[0], "far side first"
    assert abs(first[1] - TRAY_C[1]) > 0.02, "a corner, not the middle"
    burger = Footprint(xy=tuple(first[:2]), yaw=math.radians(30), size=(0.10, 0.10))
    assert tray_spots(TRAY_C, TRAY_YAW, INNER, TOP, CUP_R, [burger], ROBOT)


def test_cup_with_open_fingers_fits_after_a_cornered_burger():
    """The release opens the fingers to 12 cm round a 9 cm cup: the spot needs room for them too.
    With the burger in its corner, the small tray still has spots for that, nearest the holding
    arm first."""
    from roplay.sim.placement import held_shape

    across = (0.0, 1.0)  # fingers along world y (a side grip from the robot)
    box = held_shape((0.10, 0.10, 0.075), "box", 0.12, across)
    first = tray_spots(TRAY_C, TRAY_YAW, INNER, TOP, box, [], ROBOT)[0]
    burger = Footprint(xy=tuple(first[:2]), yaw=0.0, size=(0.10, 0.10))
    cup = held_shape((0.0924, 0.0924, 0.14), "cylinder", 0.12, across)
    right_shoulder = (ROBOT[0], ROBOT[1] - 0.2)
    spots = tray_spots(TRAY_C, TRAY_YAW, INNER, TOP, cup, [burger], ROBOT, reach_from=right_shoulder)
    assert spots
    for p in spots:  # cup and both open fingers clear of the burger
        assert all(not _inside(p[:2] + off, burger, r) for off, r in cup)


def test_hand_behind_the_item_clears_what_is_on_the_tray():
    """A side grip's hand is behind the item at its height: no spot puts it over the burger (seed 6
    Rookie, 2026-12-01: the spot was free, the approach check wasn't)."""
    from roplay.sim.placement import hand_shape, held_shape

    burger = Footprint(xy=(TRAY_C[0] + 0.08, TRAY_C[1]), yaw=0.0, size=(0.085, 0.085))
    cup = held_shape((0.09, 0.09, 0.14), "cylinder", 0.12, (0.0, 1.0))
    hand = hand_shape((1.0, 0.0, 0.0))  # approaching away from the robot, along +x
    spots = tray_spots(TRAY_C, TRAY_YAW, INNER, TOP, cup, [burger], ROBOT, hand=hand, n=10)
    assert spots
    for p in spots[:5]:  # the best spots keep the hand off the burger; the rest only rank last
        assert all(burger.distance(np.array([p[:2] + off]))[0] >= r for off, r in hand)
    assert hand_shape((0.0, 0.0, -1.0)) == []  # a top grip: the hand is above the item


def test_push_strip_stays_free():
    """Nothing is set within the strip along the near rim the hand-over pinches."""
    from roplay.sim.placement import PUSH_STRIP, RIM_GAP

    spots = tray_spots(TRAY_C, TRAY_YAW, INNER, TOP, CUP_R, [], ROBOT, n=50)
    near_edge = TRAY_C[0] - INNER[0] / 2
    assert all(p[0] - CUP_R - near_edge >= PUSH_STRIP + RIM_GAP - 1e-6 for p in spots)


def test_full_tray_says_so():
    big = Footprint(xy=TRAY_C, yaw=0.0, size=INNER)
    assert tray_spots(TRAY_C, TRAY_YAW, INNER, TOP, CUP_R, [big], ROBOT) == []


# --- venue: room to turn at the trash stand -----------------------------------------------------

def test_demo_booth_has_room_to_turn_at_the_trash_stand():
    """Seeds 1/3/5/8 (twin sweep 2026-12-01): the drive to the trash stopped for good, its last leg
    came in at -49 deg and the turned footprint swept the side wall (stand 47 cm from it)."""
    from roplay.sim.venue import TURN_RADIUS, load_venue

    v = load_venue("demo_booth")
    assert v.check() == []
    st = v.stations["trash"].stand
    assert float(v.clearance(st.x, st.y)) >= TURN_RADIUS


def test_check_flags_a_cramped_trash_stand():
    from roplay.sim.venue import load_venue

    v = load_venue("demo_booth")
    v.stations["trash"].stand.y = -1.03  # the old spot
    assert any("no room to turn at station trash" in p for p in v.check())


def test_random_booths_leave_room_to_turn():
    from roplay.sim.venue import TURN_RADIUS, random_booth

    for seed in range(15):
        v = random_booth(np.random.default_rng(seed))
        st = v.stations["trash"].stand
        assert float(v.clearance(st.x, st.y)) >= TURN_RADIUS


# --- props catalogue (B0) ------------------------------------------------------------------------

def test_props_catalogue_sizes_and_spread(tmp_path, monkeypatch):
    """The twin's props come from configs/venues/props.yaml; a measured prop varies by +-2 %, not
    the +-10 % of a guess."""
    from roplay.sim.scene import generate, load_props

    p = load_props()
    assert {"burger_box", "soda_cup", "fry_carton", "tray"} <= set(p)
    f = tmp_path / "props.yaml"
    f.write_text("size_dr: {guess: 0.10, listing: 0.04, measured: 0.02}\n"
                 "props:\n  burger_box: {source: measured, dims: [0.07, 0.07, 0.05], mass_kg: 0.1}\n")
    monkeypatch.setenv("ROPLAY_PROPS", str(f))
    for seed in range(5):
        for it in generate(seed, "demo_booth").items:
            if it.kind == "burger_box":
                assert all(abs(d / n - 1) <= 0.02 + 1e-6 for d, n in zip(it.dims, (0.07, 0.07, 0.05)))
                assert 0.08 <= it.mass <= 0.12


def test_sweep_names_a_carry_drop():
    """A put-down that finds the hand empty is its own cause, not a tip (grade_twin's taxonomy)."""
    import importlib.util
    import pathlib

    spec = importlib.util.spec_from_file_location("grade_twin", pathlib.Path(__file__).parents[1] / "scripts/grade_twin.py")
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    r = {"ok": False, "error": "", "failed": {}, "problems": [
        "place [failed/carry]: burger_box_0 isn't in the hand any more: it slipped out on the way and is on the floor."]}
    assert g.cause(r) == "carry_drop"
