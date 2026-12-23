"""Low / mid drops once something is already in the bin (12-15 simulated session: after the first item every later
one was let go at the opening, ~12 cm up -- the clear spots at the opening all lay outside the band where the open
hand fits low, and the one spot in it, the middle, was next to the first item). discard now offers spots across that
band, clear of what's there (on the floor each binned item with its own footprint; half way up only one reaching that
high), and the planner + rehearsal gate still check the hand and the item against all of it."""

import json
from pathlib import Path

import numpy as np

SNAP = Path(__file__).resolve().parents[1] / "data" / "robot" / "snap_1130" / "pose_tf.json"
BIN = dict(x=0.70, y=-0.50, size=(0.36, 0.27, 0.11), z=0.76)


def _skills(binned=()):
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import BinMeas, ItemMeas, TableMeas, TabletopMeas, to_scene

    j = json.loads(SNAP.read_text())["joints"]
    joints = {k: v for k, v in j.items() if "_arm_" in k or "_body_" in k or "_head_" in k}
    items = [ItemMeas(name="cube_0", kind="thing", shape="box", dims=[0.06, 0.06, 0.07], x=0.62, y=-0.12, yaw=0.3,
                      mass=0.08, aka=["toy block"])]
    items += [ItemMeas(name=f"binned_{k}", kind="thing", shape="box", dims=list(d), x=x, y=y, mass=0.1)
              for k, (x, y, d) in enumerate(binned)]
    meas = TabletopMeas(table=TableMeas(near_x=0.46, height=0.76), bin=BinMeas(**BIN), items=items)
    r = SimRobot(scene=to_scene(meas), start_joints=joints, sensor_noise=False)
    sk = SimSkills(r, stationary=True, allow_torso=False, arms=["right"])
    sk.at = "table"
    obj = next(o for o in sk.look("table")[1] if o.object_id == "cube_0")
    return r, sk, obj


def _deep_after_pick(sk, obj, monkeypatch):
    """The pick, then discard's candidate levels (what it hands _release_at), without the release."""
    import roplay.sim.skills as SK

    assert sk.pick(obj).ok
    got = {}

    def grab(self, tool, spots, *a, deep=(), **k):
        got.update(spots=spots, deep=deep)
        return self._rc(tool, "refused", "test", self.r.now())

    monkeypatch.setattr(SK.SimSkills, "_release_at", grab)
    sk.discard(obj)
    return got


def test_a_tall_item_near_the_middle_leaves_low_spots_beside_it_and_none_over_it(monkeypatch):
    bx = BIN["x"] - 0.07  # a bottle standing near the middle (its near side)
    r, sk, obj = _skills(binned=[(bx, BIN["y"], (0.05, 0.05, 0.15))])
    lv = dict(_deep_after_pick(sk, obj, monkeypatch)["deep"])
    assert lv.get("low"), lv  # before: none (every in-band spot was too near the middle)
    need = 0.5 * np.hypot(0.06, 0.06) + 0.015 + 0.5 * 0.05 + 0.02
    top = float(r.d.site("bin_opening").xpos[2])
    for tag in ("low", "mid"):
        for sp in lv.get(tag, []):
            assert np.hypot(sp[0] - bx, sp[1] - BIN["y"]) > need - 1e-9, (tag, sp)  # clear of its footprint
            assert sp[2] < top - 0.02  # inside the bin


def test_a_low_item_lets_the_mid_level_come_down_over_it(monkeypatch):
    """A 5 cm block near the middle: the low level (the held item's bottom ~6 cm up, minus the gate's gap and slack) goes
    round it; half way up the hand comes down over it."""
    import roplay.sim.skills as SK

    monkeypatch.setattr(SK, "BIN_DEEP_SPOTS", 100)  # every spot of the band, not just the nearest few
    bx = BIN["x"] - 0.07
    r, sk, obj = _skills(binned=[(bx, BIN["y"], (0.05, 0.05, 0.05))])
    lv = dict(_deep_after_pick(sk, obj, monkeypatch)["deep"])
    near = lambda sp: np.hypot(sp[0] - bx, sp[1] - BIN["y"])  # noqa: E731
    need = 0.5 * np.hypot(0.06, 0.06) + 0.015 + 0.5 * 0.05 + 0.02
    assert lv.get("low") and all(near(sp) > need - 1e-9 for sp in lv["low"]), lv  # round it, on the floor
    assert any(near(sp) < 0.01 for sp in lv.get("mid") or []), lv  # over it, half way up


def test_the_empty_bin_keeps_the_12_12_spots(monkeypatch):
    """Item 1 (nothing in the bin): the deep spots come from the 12-12 rule, untouched."""
    import roplay.sim.skills as SK

    r, sk, obj = _skills()

    def never(*a, **k):
        raise AssertionError("the empty bin's drop must not take the binned-items path")

    monkeypatch.setattr(SK.SimSkills, "_bin_deep_spots", never)
    lv = dict(_deep_after_pick(sk, obj, monkeypatch)["deep"])
    assert lv.get("low") and lv.get("mid")


def test_the_second_item_is_let_go_inside_the_bin_and_nothing_leaves_it():
    """A first cube near the middle (its near side): before, the second was let go at the opening (r:spot3), its
    bottom 5 cm over the rim; now inside the bin."""
    from roplay.sim.rehearse import run_pick_place

    first = (BIN["x"] - 0.05, BIN["y"], (0.06, 0.06, 0.07))  # where a first cube was let go
    r, sk, obj = _skills(binned=[first])
    out = run_pick_place(r, sk, "cube_0")
    assert out["ok"], out.get("why")
    dr = out["drop"]["data"]
    assert dr["spot"].split(":")[1].startswith(("low", "mid")), dr  # not at the opening
    assert dr["spot_xyz"][2] < float(r.d.site("bin_opening").xpos[2]) - 0.04, dr
    floor = float(r.d.body("bin").xpos[2]) + r.venue.bin.wall
    assert r.d.body("cube_0").xpos[2] < floor + 0.06 and sk.in_bin("cube_0")
    assert sk.in_bin("binned_0")
