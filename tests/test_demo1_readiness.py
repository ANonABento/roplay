"""scripts/demo1_readiness.py's own logic: failure classes, item kinds, the bin bookkeeping between picks."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import demo1_readiness as dr  # noqa: E402
import stage_sweep as ss  # noqa: E402


def test_refusals_fall_in_four_classes():
    assert dr.failure_class(ss.bucket("Missed obj_4 at lift: it slipped out")) == "physics"
    assert dr.failure_class(ss.bucket("Can't reach obj_7 cleanly (too far: out of reach for every grip)")) == "reach/plan"
    assert dr.failure_class(ss.bucket("Can't reach obj_8 cleanly (l:side25: waypoint 0: misses by 23.6 mm)")) == "reach/plan"
    assert dr.failure_class(ss.bucket("error: KeyError: 'x'")) == "tooling"
    assert dr.failure_class(ss.bucket("I can't see the bin (no bin seen)")) == "eyes"
    assert dr.kind_of("coke can 2") == "coke can" and dr.kind_of("flashlight lying") == "flashlight lying"


def test_a_picked_item_leaves_the_table_and_stands_in_the_bin():
    from roplay.sim.tabletop import ItemMeas, TabletopMeas, TableMeas, BinMeas

    meas = TabletopMeas(table=TableMeas(near_x=0.4, height=0.78, depth=0.6, length=1.2),
                        bin=BinMeas(x=0.75, y=-0.1, size=[0.37, 0.27, 0.11], z=0.78),
                        items=[ItemMeas(name="obj_1", kind="can", shape="cylinder", dims=[0.033, 0.12], x=0.6, y=0.1, mass=0.37),
                               ItemMeas(name="obj_2", kind="cube", shape="box", dims=[0.056] * 3, x=0.62, y=-0.1)])
    out = {"drop": {"data": {"spot_xyz": [0.74, -0.08, 0.8]}}}
    b = dr.picked_off(meas, "obj_1", out)
    assert b == dict(kind="can", shape="cylinder", dims=[0.033, 0.12], x=0.74, y=-0.08, mass=0.37)
    left = meas.model_copy(update={"items": [i for i in meas.items if i.name != "obj_1"]})
    s = dr.with_binned(left, [b])
    assert [i.name for i in s.items] == ["obj_2", "binned_0"] and (s.items[1].x, s.items[1].y) == (0.74, -0.08)
    assert dr.picked_off(meas, "obj_2", {}) is None  # no drop spot: nothing put in the bin
