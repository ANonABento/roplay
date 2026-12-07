"""The realistic demo-1 bench's parts (roplay.orchestrator.realistic_twin) and the hardware twin's opt-in
measured arm response (SimRobot.use_measured_arm_response), without running a bench."""

import math

import numpy as np

from roplay.orchestrator import realistic_twin as RT
from roplay.orchestrator.decider import Decision


def test_scene_varies_and_keeps_its_rules():
    rz = RT.Realism()
    seen_bins, seen_kinds = set(), set()
    for seed in range(6):
        meas, joints = rz.scene("demo_table", seed)
        assert 3 <= len(meas.items) <= 5 and joints  # clutter: 0-2, as room allows
        words = rz.words(meas)
        assert len(words) == 3 and len(set(words)) == 3 and all(w in RT.POOL for w in words)
        b = meas.bin
        assert RT.BIN_X[0] <= b.x <= RT.BIN_X[1] and RT.BIN_Y[0] <= b.y <= RT.BIN_Y[1]
        seen_bins.add((round(b.x, 3), round(b.y, 3)))
        seen_kinds.update(words)
        for i, a in enumerate(meas.items):
            for o in meas.items[i + 1:]:
                ra = a.dims[0] if a.shape == "cylinder" else 0.5 * math.hypot(*a.dims[:2])
                ro = o.dims[0] if o.shape == "cylinder" else 0.5 * math.hypot(*o.dims[:2])
                assert math.hypot(a.x - o.x, a.y - o.y) >= ra + ro + RT.GAP - 1e-9
    assert len(seen_bins) == 6 and len(seen_kinds) >= 4
    m1, _ = RT.Realism().scene("demo_table", 3)
    m2, _ = RT.Realism().scene("demo_table", 3)
    assert m1 == m2  # a seed is a scene


def test_decider_errors_at_the_given_rates():
    words = ["can", "cube", "bottle"]

    def ideal(msgs):
        return Decision("Sure.", "order", {"items": ", ".join(words)}) if msgs == "o" else Decision("", "fetch", {"item": "can"})

    clean = RT.Realism(p_mishear=0.0, p_call_wrong=0.0).decider(ideal, words)
    assert clean("o").args["items"] == "can, cube, bottle" and clean("f").args["item"] == "can"
    rz = RT.Realism(p_mishear=1.0, p_call_wrong=1.0)
    bad = rz.decider(ideal, words)
    heard = bad("o").args["items"].split(", ")
    assert all(h != w and h in RT.POOL for h, w in zip(heard, words))
    assert bad("f").args["item"] != "can"
    kinds = [e["kind"] for e in rz.events]
    assert kinds.count("mishear") == 3 and kinds.count("decider_wrong") == 1


def test_grade_counts_and_classes():
    out = {"names": {"can_0": "can", "cube_0": "cube", "bottle_0": "bottle", "paper_cup_0": "paper cup"},
           "words": ["can", "cube", "bottle"], "in_bin": ["can_0", "paper_cup_0"],
           "drops": [{"word": "can", "where": "bin"}, {"word": "cube", "where": "bin"}],
           "receipts": [{"tool": "fetch", "status": "failed", "say": "Unsure: fetch bottle stopped at look: I don't see it."}],
           "realism": {"events": [{"kind": "decider_wrong", "meant": "cube", "fetched": "paper cup"}]}}
    g = RT.grade(out)
    assert g["asked_in"] == 1 and not g["three_asked"] and g["wrong_in"] == 1
    assert g["false_in"] == 1  # "cube in the bin" claimed, the cube isn't there
    assert sorted(g["reasons"]) == ["decider", "perception"]
    s = RT.summarize([g, {**g, "three_asked": True, "asked_in": 3, "reasons": []}])
    assert s["three_in_a_row"] == 1 and s["asked_in_bin"] == 4 and s["reasons"]["decider"] == 1
    reach = {"names": {"can_0": "can"}, "words": ["can"], "in_bin": [], "drops": [],
             "receipts": [{"tool": "fetch", "status": "failed",
                           "say": "Unsure: fetch can stopped at pick: Not started: I can't find a way to reach it."}]}
    assert RT.grade(reach)["reasons"] == ["reach/planning"]  # "can't find a way to reach" is not the eyes


def test_noisy_masks_move_a_little():
    class Seg:
        def encode(self, rgb):
            mk = np.zeros((60, 60), bool)
            mk[20:40, 20:40] = True
            return {"masks": {"cube_0": mk, "bin": mk.copy()}, "shape": (60, 60)}

    rz = RT.Realism(p_miss_item=0.0)
    for _ in range(20):
        mk = RT.NoisySegmenter(Seg(), rz).encode(None)["masks"]["cube_0"]
        assert 200 <= mk.sum() <= 700
        v, u = np.nonzero(mk)
        assert abs(v.mean() - 29.5) <= 4 and abs(u.mean() - 29.5) <= 4
    gone = RT.NoisySegmenter(Seg(), RT.Realism(p_miss_item=1.0)).encode(None)["masks"]
    assert "cube_0" not in gone and "bin" in gone  # an item can be missed, the bin isn't (its own 93 % elsewhere)


def test_measured_arm_response_is_opt_in_and_delays_the_command():
    from roplay.sim.g2_model import ARM_RESPONSE_MEASURED
    from roplay.sim.robot import SimRobot

    j = "idx67_arm_r_joint7"
    dead, kv = ARM_RESPONSE_MEASURED[j]

    def first_move(measured):
        r = SimRobot(seed=0, sensor_noise=False)
        if measured:
            applied = r.use_measured_arm_response()
            assert applied[j] == (dead, kv)
            assert -r.m.actuator_biasprm[r._act[j], 2] == kv
        q0 = r.joint_positions([j])[0]
        t0 = r.now()
        for k in range(30):
            r.servo([j], [q0 + 0.0025 * (k + 1)])  # 0.25 rad/s
            if abs(r.joint_positions([j])[0] - q0) > 2e-4:
                return r.now() - t0
        return None

    t_ideal, t_meas = first_move(False), first_move(True)
    assert t_ideal is not None and t_meas is not None
    assert t_meas - t_ideal >= dead - 0.011  # the dead time shows (to a servo tick)
    fresh = SimRobot(seed=0, sensor_noise=False)
    assert fresh._delay is None  # default: no delay, and another twin's opt-in didn't leak into this one's model
    assert -fresh.m.actuator_biasprm[fresh._act[j], 2] != kv
