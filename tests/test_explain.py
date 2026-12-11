"""A rehearsal's refusal in words the person at the table can act on (roplay.sim.explain): from the
rehearsal's own data (which robot part, near what, in which stage), never per item."""

from roplay.sim.explain import plain_reason, tell_line


def _v(pair, kind="world", stage="pick:reach", dist=0.010, need=0.020):
    return {"pair": pair, "kind": kind, "stage": stage, "dist_m": dist, "need_m": need}


def test_robot_day_too_close_to_the_bin():
    r = plain_reason({"item": "obj_3", "why": "too close: gripper_r_outer_link4|bin 10 mm (needs 20) at pick:reach",
                      "violations": [_v("gripper_r_outer_link4|bin")]})
    assert r["near"] == "bin" and r["stage"] == "pick:reach"
    assert r["plain"] == "it's too close to the bin: my hand would come within 1 cm of the bin while reaching for it"
    assert r["ask"] == "Could you move it a little away from the bin, toward me?"
    line = tell_line(r)
    assert line.startswith("Tell the person why") and "It's too close to the bin" in line and r["ask"] in line


def test_the_worst_violation_decides_and_each_kind_has_its_own_ask():
    r = plain_reason({"item": "obj_3", "violations": [_v("arm_r_link5|bin", dist=0.015), _v("arm_r_link5|obj_2", dist=-0.002)]})
    assert r["near"] == "other" and "would touch that" in r["plain"] and "other things" in r["ask"]
    cases = {
        ("gripper_r_outer_link4|unseen space", "unseen", "pick:reach"): ("unseen", "camera couldn't see", "out in the open"),
        ("arm_r_link4|arm_l_link4", "self", "pick:lift"): ("self", "rest of me while lifting it", "closer to me"),
        ("gripper_r_inner_link3|table", "world", "pick:grasp"): ("table", "the table while grabbing it", "closer to me"),
        ("arm_r_link6|bin", "world", "discard:carry"): ("bin", "while carrying it to the bin", "away from the bin"),
        ("gripper_r_outer_link4|obj_3", "world", "pick:reach"): ("item", "grab it", "closer to me"),
    }
    for (pair, kind, stage), (near, said, ask) in cases.items():
        r = plain_reason({"item": "obj_3", "violations": [_v(pair, kind, stage)]})
        assert r["near"] == near and said in r["plain"] and ask in r["ask"], (pair, r)


def test_without_a_clearance_violation_the_why_decides():
    assert "reach it" in plain_reason({"why": "pick failed: Can't reach obj_3 cleanly (no IK). Nothing moved."})["plain"]
    assert "too big" in plain_reason({"why": "obj_3 is 140 mm across: too wide for the gripper"})["plain"]
    assert "can't see it" in plain_reason({"why": "obj_3 isn't standing on the table as far as I know"})["plain"]
    r = plain_reason({"why": "something nobody foresaw"})
    assert r["plain"] and r["ask"].endswith("?")
    # the raw rehearsal output (clearance.violations) reads the same as the record
    raw = {"item": "obj_3", "clearance": {"violations": [_v("gripper_r_outer_link4|bin")]}}
    assert plain_reason(raw)["near"] == "bin"
