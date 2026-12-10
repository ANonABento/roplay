"""The Safety page's read model (roplay/library/safety.py): the guards as the guard file has them and every speed limit
read where it lives (the profile, the code's hard ceiling), each saying when it holds and what it holds for."""

import json

from roplay.library import load_guards
from roplay.library import safety as S


def test_guards_and_limits_come_from_where_they_live():
    from roplay.embodiment.profile import HARD_CEILING_RAD_S, load_profile
    from roplay.factory.planner.skill import PROFILE

    P = load_profile(PROFILE)
    d = S.safety()
    assert [g["id"] for g in d["guards"]] == list(load_guards())
    lim = {x["id"]: x for x in d["limits"]}
    assert lim["hard_ceiling"]["value"] == HARD_CEILING_RAD_S and lim["hard_ceiling"]["when"] == S.ALWAYS
    assert lim["near_cap"]["value"] == P.control.max_joint_vel_rad_s and lim["near_cap"]["when"] == S.NEAR_RUN
    assert lim["near_acc"]["value"] == P.speed_classes.near_accel_rad_s2
    assert lim["near_link"]["value"] == P.speed_caps.near_link_speed_m_s
    assert lim["class_transit"]["value"] == P.speed_classes.transit.vel_rad_s and lim["class_transit"]["applies"] == ["planned"]
    stops = lim["stop_model"]["note"]
    assert ("none" in stops) == (not P.speed_caps.measured_stops)  # says plainly when no stop test is recorded
    for x in d["limits"]:
        assert x["source"] and x["when"] and set(x["applies"]) <= set(S.MOVING)
    json.dumps(d)
