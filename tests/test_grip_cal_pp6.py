"""pp6 (12-16): the grip holds calibrated to robot 1 (roplay.rally.grip_cal)."""

import math

from roplay.rally import grip_cal as gc

I_Y = 0.0027  # the paddle about the pinch axis at the TCP (grip B, ~kg m^2)


def test_the_12_15_sleeve_slips_under_a_hand_push_and_holds_its_own_weight():
    y = gc.axes("sleeve_now", gc.squeeze_n(0.85))[0]
    assert y["kind"] == "friction" and 0.168 < y["cap"] < 0.3  # above the paddle's gravity, under a hand push
    for tau in gc.HAND_PUSH_NM:
        assert gc.push_test(y, I_Y, tau)["slips"]
    assert not gc.push_test(y, I_Y, 0.15)["slips"]


def test_bearing_holds_stop_at_their_backlash_and_crept_squeeze_is_weaker():
    for hold in ("lipcaps", "lock"):
        y = gc.axes(hold, gc.SQUEEZE_CREPT_N)[0]
        r = gc.push_test(y, I_Y, 0.5)
        assert abs(r["residual_deg"]) <= gc.HOLDS[hold]["backlash_deg"] + 1e-6 and not r["slips"]
    assert gc.axes("sleeve_now", gc.SQUEEZE_CREPT_N)[0]["cap"] < gc.axes("sleeve_now", gc.squeeze_n(0.85))[0]["cap"] / 3


def test_tip_hinges_are_a_sprung_passive_joint_that_springs_back():
    x = gc.axes("bare", gc.squeeze_n(0.85))[1]
    assert x["kind"] == "passive" and math.isclose(x["k"], gc.TIP_K_NM_RAD)
    r = gc.push_test(x, 0.0024, 0.1)
    assert 1.0 < r["peak_deg"] <= gc.TIP_PLAY_DEG + 1e-6 and abs(r["residual_deg"]) < 0.5
