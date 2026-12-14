"""A twin slip is not a veto (12-10 safety review D2): the grip that slipped at the best-guess physics is rehearsed
again with the item held firm (the arm's path still checked), and the pick goes ahead marked `slip_risk`. Twin
physics plans at the best guess, not the heavy / slippery end of the band (ROPLAY_FAIL_SAFE_PHYSICS brings it back)."""

import pytest

from roplay.sim import rehearse as R
from roplay.sim.tabletop import TabletopMeas, fail_safe_on

SCENE = {"table": {"near_x": 0.39, "depth": 0.68, "length": 1.25, "y": 0.0, "height": 0.78},
         "bin": {"x": 0.9, "y": 0.0, "z": 0.77, "yaw": 0.0, "size": [0.38, 0.28, 0.11]},
         "items": [{"name": "cube", "kind": "default", "shape": "box", "dims": [0.073, 0.072, 0.072], "x": 0.57,
                    "y": 0.0, "yaw": 0.0, "mass": 0.113, "mass_std": 0.136, "friction": 0.6, "friction_std": 0.25}]}


def _fake(monkeypatch, outcomes):
    """rehearse() stand-in: each call pops the next (ok, why, grip) and records (meas, avoid)."""
    calls = []

    def fake(meas, item, joints, avoid=(), stop_early=False, **kw):
        from roplay.sim.g2_model import current_grip

        ok, why, grip = outcomes.pop(0)
        calls.append({"meas": meas, "avoid": list(avoid), "pad_mu": current_grip().pad_mu})
        return {"ok": ok, "why": why, "pick": {"data": {"grip": grip}}}

    monkeypatch.setattr(R, "rehearse", fake)
    monkeypatch.setattr(R, "bin_absent_refusal", lambda m, i: None)
    from roplay.sim import rehearse_par

    monkeypatch.setattr(rehearse_par.Speculation, "start", classmethod(lambda cls, *a, **k: None))
    monkeypatch.setenv("ROPLAY_REHEARSAL_MEMO", "0")
    return calls


def test_a_twin_slip_is_rehearsed_held_firm_and_goes_ahead_with_slip_risk(monkeypatch):
    monkeypatch.delenv("ROPLAY_SLIP_VETO", raising=False)
    slip = "drop failed: Missed cube at lift: it slipped out. Gripper open, arm above the table."
    calls = _fake(monkeypatch, [(False, slip, "l:side20@f3^6"), (False, "can't reach cleanly", "r:side50"),
                                (False, slip, "l:top"), (True, None, "l:side20@f3^6")])
    meas = TabletopMeas.model_validate(SCENE)
    out = R.rehearse_grips(meas, "cube", {}, tries=3)
    assert out["ok"] and out["slip_risk"]["grip"] == "l:side20@f3^6" and out["slip_risk"]["firm_grip"] == "l:side20@f3^6"
    firm = calls[-1]
    held = firm["meas"].item("cube")
    assert held.friction >= R.HOLD_FRICTION and held.mass == pytest.approx(0.113 * R.HOLD_MASS_X)
    assert "l:side20@f3" not in " ".join(firm["avoid"])  # the slipped grip may be planned again (held firm)
    # ... and the firm friction reaches the fingers: the grip's mu is min(pads, item), so the pads go up too (12-11:
    # held firm used to grip at the pads' 0.425, and a can "slipped held firm" on the best-guess friction)
    from roplay.sim.g2_model import current_grip

    assert firm["pad_mu"] >= R.HOLD_FRICTION and all(c["pad_mu"] == current_grip().pad_mu < 1.0 for c in calls[:-1])
    assert out["tries"][-1]["ok"] and "slip risk" in out["tries"][-1]["why"] and len(out["tries"]) == 4
    assert meas.item("cube").friction == 0.6  # the look's own numbers are untouched


def test_other_failures_stay_failures_and_the_veto_can_come_back(monkeypatch):
    calls = _fake(monkeypatch, [(False, "can't reach cleanly: unseen space", "r:side50")])
    out = R.rehearse_grips(TabletopMeas.model_validate(SCENE), "cube", {}, tries=1)
    assert not out["ok"] and "slip_risk" not in out and len(calls) == 1
    monkeypatch.setenv("ROPLAY_SLIP_VETO", "1")
    calls = _fake(monkeypatch, [(False, "Missed cube at lift: it slipped out.", "l:top")])
    out = R.rehearse_grips(TabletopMeas.model_validate(SCENE), "cube", {}, tries=1)
    assert not out["ok"] and "slip_risk" not in out and len(calls) == 1


def test_the_twin_plans_with_the_best_guess_unless_told_otherwise(monkeypatch):
    from roplay.sim.tabletop import to_scene

    monkeypatch.delenv("ROPLAY_FAIL_SAFE_PHYSICS", raising=False)
    assert not fail_safe_on()
    meas = TabletopMeas.model_validate(SCENE)
    cube = next(i for i in to_scene(meas).items if i.name == "cube")
    assert cube.mass == pytest.approx(0.113) and cube.friction == pytest.approx(0.6)
    monkeypatch.setenv("ROPLAY_FAIL_SAFE_PHYSICS", "1")
    cube = next(i for i in to_scene(meas).items if i.name == "cube")
    assert cube.mass == pytest.approx(0.249) and cube.friction == pytest.approx(0.35)
