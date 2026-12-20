"""pp-speed (12-18): ROPLAY_RALLY_FAST / ROPLAY_PP_RELAX switches -- off by default, never a person / body rule."""

import types

import pytest

from roplay.rally import fast_mode as FM
import roplay.rally.rally_play as rp


def test_off_by_default():
    assert not FM.fast_on({})
    assert FM.relax_from_env({}) == {}
    assert rp.UPDATE_AT_CMD is False


def test_never_relaxed_keys_refused():
    for k in ("person_reach_m", "body_gap", "SWING_BODY_GAP", "reach_margin", "nonsense"):
        with pytest.raises(ValueError):
            FM.parse_relax(f"{k}=1")


def test_parse_values():
    assert FM.parse_relax("watch_lag=0.08, link=none,cap_whatif=1") == {"watch_lag": 0.08, "link": "none", "cap_whatif": 1.0}


def test_apply_sets_and_reports(monkeypatch):
    monkeypatch.setattr(rp, "WATCH_LAG_M", rp.WATCH_LAG_M)
    monkeypatch.setattr(rp, "WATCH_M", rp.WATCH_M)
    cfg = types.SimpleNamespace(max_safe_ball_speed_ms=6.5)
    rally = types.SimpleNamespace(cfg=cfg)
    done = FM.apply(rally, {"watch_lag": 0.08, "watch_m": "off", "ball_speed": 12.0}, twin=True)
    assert rp.WATCH_LAG_M == 0.08 and rp.WATCH_M == -float("inf") and cfg.max_safe_ball_speed_ms == 12.0
    assert done["watch_lag"] == (0.03, 0.08)


def test_profile_numbers_refused_on_robot():
    rally = types.SimpleNamespace(cfg=types.SimpleNamespace(max_safe_ball_speed_ms=6.5))
    with pytest.raises(ValueError):
        FM.apply(rally, {"ball_speed": 12.0}, twin=False)


def test_fast_values_are_rally_constants_only():
    for k in FM.FAST:
        tgt = FM.RELAX_KEYS[k]
        if tgt is None:  # handled by the caller (acc: <= robot_play.MAX_PLAY_ACC_RAD_S2 on the robot)
            assert k == "acc" and FM.FAST[k] <= 22.0
            continue
        targets = tgt if isinstance(tgt[0], tuple) else (tgt,)
        assert all(t[0] != "cfg" for t in targets), k


def test_update_now(monkeypatch):
    rally = types.SimpleNamespace(rate=100.0)
    drive = types.SimpleNamespace(ff=None)
    assert rp._update_now(rally, drive, 1.0) == 1.0
    monkeypatch.setattr(rp, "UPDATE_AT_CMD", True)
    assert rp._update_now(rally, drive, 1.0) == pytest.approx(1.0 + 0.01 + rp.LAG_S)
    assert rp._update_now(rally, types.SimpleNamespace(ff=object()), 1.0) == 1.0
