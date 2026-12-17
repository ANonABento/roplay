"""12-18 (pp9-bounce): the morning ball check -- balls at rest vs the session's table plane (roplay.rally.ball_check,
play_rally_robot.py ballcheck), and its correction reaching the play stages' tracker."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from roplay.rally import ball_check as bc

ROOT = Path(__file__).resolve().parents[1]


def test_summarize_corrects_a_common_offset_and_fails_a_tilt_a_fault_or_a_missing_spot():
    at = lambda dz: np.array([-0.7, 0.0, bc.BALL_R + dz])  # noqa: E731
    s = bc.summarize({"a": at(-0.06 + 0.04), "b": at(-0.02), "c": at(-0.025)})
    assert s["ok"] and abs(s["correction_m"] + 0.02) < 1e-9 and s["worst_m"] <= bc.PASS_DZ_M
    tilt = bc.summarize({"a": at(0.0), "b": at(0.02), "c": at(0.04)})
    assert not tilt["ok"] and "disagree" in tilt["why"]
    fault = bc.summarize({"a": at(0.09), "b": at(0.09), "c": at(0.09)})
    assert not fault["ok"] and abs(fault["correction_m"] - bc.MAX_DZ_M) < 1e-9 and "calibration fault" in fault["why"]
    miss = bc.summarize({"a": at(0.0), "b": None, "c": at(0.0)})
    assert not miss["ok"] and "b" in miss["why"]


def test_the_saved_correction_is_the_sessions_and_moves_the_balls_frame(tmp_path):
    sess = tmp_path / "x_setup" / "session_cal.json"
    sess.parent.mkdir()
    sess.write_text("{}")
    assert bc.session_dz(sess) == 0.0 and bc.session_dz(None) == 0.0
    spots = {"a": np.array([-0.7, 0.4, 0.05]), "b": np.array([-0.7, 0.0, 0.05]), "c": np.array([-0.7, -0.4, 0.05])}
    s = bc.summarize(spots)
    bc.save(sess, s, spots)
    assert abs(bc.session_dz(sess) - 0.03) < 1e-9
    bad = bc.summarize({"a": spots["a"], "b": None, "c": spots["c"]})
    bc.save(sess, bad, {"a": spots["a"], "b": None, "c": spots["c"]})
    assert bc.session_dz(sess) == 0.0  # a failed check corrects nothing
    T = np.eye(4)
    T[:3, 3] = [-1.9, 0.3, 0.6]
    p_cam = np.array([0.1, 0.2, 1.5, 1.0])
    assert np.allclose((bc.shifted(T, 0.03) @ p_cam)[:3], (T @ p_cam)[:3] - [0, 0, 0.03])


@pytest.mark.slow
def test_ballcheck_rehearses_on_the_twin_and_finds_an_injected_offset(tmp_path, monkeypatch):
    """setup --twin (a session), then ballcheck --twin with the stereo told to read 3 cm high: three spots found,
    raw dz ~3 cm, residual within 1.5 cm, PASS; the correction saved beside the session file."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import play_rally_robot as P

    monkeypatch.setattr(P, "DATA", tmp_path)
    monkeypatch.setenv("ROPLAY_TWIN_STALE_OK", "1")
    place = ["--twin", "--twin-standoff", "0.764", "--twin-y", "0.30"]
    P.main(["setup", *place])
    sess = sorted(tmp_path.glob("ping_pong/*_setup/session_cal.json"))[-1]
    assert P.main(["ballcheck", "--session", "latest", *place, "--twin-ball-dz", "0.03"]) == 0
    run = sorted(tmp_path.glob("ping_pong/*_ballcheck"))[-1]
    L = json.loads((run / "summary.json").read_text())["lines"]
    assert all(L[f"spot_{n}"]["ok"] for n, _ in bc.SPOTS), L
    assert abs(L["ball_vs_table"]["value"]["raw_dz_cm"] - 3.0) < 1.0 and L["ball_vs_table"]["ok"]
    assert abs(bc.session_dz(sess) - 0.03) < 0.01
