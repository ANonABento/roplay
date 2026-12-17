"""12-17 (pp9): the stance's session_held check and the setup's spot search, from robot 1's 12-17 failures.

- stance never passed session_held on a robot that did not move: the setup's 3-look table and the stance's fit at the
  play head pose disagree by ~1 deg (the head depth's angle differs by head pose), which the corner mean (2.7-3.5 m
  out) turned into 2.6 / 2.9 cm. Now the setup also fits at the play head pose (held_ref, the stance's own fit) and
  the check compares the near end line + the top's height (table_cal.check_held).
- setup asked to roll 13 cm back (0 zones there): pick_spot's candidate tables were 0.76 m too low (floor-relative
  base_z), so no spot was ever reach-checked; the view-only fallback chose the spot."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from roplay.rally import table_setup as ts
from roplay.rally.config import load_rally
from roplay.rally.geometry import TableFrame
from roplay.rally.table_cal import check_drift, check_held

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

# robot 1, 12-17, the robot not moved (corners_base, near-right, near-left, far-left, far-right): the 16:14 setup's
# 3-look table and the 16:03 sensors stage's fit (calibrate_table, the stance's fit, at head (0, 0.354))
SETUP_1614 = [[0.7476, -1.096, 0.7497], [0.8046, 0.4274, 0.7117], [3.5426, 0.3244, 0.6885], [3.4856, -1.1991, 0.7265]]
SENS_1603 = [[0.7483, -1.0625, 0.7526], [0.8217, 0.4601, 0.7066], [3.5585, 0.3285, 0.7140], [3.4852, -1.1940, 0.7601]]


def _rot(C, axis, deg, about):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    R = {"z": [[c, -s, 0], [s, c, 0], [0, 0, 1]], "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]]}[axis]
    return (np.asarray(C) - about) @ np.array(R).T + about


def test_check_held_passes_the_robots_stationary_pair_that_check_drift_failed():
    cfg = load_rally()
    a, b = np.array(SETUP_1614), np.array(SENS_1603)
    assert not check_drift(a, b, cfg).ok  # the old rule: 2.5 cm corner mean on a robot that didn't move
    r = check_held(a, b, cfg)
    assert r.ok, r.detail
    assert r.centre_m > 0.02 and r.end_m < 0.02 and r.height_m < 0.01
    assert 0.02 < r.side_m <= cfg.drift_check_side_m  # its 3.3 cm slide (one side edge seen) is inside the side limit


@pytest.mark.parametrize("move,ok", [
    ([0.05, 0, 0], False), ([-0.05, 0, 0], False), ([0.03, 0, 0], False),  # along the table: the end line moved
    ([0, 0, 0.03], False),  # the top 3 cm higher
    ([0.01, 0, 0], True),  # 1 cm: inside the repeat
    ([0, 0.05, 0], True),  # sideways 5 cm: inside the 6 cm side limit (still-robot repeat ~3 cm)
    ([0, 0.10, 0], False),  # sideways 10 cm: a side edge toward a zone, the bounce zones moved
])
def test_check_held_catches_a_real_move_of_the_near_end_or_the_top(move, ok):
    cfg = load_rally()
    a = np.array(SETUP_1614)
    # the move in the table's own axes (x along it, y along the end line)
    ex = (a[2] + a[3] - a[0] - a[1])
    ex /= np.linalg.norm(ex)
    ey = np.cross([0, 0, 1.0], ex)
    d = move[0] * ex + move[1] * ey + np.array([0, 0, move[2]])
    assert check_held(a, a + d, cfg).ok is ok


def test_check_held_keeps_the_angle_limits():
    cfg = load_rally()
    a = np.array(SETUP_1614)
    assert not check_held(a, _rot(a, "z", 2.0, a[0]), cfg).ok  # turned 2 deg about its near-right corner
    assert not check_held(a, _rot(a, "y", 1.5, a[:2].mean(0)), cfg).ok  # tilted 1.5 deg about the near end


def test_held_reference_is_the_setups_play_pose_fit_only_at_that_head_pose():
    import play_rally_robot as prr

    sess = {"held_ref": {"corners_base": SENS_1603, "head": {"idx11_head_joint1": -0.41, "idx13_head_joint3": 0.14}}}
    ref, what = prr.held_reference(sess, {"idx11_head_joint1": -0.405, "idx13_head_joint3": 0.145})
    assert ref is not None and np.allclose(ref, SENS_1603) and "head pose" in what
    ref, what = prr.held_reference(sess, {"idx11_head_joint1": 0.0, "idx13_head_joint3": 0.14})
    assert ref is None and "3-look" in what
    assert prr.held_reference({}, {})[0] is None


def test_stance_commands_the_head_the_setup_picked_for_the_stance(tmp_path):
    import play_rally_robot as prr
    from roplay.embodiment.profile import load_profile

    prof = load_profile("agibot_g2_omnipicker")
    head = {"idx11_head_joint1": -0.31, "idx13_head_joint3": -0.06}
    for body, want in (("stance", head), ("measured", None)):
        p = tmp_path / f"{body}.json"
        p.write_text(json.dumps({"version": ts.SESSION_VERSION, "posture": {"idx01_body_joint1": -0.36,
                                 "idx13_head_joint3": -0.36}, "head": head, "view_body": body}))
        q = prr.stance_target(prof, p)
        if want:
            assert q["idx11_head_joint1"] == -0.31 and q["idx13_head_joint3"] == -0.06
        else:  # a session judged in another body: the posture's head pitch, as before
            assert q["idx13_head_joint3"] == -0.36 and "idx11_head_joint1" not in q


def _pan_tilt():
    from roplay.rally.stereo import PinholeCam, StereoRig, pose

    def head_T_base(q):
        y, p = q[ts.HEAD_YAW], q[ts.HEAD_PITCH]
        cy, sy, cp, sp = np.cos(y), np.sin(y), np.cos(p), np.sin(p)
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        return pose(Rz @ Ry, [0.1, 0.0, 1.3])

    Rc = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    rig = StereoRig(PinholeCam(2600, 2600, 959.5, 767.5, (1920, 1536), pose(Rc, [0, 0.03, 0])),
                    PinholeCam(2600, 2600, 959.5, 767.5, (1920, 1536), pose(Rc, [0, -0.03, 0])))
    return head_T_base, rig, {ts.HEAD_YAW: -1.2, ts.HEAD_PITCH: -0.46}, {ts.HEAD_YAW: 1.2, ts.HEAD_PITCH: 0.46}


def test_spot_search_never_picks_a_spot_that_does_not_reach_over_one_that_does():
    """A narrow lens: the further-back spots see more play points, but only spots within 5 cm of the target reach 3
    zones. Before pp9 the view-only fallback returned a far spot with its reach never checked."""
    head_T_base, rig, lo, hi = _pan_tilt()
    tgt = {"standoff": 0.764, "y": 0.30, "yaw": 0.0}
    seen = []

    def reach(table, posture):
        sto = -table.t[0] - ts.TABLE_X
        seen.append(table.t[2])
        return {"ok": sto <= 0.764 + 0.051, "n": 3 if sto <= 0.815 else 1}

    ch = ts.pick_spot(head_T_base, rig, tgt, -0.72, lo, hi, -1.42, (0.0, -0.3, 0.3), reach=reach)
    assert ch.reach.get("ok") and ch.standoff <= 0.815 and ch.tried >= 1, ch
    assert all(z == pytest.approx(-0.72) for z in seen)
    nothing = ts.pick_spot(head_T_base, rig, tgt, -0.72, lo, hi, -1.42, (0.0, -0.3, 0.3),
                           reach=lambda t, p: {"ok": False, "n": 1})
    assert nothing.cost_m == 0.0 and not nothing.reach["ok"] and "no spot nearby reaches" in nothing.note


def test_twin_setup_checks_reach_at_the_real_table_height(tmp_path, monkeypatch):
    """`setup --twin` at robot 1's 12-17 spot: the spot search reach-checks its candidates (before pp9: never, the
    candidate tables sat on the floor) and keeps the 0.764 m spot that reaches 3 zones; the session holds the
    looks' fits and the play-pose reference fit."""
    import play_rally_robot as prr

    monkeypatch.setattr(prr, "DATA", tmp_path)
    prr.main(["setup", "--twin", "--yes", "--twin-standoff", "0.78", "--twin-y", "0.32", "--twin-yaw-deg", "-2.2"])
    run = sorted(tmp_path.glob("ping_pong/*_setup"))[-1]
    s = json.loads((run / "session_cal.json").read_text())
    assert s["spot"]["tried"] >= 1 and s["spot"]["reach"]["ok"] and s["spot"]["standoff"] == pytest.approx(0.764)
    assert s["reach"]["n"] == 3 and s["placement_ok"]
    assert s["held_ref"]["corners_base"] and s["held_ref"]["head"] and s["held_ref"]["looks"]
    assert s["fits"] and s["look_q"]


def test_twin_stance_holds_on_a_still_robot_with_a_head_error_and_fails_on_a_moved_table(tmp_path, monkeypatch):
    """The twin with a 1 deg head roll error the model doesn't know (robot 1's signature): the stance's fit vs the
    setup's 3-look table is 2-3 cm by the corner mean (the old rule failed); vs the setup's play-pose fit it holds.
    The table moved 5 cm after the setup: it fails."""
    import play_rally_robot as prr

    monkeypatch.setattr(prr, "DATA", tmp_path)
    place = ["--twin-standoff", "0.78", "--twin-y", "0.32", "--twin-yaw-deg", "-2.2", "--twin-head-bias-deg", "1.0"]
    prr.main(["setup", "--twin", "--yes", *place])
    sp = str(sorted(tmp_path.glob("ping_pong/*_setup"))[-1] / "session_cal.json")
    sess = json.loads(Path(sp).read_text())

    def stance(*extra):
        rc = prr.main(["stance", "--twin", "--yes", "--session", sp, *place, *extra])
        run = sorted(tmp_path.glob("ping_pong/*_stance"))[-1]
        return rc, json.loads((run / "summary.json").read_text()), json.loads((run / "table_fit.json").read_text())

    rc, s, fit = stance()
    assert s["lines"]["session_held"]["ok"], s["lines"]["session_held"]
    old = check_drift(np.array(sess["corners_base"]), np.array(fit["corners_base"]), load_rally())
    assert not old.ok  # the old rule on the same run
    assert rc == 0 and fit["looks"] and fit["head"]
    for mv in ("0.05", "-0.05"):
        rc, s, _ = stance("--twin-table-move", mv)
        held = s["lines"].get("session_held") or {}
        assert rc != 0 and not held.get("ok", False), s["lines"]
