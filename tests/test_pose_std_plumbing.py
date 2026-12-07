"""The eyes' per-item position spread (scene.yaml ItemMeas.pose_std) reaches the skills that pick:
the rehearsal's twin, the real run's skills (pick_place / RehearsedSkills / the live table job), so
the finger fit (GrabPlanner.plan(pose_std=)) keeps the open fingers 2 sigma clear in both alike."""

from pathlib import Path

import pytest

from roplay.sim.tabletop import load, pose_stds

SCENE = Path(__file__).resolve().parents[1] / "data" / "robot" / "a4" / "demo_table.yaml"


def _meas():
    m = load(SCENE)
    items = [m.items[0].model_copy(update={"pose_std": [0.006, 0.05]})] + list(m.items[1:])
    return m.model_copy(update={"items": items}), m.items[0].name


def test_pose_stds_reads_the_xy_sigma_per_item():
    m, name = _meas()
    assert pose_stds(m) == {name: pytest.approx(0.006)}  # items without a spread are left out
    assert pose_stds(load(SCENE)) == {}


def test_the_rehearsal_twin_gets_the_scene_spreads(monkeypatch):
    from roplay.sim import rehearse as R
    from roplay.sim.skills import SimSkills

    m, name = _meas()
    seen = []

    def pick(self, obj, *a, **k):
        seen.append(dict(self.pose_std))
        raise RuntimeError("stop here")
    monkeypatch.setattr(SimSkills, "pick", pick)
    with pytest.raises(RuntimeError):
        R.rehearse(m, name)
    with pytest.raises(RuntimeError):
        R.rehearse(m, name, pose_std={name: 0.01})  # given: used as is (a Scene has no spreads of its own)
    assert seen == [{name: pytest.approx(0.006)}, {name: 0.01}]


def test_rehearsed_skills_rehearse_and_run_with_the_looks_spreads(monkeypatch, tmp_path):
    from roplay.runtime.g2.rehearsed import RehearsedSkills
    from roplay.sim import rehearse as R
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import to_scene

    monkeypatch.setenv("ROPLAY_DATA", str(tmp_path))
    m, name = _meas()
    got = []

    def rehearse(scene, item, joints, **kw):
        got.append(kw.get("pose_std"))
        return {"item": item, "ok": False, "why": "canned"}
    monkeypatch.setattr(R, "rehearse", rehearse)
    sk = RehearsedSkills(SimRobot(scene=to_scene(m), sensor_noise=False), stationary=True, arms=["right"])
    sk.look_meas = m
    sk.rehearse_pick(name)
    # every rehearsal of the pick (since 12-07 also the other arm / torso-free fallbacks of this torso-allowed
    # skill) gets the look's spread, and the real pick uses the same
    assert got and all(g == {name: pytest.approx(0.006)} for g in got) and sk.pose_std == got[0]


def test_the_table_job_skills_carry_the_spreads():
    from roplay.orchestrator.decider import ScriptedDecider
    from roplay.orchestrator.table_job import table_session

    m, name = _meas()
    s = table_session(m, "rookie", [], decider=ScriptedDecider([]))
    assert s.skills.pose_std == {name: pytest.approx(0.006)}
