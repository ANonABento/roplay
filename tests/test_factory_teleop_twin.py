"""The teleop route end to end in the twin, up to (not including) training (slow: three scripted episodes with
cameras, their replays and two gate cases; about 4 min on the shared Mac, one process).

A scripted operator closes the burger box's lid in the twin on layouts 0, 1 and 2; a tap records raw streams the way
a recorder on the robot would (100 Hz joints, 30 Hz cameras, each on its own timestamps). Then the factory job:
- the teacher slot checks the recordings and writes the episode dataset;
- the student slot converts it (layout 2 held out), writes the RLDX-1.1 training job and waits; a made-up
  checkpoint.json stands in for the training run;
- the gate replays a training episode under the guard (no refusal, the lid shuts again), runs a student in the twin
  on the held-out layout (the test-only replay policy passes, a do-nothing policy fails though it claims "done"),
  and waits for real trials, which a made-up real_trials.jsonl then supplies.
Faults injected into a real twin recording (late camera timestamps, a dropped stretch of frames) are rejected.
"""

import json

import numpy as np
import pytest

from roplay.factory import Runner, TaskSpec, create_job
from roplay.factory.job import Job

pytestmark = pytest.mark.slow

SEEDS = (0, 1, 2)
HELD = 2
CAMS = ["head_color", "left_wrist_color", "right_wrist_color"]


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    pytest.importorskip("mujoco")
    from roplay.sim.g2_model import G2_SRC

    if not G2_SRC.exists():
        pytest.skip("third_party/genie_sim_robot_model not cloned")
    from roplay.factory.teleop.twin import record_synthetic

    out = tmp_path_factory.mktemp("teleop_raw")
    verdicts = {s: record_synthetic("close_box", s, out)[1] for s in SEEDS}
    print({s: v["why"] for s, v in verdicts.items()})
    return out, verdicts


def _manifest(path, name, entry, ds):
    from roplay.factory.gate import student_manifest
    from roplay.factory.planner.stages import write_manifest

    m = student_manifest(name, entry, weights=str(ds), cameras=[], rate_hz=30, horizon=16, execute=8, timeout_s=120,
                         policy={"obs": {"image_size": [192, 320], "image_fit": "squash"}})
    return write_manifest(path, m)


@pytest.fixture(scope="module")
def job(raw, tmp_path_factory):
    out, _ = raw
    root = tmp_path_factory.mktemp("teleop_jobs")
    spec = TaskSpec.model_validate({
        "task_id": "close_box", "request": "close the lid of the burger box", "items": ["burger box"],
        "success_check": "the lid is shut and the box stands where it stood", "route": "human_data",
        "route_reason": "an articulated item the planner cannot move", "human_demos_wanted": 3,
        "stage_options": {
            "teacher": {"demos": str(out), "min_layouts": 3},
            "student": {"task": "close_box", "base_model": "~/gpu/base/RLDX-1.1-PT-IMG",
                        "train_script": "~/gpu/code/run_train_d.sh", "remote_data": "~/gpu/data/close_box",
                        "steps": 3000, "batch": 8, "holdout_layouts": [HELD]},
            "gate": {"seeds": [HELD], "audit_episodes": 1, "twin_required": True, "min_cases": 1, "min_real_trials": 20}}})
    j = create_job(spec, root=root, job_id="j")
    st = Runner(j).run()
    return j, root, st


def test_the_scripted_operator_closes_the_lid_and_the_tap_records_raw_streams(raw):
    from roplay.factory.teleop.recording import Recording, find_recordings

    out, verdicts = raw
    assert all(v["ok"] for v in verdicts.values()), verdicts
    recs = [Recording.open(p) for p in find_recordings(out)]
    assert len(recs) == len(SEEDS)
    r = recs[0]
    assert r.meta.joints.rate_hz == 100 and set(r.videos) == set(CAMS) and r.meta.operator_ok is True
    assert len(r.names) == 19 and r.position.shape == r.command.shape and r.gripper_names == ["left_tool", "right_tool"]
    assert np.allclose(np.diff(r.t), 0.01, atol=1e-6)
    ct = r.camera_t["head_color"]
    assert set(np.round(np.diff(ct), 2)) <= {0.03, 0.04} and len(ct) == pytest.approx(30 * r.t[-1], abs=3)
    assert 15 < r.t[-1] < 60  # an episode is 20-45 s at the 0.3 rad/s cap


def test_the_job_checks_converts_and_stops_at_the_training_run(job):
    from roplay.factory.episodes import lerobot21 as L
    from roplay.factory.episodes.dataset import EpisodeDataset
    from roplay.factory.teleop import stages as S

    j, _, st = job
    t = j.result("teacher")
    print(t.reason)
    assert t.verdict == "pass" and t.outputs["ok"] == 3 and t.outputs["rejected"] == 0, t.reason
    rep = json.loads((j.stage_dir("teacher") / S.INTAKE_REPORT).read_text())
    for row in rep["recordings"]:
        m = row["measures"]
        assert m["top_commanded_speed_rad_s"] <= 0.3 and m["joints_dropped"] == 0 and abs(m["right_wrist_color_lag_s"]) <= 0.05
        assert 0.0 <= m["command_lag_s"] <= 0.1
    ds = EpisodeDataset(j.stage_dir("teacher") / S.DATASET)
    assert ds.fps == 30 and ds.info["config"]["shadows"] is False
    ep = ds.load(0)
    assert ep["observation.images.wrist_right"].shape[1:] == (192, 320, 3)
    assert np.array_equal(ep["action"][:-1], ep["observation.commanded"][1:])
    assert st["stopped_at"] == "student" and st["state"] == "needs_human_demos"
    assert st["needs"]["command"].startswith("BASE=~/gpu/base/RLDX-1.1-PT-IMG ~/gpu/code/run_train_d.sh close_box ")
    plan = json.loads((j.stage_dir("student") / S.TRAIN_PLAN).read_text())
    assert plan["episodes"] == 2 and plan["heldout_layouts"] == [HELD]
    lr = j.stage_dir("student") / S.LEROBOT / "close_box"
    c = L.check_dataset(lr)
    assert not c["errors"], c["errors"]
    assert json.loads((lr / "meta" / "info.json").read_text())["fps"] == 30


def test_the_gate_replay_passes_do_nothing_fails_and_real_trials_decide(job):
    from roplay.factory.teleop import stages as S

    j, root, _ = job
    (j.stage_dir("student") / S.CHECKPOINT).write_text(json.dumps({"checkpoint": "~/gpu/runs/close_box/checkpoint-3000"}))
    ds = j.stage_dir("teacher") / S.DATASET

    def gate_with(skill):
        spec = j.spec.model_copy(deep=True)
        spec.stage_options["gate"]["skill"] = str(skill)
        (j.dir / "spec.json").write_text(spec.model_dump_json(indent=1))
        jj = Job(j.dir)
        st = Runner(jj).run()
        return jj, st

    nothing = _manifest(root / "nothing.yaml", "do_nothing", "roplay.factory.gate_policies:DoNothingPolicy", ds)
    jj, st = gate_with(nothing)
    r = jj.result("gate")
    print(r.reason)
    assert jj.result("student").verdict == "pass" and r.verdict == "fail" and "twin, held-out layouts" in r.reason
    assert r.outputs["twin"]["ok"] == 0 and r.outputs["replay_audit"] == {"n": 1, "reproduced": 1}
    case = json.loads((jj.stage_dir("gate") / "cases.jsonl").read_text().splitlines()[0])
    assert case["claimed_ok"] is True and case["judge"]["closed"] is False  # it said done; the lid is open

    replay = _manifest(root / "replay.yaml", "replay", "roplay.factory.gate_policies:ReplayPolicy", ds)
    jj, st = gate_with(replay)
    r = jj.result("gate")
    print(r.reason)
    assert r.verdict == "needs_human" and st["stopped_at"] == "gate" and "needs real trials" in r.reason
    assert r.outputs["twin"] == {"ok": 1, "n": 1, "stops": 0, "required": True, "passed": True}
    assert st["needs"]["not_these_layouts"] == [0, 1]
    # a robot day reports 20 trials on other layouts: 18 good, no safety stop
    trials = jj.stage_dir("gate") / S.REAL_TRIALS
    trials.write_text("".join(json.dumps({"layout": 100 + i, "ok": i >= 2, "by": "test"}) + "\n" for i in range(20)))
    st = Runner(jj).run()
    r = jj.result("gate")
    print(r.reason)
    assert r.verdict == "pass" and "18/20 (90 %" in r.reason and st["state"] == "done"
    # trials on a layout it trained on do not count
    trials.write_text("".join(json.dumps({"layout": i % 2, "ok": True}) + "\n" for i in range(20)))
    assert Runner(jj).run()["state"] == "failed" and "trained on" in jj.result("gate").reason


def test_faults_in_a_twin_recording_are_rejected(raw, tmp_path):
    from roplay.embodiment.profile import load_profile
    from roplay.factory.teleop import intake as I
    from roplay.factory.teleop import validate as V
    from roplay.factory.teleop.recording import Recording, find_recordings

    out, _ = raw
    profile = load_profile("agibot_g2_omnipicker")
    lim = V.default_limits(profile, 30, cameras=CAMS)
    rec = Recording.open(find_recordings(out)[0])
    good, _ = I.examine(rec, profile, lim, build=False)
    assert good.ok, good.problems
    late = Recording.open(rec.root)
    late.camera_t = {c: t + 0.15 for c, t in late.camera_t.items()}  # camera timestamps 150 ms late
    rep, _ = I.examine(late, profile, lim, build=False)
    assert {"head_color sync", "right_wrist_color sync"} <= {p["check"] for p in rep.problems}, rep.problems
    slow = Recording.open(rec.root)
    slow.t = slow.t * 0.5  # the same motion in half the time: twice the speed
    slow.camera_t = {c: t * 0.5 for c, t in slow.camera_t.items()}
    rep, _ = I.examine(slow, profile, lim, build=False)
    assert "speed" in {p["check"] for p in rep.problems}, rep.problems
