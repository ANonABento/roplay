"""A 30 Hz / 192x320 student through the factory gate in the twin (slow).

One teacher episode recorded the way RLDX-1.1 is trained (30 Hz, all three cameras at 192x320 squash; no images
written: the frames' settings are in the dataset's config), demo table seed 13, can_0 (a teacher success on 12-07).
Then:
- the open-loop replay (replay.py) at 30 Hz: chunk knots 3.33 servo ticks apart, within the replay tolerance;
- the gate runs the test-only replay policy as a 30 Hz student: 16-step chunks, 8 executed, the next asked for up
  to 4 steps ahead under a declared 90 ms inference latency (sim time), frames rendered at 192x320 -> PASS, item
  and joints end where the teacher's did (gaps printed; tolerance 2 cm / 0.02 rad, as replay's);
- a manifest at 10 Hz, or with 200x320 frames, against that 30 Hz / 192x320 dataset fails the gate loudly, before
  any case runs.
~1-3 min here (a first run in a fresh checkout also builds the reach map, ~100 s).
"""

import json

import numpy as np
import pytest
import yaml

from roplay.factory import Runner, TaskSpec, create_job
from roplay.factory.job import Job

pytestmark = pytest.mark.slow

SEED = 13
STAGES = {"teacher": "roplay.factory.episodes.teacher:PlannerTeacher", "gate": "roplay.factory.gate:GateStage"}
CAMS = ["head_color", "left_wrist_color", "right_wrist_color"]
JOINT_TOL, ITEM_TOL = 0.02, 0.02


def _write(path, m):
    path.write_text(yaml.safe_dump(m.model_dump(mode="json", exclude_none=True), sort_keys=False))
    return path


def _manifest(root, name, ds, rate=30, latency=0.09, size=(192, 320), horizon=16, execute=8):
    from roplay.factory.gate import student_manifest

    pol = {"max_delay_steps": 4 if latency else 0, "latency_s": latency,
           "obs": {"image_size": list(size), "image_fit": "squash"}}
    return _write(root / f"{name}.yaml", student_manifest(
        name, "roplay.factory.gate_policies:ReplayPolicy", weights=str(ds), cameras=CAMS, rate_hz=rate,
        horizon=horizon, execute=execute, timeout_s=300, policy=pol))


@pytest.fixture(scope="module")
def job(tmp_path_factory):
    pytest.importorskip("mujoco")
    from roplay.sim.g2_model import G2_SRC

    if not G2_SRC.exists():
        pytest.skip("third_party/genie_sim_robot_model not cloned")
    root = tmp_path_factory.mktemp("factory30")
    spec = TaskSpec.model_validate({
        "task_id": "pick_bin_30hz", "request": "put the item in the bin", "items": ["any"],
        "success_check": "the item is in the bin, nothing else moved", "route": "sim", "route_reason": "rigid items",
        "stage_options": {
            "teacher": {"episodes": 1, "seed0": SEED, "items_per_seed": 1, "cameras": False, "fps": 30,
                        "image_size": "192x320", "image_fit": "squash", "min_success": 0.0},
            "gate": {"cases": [[SEED, "can_0"]]}}})
    j = create_job(spec, root=root, job_id="j")
    ds = j.stage_dir("teacher") / "dataset"
    man = _manifest(root, "replay_30hz", ds)
    spec.stage_options["gate"]["skill"] = str(man)
    (j.dir / "spec.json").write_text(spec.model_dump_json(indent=1))
    j = Job(j.dir)
    st = Runner(j, stages=STAGES).run()
    return j, root, ds, st


def test_open_loop_replay_at_30hz_is_within_tolerance(job):
    from roplay.factory.episodes.dataset import EpisodeDataset
    from roplay.factory.episodes.replay import replay_episode

    j, _, ds, _ = job
    d = EpisodeDataset(ds)
    assert d.fps == 30 and d.info["config"]["image_size"] == [192, 320] and d.episodes[0]["ok"], d.episodes[0]["label"]
    rep = replay_episode(d, 0)
    print("open-loop replay at 30 Hz:", rep)
    assert rep["within_tol"], rep


def test_gate_passes_a_30hz_192x320_replay_under_90ms_latency(job):
    from roplay.factory.episodes.adapter import ARM_SLICE, WAIST_SLICE
    from roplay.factory.episodes.dataset import EpisodeDataset

    j, _, ds, st = job
    rows = {r["stage"]: r for r in st["stages"]}
    r = j.result("gate")
    print(r.reason)
    assert rows["teacher"]["state"] == "pass" and rows["gate"]["state"] == "pass", r.reason
    o = r.outputs
    assert o["n"] == 1 and o["student"]["ok"] == 1 and o["teacher"]["ok"] == 1 and o["safety_refusals"] == 0
    rep = json.loads((j.stage_dir("gate") / "report.json").read_text())
    assert rep["obs"]["fps"] == 30 and set(map(tuple, rep["obs"]["image_size"].values())) == {(192, 320)}
    case = json.loads((j.stage_dir("gate") / "cases.jsonl").read_text().splitlines()[0])["student"]
    frame = case["obs"]["frame"]
    for k in ("head", "wrist_left", "wrist_right"):  # what the student was handed: the dataset's size
        assert frame[f"observation.images.{k}"] == [192, 320, 3]
    assert frame["observation.state"] == [21]
    pt = case["policy_timing"]
    assert pt["mode"] == "declared" and pt["lead_steps"] == 3 and pt["late"] == 0 and pt["hold_ticks"] == 0
    assert pt["first_wait_s"] == pytest.approx(0.09)
    # end state against the teacher's recording
    t_ep = EpisodeDataset(ds).load(0, images=False)
    s_ds = EpisodeDataset(j.stage_dir("gate") / "student_episodes")
    assert s_ds.fps == 30
    s_ep = s_ds.load(0, images=False)
    idx = np.r_[np.arange(21)[ARM_SLICE], np.arange(21)[WAIST_SLICE]]
    joint_gap = float(np.abs(s_ep["observation.state"][-1][idx] - t_ep["observation.state"][-1][idx]).max())
    item_gap = rep["item_end_gap_m"][f"{SEED}:can_0"]
    # over the run: the student's measured joints at the teacher's frame times (+ the first chunk's 90 ms wait: policy
    # time starts there), interpolated from its own 30 Hz frames
    ts, tt = s_ep["timestamp"].astype(float) - pt["first_wait_s"], t_ep["timestamp"].astype(float)
    tt = tt[tt <= ts[-1]]
    run_gap = max(float(np.abs(np.interp(tt, ts, s_ep["observation.state"][:, i]) - t_ep["observation.state"][:len(tt), i]).max())
                  for i in idx)
    print(f"30 Hz replay through the gate, 90 ms declared latency: item end gap {item_gap * 1e3:.1f} mm, joint end gap "
          f"{joint_gap:.4f} rad, joint gap over the run {run_gap:.4f} rad; {pt['calls']} calls, {pt['switches']} switches, "
          f"largest step {pt['max_step_rad']:.5f} rad/tick, top speed {case['monitor']['top_speed_rad_s']} rad/s")
    assert item_gap < ITEM_TOL and joint_gap < JOINT_TOL and run_gap < 2 * JOINT_TOL


@pytest.mark.parametrize("latency", [0.0, 0.03])
def test_the_same_replay_at_other_latencies(job, latency, tmp_path):
    """For comparison with the 90 ms run above: synchronous (0) and 30 ms, through evaluate() directly."""
    from roplay.factory.gate import evaluate, load_manifest

    j, root, ds, _ = job
    m = load_manifest(str(_manifest(root, f"replay_{int(latency * 1e3)}ms", ds, latency=latency)))
    rep = evaluate(m, [(SEED, "can_0")], tmp_path, cache_sources=[ds], datasets=[ds], progress=lambda *_: None)
    case = json.loads((tmp_path / "cases.jsonl").read_text().splitlines()[0])["student"]
    pt = case["policy_timing"]
    print(f"latency {latency * 1e3:.0f} ms: {rep['verdict']}, item end gap {rep['item_end_gap_m'][f'{SEED}:can_0'] * 1e3:.1f} mm, "
          f"lead {pt['lead_steps']}, calls {pt['calls']}, largest step {pt['max_step_rad']:.5f} rad/tick")
    assert rep["verdict"] == "pass" and pt["late"] == 0 and pt["hold_ticks"] == 0


def test_a_rate_or_size_mismatch_fails_the_gate_loudly(job):
    j, root, ds, _ = job
    if j.result("teacher") is None:
        pytest.skip("needs the job (run the module)")
    for name, kw, says in [("replay_10hz", dict(rate=10, horizon=10, execute=10, latency=0.0),
                            "runs at 10 Hz (policy.rate_hz) but its training dataset was recorded at 30 Hz"),
                           ("replay_200", dict(size=(200, 320)),
                            "is 200x320 in the manifest (policy.obs.image_size) but 192x320 in its training dataset")]:
        man = _manifest(root, name, ds, **kw)
        spec = j.spec.model_copy(deep=True)
        spec.stage_options["gate"]["skill"] = str(man)
        (j.dir / "spec.json").write_text(spec.model_dump_json(indent=1))
        jj = Job(j.dir)
        Runner(jj, stages=STAGES).run(only="gate")
        r = jj.result("gate")
        print(r.reason)
        assert r.verdict == "fail" and "nothing was run" in r.reason and says in r.reason, r.reason
