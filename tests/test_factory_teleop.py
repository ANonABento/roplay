"""The teleop route without the twin (fast): raw recordings made of plain arrays, the intake's checks, the
conversion to the training format and the factory stages up to the training job.

A made-up recording: the robot at the middle of its safe ranges, one arm joint swinging smoothly under the speed
cap after a second of standing still, the measured joints 50 ms behind the commands, a gripper closing half way
through, and three small camera streams whose picture shifts with the joint (so image motion follows joint motion).
Each fault the validator must reject is one change to that recording.
"""

import json

import numpy as np
import pytest

from roplay.embodiment.profile import load_profile
from roplay.factory import Runner, TaskSpec, create_job
from roplay.factory.episodes import lerobot21 as L
from roplay.factory.episodes.adapter import GRIP_SLICE, GRIPPERS, G2Adapter
from roplay.factory.episodes.dataset import EpisodeDataset
from roplay.factory.teleop import intake as I
from roplay.factory.teleop import stages as S
from roplay.factory.teleop import validate as V
from roplay.factory.teleop.recording import (Recording, RecordingMeta, StreamMeta, as_dict, find_recordings,
                                             from_frame_table, write_recording)

PROFILE = load_profile("agibot_g2_omnipicker")
AD = G2Adapter(PROFILE)
CAMS = list(I.camera_keys())
SIZE = (48, 64)  # h, w of the made-up cameras and of the dataset in these tests (small: fast)
JOINT_HZ, CAM_HZ, FPS = 100.0, 30.0, 30.0
MOVER = "idx61_arm_r_joint1"
LAG_S = 0.05
BASE = "~/gpu/base/RLDX-1.1-PT-IMG"
STUDENT = {"task": "close_box", "base_model": BASE, "train_script": "~/gpu/code/run_train_d.sh",
           "remote_data": "~/gpu/data/close_box", "steps": 3000, "batch": 8, "holdout_layouts": [2]}


def limits(**kw):
    return V.default_limits(PROFILE, FPS, cameras=CAMS, **kw)


def swing(t, amp=0.3, start=1.0, period=6.0):
    """A smooth there-and-back of `amp` rad starting at `start` s (top speed amp * pi / period)."""
    s = np.clip((np.asarray(t) - start) / period, 0.0, 1.0)
    return amp * (1 - np.cos(2 * np.pi * s)) / 2


def picture(angle, rng_seed=0):
    """A fixed texture that slides sideways and brightens with the joint angle: the image changes whenever the joint
    moves, however little (the brightness is not whole grey levels, so rounding does not hide a small move). The
    texture is blotches, not per-pixel noise: on noise the video encoder turns a change of 1 grey level in 1 % of
    the pixels into 4 grey levels everywhere, which no camera image does (and which times the start of a slow
    move 50 ms early)."""
    import cv2

    coarse = np.random.default_rng(rng_seed).uniform(0, 150, (SIZE[0] // 8, SIZE[1] // 8, 3)).astype(np.float32)
    base = cv2.resize(coarse, (SIZE[1], SIZE[0]), interpolation=cv2.INTER_CUBIC).astype(np.float64)
    return np.clip(np.roll(base, int(round(angle * 200)), axis=1) + 300 * angle, 0, 255).astype(np.uint8)


def arrays(seconds=8.0, amp=0.3, period=6.0, pause=None, start=1.0):
    """The joint streams of the made-up recording. pause: (at s, for s) holds everything still in the middle;
    start: when the swing begins."""
    t = np.arange(0.0, seconds, 1 / JOINT_HZ)
    names = list(AD.joints)
    mid = np.array([sum(PROFILE.safe_range(n)) / 2 for n in names])

    def clock(x):  # the motion's own time: stands still during the pause
        if pause is None:
            return x
        return np.where(x < pause[0], x, np.maximum(pause[0], x - pause[1]))

    command = np.tile(mid, (len(t), 1))
    command[:, names.index(MOVER)] += swing(clock(t), amp, start, period)
    position = np.tile(mid, (len(t), 1))
    position[:, names.index(MOVER)] += swing(clock(t - LAG_S), amp, start, period)
    op, cl = PROFILE.end_effectors["right_tool"].open_command, PROFILE.end_effectors["right_tool"].closed_command
    g_cmd = np.full((len(t), 2), op)
    g_cmd[t >= 4.0, 1] = cl
    g_pos = np.full((len(t), 2), op)
    g_pos[:, 1] = op + (cl - op) * np.clip((t - 4.0) / 0.5, 0, 1)
    return {"t": t, "names": names, "position": position, "command": command, "gripper_names": list(GRIPPERS),
            "gripper_position": g_pos, "gripper_command": g_cmd}


def write(root, a=None, *, layout=0, operator_ok=True, cams=CAMS, cam_shift=0.0, drop_frames=(), robot=None, **kw):
    """Write a made-up recording. cam_shift: the cameras' timestamps are this much late; drop_frames: camera frame
    indices that were never captured; robot: another embodiment id in the meta."""
    a = arrays(**kw) if a is None else a
    j = a["names"].index(MOVER)
    ct = np.arange(a["t"][0], a["t"][-1], 1 / CAM_HZ)
    ct = np.delete(ct, list(drop_frames))
    angle = np.interp(ct, a["t"], a["position"][:, j]) - a["position"][0, j]
    frames = np.stack([picture(x) for x in angle])
    m = RecordingMeta(embodiment_id=robot or PROFILE.embodiment_id, task="Close the lid of the burger box.",
                      operator_ok=operator_ok, layout=layout, device="made up (test)",
                      joints=StreamMeta(rate_hz=JOINT_HZ),
                      cameras={c: StreamMeta(rate_hz=CAM_HZ, size=(SIZE[1], SIZE[0])) for c in cams})
    return write_recording(root, m, cameras={c: (ct + cam_shift, frames) for c in cams}, **a)


def checks(rep):
    return sorted({p["check"] for p in rep.problems})


def examine(folder, **lim):
    return I.examine(Recording.open(folder), PROFILE, limits(**lim), image_size=SIZE)


def test_a_clean_recording_becomes_an_episode_on_the_training_clock(tmp_path):
    rep, ep = examine(write(tmp_path / "ep"))
    assert rep.ok, rep.problems
    m = rep.measures
    # the idle second at both ends is cut to keep_idle_s; the swing is 1.0 .. 7.0 s
    assert rep.window == pytest.approx((0.5, 7.5), abs=0.15) and m["cut_start_s"] == pytest.approx(0.5, abs=0.15)
    assert m["top_commanded_speed_rad_s"] == pytest.approx(0.3 * np.pi / 6, rel=0.05)
    assert m["command_lag_s"] == pytest.approx(LAG_S, abs=0.011)
    # the video encoder's key frame (every 30th: 1.0 s, where the swing starts) changes the still picture by 2 grey
    # levels just before the only start from rest, so that start cannot time the cameras: a note, never a rejection
    assert m["head_color_lag_s"] is None and m["head_color_lag_starts"] == 0
    assert "not measurable" in next(w["why"] for w in rep.warnings if w["check"] == "head_color sync")
    assert m["joints_dropped"] == 0 and m["head_color_dropped"] == 0
    T = m["frames"]
    assert T == len(ep["timestamp"]) == pytest.approx(7.0 * FPS, abs=6)
    assert ep["observation.state"].shape == (T, 21) and ep["action"].dtype == np.float32
    assert np.array_equal(ep["action"][:-1], ep["observation.commanded"][1:])  # the twin episodes' contract
    assert np.allclose(ep["timestamp"], np.arange(T) / FPS)
    grip = ep["observation.commanded"][:, GRIP_SLICE.start + 1]
    assert grip[0] == 0.0 and grip[-1] == 1.0 and set(np.unique(grip)) == {0.0, 1.0}  # held, never blended
    assert 0.0 < ep["observation.state"][int(3.8 * FPS), GRIP_SLICE.start + 1] < 1.0  # measured: closing
    for key in I.camera_keys().values():
        assert ep[key].shape == (T, *SIZE, 3) and ep[key].dtype == np.uint8


def test_camera_lag_is_read_at_the_start_from_rest(tmp_path):
    """The swing starts half a second after the encoder's key frame: the picture is still before the start, and the
    cameras are timed there. Stamps 0.2 s late read 0.2 s late; so do stamps 0.2 s late on one camera only."""
    seeing = ("head_color", "right_wrist_color")  # the right arm moves: the head watches it, its wrist camera rides it
    rep, ep = examine(write(tmp_path / "ep", start=1.5, seconds=8.5))
    assert rep.ok and ep is not None, rep.problems
    assert all(abs(rep.measures[f"{c}_lag_s"]) <= 0.03 and rep.measures[f"{c}_lag_starts"] == 1 for c in seeing)
    # the left wrist camera rides an arm that never moves: nothing to time it by, a note
    assert rep.measures["left_wrist_color_lag_s"] is None
    assert [w["check"] for w in rep.warnings] == ["left_wrist_color sync"] and "left arm" in rep.warnings[0]["why"]
    late, ep = examine(write(tmp_path / "late", start=1.5, seconds=8.5, cam_shift=0.2))
    assert ep is None and checks(late) == sorted(f"{c} sync" for c in seeing), late.problems
    assert all(late.measures[f"{c}_lag_s"] == pytest.approx(0.2, abs=0.03) for c in seeing), late.measures
    assert "camera timestamps are off" in late.problems[0]["why"]
    folder = write(tmp_path / "one", start=1.5, seconds=8.5)
    np.save(folder / "head_color.t.npy", np.load(folder / "head_color.t.npy") + 0.2)
    one, _ = examine(folder)
    assert checks(one) == ["head_color sync"], one.problems


FAULTS = {
    "camera frames dropped": (dict(drop_frames=range(100, 112)), "head_color drops"),
    "camera timestamps late": (dict(cam_shift=0.2), "head_color sync"),
    "a long pause": (dict(seconds=12.0, pause=(4.5, 3.0)), "idle"),  # (after the gripper's close at 4 s)
    "too fast": (dict(amp=1.2, period=4.0), "speed"),
    "no verdict": (dict(operator_ok=None), "verdict"),
    "a camera missing": (dict(cams=CAMS[:2]), "cameras"),
    "too short": (dict(seconds=4.0, period=1.5, amp=0.05), "length"),
    "another robot": (dict(robot="some_other_robot"), "meta"),
}


@pytest.mark.parametrize("name", sorted(FAULTS))
def test_the_validator_rejects(tmp_path, name):
    kw, check = FAULTS[name]
    folder = write(tmp_path / "ep", **kw)
    rep, ep = examine(folder)
    assert ep is None and check in checks(rep), (name, rep.problems)
    print(name, "->", [p["why"] for p in rep.problems if p["check"] == check][0])


def edit(tmp_path, change):
    """A clean recording with its joint arrays changed by `change(arrays)` (which may return new arrays)."""
    a = arrays()
    a = change(a) or a
    return write(tmp_path / "ep", a)


def test_joint_stream_faults(tmp_path):
    names = arrays()["names"]
    j = names.index(MOVER)

    def hole(a):
        keep = np.r_[0:300, 330:len(a["t"])]
        return {k: (v[keep] if k not in ("names", "gripper_names") else v) for k, v in a.items()}

    def back(a):
        a["t"][400:] -= 0.5

    def frozen(a):
        a["position"][300:360] = a["position"][300]

    def out_of_range(a):
        a["command"][350:420, names.index("idx64_arm_r_joint4")] = 0.5  # the elbow must not straighten

    def grip(a):
        a["gripper_command"][500:, 0] = 0.4

    def not_this_robot(a):
        a["position"][:, j] += 10.0

    def swapped(a):  # the measured joints recorded as the commands, and the other way round
        a["position"], a["command"] = a["command"], a["position"]

    for change, check in ((hole, "joints drops"), (back, "joints timing"), (frozen, "joints stale"),
                          (out_of_range, "range"), (grip, "grippers"), (not_this_robot, "range"),
                          (swapped, "command lag")):
        rep, ep = examine(edit(tmp_path / change.__name__, change))
        assert ep is None and check in checks(rep), (change.__name__, rep.problems)


def test_limits_come_from_the_profile_and_the_job_can_override(tmp_path):
    lim = limits()
    assert lim.max_joint_vel_rad_s == PROFILE.control.max_joint_vel_rad_s
    assert lim.arm_lag_s == PROFILE.lookahead.lead_s and lim.servo_period_s == 1 / PROFILE.control.joint_servo_rate_hz
    folder = write(tmp_path / "ep", seconds=12.0, pause=(4.5, 3.0))
    assert "idle" in checks(examine(folder)[0])
    assert examine(folder, max_idle_s=4.0, max_idle_frac=0.5)[0].ok
    with pytest.raises(ValueError):
        limits(not_a_limit=1)


def test_a_synchronous_frame_table_with_a_frozen_capture_is_rejected(tmp_path):
    """One table for every stream (what RRC's LeRobot saver writes): a dropped frame shows only as a repeat."""
    folder = write(tmp_path / "ep")
    rec = Recording.open(folder)
    tk = np.arange(rec.t[0], rec.t[-1], 1 / FPS)
    rows = np.clip(np.searchsorted(rec.t, tk), 0, len(rec.t) - 1)
    a = as_dict(rec)
    j = a["names"].index(MOVER)

    def table(freeze):
        angle = a["position"][rows, j] - a["position"][0, j]
        if freeze:
            angle[90:120] = angle[90]
        from roplay.factory.episodes.dataset import _write_mp4

        vids = {}
        for c in CAMS:
            vids[c] = tmp_path / f"{c}_{freeze}.mp4"
            _write_mp4(vids[c], np.stack([picture(x) for x in angle]), FPS)
        meta = rec.meta.model_copy(update={"joints": StreamMeta(rate_hz=FPS)})
        return from_frame_table(meta, t=tk, names=a["names"], position=a["position"][rows], command=a["command"][rows],
                                gripper_names=a["gripper_names"], gripper_position=a["gripper_position"][rows],
                                gripper_command=a["gripper_command"][rows], videos=vids)

    good, ep = I.examine(table(False), PROFILE, limits(), image_size=SIZE)
    assert good.ok and ep is not None, good.problems
    bad, _ = I.examine(table(True), PROFILE, limits(), image_size=SIZE)
    assert "cameras stale" in checks(bad), bad.problems


@pytest.fixture()
def demos(tmp_path):
    """Four recordings: layouts 0, 1, 2 fine (layout 1 marked not done by the operator), one with late cameras."""
    d = tmp_path / "demos"
    write(d / "s1" / "ep_a", layout=0)
    write(d / "s1" / "ep_b", layout=1, operator_ok=False)
    write(d / "s2" / "ep_c", layout=2)
    write(d / "s2" / "ep_d", layout=3, cam_shift=0.2)
    write(d / "s2" / "ep_e", layout=1)
    return d


def test_ingest_then_the_existing_converter(tmp_path, demos):
    rep = I.ingest_folder(demos, tmp_path / "ds", PROFILE, limits(), image_size=SIZE)
    assert (rep["given"], rep["accepted"], rep["rejected"], rep["ok"], rep["not_done"]) == (5, 4, 1, 3, 1)
    # (the left wrist camera rides an arm that never moves: it is not timed)
    assert rep["layouts"] == [0, 1, 2]
    assert rep["rejected_by_check"] == {f"{c} sync": 1 for c in ("head_color", "right_wrist_color")}
    ds = EpisodeDataset(tmp_path / "ds")
    assert ds.fps == FPS and len(ds) == 4 and ds.info["config"]["source"] == "teleop"
    assert [e["seed"] for e in ds.episodes] == [0, 1, 2, 1] and [e["ok"] for e in ds.episodes] == [True, False, True, True]
    assert ds.episodes[0]["tables"] == I.TABLES and ds.episodes[0]["intake"]["measures"]["frames"] == ds.episodes[0]["length"]
    ep = ds.load(0)
    assert ep["observation.images.head"].shape[1:] == (*SIZE, 3) and ep["task"].startswith("Close the lid")
    # the converter the twin teacher's episodes go through, unchanged: good episodes only, layout 2 held out
    conv = L.convert(ds.root, tmp_path / "lr" / "close_box", holdout_seeds=[2], image_size=None, parquet="stage")
    assert conv["kept"] == 3 and conv["dropped"] == {"teacher failed (operator: not done)": 1}
    assert conv["train"]["episodes"] == 2 and conv["heldout"]["episodes"] == 1 and conv["heldout_seeds"] == [2]
    for p in (tmp_path / "lr" / "close_box", tmp_path / "lr" / "close_box_heldout"):
        c = L.check_dataset(p)
        assert not c["errors"], c["errors"]
    names = json.loads((tmp_path / "lr" / "close_box" / "meta" / "info.json").read_text())["features"]["action"]["names"]
    assert len(names) == 21


def job_for(tmp_path, demos, student=STUDENT, wanted=3, **teacher):
    spec = TaskSpec.model_validate({
        "task_id": "close_box", "request": "close the lid of the burger box", "items": ["burger box"],
        "success_check": "the lid is shut", "route": "human_data", "route_reason": "an articulated item",
        "human_demos_wanted": wanted,
        "stage_options": {"teacher": {"demos": str(demos), "image_size": f"{SIZE[0]}x{SIZE[1]}", "min_layouts": 3, **teacher},
                          "student": dict(student)}})
    return create_job(spec, root=tmp_path / "jobs", job_id="j")


def test_the_job_waits_for_demos_then_writes_the_training_job(tmp_path, demos):
    empty = tmp_path / "none"
    empty.mkdir()
    job = job_for(tmp_path, empty)
    s = Runner(job).run()
    assert s["state"] == "needs_human_demos" and s["stopped_at"] == "teacher"
    assert s["needs"]["how_many"] == 3 and any("rad/s" in x for x in s["needs"]["an_episode_is_rejected_for"])
    # too few: it says how many more, and what was rejected
    job = job_for(tmp_path / "b", demos, wanted=5)
    s = Runner(job).run()
    assert s["state"] == "needs_human_demos" and "2 more good episodes" in s["reason"] and "sync x1" in s["reason"]
    # enough: the teacher passes, the student writes the training job and waits for the training run
    job = job_for(tmp_path / "c", demos)
    s = Runner(job).run()
    assert s["stopped_at"] == "student" and s["state"] == "needs_human_demos", s["reason"]
    t = job.result("teacher")
    assert t.verdict == "pass" and t.outputs["ok"] == 3 and t.outputs["layouts"] == [0, 1, 2] and not t.stub
    cmd = s["needs"]["command"]
    assert cmd == ("BASE=~/gpu/base/RLDX-1.1-PT-IMG ~/gpu/code/run_train_d.sh close_box ~/gpu/data/close_box 3000 8")
    d = job.stage_dir("student")
    plan = json.loads((d / S.TRAIN_PLAN).read_text())
    assert plan["episodes"] == 2 and plan["heldout_layouts"] == [2] and plan["heldout_episodes"] == 1
    sh = (d / S.TRAIN_SCRIPT).read_text()
    assert sh.rstrip().endswith(cmd) and "check_lerobot21.py ~/gpu/data/close_box ~/gpu/data/close_box_heldout" in sh
    assert ("--finish-parquet" in sh) == (plan["parquet"] == "stage") and "cd ~/gpu/code" in sh
    assert not L.check_dataset(d / S.LEROBOT / "close_box")["errors"]
    # the training run reports back: the manifest of the learned skill is written
    (d / S.CHECKPOINT).write_text(json.dumps({"checkpoint": "~/gpu/runs/close_box/checkpoint-3000",
                                              "server": "tcp://10.0.0.5:5555", "final_loss": 0.01}))
    s = Runner(job).run(only="student")
    r = job.result("student")
    assert r.verdict == "pass" and r.outputs["trained"] is True, r.reason
    from roplay.factory.gate import load_manifest

    m = load_manifest(str(d / S.MANIFEST))
    assert m.entry == "roplay.factory.rldx.policy:RldxPolicy" and m.policy.rate_hz == FPS and m.policy.horizon == 16
    assert m.params["server"] == "tcp://10.0.0.5:5555" and m.weights.endswith("checkpoint-3000")
    assert m.provenance.job == "j" and m.provenance.dataset.endswith("lerobot21/close_box")
    assert not any(v.real_ok for v in m.verified_embodiments.values())


def test_the_training_job_refuses_the_wrong_base_and_missing_settings(tmp_path, demos):
    job = job_for(tmp_path / "a", demos, student={**STUDENT, "base_model": "RLWRLD/RLDX-1-PT-IMG"})
    s = Runner(job).run()
    assert s["state"] == "failed" and "not a RLDX-1.1 checkpoint" in s["reason"]
    job = job_for(tmp_path / "b", demos, student={"task": "close_box"})
    s = Runner(job).run()
    assert s["state"] == "failed" and "base_model, train_script, remote_data, steps, batch" in s["reason"]
    # a checkpoint trained from another base is refused too
    job = job_for(tmp_path / "c", demos)
    Runner(job).run()
    (job.stage_dir("student") / S.CHECKPOINT).write_text(json.dumps({"checkpoint": "x", "base_model": "RLWRLD/RLDX-1-PT-IMG"}))
    assert "not a RLDX-1.1 base" in Runner(job).run()["reason"]


def test_real_trials_and_the_bars(tmp_path):
    p = tmp_path / S.REAL_TRIALS
    p.write_text("\n".join(json.dumps({"layout": 100 + i, "ok": i < 17}) for i in range(20)) + "\n")
    trials = S.read_trials(p)
    assert len(trials) == 20 and trials[0]["safety_stop"] is False
    ok, line = S.judge_rate(17, 20, 0, min_n=20, min_success=0.8, what="real")
    assert ok and "17/20 (85 %" in line
    assert not S.judge_rate(15, 20, 0, min_n=20, min_success=0.8, what="real")[0]
    assert not S.judge_rate(20, 20, 1, min_n=20, min_success=0.8, what="real")[0]  # one safety stop fails it
    assert "needs at least 20" in S.judge_rate(10, 10, 0, min_n=20, min_success=0.8, what="real")[1]
    p.write_text('{"layout": "a", "ok": true}\n')
    with pytest.raises(ValueError, match="line 1"):
        S.read_trials(p)


def test_find_recordings_and_the_example_spec():
    from pathlib import Path

    from roplay.factory import PIPELINES, load_spec

    spec = load_spec(Path(__file__).resolve().parents[1] / "scripts" / "factory" / "example_teleop_close_box.json")
    assert spec.route == "human_data" and spec.human_demos_wanted
    st = spec.stage_options["student"]
    assert Path(st["base_model"]).name.startswith(S.MODEL_FAMILY) and st["task"] in __import__(
        "roplay.factory.teleop.tasks", fromlist=["TASKS"]).TASKS
    assert PIPELINES["human_data"]["teacher"].endswith("TeleopDemos")
    assert find_recordings(Path(__file__).parent) == []
