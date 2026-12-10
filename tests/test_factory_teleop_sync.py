"""The intake's camera-sync check on plain arrays (no video, no twin): a camera is timed against the joints only at
the arm's starts from rest, where nothing else can be moving the image.

The image-change signal is made up from the joint speed: `gain` grey levels per rad/s, `late` seconds behind, plus
whatever else the test puts in the scene (a lid that swings shut, fingers closing, an encoder's key frame).
"""

import numpy as np
import pytest

from roplay.factory.teleop import validate as V
from roplay.factory.teleop.recording import Recording, RecordingMeta, StreamMeta

from tests.test_factory_teleop import CAM_HZ, JOINT_HZ, MOVER, PROFILE, arrays, limits

CAM = "head_color"
PERIOD = 1 / CAM_HZ
GAIN = 4.0  # grey levels of frame change per rad/s: the image is "changing" (0.02) from half the idle speed up


def recording(a=None, late=0.0, **kw):
    """(Recording without videos, frame-change energy (F,)) for the made-up joint streams."""
    a = arrays(**kw) if a is None else a
    ct = np.arange(a["t"][0], a["t"][-1], PERIOD)
    meta = RecordingMeta(embodiment_id=PROFILE.embodiment_id, task="Close the lid.", operator_ok=True, layout=0,
                         joints=StreamMeta(rate_hz=JOINT_HZ), cameras={CAM: StreamMeta(rate_hz=CAM_HZ)})
    rec = Recording(meta=meta, t=a["t"], names=a["names"], position=a["position"], command=a["command"],
                    gripper_names=a["gripper_names"], gripper_position=a["gripper_position"],
                    gripper_command=a["gripper_command"], camera_t={CAM: ct + late})
    speed = np.abs(np.gradient(a["position"][:, a["names"].index(MOVER)], a["t"]))
    mid = np.r_[ct[0], (ct[1:] + ct[:-1]) / 2]  # a frame's change happened between it and the one before
    return rec, GAIN * np.interp(mid, a["t"], speed)


def judge(rec, energy, **lim):
    rep = V.Report("ep")
    V.check_camera(rec, CAM, energy, limits(**lim), rep, PROFILE)
    return rep


def add(rec, energy, at, level, late=0.0):
    """Image change that is not the arm's: `level` grey levels over the (from, to) seconds `at`."""
    t = rec.camera_t[CAM] - late
    out = energy.copy()
    out[(t >= at[0]) & (t <= at[1])] += level
    return out


def test_a_camera_in_step_reads_zero_and_late_stamps_read_late():
    rep = judge(*recording())
    assert rep.ok and not rep.warnings and abs(rep.measures[f"{CAM}_lag_s"]) <= PERIOD
    assert rep.measures[f"{CAM}_lag_starts"] == 1
    for late in (0.2, 0.1, -0.07):
        rep = judge(*recording(late=late))
        assert [p["check"] for p in rep.problems] == [f"{CAM} sync"], (late, rep.problems, rep.warnings)
        assert rep.measures[f"{CAM}_lag_s"] == pytest.approx(late, abs=PERIOD)
        assert "camera timestamps are off" in rep.problems[0]["why"]
    assert judge(*recording(late=0.03)).ok  # one camera period: inside the allowed 1.5


def test_a_lid_swinging_shut_and_settling_does_not_read_as_camera_lag():
    """What the twin's lid pushes showed: late in the push the lid falls shut ahead of the hand and fills the image,
    and it is still settling after the arm has stopped. Correlating the whole episode reads that as the camera
    being off (the old check; -40 to -110 ms in the twin); the starts from rest do not see it."""
    rec, energy = recording()
    lim = limits()
    # the lid falls (the arm's speed peaks at 2.5 s), then settles after the arm has stopped
    scene = add(rec, add(rec, energy, (2.2, 2.45), 6.0), (7.0, 7.4), 1.5)
    te = (rec.camera_t[CAM][1:] + rec.camera_t[CAM][:-1]) / 2
    speed = np.linalg.norm(np.gradient(rec.position, rec.t, axis=0), axis=1)
    whole, corr = V.best_lag(rec.t, speed, te, scene[1:], lim.lag_search_s, lim.servo_period_s)
    assert corr >= lim.min_lag_corr and abs(whole) > lim.max_camera_lag_periods * PERIOD  # the false alarm
    rep = judge(rec, scene)
    assert rep.ok and abs(rep.measures[f"{CAM}_lag_s"]) <= PERIOD, (rep.problems, rep.measures)
    # ... and stamps that really are late still read late with the lid in the picture
    rec, energy = recording(late=0.2)
    rep = judge(rec, add(rec, add(rec, energy, (2.2, 2.45), 6.0, late=0.2), (7.0, 7.4), 1.5, late=0.2))
    assert not rep.ok and rep.measures[f"{CAM}_lag_s"] == pytest.approx(0.2, abs=PERIOD)


def test_not_measurable_is_a_note_never_a_rejection():
    # the arm is already moving when the recording begins: no start from rest
    a = arrays()
    cut = {k: (v[130:] if k not in ("names", "gripper_names") else v) for k, v in a.items()}
    rep = judge(*recording(cut))
    assert rep.ok and rep.measures[f"{CAM}_lag_s"] is None and "hold still before the first move" in rep.warnings[0]["why"]
    # the fingers close just before the arm starts: the image moves with them first, so that start times nothing
    a = arrays()
    op, cl = PROFILE.end_effectors["right_tool"].open_command, PROFILE.end_effectors["right_tool"].closed_command
    a["gripper_command"][:, 1] = np.where(a["t"] >= 0.95, cl, op)
    a["gripper_position"][:, 1] = op + (cl - op) * np.clip((a["t"] - 0.95) / 0.5, 0, 1)
    rec, energy = recording(a)
    rep = judge(rec, add(rec, energy, (0.95, 1.45), 2.0))
    assert rep.ok and rep.measures[f"{CAM}_lag_starts"] == 0 and V.motion_starts(rec, limits(), PROFILE, 0.2) == []
    # the picture changes just before the start with nothing moving (an encoder's key frame, a lid still swinging)
    rec, energy = recording()
    rep = judge(rec, add(rec, energy, (0.97, 1.06), 2.0))
    assert rep.ok and rep.measures[f"{CAM}_lag_s"] is None and "not measurable" in rep.warnings[0]["why"]
    # a camera that hardly sees the arm (its image never changes by a frame's worth)
    rec, energy = recording()
    rep = judge(rec, energy * 0.01)
    assert rep.ok and rep.measures[f"{CAM}_lag_s"] is None and rep.warnings[0]["check"] == f"{CAM} sync"


def test_one_spoiled_start_among_several_does_not_decide():
    """Three starts from rest (two pauses); something else moves the image early at one of them. The median is the
    camera's own lag; a constant error shows at all three."""
    from tests.test_factory_teleop import swing

    def three(late):
        a = arrays(seconds=14.0)
        j = a["names"].index(MOVER)
        mid = a["position"][0, j]
        move = sum(swing(a["t"], 0.2, start=s, period=3.0) for s in (1.0, 5.0, 9.0))
        a["command"][:, j] = mid + move
        a["position"][:, j] = mid + np.interp(a["t"] - 0.05, a["t"], move)
        a["gripper_command"][:] = a["gripper_command"][0]
        a["gripper_position"][:] = a["gripper_position"][0]
        rec, energy = recording(a, late=late)
        return rec, add(rec, energy, (5.03, 5.3), 1.0, late=late)  # at the second start the image moves early

    rec, energy = three(0.0)
    assert len(V.motion_starts(rec, limits(), PROFILE, 0.2)) == 3
    rep = judge(rec, energy)
    assert rep.ok and rep.measures[f"{CAM}_lag_starts"] >= 2 and abs(rep.measures[f"{CAM}_lag_s"]) <= PERIOD
    rep = judge(*three(0.15))
    assert not rep.ok and rep.measures[f"{CAM}_lag_s"] == pytest.approx(0.15, abs=PERIOD)


def test_a_wrist_camera_is_timed_by_the_arm_it_rides_on():
    """The right arm starts; the left wrist camera sees something 130 ms later (the lid, pushed). That is not its
    clock: it rides the left arm, which never moved, so it is not timed at all. The same picture on the right wrist
    camera, which rides the arm that started, is late stamps."""
    rec, energy = recording(late=0.13)
    for cam, arm in (("left_wrist_color", "left"), ("right_wrist_color", "right")):
        assert V.camera_arm(PROFILE, cam) == arm
        rec.meta.cameras[cam] = rec.meta.cameras[CAM]
        rec.camera_t[cam] = rec.camera_t[CAM]
    assert V.camera_arm(PROFILE, CAM) is None
    rep = V.Report("ep")
    for cam in ("left_wrist_color", "right_wrist_color"):
        V.check_camera(rec, cam, energy, limits(), rep, PROFILE)
    assert [p["check"] for p in rep.problems] == ["right_wrist_color sync"]
    assert [w["check"] for w in rep.warnings] == ["left_wrist_color sync"] and "left arm" in rep.warnings[0]["why"]
    assert rep.measures["left_wrist_color_lag_s"] is None
    left = list(PROFILE.arms["left"].joints)
    assert V.motion_starts(rec, limits(), PROFILE, 0.2, left) == [] and len(V.motion_starts(rec, limits(), PROFILE, 0.2)) == 1


def test_the_bars_are_named_limits():
    rec, energy = recording(late=0.1)
    assert not judge(rec, energy).ok and judge(rec, energy, max_camera_lag_periods=4.0).ok
    lim = limits()
    assert lim.start_rest_periods == 6.0 and lim.min_start_corr == 0.75
    assert judge(*recording(), start_rest_periods=40.0).measures[f"{CAM}_lag_s"] is None  # 1.3 s of rest: not there
