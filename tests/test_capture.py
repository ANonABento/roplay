"""Capture tools: a synthetic Quest recording (the recorder's exact files and conventions) through
scripts/capture/quest_to_v2s.py, then into the Vid2Sim draft maker; and a Ray-Ban take through
rayban_to_v2s.py."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "capture"))

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


@pytest.fixture(scope="module")
def quest(tmp_path_factory):
    import synth_quest_take as synth
    from quest_to_v2s import convert

    root = tmp_path_factory.mktemp("quest")
    truth = synth.make_session(root / "session")
    # synthetic frames are 320 px (a real PCA frame: 1280), so keep the depth grid at the real
    # 1280 / 4 density
    take = convert(root / "session", root / "take", depth_div=1)
    return root, truth, take


def test_conventions_round_trip():
    from quest_to_v2s import unity_camera_to_world, xr_to_unity
    import synth_quest_take as synth

    T = synth.camera_pose(0.7)
    p, q = synth.to_unity_camera(T)
    assert np.allclose(unity_camera_to_world(p, q), T, atol=1e-9)
    pa, qa = synth.to_xr_app(p, np.eye(3))
    pu, _ = xr_to_unity(pa, qa)
    assert np.allclose(synth.A_R @ pu + synth.A_T, p, atol=1e-9)


def test_take_files_and_qa(quest):
    root, truth, take = quest
    out = root / "take"
    assert json.loads((out / "take.json").read_text())["format"] == "roplay-v2s-take/1"
    assert take["has"] == {"frames": True, "hands": True, "depth": True}
    assert take["n_frames"] == 90 and len(list((out / "frames").glob("*.jpg"))) == 90
    assert take["label"]["item"] == "soup can"
    qa = take["qa"]
    assert qa["intrinsics_from"] == "viewport_rays"
    assert qa["align"] == "head_fit" and qa["align_res_mm_p95"] < 1.0  # app space found from the head
    assert abs(qa["app_to_world_yaw_deg"] - 12.0) < 0.1
    assert qa["hand1_seen_frac"] == 1.0 and qa["hand0_seen_frac"] == 0.0


def test_cameras_and_hands_match_truth(quest):
    from quest_to_v2s import load_take

    root, truth, _ = quest
    t = load_take(root / "take")
    cam = t["cameras"]
    assert np.allclose(cam["K"][0], truth["K"], atol=1e-6)
    assert np.allclose(cam["T_world_cam"], truth["T_world_cam"], atol=1e-6)
    # the right hand at each frame time vs the hand at that time (interpolated from 72 Hz capture
    # times that are 30 ms behind the display time they were logged at)
    import synth_quest_take as synth

    j = t["hands"]["joints26_world"][:, 1]
    gt = np.stack([synth.hand_joints(s) for s in truth["frame_t_s"]])
    err = np.linalg.norm(j - gt, axis=-1)
    assert np.nanmax(err) < 0.002
    assert np.isnan(t["hands"]["joints26_world"][:, 0]).all()
    # camera frame: index tip projects where the world point does
    jc = t["hands"]["joints26_cam"][45, 1, 10]
    Tc = np.linalg.inv(cam["T_world_cam"][45])
    assert np.allclose(jc, Tc[:3, :3] @ j[45, 10] + Tc[:3, 3], atol=1e-9)
    # MediaPipe order: 0 wrist, 4 thumb tip, 8 index tip
    assert np.allclose(t["hands"]["joints21_world"][:, 1, [0, 4, 8]], j[:, [1, 5, 10]], equal_nan=True)


def test_depth_lands_on_the_item(quest):
    from quest_to_v2s import load_take, read_video

    root, truth, _ = quest
    t = load_take(root / "take")
    rgb = read_video(root / "session" / "left_camera.mp4")
    red = (rgb[..., 0] > 140) & (rgb[..., 1] < 90)
    assert red[0].sum() > 500  # the can is in view, top row first
    from quest_to_v2s import masked_points

    p = masked_points(t, 0, red[0])
    assert len(p) > 30
    # the item's points: on the can's side / top (radius 35 mm around its axis, 0..10 cm up)
    rho = np.hypot(p[:, 0] - truth["item_c"][0], p[:, 1] - truth["item_c"][1])
    assert np.median(np.abs(rho - truth["item_r"])) < 0.006
    assert 0.0 <= np.median(p[:, 2]) <= truth["item_h"]


def test_quest_take_makes_a_draft(quest):
    """End to end: the converted take + colour masks -> extract.Clip -> SkillPackage draft."""
    from quest_to_v2s import make_clip, read_video
    from roplay.vid2sim.contract import check_draft
    from roplay.vid2sim.extract import make_draft

    root, truth, _ = quest
    rgb = read_video(root / "session" / "left_camera.mp4")
    masks = [(f[..., 0] > 140) & (f[..., 1] < 90) for f in rgb]
    clip = make_clip(root / "take", masks)
    assert clip.label == "soup can" and clip.hand.shape == (90, 21, 3)
    d = make_draft(clip)
    oa = d.skill.object_abstraction
    assert oa.primitive_type == "cylinder"
    assert abs(oa.dimensions_m["radius"] - truth["item_r"]) < 0.006
    assert abs(oa.dimensions_m["height"] - truth["item_h"]) < 0.015
    assert d.evidence["lift_m"] > 0.07
    # contacts at the pinch height, on opposite sides of the can
    kc = d.keypoints_cam()  # the clip's frame = the take's world
    for k in ("contact_thumb", "contact_finger"):
        assert abs(kc[k][2] - truth["grasp_z"]) < 0.02
    assert kc["contact_thumb"][1] < truth["item_c"][1] < kc["contact_finger"][1]
    assert check_draft(d.skill) == []


def test_rayban_take(tmp_path):
    from rayban_to_v2s import convert_rayban

    # a phone recording as the app writes it: Annex-B HEVC + frames.csv + take.json (+ IMU)
    raw = tmp_path / "rb"
    raw.mkdir()
    n, w, h = 20, 72, 128
    frames = np.zeros((n, h, w, 3), np.uint8)
    frames[:, :, :, 1] = np.linspace(0, 255, n, dtype=np.uint8)[:, None, None]
    enc = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                          "-r", "30", "-i", "-", "-c:v", "libx265", "-x265-params", "log-level=error",
                          "-pix_fmt", "yuv420p", "-f", "hevc", str(raw / "video.hevc")],
                         input=frames.tobytes(), capture_output=True)
    if enc.returncode:
        pytest.skip(f"no libx265: {enc.stderr[-200:]!r}")
    t0 = 1_000_000_000
    rows = ["frame_index,pts_us,arrival_elapsed_ns,arrival_wall_ms,width,height,keyframe,bytes"]
    rows += [f"{i},{i * 33333},{t0 + i * 33_333_333 + 5_000_000},{1_765_000_000_000 + i * 33},{w},{h},{int(i == 0)},100"
             for i in range(n)]
    (raw / "frames.csv").write_text("\n".join(rows) + "\n")
    (raw / "motion.csv").write_text("timestamp_ns,source,ax,ay,az,gx,gy,gz,qx,qy,qz,qw\n"
                                    + "".join(f"{t0 + i * 16_666_666},glasses,0,0,9.8,0,0,0,0,0,0,1\n" for i in range(60)))
    (raw / "take.json").write_text(json.dumps({"format": "roplay-rayban-take/1", "item": "mug", "task": "pick and place",
                                               "operator": "w01", "video_quality": "HIGH", "fps": 30,
                                               "codec": "hevc"}))
    take = convert_rayban(raw, tmp_path / "out")
    assert take["source"] == "rayban_meta_gen2" and take["n_frames"] == n
    assert take["has"] == {"frames": True, "hands": False, "depth": False, "imu": True}
    assert take["label"]["item"] == "mug" and take["depth_mode"] == "none"
    cam = dict(np.load(tmp_path / "out" / "cameras.npz"))
    assert cam["t_ns"].shape == (n,) and np.isnan(cam["T_world_cam"]).all()
    assert abs(take["fps"] - 30.0) < 0.5
    assert len(list((tmp_path / "out" / "frames").glob("*.jpg"))) == n
    assert (tmp_path / "out" / "video.mp4").exists()
