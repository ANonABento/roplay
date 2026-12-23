"""Capture tools: a synthetic Quest recording (the recorder's exact files and conventions) through
scripts/capture/quest_to_v2s.py, then into the Vid2Sim draft maker; a Ray-Ban take through
rayban_to_v2s.py, with and without a camera calibration; and the Ray-Ban calibration itself
(calib_rayban.py) on ChArUco views rendered through known pinhole / fisheye cameras."""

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


def write_rayban_take(raw, frames, extra_meta=None):
    """A phone recording as the app writes it: Annex-B HEVC + frames.csv + take.json (+ IMU)."""
    raw.mkdir(parents=True, exist_ok=True)
    n, h, w = frames.shape[:3]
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
                                               "codec": "hevc", **(extra_meta or {})}))
    return raw


def test_rayban_take(tmp_path):
    from rayban_to_v2s import convert_rayban

    n, w, h = 20, 72, 128
    frames = np.zeros((n, h, w, 3), np.uint8)
    frames[:, :, :, 1] = np.linspace(0, 255, n, dtype=np.uint8)[:, None, None]
    raw = write_rayban_take(tmp_path / "rb", frames)
    (tmp_path / "nocalib").mkdir()
    take = convert_rayban(raw, tmp_path / "out", calib_dir=tmp_path / "nocalib")
    assert take["source"] == "rayban_meta_gen2" and take["n_frames"] == n
    assert take["has"] == {"frames": True, "hands": False, "depth": False, "imu": True}
    assert take["label"]["item"] == "mug" and take["depth_mode"] == "none"
    cam = dict(np.load(tmp_path / "out" / "cameras.npz"))
    assert cam["t_ns"].shape == (n,) and np.isnan(cam["T_world_cam"]).all()
    assert abs(take["fps"] - 30.0) < 0.5
    assert len(list((tmp_path / "out" / "frames").glob("*.jpg"))) == n
    assert (tmp_path / "out" / "video.mp4").exists()
    # no calibration: clearly flagged, K NaN
    assert take["intrinsics"]["status"] == "none" and "NO CAMERA CALIBRATION" in take["intrinsics"]["warning"]
    assert take["qa"]["calibration"].startswith("NONE")
    assert np.isnan(cam["K"]).all() and str(cam["dist_model"]) == "none"


# --- Ray-Ban camera calibration -------------------------------------------------------------------

def _close_mapping(model_a, Ka, Da, model_b, Kb, Db, size, inner=0.8):
    """Largest pixel disagreement between two camera models over the inner part of the image."""
    from calib_rayban import pixel_rays, project

    W, H = size
    m = (1 - inner) / 2
    g = np.stack(np.meshgrid(np.linspace(m * W, (1 - m) * W, 15), np.linspace(m * H, (1 - m) * H, 25)), -1).reshape(-1, 2)
    r = pixel_rays(model_a, Ka, Da, g)
    return float(np.max(np.linalg.norm(project(model_b, Kb, Db, r / r[:, 2:3], np.zeros(3), np.zeros(3)) - g, axis=1)))


@pytest.mark.parametrize("model", ["pinhole", "fisheye"])
def test_calibration_recovers_camera(model):
    """ChArUco views rendered through a known camera -> calibrate_views (model 'auto') gets the model
    family, K and the distortion back."""
    pytest.importorskip("cv2")
    from calib_rayban import BoardSpec, calibrate_views, detect, fov_deg, make_detector
    from synth_calib import SIZE, TRUTH, Renderer, calibration_poses

    spec = BoardSpec()
    tr = TRUTH[model]
    rend = Renderer(spec, model, tr["K"], tr["dist"])
    rng = np.random.default_rng(1)
    det = make_detector(spec)
    dets = {}
    for i, (R, t) in enumerate(calibration_poses(spec, model, tr["K"], tr["dist"], 40)):
        d = detect(rend.render(R, t, rng), det)
        if d is not None:
            dets[i] = d
    assert len(dets) >= 25
    res = calibrate_views(dets, spec, SIZE, model="auto", min_gap=1)
    assert res["model"] == model  # auto picks the right family
    K, Kt = np.array(res["K"]), np.array(tr["K"])
    assert abs(K[0, 0] / Kt[0, 0] - 1) < 0.01 and abs(K[1, 1] / Kt[1, 1] - 1) < 0.01
    assert np.hypot(K[0, 2] - Kt[0, 2], K[1, 2] - Kt[1, 2]) < 4.0
    assert res["rms_px"] < 0.5 and res["n_views"] >= 20
    assert _close_mapping(model, Kt, tr["dist"], model, K, res["dist"], SIZE) < 1.0
    ft = fov_deg(model, Kt, tr["dist"], SIZE)
    assert abs(res["fov_deg"]["h"] - ft["h"]) < 1.0 and abs(res["fov_deg"]["v"] - ft["v"]) < 1.5
    assert res["checks"]["split_half"]["focal_diff_pct"] < 2 and not res["warnings"]
    assert res["head"]["source"] == "prior"


def test_calibration_cli_on_a_take(tmp_path):
    """The user's path: a recorded take (HEVC, as the app writes it) of the board -> the CLI -> the
    calibration file; then the head extrinsic from two fixation takes, written into the same file."""
    pytest.importorskip("cv2")
    import calib_rayban
    from synth_calib import SIZE, TRUTH, Renderer, calibration_poses, fixation_pose, write_take

    spec = calib_rayban.BoardSpec()
    tr = TRUTH["pinhole"]
    rend = Renderer(spec, "pinhole", tr["K"], tr["dist"])
    rng = np.random.default_rng(2)
    frames = [rend.render(R, t, rng) for R, t in calibration_poses(spec, "pinhole", tr["K"], tr["dist"], 36, seed=5)]
    take = write_take(frames, tmp_path / "calib_take")
    out = tmp_path / "rayban_gen2_test.json"
    calib_rayban.main(["intrinsics", str(take), "--name", "test", "--out", str(out), "--min-gap", "1"])
    c = calib_rayban.load_calib(out)
    assert c["image_size"] == list(SIZE) and c["stream"]["quality"] == "HIGH" and c["glasses"] == "test"
    assert c["model"] in ("pinhole", "fisheye") and c["rms_px"] < 0.6
    assert _close_mapping("pinhole", tr["K"], tr["dist"], c["model"], c["K"], c["dist"], SIZE) < 1.5
    assert (tmp_path / "rayban_gen2_test.preview.jpg").exists()
    # camera -> head: the camera 64 mm left / 18 mm above / 15 mm ahead of the eyes, pitched 6 deg
    # down; the wearer looks at the board centre from 0.40 and 0.70 m
    T = np.asarray(calib_rayban.head_measured([-64, -18, 15], pitch_down_deg=6.0)["T_head_cam"])
    ats = []
    for d in (0.40, 0.70):
        fr = [rend.render(*fixation_pose(spec, T, d, jitter=rng.normal(0, 0.002, 3)), rng) for _ in range(8)]
        ats += ["--at", f"{write_take(fr, tmp_path / f'look_{int(d * 100)}')}:{d}"]
    calib_rayban.main(["head", str(out)] + ats)
    h = calib_rayban.load_calib(out)["head"]
    assert h["source"] == "fixation"
    assert np.allclose(h["cam_in_head_mm"], [-64, -18, 15], atol=4.0)
    assert abs(h["cam_pitch_down_deg"] - 6.0) < 0.5 and abs(h["cam_yaw_right_deg"]) < 0.5 and abs(h["cam_roll_deg"]) < 0.5


def test_rayban_take_with_calibration(tmp_path):
    """A calibration file (720x1280) on a smaller same-aspect take: K scaled, frames undistorted to a
    pinhole (a dot lands where the model says), T_head_cam carried into cameras.npz."""
    cv2 = pytest.importorskip("cv2")
    import calib_rayban
    from rayban_to_v2s import convert_rayban

    K0 = np.array([[600.0, 0, 362.0], [0, 600.0, 636.0], [0, 0, 1]])
    D0 = [-0.18, 0.03, 4e-4, -2e-4, 0.0]
    head = calib_rayban.head_measured([-64, -18, 15], pitch_down_deg=5.0)
    cal = {"format": calib_rayban.FORMAT, "glasses": "kj01", "created": "2026-12-02T00:00:00", "model": "pinhole",
           "image_size": [720, 1280], "K": K0.tolist(), "dist": D0, "dist_names": calib_rayban.DIST_NAMES["pinhole"],
           "rms_px": 0.3, "fov_deg": {"h": 65.6, "v": 108.9, "d": 118.3}, "head": head}
    cdir = tmp_path / "calib"
    cdir.mkdir()
    (cdir / "rayban_gen2_kj01.json").write_text(json.dumps(cal))
    (cdir / "rayban_gen2_other.json").write_text(json.dumps({**cal, "glasses": "other"}))
    n, w, h = 12, 72, 128
    frames = np.zeros((n, h, w, 3), np.uint8)
    u0, v0 = 8, 30  # a bright dot near the top-left, where barrel distortion pulls it inwards
    frames[:, v0 - 1:v0 + 2, u0 - 1:u0 + 2] = 255
    raw = write_rayban_take(tmp_path / "rb", frames)

    # two calibrations on file and no glasses named: refuse to guess, flag it
    t0 = convert_rayban(raw, tmp_path / "out0", calib_dir=cdir, frames=False)
    assert t0["intrinsics"]["status"] == "none" and "--glasses" in t0["intrinsics"]["why"]

    take = convert_rayban(raw, tmp_path / "out", calib_dir=cdir, glasses="kj01")
    intr = take["intrinsics"]
    assert intr["status"] == "calibrated" and intr["undistorted"] and intr["model"] == "pinhole"
    assert intr["scaled_from"] == [720, 1280] and "note" in intr and take["qa"]["calibration"].startswith("ok")
    cam = dict(np.load(tmp_path / "out" / "cameras.npz"))
    Ks = calib_rayban.scale_calib(cal, (w, h))["K"]
    assert np.allclose(cam["K_raw"], Ks) and str(cam["dist_model_raw"]) == "pinhole"
    K = cam["K"][0]
    assert cam["K"].shape == (n, 3, 3) and np.allclose(cam["dist"], 0) and str(cam["dist_model"]) == "pinhole"
    assert np.isclose(K[0, 0], Ks[0][0]) and np.allclose(K[:2, 2], [(w - 1) / 2, (h - 1) / 2])
    assert np.allclose(cam["T_head_cam"], head["T_head_cam"])
    # the dot in the undistorted frame is where the calibrated model projects its ray
    r = calib_rayban.pixel_rays("pinhole", Ks, D0, np.array([[u0, v0]], float))[0]
    want = (K @ (r / r[2]))[:2]
    img = cv2.imread(str(sorted((tmp_path / "out" / "frames").glob("*.jpg"))[5]), cv2.IMREAD_GRAYSCALE).astype(float)
    img[img < 60] = 0
    vv, uu = np.mgrid[:h, :w]
    got = np.array([(img * uu).sum(), (img * vv).sum()]) / img.sum()
    assert np.linalg.norm(want - [u0, v0]) > 2.5  # the correction is not trivial here
    assert np.linalg.norm(got - want) < 1.0

    # --no-undistort: raw frames, raw K + distortion in cameras.npz
    take2 = convert_rayban(raw, tmp_path / "out2", calib=str(cdir / "rayban_gen2_kj01.json"), undistort=False)
    cam2 = dict(np.load(tmp_path / "out2" / "cameras.npz"))
    assert not take2["intrinsics"]["undistorted"] and np.allclose(cam2["K"][0], Ks) and np.allclose(cam2["dist"], D0)
