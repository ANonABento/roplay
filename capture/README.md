# Capture: egocentric pick-and-place takes for Vid2Sim

Two recorders feed the Vid2Sim pipeline (`roplay/vid2sim/`, Track B). Design: `docs/vid2sim_architecture.md`
sections 2, 3 and 8, and `docs/research/vid2sim_tools.md` sections 1 and 3.

| | Quest 3 (`quest_recorder/`) | Ray-Ban Meta Gen 2 (`rayban_recorder/`) |
|---|---|---|
| Use it for | the *how*: metric hands, exact contacts, approach path | the *what*, at scale, with workers |
| Records | both PCA RGB cameras (H.264, 1280x1280 @ 30 fps) with per-frame pose and intrinsics, 26-joint OpenXR hands (unextrapolated, capture-timestamped, HIGH frequency hint), head pose, Depth API at 10 Hz, clock offsets | the glasses' HEVC stream (720x1280 @ 30 fps, the best DAT allows), per-frame times, glasses IMU, labels |
| Converter | `scripts/capture/quest_to_v2s.py` | `scripts/capture/rayban_to_v2s.py` |
| Gives the pipeline | frames, camera pose + K per frame, hand joints in the world and camera frames, depth aligned to each frame | frames and times only (no hands, depth, pose or K) |

Both converters write the same take layout (`take.json`, `frames/`, `cameras.npz`, `hands.npz`, `depth.npz`;
see the docstring of `quest_to_v2s.py`). `quest_to_v2s.make_clip(take_dir, masks)` turns a Quest take plus
per-frame item masks (SAM 3) into an `extract.Clip` for `make_draft`, in the take's world frame, like the
HOT3D path. `tests/test_capture.py` runs a synthetic Quest recording, written in the recorder's exact files and
conventions, through the converter and `make_draft` to a SkillPackage draft that passes `check_draft`.

## Before anyone records: consent

- **Written consent from every demonstrator**, before the first take. It covers video of their hands and
  surroundings, hand-geometry data (a biometric identifier under some laws, e.g. Illinois BIPA), use for
  training robot models, retention limit, and no sharing of raw files outside the team. Keep the signed forms
  with the session list. No consent form, no recording.
- Record in a controlled space. Nobody else in view; no screens, documents or faces in frame if avoidable.
  Blur faces / screens before storage if they appear.
- Whether Meta's Developer Data Use Policy allows training on data from our own sideloaded Quest app, and on the
  DAT stream, is an **open legal question** (roadmap open question 5). Get an answer before scaling up beyond
  our own staff.

## Recording protocol (both devices)

1. **Distance:** item on a table **0.4-0.7 m** from the eyes (the Depth API is only good beyond 0.2 m; closer
   than 0.4 m the item leaves the frame during the grasp).
2. **Head steady,** pointed at the item through the approach, grasp and lift. Turn the head slowly if at all.
   Ray-Ban: the camera is in the left temple: keep the item slightly left of where you look.
3. **One pick-and-place per take.** Start with the hand out of view, pick, place, hand back out of view, stop.
   Say or type what the item is before the take (labels, below); one item kind per take.
4. **Don't coach the grasp.** Tell people what to move and where, never how to hold it: we want the human's own
   choice of grasp. Natural pace.
5. Vary across takes: the item's position and orientation, the approach side, left / right hand.
6. Good light, matte table if possible, no other copies of the item within 40 cm (the converter uses the table
   around the item).
7. A bad take (dropped item, hand left view, someone walked in): mark it (Ray-Ban: MARK button; Quest: note it
   in the take label's notes before the next take) and do it again; don't delete on the device.

### RealSense check (first Quest sessions)

To measure how good the Quest's fingertips are during real grasps (no published number exists):

1. Fixed RealSense **D405** (close range) or **D415** next to the table, ~0.5 m from the item, looking at it from
   the side the Quest doesn't see (opposite the wearer if possible).
2. A printed **AprilTag** (tag36h11, >= 10 cm, flat on the table, measured size) in view of both the RealSense
   and the Quest's left camera at the start of the session. It ties the RealSense's frame to the Quest's world:
   tag pose from the RealSense colour image + its intrinsics, and from the Quest's left frame + the take's
   `T_world_cam` and K.
3. Record the RealSense (RGB-D, 30 fps) during the same takes, with its own host clock; start each take with a
   clap or a quick tap on the table in view of both (a sync event).
4. Score: Quest fingertips (`hands.npz` joints26_world 5 / 10 / 15) vs the item surface in the RealSense view on
   hold frames, the same fingertip-to-surface metric as DexYCB. Target: both contacts within 2 cm on >= 80 % of
   standing-item takes (then stop tuning, per build-to-demo).

## Quest 3 recorder

`capture/quest_recorder/` is a fork of **QuestRealityCapture** (https://github.com/t-34400/QuestRealityCapture,
MIT, commit 649c012 of 2026-06-18), vendored here rather than added as a submodule: it is small (8 MB) and our
changes must live in our repo. Upstream files are unchanged except the default recording config (raw camera
frames off, pose at every update, live feedback off) and the Android package / product name
(`com.roplay.questrecorder`). Ours: `Assets/RoPlay/` and `Assets/Plugins/Android/RoPlayH264Encoder.java`.

What the RoPlay part adds to each session folder:

| File | What |
|---|---|
| `hands.csv` | both hands, 26 OpenXR joints (pose, radius, location flags), is_active, OVR confidence; `xr_time_ns` asked and `capture_time_ns` from `XR_META_hand_tracking_unextrapolated_poses`; one row per new capture (the tracker's own rate with the HIGH hint); app space |
| `head_xr.csv` | the head (VIEW space) in the same app space and times |
| `clock_sync.csv` | CLOCK_MONOTONIC / BOOTTIME / REALTIME, XrTime (via `XR_KHR_convert_timespec_time`), OVR seconds, Unity UTC, every 0.5 s |
| `{left,right}_camera.mp4` | H.264, 1280x1280 @ 30 fps, hardware encoder, no B-frames, top row first |
| `{left,right}_camera_frames.csv` | per MP4 frame: camera timestamp, pose (`GetCameraPose`), exposure / ISO (v209+) |
| `{left,right}_camera_intrinsics.json` | reported intrinsics + 9 viewport rays (the converter fits K from them) |
| `roplay_session.json` | take labels, which OpenXR extensions came up, config, summary |

Upstream still writes `hmd_poses.csv`, controller poses, `left_depth/` + `right_depth/` with descriptors (10 Hz)
and `session_info.json`. The converter puts everything on XrTime and into one world frame (it fits the app space
onto Unity's world with the two head logs, and reports the residual in `take.json` qa).

### Build

Needs: **Unity 6000.4.5f1** (upstream's version; Unity Hub, with Android Build Support + OpenJDK + Android
SDK/NDK), **Meta XR SDK v203** (`com.meta.xr.mrutilitykit` 203.0.0 and `com.meta.xr.sdk.interaction.ovr`
203.0.0, already in `Packages/manifest.json`), Unity OpenXR 1.16.1 + Meta OpenXR 2.5.0 (also in the manifest),
a **Quest 3** (not 3S: no depth projector) on **Horizon OS v209+** (per-frame exposure metadata; v74+ is the
floor for camera access), developer mode on (Meta Horizon app > device > Developer mode), `adb` (Android
platform-tools: `brew install android-platform-tools`).

1. Unity Hub > Add > `capture/quest_recorder`. First open resolves the packages (a few minutes).
2. Project Settings > XR Plug-in Management > OpenXR > **Android** tab > OpenXR Feature Groups: check that
   **RoPlay Hand Joint Logger** is ticked (an editor script ticks it on load; menu RoPlay > Enable hand joint
   logger does the same), alongside the Meta XR features upstream already enables. Run Project Validation
   (Meta XR > Tools) and accept its fixes.
3. File > Build Profiles > Android > Switch Platform; scene `Assets/RealityLog/Scenes/RealityLogScene.unity`;
   Build -> `RoPlayQuestRecorder.apk`.
4. `scripts/capture/quest_adb.sh install RoPlayQuestRecorder.apk` (also grants camera, hand-tracking and scene
   permissions; otherwise accept the prompts in the headset).
5. In the headset: Settings > Movement tracking > **Hand tracking on** (and auto-switch between hands and
   controllers on).

### Record

```bash
scripts/capture/quest_adb.sh label "soup can" "pick and place" kj   # before each take
# in the headset: start the app; left-controller menu button (or the hand menu gesture) starts / stops a
# session (upstream's toggle): one session = one take. Put the controllers down after starting.
scripts/capture/quest_adb.sh pull data/quest_raw      # sessions -> data/quest_raw/YYYYMMDD_hhmmss/
scripts/capture/quest_adb.sh convert data/quest_raw data/takes
scripts/capture/quest_adb.sh log                      # RoPlay / encoder log lines while recording
```

Files land in `/sdcard/Android/data/com.roplay.questrecorder/files/<session>/`. Settings override: push a
`roplay_capture.json` (same keys as `Assets/RoPlay/Resources/roplay_capture.default.json`) with
`quest_adb.sh config`; the upstream `recording_config.json` override still works for depth / pose.

**First-session checklist** (things only a headset can tell): `roplay_session.json` openxr block all true and
`last_error` empty; `hands.csv` rate (`take.json` qa `hand1_rate_hz`, expect 60-90 Hz) and
`unextrapolated = 1`; the MP4 is upright and colours look right (if upside down: set `flipVertical: false`, and
convert existing takes with `--vflip`; if washed out / too dark: the sRGB handling, see below); qa
`align_res_mm_p95` < 5 mm and `cam_head_dist_mm_std` < 2 mm; `frame_latency_ms_median` 20-60 ms; depth
lands on the item (overlay `depth.npz` on a frame).

## Ray-Ban Meta recorder

`capture/rayban_recorder/` is an Android app (Kotlin, Compose) on Meta's **Wearables Device Access Toolkit
(DAT) 1.1.0** (https://github.com/meta/meta-wearables-dat-android, Maven Central `com.meta.wearable`). Android
rather than iOS: it builds from the command line, installs over adb like the Quest, and cheap Android phones
can go to workers. It streams the glasses camera with `compressVideo = true` and writes the HEVC bytes as
received (no re-encode), `VideoQuality.HIGH` (720x1280) at 30 fps: the best the DAT stream allows (the glasses'
12 MP / 3K video is only in on-glasses recordings, which come without per-frame times).

Per take, in `/sdcard/Android/data/com.roplay.raybanrecorder/files/takes/<yyyyMMdd_HHmmss_item>/`: `video.hevc`,
`frames.csv` (pts, phone arrival time), `events.csv`, `take.json` (item, task, operator, notes, stream settings,
phone), `motion.csv` (glasses IMU, 60 Hz, if enabled), `phone_imu.csv` (off by default; only useful if the phone
is worn).

### Build

Needs JDK 17, Android SDK (compileSdk 36; Android Studio or `brew install --cask android-commandlinetools`),
Gradle 8.14 (`brew install gradle`), an Android 12+ phone (minSdk 31) with the **Meta AI app**, Developer Mode
on in the Meta AI app (Settings > App info > tap the version 5 times; check Meta's current instructions), Ray-Ban
Meta (Gen 2) glasses paired to the Meta AI app.

```bash
cd capture/rayban_recorder
gradle wrapper --gradle-version 8.14.1     # once: creates ./gradlew (not committed)
./gradlew assembleDebug                    # app/build/outputs/apk/debug/app-debug.apk
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

Developer Mode needs no DAT credentials (placeholders are 0). For a non-developer build, register the app in the
Wearables Developer Center and put `mwdat_application_id=...` and `mwdat_client_token=...` in
`capture/rayban_recorder/local.properties`. The glasses IMU needs Motion enabled for the app there
(experimental).

**Without glasses** (MockDeviceKit): make an HEVC feed and push it, then tick "simulated glasses" in the app, or
run the instrumentation test:

```bash
ffmpeg -i any.mp4 -t 10 -c:v libx265 -tag:v hvc1 -an -vf scale=720:1280 mock_feed.mp4
adb push mock_feed.mp4 /sdcard/Android/data/com.roplay.raybanrecorder/files/mock_feed.mp4
./gradlew connectedDebugAndroidTest       # MockTakeTest: a 3 s take from simulated glasses
```

### Record

In the app: Register (opens Meta AI), Camera + connect (grants the glasses camera, starts the stream), type the
item and task, START TAKE, do one pick-and-place, STOP. Then:

```bash
adb pull /sdcard/Android/data/com.roplay.raybanrecorder/files/takes data/rayban_raw
for t in data/rayban_raw/takes/*/; do .venv/bin/python scripts/capture/rayban_to_v2s.py "$t" --out "data/takes/rb_$(basename "$t")"; done
```

## RLWRLD RRC (checked, 2026-12-02)

RRC (`~/rlwrld-ro/rrc` and `~/Workspace/rd-rrc-release-1.5` on the 5090) already reads Quest head, wrist (grip)
and 25-joint WebXR hand poses in a browser page (`ros2/hmd/static/main.js`, `local-floor` space) and publishes
them as ROS2 `/hmd/poses` TF, stamped on the host when they arrive, for teleoperation (`HmdLeader`); its
LeRobot data saver records robot episodes (robot state, actions, ROS camera topics). It doesn't record the
Quest's passthrough cameras or Depth API, nor the tracker's capture times, so it can't record an egocentric
human take. We don't duplicate it: the hand joints use the same OpenXR joint set (WebXR's 25 = OpenXR's 26
without the palm). Worth reusing later: its `configs/hand/geort/quest_wuji` retargeting models (Quest hand ->
Wuji hand) if Vid2Sim ever targets a dexterous hand, and `HmdLeader` replay to drive a teleop twin from
`hands.csv`.

## Unverified (no Unity, Quest, phone or glasses on the build Mac)

Written against the current docs and headers, but neither recorder has been compiled or run:

- Quest: the OpenXR feature's direct calls (structs and enum values are from Khronos `openxr.h`), and that the
  Meta runtime allows our hand trackers alongside OVRPlugin's own; that `XR_KHR_convert_timespec_time` is on
  (fallback: OVR seconds, assumed to be XrTime); IL2CPP delegate marshaling; asmdef assembly names
  (`Oculus.VR`, `Unity.XR.OpenXR`, `Unity.XR.OpenXR.Editor`), and that the `OpenXRFeature` attribute compiles
  from the runtime assembly.
- Quest: MRUK `PassthroughCameraAccess` names used (`RequestedResolution`, `MaxFramerate`, `GetFrameMetadata`,
  `ViewportPointToRay`, `Intrinsics.LensOffset`) and that they can be set before re-enabling; whether
  `GetCameraPose()` matches the frame's own timestamp (Meta doesn't say; qa `cam_head_dist_mm_std` checks
  rigidity, not timing); the texture's row order and sRGB-ness on Vulkan (`flipVertical`, `_EncodeSrgb`);
  `AndroidJNI.NewDirectByteBuffer(NativeArray)`; whether two 1280x1280 H.264 encodes at 30 fps keep up (frame
  drops are counted in the summary).
- Quest depth: the converter follows mq3drecon (t-34400's companion) for the NDC -> metres conversion and pose
  convention, but puts the principal point at `w * tan(left) / (tan(left) + tan(right))` where mq3drecon uses
  `tan(right)`; they differ for the asymmetric eye frustum. Check on the first session. The reported
  intrinsics' pixel origin (used only if the viewport rays are missing).
- Ray-Ban: the DAT calls follow Meta's sample and skills for 1.1.0 (session, `addCamera`, `VideoFrame`,
  MockDeviceKit); the Motion API names in `GlassesMotion.kt` are not checked (delete it if it won't compile);
  the stream's clock for `presentationTimeUs` (we place it on the phone clock by the least-delayed frame); that
  the stream has no B-frames.
