# Vid2Sim tools: Quest capture and the 2026 hand / object / contact stack (research, 2026-12-02)

Question: we will record our own egocentric pick-and-place videos with a Meta Quest headset and turn them into
skill drafts (`docs/research/vid2sim.md`). What can the Quest record, which tools should replace MediaPipe (the
~4 cm fingertip error on DexYCB), and what do we try first?

This builds on Person A's survey `~/Workspace/Dae/docs/perception-models.md` on the 5090 (2026-11-11, "the survey"
below), which already covers ViPE, SAM 3, SAM 3D Objects / Body, TRELLIS.2, FoundationPose, WiLoR, HaMeR, CHOIR,
VideoManip, Point Bridge and EgoGrasp. Those entries aren't repeated here. This doc adds the capture device, the
hand trackers and HOI tools published since then, retargeting to a parallel gripper, and the ego-video-to-robot
pipelines.

Licence marks follow the survey: ✅ Apache/MIT or explicitly commercial, ⚠️ custom licence that allows commercial
use with conditions, ❌ research / non-commercial only, ❓ not found. **(unverified)** means I couldn't confirm the
claim from a primary source. Numbers from papers are the authors' own and were not re-run here.

## Summary

- **Record on a Quest 3, not a 3S.** Both have the Passthrough Camera API: two RGB cameras up to 1280×1280
  (1728×1728 from Horizon OS v209), 60 Hz, with intrinsics, a per-frame world pose and timestamps. Only the Quest 3
  has the depth projector. No store app records RGB, hands, head and depth together. **QuestRealityCapture** (MIT)
  records everything except hands, so the job is to add OpenXR hand joints to it.
- **The Quest's own hand tracking is the biggest win.** It gives 26 joints in the headset's world frame, metric,
  with a capture timestamp (`XR_META_hand_tracking_unextrapolated_poses`). It comes from the stereo / IR cameras, so
  it doesn't have the monocular depth problem that sinks MediaPipe here. Evidence: HumanEgo's ablation on the same
  task and policy gives 95% success with Aria's stereo tracker, 45% with WiLoR, 32.5% with HaMeR and **0% with
  MediaPipe**. Monocular methods are off by 5–11 cm in depth. Expected accuracy is about 1–2.5 cm per fingertip
  during grasps. That is not yet our 1–2 cm on both contacts, so the contact step still has to snap the fingertips
  onto the item's mesh.
- **Try first:** (1) Quest hand joints + head pose, in place of MediaPipe + depth lift; (2) SAM 3D Objects mesh +
  FoundationPose on the Quest's stereo frames for the item; (3) an in-house contact snap in the style of CHOIR,
  with SAM 3D Body's hand decoder as the image-based fallback. Use FAH (research weights) only as a yardstick.
- **New since the survey:** FAH (2611.07711, SAM 3D Body's hand branch fine-tuned): 4.3 mm PA-MPJPE and **8.9 mm
  root error** on HOT3D, with contact F1 0.80, but its weights are ❌. Further new trackers that place hands in
  world space: V-JEPA Hand, DewHand, MINT and EgoHand (2026). Open-CHOIR now has MIT code. **EgoSteer**
  (arXiv 2607.09701, PKU) exists and has open code, but it targets dexterous hands. HumanEgo (2605.24934) is the
  closest published match to our case: glasses-native hand tracking → 5 keypoints → parallel gripper.

## 1. Quest capture

### 1.1 What a Quest 3 / 3S exposes today

| Stream | Quest 3 / 3S | Source |
|---|---|---|
| RGB (Passthrough Camera API, "PCA") | Both front RGB cameras (`position` 0 = left, 1 = right). 1280×960, 1280×1280 (HzOS v83+), **1728×1728 (Quest 3/3S, HzOS v209+)**; YUV420 internally; **60 Hz** data rate; 20–40 ms capture latency; ~1–2% GPU and ~45 MB per camera. Needs HzOS v74+ and Quest 3 or 3S | [PCA overview](https://developers.meta.com/horizon/documentation/unity/unity-pca-overview/) |
| Intrinsics | `PassthroughCameraAccess.Intrinsics`: focal length, principal point, sensor resolution, lens offset. Static once the component is enabled | [PCA Unity docs](https://developers.meta.com/horizon/documentation/unity/unity-pca-documentation) |
| Extrinsics / camera pose | `GetCameraPose()` = "the world pose of the passthrough camera at the current timestamp". There is no separate extrinsics field in Unity. The Android Camera2 path gives the raw lens pose. **Whether the pose matches the image's own timestamp exactly isn't documented: check it** | same; [QuestRealityCapture](https://github.com/t-34400/QuestRealityCapture) logs both |
| Per-frame metadata (v209+) | `GetFrameMetadata(timestamp)`: exposure time, ISO, lens focal length, focus distance | PCA Unity docs |
| Hand tracking | OpenXR `XR_EXT_hand_tracking`: **26 joints per hand** (pose + radius), located in any `XrSpace` (use the LOCAL/STAGE space = the headset's world frame). `XR_META_hand_tracking_unextrapolated_poses` returns the un-predicted pose plus its **`captureTime` (XrTime, ns)**, which is what a logger needs. `XR_META_hand_tracking_frequency_hint` = HIGH asks for a higher rate (Hz not published) | [Khronos](https://registry.khronos.org/OpenXR/specs/1.1/man/html/XR_EXT_hand_tracking.html), [unextrapolated](https://developers.meta.com/horizon/documentation/native/android/native-openxr-hand-tracking-unextrapolated-poses/), [frequency hint](https://developers.meta.com/horizon/documentation/native/android/native-openxr-hand-tracking-frequency-hint/) |
| Head 6-DoF | the OpenXR view / head space in the same world frame, at display rate (72–120 Hz) | standard OpenXR |
| Depth API | "per-eye, per-frame environment depth" estimated by the headset (stereo cameras, plus the IR projector on Quest 3). Effective from **~0.2 m**; Meta suggests using it out to ~4 m; low resolution. Hands can be removed from it (`RemoveHands`). It arrives asynchronously as a GPU texture. Exact resolution and rate aren't documented (often quoted as ~320×320 per eye **(unverified)**). **Quest 3S has no depth projector**, so its depth quality is likely lower | [Depth API](https://developers.meta.com/horizon/documentation/unity/unity-depthapi-overview/), [UploadVR 3S specs](https://www.uploadvr.com/quest-3s-specs/), [Unity-DepthAPI](https://github.com/oculus-samples/Unity-DepthAPI) |

**Hand-tracking accuracy** (none of these is a Quest 3 study with people holding objects):
- Quest 3 against a robot arm with mocap ground truth: 1.73 cm mean error in the best conditions (Quest Pro 1.22 cm).
  The fingertip is worse than the knuckle, and latency is ~38 ms
  ([Godden et al.](https://ericg5.github.io/ResearchPortfolio/papers/characterization)).
- Quest 2 with people, against optical mocap: 1.1 cm mean fingertip error, 9.6° joint angle error, 45 ms delay
  ([Abdlkarim et al. 2023](https://link.springer.com/article/10.3758/s13428-022-02051-8)).
- Under hand-object occlusion: on HOT3D, **UmeTrack** (the published lineage of Quest hand tracking) scores
  24.2 mm MKPE when trained without hand-object data, and 10.9 mm with two views once HOT3D-Quest3 is added to
  training ([HOT3D, Table 2](https://arxiv.org/html/2411.19167v2)). The production tracker's training data is
  unknown.
- Aria Gen 2, the nearest device-native comparison: on Meta's own HOI set, on-device tracking scores 45.0 mm MKPE
  and the cloud MPS tracker 19.7 mm
  ([Aria benchmark](https://facebookresearch.github.io/projectaria_tools/gen2/technical-specs/mps/benchmarks/performance)).

So expect **~1–2.5 cm per fingertip during grasps**, worst for the thumb behind the item. That is better than
MediaPipe's 4 cm, but not the 1–2 cm on both contacts that we want.

### 1.2 Recorders

| Recorder | What it saves | Hands? | Licence | Use |
|---|---|---|---|---|
| **[QuestRealityCapture](https://github.com/t-34400/QuestRealityCapture)** (t-34400) | HMD + controller poses (30 Hz default), **both** PCA cameras (MRUK RGBA 1280×1280 or Camera2 YUV, 10 Hz default, raw), intrinsics, per-frame camera poses, depth maps + descriptors (10 Hz), Unix + OVR timestamps, ns stereo timestamps. Companion [metaquest-3d-reconstrucion](https://github.com/t-34400/metaquest-3d-reconstrucion) decodes it to Open3D / COLMAP. Unity 6000.4.5f1, HzOS v74+ | **no** | ✅ MIT (plus Meta OpenXR SDK terms) | **base to fork**: add a hand-joint CSV |
| [OpenQuestCapture](https://github.com/sarthaktiwary12/OpenQuestCapture-1) | one compressed PCA video, pose + IMU logs, camera JSON | no | ❓ | lighter alternative |
| **EgoKit-Quest** ([arXiv 2605.16797](https://arxiv.org/abs/2605.16797), [page](https://www.chuange.org/papers/EgoKit.html), [github.com/luffy-yu/EgoKit](https://github.com/luffy-yu/EgoKit)) | ego RGB (H.264) + optional wrist cameras, head pose, **26-joint OpenXR hands**, "aligned to the video" (method not described) | yes | ❓ (download links were placeholders on 2026-12-02) | closest to the full set; watch it |
| [Hand Tracking Streamer](https://www.roboticstomorrow.com/article/2026/02/hand-tracking-streamer-a-practical-bridge-from-quest-hand-tracking-to-robotics-teleoperation-and-data-collection/26166), [XRoboToolkit](https://xr-robotics.github.io/static/pdfs/XRoboToolkit.pdf), [quest_streamer](https://github.com/LV-Robotics-Lab/quest_streamer) | hand joints (+ head) streamed to a PC for teleoperation | yes | various | teleop, not recording |
| [MetaQuestDataCollector](https://github.com/HarunSMetin/MetaQuestDataCollector) | WebXR head + 25-joint hands, no video | yes | ❓ | no |

**The minimal app we'd need** is QuestRealityCapture plus about 1–2 days of Unity / OpenXR work:
- Enable `XR_EXT_hand_tracking` + `XR_META_hand_tracking_unextrapolated_poses` + frequency hint HIGH. Each frame,
  log both hands' 26 joints in the same space as the HMD pose, with `captureTime` and the confidence / is-active
  flags.
- Save PCA with the hardware H.264 encoder at 30 fps and 1280×1280 (raw RGBA at 6.5 MB per frame is too much for
  more than 10 fps).
- Record the mapping between XrTime and the camera timestamp once per session.
- Optionally use a controller button for start/stop and segment labels.

Sideloading in developer mode is enough; no store review is needed.

### 1.3 Compared with Project Aria Gen 2 and an iPhone with LiDAR

| | Quest 3 | Aria Gen 2 | iPhone Pro (LiDAR) |
|---|---|---|---|
| RGB | 2× RGB, ≤1280–1728², 60 Hz (PCA) | 1× RGB (Sony IMX681), 12 MP, 4032×3024 @ 24 fps full-res; recording profiles 2016×1512–2560×1920 @ 10–30 Hz; rolling shutter | 1920×1440 (ARKit) or 4K video |
| Stereo / CV | front RGB pair; mono tracking cameras not exposed | 4 global-shutter 512×512 CV cameras (stereo pair in front), 120 dB HDR | none |
| Depth | Depth API (low-res, ≥0.2 m) | none on device; stereo depth reconstructed off-device | LiDAR `sceneDepth` 256×192 @ 60 Hz with confidence ([Apple](https://developer.apple.com/documentation/arkit/arframe/scenedepth)) |
| Hands (3-D) | 26 joints, world frame, live on device | 21 landmarks + wrist 6-DoF at 30 Hz on device; MPS cloud re-run **19.7 mm** vs on-device 45 mm MKPE on HOI | none in 3-D (Vision gives 2-D 21 points). Vision Pro has 3-D hands but needs an enterprise licence for camera access |
| Head / camera pose | yes (VIO), world frame | yes (VIO + MPS SLAM), SubGHz sync <10 µs between devices | ARKit VIO |
| Form factor | 515 g headset, passthrough view | ~75 g glasses, 6–8 h | handheld, so not egocentric unless head-mounted |
| Access | consumer, ~$500 | application only; broad rollout targeted Q2 2026 (**shipment status unverified**); research programme terms | consumer |
| Sources | above | [hardware](https://facebookresearch.github.io/projectaria_tools/gen2/technical-specs/device/hardware), [MPS hands](https://facebookresearch.github.io/projectaria_tools/gen2/technical-specs/mps/data_formats/hand_tracking/hand_tracking_outputs), [apply](https://www.meta.com/blog/aria-gen-2-updates/) | |

Aria is what most ego → robot papers use (EgoMimic, EgoZero, EgoBridge, HumanEgo) because its offline MPS hand
tracker is good and the glasses don't change how people move. The Quest is available now and has better depth.
Its hand tracker has no offline "MPS" re-run, so we get the on-device quality only. An iPhone gives the best depth
close up but has no 3-D hands and isn't egocentric.

**HOT3D** ([arXiv 2411.19167](https://arxiv.org/html/2411.19167v2), CVPR 2025) is the benchmark to use:
- Aria: RGB 1408² + 2 mono 640×480 @ 30 fps.
- Quest 3: **2 monochrome 1280×1024 @ 30 fps**. These are the tracking cameras, not the PCA RGB, so HOT3D-Quest
  frames don't look like what our app records.
- OptiTrack ground truth (19 markers per hand), 33 objects, 19 people, 833 min.
- Licence: a HOT3D licence agreement (check whether commercial use is allowed); the toolkit is Apache-2.0
  ([repo](https://github.com/facebookresearch/hot3d)).
- HOT3D doesn't include the Quest's own runtime hand tracking **(unverified: not mentioned)**, so it can't score
  that tracker directly.

### 1.4 Privacy and permissions

- **App permissions:** PCA needs `horizonos.permission.HEADSET_CAMERA` (passthrough cameras only) or
  `android.permission.CAMERA` (also the avatar cameras), and Passthrough must be on. Hand tracking must be enabled
  in the headset's settings ([PCA overview](https://developers.meta.com/horizon/documentation/unity/unity-pca-overview/)).
- **Meta Developer Data Use Policy** (updated 2026-07-02,
  [link](https://developers.meta.com/horizon/policy/data-use/)):
  - Camera images, headset position and "data calculated about a user's hands and body" are all *Device User
    Data*.
  - §3.1 allows its use only to run and maintain the app, for aggregated analytics, and for legal compliance.
    Combining it with other data is restricted (§4.7), and so is identifying people from body images (§4.6).
  - The policy doesn't mention ML training. Whether recording our own staff with an internal sideloaded app and
    training on the result is allowed is **a question for legal** (roadmap open question 5) before any scale-up.
- **Bystanders and staff:** the RGB cameras see everything in front of the wearer. Record in a controlled space,
  get written consent from demonstrators, and blur faces / screens before storage.
- **Biometric law:** hand geometry is a biometric identifier under some laws (e.g. Illinois BIPA)
  **(unverified for our jurisdiction)**. Treat hand-joint logs as personal data: consent, retention limit, no
  sharing of raw files.

## 2. Tools, as of 2026-12

### 2.1 3-D hands from egocentric video

| Tool | What's new | Benchmarks (authors') | Licence | Weights |
|---|---|---|---|---|
| **Quest / Aria device tracking** | stereo + IMU, metric, world frame, live | Aria Gen 2 HOI set: on-device 45 mm, MPS 19.7 mm MKPE; UmeTrack on HOT3D 10.9–24.2 mm | device terms (above) | n/a |
| **FAH** ([2611.07711](https://arxiv.org/abs/2611.07711), [code](https://github.com/noahcao/FAH)) | SAM 3D Body's hand branch fine-tuned + distilled; 2-D/3-D consistent joints, MANO or **MHR-Hand** fit, part + **contact** heads, world mode via MoGe-2; ViT-S 125 fps, ViT-L 65 fps (4070 Ti S) | HOT3D PA-MPJPE / **root** (mm): HaMeR 9.46 / 41.6, WiLoR 6.72 / 43.9, SAM 3D Body 8.30 / 40.0, **FAH-L 4.31 / 8.89** (video 4.16 / 8.55). Contact F1 HOT3D 0.80, DexYCB 0.76 (HACO 0.58 / 0.66). Trained on DexYCB and HO3D, so its DexYCB numbers flatter it | code ✅ Apache-2.0; **weights ❌ research / non-commercial** (+ SAM licence for the MHR assets) | `hf download noahcao/FAH` |
| **SAM 3D Body** (CVPR 2026; survey) | whole body + hand decoder, MHR rig | FreiHAND PA-MPJPE 5.50 mm ([Fast SAM 3D Body](https://arxiv.org/pdf/2603.15603)); HOT3D 8.30 / 40.0 mm (from FAH) | ⚠️ SAM License; **MHR rig ✅ Apache-2.0** ([MHR](https://github.com/facebookresearch/MHR), confirmed) | HF, gated |
| **HaWoR** (CVPR 2025) | hands in world space from egocentric video (DROID-SLAM + Metric3D); EgoSteer's EgoSmith uses its ViT | HOT3D W-MPJPE 63.1, WA-MPJPE 27.6 mm ([V-JEPA Hand table](https://arxiv.org/pdf/2610.26780)) | ❌ CC-BY-NC-ND models + MANO ([repo](https://github.com/ThunderVVV/HaWoR)) | yes |
| **WiLoR** / **HaMeR** | per-frame MANO regressors (survey) | above; HumanEgo: Procrustes 1.4 cm each, WiLoR detects 86.9% of frames | ❌ WiLoR CC-BY-NC-ND; HaMeR code MIT but MANO ❌ | yes |
| **V-JEPA Hand** ([2610.26780](https://arxiv.org/abs/2610.26780)) | one forward pass per clip: hands + camera; V-JEPA 2.1 encoder; 93 fps (A6000) | "lowest coverage-aware MPJPE" on ARCTIC, HOT3D, EgoStandard (numbers in the paper) | ❓ | **not found** |
| **DewHand** ([2610.29936](https://arxiv.org/abs/2610.29936)) | metric world-space hands with VGGT-Ω features, flow matching | WA-MPJPE HOT3D 28.4 mm, ARCTIC 36.2 mm | ❓ | not released |
| MINT ([2609.04958](https://arxiv.org/pdf/2609.04958)), EgoHand ([2610.30293](https://arxiv.org/pdf/2610.30293)), JoHan, ViDiHand ([2610.10512](https://arxiv.org/pdf/2610.10512)) | world-space hand + camera, 2026 | JoHan reports HOT3D PA-MPJPE 4.75 mm. EgoHand leaves WiLoR / HaWoR out of HOT3D / ARCTIC because they were trained on them | ❓ | not checked |
| **MediaPipe** (current) | 21 points, root-relative 3-D | our DexYCB run: 4.0 cm fingertip median; HumanEgo: 2.2 cm Procrustes, 66.5% detection, **0% robot success** (depth lift flattens the hand to ~7 cm vs 16 cm) | ✅ Apache-2.0 | yes |

How to read these numbers: PA-MPJPE (after Procrustes alignment) measures hand shape only. Our 1–2 cm target is an
**absolute fingertip position in the camera or world frame**, which is the "root" column plus the shape. Only FAH
reports a root error under 1 cm, and its weights are ❌. World-space errors (W-/WA-MPJPE) are 3–6 cm for every
monocular method. That gap is why stereo or device tracking wins.

### 2.2 Joint hand-object 4-D reconstruction

| Tool | Notes | Licence / code |
|---|---|---|
| **Open-CHOIR** ([2605.20992](https://arxiv.org/abs/2605.20992)) | monocular video → coarse 4-D from open-world priors → ray-depth correction → contact-constrained joint optimisation. The survey's CHOIR; code is now out | ✅ CHOIR code **MIT** ([repo](https://github.com/hxwork/CHOIR)), but it depends on MANO, WiLoR, HaMeR, Dyn-HaMR (❌), SAM 3D Objects (⚠️), CoTracker3 and ViPE. Tested on A800 / 4090D, so a 24 GB card is plausible. Treat it as a reference implementation of the optimiser and swap in ⚠️/✅ parts |
| **Hand2Robot** ([2610.15769](https://arxiv.org/abs/2610.15769)) | object-centric 4-D hand reconstruction for robot post-training: object geometry, confidence-gated pose track, staged 2-D alignment + object-local contact refinement, retargeting. Claims gains on DexYCB, HO3D-v3 (no numbers on the abstract page) | ❓, no code found |
| **HOForce** ([2611.23871](https://arxiv.org/pdf/2611.23871)) | hand-object motion **and force** from single-view RGB-D video | not checked |
| 4D-HOF ([2610.08782](https://arxiv.org/pdf/2610.08782)), Grasp in Gaussians ([2604.12929](https://arxiv.org/pdf/2604.12929)), ArtHOI (CVPR 2026, articulated), EgoHSI3R ([2610.40832](https://arxiv.org/pdf/2610.40832)), HARI4D ([2611.32932](https://arxiv.org/abs/2611.32932)) | feed-forward or Gaussian HOI reconstruction, 2026 | not checked |

### 2.3 Object mesh + 6-DoF pose from video

The survey's stack (SAM 3D Objects mesh → scale → FoundationPose) still holds, and I found no clear 2026 successor
with commercial weights. Reference numbers:

- **FoundationPose** ([2312.08344](https://arxiv.org/html/2312.08344)), RTX 3090:
  - YCB-Video model-free (16 reference images): ADD-S / ADD AUC 97.4 / 91.5.
  - Tracking: 97.9 / 96.0 model-based, 97.5 / 93.7 model-free.
  - YCBInEOAT tracking: 96.4 / 93.1.
  - Speed: ~1.3 s to register, ~32 Hz tracking.
- **Any6D** ([2503.18673](https://arxiv.org/html/2503.18673), CVPR 2025): one RGB-D anchor image → InstantMesh
  mesh → FoundationPose. HO3D ADD-S 98.7 but **ADD 40.4**: a generated mesh gets the surface roughly right but
  not the exact pose. This matches the survey's spoon / cup finding that mesh quality caps the fit. Code licence ❓.
- **Point2Pose** ([2604.10415](https://arxiv.org/html/2604.10415)): multi-object, model-free tracking from RGB-D
  with recovery after occlusion. Paper is CC-BY-NC-ND; code ❓.
- [2607.23468](https://arxiv.org/pdf/2607.23468): a tracker with built-in recovery for fast motion and full
  occlusion. Not checked.
- **BOP 2025** awards were posted on 2025-11-16 ([bop.felk.cvut.cz](https://bop.felk.cvut.cz/)). I couldn't read
  the winners **(unverified)**. The 2024 report ([2504.02812](https://arxiv.org/abs/2504.02812)) found that 2-D
  detection is the main bottleneck for unseen objects, and SAM 3 covers that for us.
- **SAM 3D Objects:** no new version from Meta in 2026 that I could confirm. Still ⚠️ SAM License.

### 2.4 Contact

- **FAH contact head:** per-vertex contact from the image alone. F1 0.80 on HOT3D and 0.76 on DexYCB at 10 mm.
  Weights ❌.
- **HACO** ([2505.11152](https://arxiv.org/html/2505.11152v2), NeurIPS 2025): dense hand contact trained on 14
  datasets; code public, licence ❓ (MANO-based, so likely ❌). **VACO** ([2611.17755](https://arxiv.org/pdf/2611.17755)):
  single-image follow-up. Not checked.
- **For a parallel gripper we need two contact points, not a dense map.** The cheapest reliable source is
  geometric: the fingertips (thumb + index or middle) from the hand track, snapped to the posed item mesh, kept
  only while the item moves with the hand. That is what our draft maker already does (`extract.py`, steps 3–4).
  Use CHOIR as the template for the joint optimiser when the track is noisy.

### 2.5 Retargeting a human hand to a parallel gripper

There is no standard library: [dex-retargeting](https://github.com/dexsuite/dex-retargeting) is for multi-finger
hands. The published recipes are geometric, and they match ours:
- **EgoZero** ([2505.20290](https://arxiv.org/html/2505.20290), Aria, Franka gripper):
  - action = thumb-tip + index-tip points + closure, with closure from a threshold on the thumb-index distance;
  - palm frame from ThumbCMC / IndexMCP / MiddleMCP;
  - Aria MPS for the 6-DoF hand pose, with HaMeR only for local finger shape;
  - labels have "1–2 cm error";
  - object points triangulated with Aria SLAM, because monocular depth was off by more than 5 cm.
  - Result: 70% zero-shot over 7 tasks.
- **HumanEgo** ([2605.24934](https://arxiv.org/html/2605.24934), Aria Gen 1, WidowX / Franka / UR10 parallel
  grippers):
  - 5 keypoints per hand (wrist, thumb MCP + tip, index MCP + tip);
  - jaw centre = midpoint of the tips, aperture = tip distance;
  - **orientation from the MCP joints, because the tip-to-tip axis degenerates at the moment of grasp**;
  - MPS keypoints below 0.8 confidence dropped, gaps ≤ 10 frames filled, Savitzky–Golay smoothing.
  - Result: 92.5% over 4 tasks from 30 min of human video, no robot data.
- **R+X** ([2407.12957](https://arxiv.org/pdf/2407.12957)) aligns the gripper fingertips to the thumb and index
  tips. **HOGraspFlow** ([2509.16871](https://arxiv.org/pdf/2509.16871)) argues the pinch proxy throws away grasp
  type and force closure, and generates grasps conditioned on taxonomy instead.
- **GraspGen** ([NVlabs](https://github.com/NVlabs/GraspGen)) is useful in V3 to propose gripper poses near the
  video's contacts. It supports Franka, Robotiq 2F-140 and suction; another gripper means retraining. Licence:
  NVIDIA, commercial "by request". Not the AgiBot gripper out of the box.

### 2.6 Egocentric video → robot pipelines

| Pipeline | Device | Robot | Result | Code |
|---|---|---|---|---|
| **EgoMimic** ([2410.24221](https://arxiv.org/abs/2410.24221)) | Aria | low-cost bimanual | co-training human + robot: up to +200% relative | yes |
| **EgoBridge** ([2509.19626](https://arxiv.org/abs/2509.19626), NeurIPS 2025) | egocentric human data (Aria **unverified**) | single-arm + bimanual | optimal-transport alignment of human and robot latents: +44% absolute over co-training baselines | ❓ |
| **EgoZero** ([2505.20290](https://arxiv.org/abs/2505.20290)) | Aria | Franka + gripper | 70% zero-shot, 7 tasks, 20 min per task | [egozero-robot.github.io](https://egozero-robot.github.io) |
| **HumanEgo** ([2605.24934](https://arxiv.org/html/2605.24934)) | Aria Gen 1 | WidowX / Franka / UR10, parallel jaw | 92.5% from 30 min human-only video; teleop ACT 51.2% | [TX-Leo/HumanEgo](https://github.com/TX-Leo/HumanEgo), licence ❓ |
| **EgoSteer** ([2607.09701](https://arxiv.org/abs/2607.09701), PKU; **exists**) | public ego datasets (Ego4D, EPIC, TACO, OakInk-v2, Egocentric-10K…), 9.6K h curated by **EgoSmith** (HaWoR ViT hands, DPVO camera, Any4D depth, Qwen VLM labels; 8.3× faster than HaWoR, W-MPJPE 106.7 → 88.2 mm) | two arms + **6-DoF dexterous hands** | VLA: 75% over 45 tasks; DAgger 22.5 → 62.5% | [egosteer/egosmith](https://github.com/egosteer/egosmith), HF datasets; licence ❓ |
| EgoHumanoid ([2602.10106](https://arxiv.org/pdf/2602.10106), RSS 2026), EgoMI ([2511.00153](https://arxiv.org/html/2511.00153v1)), ARMimic ([2509.22914](https://arxiv.org/html/2509.22914v1)) | VR headset + trackers / XR | humanoid / whole body | EgoHumanoid: +51% over robot-only | not checked |
| VideoManip, Human2Sim2Robot, Video2Sim2Real | see survey | | | |

What they show: **every successful zero-robot-data result uses glasses-native stereo hand tracking (Aria MPS)
and a small set of keypoints**, not a monocular MANO fit. EgoSteer's world-space hands are 9–11 cm off (W-MPJPE),
which is fine for pre-training a VLA on thousands of hours but not for our per-skill keypoints.

## 3. Recommendation

### Capture setup

1. **Quest 3** (not 3S: no depth projector), HzOS v209+ for 1728² frames and per-frame metadata. Fork
   **QuestRealityCapture** (MIT) and add OpenXR hands with `unextrapolated_poses` (captureTime) and the HIGH
   frequency hint. Record:
   - both PCA cameras, H.264, 1280×1280 @ 30 fps;
   - HMD pose and hand joints at their native rate, in one world frame;
   - Depth API at ~10 Hz;
   - intrinsics, per-frame camera poses, the XrTime ↔ camera-clock offset.
2. **Recording practice:** item on a table at 0.4–0.7 m (beyond the Depth API's 0.2 m floor). Keep the head
   steady and pointed at the item through the grasp. Pinch with thumb + index or middle where natural, but don't
   coach the grasp: we want the human's choice. One pick-and-place per take.
3. **Validation rig for the first sessions:** a fixed RealSense (D405 / D415) next to the table, calibrated to the
   Quest's world frame with an AprilTag. It gives a second view to check the Quest's fingertips against, via the
   same fingertip-to-surface metric as DexYCB. Also score on **HOT3D** for the image-based trackers (its Quest
   frames are monochrome, so they don't test the Quest's own tracker).

### What the Quest's own tracking replaces

| Pipeline step today | With the Quest |
|---|---|
| MediaPipe 2-D landmarks + rigid fit to depth at the palm (`extract.py`) | **replaced**: 26 metric joints in the world frame, per frame |
| hand detection / "hand seen fraction" | the tracker's is-active + confidence flags |
| camera motion (ViPE / MapAnything for a moving camera) | **replaced** by head pose + per-frame PCA camera pose |
| grasp moment (fingertips within 2.5 cm of the item) | kept; thumb-index distance and its closing rate give a second cue |
| approach (palm path 0.5 s before the grasp) | wrist 6-DoF in the world, smoother than per-frame fits |
| item masks (SAM 3), shape / mesh, item pose, lift path | **not replaced** |
| contact keypoints (fingertips onto the item surface) | still needed: the Quest's 1–2.5 cm must be snapped to the posed item |
| depth of the item | PCA stereo pair (known baseline) + Depth API, instead of monocular depth |

### The tools to try first (24 GB 5090, commercial preferred)

1. **Quest hand joints in place of MediaPipe.** Cost: the app above. Measure on our own takes, with the RealSense
   check: fingertip-to-surface distance on hold frames and both-contacts ≤ 2 cm. Expect MediaPipe's 4 cm → 1–2.5
   cm. Use HumanEgo's recipe: confidence gate, gap fill, smoothing, and MCP-based jaw orientation.
2. **SAM 3D Objects + FoundationPose on the PCA stereo frames.** Both are already running on the 5090 in the
   survey (SAM 3 → mesh → metric scale from stereo / Depth API → FoundationPose tracking with re-registration).
   Licences ⚠️ SAM and ⚠️ NVIDIA Open Model (NGC weights). Measure mask fit and the item's track against the hand
   during the carry.
3. **Contact snap + joint refinement, in house, after CHOIR.** Using the posed mesh and the Quest fingertips, fit
   a small per-grasp offset of the hand (≤ 2 cm, shared across the hold) that puts the thumb and finger on the
   surface without penetration. This is CHOIR's contact term, with our own components in place of its ❌ ones.
   Where the Quest drops the hand (thumb behind the item), fall back to **SAM 3D Body's** hand decoder (⚠️ SAM)
   on the PCA crop, initialised from the last Quest pose.
   - **Yardstick only:** run **FAH** (❌ weights) and WiLoR / HaWoR (❌) on the same takes to see how far the
     commercial path is from the research best (FAH: 8.9 mm root on HOT3D).

Exit criterion for this stream, per "build to demo over benchmarks": both contacts within 2 cm on ≥ 80% of
standing-item takes, checked against the RealSense view. Then stop tuning perception and go to V3.

### Open / unverified

- The Depth API's resolution, rate and accuracy on Quest 3 vs 3S; whether `GetCameraPose()` matches each frame's
  timestamp exactly.
- The Quest's runtime hand-tracking accuracy during real grasps (no published study). Our RealSense check would be
  the first measurement.
- Licences: EgoKit, HumanEgo, EgoSteer, V-JEPA Hand, HACO, Any6D code, and the HOT3D agreement (commercial use?).
  MANO's commercial licence terms. The BOP 2025 winners.
- Legal: whether Meta's Data Use Policy allows training on Device User Data collected by our own sideloaded app;
  biometric consent for demonstrators.
