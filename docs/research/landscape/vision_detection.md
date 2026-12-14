# Vision and detection landscape (the robot's eyes), 2026-12-05

Scope: demo 1 eyes (find the table, the bin and a named item in 3-D on the Jetson Thor). Research
only: nothing here is wired in. Licences and speeds marked "check" were not confirmed from the
primary source.

## 1. What we have now

- **Pipeline** (`docs/vision_plan.md`, roadmap A2): head RGB-D 640x400 -> `scene.py` (depth -> cloud in
  the floor frame, self-filter, flying-pixel cut, RANSAC support planes, raised regions) ->
  `objects.py` (SAM 3 tracker head prompted by each region's box/points; masks lifted to the cloud;
  box/cylinder fit) -> `tidy.py` (fragments join parents, scenery out) -> `find()` (SAM 3 text head +
  geometry words; relations go to `vlm.py` set-of-marks on Gemma 4 26B-A4B via Edge-LLM) ->
  `obstacles.py` (seen boxes, unseen space) + `sweep.py` (head yaw +-0.6 rad side looks, geometry only).
- **Swappable already:** `segment.Segmenter` protocol (`encode / boxes / text`; engines `MlxSam3`,
  `TorchSam3`, `ProjectionSegmenter`, picked by `ROPLAY_EYES_SEG`) and `vlm.Vlm` (`ask`). Depth has
  no interface (raw sensor depth only). Warm worker: `roplay/runtime/g2/eyes_server.py`.
- **12-05 lessons:** junk/holes at dark edges (filters), 10-17 fragment "objects" per look (tidy.py),
  ~39-57 s per look (53 real looks, `result.json:secs`; the 17:10 look took 46.5 s **with no VLM call**,
  but per-stage times since show most of it is the robot model load per look, not SAM 3: see section 6), GDK capture
  crashes (rc 139, now a child process), one head view, cube centre ~1 cm.
- **Unused sensor:** the head **stereo pair 1920x1536 @ 30 fps is published** (`docs/g2_robot.md`
  "Cameras") but we only read the 640x400 depth. The head depth sensor model is not documented
  publicly (AgiBot lists "1 head RGB-D"; X2 uses an Orbbec Gemini 335, A2 a RealSense D415:
  [G2 spec](https://cdn.robotshop.com/media/A/Agb/RB-Agb-09/pdf/AgiBot-G2-Specification.pdf),
  [X2 sensors](https://x2-aimdk.agibot.com/en/dev/about_agibot_X2/sensor_fov.html)). Check on the robot (USB/serial ids).

## 2. Candidates

| Name | What it does | Licence | Maturity | Speed / Thor fit | Link |
|---|---|---|---|---|---|
| **SAM 3** (current) | text/box/point -> all instances + masks; LVIS zero-shot mask AP 48.8 | SAM License (commercial OK, use restrictions, HF gated) | Nov 2025, strong | 848 M; ~100-140 ms/img on a desktop GPU after TRT; TRT 10.x mask bugs reported | [paper](https://arxiv.org/abs/2511.16719), [licence](https://huggingface.co/facebook/sam3/blob/main/LICENSE), [embedl TRT](https://huggingface.co/embedl/sam3), [TRT-Model-Connect recipe](https://nvidia.github.io/TensorRT-Model-Connect/models-recipes/model-recipes/families/sam3) |
| SAM 3 ONNX split (encoder / text / decoder) | encoder once, prompts cheap | per SAM licence | community | ~60 ms for 1 image + 4 prompts (4070 Ti, DeepStream fp16) | [samexporter](https://github.com/vietanhdev/samexporter), [split](https://huggingface.co/sanskar003/SAM3-Split-Encoder-Decoder) |
| **EfficientSAM3 / SAM3-LiteText** | distilled SAM 3 students (RepViT/TinyViT/EfficientViT) + MobileCLIP text | check (research code) | 2025-26, single group | 10-100x smaller encoders; no Thor numbers | [paper](https://arxiv.org/abs/2511.15833), [site](https://simonzeng7108.github.io/efficientsam3/), [LiteText](https://arxiv.org/html/2602.12173v1) |
| YOLOE | real-time open-vocab det + seg (text, visual, prompt-free) | AGPL-3.0 (Ultralytics) vs MIT on HF: check | mature, many exports | ms-level, TensorRT via Ultralytics | [paper](https://arxiv.org/abs/2503.07465) |
| YOLO-World v2 | open-vocab boxes (no masks; pair with SAM tracker head) | GPL-3.0 | mature | real-time, TRT export | [repo](https://github.com/AILab-CVC/YOLO-World) |
| OWLv2 | open-vocab boxes, good on rare words | Apache-2.0 | 2023, stable | slow-ish ViT, TRT OK (NanoOWL on Jetson) | [NanoOWL](https://github.com/NVIDIA-AI-IOT/nanoowl) |
| Grounding DINO 1.5 Edge / NV-Grounding-DINO | phrase -> boxes, referring-ish | 1.5: API only; NVIDIA TAO version has commercial licence | stable | TAO/TensorRT on Jetson supported | [1.5](https://github.com/idea-research/grounding-dino-1.5-api), [NV](https://build.nvidia.com/nvidia/nv-grounding-dino/modelcard) |
| Florence-2 (0.23/0.77 B) | caption, grounding, referring expression seg | MIT | stable | small, fast; weaker on rare items | [HF](https://huggingface.co/microsoft/Florence-2-large) |
| **Molmo2 / MolmoPoint** | VLM that answers with points (pointing, counting, tracking) | open weights, Apache-style (check) | Jan/Mar 2026 | 4-8 B; Edge-LLM support unknown | [Molmo2](https://allenai.org/blog/molmo2), [MolmoPoint](https://allenai.org/blog/molmopoint) |
| Qwen3-VL / Gemma 4 (ours) | VLM grounding (boxes/points as text) | Apache / Gemma terms | in use (Gemma on Edge-LLM) | already resident on the Thor | `docs/decider_review_brief.md` |
| **Fast-FoundationStereo** | zero-shot stereo, real time | NGC card: commercial OK; HF card: research only, check checkpoint | CVPR 2026 | real time on desktop; TRT; Orin ports exist | [paper](https://arxiv.org/abs/2512.11130), [NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/fast-foundationstereo), [HF](https://huggingface.co/nvidia/fast-foundationstereo), [ROS2 TRT](https://discourse.openrobotics.org/t/ros2-fast-stereo-ros2-tensorrt-wrapper-for-fastfoundationstereo-depth-estimation/56838) |
| FoundationStereo | best zero-shot stereo, slower | NVIDIA licence (non-commercial for original) | CVPR 2025 | Jetson readme in repo | [repo](https://github.com/NVlabs/FoundationStereo) |
| **LingBot-Depth** | RGB + raw sensor depth -> refined/completed metric depth (holes as masks) | Apache-2.0 (HF card; check repo) | Jan 2026 | ViT-L ~300 M; one pass per look is fine | [paper](https://arxiv.org/abs/2601.17895), [HF](https://huggingface.co/robbyant/lingbot-depth/blob/main/README.md) |
| Camera Depth Models (CDM) | per-camera RGB+depth denoiser, near-sim depth | CC-BY-NC-4.0 | ICLR 2026 | D405/D435/L515/Kinect/ZED only: no G2 camera model | [paper](https://arxiv.org/abs/2509.02530), [site](https://manipulation-as-in-simulation.github.io) |
| Depth Anything 3 (metric) | mono/multi-view depth + poses | DA3METRIC-LARGE Apache-2.0; Large/Giant CC-BY-NC | Nov 2025 | 0.35 B, ONNX exists | [paper](https://arxiv.org/abs/2511.10647), [card](https://huggingface.co/depth-anything/DA3-BASE/blob/main/README.md) |
| Prompt Depth Anything | mono depth prompted by sparse/low-res metric depth | check | CVPR 2025 | ViT; one pass per look | [site](https://promptda.github.io) |
| SAM 3 tracker / SAM 2 video | mask tracking between frames/looks | SAM licence / Apache-2.0 | stable | same weights as now | [SAM 2](https://github.com/facebookresearch/sam2) |
| Active view papers | head/viewpoint chosen for the task | papers | 2026 research | not drop-in | [SaPaVe](https://arxiv.org/abs/2603.12193), [I-Perceive](https://arxiv.org/abs/2603.00600), [VISO-Grasp](https://arxiv.org/abs/2503.12609) |

Datasets for offline checks (licences to confirm before redistribution; internal eval use only):

| Dataset | Use for us | Licence |
|---|---|---|
| **Our 53 real looks** (`~/roplay_data/thor_1205/roplay/eyes/`) | primary: real G2 head camera, our table | ours |
| AgiBot World (G2 head RGB-D + VLM boxes) | same sensor at scale (`docs/research/learned_models.md`) | CC BY-NC-SA 4.0 |
| OCID (cluttered tabletop RGB-D, instance masks) | fragment / merge errors | check ([site](https://www.acin.tuwien.ac.at/en/vision-for-robotics/software-tools/object-clutter-indoor-dataset/)) |
| GraspNet-1Billion (RealSense + Kinect, 88 items) | depth noise vs GT poses, two sensors | check ([graspnet.net](https://graspnet.net)) |
| HOPE / YCB-Video (BOP) | small household items, pose GT -> centre error | check ([BOP](https://bop.felk.cvut.cz/datasets/)) |
| ClearPose / TransCG | transparent/shiny depth | check |
| SA-Co (SAM 3's benchmark) | phrase -> instance, incl. hard negatives | check ([SAM 3 repo](https://github.com/facebookresearch/sam3)) |

## 3. What RLWRLD has (internal first)

- **RLDX-1** (VLA, VLM backbone; `docs/research/learned_models.md` s6): not a detector, but its VLM
  backbone and RLWRLD's **arm64 Thor serving image** (ask internally for `serve-image.yml`) are the
  internal route to a containerised GPU model server on the Thor; reuse that pattern for eyes models.
- `~/rlwrld-ro` (5090): no perception/detection module found in our notes; robot-assets has camera
  models (ZED Mini, D405), not G2 perception. **Ask** whether RLWRLD has a tabletop eval set or a
  tuned segmenter before building ours.

## 4. Recommendations (ranked)

1. **Measure, then make SAM 3 fast (no model change).** Log per-stage times (capture, encode, each
   box prompt, text, fit, tidy). Then: one encoder pass per look (already the design) as a **TensorRT
   fp16 engine** from the split ONNX export; batch all region prompts into one decoder call; keep the
   worker warm. Expected: 45 s -> under ~5 s for the vision part. Risk: TRT-version mask bugs
   (embedl note) -> compare masks vs torch on the 53 looks before switching. Fixes the "~45-50 s" lesson.
2. **Depth refinement behind a `DepthSource` interface: LingBot-Depth first** (Apache, takes our
   RGB + raw depth, treats holes as masks; one pass per look). Expected gain: fewer holes/junk at dark
   and shiny edges, fewer fragment objects (12-05: many fragments started as broken depth), better
   sizes on dark items. Gate: it must not move the cube centre (> 3 mm) or the table plane.
3. **Head stereo -> Fast-FoundationStereo** as a second `DepthSource` (we already publish 1920x1536
   stereo; needs the stereo extrinsics/baseline from the GDK, rectification, and a downscale to
   ~640-960 px wide). Best bet for dark/transparent items and a cross-check of the depth camera;
   licence of the commercial checkpoint to confirm. Compare per look vs sensor depth and LingBot.
4. **Referring expressions: keep SAM 3 for "what is a can", add a pointing VLM for "which one".**
   Our set-of-marks route is right (answers land on measured objects). Try **Molmo2-4B pointing** as
   a second `Vlm` engine (points -> nearest object mask) vs Gemma marks on the same phrases; keep
   superlatives in code (sizes come from depth, which VLMs get wrong).
5. **Fast detector as a pre-filter / fallback, not a replacement:** YOLOE (licence!) or NanoOWL for
   ~10 ms boxes when SAM 3 is down or for continuous tracking; boxes then go to the SAM tracker head.
6. **Multi-view fusion and tracking:** the side looks already add geometry; next, run the object
   layer on each look and fuse objects in the floor frame (centre within 2 cm + mask/label agreement),
   and use SAM 3's tracker head to carry masks across a head turn. Next-best-view stays a simple
   rule (look where unseen space blocks the planned arm path, `sim/keepout.py`) - the 2026 active-view
   papers are VLA-coupled and not drop-in.
7. **Later:** EfficientSAM3 students if SAM 3 TRT still costs too much GPU next to the LLM + voice
   (GPU gate), distil on our own looks; CDM-style per-camera denoiser trained in our twin (our camera
   isn't in the CDM zoo; licence NC anyway).

## 5. Integration sketch (everything hot-swappable)

```
DepthSource.read(frames) -> depth(HxW m), conf(HxW)   # sensor | lingbot | ffstereo | fused
Segmenter.encode/boxes/text                          # existing: mlx_sam3 | torch_sam3 | trt_sam3 | effsam3
Detector.find(rgb, phrase) -> [Box, score]           # optional: yoloe | nanoowl  (boxes -> Segmenter.boxes)
Vlm.ask / Pointer.point(rgb, phrase) -> [(u,v)]      # gemma marks | molmo2 points
Fuser.add(view, objects) -> objects                  # single (now) | multiview
```
- Pick by env/config (`ROPLAY_EYES_DEPTH=sensor|lingbot|ffstereo`, same pattern as `ROPLAY_EYES_SEG`),
  write the engine name + version into `result.json` (as `segmenter` already is).
- Each engine runs in the warm worker (or its own process/container on the Thor via the RLDX serving
  pattern), with the one-shot fallback the worker already has. The twin path keeps
  `ProjectionSegmenter` + rendered depth, so the brain sees the same objects.

## 6. Offline eval plan on the 53 real looks

1. **Label once** (half a day): per look, the items on the table (name, a box, a referring phrase or
   two: "the white cube", "the smaller can", "the one left of the bin"), the bin, table height.
   Cube looks have a known size (5 cm) and the picked spots have the real grasp result (A1 logs) =
   centre ground truth to ~1 cm.
2. **Harness** (`scripts/eyes_eval.py`, replaying `record.replay_look`): for each engine combination,
   report: items found / missed / extra (fragments, the 12-05 failure), name accuracy (A2 bar 9/10),
   referring accuracy, cube centre and size error, table height error, depth hole fraction in item
   masks and at dark edges, per-stage time and GPU memory.
3. **Depth A/B:** sensor vs LingBot vs (once captured) stereo; needs raw stereo saved in future looks
   (add the pair to `capture_view.py` output on the next robot day).
4. **Generalisation:** the same harness on a slice of OCID and HOPE (and AgiBot World G2 frames) so a
   change that only fits our table shows up. Stop tuning once the 9/10 + 1 cm bars hold there
   (build-to-demo rule).

**Built (12-05, steps 1 + 2 of this plan):**
- Per-stage timing in every look (`roplay/perception/eyes/timing.py`, `scripts/eyes_scene.py`, the warm
  worker too): result.json `stages` / `calls` / `stages_total` / `warm`, look.json `timings` / `calls`, and
  one `timing:` line. Calls = each segmenter encode / box batch (n prompts) / text prompt and each VLM call.
- `scripts/eyes_score.py` + `data/robot/eyes/labels_1205.yaml` (43 segmented looks; the other 9 stamps
  have raw frames only): items found / missed / extra, bin, target, centre vs the 5 grasp-proven
  centres, cube and tub size, depth holes in the target's mask, live stage times; `--gate` is the
  segmenter / depth slot gate (configs/models.yaml). Today: recall 41/42, 2 extra, bin 40/43, target
  39/43, centre err <= 1.0 cm, cube size err mean 2.7 mm, holes 6.6 %.
- Where the old ~45 s went (look.json timings of the 43 looks): **`scene_load` 24.2 s mean** = loading
  the robot model (`scene._Robot.get`: self-filter + model) in every one-shot `eyes_scene.py --local`;
  the whole SAM 3 part (encode 0.8 + box prompts 0.45 + text prompts) is ~2-3 s. The rest (~15 s,
  untimed then) is process start, the SAM 3 load and capture: now `seg_load` / `capture` / `vlm_*`.
  The warm worker (one process) pays it on its first look only (`_Robot` is cached); loading it in the
  worker's start-up too would take it off the first look as well.

## 7. Open questions

- Where do the ~46 s go (capture vs SAM 3 encode vs per-region prompts vs CPU fits on 3 cores)?
- Which head depth sensor is it (Orbbec Gemini 335-class?), and can its own filters/exposure be set
  through the GDK? The stereo pair's calibration and sync: available from the GDK?
- GPU memory headroom on the Thor with Gemma (Edge-LLM) + voice + SAM 3 TRT + a depth model.
- Fast-FoundationStereo and YOLOE licences for a commercial demo; SAM 3 HF gate for the deployed copy.
- Does RLWRLD have an internal tabletop perception model or labelled eval set (ask before building)?
