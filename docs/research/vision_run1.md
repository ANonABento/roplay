# Vision run 1 (5090, offline): a bench for the eyes, faster looks, SAM 3 TensorRT, depth fill

2026-12-06, branch `vision` (from g2-runtime b83aa89). Offline only: no robot contacted, nothing moved.
Machine: RTX 5090 **laptop** GPU (24 GB, ~95 W cap: clocks swing 1.45-1.8 GHz, so GPU timings carry ~±20 %;
the ping pong agent shared the GPU at times). All numbers are over the **26 labelled 12-05 real looks**
in `~/roplay_agents/looks1205` (white cube + the dark tub, clutter at the far end, a person's hands in one).

## Headline

| | before | after | how |
|---|---|---|---|
| robot model load (`scene_load`; 25.1 s mean per one-shot look on the Thor 12-05) | 8.4 s (5090) | **0.7 s** | self-filter build: 1-D uniques on voxel keys, bit-identical |
| warm look, scene + SAM 3 + objects + find + hand-over (5090) | 3.04 s | **1.46 s** | KD-tree prefilter, cached trees, per-axis cell indices; same masks, same scene.yaml |
| one-shot `eyes_scene.py` process on a saved look (5090) | (~22 s est.: +8 s robot load) | **11.7 s** wall | 6.7 s of it is the SAM 3 load: use the warm worker |
| SAM 3 image encoder (5090, synced) | torch bf16 135-141 ms | TensorRT fp16 **94-98 ms** | option `ROPLAY_EYES_SEG=trt`, not default (1 look moves) |
| LingBot-Depth hole fill | - | **does not help** | bin +1 look, but extra items 1 -> 3, cube size worse |

Every speed change was checked equal: masks IoU 1.000 on every object, every score the same, gate PASS,
`scene.yaml` hand-over content identical on all 26 looks, eyes tests 64 passed / 17 skipped.
The 12-05 ~45 s look was: 25 s robot model load + ~16 s untimed (process start, SAM 3 load ~7 s, capture,
VLM check) + ~5 s of stages. With this run's fix and the warm worker (already in the code: SAM 3 and the robot
model loaded once per process), the Thor's look should drop to the per-look stages only (~5 s measured on 12-05,
which this run cut by about half on the 5090). **Not measured on the Thor.**

## 1. The bench (scorer + labels)

`scripts/eyes_bench.py` runs the whole live look offline on each saved look -- `build_scene` -> segmenter
(`look_objects`: box prompts, person / hand / small object / container / bin text) -> tidy -> `find(phrase)` ->
`to_tabletop` (the scene.yaml hand-over) -- with per-stage times (capture excluded), and scores it:

| metric | meaning |
|---|---|
| table | work-surface height vs the label (one table all day: median of the 26 looks, spread 0.7647-0.7666 m; no tape on 12-05), tilt |
| bin found / rim / IoU | an object labelled bin within 12 cm of the label; its tub fit vs the real 37.5 x 27.5 cm; mask IoU vs the label mask |
| target / t.iou | `find(phrase)` picked one object and it is the labelled item (asking is right where the label says so); its mask IoU vs the label |
| items / extra / pieces | labelled items found (x-y within 5 cm) + mask IoU; extra = items after tidy that are no labelled thing (fragments, clutter); pieces = other objects lying mostly on a labelled thing's mask |
| centre / cube | target centre vs the grasp-proven centre (2 looks: 090126, 124507); cube sides vs its known 7.3-7.6 cm |
| holes | share of the target's mask pixels without depth (the depth this run used) |
| stages / calls / loads | seconds per stage and per segmenter call; one-off loads (SAM 3, robot model, warm-up) apart |

```
python scripts/eyes_bench.py run --seg torch --name mine   # (--sync: wait for the GPU after each call)
python scripts/eyes_bench.py compare after mine            # mask IoU per object + score deltas
python scripts/eyes_bench.py run --seg replay              # the saved 12-05 masks, no model
```

**Labels** (`data/robot/eyes/labels_v1/<stamp>.json`, 108 KB, masks run-length coded): made from the checked
`labels_1205.yaml` (items, bin, phrase, target, grasp centres) + each look's live 12-05 SAM 3 masks, then
checked by eye on contact sheets (`eyes_bench.py sheets`). Two fixes: 123907 (cube sitting in the dark tub:
the tub had no bin label) and 144228 (the tub pushed left, seen live in three pieces: label mask = their union).
4 stamps in looks1205 have raw frames only (never segmented) and 17 of the 43 labelled 12-05/12-04 looks are not
on this machine (nor are the `a1/live*` frames: only their tape `scene.yaml`), so the bench is 26 looks, one
scene type. Limits: one item kind (the cube), no relations, no transparent/shiny items -- widen it with the
next robot day's looks before trusting it for new items.

**Gate** (`GATE` in the script), the bar every later change had to hold: target >= 0.92, recall >= 0.96, bin
>= 0.92, extra <= 0.1 per look, table err <= 1 cm, centre <= 1.2 cm, cube size err mean <= 4 mm, rim err mean
<= 1.2 cm, target mask IoU >= 0.80.

**Today's eyes on the 26 looks** (torch SAM 3 live on the 5090, after this run's fixes; identical to before):
target 26/26 (2 "asked", rightly: the phrase was misheard), recall 26/26, target mask IoU 0.994 (min 0.969),
extra 1 (144228: a piece of the tub), bin 24/26 (missed: 123907 cube-in-tub, 144228 tub in pieces), rim err
mean 0.98 cm (max 14.5 cm: 162545, a person's hands on the tub), table err max 1.1 mm, tilt 0.08°, centre err
1.4 / 0.6 mm, cube size err mean 2.2 mm (max 4.9), holes in the cube's mask 4.9 %. Gate PASS. The replay of the
saved masks scores the same (cube size max 2.2 cm there: the old 123907 mask).

## 2. Where the ~45 s went, and the fixes

Per stage, mean seconds per look (Thor = the 12-05 live looks' own `look.json` timings, one-shot runs, torch
SAM 3 bf16 on the Thor; 5090 = this bench, warm process, torch SAM 3 bf16, before = the code at 1112814):

| stage | Thor 12-05 | 5090 before | 5090 after | change |
|---|---|---|---|---|
| scene_load (robot model + self-filter) | **25.13** | 8.4-13.9 (load) | **0.7** (load) | `SelfFilter.__init__`: `np.unique(axis=0)` on (N,3) rows was 95 % of it; now 1-D uniques on int64 voxel keys, pad added in key space (key linear in i,j,k). Bit-identical (keys, centres, radii, surfaces, 51 bodies) |
| scene_robot_cut | 0.52 | 0.32 | **0.023** | `SelfFilter.mask`: bounding-sphere prefilter via one cKDTree of the cloud (ball query), same `< r²` test on the result: identical masks |
| scene_regions | 0.44 | 0.31 | **0.061** | `SelfFilter.distance`: trees cached per (joints, bodies): a look asked ~10 times, each rebuilt them |
| objects_bin | 0.66 | 0.67 | **0.25** | same cache (robot_part / tidy) |
| tabletop_obstacles | (not timed) | 0.75 | **0.22** | robot surface tree built unbalanced (2x quicker, exact queries); seen-box robot cells from per-axis indices (same arithmetic, ~3x less work). scene.yaml identical |
| objects_encode + masks (SAM 3) | 0.83 + 0.47 | 0.07 + 0.22 | 0.05 + 0.27 | unchanged (async: the encode's GPU time lands in `masks`; synced: encode 0.16, boxes 0.16, text 0.19 s) |
| objects_sweep / fuse / people / tidy | 0.64 / 0.41 / 0.29 / - | 0.18 / 0.13 / 0.05 / 0.15 | 0.16 / 0.11 / 0.06 / 0.09 | - |
| **look total (timed stages)** | **~30 (+16 untimed)** | **3.04** | **1.46** | |

One-off loads: SAM 3 2.5-6.9 s here (7-8 s on the Thor), robot model 0.7 s (was 8.4-13.9 s here, 24-27 s on
the Thor), warm-up call 0.8 s. The warm worker (`scripts/eyes_scene.py --serve`, `roplay/runtime/g2/eyes_server.py`) already loads SAM 3
and the robot model once and warms the kernels, and the encoder already runs once per look (`find` reuses
`ov.enc`); none of the 12-05 looks ran through it (all `warm: None`, one-shot). So on the robot: **start the warm
worker**; the one-shot fallback now pays ~0.7 s robot load (Thor estimate ~2 s) instead of 25 s.

Left on the table (each < 0.15 s here): `robot_tree` over 1.6 M robot surface points rebuilt per look (exact
alternatives cost more code than they save); `objects_sweep`; SAM 3's 29 box prompts one by one (batching them
is 2.3x quicker but in bf16 the mask decoder's output moves with the batch shape alone -- mask IoU down to
0.33 batched vs alone; in fp32 batched == alone, IoU >= 0.9998. Option `ROPLAY_SAM3_HEAD=fp32` (tracker head
fp32 on the bf16 ViT, batched): same scores, +1.7 GB, no real time gain on this GPU -- not default).
Lesson for any engine swap: today's bf16 tracker masks carry rounding noise; compare against fp32.

## 3. SAM 3 image encoder as TensorRT

`scripts/sam3_trt.py export | build | check` + `TrtSam3` (`roplay/perception/eyes/segment_trt.py`, registered as
`trt` in `roplay/models/registry.py`; engine path `$ROPLAY_SAM3_TRT`). Only the ViT (446 M params, 32 layers,
window 24 + 4 global layers, axial RoPE) is the engine; the FPN neck, text head and tracker head stay torch, so
`encode / boxes / text` behave as `TorchSam3`. Text and box prompts are already cheap (15-25 ms per text prompt,
~1.6 ms per box prompt here).

- **Build:** ONNX opset 18 (legacy exporter, fp16; bf16 needs `--dynamo` + onnxscript), 931 MB; TensorRT 11.5
  builds **strongly typed** only (no fp16 builder flag any more): the ONNX's dtype is the precision. Build 15-27 s,
  engine 905 MB, GPU 1.73 GB total for SAM 3 (torch 2.28 GB: the torch ViT weights are dropped).
- **Accuracy:** ViT features vs torch fp32 on a real look: cosine 0.9991 (torch bf16: 0.9980), but with
  per-token spikes (p99 13 %, max 200 %+) that torch fp16 doesn't have (cos 0.99987). The ONNX itself is fine
  (onnxruntime matches torch fp16, cos 0.99995): the error is TensorRT's fp16 kernels as a whole -- each of
  LayerNorm, GELU, MLP, global attention, all attention forced to fp32 in turn changed nothing; the per-layer
  error is ~2x torch fp16's from layer 0 and grows with the activations (|x| up to ~300 by layer 23).
- **Masks on the bench:** gate PASS; vs torch fp32 masks: paired IoU mean 0.987 (98 % >= 0.9), chosen object
  0.995; target 26/26, target mask IoU vs labels 0.9946 (torch 0.9937). **One look moves:** 123907 (cube in the
  tub): the cube's mask is fine (0.993 vs label) but another mask claims its points first, so it lifts 60 points
  instead of 927 and reads 4.4 x 3.9 cm (cube size err 0.5 -> 3.4 cm). The bf16 engine does the same. Torch fp32,
  bf16 and fp16 all agree on that look.
- **Latency here (synced, same frame):** encode 94-98 ms vs torch bf16 135-141 ms (1.4x). Text / box calls
  unchanged. A whole look is no faster on this power-capped laptop GPU (the CPU stages dominate now).
- **Verdict:** ready as an option (`ROPLAY_EYES_SEG=trt`), **not default**: not measured better here, and it
  moves one (fragile) look. Worth it on the Thor only if its torch encode is as slow as 12-05 suggests (0.83 s
  `objects_encode`, likely more since async): re-run the bench there.

**Building the same engine on the Thor** (aarch64, sm_110 Blackwell; cannot be tested here):
1. copy `vit_fp16.onnx` (931 MB, made here by `sam3_trt.py export`; weights-only, any arch);
2. on the Thor: `python scripts/sam3_trt.py build vit_fp16.onnx vit_fp16.engine` with the Thor's own TensorRT
   (`dpkg -l | grep -i tensorrt`; JetPack's TensorRT is likely 10.x, not this run's 11.5: on 10.x the
   strongly typed build still works, or build weakly typed with the fp16 flag -- check which with `check`) or `trtexec --onnx=vit_fp16.onnx
   --saveEngine=vit_fp16.engine --stronglyTyped`. An engine is tied to GPU + TensorRT version: never copy the
   5090 engine;
3. `python scripts/sam3_trt.py check vit_fp16.engine` (cosine vs torch fp32; expect >= 0.998), then the bench:
   `ROPLAY_SAM3_TRT=... python scripts/eyes_bench.py run --seg trt --sync` and `compare` against a torch run
   on the Thor; GPU memory with Gemma + voice running (the robot-day GPU gate);
4. what can't be checked here: Thor TensorRT version quirks (the embedl note on SAM 3 TRT 10.x mask bugs),
   unified-memory behaviour next to Edge-LLM, the Thor's torch speed (the real baseline), power/thermal.

## 4. Depth holes: LingBot-Depth

`roplay/perception/eyes/depth.py` (`make_depth`, `ROPLAY_EYES_DEPTH=sensor|lingbot|lingbot_all_holes|lingbot_full`;
bench `--depth`), not wired into the live look. LingBot-Depth (Apache-2.0 code and weights, not gated; HF
`robbyant/lingbot-depth-pretrain-vitl-14`, 1.28 GB; the `-postrain-dc` variant targets sparse SLAM input, not a
dense sensor) takes the colour + raw depth (the head depth is registered to colour) and predicts complete metric
depth. Runs without xformers (torch SDPA + a one-image path for its masked-token blocks). 0.19-0.33 s per look,
+2.1 GB GPU, 6.9 s load.

- Its depth vs the sensor's own readings: **+55 mm near the robot, +10 mm far** (median |d| 34 mm; a global
  scale + shift fit still leaves 13-15 mm), while the sensor is good to ~5 mm. So fills take the local
  sensor-minus-model offset (Gaussian-weighted over the readings around the hole).
- **Every hole filled:** the image-edge strips and the dark arms get model depth, the work table's bounds move,
  and every item comes out "past the work table": recall 0/26. Gate FAIL.
- **Small enclosed holes only** (<= 1500 px, not touching the border: item edges, dark spots): image holes
  14.9 % -> 13.0 %, target-mask holes 4.9 % -> 0 %; bin found 24 -> 25/26 (123907: the tub around the cube is
  found) but there it takes the cube's points (cube 7.7 -> 4.3 cm), extra items 1 -> 3 (084856, 123907), cube
  size err mean 2.2 -> 3.7 mm, centre err 1.4 -> 2.0 mm. Gate FAIL (extra).
- **Verdict: does not help on these looks; sensor depth stays.** The dark-edge problem in these 26 looks is
  small (4.9 % of the cube's mask); the dark tub is mostly read. Revisit with shiny / transparent items and a
  stereo comparison (the model's near-range bias would need checking against stereo first).

## 5. Stereo depth (no saved pairs yet)

The head publishes a 1920 x 1536 stereo pair at 30 Hz (`docs/g2_robot.md`); the ping pong tracker already reads
it (`roplay/rally/stereo.py`). Factory mounts (`data/robot/g2_2026-11-28/sensor_extrinsics.json`): left -> right
**baseline 5.98 cm**, both in head_link3, as is the RGB-D camera. At 0.8 m with fx ~1100 px (assumed: the stereo
intrinsics have never been read from the GDK) the disparity is ~80 px and 0.25 px of disparity error is ~2.4 mm
of depth (half resolution: ~4.8 mm) -- as good as the depth camera, and it doesn't go blind on dark or shiny
surfaces the way the active sensor does.

**Stereo model licences** (checked 2026-12-06 against each repo's LICENSE / model card; not legal advice):

| model | code | weights | commercial use | speed notes |
|---|---|---|---|---|
| **C-Fast-FoundationStereo** (HF `nvidia/c-fast-foundationstereo`) = TAO Fast-FoundationStereo v1.2 (NGC) | TAO code Apache-2.0 (the NVlabs repo code is *not*: research-only) | NVIDIA Open Model Agreement | **yes** (keep notices, ship the licence copy, indemnity clause) | 14.6 M params, ONNX on HF (480 x 736 + dynamic), TensorRT; 3090 numbers only, no Jetson numbers |
| Fast-FoundationStereo (NVlabs research checkpoints) | NVIDIA research licence | same | **no** (eval only) | 3090 640 x 480: 14-23 ms TRT |
| FoundationStereo (NVlabs) | NVIDIA research licence | same | **no** (eval only) | Orin supported, ~2 h engine build |
| FoundationStereo TAO (NGC, ViT-S) | - | NVIDIA Open Model License (a different document; not read) | probably yes: read first | Orin AGX 320 x 736: ~1 s |
| Isaac ROS ESS (NGC `dnn_stereo_disparity`) | - | TAO model EULA: in-app only, NVIDIA GPUs only, encrypted | yes, with those limits | Orin AGX: ESS 109 fps, Light ESS 313 fps (fp16 TRT) |
| RAFT-Stereo / CREStereo / IGEV, IGEV++, RT-IGEV / Selective-Stereo | MIT / Apache-2.0 / MIT / MIT | no separate licence; trained on research-only sets (SceneFlow, KITTI, Middlebury) | code yes, weights **unclear** (legal check or retrain) | RAFT realtime, RT-IGEV variants exist |
| DEFOM-Stereo | MIT | ViT-L built on Depth Anything V2-L (CC-BY-NC-4.0) | ViT-L **no**; ViT-S maybe | - |
| MonSter / MonSter++ | MonSter Model License | non-commercial research only, no safety-critical use | **no** | - |
| StereoAnywhere | CC-BY-NC-SA-4.0 | same + DAv2-L | **no** | - |
| S2M2 | CC-BY-NC-4.0 | non-commercial | **no** | 5090 FPS table in the repo |

First choice for a product: **C-Fast-FoundationStereo** (commercial weights, ONNX ready for TensorRT, same build
path as the SAM 3 engine: strongly typed, built on the Thor). Second: Isaac ROS ESS if its EULA limits are fine.
Neither was downloaded or run here (no saved stereo pairs to score on); the NGC / HF cards differ on training data
(Stereo4D vs "commercial SDG"), so check that the HF build is the one under the Open Model Agreement before use.

**Record on robot day (vision), with every look:**
1. both stereo JPEGs at full resolution (1920 x 1536) in the look folder (`roplay/runtime/g2/capture_view.py`: add
   `look_head_stereo_{left,right}.jpg`), with each image's GDK timestamp next to the RGB-D's (sync check);
2. the stereo cameras' intrinsics + distortion (`Camera.get_camera_intrinsic` for the left / right stereo
   types) and the extrinsics file once per session;
3. a ChArUco board (`scripts/capture/calib_rayban.py` makes one) at 0.6-1.2 m, ~15 views, to check the factory
   stereo calibration (rectified epipolar error < 0.5 px) and stereo vs RGB-D extrinsics (board corners in both);
4. a still scene with hard items: the white cube (known 7.3-7.6 cm), a black item, a shiny can, a clear cup, the
   dark tub, at 0.7 / 0.9 / 1.1 m -- RGB-D + stereo, tape positions for 2-3 of them (answer keys);
5. one look with the head turned (side look) and one with an arm moving (sync / motion blur);
6. the exposure settings of both cameras if the GDK exposes them.
Then: rectify, run the chosen stereo model at ~960 px wide, project into the RGB-D grid, and A/B it as a
`DepthSource` on the bench (centre / size error on the cube, holes on the dark / shiny items).

## Installs (all in `~/roplay_agents/.venv-vision`, Python 3.11.18, made with `uv venv --python 3.11`)

- the base venv's packages at its versions (`uv pip freeze` of `~/roplay_agents/.venv`, without torch /
  CUDA / TensorRT lines), except two that need Python 3.12 at those pins: contourpy 1.4.0 -> **1.3.3**,
  networkx 3.7 -> **3.6.1**;
- torch **2.11.0+cu128**, torchvision **0.26.0+cu128** (PyTorch cu128 index; same as the base venv);
- transformers **5.22.2** (the version the 12-05 SAM 3 code used), accelerate 1.16.0, tokenizers 0.23.3,
  safetensors 0.8.0, huggingface-hub 2.6.0;
- tensorrt-cu12 **11.5.0.63** (+ bindings, libs); onnx 1.23.2; onnxscript **0.7.2** (bf16 export);
  onnxruntime-gpu **1.32.0** (its CUDA provider wants CUDA 13 libs and fell back to CPU: only used for one check);
- disk: venv 15 GB; `~/roplay_agents/vision_models` 2.7 GB (vit_fp16.onnx, vit_fp16.engine, vit_bf16.engine);
  `~/roplay_agents/vision_ext` (LingBot-Depth code checkout, 63 MB); HF cache + LingBot weights 1.3 GB.
- `third_party` in the worktree is a symlink to the ping pong checkout's copy (not committed).

## Models and licences used

| model | licence | use here |
|---|---|---|
| SAM 3 (`facebook/sam3`) | SAM License (commercial OK with conditions; weights gated) | already on disk in the HF cache (no login needed); torch + TensorRT engine |
| LingBot-Depth pretrain ViT-L/14 | Apache-2.0 (code repo LICENSE and HF card) | depth fill test; not wired |
| stereo models | see section 5 | not run (no saved pairs) |

## What is ready, and what needs the Thor / robot day

Ready to merge (default behaviour unchanged except speed, all checked identical):
- the self-filter, distance-cache and obstacle speed-ups (`self_filter.py`, `obstacles.py`);
- the bench + labels (`scripts/eyes_bench.py`, `data/robot/eyes/labels_v1/`, `tests/test_eyes_bench.py`);
- options behind switches, default off: `ROPLAY_EYES_SEG=trt` (+ `ROPLAY_SAM3_TRT`), `ROPLAY_SAM3_HEAD=fp32`,
  `ROPLAY_SAM3_BATCH`, `ROPLAY_SAM3_DTYPE`, `ROPLAY_EYES_DEPTH` (bench only).

Needs the Thor: the per-stage times with the warm worker running (expected: the 25 s load gone, stages ~2-3 s);
the TensorRT engine built there + the bench + GPU memory next to Gemma / voice; the fp32 tracker head's cost there.

Needs robot day: start the warm worker for looks (none of the 12-05 looks used it); stereo pairs + intrinsics +
ChArUco (section 5); more varied labelled looks (other items, relations, shiny / clear things) so the bench covers
more than one scene type.

Commits on `vision`: bench + labels (1112814), self-filter build (5479133), look speed-ups + fp32 head option
(77aeadb), TensorRT engine option (88b1974), depth option (f9342ae), this report. Bench summaries of every run:
`docs/research/vision_run1_bench.json`.
