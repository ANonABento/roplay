# Follow-me person detector + re-id (sim2-person, 12-22)

**Bottom line:** today, follow's "person" is any clump of depth points of person height. This change adds a learned
detector and an appearance re-id behind `ROPLAY_FOLLOW_DETECTOR=1`, which is off by default. The detector is
**RF-DETR-Small at 512** (Apache-2.0), run as a TensorRT fp16 engine. Its boxes are placed on the floor with the
head depth and fused with the depth rule ("veto"). Re-id is **OSNet x0.25** (code and weights MIT; see the training
data caveat below). If the detector is missing, fails or runs slow, follow falls back to the depth rule.

## Model choice (web, 12-22)
- **RF-DETR licences:** sizes N/S/M/L are Apache-2.0. Atto/Femto/Pico/XL/2XL are under PML 1.0 and excluded.
- **RF-DETR COCO AP (T4, TensorRT fp16):** N 48.4 at 2.3 ms; S 53.0 at 3.5 ms; M 54.7 at 4.4 ms.
- **Apache fallbacks:** D-FINE N/S (42.8/48.5 AP) and RT-DETRv4-S (49.8).
- **Excluded:** DEIMv2 (custom licence) and Ultralytics (AGPL).
- **YOLOX-nano HumanArt:** already in `social/`, but only 25.8 AP.
- Sources: github.com/roboflow/rf-detr, github.com/Peterande/D-FINE, kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO.
- **OSNet x0.25:** 0.2 M params, Market1501 rank-1 91.2. Weights are at huggingface.co/kaiyangzhou/osnet (MIT).
- **Training data caveat:** MSMT17/Market1501 are research-only datasets. Before a commercial ship, fine-tune on our
  own captures.

## Eval set (real robot frames; truth = two teachers + hand review)
- **Teachers:** RF-DETR-L ≥ 0.5 or Faster R-CNN v2 ≥ 0.7.
- **Hand review:** the 114 boxes only one teacher gave. 17 were people, 28 unclear and ignored, and the rest false. The
  false ones were an orange chair, a black chair and the robot's own white hands, which both teachers call people.
- **A:** robot 1 head RGB-D, 62 frames:
  - nav_1221 look-arounds: shelves, conveyor, curtains, bucket, fire-extinguisher box.
  - capture_1211: a person seated behind a desk, cut off by the view.
  - 54 people placed on the floor, 2.2–3.6 m away.
- **B:** robot 2 head stereo (left image) at the ping-pong table. 2693 frames, 2137 people, mostly one player at
  1–5 m.
- **C:** the vendor teleop head camera. 242 frames, 95 people, plus the robot's hands.

Recall in the tables below is at IoU 0.5 and score ≥ 0.5, using TensorRT fp16 engines (they match torch to ±0.001).

| model | B recall (boxes < / ≥ 0.15 of image height) | B false/frame | C recall | C false/frame |
|---|---|---|---|---|
| nano 384² | 0.968 (0.872 / 0.98) | 0.003 | 0.958 | 0.008 |
| **small 512²** | **0.985 (0.923 / 0.995)** | **0.000** | 0.958 | 0.021 |
| medium 576² | 0.986 | 0.000 | 0.968 | 0.012 |
| small 320×512 | 0.976 | 0.000 | 0.968 | 0.012 |
| nano 256×384 | 0.908 | 0.000 | 0.968 | 0.000 |

Floor level on set A (a match is within 0.6 m; there is no LiDAR in these looks):

| path | found | false |
|---|---|---|
| depth rule (`people_seen`) | **0/54** | 0 |
| small 512 + depth lift | 51/54 (0.944) | 1 (0.016/frame) |
| fusion "veto" (default) | 51/54 | 1 |
| fusion "or" | 51/54 | 1 |
| fusion "and" | 0/54 | 0 |

- **Why the depth rule finds no one here:** the people are seated, behind desks, and cut off at the top of the view,
  so they fail the PERSON_MIN_TOP / TALL tests. On this set it makes no false people either. It sees nobody in 163
  frames of the empty ping-pong room.
- **Re-id (OSNet x0.25):** the same person minutes apart scores cosine 0.78 ± 0.10 (p5 0.56). Different people score
  0.47 ± 0.11 (p99 0.66), AUC 0.973. x1.0 scores AUC 0.954.
  - This is optimistic: the "different" people were seen on another camera and in another scene.

**ID switches** (`scripts/person_det_bench.py`, 200 seeds, detections emulated from the measured rates):

| scenario | motion gate | + re-id |
|---|---|---|
| crossing, ours hidden 0.5 s | 0.67 | **0.015** |
| side-by-side swap | 0.51 | **0.03** |
| stranger stands where ours left | 1.00 | **0.00** |

Taking someone back after more than 0.5 s unseen needs 3 looks, which adds about 0.3 s.

## Latency
- **Spark GB10 (TensorRT 10.16 fp16):** `detect()` on 640×400 including the GPU pre/post:
  - small 512²: 2.2 ms p50 / 3.5 ms p95
  - nano: 1.4 ms
  - OSNet x0.25: 0.8 ms
- **Thor (GUESS):** 2.5–4× slower (20 vs 48 SMs, same 273 GB/s), so about 5–9 ms plus 2–3 ms for re-id. Contention
  with the Edge-LLM is unmeasured.
- **CPU load:** only the uint8 frame goes up to the GPU and about 300 floats come back. The embedder crops on the CPU,
  about 0.1 ms per box. The colour stream adds a JPEG decode, about 2–3 ms of CPU.
- **TensorRT 11 warning:** it dropped the FP16 flag, so build the engines with 10.x (JetPack's).
- **End to end on the Spark** (`PersonVision.people` on a recorded frame: TensorRT detector + depth lift + OSNet via
  ONNX Runtime, which had no cuDNN there and so ran on the CPU): 5.9 ms with a person in view (detector 2.6–3.2 ms,
  embedding 2.9 ms), 2.5 ms with nobody. On the Thor, give OSNet a TensorRT engine too, or it costs ~3 ms of a CPU
  core per frame whenever someone is in view.

## What changed (flag `ROPLAY_FOLLOW_DETECTOR=1`; `ROPLAY_FOLLOW_FUSE=veto|or|and|det`; models via `ROPLAY_PERSON_DET_MODEL`, `ROPLAY_PERSON_REID_MODEL`, default `~/roplay_models/person/`)
- **New modules:**
  - `roplay/perception/person_det.py`: decode, TensorRT and ONNX Runtime detectors, OSNet embedder.
  - `roplay/runtime/navigation/person_boxes.py`: depth lift, fusion, DetectorGuard fallback, PersonVision.
  - `person_reid.py`: ReidGate.
  - `person_det_emul.py`: the sim interface.
- **Hooks:**
  - `person_tracker.py`: optional `embs` and `tracker.reid`; with no embeddings, behaviour is unchanged (tested).
  - `table_eyes.people_seen`: `kinds=` output only; same points (tested).
  - `real_nav_person.py`: an optional `vision` and colour reader.
  - `scripts/nav_robot.py`: `Rig.head_color()`, used only with the flag on.
- **Sim interface for sim2-realism's walkers:**

  ```
  emulate([SimPerson(pid, xy, range_m, visible, cut_top)], rng, clutter=[xy], state=EmuState()) -> [EmuDet(xy, pid, emb)]
  ```

  Feed `[d.xy]` and `[d.emb]` to `PersonTracker.update(..., embs=)`. Set `tracker.reid = ReidGate()`. `pid` is for
  grading only.
- **Tests:** `tests/test_person_det.py` has 18 tests, using recorded frames in `tests/data/person_det_frames.npz`.
- **Eval:** `scripts/person_det_eval.py` (Mac) and `scripts/person_det_spark.py` (GPU). Results are in
  `results/nav_simbench/sim2-person/`.

## On the Thor (when the robot is free)
```bash
mkdir -p ~/roplay_models/person   # copy rfdetr_small_512.onnx + osnet_x0_25.onnx from the Mac's ~/roplay_models/person
/usr/src/tensorrt/bin/trtexec --onnx=$HOME/roplay_models/person/rfdetr_small_512.onnx --fp16 \
    --saveEngine=$HOME/roplay_models/person/rfdetr_small_512.engine
/usr/src/tensorrt/bin/trtexec --loadEngine=$HOME/roplay_models/person/rfdetr_small_512.engine --iterations=500   # Edge-LLM idle, then busy
python -c "import numpy as np,time;from roplay.perception.person_det import TrtPersonDetector as T;d=T('$HOME/roplay_models/person/rfdetr_small_512.engine');x=np.zeros((400,640,3),np.uint8);[d.detect(x) for _ in range(30)];t=[(d.detect(x),d.ms)[1] for _ in range(300)];print(np.percentile(t,[50,95]))"
ROPLAY_FOLLOW_DETECTOR=1 scripts/nav_robot.py ... follow   # then compare searching %, false people, ID swaps vs flag off
```
While doing this, watch `top` for CPU. If `detect()` spins a core, set CUDA's blocking sync.

## Open issues
- **No RGB with a standing or walking person at follow range was ever recorded on the head camera.** The watchrec
  follow runs are depth + LiDAR only. Record `head_color` in the next follow run; this is the most valuable data to
  collect.
  - Detector recall on legs-only views at the drive pitch is unmeasured. The "veto" fusion keeps the depth+LiDAR
    "cut" clumps for exactly that case.
- **Set B uses another camera** (1920 px stereo); the real head camera is 640×400. The far-person rate (boxes < 115 px)
  is the uncertain part.
- **The re-id split is optimistic,** and the training data is research-only.
- **Guesses in the emulation:**
  - floor noise
  - burst misses
  - near (< 0.8 m) recall
  - the false-detection rate per clutter item, which is set from one frame in 62
- **The re-id stranger rule** rejects someone who looks very unlike the enrolment. A person who changes a lot (puts on
  a coat) is taken back only by the depth rule's points, which carry no embedding.
- The colour reader (`Rig.head_color`) has not been run on the robot.
- Spark housekeeping: a first end-to-end attempt ran through a symlink into sim2-realism's `data/twin` and wrote
  `g2/mj4.0.1/.build.lock` + `xacro_src/` there (a failed g2.xml build; no g2.xml existed in that folder). Left as
  is (same content their own build makes); the symlink is gone.
