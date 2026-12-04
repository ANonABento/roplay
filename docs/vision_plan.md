# Vision plan (A2, feeds A3/A4/A5 and Track B)

How the robot's eyes work for demo 1: what runs, in what order, with which models, how we test it,
and what every other part of the system gets from it. Written 2026-12-01. `docs/roadmap.md` stays
the list of milestones; this is the design for A2.

## What the eyes must do

From one fresh look at the table (head camera, robot standing still), give:
1. **the table**: its plane, height and near edge (where items can be and how low the hand may go);
2. **the bin**: where to drop;
3. **every thing on the table**, named or not: its 3-D points, footprint, height, a shape fit when
   one fits well, a short description ("red can, 12 cm tall, front left");
4. **the one the person meant**, from a spoken phrase ("the blue cube", "the tall one", "the one left
   of the cup"), or "I'm not sure which: the red can or the red cup?";
5. **a closer look** from the wrist camera just before the grasp, to fix the last centimetre.

No item list and no place config anywhere (generality rule). The A0 tape measurements are only the
answer key for tests.

## What we're working with

| Sensor | Size | Notes |
|---|---|---|
| Head colour | 640 x 400, ~92° wide | Our main eye. A 6.6 cm can at 1 m is only ~20 px wide. |
| Head depth | 640 x 400 Z16, not registered to colour (2.4 cm apart) | Within ~5 mm at 0.8-1.24 m (A0). Holes on shiny/clear things. |
| Wrist colour (L/R) | 1280 x 1056, wide lens | No depth on our robot. Close and sharp: good for the last look. |
| Lidars | Mid-360 x 2 | Not used for the table (too sparse at this range). |

Code already there: `roplay/perception/camera.py` (camera poses from our FK, depth → points,
projection, `depth_in_color`), `scripts/see_table.py` (table plane, robot mask from the twin,
unnamed clusters, round-item centre fix), `PerceivedObject` in `storage/schemas.py`,
`TabletopMeas` in `sim/tabletop.py` (the scene the rehearsal builds from).

## The pipeline

Two layers, kept apart on purpose:
- **Scene layer (geometry only):** what the space is like. A coloured point cloud in `base_link`,
  the robot cut out, the support surfaces (table plane and edges), and an occupancy grid (what space
  is filled). It says *where there is stuff*, never *what* the stuff is. It makes no objects.
- **Object layer (geometry + semantics fused):** what is in the space. 2-D masks and words from the
  segmenter and the VLM are lifted into 3-D through the point cloud and matched against the scene
  layer's raised regions. Every object (the bin included) is born here, with an identity, physical
  guesses and a measured state.

One safety rule ties them together: **filled space that no object explains stays an obstacle.**
It is never picked, never named, but always avoided in rehearsal. So a thing no model can see still
can't be hit.

```
fresh capture ─► 1 scene layer ─────► point cloud, table plane + edges, occupancy, raised regions
 (frames+joints)   (geometry)                                   │
               ─► 2 semantics ──► 2-D masks + words ──► 3 fuse (lift masks into 3-D, match regions)
                   SAM 3, VLM                                   │
                                        4 object model: identity + physical priors + state
                                          (points → completed shape → mesh for the twin)
                                                                │
                                        5 pick the one meant ◄──┤ (phrase)
                                        6 wrist refine ◄────────┤ (before grasp)
                                        7 check after; touch updates the priors (width, mass)
```

### 0. Capture (fresh every time)
- Head colour + depth + all joints, timestamps matched. **A new capture before every real attempt**;
  never a scene from before the last try (an item can move ~8 cm when a grasp slips).
- Depth: take ~5 frames (~0.17 s) and keep the per-pixel median: less noise, fewer holes, the scene
  is still.
- **Look pose:** tilt the head down so the table fills more of the image (more pixels per item).
  It's a robot fact (one head joint value), not a place fact. **The hands stay clear of the work
  area** (arms tucked or raised): an item under or behind a hand can't be seen, and the hand
  cut-out (a capsule from flange to past the fingertips, 8 cm radius) removes anything within
  reach of the fingers. Found in the twin: with the arms where the real snapshot had them, the
  random tables' items were hidden or knocked over.
- **Settle first:** after the head moves, wait until its joint speed has been ~0 for 100 ms before
  the 5 frames, or the twin-rendered robot cut-out won't line up with what the camera saw.
- **Higher-res colour:** the head also publishes a 1920 x 1536 stereo pair with a factory mount.
  If its calibration holds against depth (check like A0's camera → base), run the segmenter on
  that crop instead of the 640 x 400 one: a can goes from ~20 px to ~60 px. Scaling up the
  640 x 400 crop adds no real detail. The stereo pair could also give a second depth source later.

### 1. Scene layer (geometry only; numpy/scipy, prototype in `see_table.py`)
- **Point cloud:** median depth → points in `base_link`, each with its colour (depth aligned to
  colour). This is the one 3-D record of the look; everything else reads from it.
- **Robot cut out (self-filter, `eyes/self_filter.py`):** built from the robot model alone, so a new
  gripper or hand only needs its model. Each body's geometry becomes a padded voxel set in its own
  frame (once, ~2 s); each look tests the cloud against every body at its FK pose (~0.24 s, was
  0.47 s for the twin render). Driven joints with no reading (the fingers: the saved joints don't
  have them) are swept over their range with their mimic followers (URDF `<mimic>` = MuJoCo joint
  equalities), so the cut-out is their swept volume; with a reading it's exact. Pad 3 cm: real
  forearm slivers sat 1.5-3 cm off the URDF surface (covers, cables, sag). Plus a flying-pixel
  filter (depth pixels on a depth jump, mid-air between an edge and what's behind it).
  **To do (arm session's capture code):** record the gripper readings with every look, so the cut is
  exact and items next to the fingers aren't lost.
- **Support surfaces:** a list, not one table: `support_surfaces: list[SupportSurface]`, each with
  its plane, outline polygon and height. Demo 1 fills `[0]` with the largest horizontal plane
  0.4-1.2 m above the floor (histogram today → RANSAC + refine on the inliers), edges from the
  inlier outline. Shelves and the floor (demo 2, laundry) are more entries of the same kind. Test:
  height within 1 cm of the answer key.
- **Occupancy behind an interface:** `SceneMap` with `update_view(cloud, camera_pose)`,
  `is_occupied(points)`, `obstacles_for_twin()`. Demo 1: a 1 cm voxel grid from one head view.
  This is what rehearsal treats as "can't pass through" unless an object explains it.
- **Raised regions:** points 1-45 cm above the plane, joined into connected regions (done as
  "clusters"). These are *candidates*, not objects: one region may be two touching items, one item
  may show as two regions. The object layer decides.
- **Not here:** the bin and the items. The bin is an object like any other (step 3), found by name
  and then checked against the geometry (a rim with a lower inside) to get its drop opening.
- Format choice: a plain point cloud + planes + voxel grid is enough while the robot stands still
  and looks from one place. When we merge several views (head moves, demo 2 driving), nvblox
  (NVIDIA's GPU TSDF/ESDF mapping, runs on Jetson) goes behind the same `SceneMap` interface, so
  the brain and the motion code don't change.

### 2. Semantics: SAM 3 (open-vocabulary segmentation)
- **Model: SAM 3** (Meta, Nov 2025). A text phrase in, every matching instance's mask + score out,
  in one model; it also tracks in video (used by Track B). The SAM License allows commercial use
  (conditions: pass the licence on, credit it, no military/weapons use, no ITAR) — fine for us, but
  note it for the legal read next to the teacher-plan question.
- **Crop:** run it on the support surface's crop (its outline projected into colour, plus a
  margin), from the HD stereo image if calibrated (step 0), else the 640 x 400 colour image.
- **Two uses, two kinds of prompt:**
  - *on `look()`: geometry prompts, no text.* Each raised region's 2-D box (and centre point) is a
    prompt; SAM 3 returns that region's clean outline. One image encoding, cheap per region. No
    generic "object" text prompt and no loop over category words. A region whose footprint is too
    big or two-humped for one item (touching items) gets a point prompt on each hump, so it splits.
  - *on `find(phrase)`: text.* The person's phrase ("blue cube") → masks + scores, on the image
    encoding already made by `look()`.
- **Speed on the Thor:** community TensorRT builds report ~126 ms per 4K image on Thor (from 1.7 s in
  PyTorch); a table crop is smaller. Target: ≤ 150 ms per prompt with Gemma, voice and the robot's
  own camera AI also running. **Measure this first** (roadmap open question 3).
- **Mac development:** an MLX port of SAM 3 exists, so we can work on the saved A0 frames offline.
- **Fallbacks if SAM 3 is over budget under load:**
  - for `look()` outlines (region box prompts): SAM 2 / EfficientSAM-class models (Apache), which do
    box → mask fast; or RF-DETR-Seg (Apache) trained on SAM 3 auto-labels as a class-agnostic
    "thing" segmenter;
  - for `find(phrase)`: it must stay open-vocabulary, so a detector fine-tuned on our items is not
    enough on its own (it breaks the new-items test). Fall back to Grounding DINO boxes + SAM 2,
    or to Gemma set-of-marks over the `look()` masks.
  - YOLOE is fast and open-vocab but AGPL: avoid in robot code.

### 3. Fuse: 2-D semantics lifted into the 3-D scene
- Each SAM 3 mask picks out its points from the cloud (erode the mask 2-3 px first so edge pixels,
  which jump to the background, don't get in).
- Match the lifted masks to the raised regions by shared points:
  - mask ⊂ one region → an object;
  - several masks in one region → touching items, split by the masks;
  - one mask over several regions → one item seen in pieces (a handle, an occlusion), joined;
  - mask with no raised points → flat or clear item: place it by casting the mask's bottom edge onto
    the table plane (clear cups, shiny cans with depth holes); drop it if it's a sticker or a
    reflection (no height in depth *and* the VLM says flat);
  - raised region with no mask → stays in the scene layer as an obstacle; if the person points at it
    ("the black thing"), a targeted SAM 3 prompt or the VLM can promote it to an object.
- Stable ids (`obj_0`...), matched to the last look by position, so the brain's ids stay the same
  while nothing moves.

### 4. The object model: identity, physical guesses, measured state
Each object carries three kinds of information, from different sources:

| Part | What | From |
|---|---|---|
| **Identity** | label ("soda can"), description ("red can, front left"), category | **One** batched Gemma 4 set-of-marks call per look for all new objects (JSON keyed by id), or colour + size from geometry if that's too slow; the person's phrase when `find` matched it |
| **Priors** (guesses) | rigid / deformable / articulated (`fixed / hinged / sliding / deformable`); material; mass range; fragile / crushable; transparent / shiny (trust depth less); likely full or empty | Gemma 4 vision, **only for the object chosen to pick** (one call, A2-Full); cached by id |
| **Parts** (optional) | named parts with points: `rim`, `handle`, `corner` | shape fit (rim of a cylinder), later Track B keypoints / VLM pointing |
| **State** (measured) | pose, size, points, completed shape, mesh | the point cloud (geometry), never the VLM |
| **Learned by touch** | true width (where the fingers stalled), mass (lift effort), slipped or not | the gripper and arm during the pick; overrides the priors |

Priors set how we handle it: grip step size and stop effort (an empty can crushes at 6 mm of
squeeze), lift speed, mass and friction in the twin, and whether a deformable thing (sock roll,
cloth) gets a different grip. The model guesses; the measurement always wins where both exist.

**Points vs meshes (both, for different jobs):**
- **Points are the truth.** They're what the sensor measured, and they're what grasp sampling uses
  (finger contacts land on real surface, not on a smoothed guess).
- **The mesh is derived from the points, for the twin.** MuJoCo needs a solid to collide with, so
  every object gets one for rehearsal. Building it:
  1. *Complete the back half* (depth only sees the front): a good cylinder or box fit → the
     primitive itself (rms < ~4 mm; front surface + radius fixes the centre by ~1 cm); round but
     odd → mirror the points about the fitted axis; anything else → extrude the visible surface down
     to the table along the camera rays (too big rather than too small: safe for collision).
  2. *Make it collidable:* MuJoCo collides a mesh as its convex hull, so a convex item gets its hull.
     The bin is 5 boxes (floor + 4 walls) from its rim and inside depth: < 1 ms, clean contacts.
     Other concave items (a mug with a handle) get a convex decomposition (CoACD) in A2-Full;
     until then, their hull (too big, so safe).
  - `shape = "points"` is a first-class path all the way to the twin: an odd or deformable item
    never needs a cylinder or box fit to be rehearsed.
  3. Later, for new items worth the time: an image-to-3-D model (SAM 3D Objects) gives a full shape
     from one view, but it takes ~10 s per object today: fine to run once per new item while the
     robot talks, not every look.
- **What goes out:** `PerceivedObject` (pose, extents, shape, confidence, label) plus, held by
  perception under the object's id: points, mesh, priors, description.

### 5. Pick the one meant (phrase → object)
In order, cheapest first:
1. **SAM 3 on the phrase** ("blue cube", "red can"). One clear match → done.
2. **Geometry words** handled in code: tallest / shortest / biggest / smallest / nearest / leftmost /
   rightmost come from the points, no model.
3. **Relations and anything else** ("left of the cup", "the one I just put down"): **Gemma 4 vision**
   (same model the brain uses) gets the table crop with numbered marks drawn on each object
   (set-of-marks) plus the phrase, and answers with a number. Gemma 4 also returns boxes on a
   1000 x 1000 grid if we need them. Needs Edge-LLM to accept images on the Thor (to check).
4. **Two or more equally good →** the brain asks ("the red can or the red cup?"). Never guess
   between close scores.

### 6. Wrist refine (before the grasp; A3)
- At the pre-grasp pose (hand ~15 cm above/beside the item), the wrist camera sees it large and
  sharp. SAM 3 with the head's box projected into the wrist image as a box prompt → mask.
- No wrist depth. Use the wrist view from above for **x/y centring** and **apparent width at the
  item's known height** (the height comes from head depth). Casting the whole silhouette onto the
  table plane would be wrong for tall items (parallax: the top of a 20 cm bottle lands far from
  its base). Width → step-close start width.
- If it moved more than ~2 cm from the head's estimate: stop, look again with the head, re-plan.

### 7. Check after
- After the grasp: fingers stalled at a width > 0 (gripper) **and** the object is gone from the table
  in a new head look. After the drop: a new thing inside the bin's rim.
- These checks are the automatic success/fail label for every run (see Data below).

## Speed budget (on the Thor, everything else running)

| Step | Target |
|---|---|
| Capture (5 depth frames) | 0.2 s |
| Geometry incl. twin render for the robot mask | 0.2 s |
| SAM 3, one image encoding + a box prompt per raised region | 0.3 s |
| Gemma set-of-marks labels (one batched call; can come back after the look, while the robot talks) | ≤ 1 s, off the critical path |
| Fuse + shape fits | 0.1 s |
| **look() total** | **≤ 1 s** |
| find(phrase) with SAM 3 only | ≤ 0.2 s (the image encoding is reused from look) |
| find(phrase) needing Gemma vision | ≤ 1 s |
| Wrist refine | ≤ 0.3 s |

## How it plugs into everything else

### Code shape
New package `roplay/perception/eyes/` (runs on the Thor; works on saved frames on the Mac):
```python
eyes = Eyes(profile, segmenter=Sam3(...))
view = eyes.look()                    # fresh capture -> View (table, bin, objects, masks, frames)
hits = eyes.find(view, "the red can") # [(object_id, score, why)], best first
obj  = eyes.refine(view, oid, wrist_frame)   # better centre/width before the grasp
scene = view.to_scene()               # support surfaces + objects + SceneMap obstacles: what the
                                      # rehearsal and RealG2's mirror build from (TabletopMeas today)
view.save(dir)                        # frames, joints, masks, objects, timings (for tests, console, data)
```
`scripts/see_table.py` becomes a thin wrapper that prints and draws a `View`.

### Brain (orchestrator) and voice
- Voice turns speech into text → the brain (Gemma) decides → calls tools. Vision never hears audio.
- `look(place)` returns a receipt the LLM reads: `Seen: obj_0 red can (12 cm), obj_1 white cup,
  obj_2 unknown small thing, bin at right.`; the objects go into `WorldState.see()` as today.
- Tools take the person's words, not our ids: `pick(target="the tall one")`. The skills backend
  calls `eyes.find`; one clear hit → pick; a tie → a failed receipt naming the candidates, so the
  brain asks the person. `WorldState.resolve` (word matching on labels) stays as the fast path for
  ids it already knows.
- **Where names come from without an item list:** for the receipt, Gemma 4 vision captions the
  numbered crops in one call (or colour + size from geometry if that's too slow); for picking, the
  person's own words go straight to SAM 3. Nothing is matched against a list of our items.
- A change of mind ("no, the can") halts the arm through the motion gate as today (vision isn't in
  that path), then `find` runs on the last view, which costs ~0.2 s.

### Grasping and rehearsal (the arm session's side; agree the hand-over)
- Today: `pick_place.py <scene.yaml> <item>` with a tape-measured scene. Next:
  `pick_place.py --see "<phrase>"` → `eyes.look()` → `find` → `view.to_scene()` → rehearse → run.
  A fresh look is taken before every attempt.
- **Error margin:** camera → base is ~1 cm and depth ~5 mm, so the grasp must absorb ≥ 1.5 cm of
  centre error. The pre-grasp opening is checked per item: (12 cm max opening − item width) / 2
  ≥ 1.5 cm, else the item needs the wrist refine first (A2-Full) or is refused as too wide.
- `TabletopMeas.ItemMeas` gets `shape: "mesh"` with the mesh (convex parts) and the raw points by
  reference, plus mass/friction from the priors, so the twin rehearses with the real outline and
  other items become real obstacles. Unexplained occupancy goes in as static boxes (obstacles).
  Primitive fits keep today's grip path (`stance.pick_options`) working unchanged.
- **Points-based grips** (roadmap point 5, A3): pinch candidates sampled on the object's points from
  the OmniPicker's 12 cm max opening and finger size, top-down and side, scored by how well the
  surfaces face each other, then rehearsed. GraspGen's released models cover Franka, Robotiq 2F-140
  and suction only; GraspGen-X (other grippers) is worth a look later, not a dependency.
- The refined width from step 6 sets the step-close start width (closes from ~2 mm inside).

### Console (A5)
`view.save()` writes what the console draws: the colour frame with the table edge, numbered masks,
the chosen object and its grip; the twin's rebuilt scene next to it. The robot sends the saved data;
the laptop draws (console rule).

### Track B (Vid2Sim)
- Same object contract both ways: a skill's keypoints (a cup's rim, a pipe's end) are found on the
  live object by vision. For cylinders and boxes they follow from the shape fit (rim = top circle).
  For odd shapes this needs object pose tracking (FoundationPose / Any6D, model-free from one RGB-D
  view): later, only if a V2 skill needs it.
- SAM 3's video tracking is the shared tool for object masks in the human videos, so Track B and
  the eyes use the same segmenter and the same mask format.

### Data (start now)
Every `look`, `find` and attempt is saved: frames, joints, masks, objects, the phrase, the choice,
the timings, and the after-check result (step 7). **Done 2026-12-01:** `eyes/record.py`:
`save_look(ov, phrase=, hits=, chosen=, meta=)` writes `$ROPLAY_DATA/looks/<time>_<tag>/` (head
colour + depth + joints in the snapshot layout, so a saved look replays through `build_scene`;
`masks.npz`; `look.json` with surfaces, regions, objects, bin, timings, phrase, hits, choice) and
`add_result(d, ...)` merges what happened next into `result.json`. The twin harness and the grader
save every look they make. To wire on the robot: call `save_look` in the arm session's `--see` path
and `add_result` after the rehearsal and the real run. That gives:
- the A2/A3 test sets grow by themselves (answer keys added by hand for a subset);
- labelled examples to fine-tune a fast detector on our items later if SAM 3 is slow;
- grasp outcomes paired with the perceived points (for a learned grip scorer when training resumes).
Format: one folder per look (images + `view.json`), easy to convert to a LeRobot-style dataset later.

## Hard cases and what handles them

| Case | Handled by |
|---|---|
| Small items (20 px) | Head tilt + crop from the HD stereo image; wrist refine |
| Touching items | A point prompt per hump in the region, so SAM 3 masks split what one depth region merges |
| Clear cup, shiny can (depth holes) | Footprint from the mask's bottom edge on the table plane; wrist look; later a depth-completion model if needed |
| Odd shapes (dog toy, car part) | Stay as points/hull; points-based grips |
| Items no model can name | Still a geometry thing; the person can say "the small black thing" (SAM 3 / Gemma) |
| The robot's own arms in view | Twin-rendered robot mask |
| Lighting changes | Geometry doesn't care; SAM 3 is robust; test sets include different times of day |
| Two of the same | Ask, or use geometry words ("the left one") |

## Steps and tests

Two stages. **A2-MVP** (steps 1-5) is the least that lets A4 run end to end (voice → Gemma → eyes →
pick to bin on the robot). **A2-Full** (steps 6-8 plus the items below) goes on after 5-10 real
pick-to-bin passes:
- Gemma physical priors for the chosen object + touch overrides (stall width, lift effort);
- wrist x/y + width refine before the fingers close;
- CoACD for odd concave items;
- background refresh while idle (~1-2 Hz) so a `look()` with nothing moved is a ~20 ms cache read.
  It is still a fresh capture, so the fresh-frame rule holds; the capture before a real attempt
  is always new.

**Contracts locked now** (cheap, saves rewrites for demo 2 and laundry): `SceneMap`,
`support_surfaces`, `View.to_scene()`, `PerceivedObject.parts` + `articulation`, `shape="points"`.
`PerceivedObject` is a shared contract with Track B: tell that session before changing it.

1. **Scene layer** — `eyes/scene.py` from `see_table.py`: coloured cloud, robot cut out, RANSAC
   table + edges, occupancy grid, raised regions. *Test:* on the A0 frames, table height within
   1 cm; every item in `truth.yaml` lies inside some raised region; no raised region where there's
   nothing.
   - **Done 2026-12-01** (`roplay/perception/eyes/scene.py`, `scripts/see_scene.py`,
     `tests/test_eyes_scene.py`, 14 tests):
     - tape: can front face 7.5 / 29.8 / 50.2 cm past the edge vs 8 / 30 / 50 (≤ 5 mm), width
       6.2-6.7 cm vs 6.6, the edge the same from all three looks;
     - table height 77.3 cm vs 76 by tape (the A0 carpet offset, 1.5 cm; depth said 77.5 then);
     - twin: 38 / 38 random tables (height, distance, items, sensor noise): the table within 1 cm,
       every item not under a hand inside a region, no phantom regions;
     - flags: `structure` (the brick wall: rises past 45 cm), `touches_robot` (forearm slivers);
       the bin comes out as several regions (walls), joined later by its mask;
     - ~0.6 s per look on the Mac, ~0.47 s of it the twin render for the robot cut-out (to cut:
       render once per arm pose, or at half size).
2. **SAM 3 on the Thor** — install, TensorRT, crop from the HD stereo if calibrated. *Test:* run
   **at the same time** as Gemma 4 vision on Edge-LLM, voice and the 100 Hz servo loop; log p50/p90
   ms, GPU memory, `prefill.reused_tokens` and the servo loop counters (must stay flat); recall on
   A0 items by name.
   - **2026-12-03, torch first (no TensorRT yet):** `TorchSam3` (eyes/segment.py; transformers 5.24
     `Sam3Model` + `Sam3TrackerModel`, one ViT pass shared by both heads, bf16 on CUDA) behind the same
     three calls; `make_segmenter()` / `ROPLAY_EYES_SEG=torch|mlx`. `scripts/eyes_scene.py --local`
     runs the whole look on the Thor (capture_view here, Edge-LLM for words via `ChatVlm.check()`:
     images -> set-of-marks, text only -> `choose_text`, down -> no VLM). Weights: `facebook/sam3` is
     gated; `scripts/sam3_mlx_to_hf.py` rebuilds the same checkpoint from `mlx-community/sam3-bf16`.
   - Parity vs MlxSam3 on the 18 `a1/live*` looks (`scripts/eyes_seg_parity.py`, torch on mps):
     text masks IoU 0.976 (98 % >= 0.9); box-prompt masks only 0.44: the MLX port's tracker differs
     from the reference (no high-res skip features, dense position grid half a cell off), torch is
     the reference and never returns an empty mask (MLX: 74 / 403). What matters is the same: "the
     can" picks the same item on all 10 tape scenes (centre vs tape 1.4-8.5 mm torch, 0.6-6.5 MLX),
     bins within the same mm. Mac speed: look_objects 4.5 s torch-mps vs 3.4 s MLX.
3. **Fuse + object model** — masks lifted and matched to regions, ids, the bin with its opening,
   priors from Gemma, shape completion, twin meshes. *Test:* item centre within 1 cm at 0.8 m against
   `truth.yaml`; size within 1 cm; the bin found and its opening within 2 cm; the rehearsal runs on
   the meshes.
   - **Done on the Mac 2026-12-01** (`eyes/segment.py`, `eyes/objects.py`, `scripts/see_objects.py`,
     `tests/test_eyes_objects.py`; Gemma priors and meshes in the twin still to do):
     - segmenter interface with two engines: `MlxSam3` (SAM 3 8-bit via mlx-vlm, Mac, in its own
       venv `~/.venvs/roplay-eyes`) and `ProjectionSegmenter` (no model; twin tests). The Thor's
       TensorRT engine goes behind the same three calls (`encode`, `boxes`, `text`);
     - one image encoding per look (~1.15 s on this Mac), then a box prompt per region (~10 ms
       each); the port's units: boxes 0..1 of the image, points in 72-cell feature-grid units;
     - lifting = mask ∩ the regions it covers; masks that agree are merged (the bin's walls -> one
       bin); a named mask over raised points no object owns becomes an object (the white cup in
       the laptop clutter), and one inside a much bigger object is carved out of it;
     - shapes: cylinder radius from the silhouette (+1 depth pixel per edge, the flying-pixel
       filter's loss), centre by least squares; cylinder vs box by the footprint's squareness (a
       round top fills ~0.79 of its rectangle, a box ~1); box size from trimmed percentiles; else
       points, extruded to the surface;
     - real looks vs tape: the red can's front face 7.9 / 30.0 / 50.5 cm (tape 8 / 30 / 50), found
       by name at 0.93-0.94; the bin found ("container" 0.84 beats "bin" 0.31, so both words, plus
       a hollow check) at 37 x 28 x 14 cm, (1.06, -0.35);
     - twin: every item on 6 random tables found with its shape, centre < 1.2 cm, height < 1.2 cm,
       and the hand-over builds the rehearsal's MuJoCo scene.
   - Bugs found on the way: scipy's binary closing erodes the grid's border (every surface and
     region lost its first 2 cm rows; the twin table its front 4 cm); the RANSAC plane can tilt
     enough to drop one end of a surface (select-refit twice).
   - **Near edge out of view:** when the table's near edge is below the view or behind the arms
     (`near_edge_seen = False`), the hand-over puts the edge at the chassis front (from the model,
     0.382 m): too much table, never too little. On `live2` (robot close to the table) this is the
     case: if the arm's start pose has forearms below table height near the robot, the rehearsal
     will refuse; tilt the head down further or check with the arm session.
   - **Look pose: head pitch 0.45 rad** (`eyes/twin.py: LOOK_HEAD_PITCH`; the snapshot's 0.346
     put the near edge on the image's last rows: unseen on 4 of 6 twin tables, and the chassis
     fallback then put the forearm through the table in every rehearsal). At 0.45 the edge is seen
     on every twin table, within 2 mm, and the view still reaches 1.7 m. Not yet tried on the robot.
   - **Things on the floor** are now regions and objects too (a bin standing there); each object
     stands on its own surface (`surface_z`); the hand-over keeps floor things out of the items. A
     floor bin beside the table's near corner is mostly below the view (rim only): it needs a head
     turn (todo).
   - **Partly hidden objects** are flagged (`occluded_by`: a nearer object's outline meets theirs).
     A can half behind a bottle read 21 mm narrow and 12 mm off: its size is a lower bound.
   - **People** (SAM 3 "person" 0.91-0.98, "hand" 0.6-0.9): parts of a person are dropped as objects
     (they stay obstacles) and what a hand touches is `held`: seen, never offered by `find`.
   - **Cylinder width:** the twin reads cans ~5 mm narrow with the tuned 1-pixel edge give-back
     (geometry says ~1.5 px: the flying-pixel filter's pixel plus half a pixel to the true edge).
     The real camera loses more up close and less far out (3.7 px a side at 0.84 m, ~0 at 1.15 m),
     so 1.5 px broke the real snaps; 1.0 stays. **Data ask:** one can taped at 5-6 distances
     (0.7-1.3 m) to calibrate the edge loss against range.
4. **find(phrase)** — SAM 3 → geometry words → Gemma set-of-marks → ask. *Test:* ≥ 9 / 10 phrases
   right on a written phrase list (names, colours, "tall", "left of"), ties asked, never guessed.
   - **Partly done:** SAM 3 text on the look's encoding (~0.33 s on the Mac), geometry words in code
     (tallest / smallest / leftmost / nearest... over things a hand could hold: a side ≤ the widest
     opening), ties returned for the brain to ask. Relations ("left of the cup") return "needs the
     VLM": Gemma set-of-marks waits on step 2 (Edge-LLM images on the Thor).
   - **Answer key** `data/robot/items_1130/answers.yaml` (DRAFT by Claude, 2026-12-01: needs a
     person's check, see its `check:` notes): 30 frames, items by pixel, 213 phrases (names, colours,
     asks, absent things, geometry words, relations, items in a hand). Graded by
     `scripts/grade_eyes.py` (eyes venv; `--save` keeps every look). First grade, SAM 3 text only:
     **90 / 183** (relations and held scored apart):
     - names 69 / 133: cans, cups, cubes found; **SAM 3 gives nothing at all for "mushroom",
       "socks", "pipe", "black car part"** (bf16 the same as 8-bit: its presence head says the
       concept isn't there), while "toy" (0.36), "roll" (0.51), "rod" (0.67) find the same objects.
       The geometry has every one of them: naming odd items is the VLM's job (set-of-marks, next);
     - geometry words 6 / 23: "the tallest one" etc. also weigh the laptop pile, the power box at
       the back and the person's things. **Decision needed:** which things count (the whole table,
       what the arms reach, or a marked work area). Note most items in these frames sit at
       x 1.0-1.28 m, beyond the arms' reach from where the robot stands (reach maps: ~0.98 m);
     - absent 7 / 15 (the red can in the laptop pile counts as there); asks 8 / 13; held 9 / 10.
   - **Gemma set-of-marks, 2026-12-01** (`eyes/vlm.py`; Gemma 4 26B-A4B QAT 4-bit on the Mac via mlx-vlm,
     ~6-8 s a call): the objects numbered on an upscaled crop, Gemma answers in numbers. Grade:
     SAM 3 alone 93 / 183; **SAM 3 then Gemma when SAM 3 finds nothing: 115 / 183** (the mushroom,
     4 / 15 relations); Gemma for every name: 107 (lists every can for "the coke"). Still wrong:
     socks never found, pipe / car part tie, absent things get a nearby pick (3 / 15). Left there:
     good enough to build on; the demo decides what to fix next.
5. **Hand-over to the arm** — `View.to_scene()` with mesh / points items and the 5-box bin;
   `pick_place --see`. *Test:* the
   rehearsal passes on a live look with no scene file; A1's 5-spot can test run from the eyes
   scores the same as from the tape.
   - **Twin end to end, 2026-12-01** (`eyes/twin.py`, `scripts/twin_eyes.py`, `tests/test_eyes_loop.py`):
     look (arms tucked, head 0.45) -> eyes -> find("the <colour> <kind>") -> three rehearsals per
     table: on the twin's truth, on what the eyes measured, and the twin as the real world with the
     arm working from the eyes' numbers. `TwinSegmenter` stands in for SAM 3 (MuJoCo segmentation).
     - the arm session's 11 measured scenes (`a1/live*/scene.yaml`): right item 11 / 11, centre
       2.0-3.5 mm; **end to end 7-8 / 7-8** where the truth passes; where the truth fails, the
       eyes' scene fails the same way (same reason, same miss to ~1 mm);
     - 30 demo-like random tables (`demo_tabletop`: items 0.68-0.88 m, bin on the table): right
       item 30 / 30, centre 2.0-3.9 mm (one hidden can 11.6 mm, flagged); end to end 6 / 6 of the
       tables the arm can do. The arm passes only 6 of 30 (bin out of reach on the left, no path,
       home moves): the arm's numbers, not the eyes';
     - for the arm session: the move home can land on another arm shape over mm-level scene
       differences (seed 3: pick and drop done, home failed on the eyes' scene only); the truth
       rehearsal of `live11` passed once and failed once with nothing changed.
   - **On the robot, 2026-12-01: `scripts/eyes_scene.py --grab "<phrase>"`** (eyes venv, Mac): a fresh
     head frame from the Thor (capture_view, read-only), the eyes + find (+ Gemma), the look saved,
     `scene.yaml` + the chosen item for `pick_place` (`--push` copies it to the Thor); a tie or
     nothing exits 2 (ask). First live look (two cups, bin, clutter): "the red can" -> nothing (right:
     none there); "the cup" -> obj_3, rehearsal PASS (pick, bin). Fixed on the way: a SAM 3 mask
     with a speck 89 cm away stretched a cable into an 89 cm item (footprints use the mask's main
     piece); things on the next table went in as floating items (dropped past the table's edges).
6. **Save everything + console overlay.** *Test:* each attempt leaves a folder the console can
   replay.
7. **Wrist refine + after-checks** (with A3). *Test:* centre error at grasp time ≤ 5 mm; the
   after-check agrees with a person watching on ≥ 95 % of attempts.
8. **New items** — the held-out items, a different table. *Test:* the step 3-4 numbers hold with no
   change to code or config.

## Open questions
1. Does our Edge-LLM 0.12 Gemma 4 26B-A4B build include the compiled vision encoder, and does an
   image request evict the brain's cached system-prompt prefix (`prefill.reused_tokens` must stay
   > 0)? Set-of-marks calls go as separate requests, never into the brain's conversation. If there's
   no vision: a small VLM beside it, or geometry + SAM 3 only for demo 1.
2. Is the 1920 x 1536 head stereo calibrated well enough against depth to crop from it?
3. SAM 3 speed beside everything else on the Thor (measured in step 2) decides the fallback.
4. Which head tilt for the look pose, and is the bin still in view at that tilt? Twin: 0.45 rad
   sees the near edge and a bin on the table; try it on the robot.
6. For "the tallest one" / "the leftmost one": which things count? The whole table, what the arms
   reach from here, or a work area marked by the person (console)?
5. Who owns the scene format changes (mesh / points items, 5-box bin): agree with the arm session
   before step 5.
