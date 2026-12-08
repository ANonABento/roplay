# Vid2Sim (Track B): contract, pipeline, skill-fixing loop

Goal (roadmap Track B): a skill made from a human video beats what the shape-only planner can do
(an item picked *the right way*, or a placement with a rule) and still works on the robot. The
video gives the *what* (which part of the item, from which side, how it moves after, how it ends);
the gripper's contact comes from the twin and the robot's own logged grips, never from the hand.

Code: `roplay/vid2sim/` (contract, draft maker, twin runner), `scripts/vid2sim/` (DexYCB runner,
summary, twin comparison), `configs/skill_drafts/` (drafts, kept out of `configs/skills/` so no other
session's bench picks them up), `tests/test_vid2sim.py`.

**Status 2026-12-02 (first milestone):**
- V1: contract written (below) and checked by code; the 8 hand-written packages and a hand-made
  video-style draft load; the draft runs in the twin (8 / 14 cans vs 10 / 14 shape-only).
- V2: a video -> draft pipeline runs on DexYCB (real RGB-D clips with ground truth). With the
  dataset's hand joints, the draft's contact keypoints land within 2 cm of where the fingers really
  were on 44 / 46 standing cans (median 0.4-0.5 cm) and 20 / 31 standing mugs; with our own perception
  (SAM 3 + MediaPipe) the item and the moment are right but the fingertips are ~4 cm off, so 0 / 40
  soup-can and 2 / 40 mug clips meet the 2 cm bar. The hand tracker is the thing to replace next.
- A soup-can draft from a real clip runs end to end in the twin; a mug draft keeps the grip square
  to the handle. Neither beats the shape-only planner yet (that is V3's job, and the mug needs mesh
  items in the twin).
- V3: designed below, not built.

**Status, milestone 2 (same day, later; details in its section):**
- Quest path on HOT3D (dataset hand tracks + object poses as stand-ins): 22 picks found in 63 Quest 3
  clips, all drafts meet the contract; contacts both <= 2 cm in 10 / 21 (8 / 21 with Quest-like noise),
  the misses are items that are neither round nor box-like (the item mesh is the fix).
- Hand trackers on DexYCB standing cans: SAM 3D Body 12 / 32 within 2 cm (median 1.8 cm) vs MediaPipe
  0 / 32 (3.5 cm). Better, but not "most clips": the precise path is the Quest's own joints.
- Colour-only (Ray-Ban stand-in) on the same HOT3D clips: keeps which item and its shape class; contacts
  (0 / 18 within 5 cm), side, lift and upright don't survive.
- Mesh items run in the twin (YCB mug, convex parts). The mug draft closes square to the handle in
  every grip it makes and never slips (11 / 11), shape-only slips 9 of 24, but the draft reaches too
  few handle turns.
- V3 gate (`regress.py`) and plain search (`search.py`) built: all four broken fry-carton packages
  recover to the original rate (9 / 20; 8 / 20 for the wrong size). The mug draft needs a structural edit.
- The Thor was not used: SSH to it is blocked by the permission settings on this machine.

**Status, milestone 3 (evening):**
- Direction: Ray-Ban glasses only; takes give the *what*, the twin gives the gripper's *how*.
- Structural proposer behind the gate: mug draft 8 -> 13 / 20 (shape-only 8 / 20, same state), soda
  cup 9 -> 11 / 20, burger box unchanged at 0 / 20 (picked 20 / 20 with an edit, but the drop into the
  bin fails). Proposals were written by this Claude session into files: no API key on this machine,
  so API time and cost aren't measured yet.
- Item meshes in drafts: HOT3D contacts within 2 cm 9 -> 17 / 21, DexYCB mug 20 -> 36 / 40, mug
  "right way" 4 -> 31 / 39.
- Coarse "what" drafts expand into working grasps (mug 9 / 20, can 8 / 14, vs fine drafts 8 / 20, 9 / 14).
- One glasses camera (HOT3D Aria RGB) gets the side about half the time, not the part (0 / 16);
  votes across takes don't fix it because people take the same item in different ways.
- Qwen3-VL-8B as stage 1: finds picks (32 / 35) and grasp times (0.12 s), names items fairly
  (16 / 20 DexYCB), cuts a 20 s recording into the right 3 takes, but calls a pick in 57 / 65 clips
  without one (22 / 65 with a stricter prompt, at a recall cost): it can't be the success filter.

## V1. The contract: what a video draft fills

A draft is a SkillPackage 1.2 (`roplay/storage/schemas.py`, unchanged). `check_draft(skill)` in
`roplay/vid2sim/contract.py` returns the problems (an empty list = meets the contract). What the
runtime reads today: `object_abstraction` (tags for retrieval, primitive + dimensions for `adapt`,
symmetry for `skill_grips`), `keypoints`, `grasps`, `stages` (the lift's `follow` path, the close's
`expect`), `physical_priors.estimated_mass_kg` (the booth scene only). Nothing reads the 1.1 fields
(`contact_and_force_primitives`, `object_trajectory_6dof`, `verified_embodiments`) at run time.

| Field | A draft must | From the video, how |
|---|---|---|
| `skill_id` | `<verb>_<item>_video` (verb in pick / place / slide / drop / push / pour / fold) | the clip's task and the item's name |
| `skill_type`, `schema_version` | `manipulation`, `1.2.0` | fixed |
| `source_metadata.video_uri` | name the clip (`dexycb://subject/seq/camera`, `file://...`); never `handwritten://` | the input |
| `source_metadata.depth_mode` | `rgbd` / `monocular_metric_depth` / `none` | the depth source |
| `source_metadata.clip_window_sec` | the seconds used, end > start | the clip |
| `source_metadata.qa_confidence_score` | 0-1 | hand seen fraction x table-fit inliers x fingertip-to-item distance (0.5 x when the grasp moment was a fallback) |
| `object_abstraction.semantic_tags` | the item's name first, then its head noun | the clip's label |
| `object_abstraction.primitive_type` + `dimensions_m` | `cylinder {radius, height}`, `box {x, y, z}`, or `mesh {x, y, z}` (the bounding box, plus `body_radius`, `body_dx` for a round body with a part sticking out) | fitted to the item's resting points |
| `object_abstraction.symmetry` | `rot_z` (round), `rot_z_90` / `rot_z_180` (square / long box), `none` (a part sticks out) | from the fit |
| `physical_priors` | mass > 0, `prior_source: "vid2sim:<how>"` | a default guess; the video can't weigh it |
| `keypoints` | >= 2; each within 1 cm of the fitted surface (inside the bounding box for a mesh); each with a `desc` saying which part of the item it is. Video drafts write `contact_thumb`, `contact_finger` (where the person's fingers were: the *what*), `pad_a`, `pad_b` (where the gripper's pads go), `top_center`, `bottom_center` | fingertips at the grasp, moved onto the item; pads = the opposite pair along the contacts' line |
| `grasps` | >= 1 pinch naming the 2 pad keypoints; `approach_obj_frame` a unit vector, horizontal for a side grasp (the heading; the tilt goes in `tilt_deg`, as in the hand-written packages), straight down from above; contacts no wider than the gripper (120 mm). Non-round items also get `video_other_side` (same pads, the opposite heading) | the palm's path before the grasp, made perpendicular to the pad line |
| `stages` | pick: `approach`, `close` (`expect.holding: true`), `lift` with a `follow` constraint that goes up; `upright` when the item stayed upright | the item's track after the grasp |
| `object_trajectory_6dof` | >= 2 waypoints, increasing t | the item's track (object axes, from the grasp) |
| `verified_embodiments` | **empty** | only the twin loop (V3) writes it, with `source: "twin"` |
| `contact_and_force_primitives` | may be empty | the 1.1 field; nothing reads it |

Frame (unchanged from 1.2): origin at the bottom centre of the item as it rests (for a `mesh`, the
bounding box's centre), z up, x / y along its own sizes. For a round body with a part sticking
out (a mug), x points at the part.

Each draft has an evidence file next to it (`<id>.evidence.json`): the moments found (grasp, start
of the lift), the fingers on the item, fingertip-to-item distances, the fits, the palm path in the
item's frame, the item's lift and tilt, and ground truth when the clip has it. V3 reads it to know
which numbers in a draft are weak.

**Check (2026-12-02).** The 8 hand-written packages load (`load_library()`); the hand-made
video-style draft `configs/skill_drafts/pick_can_handmade_video.json` (contacts 2-3 mm off opposite,
a tilted approach, a lift path that drifts 1 cm, no robot fields) passes `check_draft` and runs in
the twin: `tests/test_vid2sim.py` (7 tests, 17 s) picks a can off demo 1's table with it and drops it in
the bin, touching nothing else. On demo 1's random tables (`scripts/vid2sim_twin_compare.py`, seeds
0-11, 14 cans among other items) it picked 8 / 14 cans vs 10 / 14 for the shape-only planner on the same cans: a
draft runs, but as written from a video it's no better than the shape planner, which is what V3 is for.
The hand-written packages' own twin tests (`tests/test_sim_skills.py`): in the shared
working tree (other sessions mid-edit in `roplay/sim/`) 4 of the 5 failed on 2026-12-02 (fries slip,
then AttributeErrors from an in-progress `roplay/sim/skills.py`); `test_serve_fries_on_the_tray`
passes at the committed HEAD (checked in a clean worktree). `tests/test_skill_adapt.py` and
`tests/test_personas_skills.py` pass.

Changed outside `roplay/vid2sim/`: `roplay/skills/adapt.py` `extents()` now accepts a `mesh`
(its `x, y, z` bounding box), so a mesh draft adapts like a box. One line, no behaviour change for
other primitives.

Open for sign-off by Track A: the draft names (`contact_thumb`, `contact_finger`, `top_center`,
`bottom_center`), and that drafts live in `configs/skill_drafts/` until V3 verifies them.

## V2. Video -> draft, on real data with ground truth (DexYCB)

### Dataset

No phone videos yet, so the pipeline was validated on a public hand-object set with ground truth.

| Set | What | Licence / access | Used? |
|---|---|---|---|
| **DexYCB** (NVlabs, CVPR 2021; release 2021-04-15) | 10 people x 100 clips, 8 RGB-D cameras (RealSense D415, 640x480, 30 fps); a person picks one of 20 YCB items off a table and lifts it; per frame: the item's 6-DoF pose, MANO hand + 21 joints, masks | CC BY-NC 4.0 (research), direct Google Drive download, no registration | **yes**: subject 1 (12 GB, 100 clips x 8 views), models (1.4 GB), calibration |
| HO3D v3 | one RGB-D camera, 10 YCB items, hand + item pose | registration form, research only | no (fewer items, form) |
| ARCTIC | articulated items (scissors, laptop...) | registration, research only | no (not demo 1 items) |
| HOT3D (Meta) | egocentric Aria / Quest 3, 33 items incl. mugs | licence agreement | next: closest to a phone held by a person; not checked in this pass |

DexYCB has demo-1-like items standing on a table (soup can, coffee can, mug, sugar box, mustard
bottle) and both labels we need: where the hand touched (joints + item mesh at its pose) and how
the item moved. Items also lie on their side in about half the clips (101 of 193 drafts), which our
upright-prism shape model doesn't cover (below).

### Pipeline (`roplay/vid2sim/extract.py`, `scripts/vid2sim/dexycb_draft.py`)

Off-the-shelf parts (run on the 5090 in Person A's `~/Workspace/Dae/.venv`, read-only use; our code
and data in `~/Workspace/roplay_v2s/`):
- item masks: **SAM 3** (`facebook/sam3` via transformers 5.22.2, torch 2.11 + cu128), prompted with
  the item's name on every frame; every instance in frame 0 is followed by mask overlap, and the one
  that moves is the item the hand picked (in one clip "mug" scored a pitcher 0.80 over the mug 0.59;
  the pitcher stays put);
- hand: **MediaPipe Hand Landmarker** (mediapipe 1.2.2, `hand_landmarker.task` float16, Apache-2.0):
  21 2-D keypoints + a metric relative 3-D hand, placed in the camera frame by a rigid fit to the
  depth at the palm and knuckle pixels (outliers dropped);
- depth: the clip's RGB-D (D415). A phone video would use MoGe-2 or ViPE (Person A's notes,
  `Dae/docs/perception-models.md`); not tried yet.

The draft maker is pure numpy and takes tracks from any source, so the same code runs on
ground-truth tracks (DexYCB's hand joints + masks) and on our perception; the difference between
the two runs is the perception's error alone. Steps (same for every item, no per-item rules):
1. table plane (RANSAC on depth around the item) -> up; the item's resting points (masks eroded 2 px)
   -> its shape from the side points: round if a circle fits them better than a rectangle, else a
   box; if > 4 % of the side points stick out > 12 mm from the round body, a `mesh` whose x points
   at that part, with no symmetry;
2. the lift starts when the item's lowest *and* highest seen points both rise 1 cm (a hand in front
   of the bottom raises only the lowest seen points);
3. the grasp: the first frame where the thumb and another fingertip are within 2.5 cm of the item
   (its fitted body, so the far side counts too), +0.2 s, capped at the lift; the fingertips go onto
   the item's surface: `contact_thumb`, `contact_finger` (what the person took);
4. the gripper's pads `pad_a`, `pad_b`: a parallel gripper needs its pads opposite each other
   through the item, so the hand's contacts (often a chord, not opposite) become the opposite pair
   along their line at their mean height (on a handle the hand's contacts are kept). Without this
   step every video draft failed in the twin (0 / 14 cans: the pads sat inside the can);
5. the approach: the palm's path over the 0.5 s before the grasp, perpendicular to the pad line;
   from the side up to 60 deg down (the planner's range), `tilt_deg` = seen tilt +-15 deg;
6. after the grasp: the item's path (its centroid) -> the lift's `follow` path (capped at 15 cm);
   its tilt (the palm frame's turn) -> `upright` if under 25 deg;
7. QA score = hand seen fraction x table inliers x exp(-fingertip-to-item / 3 cm). It ranks drafts
   without ground truth: correlation with the contact error -0.71 (GT hands), -0.41 (perception).

### Results

Ground truth only scores: the error of each contact keypoint is its distance (camera frame, item
at rest) to the labelled thumb / finger tip moved onto the YCB mesh, at the labelled grasp moment.
"Both <= 2 cm" = the worse of the two contacts. 95 % Wilson intervals.

**Draft-making geometry, with DexYCB's hand joints and masks** (200 clips = 5 items x 5 sequences x 8
cameras; `out/v2f`):

| item | clips | both contacts <= 2 cm | median contact error | shape right (upright) |
|---|---|---|---|---|
| soup can | 40 | 32 / 40 = 80 % [65-90] | 0.79 cm | 15 / 15 |
| coffee can | 40 | 32 / 40 = 80 % [65-90] | 0.60 cm | 29 / 31 |
| mug | 40 | 20 / 40 = 50 % [35-65] | 1.38 cm | 16 / 31 (handle found) |
| sugar box | 40 | 17 / 40 = 42 % [29-58] | 1.41 cm | 3 / 7 |
| mustard bottle | 40 | 18 / 40 = 45 % [31-60] | 1.20 cm | 0 / 8 |
| **all** | 200 | 119 / 200 = 60 % [53-66] | 0.95 cm | 63 / 92 |

Items standing up (the demo-1 case): cans 44 / 46 within 2 cm (median 0.4-0.5 cm), mug 20 / 31
(1.3 cm). The misses are items lying on their side (the shape model is an upright prism) and the
bottle, which is neither round nor a box. The contact keypoints sit a median 3.7 mm off the real
item's mesh (81 % within 1 cm). 187 of 193 drafts meet the contract; the 6 that don't are caught by
it (a lift path that never goes up when the item's track is lost; contacts 12 cm apart, wider than the gripper).

**Full pipeline, SAM 3 + MediaPipe on RGB-D** (soup can, 40 clips, every 3rd frame; `out/v2h`):
both contacts <= 2 cm in 0 / 40 [0-9 %], median 3.2 cm (thumb) and 3.7 cm (finger). The item is
right (shape 14 / 14 upright, radius 3.55 vs 3.4 cm, height 10.1 vs 10.2 cm) and so is the moment
of grasp (2 frames off at 30 fps). **The hand is the gap**: MediaPipe's fingertips are a median 4.0
cm from the labelled joints, worst for the thumb behind the item (19 px off in 2-D, and its own
3-D hand shape 7 cm off even after the best rigid fit). Fitting by PnP on the 2-D keypoints instead
of the depth didn't help (2.8-4.9 cm). Mug: 2 / 40 both
<= 2 cm, median 2.9 cm; 9 of 40 clips gave no draft (hand not found by MediaPipe in any frame, or
the item not in frame 0).

### Drafts from real video, run in the twin

One soup-can draft per mode, chosen by QA score among drafts that meet the contract and are round
(retrieval by tag + shape; no ground truth used to choose): `configs/skill_drafts/dexycb/`. Each
runs alone (no hand-written pick package) on demo 1's table, seeds 0-11 (14 cans among other
items), look -> pick -> drop in the bin -> home, touching nothing else
(`scripts/vid2sim/twin_compare.py`). The shape-only planner on the same cans for reference:

| draft | full run ok | what failed |
|---|---|---|
| hand-made video-style can (V1) | 8 / 14 | plan misses, 2 touches |
| soup can, perception, before the pads step | 0 / 14 | pads inside the can: "no grip has a clear approach" |
| soup can, perception | 7 / 14 | 6 plan misses (reach waypoints miss by 3-37 mm, too close to a neighbour), 1 touch |
| soup can, DexYCB hand joints | 5 / 14 | picked 12 / 14, but 7 drops failed: its seen approach (33-60 deg down) leaves the hand where the bin can't be reached |
| shape-only planner | 9-10 / 14 | |

So a draft made from a real clip runs end to end in the twin, but as made it is no better than the
shape-only grip on a can (which is the easy case for the shape planner): the V3 loop's first job.
The shape-only result flipped on one can between runs, while other sessions were editing
`roplay/sim/`: V3's gate must re-score the baseline in the same code state.

### The "right way" case: the mug

What the people in DexYCB subject 1 did (ground truth, 5 sequences): never the handle (0 / 39 clips);
they pinch the body, most of the time near the rim, with the pinch line 27-90 deg (median 56 deg)
from the handle direction, i.e. clear of the handle. That is what a mug draft should keep: the
handle's direction (the frame's x) and the pad line relative to it, so the item is no longer
treated as symmetric.

| | GT hands + masks | SAM 3 + MediaPipe |
|---|---|---|
| handle found (draft is a `mesh` with x at it) | 20 / 39 | 17 / 31 |
| of those, handle direction within 30 deg | 8 / 20 | 10 / 17 |
| of those, pad line within 30 deg of the person's | 4 / 8 | 8 / 10 |
| "right way" overall | 4 / 39 | 8 / 31 |

(`scripts/vid2sim/mug_right_way.py`; the handle is hidden or a few pixels wide in many views, and
the GT masks lose it to the 2 px erosion more than SAM 3's do.) The chosen mug draft
(`pick_mug_video_perception.json`, QA-picked; 1.8 / 1.6 cm from ground truth, handle 6 deg off,
pad line 0.5 deg off) says: pads across the body near the rim (7.9 cm up an 8 cm mug), square to
the handle, coming in from the side away from it (or the other side if that's clear), 35-60 deg
down. `tests/test_vid2sim.py` checks the grip options it gives keep the closing line within 15 deg
of square to the handle whichever way the mug is turned.

Not shown: the mug in the twin. The twin's items are boxes and cylinders (`roplay/sim/scene.py`
`Item.shape`); a mesh item (the YCB mug is in DexYCB's `models/`) is needed first (Track C or
whoever owns `scene.py`). Also not shown: that this beats the shape-only planner. A shape-only grip
on the mug's bounding box would also close across its short side; the case where the video
clearly wins needs an item whose shape misleads the planner (a mug *by its handle*, a pan, a
pipe by its end), which DexYCB's people didn't do here.

### What didn't work, and what's next for V2
- MediaPipe hands under occlusion (above). Next: SAM 3D Body's hand decoder (SAM licence, Person A
  has a backend for it) and, for research comparison only, WiLoR / HaMeR (non-commercial, and they
  train on DexYCB, so their DexYCB numbers would flatter them). Then score on a set they weren't
  trained on (HOT3D, or our own phone clips with a quick hand-labelled check).
- Lying items and odd shapes: the frame and shape model assume an item standing up and a round /
  box body. A lying can is fitted as a box (its contacts still land within 2 cm in many views,
  but it isn't the same skill). Next: fit the item's own mesh (SAM 3D Objects or the YCB mesh where
  we have it) and keep the keypoints on it.
- Approach and lift come from the palm path and item centroid; they look right but have no ground
  truth here beyond the item's labelled pose (not scored yet).
- Monocular depth (the phone case) not tried: every number above uses the D415's depth.
- Perception runs ~1 min per 25-frame clip on the shared 5090 (SAM 3 on every frame is most of it);
  the outputs are cached per clip so drafts can be re-made in seconds.

## Milestone 2 (2026-12-02, later): Quest stand-in on HOT3D, colour-only path, mesh items, V3 gate + search

### HOT3D: the Quest path, with the dataset's hand tracks as the Quest's joints

HOT3D-Clips (Meta; the BOP mirror `bop-benchmark/hot3d` on Hugging Face is not gated; licence PDF in
the repo: sequences CC BY-SA, **hand annotations CC BY-NC-SA**, object models CC BY-SA with a no-sale
clause). 63 Quest 3 training clips (5 s each, sampled across the 1000) + the 33 object models, on the
5090 under `~/Workspace/roplay_v2s/data/hot3d/`. `scripts/vid2sim/hot3d_draft.py`: the hand = UmeTrack
landmarks from the annotations (no MANO needed; via Meta's `hand_tracking_toolkit`, Apache-2.0), the
item = its model at the annotated pose (the stand-in for SAM 3D Objects + FoundationPose), the table
plane from the resting objects, the picked item = the one lifted >= 3 cm from rest. Scored like
DexYCB (labelled fingertips at the labelled grasp, onto the mesh).

- 22 of 63 clips contain a pick from the table (the rest start mid-action); all 22 make a draft
  that meets the contract.
- Exact hand tracks: both contacts <= 2 cm in **10 / 21 [28-68 %]**, median 1.2 cm.
- Quest-like noise (1.7 cm per joint): **8 / 21 [21-59 %]**, median 2.0 cm.
- The items are mostly not prisms (spatula, masher, marker, bowl, toys, phone): the round / box fit
  takes most as a box, and that is where the bad cases are (masher 4 cm, bowl 6-8 cm, small Aria
  glasses case 6.5 cm). Cans and bottles land within 1.3-1.6 cm. The fix is the item's own mesh
  (planned: SAM 3D Objects), not the hand.
- People turn what they pick up: the item tilts > 25 deg in 19 / 22 clips, so the upright rule is
  written in only 3 (0 with noise). Lift height and path come out in every clip.
- HumanEgo's jaw-from-knuckles rule (pad line from the palm normal) was tried next to the
  contact-line rule: against the person's own thumb-finger line it is worse here (median 50 vs 21 deg
  with exact tracks, 45 vs 23 with noise) and on DexYCB with labelled hands (cans 16-33 vs 1-2 deg,
  mug 59 vs 26). The reference favours the contact line, so this only says the knuckle axis is not
  where people put their thumb and fingers; whether it holds better under tracker noise is what
  the SAM 3D Body run checks (below). Kept as an option (`pad_axis="mcp"`), not the default.

### HOT3D: the colour-only path (Ray-Ban stand-in) on the same clips

`scripts/vid2sim/hot3d_rgb.py`: the headset's left camera warped to a 95 deg pinhole and turned upright
(it is **monochrome** on Quest 3 clips, so this is pessimistic for a colour camera), every 3rd frame;
SAM 3 finds the item by its name (the instance that is at rest first and then moves), MoGe-2 gives
depth, scaled once per clip so the item's seen extent matches its known size (the model's two largest
sides, the stand-in for a size prior), SAM 3D Body's hand decoder gives the hand, placed with that
depth. The camera's motion comes from the dataset (the stand-in for ViPE, so camera tracking is not
tested). Same draft maker, same scoring. 22 clips, 21 drafts (one item not found by name):

| part of the draft | colour-only vs ground truth / vs the Quest stand-in |
|---|---|
| item found, shape class | found in 21 / 22; same round / box / mesh class as the Quest draft in 17 / 21 |
| contact keypoints | both <= 2 cm in **0 / 18** (none even <= 5 cm; 3 / 18 <= 10 cm); median worse contact 20 cm (Quest stand-in 2.1 cm) |
| which side (pad line vs the person's) | within 30 deg in 4 / 20, median 81 deg off |
| approach heading (vs the Quest draft's, relative to its pads) | within 30 deg in 8 / 19 |
| lift path | lift height off by a median 9.7 cm |
| upright rule | same decision in 7 / 21 |
| why | fingertips a median **25 cm** from the labels; the item's centre 16.5 cm off; the depth scale per clip is right on median (1.09) but spread 0.25-2.5 |

So from one moving monochrome camera, with this stack, a draft keeps **what the item is** and roughly
its shape, and little else: the hand's 3-D place is the failure (single-frame depth on a moving
head, plus a hand tracker that is ~2 cm off even with good depth on DexYCB). For the Ray-Ban tier this
says: use it for the *what* that doesn't need 3-D (which item, which task, which order, which hand),
vote across many takes for coarse choices (the approach heading came out right in 8 / 19 single
takes), and leave contacts, sides and paths to the Quest takes. Worth trying before giving up on it:
ViPE (whole-clip metric depth and camera, instead of per-frame MoGe), a colour camera (not the Quest's
monochrome one), and a hand model fit jointly to the item (CHOIR-style).

### DexYCB: hand trackers on the standing cans

Same 32 clips (standing soup and coffee cans, 2 sequences each x 8 views, every 3rd frame; SAM 3
item masks; `out/m2b` on the 5090), only the hand tracker changes:

| hand tracker | both contacts <= 2 cm | median contact error | fingertips vs labels | pad line vs the person's |
|---|---|---|---|---|
| MediaPipe 1.2.2 + depth fit | 0 / 32 [0-11 %] | 3.5 cm | 4.0 cm | 21 deg |
| **SAM 3D Body hand decoder** (Person A's backend, SAM licence) + depth fit | **12 / 32 [23-55 %]** | **1.8 cm** | 2.1 cm | 5 deg |
| same, pad line from the knuckles (HumanEgo) | 12 / 32 | 1.8 cm | 2.1 cm | 18 deg |

SAM 3D Body halves the error and puts the pad line where the person pinched (5 deg), but 38 % is not
"most clips": a single camera still misses the hidden fingertip by 2 cm. 3 of 32 clips give no draft
(SAM 3 doesn't find "coffee can" in frame 0). The knuckle rule doesn't help here either. WiLoR and
FAH were not run as yardsticks (one GPU job at a time on the shared 5090; ~4 min per clip for SAM 3D
Body while GE-Sim ran); HOT3D-Aria frames with labelled hands are prepared for that
(`scripts/vid2sim/hot3d_prep.py`, 120 frames / 215 hands from 4 Aria clips). As the tool survey says,
the precise path is the Quest's own hand joints; the monocular tracker is for the Ray-Ban tier.

### Mesh items in the twin

`roplay/sim/mesh_items.py` + a minimal hook in `roplay/sim/scene.py` (`Item.shape` may be `"mesh"`,
`Item.mesh` names an asset in `configs/items/`; agreed with roplay-06). Assets are convex parts made
by CoACD from the object's mesh (`scripts/vid2sim/build_mesh_item.py`): `configs/items/ycb_mug/`
(YCB 025_mug google_16k, CC BY 4.0; 24 parts, 520 KB). `dims` = the bounding box, so placement,
perception's extents and tray packing treat it as a box; only collisions use the real shape.
`roplay.vid2sim.twin.mesh_table()` puts one on demo 1's table.

The mug in the twin (`scripts/vid2sim/mug_twin.py`, 3 spots x 8 handle turns, full look -> pick ->
bin -> home; run in the shared tree, 2026-12-02):

| | full runs ok | picks held | closed square to the handle (> 60 deg) | slipped at lift | no grip planned | drop failed |
|---|---|---|---|---|---|---|
| mug video draft | 1 / 24 | 11 | **11 / 11** | **0** | 13 | 10 |
| shape-only | 6 / 24 | 15 | 4 / 15 | 9 | 0 | 9 |

The draft does what the person did: every grip it makes closes across the body, square to the
handle, and none slips; the shape-only planner mostly closes along the handle axis and drops 9 of
24 at the lift. But the draft's approach is narrow (only the person's side, its mirror, 35-60 deg
down), so 13 handle turns get no grip, and the steep grip can't reach the bin afterwards. Both are
the loop's job: widen the tilt range and the approach headings while keeping the square-to-handle
pad line. (Track C: the twin's grip is more generous than the real one, so the slip count favours
shape-only less than it would on the robot.)

### V3: the gate (`roplay/vid2sim/regress.py`) and the plain search (`roplay/vid2sim/search.py`)

- **Gate**: a case is (seed, item) on demo 1's table, run as the full rehearsal in a fresh twin.
  `kind_cases(package, seeds)` puts the package's own item (its size +-5 %, a box turned up to
  +-0.6 rad) in the right arm's easy zone among the seed's other items. Each package is scored next to
  the shape-only planner; results are cached per (package hash, case, **code state** = git HEAD + hash
  of the uncommitted diff under `roplay/`), so the baseline is re-scored whenever the code changes.
  Paired comparison (cases won / lost, exact McNemar), 95 % Wilson intervals, and the gate:
  no case that passed may fail and at least as many must pass.
- **The shared tree moves under us**: shape-only on the same can cases went from 7 / 9 (milestone 1) to
  3 / 9 while other sessions had `roplay/motion/stance.py` and friends half-edited. So the V3 runs
  use a clean worktree at a fixed commit (HEAD `6d161fe` + Track B's own files), and the code state is
  logged with every score.
- **Baselines** (that state, seeds 0-19, easy zone): fry carton 9 / 20 (45 % [26-66]) for both the
  hand-written package and shape-only; soda cup 7 / 20 both; burger box 0 / 20 both (no reachable
  grip: it is 9.6 cm wide). The hand-written packages and the shape planner win and lose the same
  cases (different grips, same outcomes), so the regression set mostly measures reach and clutter.
- **Recovery test** (roadmap V3), `python -m roplay.vid2sim.search configs/skills/pick_fry_carton.json --break <how>`:

| broken how | broken | after search | original | edits kept | candidates tried | twin time |
|---|---|---|---|---|---|---|
| pads 2 cm outside the carton | 0 / 20 | **9 / 20** | 9 / 20 | contacts in 2 cm | 20 | 4 min |
| pads 2 cm inside | 0 / 20 | **9 / 20** | 9 / 20 | contacts out 2 cm | 23 | 12 min |
| item 35 % too big | 0 / 20 | **8 / 20** | 9 / 20 | contacts out 1 cm, then up 1 cm | 29 | 6 min |
| side approach turned 90 deg | 0 / 20 | **9 / 20** | 9 / 20 | approach turned back -90 deg | 37 | 8 min |

All four recover to the original's rate (8 vs 9 is inside the interval) with no case lost along the
way. Two fixes to the search were needed on the way, both general: (1) when every case fails, screen
first on the failures the shape-only planner solves (a fix is possible there); with plain "first
six failures" the screen sat on cases no grip can reach and saw no gain from any edit; (2) the approach
knob needs -90 and 180 deg turns, not only +90 (the fry carton's pads sit near one end, so +90 and -90
are different grips). The "item too big" case shows the plain search's limit: it took two small
contact moves where one size change was the real fix, because each step only keeps what wins
on the screen.

**The mug draft with the plain search** (`--mesh ycb_mug`, 20 cases, the mug turned any way):
shape-only 6 / 20, the draft 0 / 20, and no single-knob edit helped (20 tried, 20 min). The draft's
problem is structural: a pad line square to the handle allows only two side headings, and for most
handle turns both face away from the robot ("no reachable grip"). The fix the loop needs is a
structural edit (add a from-above grasp with the same pad line, or let the pad line slide within
the range the video supports) — exactly the kind of proposal the Claude proposer is for. Next.

Every candidate and score is in `data/vid2sim/loop/<skill_id>/<break>.jsonl` (in the worktree); cost is
twin time only (no API).

## Milestone 3 (2026-12-02, evening): structural proposer, item meshes, Ray-Ban-first "what", video model

Direction changed during this milestone (user, via the orchestrator): **Ray-Ban glasses only for now,
no Quest.** Glasses takes give the *what* (item, which part, side / approach as a vote, order of
steps, where it went); the gripper's *how* (exact pads, tilt, path) comes from the twin's search /
proposer and robot data, not from human fingertips. Quest-path work was dropped mid-way (numbers
below are kept for reference). Then: a video-language model as the Ray-Ban pipeline's first stage.

Where each number was computed (the twin is not reproducible across machines; see "gate" below):
scored twin runs on the 5090 in a copy of commit `37ad593` (+ Track B files, `~/Workspace/roplay_v2s/repo_37ad593`,
A3's venv used read-only, A3's generated robot model and reach maps copied in); HOT3D / DexYCB
perception runs on the 5090 in `~/Workspace/roplay_v2s/code` (Track B files at this commit).

### 1. The structural proposer (V3), behind the same gate

`roplay/vid2sim/proposer.py`: a proposer sees the package, a diagnosis (fail buckets, the planner's
commonest reasons, which grips worked) and the edits already tried, and returns edits in a small
checked vocabulary: `add_grasp`, `set_grasp`, `remove_grasp`, `turn_pads` (copy two keypoints turned
about the item's vertical axis), `move_keypoint`, `set_upright_tol`, `set_lift`. `improve()` scores
each proposal on the frozen cases and keeps it only through the gate. Every proposal, reason, score,
wall time, tokens and cost is logged (`data/vid2sim/loop/<skill_id>/<tag>.jsonl`).

- `ClaudeProposer` calls Claude through the Anthropic API (`claude-opus-5-5`, adaptive thinking,
  structured output) and logs tokens and cost. **It was not run: this machine has no Anthropic API
  credentials** (no `ANTHROPIC_API_KEY`, no `ant` CLI). The proposals below came from this Claude
  session reading the same diagnosis and writing them into proposal files (`FileProposer`), so the
  loop, the gate and the logs are exercised end to end, but API time and cost are not measured.
  To run it: set a key (or `ant auth login`) and drop `--proposals`.
- The gate (`regress.accept`): more cases pass, and none that passed now fails, or one does but at
  least three more were won.

Results (20 cases each, the package's own item at random spots and turns on demo 1's table; the
shape-only planner re-scored in the same state; "picked" = held after the lift, before the drop):

| package | shape-only | start | kept edits | after | wall time |
|---|---|---|---|---|---|
| mug video draft (YCB mug mesh) | 8 / 20 | 8 / 20 (picked 9) | pad line turned +-30 deg about the body, each with its own side approach | **13 / 20** (picked 15) [43-82 %] | 10 + 6 min |
| soda cup (hand-written) | 9 / 20 | 9 / 20 (picked 13) | side tilt capped at 30 deg (the steep grips put the gripper base into the cup) | **11 / 20** | 5 min |
| burger box (hand-written) | 0 / 20 | 0 / 20 | none kept | 0 / 20 | 1 min |

- Mug: target met (13 / 20 vs the shape-only planner's 8 / 20 in the same state, and vs 6 / 20 in
  milestone 2's state). Tried and not kept: a from-above grasp on the same pads (picked 16 / 20, but
  every drop into the bin then failed, so 8 / 20 full runs), wider tilts, and +-60 deg pad lines
  (14 / 20, won 2 lost 1: not enough margin for the gate).
- Soda cup: improved 9 -> 11. A lower second side grasp and higher top pads were tried, not kept;
  round 2 from the kept version: neither helped (11 / 20 stays).
- Burger box: the 10 cm box leaves the open fingers 0-4 mm short of clearance from above in all 20
  cases. Moving the top pads 1.5 cm up lets it be **picked in 20 / 20**, but the hand-written drop into
  the bin then fails in all 20 (the same drop failure the from-above mug grasp hit). The edit isn't
  kept because the gate scores the full pick-and-drop; the drop skill (`drop_in_bin`) is the next
  thing the loop should be allowed to edit.
- The twin is not the same on two machines: at the same commit the mug's shape-only baseline was
  1 / 20 on the Mac worktree and 8 / 20 on the 5090 (different generated reach maps). `regress.code_state()`
  now includes the robot model and reach-map files, so scores from different machines never mix.

### 2. Item meshes in drafts

`Clip.item_surface` (a posed model: SAM 3D Objects + FoundationPose in the plan; the dataset's model
at its labelled pose here): contacts go onto the real surface, pads are the widest span along the
pinch line within 3 cm of the person's contacts, the frame's x points at the footprint's far side
(a handle), and the hand at the grasp is the per-joint median over the frames around it.

| | before (fitted round / box) | with the item's mesh |
|---|---|---|
| HOT3D Quest 3, exact hand tracks, both contacts <= 2 cm | 9 / 21 | **17 / 21** [60-92 %], median 0.4 cm |
| same, 1.7 cm hand noise | 7 / 21 | **15 / 21** [50-86 %], median 0.9 cm |
| DexYCB mug, labelled hands, both <= 2 cm | 20 / 40 | **36 / 40** [77-96 %], median 0.25 cm |
| DexYCB mug "right way" (handle found, pad line vs handle within 30 deg) | 4 / 39 | **31 / 39** (handle direction 4 deg median) |
| DexYCB standing cans, SAM 3D Body hands | 12 / 32 | 10 / 32 (the hand is the limit there, not the item) |

The masher / bowl / spatula / bottle misses go away (e.g. masher 4.3 -> 0.2 cm, bowl 3.8 -> 0.3 cm,
spatula 3.2 -> 0.2 cm).

### 3. Ray-Ban first: the coarse "what", and how much of it one glasses camera gives

**The draft format takes a coarse what** (`roplay/vid2sim/coarse.py`): keypoint `part_centre`
(where on the item the hand closed, with the part named in its `desc`) and one grasp `what` with that
single contact, the side heading and a tilt cone. `check_draft` accepts it. `expand()` turns it into
pinch grasps for the gripper: pad lines through the part (through the axis of a round body) at -45 /
-20 / 0 / +20 / +45 deg around square-to-the-approach, pads on the body's two sides, each approached
from the voted side; the twin's gate and the proposers then keep what works. In the twin (5090, `37ad593`):

| draft | can (14 cases, among other items) | mug mesh (20 cases) |
|---|---|---|
| shape-only planner | 9 / 14 | 8 / 20 |
| fine draft (pads from the hand) | 9 / 14 | 8 / 20 (13 / 20 after the proposer) |
| **coarse what, expanded** | 8 / 14 | **9 / 20** |

So the "what" alone (part + side) is enough to make a working gripper skill; the hand's exact
fingertips aren't needed. `coarse.apply_vlm_what()` folds the video model's label into it (item
name into the tags, the part it names into the description, "from above" into the approach).

**How the coarse what is scored** (`roplay/vid2sim/what.py`), per take, against the labelled hand,
in the item's own frame: *part* = the pinch centre within 3 cm of the person's, measured relative to
where each side thinks the item is (the robot finds the item itself at run time); *side* = approach
heading within 45 deg (the person's palm path, made square to their pinch line like a gripper's);
*pinch* = closing line within 30 deg.

**HOT3D Aria** (Meta's glasses: an RGB fisheye like the Ray-Ban's; 100 training clips, 35 contain a
pick from the table; frames warped to an upright 95 deg pinhole). Same takes, three inputs:

| what is right | labelled hands + item mesh (ceiling) | colour only: SAM 3 + MoGe-2 + SAM 3D Body | + joint hand-item fit |
|---|---|---|---|
| part | 22 / 24 | 0 / 16 | 0 / 16 |
| side (approach) | 17 / 24 | 8 / 16 | 7 / 16 |
| pinch line | 21 / 24 | 6 / 16 | 6 / 16 |
| drafts made | 35 / 35 | 20 / 35 (15: SAM 3 didn't find the item from the dataset's name) | 20 / 35 |

(Quest 3 monochrome clips gave the same picture: colour-only part 1 / 20, side 3-4 / 20.)

- **From one glasses camera, the side comes out about half the time; the part doesn't.** The
  fingertips land a median 35 cm from the labels and the item's centre 20 cm off: single-frame
  monocular depth on a moving head, scaled once per clip by the item's known size, doesn't put the
  hand and the item in the same place. The joint hand-item fit (slide the hand along the camera
  rays until a fingertip touches the item's points) didn't fix it (part median 13.8 -> 12.3 cm):
  the item's own depth is as wrong as the hand's.
- **Votes across takes don't help, because people take the same item differently.** Even with
  exact hands, a leave-one-out vote of the other takes of the same item predicts a new take's part in
  only 3 / 14 and its side in 1 / 14 (Quest clips: 5 / 10 and 6 / 10). This is what the "variants,
  never averaged" rule is for: takes of one item should be grouped into distinct ways, not merged.
- **Not done:** ViPE (whole-clip metric depth and camera; not installed on the 5090, and the
  per-clip camera came from the dataset here, so camera tracking isn't tested yet). That and a hand
  model fit jointly to the item's mesh (not just its depth points) are the two things left that could
  move the part from 0.

### 4. A video-language model as the Ray-Ban pipeline's first stage

`scripts/vid2sim/vlm_label.py`: **Qwen3-VL-8B-Instruct** (`Qwen/Qwen3-VL-8B-Instruct`, Apache-2.0 per its
model card, ~17.5 GB bf16; the newest open Qwen with vision found, Qwen3.5-397B, is far too big for a
24 GB GPU) through Person A's loader (`Dae/src/vid2sim/backends/vlm_qwen.py`, read-only). It gets 16
frames of a take with their times and returns JSON the draft maker reads: takes (start / end), steps
(reach / grasp / lift / carry / place / release with times), the item, SAM 3 prompts, the what
(part, approach, grip, where it went), success with a reason, and a one-line take label. ~19 s per
5 s clip on the 5090. `hot3d_rgb.py --vlm` uses its SAM 3 prompts instead of a dataset label;
`coarse.apply_vlm_what()` folds its what into the coarse draft.

Measured against what the datasets know:

| job | test | result |
|---|---|---|
| (2) name the item | DexYCB, one take of each of 20 YCB items | a take found 20 / 20; the name shares the item's noun 16 / 20 (e.g. "Cheez-It box", "orange drill", "red brick"; misses: "blue container", "canned food" x2, "red cup" for the mug) |
| (2) name the item | HOT3D Aria, 32 picks found | 13 / 32 share a noun with the dataset's name; several more are close ("light blue pitcher" for the flask x3, "black mug" for a mug-shaped holder x3, "spatula" for the masher x2); 5 name a different object in the scene (a busy table) |
| (1) find the take | HOT3D Aria, 35 clips with a pick off the table | 32 / 35 found |
| (4) judge it | HOT3D Aria, 65 clips without a pick off the table | **called a pick in 57 / 65**: it reports any object in the hand (most of these clips handle something that was already held), not "picked off the table" |
| (1) step times | grasp start vs the labelled grasp, 20 picks | median 0.12 s off, within 0.5 s in 13 / 20 |
| (3) the what | approach from above vs from the side, vs the labelled palm path (11 takes) | 8 / 11 agree |
| (2) prompts for SAM 3 | the 15 Aria picks where SAM 3 didn't find the item from the dataset's name | with the model's prompts, 11 of the 15 now get a mask and a draft (29 / 35 drafts in all, was 20 / 35); the coarse what from those drafts is no better (part 0 / 19, side 5 / 19, pinch 5 / 19): the bottleneck stays the hand's 3-D place |
| (4) stricter prompt | "only an object resting on the table that is lifted" | false picks 57 -> **22 / 65**, but picks found 32 -> 21 / 35 (a trade-off, not a fix) |
| (1) cut a long recording | 4 consecutive clips (20 s) as one video, 64 frames | ran out of GPU memory at 64 frames; at 24 frames: sequence P0003 (mug, puzzle cube, mug picked in turn): **3 takes, right items, right order**, starts 0.8 / 6.8 / 13.0 s vs clips starting 0 / 5 / 10 s; sequence P0009 (one spoon pick): the spoon found (split in two takes) plus 2 objects the person handled but didn't lift off the table; a lone 5 s clip came back as 7 fragments. Strict prompt: P0003 2 of 3 (second mug missed), P0009 the spoon + 1 extra |

Reading: the model is good at *what is in the hand and when the grasp happens* (0.1 s), fair at
naming (generic or near-miss names on unusual items), and poor at the judgement the pipeline
needs most, whether this is a take worth keeping: it says yes to almost everything. Geometry has to
stay the judge (the draft maker's lift test already rejects these), and the model's success
verdict should be one input, not the filter.

## Milestone 4 (2026-12-02, night): Claude Code CLI proposer; Ray-Ban = task structure

### 1. The proposer on the Claude Code CLI (no API key)

`CLIProposer` (`roplay/vid2sim/proposer.py`) calls the logged-in CLI headless, lean, from an empty temp dir:
`claude -p <package + diagnosis + history> --system-prompt <role + edit vocabulary> --json-schema <proposal schema>
--tools "" --strict-mcp-config --disable-slash-commands --setting-sources "" --output-format json --model opus
--no-session-persistence` (not `--bare`: that turns off the subscription login). One proposal per gate round,
`--max-calls` per run (default 4); each proposal's wall time, `usage` and `total_cost_usd` are logged. The API
path (`ClaudeProposer`) stays. `--edit-drop` makes the bin drop (`drop_in_bin`) a second editable package:
edits with `"package": "drop"` change it and the gate scores pick + drop together (`regress.score(..., drop=)`,
the cache key carries the drop package's hash). When the CLI and the twin are on different machines,
`scripts/vid2sim/cli_loop_remote.py` proposes locally and scores each proposal over ssh with the proposer's
`--state/--try` step mode (state file keeps the packages, history and versions).

**Mug** (`configs/skill_drafts/dexycb/pick_mug_video_perception.json`, mesh `ycb_mug`, seeds 0-19; CLI on the
Mac, twin on the 5090 in `repo_37ad593`, code state `+da39a3ee5e+9485671b`; start 8/20, shape-only 8/20):

| round | proposal | call | cost | gate |
|---|---|---|---|---|
| 0 | top-down grasp + pads turned -45 deg | 12 s | $0.074 | 6/20 (lost 2), rejected |
| 1 | wider tilt range on the video's side grasps | 14 s | $0.071 | 7/20 (lost 1), rejected |
| 2 | the video's rim pinch also turned +-45 deg about the body, approaches square to each turned pad line (6 headings instead of 2) | 22 s | $0.091 | **19/20**, won 11 lost 0, McNemar p 0.001, kept |
| 3 | the same pinch turned +-67.5 deg too (fills the gaps beside the handle) | 23 s | $0.108 | **20/20**, won 1 lost 0, kept |

4 calls, $0.34, 71 s of proposal time, 1300 s wall (the twin dominates: 2-5 min per 20 cases on the shared
5090). **Per accepted edit: $0.17 and 35 s of proposal calls.** Per call ~5.6-7.6k input tokens (cache
creation), 1.1-2.4k output. The session-written proposals of milestone 3 reached 13/20 on the same cases.
Round 2's reason cites round 0's mistake (an approach not square to the turned pads, bundled with a top grasp):
the history is used. **Held-out seeds 20-39** (same machine
and state; the edits never saw these): shape-only 6/20, start 11/20, **final 17/20** (CI 0.64-0.95; vs shape-only
won 12 lost 1, p 0.003). The gain is real, smaller than on the gate's own seeds (20/20): accept on one seed set,
report on another.

**Burger box bin drop** (CLI and twin both on the Mac, clean worktree at `e9b08bd`, state
`e9b08bd028+da39a3ee5e+f575f09c`; Mac numbers are not comparable with 5090 numbers): start = milestone 3's
from-above edit, picked 20/20, succeeded 0/20 (shape-only also 0/20, picked 20), `--edit-drop`. A first run
showed the proposer guessing blind ("the results don't say why the drop fails"), so the gate now keeps each failed
drop's receipt (stage, what it said) and the diagnosis lists the commonest (`drop_failures`). With it: every case
fails the drop's plan the same way, "Can't reach the bin with burger_box_0 (waypoint 0: misses by 62 mm)". 4 calls
($0.22, 7-17 s each, 438 s wall): carry height 12 -> 6 cm, steeper side tilt, pads 1.5 cm lower, smaller standoff;
all 0/20, none kept. The miss is the same 62 mm whatever the package says (a mug drops fine at the same commit),
so it is the drop planner's reach with a 10 cm box held from above, not something the package's edit vocabulary
reaches. Handed to the motion owners; the loop needs an edit that changes how the held item is carried to the
bin (e.g. which arm / which bin side / regrasp) before it can fix this one.

### 2. Ray-Ban option 1: glasses video = task structure only

Every grasp comes from the twin search / proposer and robot data; the glasses give items, steps, order, where
things go, timing, and which hand. Built (`roplay/vid2sim/tasks.py`, tests `tests/test_vid2sim_tasks.py`):

- **Steps and takes**: `Step(action, item, target, hand, start_s, end_s)`; actions pick / place / drop / open /
  close / scoop / pour / press / hold / hand_over / other. `take_from_vlm` reads the video model's label.
- **Merging takes** (`merge`): steps matched by (action, item, target), never by time. Invariants = what holds in
  every successful take: the steps, "A before B" orders, where each item ends up, "placed, not dropped" where
  every take placed. Variants = one per distinct way (step order, the hand pattern - which steps share a hand,
  which use both; a mirrored take is the same way - and place vs drop), with ranges (step durations, total time)
  from what varies inside a way, and persona tags if the takes carry them. Never averaged. `satisfies` checks a
  plan against the invariants; `choose` orders the ways that fit the scene and skips ones that failed here, so
  the robot can switch way after a failure.
- **Two-handed mapping** (`map_arms`): steps done at the same time by different hands stay on different arms
  (the person's pattern kept or mirrored, whichever puts more of them on their item's side); an item keeps the
  arm that picked it until put down; otherwise the arm on the item's side takes it; an arm already holding
  something doesn't pick a second item.
- **Clamshell box** (`roplay/sim/articulated.py`, asset `configs/items/clamshell_burger`, an Item with
  `shape: mesh`, `mesh: clamshell_burger`, routed by `mesh_items.add_mesh_item`, no scene.py change): base +
  lid on a hinge along the far edge (`<item>_lid`, joint `<item>_hinge`, 0-180 deg). In the twin it settles
  closed, a lid opened past upright falls open flat on the table without tipping the box, a lid opened 30 deg
  falls shut; perception sees the closed box's extents. (With the hinge on the robot's side, the opening lid hit
  the arm and knocked the box over.)
- **Task-structure prompt** for the video model (`vlm_label.py label ... --task`, scored with `vlm_label.py task`):
  on the 100 HOT3D Aria clips (16 frames each): picks found 27/35, false picks 43/65, item named 14/27, **hand
  16/27** (about chance), puts said place 150 / drop 10. The model can't tell which hand from 16 small frames:
  the hand per step should come from the hand tracker's handedness (SAM 3D Body / MediaPipe) at the step's time,
  with the video model giving the steps, items and targets.

## Milestone 5 (2026-12-08): first real Ray-Ban clips -> task specs

8 of the user's own Ray-Ban clips (clearing the demo table into the tub), all on the Mac with local models
(`scripts/vid2sim/rayban_pass.py`, `roplay/vid2sim/rayban.py`; report and results in
`docs/research/vid2sim_rayban_1208/`). Hands from MediaPipe's handedness (the gap milestone 4 pointed at), items
and tub from SAM 3 text prompts, camera motion from the table-plane homography, picks from rest spots emptying
under a hand. Against hand labels: 29 / 35 picks found (grasp median 0.2 s off), **28 / 29 with the right hand**,
6 false; releases 16 / 29 within 1 s; sock rolls never named; no usable speech (quiet audio, Whisper
hallucinated); 2-D only (no depth on the Mac). SAM 3 is 94 % of the ~4-8 min per clip.

## V3. The skill-fixing loop, with a "dreaming" pass (design; the gate and the plain search are built, see milestone 2)

What Cleo does (junyi42.com/cleo_blog.html, read 2026-12-02): a coding agent builds the sim, a
**teacher with privileged sim state** that fixes its own failures in sim "until the fix holds
across many cases", and a student policy for the robot. Two real-robot loops close the gap:
**DAgger-style corrections** (the teacher takes over in sim from the states where the student failed
on the robot; those become training data) and **widening the sim's randomisation from real misses**
(real cups landed outside the simulated range, so the range was widened). Every version is
reported as a success rate with a **95 % Wilson interval** over a fixed trial count (70 sim, 60
real per version), V1 ... V6. The agent stays out of the real-time loop.

Ours is the same loop with a skill file where Cleo has a student network: the agent edits a
SkillPackage (numbers, constraints, check code), never weights, and the robot runs the package
through the normal stack and motion gate. (So no model is trained on Claude's outputs; still
noted for the legal check, roadmap open question 5.)

### The pieces

1. **Failure record** (one JSON line, the same for twin and robot): the scene the robot believed
   (a `TabletopMeas` / `Scene`), the robot's joints at the start, the item, the package id and
   version hash, the grip option tried, the stage it stopped in, the receipt, the close steps
   (`grasp_steps`), and for the robot the `grip_log` line and the fresh frame taken before the try.
   Twin failures come from `grasp_bench` / `scripts/vid2sim_twin_compare.py` rows (seed + item is
   enough to rebuild them); robot failures from `roplay/motion/grip_log.py` plus the rehearsal
   scene RealG2 already builds before each try (it needs to be saved with the try: ask Track A).
2. **Dream (replay with privileged state)**: rebuild the failure in the twin and run the same
   package, logging what only the twin knows: per close step, which pad touched first and where on
   the item, how far the item moved, the finger gap vs the contact keypoints, contact forces at the
   lift, the first body pair that touched (part | thing, at which waypoint), and for plan failures
   which check removed each grip option (reach, collision, cone). Output: a diagnosis with a bucket
   (`plan`, `not_reached`, `missed`, `slipped`, `touched`, `dropped`) and the numbers behind it.
   For a robot failure, replay it as it happened, then again with the twin's parameters spread by
   Track C's calibration error, so a robot-only miss can still show up in the twin.
3. **Proposer**: takes the diagnosis, the package, its evidence file and the list of knobs and
   returns a patch (JSON patch on the package, or a new check function). Knobs, in order of
   preference: numbers (keypoint positions within the evidence's spread, `tilt_deg`, `pre_m`,
   `standoff_m`, the lift path, `expect` bounds, upright tolerance), structure (add or drop a
   grasp the video supports, e.g. the second side the hand could have used, by symmetry), and last
   check code (a small function in `roplay/vid2sim/checks/`, run by the receipt check, never by the
   motion gate). Two proposers behind the same interface: a **plain search** over the numeric
   knobs (CMA-ES or coordinate search, no API cost; the baseline) and **Claude** (reads the
   diagnosis, proposes one edit with a reason). We measure what Claude adds over the search.
4. **Gate (keep an edit only if nothing gets worse)**: a fixed **regression set** per skill:
   ~60 twin seeds of demo 1 tables holding the item kind among others (the scene seeds are frozen
   per skill version), plus every replayed failure so far (the "DAgger set": real failure states
   become permanent twin start states). The twin is deterministic per seed, so old and new run on
   identical cases: accept when (a) no seed that passed now fails, allowing 1 flip in 60 if the
   targeted failures gain at least 3, and (b) the targeted failure bucket improves. Report every
   version as k/N with a 95 % Wilson interval, like Cleo; a version is "better" only when the
   paired comparison (McNemar on the flips) says so at p < 0.05, otherwise it's "not worse".
5. **Randomisation from real misses** (Cleo's second real loop): when a robot miss doesn't
   reproduce in the twin even with the spread above, the regression set's generator widens the
   parameter the diagnosis points at (item pose error, size, friction, the eyes' depth error) to
   cover the real case, and the set is re-scored for the current version before any new edit.
   The ranges live in a versioned `dr_profile` next to the skill, never in robot config.
6. **Log**: `data/vid2sim/loop/<skill_id>/edits.jsonl`, one line per proposal: parent version,
   patch, reason, diagnosis ids, per-seed results, k/N + CI, accepted or not, wall time, API tokens
   and cost. Accepted versions are saved as `configs/skill_drafts/<skill_id>@v<N>.json`; the loop
   then fills `verified_embodiments.agibot_g2_omnipicker` (`source: "twin"`, `sim_success_rate`,
   `domain_randomization_passed`, gripper width and angle from the profile). Promotion into
   `configs/skills/` is a human decision.

### What I'd build first

1. `roplay/vid2sim/regress.py`: score a package on a frozen seed set (parallel, cached by
   package hash + seed), paired comparison, Wilson intervals. It also answers V1/V2 questions
   today (the hand-made draft vs shape-only: 8 / 14 vs 10 / 14 is too few cans to call).
2. `roplay/vid2sim/dream.py`: replay one twin failure with the privileged log and bucket it.
3. The plain-search proposer on numeric knobs, and the roadmap's V3 test with it: hand-written
   pick packages broken on purpose (contacts +-1-2 cm, wrong size, bad approach) must recover to
   their original rate. That test needs no API and tells us whether the gate is sound.
4. Then the Claude proposer on the same test plus the DexYCB drafts; measure time and API cost
   per skill.
5. Robot failures last: the failure record needs the rehearsal scene saved with each real try
   (Track A, A3), and Track C's calibrated contact, or the dream won't reproduce real slips
   (the twin held 5 of 6 real slips on 2026-12-01).
