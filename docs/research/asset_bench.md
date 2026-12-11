# Item assets from egocentric video: the benchmark and the clip estimator

Question: how well can an item's size and coarse shape for the twin be read from glasses video, measured against
truth that nobody measured by hand? Two open datasets with ground-truth meshes and poses stand in for the truth;
our estimate runs on their frames; the gap is measured and split into its causes.

- Round 1 (2026-12-08): one frame at a time. `results/asset_bench/2026-12-08/`.
- Round 2 (2026-12-09): one estimate per item from a clip, scale anchors, shape. `results/asset_bench/2026-12-09/`.
- Round 3 (2026-12-09): the clip estimator in the factory's sim-build stage ("In the factory" below).
- Round 4 (2026-12-09): ranked size sources in the item memory, sizes from the robot's depth camera, the Ray-Ban
  clip path, an honest sigma ("Size sources, ..." below).
- Round 5 (2026-12-09): the shape step, and whether a better shape passes the pick gate ("Shapes" below; it does
  not: the planner and the gripper are the limit). `results/asset_bench/2026-12-09/shapes.md`.

Code: `roplay/factory/assets/` (`shape.py` one frame, `clip.py` a clip, `provider.py` where frames, masks and
depth come from, `metrics.py` scoring), `roplay/factory/sim_build.py` (the stage that uses it),
`scripts/factory/asset_bench.py` (dataset prep, depth, per-frame observation), `scripts/factory/asset_clip_score.py`
(per-clip scoring and the studies below), `scripts/factory/asset_bench_gap.py` (round-1 paired comparisons).

## Data

| set | what | licence | used |
|---|---|---|---|
| HOT3D-Clips, Aria (`bop-benchmark/hot3d` on Hugging Face, ungated) | Meta Aria glasses, 33 items, 5 s clips, truth poses + meshes, no depth sensor | sequences CC BY-SA 4.0, object models CC BY-SA 4.0 with a no-sale clause, hand annotations CC BY-NC-SA 4.0 (the licence PDF is in the mirror; these terms are as recorded in `vid2sim.md`, the PDF itself was not re-read) | 63 of 1000 training clips (every 16th), all 33 models; 6.6 GB |
| HOT3D onboarding, `object_ref_aria_static/obj_*_up.tar` (same mirror, same licence, ungated) | one still item on a table, the wearer walks around it, no hands, ~750 frames each | as above | all 33 "up" sequences, 14 GB (the "down" half and the dynamic set, 32 GB, were not downloaded) |
| DexYCB (dex-ycb.github.io, direct download) | 8 fixed RealSense cameras, 20 YCB items, a person picks one up; real depth camera | CC BY-NC 4.0 | subject 1 of 10 (100 clips), models, calibration; 16 GB |

All on the GPU desktop under `~/roplay_agents/factory/datasets/`. Not used: anything behind a form (HO3D v3,
ARCTIC). SAM 3D Objects is gated and was not tried.

Truth: the item's mesh at its labelled pose. "Truth depth" is ray-cast from those meshes (HOT3D has no depth
sensor); DexYCB also has its depth camera. The item's mask is the dataset's visible mask (not a SAM mask). The
fisheye Aria image is warped to an upright pinhole image (1024 px, 91 deg); our own projection matches the
dataset's amodal masks at IoU 0.97 median.

Metrics: dimension error = |estimate - truth| per dimension, both sorted largest first, truth = the mesh's tightest
box; pooled over the three dimensions unless "worst dim" is said. Chamfer = symmetric, after rigid alignment
without scaling. Truth class (round / boxy / irregular) = our own cylinder / box fit run on the whole truth mesh;
it is a convention, not a label.

## Round 1: one frame (2026-12-08)

HOT3D 475 frame-items (33 items), DexYCB 316 (20 items), each item at least 40 % visible.

| method | HOT3D dim err median / P90 mm (n 475) | DexYCB (n 316) |
|---|---|---|
| MoGe-2 points + support plane + cylinder / box fit | 13.8 / 58.2 | 12.6 / 45.2 |
| the same fit on truth depth | 6.2 / 29.6 | 4.7 / 23.8 |
| the same fit on DexYCB's depth camera | | 6.4 / 34.3 |
| MoGe-2 on a zoomed view of the item | 18.1 / 60.7 | 22.0 / 78.8 |
| TRELLIS mesh scaled by the MoGe size (n 66 / 80) | 30.8 / 84.8 | 24.1 / 80.6 |
| TRELLIS mesh scaled by the truth size (n 66 / 80) | 19.9 / 65.2 | 21.3 / 65.5 |

Where the gap came from (all measured on these two sets):

- Depth scale: MoGe depth / truth depth under the mask is 1.10 at the median on HOT3D (P10 0.98, P90 1.36), 0.97
  on DexYCB (0.83 / 1.14). Taking each frame's own scale error out cuts the error to 9.1 and 7.2 mm.
- Depth shape (smeared outlines, flattened relief): what is left between that and the truth-depth fit.
- One view: the truth-depth fit's 5-6 mm, and its P90 (occlusion, end-on views).
- A hand on the item: 18.3 vs 12.2 mm on HOT3D.
- A mask 3 px too large: 13.8 -> 18.3 mm (HOT3D).
- The generator: worse than the primitive fit even with the true scale; many meshes are thin shells.

Full tables: `results/asset_bench/2026-12-08/summary.md`.

## Round 2: one estimate per item from a clip (2026-12-09)

### Method (`roplay/factory/assets/clip.py`)

1. Per frame, `observe_frame`: the round-1 fit, plus numbers that say how far to trust the frame, all measured in
   the frame itself: the share of a 6 px band around the item's outline that is hand (from any hand mask), whether
   the mask touches the image edge, whether the item rests on a seen support plane, its angular size.
2. Frame selection: a frame is good if it has a fit, the item is whole in the image, hand information exists and
   the hand covers at most 15 % of the outline band.
3. Aggregation: per-dimension median over the good frames; the robust standard deviation across them is returned
   as `dims_spread_m`. Fewer than 3 good frames: `ok=False` with the reason and every frame's reject reasons, no
   dimensions.
4. Optional scale anchor: multiply by `true / measured` from a known camera height above the support plane, or
   from another item of known size.
5. Shape: both primitives (cylinder diameter + height, box sides) are returned with their residuals. The class is
   the frames' majority and is a hint; the size uses the cylinder's hidden half only when over 80 % of the good
   frames say "round", otherwise the box's.

Data for this round: 10 frames spread evenly over each clip, every item in them down to 20 % visible and 300 px
(bad frames are kept on purpose). HOT3D: 63 clips, 2764 frame-items, 346 clip-items. DexYCB: 100 clips (one
camera each), 3846 frame-items, 390 clip-items. Hand masks: DexYCB's own hand segmentation; HOT3D's hand boxes
(coarser than a hand mask). Thresholds were looked at on the even-numbered clips only ("tuning half"); the other
half is reported separately.

### Frame selection: the evidence for each rule

Single frames, MoGe-2, tuning half. Dimension error median / P90 mm; depth scale "off by" = |MoGe / truth - 1|,
median / P90.

| frames | HOT3D n | HOT3D dim err | HOT3D scale off by | DexYCB n | DexYCB dim err | DexYCB scale off by |
|---|---|---|---|---|---|---|
| hand contact 0 % | 780 | 11.0 / 39.2 | 0.105 / 0.241 | 1399 | 13.6 / 50.7 | 0.082 / 0.193 |
| 0-5 % | 44 | 12.1 / 39.9 | 0.071 / 0.178 | 36 | 17.8 / 59.1 | 0.103 / 0.176 |
| 5-15 % | 94 | 11.5 / 54.3 | 0.108 / 0.255 | 96 | 16.9 / 56.6 | 0.076 / 0.170 |
| 15-40 % | 244 | 17.2 / 70.1 | 0.147 / 0.420 | 209 | 25.1 / 73.4 | 0.113 / 0.292 |
| over 40 % | 293 | 27.8 / 106.5 | 0.226 / 0.779 | 128 | 17.9 / 66.1 | 0.071 / 0.234 |
| at or under 15 % (the rule) | 918 | 11.2 / 41.1 | 0.103 / 0.244 | 1531 | 13.8 / 51.4 | 0.082 / 0.191 |
| over 15 % | 537 | 22.7 / 90.4 | 0.176 / 0.676 | 337 | 21.8 / 71.4 | 0.094 / 0.261 |
| cut off by the image edge | 213 | 19.6 / 83.9 | | 226 | 23.4 / 86.9 | |
| whole in the image | 1242 | 14.0 / 59.7 | | 1642 | 14.2 / 53.1 | |

- "Too close" is not a rule. In round 1 large items in the image looked bad, but only when handled: still,
  hand-free items had the same scale error at every angular size (round 1, n 562: 7-9 % off at the median, P90
  17-21 %, from under 0.008 sr to over 0.06 sr). The hand test carries it.
- Preferring frames where the item rests on a seen plane was tried and changed nothing (10.3 vs 10.1 mm HOT3D,
  13.0 vs 12.7 mm DexYCB), so it is not a rule either.
- What the selection does, all clips: on HOT3D it keeps 1349 frames (10.6 / 36.4 mm, scale off 0.088 / 0.217) and
  rejects 1413 (21.6 / 87.8 mm, 0.145 / 0.615). 31 of the kept frames are of an item that is in fact moving, 445
  of the rejected. On DexYCB it keeps 2763 (13.6 / 47.7 mm) and rejects 1081 (21.1 / 76.1 mm); 37 kept and 498
  rejected frames are of a moving item.

### Before / after

Dimension error median / P90 mm; "all 3" = share of estimates with every dimension within 5 / 10 mm.

| | HOT3D n | HOT3D dim err | HOT3D all 3 within 5 / 10 mm | DexYCB n | DexYCB dim err | DexYCB all 3 |
|---|---|---|---|---|---|---|
| before: one frame (the clip's first), every clip-item | 345 | 15.1 / 68.3 | 2 % / 12 % | 390 | 13.2 / 49.3 | 3 % / 14 % |
| before: the first frame, only clip-items that get a clip estimate | 195 | 12.6 / 49.5 | 2 % / 14 % | 325 | 12.7 / 45.4 | 3 % / 14 % |
| median over all the clip's frames, no selection, every clip-item | 327 | 12.3 / 48.4 | 2 % / 13 % | 389 | 13.1 / 45.5 | 3 % / 12 % |
| median over all frames, clip-items that get a clip estimate | 195 | 10.1 / 32.0 | 3 % / 17 % | 325 | 12.7 / 42.2 | 3 % / 12 % |
| **after: clip estimate** | 195 | **9.4 / 30.9** | 3 % / 20 % | 325 | **12.7 / 43.5** | 4 % / 10 % |
| after, held-out half of the clips | 86 | 9.7 / 34.6 | 2 % / 21 % | 170 | 13.2 / 44.2 | 4 % / 8 % |
| after, tuning half | 109 | 9.0 / 29.4 | 3 % / 19 % | 155 | 12.2 / 42.3 | 5 % / 11 % |
| after, truth round / boxy / irregular (median) | 34 / 55 / 106 | 6.9 / 10.3 / 9.9 | | 66 / 112 / 147 | 8.6 / 11.0 / 17.6 | |
| the same clip estimate on truth depth | 195 | 5.7 / 23.0 | 13 % / 40 % | 325 | 5.0 / 25.0 | 21 % / 50 % |
| per item: median of its clips' estimates | 33 | 6.3 / 21.3 | 12 % / 33 % | 20 | 7.7 / 31.1 | 5 % / 25 % |
| per item, before: median of all its single frames | 33 | 7.9 / 23.0 | 9 % / 30 % | 20 | 6.2 / 31.5 | 15 % / 40 % |

Read honestly:

- A clip estimate exists for 195 of 346 clip-items on HOT3D (56 %) and 325 of 390 on DexYCB (83 %); every item is
  covered by at least one clip. The rest say "not enough good frames" (on HOT3D mostly items held for the whole
  5 s clip).
- On HOT3D the gain over one frame is 15.1 -> 9.4 mm median and 68 -> 31 mm P90, but most of it is the refusal:
  on the same 195 clip-items one frame gives 12.6 mm, a plain median of all frames 10.1 mm, the clip estimate
  9.4 mm.
- On DexYCB nothing is gained (12.7 mm before and after). The cameras are fixed, so ten frames show the same view
  and the same depth-scale error; a median cannot remove an error that all frames share.
- Per item, HOT3D improves 7.9 -> 6.3 mm; DexYCB gets worse 6.2 -> 7.7 mm (20 items; the "before" there pools
  eight camera views of each item, the clip estimates use one camera per clip).
- The reported spread is frame-to-frame agreement only. HOT3D: median 9.1 mm; worst-dimension error 15.7 mm where
  the spread is below its median, 24.4 mm above; 51 % of estimates are within 2 x the spread. DexYCB: 5.9 mm;
  21.8 vs 29.4 mm; only 26 % within 2 x the spread. A scale error common to all frames is not in it, so it is a
  lower bound on the uncertainty, not the uncertainty.

### HOT3D onboarding videos (one still item, the wearer walks around it)

33 clip-items (one per item), 10 frames each, no hands.

| | n | dim err median / P90 mm | all 3 within 5 / 10 mm |
|---|---|---|---|
| one frame (the first) | 33 | 12.0 / 36.5 | 3 % / 18 % |
| every single frame | 330 | 16.1 / 53.8 | 1 % / 7 % |
| clip estimate | 33 | 15.8 / 41.1 | 3 % / 9 % |
| clip estimate with the item's own true depth scale (the bound for any anchor) | 33 | 5.4 / 20.4 | 21 % / 52 % |
| clip estimate on truth depth | 33 | 4.4 / 16.0 | 33 % / 58 % |

The many views do not help because the error is scale: MoGe's depth under the item is off by 18.6 % at the median
here (P90 43 %), worse than in the hand-object clips, and it is off the same way from every side. With the scale
right the same frames give 5.4 mm. No anchor could be tested on this set (one item per scene, and the table
height was not derived for single-item scenes).

### Scale anchors

What is left of the depth-scale error after each anchor. Scale = MoGe depth / truth depth under the item's mask,
times the anchor's correction; "off by" = |scale - 1|, median / P90. Each row compares on the frames where the
anchor exists.

HOT3D (2762 frames with a fit; near = closer than 0.45 m, 527 frames; handled = moving or a hand on it, 1065):

| anchor | frames | n | no anchor: off by | with the anchor: off by | within 5 % / 10 % with |
|---|---|---|---|---|---|
| none | all | 2762 | 0.113 / 0.382 | | 26 % / 46 % |
| none | near | 527 | 0.296 / 1.058 | | 13 % / 24 % |
| none | handled | 1065 | 0.162 / 0.695 | | 20 % / 34 % |
| none | still and hand-free | 1697 | 0.091 / 0.231 | | 30 % / 53 % |
| plane height, per frame | all with a seen plane and a known table | 444 | 0.081 / 0.209 | 0.027 / 0.135 | 73 % / 87 % |
| plane height, per frame | near | 73 | 0.081 / 0.266 | 0.027 / 0.084 | 75 % / 93 % |
| plane height, per frame | handled | 92 | 0.109 / 0.273 | 0.034 / 0.279 | 66 % / 78 % |
| plane height, one scale per clip (the library's) | all | 481 | 0.088 / 0.246 | 0.043 / 0.144 | 57 % / 81 % |
| plane height, one scale per clip | near | 83 | 0.112 / 0.973 | 0.070 / 0.929 | 33 % / 59 % |
| plane height, one scale per clip | handled | 124 | 0.124 / 0.868 | 0.063 / 0.856 | 44 % / 62 % |
| known item, ideal (the other still items' true depth scale) | all | 2701 | 0.110 / 0.359 | 0.029 / 0.245 | 65 % / 79 % |
| known item, ideal | near | 501 | 0.271 / 1.032 | 0.143 / 0.869 | 36 % / 45 % |
| known item, ideal | handled | 1025 | 0.154 / 0.678 | 0.059 / 0.590 | 47 % / 61 % |
| known item, ideal | still and hand-free | 1676 | 0.090 / 0.229 | 0.022 / 0.103 | 77 % / 90 % |
| known item, realistic (other items' clip estimates vs their sizes) | all | 2649 | 0.110 / 0.357 | 0.080 / 0.354 | 35 % / 59 % |
| known item, realistic | near | 494 | 0.255 / 0.849 | 0.204 / 0.879 | 19 % / 32 % |
| known item, realistic | handled | 1004 | 0.155 / 0.634 | 0.132 / 0.693 | 22 % / 42 % |
| known item, realistic | still and hand-free | 1645 | 0.089 / 0.230 | 0.063 / 0.170 | 42 % / 70 % |
| camera poses (device poses, good frames, camera moved >= 3 cm) | all | 1533 | 0.094 / 0.243 | 0.167 / 0.486 | 16 % / 32 % |
| camera poses, camera moved over 20 cm | good frames | 268 | | 0.088 / 0.238 | 27 % / 57 % |

DexYCB (3844 frames; no item is nearer than 0.45 m; handled 703):

| anchor | frames | n | no anchor: off by | with the anchor: off by | within 5 % / 10 % with |
|---|---|---|---|---|---|
| none | all | 3844 | 0.092 / 0.197 | | 28 % / 54 % |
| none | handled | 703 | 0.084 / 0.239 | | 30 % / 56 % |
| plane height, per frame | all with a seen plane | 2790 | 0.095 / 0.190 | 0.023 / 0.143 | 75 % / 85 % |
| plane height, per frame | handled | 414 | 0.092 / 0.267 | 0.054 / 0.237 | 48 % / 65 % |
| plane height, one scale per clip | all | 2716 | 0.098 / 0.192 | 0.038 / 0.195 | 58 % / 76 % |
| plane height, one scale per clip | handled | 514 | 0.080 / 0.233 | 0.100 / 0.250 | 30 % / 50 % |
| known item, ideal | all | 3816 | 0.091 / 0.197 | 0.023 / 0.128 | 75 % / 87 % |
| known item, ideal | handled | 699 | 0.084 / 0.234 | 0.090 / 0.242 | 39 % / 54 % |
| known item, realistic | all | 3764 | 0.092 / 0.196 | 0.063 / 0.225 | 42 % / 67 % |
| known item, realistic | handled | 684 | 0.082 / 0.220 | 0.098 / 0.265 | 28 % / 51 % |
| hand as a ruler (true palm lengths, labelled 2-D keypoints, >= 2 palm pairs seen) | all | 1717 | 0.095 / 0.196 | 0.165 / 0.553 | 19 % / 36 % |
| hand as a ruler | hand within 15 cm of the item | 407 | 0.096 / 0.250 | 0.113 / 0.519 | 30 % / 47 % |

The clip estimate with an anchor applied (dimension error median / P90 mm, clip-items where both exist):

| anchor | HOT3D n | without | with | DexYCB n | without | with |
|---|---|---|---|---|---|---|
| plane height (camera height above the table known) | 43 | 8.3 / 21.1 | 5.7 / 22.1 | 254 | 12.4 / 40.9 | 8.2 / 33.5 |
| known item, realistic | 189 | 9.4 / 30.8 | 8.9 / 29.5 | 317 | 12.7 / 43.8 | 10.9 / 42.5 |
| camera poses | 177 | 8.9 / 30.7 | 18.9 / 65.8 | | | |
| hand as a ruler, per frame, over frames with the hand seen | | | | 234 | 13.0 / 43.0 | 19.7 / 67.7 |
| perfect scale (the item's own; the bound) | 195 | 9.4 / 30.9 | 7.0 / 27.3 | 325 | 12.7 / 43.5 | 7.6 / 35.3 |

What this says:

- **Plane height helps and is kept** (`anchor_from_plane_height`): it brings the clip estimate close to the
  perfect-scale bound on DexYCB (12.4 -> 8.2 mm; the bound is 7.6 mm) and cuts HOT3D's from 8.3 to 5.7 mm on its
  43 clip-items. It needs the camera's
  real height above the table: true for a fixed camera, not known for glasses unless the wearer's eye height and
  the table height are calibrated (or a metric SLAM gives it). On HOT3D the table could be found from the truth
  poses in only part of the clips, hence n 43.
- **A known item helps a little and is kept** (`anchor_from_known_item`): with the reference's exact depth scale
  it would be as good as the plane (0.022 off for still items), but the reference is itself measured through the
  same fit, so the realistic gain is 0.089 -> 0.063 (HOT3D) and 12.7 -> 10.9 mm on DexYCB's clip estimate.
- **Neither scene anchor fixes near or handled frames.** A hand-held item close to the glasses is scaled
  differently from the table and from the other items in the same image (HOT3D near frames, ideal known item:
  still 0.143 off at the median, P90 0.87). That is why frame selection, not an anchor, deals with them.
- **The hand as a ruler made it worse and is not in the library** (code kept in `asset_clip_score.py`). The
  hand is at the item's depth scale (hand's depth scale / item's: 0.995 median, off by 0.026 / 0.079, n 407), so
  the idea is sound, but 6-10 cm palm lengths read through MoGe's own points are too noisy (0.165 off vs 0.095
  without), even with the true palm lengths and labelled keypoints. Only the wearer's-own-hand case was testable
  per frame (DexYCB subject 1); a population-mean hand would add about 6 % on top (palm size across the 7 HOT3D
  participants in our clips: coefficient of variation 6.4 %, largest deviation from the mean 8.9 %). HOT3D's hand
  joints were not usable here (they need Meta's hand toolkit, which was not installed on the desktop).
- **Scale from camera poses made it worse and is not in the library**: 0.094 -> 0.167 off; only with over 20 cm
  of camera movement does it break even (0.088). The seen side's centroid is not a fixed point of the item, and
  MoGe's scale changes from frame to frame.

Carry-over to Ray-Ban clips: frame selection and the median carry over as they are (they need a hand mask, which
SAM 3 gives). The known-item anchor carries over once the item memory holds sizes. The plane anchor carries over
only with a known camera height. The camera-pose anchor would not carry over (no metric poses) and did not help
anyway.

### Shape

The round / boxy / irregular call stays weak with several frames: the clip's majority class agrees with the truth
mesh's class in 57 % (HOT3D, n 195; single frames 52 %), 60 % (DexYCB, n 325; 53 %) and 64 % (onboarding, n 33;
56 %).

So the size no longer leans on it. Dimension error median / P90 mm by which hidden-side completion is used:

| rule | HOT3D (n 195) | DexYCB (n 325) | onboarding (n 33) | DexYCB, truth depth |
|---|---|---|---|---|
| frames' majority class picks | 10.1 / 32.0 | 12.7 / 43.8 | 16.7 / 42.8 | 5.0 / 25.0 |
| cylinder only if over 80 % of frames say round (**kept**) | 9.4 / 30.9 | 12.7 / 43.5 | 15.8 / 41.1 | 5.0 / 25.0 |
| always the box | 9.4 / 30.9 | 12.8 / 43.8 | 13.4 / 39.7 | 5.2 / 28.3 |
| always the cylinder | 15.0 / 49.0 | 18.1 / 68.6 | 25.3 / 70.0 | |
| the better of the two per clip-item (a perfect class call) | 9.3 / 28.9 | 12.1 / 40.2 | 14.9 / 40.8 | |

A wrongly used cylinder adds a hidden half that is not there; a wrongly used box only loses part of a curved
back, so the cylinder needs a strong vote. Even a perfect class call would gain under 1 mm at the median.

Which primitive to build (Chamfer median / P90 mm of the clip's primitive against the truth mesh):

| primitive | HOT3D (n 195) | DexYCB (n 325) | onboarding (n 33) |
|---|---|---|---|
| the majority class's (box unless the class is round) | 8.9 / 20.2 | 7.9 / 17.5 | 12.5 / 24.2 |
| always the box | 10.1 / 20.4 | 8.2 / 15.5 | 12.7 / 25.9 |
| always the cylinder | 9.4 / 28.4 | 11.9 / 30.5 | 16.3 / 41.5 |
| the one with the lower residual | 7.7 / 19.8 | 8.5 / 21.3 | 11.2 / 24.2 |
| the better of the two (bound) | 6.8 / 15.7 | 7.3 / 13.6 | 11.2 / 24.2 |

No rule wins on all three sets (majority class is best on DexYCB, lower residual on HOT3D and onboarding), and the
differences are about 1 mm, so the library does not pick a primitive: it returns both.

The output holds both primitives and their residuals (`cylinder_size_m`, `box_size_m`, `rel_residual_*`) and
the class with its vote share. A convex hull fused over frames was not built: it needs the item's pose in every
frame, which this pipeline does not estimate.

## In the factory (round 3, 2026-12-09)

The clip estimator is wired into the sim-build stage (`roplay/factory/sim_build.py`, stage version 3).

### What the stage does

- The evidence stage takes item clips next to (or instead of) take specs: `stage_options.evidence.clips`. A clip
  shows an item, not what was done with it: its items count as seen, not as takes (a clips-only job sets
  `min_takes: 0`).
- For every task item found in a clip, sim-build calls `estimate_item_from_clip` and stores the result under
  `outputs["item_assets"][item]` (and in scene.json): the estimate (`ClipEstimate.as_dict()`), the clip, the depth
  model, the anchor used, the uncertainty, and for dataset clips the truth size and the error.
- An item with **no twin kind** gets a body of the measured size: a box (lying on its largest face), or a cylinder
  when the size used the cylinder's hidden half. It is written to scene.json under `measured_kinds` and is in the
  twin's kinds (`roplay.sim.tabletop.KINDS`) only while tables are built (`with scene_kinds(recipe):`). Tables
  are then "random" ones: the demo table has its own fixed draw of items.
- An item **with a twin kind** keeps it. The measured size is stored next to the kind's catalogue size with the
  difference (`catalogue_dims_mm`, `delta_mm`).
- No trustworthy estimate for an item that needs one: verdict `needs_human`, `outputs["need"]` = the item, what
  is needed ("frames of the item at rest with no hand on it") and the estimator's reason; every frame's reject
  reasons are in the stored estimate.
- Uncertainty in the output: `dims_spread_mm` (frame-to-frame), `scale_off_median` / `scale_off_p90` (the scale
  error left with this anchor: none 0.09 / 0.20, plane height 0.04 / 0.16, known item 0.06 / 0.20; from the
  "Scale anchors" tables, still hand-free frames, the worse of the two sets), and `dims_sigma_mm` = these
  combined per dimension with the unseen-side share added in round 4 (the proof table below predates it).
- Anchors from the job spec: `sim_build.assets.camera_height_m` (or `camera_height_m` in the clip's clip.json),
  and `sim_build.assets.known_item = {"item": ..., "dims_m": [...]}`; without `dims_m` the size is looked up in
  the item memory (`roplay.storage.item_memory`, its remembered extents). The memory lookup is written but was
  not exercised on a real memory file.

### Where the inputs come from (`roplay/factory/assets/provider.py`)

Two small interfaces: `MaskSource` (frames; per frame and item the item's mask, the other items' masks, the hand
mask) and `DepthModel` (metric points for a frame). One on-disk format, the clip folder (clip.json, and per frame
rgb.jpg, mask_<key>.png, hand.png, optional frame.json with K, optional points.npy), is what every source writes:

- dataset clips: `asset_bench.py export-clip` writes a benchmark clip as a clip folder, with truth sizes;
- MoGe-2 + given masks: `MoGe2` (CUDA, or MPS / CPU on a Mac) over any clip folder;
- `StoredPoints` reads points a depth model already wrote; `TruthDepth` is the datasets' truth depth.

The Ray-Ban path: a pass on the Mac writes the same clip folder from its own frames, with masks from the SAM 3
segmenter that is already in the repo (`roplay/perception/eyes/segment.py`, `MlxSam3` on the Mac: `text(phrase)`
for the item and for "hand"). That writer is not built in this round, and nothing in this round touched Ray-Ban
frames.

### Running on the Mac

MoGe-2 lives in `~/.venvs/roplay-factory-depth` (torch + moge, no pydantic or mujoco); the factory runs in the
repo's venv (no torch). So depth is its own step, then the stage reads the stored points:

    HF_HUB_OFFLINE=1 ~/.venvs/roplay-factory-depth/bin/python scripts/factory/asset_points.py CLIP_FOLDER
    python scripts/factory/asset_stage_proof.py CLIPS_DIR --root JOBS_ROOT        # or a job spec of your own

Measured on the Mac (MPS, full precision): 10 frames in 31 s, 9.5 s for the first frame with the model load, then
2.2 s per frame (both 640 x 480 and 1024 x 1024). Sizes from the Mac's points agree with the desktop's (CUDA,
half precision) to 1 mm on the two clips tried.

The stall seen on 2026-12-08 (the process at 0 % CPU after 3 frames, then again at model load) did not come back:
the same command ran 35 frames in 80 s on 12-09, with and without `HF_HUB_OFFLINE=1`. Its cause is not known;
the Mac was shared with other jobs both days. If it recurs: one MoGe process at a time, and `HF_HUB_OFFLINE=1`
rules the network out.

### Proof: factory jobs on real clips

Three benchmark clips exported as clip folders (`~/roplay_data/asset_clips/`; MoGe-2 points from the desktop),
jobs run through intake -> evidence -> sim_build on the Mac (`asset_stage_proof.py`; jobs under
`~/roplay_data/factory_asset_proof/`; the full table is `results/asset_bench/2026-12-09/stage_proof.md`). The
clips were picked to have both an item that gets a size and one that does not; clip-002521's errors are better
than the HOT3D median, clip-002041's and the DexYCB clip's are worse.

| job | item | verdict | twin body | measured mm | sigma mm | truth mm | error mm | catalogue mm (delta) | anchor | frames used |
|---|---|---|---|---|---|---|---|---|---|---|
| hot3d_521 | parmesan can | pass | kind `can` | 97 x 69 x 69 | 12 x 12 x 11 | 102 x 66 x 66 | 6 x 3 x 2 | 122 x 66 x 66 (-25, +4, +2) | none | 5 of 8 |
| hot3d_521 | white mug | pass | new box 106 x 94 x 82 | 106 x 94 x 82 | 10 x 9 x 8 | 106 x 92 x 90 | 1 x 3 x 9 | | none | 3 of 10 |
| hot3d_521_need | keyboard | needs_human | none | none: 0 of 10 good frames | | 429 x 129 x 20 | | | | 0 of 10 |
| hot3d_041 | soup can | pass | kind `can` | 91 x 77 x 66 | 15 x 8 x 14 | 82 x 66 x 66 | 9 x 11 x 1 | 122 x 66 x 66 (-31, +10, +0) | none | 6 of 8 |
| hot3d_041 | ranch bottle | pass | kind `bottle` | 172 x 70 x 32 | 17 x 7 x 4 | 147 x 64 x 44 | 25 x 6 x 12 | 200 x 64 x 64 (-28, +6, -32) | none | 4 of 9 |
| hot3d_041 | potato masher | pass | new box 328 x 90 x 74 | 328 x 90 x 74 | 30 x 16 x 23 | 286 x 89 x 89 | 42 x 0 x 15 | | none | 4 of 10 |
| hot3d_041 | bowl | pass | new box 321 x 308 x 135 | 321 x 308 x 135 | 29 x 29 x 13 | 280 x 280 x 130 | 41 x 28 x 6 | | none | 3 of 10 |
| hot3d_041_known_can | ranch bottle | fail (table check) | kind `bottle` | 154 x 63 x 28 | 11 x 5 x 3 | 147 x 64 x 44 | 7 x 1 x 15 | 200 x 64 x 64 (-46, -1, -36) | known item: soup can | 4 of 9 |
| hot3d_041_known_can | potato masher | fail (table check) | new box 294 x 80 x 67 | 294 x 80 x 67 | 19 x 13 x 20 | 286 x 89 x 89 | 8 x 9 x 23 | | known item: soup can | 4 of 10 |
| hot3d_041_known_can | bowl | fail (table check) | new box 288 x 276 x 121 | 288 x 276 x 121 | 18 x 18 x 8 | 280 x 280 x 130 | 8 x 4 x 8 | | known item: soup can | 3 of 10 |
| dexycb_153103 | cracker box | pass | new box 235 x 186 x 76 | 235 x 186 x 76 | 22 x 17 x 12 | 214 x 164 x 72 | 21 x 22 x 4 | | none | 10 of 10 |
| dexycb_153103 | mustard bottle | pass | kind `bottle` | 176 x 79 x 59 | 18 x 8 x 5 | 192 x 96 x 58 | 16 x 17 x 2 | 200 x 64 x 64 (-24, +15, -5) | none | 10 of 10 |
| dexycb_153103 | power drill | pass | new box 204 x 116 x 70 | 204 x 116 x 70 | 18 x 13 x 7 | 187 x 184 x 57 | 17 x 68 x 14 | | none | 10 of 10 |
| dexycb_153103_height | cracker box | pass | new box 221 x 176 x 71 | 221 x 176 x 71 | 11 x 8 x 10 | 214 x 164 x 72 | 8 x 12 x 0 | | camera 0.900 m above the table | 10 of 10 |
| dexycb_153103_height | mustard bottle | pass | kind `bottle` | 165 x 74 x 56 | 10 x 5 x 2 | 192 x 96 x 58 | 26 x 22 x 2 | 200 x 64 x 64 (-35, +10, -8) | camera height | 10 of 10 |
| dexycb_153103_height | power drill | pass | new box 193 x 110 x 67 | 193 x 109 x 67 | 8 x 9 x 4 | 187 x 184 x 57 | 6 x 75 x 10 | | camera height | 10 of 10 |
| dexycb_153103_need | large clamp | needs_human | none | none: 0 of 10 good frames | | 202 x 165 x 36 | | | | 0 of 10 |

What the proof shows, and does not:

- The stage stores the estimate, builds the body, and stops with the named need (`hot3d_521_need`,
  `dexycb_153103_need`: "keyboard: need frames of the item at rest with no hand on it (not enough good frames: 0 of
  10 (need 3))").
- The catalogue delta is useful as it stands: the twin's `can` is 122 mm tall, the two HOT3D cans are 82 and
  102 mm, and the job says so (-31, -25 mm).
- Anchors act as measured: the known soup can takes the bowl from 41 x 28 x 6 mm off to 8 x 4 x 8; the camera
  height takes the cracker box from 21 x 22 x 4 to 8 x 12 x 0.
- The sigma is not a bound: the power drill is 68-75 mm short in one dimension (one fixed camera; why was not
  looked into) with a sigma of 9-13 mm; the mustard bottle got worse with the camera
  height (16 x 17 -> 26 x 22 mm), because it was already too small and the anchor shrinks everything.
- The table check is a real gate for measured bodies: with the bowl as a 29 cm box, one of two random tables
  failed ("bowl_0: moved 31.7 cm while settling": the random table's layout is made for hand-sized items).
- Random tables vary each item's size by +-8 % (their own domain randomisation), so a built body is the measured
  size times 0.92-1.08.

### Not wired yet

- The teacher and gate stages do not know measured kinds: a stage that builds tables from scene.json has to wrap
  that in `with scene_kinds(recipe):` (they are another agent's files in this round). Until then a job with a
  measured body stops being meaningful after sim-build.
  Done on branch factory-integration (2026-12-09): every stage builds its tables through
  `roplay.factory.tables.job_tables(job)`, a measured body goes on "stationary" tables instead of "random" ones, and
  two measured-body jobs ran to a gate verdict (docs/research/skill_factory_runner.md, "Table kinds, measured
  bodies downstream, the stationary table").
- The body is a box or a cylinder, upright cylinder or flat-lying box: the item's real resting pose and any
  finer shape are not carried over.
- The Ray-Ban clip-folder writer (frames + SAM 3 masks + hand masks) is not built.
- The item-memory lookup for the known-item anchor has no test on a real memory file.

## Size sources, the robot's depth camera, the Ray-Ban path (round 4, 2026-12-09)

### One size of record, from ranked sources

Every size is remembered with its source, its uncertainty and when it was taken; one table ranks the sources
(`roplay.storage.item_memory.SIZE_SOURCES`), and the size of record is the best-ranked source's latest
measurement (`size_of_record`). The ranking is the user's ruling of 12-09.

| rank | source | what | default 1-sigma (share of each side) |
|---|---|---|---|
| 1 | `robot_depth` | the robot's own depth camera, the same fit on real depth | 0.12 |
| 2 | `catalogue` | this very item's catalogue entry or known mesh | 0.02 |
| 3 | `video_anchored` | glasses video with a scale anchor | 0.15 |
| 4 | `video` | glasses video, the depth model's own scale | 0.20 |
| 5 | `default` | a stand-in: the nominal size of a generic kind | 0.30 |

- Item memory (`roplay/storage/item_memory.py`, added to, nothing removed): `record_size(item, dims, source, sigma)`
  writes one "size" line; `ItemRecord.sizes` keeps them all and `ItemRecord.size()` is the size of record. A line
  that becomes the size of record says what it replaced and by how much (`replaces`, `delta_mm`). Older readers
  skip "size" lines; `sig` (the extents used for matching) is unchanged.
- Sim-build lists every size it knows for an item under `item_assets[item]["sizes"]` (the twin kind's nominal size
  as `default`, the video's, a `catalogue` size from the job spec, and whatever the item memory holds) and
  `size_of_record`; a new body is built from the size of record, so a remembered robot measurement replaces the
  video's. `sim_build.assets.remember: true` writes the video's size to the item memory (off by default).
- A choice to confirm: a generic twin kind's nominal size ("can" = 122 x 66 x 66) is treated as `default`, not as
  `catalogue`, because it is not a measurement of the item (the proof jobs' cans were 82-110 mm). An item that has
  a twin kind still keeps that kind as its body in this round; only the recorded size of record changes.

### The robot's depth camera (`roplay/factory/assets/robot_look.py`)

`size_from_looks([look_observation(depth, K, mask, others, hand), ...])`: the same per-look fit and look
selection as the video path on real depth; one good look is enough. Its sigma is the spread across looks plus 12 %
of each side: the measured single-look error of this fit on a real depth camera (DexYCB's RealSense, still items,
no hand, n 310: 68 % of dimensions within 12.4 %, median 6.7 %).

Measured on the 30 saved robot looks of 11-30 (`data/robot/items_1130`, head colour 640 x 400 + registered depth;
masks from the repo's SAM 3 on the Mac, the item's name as the phrase, the instance under the answer key's pixel;
`scripts/factory/asset_robot_looks.py`; outputs in `~/roplay_data/asset_robot_looks_1130/`). **There is no size
truth for these looks** (the answer key names items and where they are), so this is repeatability and the
difference to the twin kind, not accuracy. 133 item views; 100 gave a size; 33 had no mask under the answer's
pixel; none was rejected by the look selection.

| item | views with a size | size, all looks mm | single-look spread (robust SD) mm | twin kind nominal mm (measured - nominal) |
|---|---|---|---|---|
| red can | 16 | 131 x 77 x 71 | 1 x 10 x 8 | can 122 x 66 x 66 (+9, +11, +5) |
| gold can | 9 | 130 x 72 x 67 | 5 x 4 x 6 | can (+8, +6, +1) |
| blue can | 9 | 130 x 62 x 54 | 4 x 4 x 3 | can (+8, -4, -12) |
| white cube | 18 | 84 x 80 x 74 | 3 x 3 x 2 | cube 55 x 55 x 55 (+29, +25, +19) |
| rubik's cube | 6 | 69 x 62 x 56 | 4 x 1 x 3 | cube (+14, +7, +1) |
| white paper cup | 14 | 117 x 93 x 84 | 3 x 6 x 3 | paper cup 95 x 80 x 80 (+22, +13, +4) |
| white sock roll | 10 | 103 x 84 x 62 | 42 x 41 x 16 | sock roll 80 x 70 x 70 (+23, +14, -8) |
| teal sock roll | 5 | 167 x 140 x 109 | 5 x 11 x 20 | sock roll (+87, +70, +39) |
| black pipe | 8 | 215 x 58 x 24 | 13 x 4 x 13 | |
| black car part | 2 | 192 x 109 x 20 | 15 x 62 x 13 | |
| mushroom | 3 | 271 x 199 x 90 | 2 x 10 x 16 | |

- Rigid items repeat to 1-6 mm from look to look (the cans' 8-10 mm is the diameter read two ways).
- The one item with a known size, the Rubik's cube (57 mm), comes out 69 x 62 x 56: +12, +5, -1 mm (n 6 looks).
  At about 1 m the head camera sees it about 17 px wide (3.3 mm per pixel), so +12 mm is under 4 px; it is also
  1.75 x the 12 % sigma. One item is not an accuracy figure.
- The sock rolls and the mushroom are not believable (a sock roll is not 167 mm): soft or dark items, and masks
  that were not checked by eye. The video-side hand rule also never fired, though the answer key notes hands on
  items in several looks; the "hand" phrase on these head-camera frames was not checked either.
- So the ranking makes the robot's depth camera the size of record, but its accuracy on the robot is not yet
  measured. It needs a few items of known size in front of the robot (robot-day), not more saved looks.

### The Ray-Ban path, on the Mac only

    HF_HUB_OFFLINE=1 ~/.venvs/roplay-eyes/bin/python scripts/factory/asset_clip_from_video.py TAKE.mp4 --spec SPEC.json --out ~/roplay_data/asset_clips_rayban/TAKE
    HF_HUB_OFFLINE=1 ~/.venvs/roplay-factory-depth/bin/python scripts/factory/asset_points.py ~/roplay_data/asset_clips_rayban/TAKE
    python scripts/factory/asset_clip_report.py ~/roplay_data/asset_clips_rayban        # every clip item's size
    # a job: stage_options.evidence.clips = ["~/roplay_data/asset_clips_rayban"]

The writer (`provider.write_clip_folder`) takes 12 frames spread over the take (scaled to 1024 px on the long
side), asks the repo's segmenter for each item the take spec names (the phrase's best instance; with several, the
one nearest to the frame before) and for "hand", and writes the clip folder. Three Python environments are
involved (segmenter, depth model, factory), each its own command. Frames, masks and points stay under
`~/roplay_data`; nothing went to the desktop or anywhere else, and no footage is in the repo. No intrinsics are
given for the Ray-Ban, so MoGe guesses the field of view. MoGe-2 took 3.1 s per frame on these frames.

The 8 takes of 12-08 (96 frames). Per clip and item (`results/asset_bench/2026-12-09/rayban_clips.md` has all 30):
25 clip-items got a size, 5 did not (2 never found by the segmenter: "teal toy", "green toy" in one take; 3 with
fewer than 3 good frames). Across takes:

| item (as the take specs name it) | takes with a size | median size mm | range over takes mm |
|---|---|---|---|
| red can | 4 | 93 x 61 x 57 | 86-110 ; 60-62 ; 56-59 |
| white cube | 4 | 74 x 68 x 46 | 70-81 ; 67-77 ; 42-56 |
| white cup | 3 | 96 x 73 x 66 | 95-100 ; 71-85 ; 49-82 |
| black marker | 2 | 169 x 18 x 18 | 168-171 ; 18-19 ; 18-18 |
| white toy | 2 | 67 x 64 x 50 | 64-70 ; 60-68 ; 46-54 |
| white can | 2 | 71 x 63 x 60 | 69-72 ; 55-71 ; 51-69 |
| teal can | 2 | 63 x 59 x 51 | 56-71 ; 49-68 ; 36-66 |
| rubik's cube | 1 | 55 x 50 x 32 | |

Against the two rough truths: the Rubik's cube (57 mm) is 55 x 50 x 32, so -2, -7 and -25 mm; the red mini can
(about 87 x 54) is 93 x 61 x 57 at the median, +6 and +7 mm, with its length ranging 86-110 mm over four takes.
The short third side of the cubes (32-46 mm for cubes of 57 and more) appears in every take although the table
plane is found: the depth model puts the cube's top too close to the table. That fits the flattened relief
measured in round 1 (MoGe keeps a median 0.88 of the true relief under the mask, P10 0.47), but it was not
checked on these frames. The other sizes have no truth.

The real `clear_table` job (items can, paper cup, cube, sock roll; the 8 take specs + the 8 clips), through
evidence -> sim_build (`~/roplay_data/factory_asset_proof/clear_table_rayban`): evidence passes (8 takes, 8 clips
with 96 frames), sim-build passes (2 / 2 demo tables stand).

| task item | clip item used | measured mm | sigma mm | good frames | twin kind nominal mm (delta) | size of record |
|---|---|---|---|---|---|---|
| can | red can (take 8a4fa535; "black can" also matches) | 110 x 62 x 59 | 19 x 9 x 10 | 8 of 11 | can 122 x 66 x 66 (-12, -4, -8) | video |
| paper cup | white cup | 95 x 85 x 82 | 18 x 15 x 14 | 5 of 11 | paper cup 95 x 80 x 80 (0, +5, +2) | video |
| cube | white cube | 81 x 77 x 42 | 12 x 12 x 18 | 10 of 11 | cube 55 x 55 x 55 (+26, +22, -13) | video |
| sock roll | none: no clip names a sock roll (the specs call them "white can", "teal can") | | | | sock roll 80 x 70 x 70 | default |

No needs: every task item has a twin kind. Two more jobs on the same clips show the other paths
(`rayban_new_items2`, `rayban_need2`): "black marker" and "white toy" have no twin kind and get new bodies (a lying
box 171 x 19 x 18 and a box 70 x 68 x 46; 2 / 2 random tables stand); "green toy" is named in a take but never
found by the segmenter, and the job stops with `needs_human`: "green toy: need frames in which the item is found".
Two faults found on the way and fixed: an item named exactly in one clip was matched to a different item with the
same last word in another clip ("green toy" took the "white toy"'s size), and a measured marker built as an
upright cylinder fell over in the table check (round items over 4 diameters long are now lying boxes).

The mask source's names are the weak point: the take specs' item names come from a VLM, and two of them are wrong
kinds ("white can" and "teal can" are sock rolls), so the task's "sock roll" is measured in no take.

### The power-drill miss, and an honest sigma

The cause is the viewpoint, not the depth. The drill is L-shaped and about 187 x 184 x 57; from DexYCB's eight
fixed cameras the same fit on truth depth gives, per camera (still, over 90 % visible frames): 198 x 170 x 43,
184 x 177 x 43, 178 x 175 x 54, 178 x 168 x 53, 174 x 167 x 54, 182 x 178 x 22, 163 x 141 x 52 (the proof clip's
camera) and 129 x 49 x 18 (seen almost edge-on). A camera that never moves sees the same side in every frame, so
the frames agree with each other (spread 9 mm) on a size that leaves out what is hidden; MoGe then lost more of
the middle side (110 mm).

The spread cannot show that, so sigma now has a third part (`clip.py`: `MIN_VIEW_CHANGE`, `UNSEEN_REL`): the
estimate records how much the viewpoint changed across the frames used (how far the item's seen centroid moves
in the camera frame, over its distance), sets `single_view` when it did not (under 0.05), and adds 20 % of each
side to sigma for a single view, 10 % otherwise. Share of dimension errors within 1 / 2 sigma on the clip run
(the two shares were chosen on these same clips, so this is a fit, not a test):

| | n clip-items | before | after |
|---|---|---|---|
| HOT3D | 195 | 56 % / 85 % | 71 % / 92 % |
| DexYCB (296 of 325 single-view) | 325 | 39 % / 67 % | 68 % / 90 % |
| HOT3D onboarding | 33 | 47 % / 84 % | 62 % / 94 % |

The drill's middle side is still 3 sigma off with the new sigma (75 mm against about 24 mm): it is a tail case
that is now flagged (`single_view`) rather than explained away. The fit's own residual does not predict such
misses (tried: no trend), so nothing is keyed on it.

### Not done in round 4

- The robot's depth camera has no accuracy number yet (one item of known size, +12 mm); the hand rule and the
  masks on robot looks were not checked by eye.
- Nothing writes robot measurements into the item memory at run time: `size_from_looks` and `record_size` exist,
  the robot-side call (after a look, with the eyes' own masks) is not wired, and nothing ran on the robot or Thor.
- Items with a twin kind keep the kind's body even when a better size of record exists.
- The teacher and gate still do not wrap table building in `scene_kinds` (theirs to do).
- Ray-Ban: no camera intrinsics, no scale anchor used, and masks were not checked frame by frame.
- The desktop was not reachable this round (its SSH now asks for a browser login), so the drill analysis used the
  stored per-frame results, not the mesh.

## Shapes: the shape step, and what limits a pick (round 5, 2026-12-09, branch asset-shapes)

Sizes from video are good to 6-13 mm; the measured bodies still failed the planner's pick gate (white mug as a box
0/38, black marker as a lying box 0/31). This round asked whether a better shape would pass, with the gate as the
only judge. Full tables, reasons and what was not verified: `results/asset_bench/2026-12-09/shapes.md`.

### The answer: not the shape

The gate's code on one body at a time (`scripts/factory/asset_shape_gate.py`: stationary tables, seeds 1000-1029,
30 cases a body, the planner's pick skill with torso on and every arm). Truth mesh = the dataset's own model as
convex parts (CoACD); box = the sim build's primitive at the same size.

| item | truth mesh | box, same size | what stops it |
|---|---|---|---|
| white mug (HOT3D) | 2/30 | 0/30 (video size: 0/30) | slips at the lift (16-20 of 30) with either body; also at a third of the mass. 91-107 mm across against 108 mm of opening; no rim or handle grip exists |
| whiteboard marker (HOT3D), lying | 0/30 | 0/30 | 18 mm high: out of reach for every grip (29 of 30), the fingertips would be in the table. Standing on its end the same mesh is picked 18/30 |
| dvd remote (HOT3D) | 0/30 | 0/30 | 25 mm high: the same |
| mouse (HOT3D) | 0/30 | 1/30 | slips (8) or is not reached, mesh and box alike |
| power drill (YCB) | 0/4 | 0/9 | the planner takes a mesh item as its bounding box: 187 x 184 mm, too wide |
| banana (YCB) | 0/30 | 7/30 | as a mesh its box was 109 mm across (it lies at an angle in its file): too wide in 18. Squared up with its footprint (now done for every mesh body): still 0/30 |
| whiteboard eraser (HOT3D) | 0/30 | 1/30 | 37 mm high: not reached, or slips |
| white toy (Ray-Ban, no truth) | | 17/30 (video size) | its TRELLIS mesh of 12-08, scaled to the video size: 0/30 (slips 13) |

- No truth mesh does usefully better than its box. The planner never sees the shape: `SimSkills.perceive` hands it a mesh item's
  bounding box (shape "unknown"), and it plans side and top pinches of that box. The mesh only changes what the
  fingers touch.
- What does change the result is how the item rests (the marker: 0/30 lying, 18/30 standing) and, for a
  generated mesh, how wrong its proportions are (the toy's mesh is 2.0 x flatter than the measured size).
- So the plan's later steps were not done: hollow / handled primitives, library matching, generated meshes. Each
  would end as a collision shape the planner does not read. They become worth doing when grips are made from the
  shape (a rim or handle pinch, a drill's handle, a low pinch for a lying pen): planner work, not asset work.
- Library matching was measured offline only: the right mesh among 54 (HOT3D + YCB) is nearest by measured size
  alone in 26-30 % of clip estimates (in the first three: 50-61 %); with the kind of thing known exactly, 69-76 %.

### What was built (kept, because the next sources of shape plug into it)

- `roplay/factory/assets/body.py`: `Body` (box / cylinder / mesh, with the provider that proposed it and its
  confidence); a mesh -> twin body: put in its likeliest resting pose when its up axis is not known (a
  generator's mesh), laid down if slender, squared up with its footprint (the planner's box is then the tight
  one), split into convex parts (CoACD, the `ycb_mug` settings), written as an asset folder in the
  format of `configs/items/`, cached per mesh file. `scripts/vid2sim/build_mesh_item.py` now calls the same code.
- `roplay/factory/assets/shapes.py`: the shape step. `choose_body(query, options)` asks providers in the job's
  order and takes the first proposal over that provider's bar; the primitive is always last. Providers:
  `primitive` (the old `body_of`, unchanged results) and `mesh_file` (a mesh in a folder named after the item, with
  a sidecar confidence: where a generator's or a library's mesh goes in; declined when it needs more than 1.5 x
  uneven scaling to take the measured size). A new source is one class in `PROVIDERS`.
- Sim build (stage version 4): a measured item's body comes from `choose_body`; with no `assets.shape` option the
  bodies are the ones it made before. `item_assets[item]["body"]` records the provider, its confidence and what
  every provider said (`shape_tried`); `measured_kinds[kind]` may carry `mesh`.
- Mesh bodies on a job's tables: `ItemMeas.shape` takes "mesh" (`mesh`: the asset; `tabletop.KIND_MESHES` gives a
  measured kind its asset), `tables.scene_kinds` passes a measured kind's mesh on (3 lines there),
  `mesh_items.asset` reads an asset folder by absolute path, stationary tables turn a mesh item any way round.
- `scripts/factory/asset_shape_gate.py` (the gate on one body; takes the shared sweep lock) and
  `scripts/factory/asset_mesh_crops.py` (masked crops of an item, the only thing a generator elsewhere is sent).
- Tests: `tests/test_factory_assets_shapes.py`, one more in `tests/test_factory_assets_stage.py`.

### Not done

- No estimate of how an item rests (standing or lying), the one asset-side thing the gate result asks for.
- No library provider, no hollow or handled primitive, no generator run (TRELLIS, SAM 3D Objects). The commands
  for a generator run are in `shapes.md`.
- No job was run end to end with a mesh body; the two measured-body jobs were not re-run and still fail their gate.

## Re-run

On the GPU desktop (`source ~/roplay_agents/factory/bench/env.sh`; the code copy is `bench/repo`):

    python scripts/factory/asset_bench.py prep hot3d --clips --root ~/roplay_agents/factory/datasets/hot3d --out OUT
    python scripts/factory/asset_bench.py prep dexycb --clips --root ~/roplay_agents/factory/datasets/dexycb --out OUT
    PYTHONPATH=~/roplay_agents/factory/bench/pylibs python scripts/factory/asset_bench.py depth --out OUT --known-fov-only
    OMP_NUM_THREADS=1 python scripts/factory/asset_bench.py observe --out OUT --workers 8
    python scripts/factory/asset_clip_score.py OUT/obs.jsonl --chamfer --write OUT/clip_rows.jsonl > OUT/clip_summary.md

(`prep hot3d_ref` for the onboarding videos, in its own OUT.) Without the datasets, the stored observations are
enough for everything but Chamfer:

    python scripts/factory/asset_clip_score.py results/asset_bench/2026-12-09/obs.jsonl.gz

Time: MoGe-2 0.043 s per frame on the 5090; the per-frame fit about 0.5 s on one core; observing 5239 frame-items
(two fits each) took about 12 minutes with 11 workers; the aggregation itself is milliseconds.

## Still unmeasured

- Anything on Ray-Ban frames, and with SAM 3 masks and SAM 3 hand masks instead of the datasets' own.
- A hand anchor from a metric hand-pose model (the hand is at the item's scale; only reading it through MoGe's
  points failed), and the population-mean hand per frame.
- The plane anchor with a camera height that is only roughly known (it was tested with the exact height).
- Any anchor on the onboarding videos, where the scale error is largest.
- A second depth model; multi-view fusion that uses the item's pose; SAM 3D Objects.
- DexYCB beyond subject 1; HOT3D beyond 63 clips; the onboarding "down" and dynamic sequences.
- TRELLIS on clips (round 1 only, single crops).
