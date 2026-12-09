# Item assets from egocentric video: the benchmark and the clip estimator

Question: how well can an item's size and coarse shape for the twin be read from glasses video, measured against
truth that nobody measured by hand? Two open datasets with ground-truth meshes and poses stand in for the truth;
our estimate runs on their frames; the gap is measured and split into its causes.

- Round 1 (2026-12-08): one frame at a time. `results/asset_bench/2026-12-08/`.
- Round 2 (2026-12-09): one estimate per item from a clip, scale anchors, shape. `results/asset_bench/2026-12-09/`.

Code: `roplay/factory/assets/` (`shape.py` one frame, `clip.py` a clip, `metrics.py` scoring),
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

## How to wire it into the factory

`roplay.factory.assets.clip.estimate_item_from_clip(observations, anchor=None) -> ClipEstimate`

- In: one `FrameObservation` per frame: `points_map` (H x W x 3 metric camera-frame points from the depth model;
  `asset_bench.py stage_depth` shows the MoGe-2 call, with the camera's field of view when it is known), the
  item's `mask`, `others` (the other items' masks) and `hand` (hand pixels; without it no frame counts as good).
- Optional: `anchor_from_plane_height(fits, true_height)` or `anchor_from_known_item(measured, true)`.
- Out (`ClipEstimate.as_dict()` is plain JSON): `ok`, `reason`, `dims_m`, `dims_spread_m`, `shape_class`,
  `class_share`, `cylinder_size_m`, `box_size_m`, the residuals, `scale_applied`, `anchor`, `frames_used`,
  `frames_rejected` (frame id -> reasons).

For the sim-build stage (not edited in this round): for an item of the task with no twin kind, call it on the
clip's frames, put `as_dict()` under `outputs["item_assets"][item]`, build the item as a box or cylinder of the
returned size, and treat `ok=False` as the gate's "need" with `reason` in words (more frames with the item at
rest and no hand on it). The size's real uncertainty is the larger of `dims_spread_m` and the scale error that
remains without an anchor (about 9 % of the size at the median, 20 % at P90, on good frames).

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
