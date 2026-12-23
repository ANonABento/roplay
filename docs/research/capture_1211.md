# The 12-11 capture: the eyes against the printed mat, and what it measures

**What this is.** One evening's capture at the demo table (robot 1, head pitch 0.354 rad, the tucked pose): ten
layouts of items on the four-sheet ArUco mat (`roplay/perception/fiducial_mat.py`), five frames each plus the head
sweep (straight ahead, yaw +0.6, yaw -0.6), and 15 top-down phone photos of the items. The mat is the ground truth:
the head's colour image alone locates every sheet (PnP), so every cross is known in the robot frame to ~1 mm with
no tape. Offline on the Mac; nothing touched the robot.

**Short version.**
- **Centre error, straight ahead, every item but the cup: 7.4 mm median, 11.7 mm p90** against the crosses (160
  fits); 6.6 / 10.1 after one shared offset of (+4.2, +4.0) mm. By kind: can 8.9 / 15.2 (a +9 mm bias, 0.5 mm
  repeat), cube 7.6 / 9.8, bottle 4.6 / 9.5, balls 5.5 / 7.9; near row 7.2 / 8.5, far row 8.2 / 13.9. **The paper cup
  is the outlier: 20.9 / 24.4 mm**, fitted as loose points in 19 of 32 frames. Side looks (yaw +-0.6): 9.5 / 22.2.
  Repeat over unmoved frames 0.8 / 5.1 mm. The eyes' own spread (pose_std, a formula) says 14.8 mm median: about 2x
  the measured error for boxes and cylinders (proposed: 5-7 mm by shape, 12 mm for points).
- **Sizes:** heights within 3 mm; widths off by +4 (can), +9 (flashlight), -20 mm (clear bottle: depth sees only
  its label). **The far-range cube is in this set:** corner-on (L09b, 45 deg, 0.94 m) it is a 7.9-8.3 cm cylinder
  in 8 of 8 views (its diagonal); near it is a box 15 of 16 times.
- **Segment 94 %, naming 80 % without the VLM** (SAM 3's text finds nothing for socks, flashlight, screw: 0/56;
  90-100 % on the rest); **89 % with the VLM** fallback (Gemma; 81 -> 89 % on the 24 frames where both ran):
  socks and flashlight found, but absent things start to get answers ("the can" with no can -> the sock).
- **Depth vs markers (the 7-13 mm):** not the colour intrinsics. A colour-only calibration on the mat (286 sheet
  views, three head yaws) puts the focal at 305.77 px against the profile's 305.50 (+0.09 %, 90 % range
  -0.10..+0.29 %). The gap is two things: the registered depth is turned ~0.45-0.6 deg about the camera's
  horizontal axis against the colour image (on a table seen at ~45 deg that moves the depth surface 4-5 mm along
  the rays), and a scale of **+0.55 % (+-0.07 % over layouts; 3.8 mm at the table's 0.69 m)** that is the same size
  as the print's own tolerance (the 100 mm bar read by eye, +-0.5 %). Proposed: no depth scale change yet; refit the
  depth-to-camera rotation with the mat (below).
- **The table tilt:** real, mostly. From colour alone the mat tilts 1.3 deg at every straight-ahead look, but the
  same mat reads 0.7 deg from head yaw +0.6 and 1.7 deg from yaw -0.6: a 0.89 deg part of what the camera chain
  reports turns with the head (a head / camera mount error), which the table can't do. Taken out, **1.31 deg stays,
  downhill straight away from the robot** (~10 mm over the mat's 42 cm depth): the table (or the robot's
  stance on the floor; the old table read 0.07-0.15 deg with the same calibration and pose). The eyes' 1.78 deg
  (CHECK CAL) is that 1.3 deg plus ~0.5 deg the head calibration's depth rotation adds. The CHECK CAL warning is
  right to fire; it isn't a drifted calibration.
- **The head chain at the side looks:** the mat lands 8 mm lower and 4 mm right from yaw -0.6 (3 mm higher from
  +0.6) than from straight ahead. One fixed correction of the colour camera's mount brings all 30 views to 1.5 mm rms
  (from 5.2 mm): the side sweep's obstacles are placed ~1 cm off today.

## 1. The answer key and the item sizes

### The key (`scripts/mat_answer_key.py`)

`$P scripts/mat_answer_key.py data/robot/capture_1211 --out out/capture_1211/key` writes
`data/robot/capture_1211/answers.yaml` (next to the data, untracked; regenerate, don't edit) and
`out/capture_1211/key/mat.json` + `marked/<view>.jpg` (every cross drawn on the view's first frame).

- **Views.** A layout's five frames and its sweep's straight-ahead look are one view (same joints to < 0.1 mm of
  camera position); each side look is its own view. 80 frames, 30 views.
- **The mat.** Each sheet on its own (all its view's markers, markers > 2.5 px off dropped: a wrong id, a marker
  half under an item) gives the mat model (sheets relative to each other, mean over the ten straight-ahead views);
  then every view fits the whole mat as one rigid body (20-30 markers). The camera pose comes from the frame's joints
  and the profile's mounts (the eyes' own chain, `selfcal.head_cameras`, head calibration file on; the colour camera
  has no correction in it).
- **Key format** (stage_sweep's): `origin_m` = the mat's centre in the robot frame per view; `at` = cm from it to the
  item's cross along the robot's axes (the mat's yaw is in it: +0.10..+0.27 deg); `layout` = the view
  (`L03`, `L03/yaw+0.60`, ...: side looks have their own origin, from the chain at that yaw); `items` = the cross at
  half the item's height projected into the image. Extra keys the sweep ignores: `at_spot`, `range_m`, `view`.
  Phrases: two per item ("the coke can", "the red can", ...) and one absent thing per frame.
- **The robot and the mat never moved:** the mat's origin over the ten layouts stays within 0.4 mm (0.7576-0.7583,
  +0.0134..+0.0137 m), each view's six frames within 0.2-0.6 mm of each other. Single sheets sit 0.1-2.8 mm off the
  model (single-sheet fits are noisier than that; nothing was bumped measurably).
- **Mat model vs the phone:** the sheets' spacing from the head (B +28.34 cm from A, D -21.84) matches the phone's
  homographies on marker centres (+28.28, -21.64) to 0.6 / 2 mm. (The scratch layout's +28.0 / -21.7 used marker
  corners: the corners and the centres of these markers disagree; see 3.)

**Placements checked in the images** (`marked/*.jpg`; the colour-only centres in section 2 measure them):
- **L01: the can is on C3, not C2 as listed** (7.5 cm right, on the cross). Keyed on C3.
- The sheets read upright from the robot: the printed top row (spots 1-3) is the **far** row, not the near one. The
  labels hold anyway: every other item is on its listed cross.
- L09b replaces L09 (set up wrong) and is keyed; L09's frames are not in the set.

### Item sizes from the phone photos (`scripts/item_photo_sizes.py`)

`$E scripts/item_photo_sizes.py data/robot/capture_1211/item_photos --out out/capture_1211/sizes` (photos.json).

How: the mat's markers give each photo's plane homography (1.5-2.3 px rms: paper waviness). The photos have no EXIF
and are all within ~5 deg of straight down, so the mat alone can't give the focal length (a standard calibration on
the 60 sheet views collapses, rms 4 px). It is fitted on the known items instead: **f = 3818 px (3661 from the can
lying, 3974 from the cube; camera 0.61-0.67 m over the mat)**; each photo's pose then follows from its homography.
Masks: SAM 3 text prompt, then re-run on a full-resolution crop (the whole-photo mask wobbles +-2 mm; the crop's
~0.5 mm). The sock needed a hand-drawn box (the text prompt took only its paper band). Sizes come from convex 3-D
models (sphere, standing/lying cylinder or frustum, box) projected with the photo's camera and fitted to the mask's
outline, or for long lying items with a varying diameter, from the width profile along the axis on the mat plane,
each extent corrected to its own height (an extent at height z shows Hc / (Hc - z) larger on the plane).
Heights of standing items are unobservable from straight above (radius and height trade): they come from the same
item lying.

**Check on the known items** (method error): can lying 65.4 x 122.7 mm (spec 66.2 x 122: -0.8, +0.7), can standing
66.4 (+0.2, body edge assumed 113 mm up), cube 55.8 x 54.2 (56: -0.2, -1.8), ping pong ball 39.8 (40). **About
+-1 mm.** Lying items barely depend on f (2900 vs 3818 px: < 2 mm on 127 mm); standing ones do (the cup's lip:
-2 mm at f 2900), so their spread over f 3661-3974 is in the ranges below.

| item | size (mm) | +- | from | note |
|---|---|---|---|---|
| yellow ball | 39.8 dia | 1 | 1910 | an orange ping pong ball |
| paper cup | lip 90.0 (lying) / 92.4 (standing), 84 under the lip, base 60.8, height 109.6 | 2 / 1 / 1 | 1911, 1912 | a frustum; the two lip readings differ 2.4 mm (the lying view's lip is 1-2 mm of white on white) |
| clear bottle | body 61.2 (lying) / 60.4 (standing), height 150 with cap, shoulder at 111, cap ~38 | 1 / 2 | 1918, 1919 | ribbed: the body's width runs 56-64 along it |
| flashlight | head 35.4 (lying) / 36.4 (standing), body 28, length 126.8 | 1 / 2 | 1920, 1921 | |
| long screw | 65 long, head 10.2, thread ~6.7 | 1 | 1913 | |
| black sock (roll) | 84 long, 56 wide lying, 49 x 45 on its end | 5 | 1914, 1915 | soft: the lying width and the end view disagree by 7 mm |
| cardboard box | 83 x 114 x 168 | 4 | 1916, 1917 | not in any layout; the shared side reads 117.8 / 110.8 |
| coke can (check) | 65.4 x 122.7 | | 6659, 4012 | spec 66 x 122 used in the key |
| Rubik's cube (check) | 55.8 x 54.2 | | 4736 | 56 used in the key |

The key's `kinds:` carry these (cm), with the photo and method in a `how:` note.

## 2. The eyes, stage by stage

`stage_sweep.py eyes` (SAM 3 MLX, no VLM) on all 80 frames (`out/stages/capture_1211`), then
`scripts/eyes_vs_mat_key.py` for the cuts below (`out/capture_1211/score.json`). "Ahead" = the 60 straight-ahead
frames (one camera pose); "side" = the 20 sweep looks at head yaw +-0.6. Centre errors are the fitted centre's
distance from the item's cross in the robot frame (xy). **L06's can and cube are left out of every centre number**:
the cluster was pushed together (the eyes and the colour-only fit both put the cube 39 mm left of B3; the can is
under one mask with the cube in 4 of 6 frames).

| stage | result (no VLM) | bar | what fails |
|---|---|---|---|
| capture | 80/80 | 100 % | - (10 % of pixels without depth) |
| segment | 262/279 key items (94 %) | 95 % | 13 "under a neighbour's mask": the L06 cluster (can + cube one mask); 4 "no mask": the screw (6 mm thick) |
| naming | 500/623 phrases (80 %); 498/594 where the item was offered (84 %) | 90 % | SAM 3's text head finds nothing for "the sock / the black socks" (0/24), "the flashlight / the torch" (0/16), "the screw" (1/16); the rest 90-100 % ("the cube" 51/56, "the cup" 43/48, can 54/56, bottle 32/32, balls 38/39); absent things 101/104 |
| 3d | 80/80, table 0.782 m (median) | 100 % | - (bin seen in 63; the side looks miss it) |
| fit (stage_sweep's bar: size within 5 mm, shape right) | 83/262 (32 %) | 90 % | sizes 5-20 mm off (below), "points" for the cup, the far cube as a cylinder |
| twin | 80/80 | 100 % | (before the fix in "Files": 4 of the first 5 frames crashed the scene write) |

**With the VLM** (`--vlm mlx`: Gemma as the fallback when SAM 3's text finds nothing; `out/stages/capture_1211_vlm`,
24 straight-ahead frames: L01 x6, L02 x2, two per layout L03-L10; ~1.5 min a frame on the shared Mac): **149/168
phrases (89 %) vs 136/168 (81 %) without it on the same frames.** Gained: "the black socks" 0 -> 6/6, "the sock"
0 -> 5/6, "the flashlight" / "the torch" 0 -> 8/8, "the screw" 0 -> 2/4. Lost: absent things now get an answer:
"the mug" 7/7 -> 3/7 (the paper cup: arguably fair), "the can" with no can 6/6 -> 3/6 (the sock, the bottle: wrong),
"the apple" 7/7 -> 6/7 (the yellow ball). Unchanged misses: the cup in 2 of 12 (its mask not offered) and the
cube / can mix-up in L06's cluster.

### Centre error (mm, straight ahead, against the crosses)

| item | n | median / p90 | after one shared offset | bias x, y | repeat median / p90 | eyes' pose_std (median) | shapes fitted |
|---|---|---|---|---|---|---|---|
| can | 36 | 8.9 / 15.2 | 4.3 / 10.2 | +9.0, +3.8 | 0.5 / 0.8 | 14.2 | cylinder 36 |
| cube | 36 | 7.6 / 9.8 | 5.8 / 8.3 | +0.8, +5.8 | 0.9 / 3.0 | 13.2 | box 25, cylinder 9, superquadric 2 |
| clear bottle | 24 | 4.6 / 9.5 | 6.2 / 7.2 | +1.5, +4.1 | 1.1 / 3.1 | 13.4 | box 18 (near), cylinder 6 (far) |
| balls (yellow 18, white 6) | 24 | 5.5 / 7.9 | 9.0 / 11.6 | -1.0, -1.6 | 4.1 / 6.5 | 14.2 | cylinder 13, superquadric 8, box 3 |
| flashlight (standing 6, lying 6) | 12 | 10.3 / 11.7 | 6.1 / 7.2 | +9.9, +2.2 | 0.5 / 0.7 | 14.6 | cylinder 6, box 6 |
| screw | 10 | 7.5 / 8.4 | 3.6 / 7.5 | +7.3, +0.2 | 0.2 / 0.6 | 28.0 | points 10 |
| sock | 18 | 6.9 / 8.1 | 8.3 / 9.8 | -3.7, +4.5 | 0.5 / 1.2 | 15.5 | box 17, superquadric 1 |
| **paper cup** | 32 | **20.9 / 24.4** | 15.5 / 18.8 | **+14.2**, +7.2 | 3.2 / 12.5 | 18.0 | **points 19**, cylinder 11 |
| **all but the cup** | 160 | **7.4 / 11.7** | **6.6 / 10.1** | | **0.8 / 5.1 (all)** | 14.8 | |

- **By range:** near row (x 0.62-0.68 m, camera 0.71-0.78 m) 7.2 / 8.5 mm; far row (x 0.83-0.90 m, camera
  0.88-0.95 m) 8.2 / 13.9 mm (all but the cup). The far row isn't much worse in position; it is in shape (below).
- **By fitted shape** (what the eyes said, ahead; after the shared offset): cylinder 4.9 / 10.2 mm (n 81), box
  7.3 / 9.8 (70), superquadric 8.4 / 10.7 (12), **points 15.4 / 18.8 (29)**. The formula's spread for the same:
  14.3, 13.5, 17.0, 28.0 mm (median).
- **The shared offset is (+4.2, +4.0) mm** (items read further and to the left); per layout (>= 3 items) it ranges
  (+1.5..+9.0, +1.4..+5.8) mm. Taking it out moves the median 7.6 -> 7.1 mm and the p90 18.2 -> 14.5 mm (6.4 / 12.1 per
  layout). The x part matches the depth reading ~4 mm long along the ray (section 3); the rest is per item.
- **Per item, the errors are mostly bias, not noise:** the can repeats to 0.5 mm across its six frames but sits
  +9 mm further than its cross (+13 / +15 mm on A1, the far-left corner, in L03 / L10); the flashlight +10 mm; the
  cup +14 mm (a hollow white cup: depth sees into it, the fitted centre slides to the far wall; 19 of 32 fits are
  "points"). The cross itself is only good to a few mm (a hand-placed item; the colour-only fit of each item's outline
  says 1-6 mm off for cans, which it measures best: `out/capture_1211/seen.json`), so these are upper bounds.
- **Side looks** (head yaw +-0.6, 62 fits): 9.5 / 22.2 mm against the crosses, 7.6 / 20.9 after each yaw's own
  offset ((+1.9, -2.3) mm at +0.6, (+5.5, +4.5) at -0.6). Worse at the image's edge: the bottle at yaw +0.6 reads 61 mm
  off (points over 15 cm), the can at yaw -0.6 65 mm (points). And the chain at those yaws is ~1 cm off (section 4).
- **Repeat** (the same unmoved item over its view's frames): **0.8 mm median, 5.1 mm p90** (box 1.2 / 3.0, can 0.5 /
  0.8, cup 3.2 / 12.5: the cup changes shape between frames). 12 of 35 groups change shape somewhere.

### Size and shape (fitted vs the key's kinds)

| item | truth (cm) | fitted (median) | | shapes |
|---|---|---|---|---|
| can | 6.6 x 12.2 | 6.9-7.0 x 11.9 | diameter +4 mm, height -3 | cylinder (ahead 36/36) |
| cube | 5.6 | 5.6 x 6.2 x 5.4 | mean side +1.3 mm, p90 15 | near: box 15/16; **far: box 18, cylinder 12, superquadric 2, points 2** |
| paper cup | lip 9.1, base 6.1, h 11.0 | 6.3 x 7.7 x 11.0 | footprint between base and lip; height right | points 24/44, cylinder 15 |
| clear bottle | 6.1 x 15.0 | near 4.2 x 3.9 x 15.0; far 4.5-6.7 | -20 mm wide (depth sees the label and cap, not the clear body); height right | near box, far cylinder |
| flashlight standing | 3.5 (head) x 12.7 | 4.3 x 12.5 | +9 mm wide | cylinder 7/8 |
| flashlight lying | 12.7 x 3.5 x 3.5 | 12.3 x 3.3 x 2.6 | top 9 mm low (a black, round top) | box |
| screw | 6.5 x 1.0 x 1.0 | 6.1 x 1.4 x 1.0 | | points |
| white ball | 4.0 | 4.0 x 3.7 | | cylinder 6/8 |
| yellow ball | 4.0 | 4.6-4.9 x 3.6 | +7.5 mm wide | superquadric 12, cylinder 10 |
| sock | 8.4 x 5.6 x 4.7 | 8.2 x 4.9 x 4.6 | | box |

Heights are within 3 mm for everything standing. The 5 mm size bar fails mostly on widths: the can and the
flashlight read 4-9 mm wide (their silhouette edges), the bottle 20 mm narrow (transparent), the cup in between its
base and lip.

### The far-range cube (12-11: "a cube at 84-91 cm fitted as a cylinder / 6.3 x 7.6 cm superquadric")

**It is in this set, and it is the cube's yaw, not the range alone.** The cube at B3 turned 45 deg (L09b, camera
0.94 m) is a **cylinder 7.9-8.3 cm wide in 8 of 8 views** (six frames and both side looks): 7.9 cm is the cube's
diagonal, i.e. the silhouette of a cube corner-on. At A3 (L10, 0.91 m) it is a cylinder in 3 of 6 frames (6.6 cm);
at B3 square-ish (L03) a box or a 5.7 x 7.2 superquadric (the 12-11 robot look's 6.3 x 7.6). Near (0.75-0.78 m) it
is a box in 15 of 16. What lets the cylinder win: in L09b_00 **the box fits better (3.05 mm rms) than the cylinder
(3.38 mm)**, and the cylinder is kept anyway: `fit_shape` keeps a curved cylinder whenever its rms is within 1.15 x
the box's ("a box rectangle hugs a can nearly as well") unless the top outline says "box"; at 0.9 m the cube's
top is ~18 x 12 depth pixels, too few for `_top_outline` to call its corners, and a corner-on cube's two faces (a V)
arc enough to pass the cylinder's curvature test. Fix proposed below (P3); the
regression set is L09b (8 views), L10 and L03.

## 3. Depth vs the markers: scale or intrinsics?

`$P scripts/mat_depth_check.py data/robot/capture_1211 --mat out/capture_1211/key/mat.json --out out/capture_1211/depth`
(depth.json). Everything in the colour camera's frame (no chain), every frame, all four sheets, the three head yaws.

**The symptom, reproduced.** At each marker's centre (its colour pixel's ray meeting the depth's plane of that sheet,
RANSAC, 1.2 mm rms) the depth reads **1.0 % further than PnP: 8.5 mm median** (sheets A 12.4, B 9.2, C 7.5, D 8.2 mm;
side looks 6.6 mm). Same as the 7-13 mm of the scratch measurement.

**The two hypotheses and what separates them.**
- A colour focal error (true f = k x 305.5) makes PnP read range / k: depth looks further by k everywhere. It is
  testable from colour alone: the focal length is observable from a tilted planar target. `cv2.calibrateCamera` on
  286 sheet views (each sheet in each view a target, the three head yaws; principal point and lens fixed to the
  profile's, one f): **f = 305.77 px vs 305.50 (+0.09 %; 90 % bootstrap -0.10..+0.29 %), 0.75 px rms.** fx and fy
  separately are ill-conditioned (one camera pose, the mat tilted only about the camera's x axis), the shared f is
  not. **The colour intrinsics are right**; a 1 % error would have shown 3 px.
- A depth scale error leaves the colour alone and stretches depth along every ray. A plane's distance from the
  camera is unchanged by any rotation about the camera, so **the mat plane's distance, depth over PnP, is the scale
  whatever else is wrong**: **1.0055 +- 0.0007 over the ten straight-ahead views (3.8 mm at the plane's 0.69 m)**;
  1.0025 +- 0.002 from the side looks (the mat at the image's edge).
- **The rest is a rotation between the depth and the colour image:** the depth plane's normal is turned
  **-0.44 deg about the camera's x axis** (and ~0.3 deg about the axis in the plane: its turn about the plane's own
  normal can't be seen) from the colour plane's, the same in every layout. On a table seen at ~45 deg, a 0.45 deg
  pitch moves the depth surface ~4-5 mm along the rays: with the scale, the 8.5 mm. A per-marker fit says the same:
  pitch -0.51 deg + scale +0.50 % (or pitch -0.62 deg + a 2.9 mm offset: scale and offset can't be told apart over
  0.75-1.0 m of range), 2.3 per mille rms against 2.7 for the rotation alone.
- The registered depth isn't the problem's other half: the head calibration's depth rotation
  (`depth_r_deg` -0.263, 0, +0.795: fitted 12-04 to the arms and a level table) turns the depth **further** from the
  colour plane (0.55 -> 0.76 deg). It aligns depth with the arms, not with this camera's colour image.

**Caveats.** (1) The print's own scale: the 100 mm bar was read by eye (+-0.5 mm, +-0.5 %); the phone photos say
the markers are 34.85 mm against the centres' spacing (-0.4 %, within the same tolerance). A print 0.4 % small would
make the depth's true scale +0.95 %, 0.4 % large +0.15 %. (2) The head's 10-px markers detect ~6 % smaller than
their fitted projection (corner detection on the 3x upscaled image pulls the corners in); PnP's range is set by the
markers' spacing, not their size: PnP on marker centres only reads 0.15 % shorter. (3) A spacing test (marker
centres put on the depth plane against the print) is not clean: the depth plane's 0.45 deg turn moves the hits more
than the scale does (it read k 1.012 / s 0.006, which the plane test and the colour calibration both rule out).

**Verdict.** Depth scale, not intrinsics: **+0.55 % (+-0.5 % with the print's tolerance; the side looks say
+0.25 %)**; and a ~0.5 deg depth-to-colour pitch that is half the 1 %. Confidence: high that the colour focal is
right (+-0.2 %); medium on the scale's size (it is the print's tolerance). **Proposed: no `depth_scale` change on
this alone**; one tape check (a 50 cm rule on the table measured in a look, or the bar with calipers) settles it in
a minute: if the print is exact, set `depth_scale` 0.9945 in the head calibration (the field exists,
`HeadCalib.depth_scale`). What it costs today: items read ~4 mm along the ray too far (+3 mm x, -3 mm z at 0.85 m).

## 4. Does the table tilt, or is it the calibration?

Same script, `tilt` part. The mat's plane in the robot frame from colour alone (PnP + the head chain, no depth), per
view, against the depth's (the eyes' reading) and the floor's.

| view | colour (mat, PnP) | eyes' depth, head calib on | depth, no calib | floor (depth, calib on) |
|---|---|---|---|---|
| straight ahead (10 layouts) | **1.25-1.41 deg**, downhill 44 deg (far left) | 1.78-1.79 deg | 1.83 deg | 3.3-4.1 deg, +7 mm |
| head yaw +0.6 | 0.66-0.94 deg | 1.16-1.17 deg | 1.02 deg | 0.8 deg, -34 mm |
| head yaw -0.6 | 1.67-1.95 deg | 1.78-1.79 deg | 2.13 deg | 2.0-3.5 deg, +10..18 mm |

- **One mat, three tilts.** The table can't change with the head's yaw; what the chain reports does. Fit
  n(yaw) = t + Rz(yaw) e over the 30 views (0.08 deg rms): **t = 1.31 deg, downhill 6 deg from straight ahead**
  (fixed in the robot frame: the table, plus any error in the chain before the head's yaw joint: torso joints, the
  robot's stance), **e = 0.89 deg** turning with the head (the head's pitch/roll or the camera mount, after the yaw
  joint).
- **The fixed 1.31 deg is the table (relative to the robot's base).** The same robot pose, the same calibration
  read the 12-04 table at 0.07-0.15 deg; a chain error before the yaw joint would have tilted that table too. The
  roadmap's 12-10 "tilt ~2 deg" was this. What can't be told offline: whether the robot itself stands tilted on the
  floor (the floor reads 0.8-4 deg depending on which patch the view sees, at 1.5-2 m: no reference). A phone level
  on the mat settles table vs floor in a minute.
- **Of the eyes' 1.78 deg, ~0.5 deg is the calibration:** the head calibration turns the depth 0.76 deg from the
  colour image (section 3), mostly about the camera's x axis, which at yaw 0 tips the table's normal ahead. CHECK
  CAL (limit 0.5 deg) fires on a real tilt; it isn't drift.
- **The head's turning error costs the side looks ~1 cm:** the mat lands **8 mm lower and 4 mm right from yaw -0.6,
  3 mm higher from yaw +0.6** than from straight ahead. One fixed correction of the colour camera's mount
  (rotation + translation; a turn about the yaw axis is unobservable, so the numbers are one of a family: -0.67,
  -0.80, +0.45 deg; 10, -3, 3 mm) puts all 30 views of the mat within **1.5 mm rms (from 5.2)** and the side looks
  within 2 mm of straight ahead. The head calibration was fitted at one head pose (`valid.joints`); the side sweep
  (on since 12-10) runs outside it.

## 5. Proposals (numbers; nothing changed in safety values or the eyes' behaviour)

**P1. The eyes' position spread from measurement, per shape** (`eyes/physics.pose_std`; today 0.008 + 2 x the fit's
rms + terms, median 14-17 mm here). For a round 2-D error the p90 is 2.15 sigma; from the straight-ahead errors
against the crosses, **before** any offset (the robot doesn't know the offset; the crosses' own few mm are in it,
so these are upper bounds):

| fitted shape | n | measured p90 (mm) | sigma = p90 / 2.15 | formula today (median) | proposed sigma |
|---|---|---|---|---|---|
| cylinder | 81 | 14.3 | 6.7 | 14.3 | **7 mm** |
| box | 70 | 8.7 | 4.0 | 13.5 | **5 mm** |
| superquadric | 12 | 6.0 | 2.8 | 17.0 | **5 mm** (n small: as a box) |
| points | 29 | 24.4 | 11.3 | 28.0 | **12 mm** |
| any, side look (yaw +-0.6) | 62 | 22.2 | 10.3 | 15.8 | **+5 mm** on the above until the mount fix (P4) |

Keep the occluded (+15 mm) and flat (+10 mm) terms (not measured here: L06's cluster is the only occlusion, and
its items moved). Drop the 8 mm floor and the 2 x rms term: the rms doesn't track the error (points have rms 0 and
the largest error; the can's 3 mm rms sits on a 9 mm bias). With 7 mm the fingers open 14 mm a side for a can
instead of 28-36 mm, which is the 30 mm back-out of `can_slip_1211.md`. After the depth fixes (P4) the cylinder's
bias (+9 mm) should shrink toward the 4 mm left after the shared offset: re-measure with the same key
(`stage_sweep.py eyes` + `eyes_vs_mat_key.py`, ~10 min).

**P1 applied (12-11, approved).** `eyes/physics.py`: `POS_STD` per shape as in the table, the occluded / flat terms
kept, `OUTSIDE_CALIB_XY` +5 mm when the look's head / torso pose is outside the head calibration's fitted ranges
(`scene.look_health` `calib_outside`; the side looks themselves only feed obstacles, so this is for a main look taken
from an unvalidated pose). Dropping the rms term took the finger-width spread with it, so it is now its own measured
number (`WIDTH_STD`: cylinder 5, box 4, superquadric 5, points 10 mm, from the sizes table in section 2;
`fingers.width_spread(pose_std, shape)`), plus whatever the position spread carries over the clean fit. Without it a
clean can's stall gate would have tightened from 6 to 2 mm while cans read 4-9 mm wide. The closer look's floor
follows (`closer_look.eyes_floor`): a 74 mm cube's ~7.7 mm tolerance is now above the box floor (5 mm), so a closer
look can help it. Re-run of the can-slip cases (`can_slip_1211.md` section 5) on g2-runtime, **without** the hold line,
the eyes re-run on the 12-11 cube look (cans 18.3 / 14.1 -> 7 mm): **7 / 7 pass on try 1**, the four that slipped
included. The 71 mm can's grip now sits at back 0 (was 30 mm), 14 mm a side; the 78 mm can's at back 10 mm (as before).

**P2. The rehearsal clearance gaps (safety review D6).** Today 20 mm rehearsal, 23 mm planner, 30 mm trunk, 10 mm
lean sag. Measured eye error p90, straight ahead, every item but the cup: **11.7 mm** (10.1 after the shared offset);
the cup (points) 24 mm; side looks 22 mm. The camera-to-hand error isn't in this set: the 12-11 reach check read
~7 mm in two views (to confirm). Added linearly 12 + 7 = 19 mm, the current 20 mm rehearsal gap; root-sum-square
14 mm. **Proposed:** keep 20 mm until the hand-to-eye error is measured on this mat (put the fingertip on 6 crosses
at the near and far row; the mat gives each cross to ~1 mm); then gap = RSS(eye p90, hand p90) + tracking, expected
**~15 mm** for box / cylinder fits, **>= 25 mm for "points" fits**, and +10 mm for geometry seen only in a side look
until P4's mount correction. The planner / trunk gaps follow the same arithmetic plus what they cover beyond the eyes.

**P3. The far cube (and anything corner-on).** In `fit_shape`, when the top outline doesn't decide, the 1.15 x
tie-break toward the cylinder shouldn't apply to a box that fits **better** (L09b: box 3.05 vs cylinder 3.38 mm), nor
when the cylinder's diameter is ~sqrt(2) x the box's shorter side (a corner-on box's silhouette is its diagonal:
7.9-8.3 cm here for a 5.6 cm cube). The 12-09 reason for the tie-break (cans that were boxes in half their frames)
is the opposite case: there the cylinder fitted 2-3x better. The
colour mask has ~3x the depth's pixels on a top face at 0.9 m: its outline's corners are a second check. Test set:
L09b (8 views, must become boxes of ~5.6 cm), L10 A3, L03 B3; the cans must stay cylinders (36/36 ahead).

**P4. Camera calibration with the mat** (the head calibration's `valid` block says refit when looks outside its
pose exist; they now do).
- The depth-to-colour rotation (~0.45-0.6 deg about the camera's x axis) and the colour camera's mount error that
  turns with the head yaw (0.89 deg; the side looks' mat 8 mm low / 4 mm right) can be fitted together on the 30 mat
  views: `scripts/eyes_selfcal.py --poses` with the mat as one more term (colour PnP of every sheet against the
  chain; depth plane against the colour plane). One mount correction alone takes the 30 views from 5.2 to 1.5 mm rms.
- `depth_scale`: 0.9945 **only after** a tape check of the print (section 3); +0.55 % is ~4 mm at the items.
- CHECK CAL's table tilt: the 1.3 deg is the table's. Keep the warning, but say "table tilted 1.3 deg" when the colour
  mat agrees, and build the twin's table with its measured tilt (roadmap 12-10 open item: up to ~1 cm at the edges).

**P5. Hollow and clear items** (general, not per item): where depth gives "points" (the cup: 19 of 32, +14 mm
toward the far wall) or too little (the clear bottle: 20 mm narrow), place the item from its colour outline on the
table plane with the depth's height: the colour-only fit placed the cups within 2-8 mm of their crosses where the
eyes were 21 mm off.

**P6. Naming.** SAM 3's text head finds nothing for socks, the flashlight / torch and the screw (0 of 56 phrases)
and is 90-100 % on the rest. The VLM fallback closes most of that (81 -> 89 % on the same frames) but
answers absent things with the nearest lookalike (the "can" that isn't there -> the black sock): the fallback should
answer only for a thing it names as that kind and say "none" otherwise; re-score on the same 24 frames
(`stage_sweep.py eyes --vlm mlx --frames ...`, ~35 min). The 90 % bar looks reachable on this set.

**P6 done (12-11, `vlm_none_1211.md`):** the VLM names the objects without the phrase, then matches the phrase per
object; nothing matches -> none, unless the thing is soft or thin. Same 24 frames (the VLM's phrases re-asked on
the saved looks): naming 149 -> 153 of 168 (91 %), absent things answered 8 -> 5 of 30 ("the can" 3 -> 0; "the mug"
-> the paper cup stays at 4). On the 11-30 set it costs names of odd rigid things (a toy, a car part): 68 -> 65 %.

**Anything that looked wrong in the data:** L01's can is on C3, not C2 (keyed on C3); L06's cluster pushed the cube
4 cm off B3 (left out); the printed top row of the sheets is the far row (labels fine); the yaw -0.6 looks see sheet
D's corner out of the image (the per-sheet fit flips; the whole-mat fit is fine); the phone's corner-based layout
(B +28.0) was off by 3 mm against centres (+28.3): small markers' corners aren't trustworthy to a pixel, centres are.

## Files and how to rerun

Data (untracked, main checkout): `data/robot/capture_1211/` (L01-L10 with L09b, `L*_sweep/`, `item_photos/`). The
answer key is **`data/robot/capture_1211/answers.yaml`** (generated; regenerate after changing the layout list).

```
P=.venv/bin/python ; E=~/.venvs/roplay-eyes/bin/python ; D=data/robot/capture_1211
$P scripts/mat_answer_key.py $D --out out/capture_1211/key                       # key + mat.json + marked/
$E scripts/item_photo_sizes.py $D/item_photos --out out/capture_1211/sizes       # photos.json (sizes, focal)
$P scripts/mat_depth_check.py $D --mat out/capture_1211/key/mat.json --out out/capture_1211/depth   # depth.json
$E scripts/stage_sweep.py eyes --key $D/answers.yaml --out out/stages/capture_1211   # under the sweep lock
$P scripts/stage_sweep.py report --out out/stages/capture_1211
$E scripts/stage_sweep.py eyes --key $D/answers.yaml --out out/stages/capture_1211_vlm --vlm mlx \
    --frames L01_00,...,L10_02                                                    # the 24 VLM frames (section 2)
$P scripts/eyes_vs_mat_key.py --run out/stages/capture_1211 --key $D/answers.yaml \
    --measure-seen out/capture_1211/key/mat.json --seen out/capture_1211/seen.json --out x   # colour-only centres
$P scripts/eyes_vs_mat_key.py --run out/stages/capture_1211 --key $D/answers.yaml \
    --seen out/capture_1211/seen.json --out out/capture_1211/score.json
```

Fixed on the way: the scene write crashed (`RepresenterError: np.float64`) on every look where the S2 check
fired (the floor evidence's rim-mask share was a numpy float; `eyes/obstacles.py`). On the robot that look would
have had no scene file.

## 6. P3 and P5 applied (12-11, branch `eyes-p3-p5-1211`)

`eyes/objects.py` (`fit_shape`, `_prompts`, new `seen_through_top`, `_rim_circle`, `colour_width`, `depth_cover`,
`fit_seen`), `eyes/tidy.py` (its refit goes through `fit_seen`); tests `tests/test_eyes_corner_hollow.py`. No change
to the position / width spreads (P1), safety gaps, speed caps or grasp code; no rule names an item.

**What the data said first (it changed the P5 plan).**
- **The cup:** SAM's geometry mask holds the cup's *opening* (the inside, outlined by the lip), not its near outer
  wall; and depth never sees that near wall either (its raised region has the same image box as the mask). Every
  depth point of the cup is the inside of the far wall plus the far half of the rim (along the line of sight +1..+5 cm
  from the cross, heights 1-11 cm). The cylinder test then puts the centre one radius behind the nearest point: the
  far wall, +21 mm. So "place it from the colour outline on the table" can't work as proposed: the outline's bottom
  edge is the near lip, 11 cm up, not the cup's base.
- **The bottle:** the mask is the cap and the top of the body only, because its prompt box is the box of what depth
  saw (the cap, 11-15 cm up). Prompted with a box reaching down to the table, SAM masks the whole bottle (checked on
  L03 / L08 frames).
- **The colour outline's corners (P3's second check) don't help at 0.9 m:** the corner-on cube's mask is a rounded
  blob (its outline, put on the top / table planes, scores -0.18: "round", like the cans' -0.06..-0.08). Not used.
- **Why the far cube was a cylinder:** its top read *round* (-0.07, 239 points: enough points, but the corners are
  lost to the edge filter), and a round top made the cylinder win whatever the box's fit; at A3 (L10) the box fitted
  2.2 mm against the cylinder's 3.6 and the round top still won.

**The rules (geometry; constants with the measurements beside them in `objects.py`):**
1. **P3, the better fit wins.** Between a cylinder and a box that both fit, the lower rms wins; the round top no
   longer overrides it and the 1.15 x slack toward the cylinder is gone (a top read as a rectangle still rules the
   cylinder out unless it fits 0.6 x the box's, as before). Cans fit the cylinder 2-3 x better (c/b 0.33-0.82 here,
   0.36-0.67 on 11-30), so they don't depend on the slack.
2. **P3, the diagonal.** A cylinder whose diameter (its edge give-back taken off) is over 1.15 x the box's longer
   side can't be: its disc doesn't fit in the footprint the points cover (a square seen corner-on shows sqrt 2 its
   side). Only when the cylinder doesn't fit clearly better (rms >= 0.8 x the box's): two 11-30 cans read 1.17 / 1.23
   with the cylinder at 0.44-0.57 x the box. The corner-on cube reads 1.20-1.26 at c/b 0.92-1.5.
3. **P5, open tops.** A top that is no face (`_top_outline` None: a rim) with depth seen down inside it (>= 20 % of the
   points 2 cm+ under the top lie inside the top band's outline shrunk to 0.75), whose rim isn't a front arc (its
   middle across the line of sight not nearer than its ends: a can seen without its lid shows the front arc of its
   top edge, and the points under that arc lie inside its hull too) is an open top: a cylinder of its rim
   (radius the rim's width across the line of sight, centre one radius in front of its back, then least squares),
   height the rim's. Measured: the cup's top is a rim in 40 of 44 views, all 40 over 0.2 (up to 0.92; 11-30's cups
   0.09-0.21, one of them passes); every solid has a face but two side looks (0 and 0.10), and one a1 can reached
   0.45 under a round face: the face test is what keeps it out.
4. **P5, things depth sees only the top of.** (a) A region whose lowest point is 3 cm+ over its surface is prompted
   with a box reaching down to where the column under it meets the table (unless other raised things not under it
   fill the added part: hidden behind them, not clear). (b) When depth then has a point on under half of the mask's
   pixels (`depth_cover`; every item, both sets, median 0.87, the lowest 0.51 but for two side-look masks that took
   in a neighbour, 0.17 / 0.38, which this rule now sizes), the width comes from the mask: its pixels' rays met with the upright
   plane through the item, across the line of sight, 2-98 % (the depth silhouette's trim); the centre under the top
   face depth saw (the cap: the mask's bottom edge on a clear base stops ~1 cm short of the table); the height
   depth's top; cylinder when the top is round. Hand-sized things only (as the superquadric tier, <= 30 cm): a
   bin's mask holds its inside too (depth covers 0.46 of the 12-05 bin's).

**Before / after, the whole capture** (`stage_sweep.py eyes` with SAM 3 on all 80 frames at 93ae146, then this
branch's final code, 51f22d9, replayed over that run's saved masks: `record.replay_look` reproduces a live run exactly, checked
on the baseline: 7.4 / 11.7 mm, every shape the same; scored with `eyes_vs_mat_key.py --exclude "L06|coke
can,L06|rubiks cube"`, against the crosses). Before = the section 2 run (the fit path unchanged since but for P1).

| item | centre ahead, median / p90 (mm) | shapes, every view | size, median (cm) |
|---|---|---|---|
| **paper cup** (n 32) | **20.9 / 24.4 -> 5.9 / 9.2** (bias +14.2, +7.2 -> +3.0, +5.4) | points 24, cylinder 15, sq 4, box 1 -> **cylinder 41**, sq 2, points 1 | 6.3 x 7.7 x 11.0 -> **8.7** x 10.5 (lip 9.1, base 6.1, h 11.0) |
| **clear bottle** (n 24) | 4.6 / 9.5 -> **4.3 / 5.4** | box 22, cylinder 7, points 3 -> **cylinder 29**, points 1, sq 1, box 1 | **3.9-4.2 -> 6.6** x 15.0 (6.1 x 15.0); ahead 4.0 -> 6.7 |
| rubiks cube (n 36) | 7.6 / 9.8 -> 7.4 / 9.0 | box 33, cylinder 13, sq 2, points 2 -> **box 43**, cylinder 3, sq 2, points 2 | 5.6 x 6.2 x 5.4 -> 5.4 x 6.0 x 5.4 (5.6) |
| coke can (n 36) | 8.9 / 15.2 -> 8.9 / 15.2 | cylinder 46, points 8 -> cylinder 45, points 8, box 1; **ahead 36 / 36 cylinders** | 6.9 x 11.9, unchanged |
| yellow ball (18), white ball (6) | 5.8 / 7.9, 2.7 / 6.6: unchanged | unchanged | unchanged |
| flashlight standing / lying, screw, sock | unchanged | unchanged | unchanged |
| **all but the cup** (n 160) | **7.4 / 11.7 -> 7.3 / 11.4** | | |
| all (n 192) | 7.6 / 18.2 -> 7.0 / 10.9 | | |
| side looks, all (n 62) | 9.5 / 22.2 -> 8.2 / 16.9 (the bottle at yaw +0.6: 61 -> 7-10 mm) | | |

- **The far cube:** L09b **6 of 8 views are boxes now** (5.9-6.0 x 5.2-5.4 cm; centre 9.1-10.8 -> 8.5-9.0 mm); the two
  side looks (yaw +-0.6, the cube near the image's edge) stay cylinders (7.3, 7.8 cm): there the cylinder fits
  better (3.75 vs 4.38 mm) and the box's footprint reads 6.1 x 5.2, so the diagonal is 1.09, under 1.15. Lowering it
  to catch them would sit within 0.01 of a clear bottle's 1.08 on the same set: left as is. L10 (A3): 8 of 8 boxes
  (was 5). L03 (B3): unchanged (box 4, superquadric 2 ahead; its yaw +0.6 look a cylinder, its diagonal 1.03).
- **Repeat over unmoved frames:** 0.8 / 5.1 -> 0.6 / 3.2 mm; shape flips within a group 12 -> 7. The shared offset
  (+4.2, +4.0) -> (+2.0, +4.0) mm (the cup's +14 mm was in it).
- **Stage table (live run):** segment 262/279 and naming 500 -> 499/623 (one more "ask"); fit 83 -> 113 of 262
  (32 -> 43 %).
- **What changed apart from the targets** (every key item, every view): two side-look cans: L05 yaw -0.6, a mask
  merged with its neighbour, "points" 15.7 cm wide 65 mm off -> box 5.1 cm 14 mm off; L06 yaw -0.6 (the pushed
  cluster, left out of the centre numbers) cylinder 28 mm -> points 30 mm. L05 yaw -0.6 cube cylinder 4.9 -> box 5.8 cm
  (5.8 -> 7.0 mm).
- **The cup's spread:** it is a cylinder now, so P1 gives it 7 mm; its measured p90 9.2 mm is 4.3 mm sigma.
- **items_1130** (60 looks, the 11-30 set, saved masks replayed, before = this branch's base): every can stays a
  cylinder (blue 4, gold 4, red 6), the white cube box 9 / cylinder 1 as before, the paper cups as before but one
  that is now 9.5 cm wide (was 6.9). **The mushroom toy changes: cylinder 8.0-8.2 cm in 6 frames -> box ~7.5 x 5.6
  cm, its centre 11-16 mm away** (the box fits 1.3-1.8 x better; it lies on its side, a round cap with its stem out:
  neither shape is it, and there is no measured size or position for it).

**Open.** (1) The mushroom above has no truth to say which is better. (2) The bottle now reads +5 mm wide (6.0-6.8
cm for 6.1: "too big, never too small"); 5 % trim would read 5.4-6.4. (3) `tests/test_eyes_objects.py::
test_real_cans_stay_cylinders_and_cubes_are_boxes[live9]` fails at this branch's base too (a box 5.7 x 5.6 cm at
6.6 mm rms): not from this change. (4) The two L09b side looks above.

Tests: `tests/test_eyes_corner_hollow.py` (9, made-up points: the corner-on box, cans with and without a round top or a
lid, the open cup, the clear bottle's width, the column prompt) and the related eyes tests (objects, tidy, pieces,
selfchecks, table_rect, score, scene): 178 pass, 1 fails (live9, as at the base).

Rerun: `$E scripts/stage_sweep.py eyes --key $D/answers.yaml --out out/stages/capture_1211_p3p5` (~10 min with SAM
3 on the shared Mac), then `eyes_vs_mat_key.py` as in "Files" with `--exclude "L06|coke can,L06|rubiks cube"`.
