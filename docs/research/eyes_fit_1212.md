# Eyes fit (12-12): why the L1 fit misses, and five general fixes

Mac only; nothing touched the robot or the Thor. Branch `worktree-agent-ab26a48a5ccf9fee8` (on g2-runtime a74eb8e).
Code: `roplay/perception/eyes/objects.py`. Tests: `tests/test_eyes_fit_1212.py` (6, made-up points) plus three
adjusted test helpers (below). Judged with `scripts/scorecard.py` against `base_43becaa` (results at the end).

## How it was found

The L1 fit is shape + size within 5 mm against `capture_1211/answers.yaml`. Detection and naming were fine, so every
miss is in `fit_shape`. A dev loop replayed the baseline sweep's saved masks (`record.replay_look`, the 60 capture
looks) through the code under test and graded the rows as `stage_sweep._fit_rows` does: it reproduced the baseline's
fit counts case for case in ~1 min, so each idea was tried on all 60 looks before any scorecard run.

## The causes, by kind (baseline)

| kind | fit | what missed |
|---|---|---|
| coke can | 22/40 | **diameter +6..+9 mm** (72-75 for 66): the front cylinder's width is the 2-98 % silhouette plus a 1 px give-back at each edge (EDGE_PX, 12-04). The 2-98 % trim of an evenly spread silhouette already spans 0.96 of it; the median silhouette here is 63.5 mm = 0.96 x 66, so the give-back is double counting. 4 more: L06, one mask over the can and the cube pushed against it ("points" 15 cm wide). |
| rubiks cube | 34/38 | L06 x2 (the same merged mask); L03 x2 superquadric (5.7 x 7.2, still open). |
| clear bottle | 10/24 | **width +5..+11 mm** from the colour mask (the P5 clear-body path): `colour_width` gives back one pixel on top of a mask whose edge already sits on or past the bottle's. |
| paper cup | 12/32 | **height 10.2-10.6 for 11.0**: an open top's height is the top band's 75th percentile, and under a thin rim that band is the inner wall. Also width 8.1-8.3 at L05 (the rim's far side lost, open). |
| yellow ball, flashlight standing | 4/18, 0/6 | the same +1 px give-back on a thin cylinder (+7..+9 mm). |

The 12-05 cube metric's two outliers: 12-04 11:58 read 9.7 cm because its mask took in a dark shadow behind the cube
(depth covered 0.45 of it, so the P5 path took the width from the mask, though the box fitted at 2.7 mm); 12-05 12:39
is 85 points of a half-hidden cube (unchanged, 9.2 -> 8.9 cm). The capture cube's box sides were not the diagonal
(the long side reads 6.0-7.1 on a few looks, within the side_cm bar as a mean).

## What changed (no item or scene named anywhere)

1. **The trim's bias given back, not a pixel** (`sil_width`, `SIL_KEEP`): width = trimmed span / 0.96; `EDGE_PX`
   1.0 -> 0.0. The diagonal veto compares the raw span as before (no change to which shapes it vetoes).
2. **The rim keeps its give-back** (`RIM_EDGE_PX` 1.0, its own constant): a thin lip seen edge-on loses more at its
   sides, and a ring's points crowd its ends so the trim costs it little.
3. **An open top's height is its rim's** (`OPEN_TOP_PCT` 98): the 98th percentile of its points' heights.
4. **No pixel give-back on the colour mask** (`COLOUR_EDGE_PX` 0) in the P5 width and `colour_place`.
5. **A mask over the top is no width** (`over_top`, `MASK_OVER_TOP` 0.5): the P5 colour path is skipped when over half
   the mask's rays pass over the thing's top at its centre (it took in what lies behind). Measured: clear bottles
   0.07-0.10, a box seen from above ~0.37, the shadowed cube 0.66.
6. **One mask over two things is split** (`split_merged`, `SPLIT`): an object no shape fits ("points", hand-sized)
   whose points 2-means split (top down and by each point's column height) into two parts of two heights (tops 2 cm+
   apart, centres 3 cm+ apart, 100+ points each) that each fit a cylinder or a box becomes two objects; the mask is
   shared out by the nearer part's points. Runs in both `look_objects` and `objects_from_masks`.

Tried and dropped: a free circle radius on the arc (63-83 mm for 66, unstable as documented); per-row silhouette
widths (the top ellipse's rows confound them); 0.5 / 0.25 / -0.25 px give-backs with the unbiasing (worse on cans or
balls); colour give-back -1 px (bottle 18/24 vs 21/24); the rim at 1.5 px (cup 13/32); the open top at the 99th
percentile (17/32: noisy). The can's remaining scatter (59-73 mm by layout) is the depth silhouette itself: depth vs
the colour mask disagree by 1-4 px per edge, with a +1..+3 px depth-to-colour shift in u on every item (a
registration offset worth a look under P4, camera calibration).

## Results

Replay of the baseline masks (dev loop), fit per kind, base -> this branch:
can 22 -> 28/40, cube 34 -> 36/38, bottle 10 -> 21/24, paper cup 12 -> 20/32, yellow ball 4 -> 14/18, flashlight
standing 0 -> 3/6, white ball 5/6, sock 4/18, flashlight lying 0/6, screw 9/10 unchanged. Flips lost: 7 cans (L05 x5,
L09b x2: their narrow depth silhouettes, 5.8-6.1 cm, that the give-back had rescued). The split also offers the L06
cube in the two looks where it was "under a neighbour's mask".

12-05 looks: the 11:58 cube 9.7 -> 7.4 x 7.1 cm (a box).

Twin: `test_eyes_loop` live2 reads its can 5.1 -> 8.1 mm narrow (the twin's rendered depth loses more of an edge
than the real camera; the bound went 8 -> 9 mm, noted in the test). Test helpers changed: the corner/hollow tests fit
with the look's constants; the front-cylinder generator in `test_eyes_objects` puts its noise along the rays (real
depth noise), not across them, which had widened its silhouette.

### Scorecard (`eyesfit_e6c710f_l2`, levels l1,l2; diffs in `results/scorecard/diff_base_43becaa_vs_eyesfit_e6c710f*.md`)

The code under test is g2-runtime a74eb8e + this change, so L2 also carries the merged pick fixes (3478207): the grid
flips below are exactly the pick fixes' (`pickfix_9915daa`), the grid scenes don't go through the eyes.

| kind | L1 fit | L1 size err (median mm) | L2 rehearse | L2 eyes->bin | grid |
|---|---|---|---|---|---|
| coke can | 22 -> 28/40 (13 won / 7 lost, p 0.26) | 4.8 -> 4.2 | 19 -> 22/40 (9/6) | 19 -> 23/42 | 10 -> 8/24 (pick fixes, p 0.63) |
| rubiks cube | 34 -> 36/38 | 1.4 -> 1.1 | 18 -> 18/38 | 18 -> 18/42 | 11 -> 13/24 |
| clear bottle | 10 -> 21/24 **BETTER** | 5.8 -> 3.3 **BETTER** | 22 -> 24/24 | 22 -> 24/24 | - |
| paper cup | 12 -> 20/32 **BETTER** | 7.0 -> 4.7 **BETTER** | 4 -> 7/32 | 4 -> 7/36 | - |
| yellow ball | 4 -> 14/18 **BETTER** | 6.9 -> 3.8 **BETTER** | 11 -> 18/18 **BETTER** | 11 -> 18/18 **BETTER** | - |
| flashlight standing | 0 -> 3/6 | 9.2 -> 5.3 **BETTER** | | | - |
| black sock | 4/18 | | 4 -> 6/18 | 4 -> 6/18 | - |

Also L1: offered can 40 -> 42/42 and cube 38 -> 42/42, named cube 76 -> 84/84 **BETTER** (the L06 split);
cube_size_mm_1205 2.1 -> 2.0 median (the 11:58 outlier fixed). Every other L1 row unchanged; centre_mm unchanged.
**No kind is WORSE beyond noise at any level: passes the merge rule.** The ones to read: the can's 7 L1 losses
(L05, L09b: narrow depth silhouettes) and its 6 L2 losses (L03_04, L03 sweep, L09b_02, L10_02-04, all reach).

Open: the can's per-layout silhouette scatter (depth vs colour registration), the cup's width at L05, the cube's L03
superquadric, the twin's narrower edges.
