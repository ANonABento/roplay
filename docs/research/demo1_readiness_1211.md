# Demo 1 readiness from the 12-11 mat looks (eyes -> twin -> rehearsal), at 7f2e47c (P1 in)

Offline, Mac only; nothing contacted the robot. Real head looks of `data/robot/capture_1211` (10 layouts, L09b for
L09, 5 frames + the head sweep each). Each look went through the eyes (SAM 3 MLX, **no VLM**), into a twin scene, and
then a rehearsed pick + drop into the seen bin for every keyed item. The rehearsal ran from the look's own (tucked)
joints, with both arms, best-guess physics, and the unseen-space check on. Numbers are counts of looks. Times are
wall seconds on the shared Mac (2-3 processes, `ROPLAY_REHEARSAL_PAR` off), not Thor times.

**Read this first: side looks.** The live look adds the head sweep's two side shots (yaw +-0.6) as seen space and
obstacles (`scripts/eyes_scene.py --side`, `eyes/sweep.py`). `stage_sweep.py` did not, so with the look ahead alone
most right-arm drops into the bin (at y -0.44) went "into space the eyes didn't see". With no side looks, **10/33
pass** and the cube passes **0/7**. With them (`--side`, added here), **12/34** for one frame per layout and **71/164**
for all 50 frames. Every number below uses the side looks (60 looks: the 10 sweep looks with their own side shots,
plus the 50 numbered frames with their layout's side shots; same robot pose, same items).

## Short version

Eyes columns: the 60 straight-ahead frames. Rehearsal columns: 60 looks with side looks. The bin is where it stood
on 12-11 (0.757, -0.436), on the robot's right.

| item kind | eyes: offered / named (no VLM) | fitted shape (ahead) | size err / centre err (median mm) | spread (pose_std) | **rehearsal PASS** | grip that passed | s per rehearsal (median / p90) | why the rest failed (count, class) |
|---|---|---|---|---|---|---|---|---|
| **coke can** | 40/42 / 80/84 | cylinder 36, points 4 | 4.8 / 9.2 | 7 mm | **25/42** | left `side10..40`, back 0-12 mm, 14 mm a side (24 of 25 left arm) | 10.0 / 16.5 | left-arm drop can't reach the bin from far-left / near-left spots 5 (reach); carry hits a neighbour (the 15 cm bottle) or the table 6 (reach/plan); L06 can+cube one mask ("points" 6 x 15 cm) 4 + not offered 2 (**eyes**) |
| **Rubik's cube (56 mm)** | 38/42 / 76/84 | box 25, cylinder 9, superquadric 2, points 2 | 2.5 / 7.6 | 5 mm | **21/42** | right arm only: `side40` 8, `side60` 7, `topa` 3; back 18-36 mm, 10 mm a side | 7.0 / 13.2 | on the left far row (A3, A5) "bin out of reach with the item held" 12 (reach); far right B3 "no clear approach" / out of reach 5 (L03: 2 superquadric fits + 1 box; L06: 2 points; mostly **eyes**); not offered 4 (**eyes**) |
| **clear bottle** | 24/24 / 48/48 | box 18, cylinder 6 | 21 (20 mm narrow) / 4.6 | 5 mm | **19/24** | both arms, side grips, back 0-6 mm | 8.5 / 14.0 | L09b C4: fingers touch it at close (gate) 3; L07 D2 no clear approach 2 (reach/plan) |
| flashlight standing | 6/6 / **0/12** | cylinder 6 | 9.2 / 11.5 | 7 mm | 6/6 | `r:side20`, back 0 | 6.3 / 6.4 | none in the twin, but **can't be asked for without the VLM** (eyes: naming) |
| paper cup | 32/36 / 62/72 | **points 19**, cylinder 11 | 21 / **20.9** | 12 (27 when flagged hidden) | 12/36 | cylinder fits pass 10/11; 2 "points" passes backed out 34 mm | 8.8 / 12.0 | points fits: no clear approach / too far 17 of 19 + not offered 4 (**eyes**: a hollow item; capture_1211 P5) |
| flashlight lying | 6/6 / 0/12 | box 6 | 9.5 / 8.6 | 5 mm | 0/6 | - | 1.5 | D2 (near left): bin out of reach with the item held 6 (reach) |
| black sock | 18/18 / **0/36** | box 17 | 6.8 / 6.9 | 5 mm | 0/18 | - | 2.4 | 47 mm tall: no clear approach 12 (side grips into the table, top grips' fingers into the table or the item), bin out of reach 6 (reach/plan); naming 0 (eyes) |
| yellow ball | 18/18 / 18/18 | superquadric 8, cylinder 9 | 6.9 / 5.8 | 5-7 mm | 0/18 | - | 2.7 | 40 mm: no clear approach 18 (reach/plan) |
| white ball | 6/6 / 12/12 | cylinder 4, box 2 | 3.2 / 2.7 | 5-7 mm | 0/6 | - | 2.9 | no clear approach 6 (reach/plan) |
| long screw | 10/12 / 0/12 | points 10 | 4.2 / 7.5 | 22 mm | 0/12 | - | 1.6 | 10 mm tall: "too far: out of reach for every grip" 10, even at 0.68 m (reach/plan; the wording is misleading); not offered 2 (eyes) |

No passing rehearsal needed the slip-risk "held firm" re-run. Of the 83 passes, 64 passed on try 1, 10 on try 2
and 9 on try 3. No rehearsal's final verdict was a slip, so **physics failures are 0**. One try slipped: the L03_02
paper cup, `l:side20@-80^9`; its last try then failed on the drop's reach. **Tooling failures are 0** after the
script fixes below.

**Occluded can (task 2).** Yes, it backs out to the fingertips and slips. At 22 mm spread the 71 mm can
(`obj_4`) gets grips backed out **30 / 32 / 34 mm** with 29 / 25 / 29 mm a side. All three slip out at the lift, and
the held-firm re-run fails too (HEAD's held firm can't lift the pad friction; see bug 1). The same can at 7 mm:
**PASS try 1, back 0, 14 mm a side, 9.8 s.** The 78 mm can (`obj_5`) can't open 44 mm of clearance even backed out,
so the planner relaxes to 14.8 mm a side at back 12-14 mm. Try 1 slips, try 2 passes (22.7 s). At 7 mm it passes
try 1 (back 10, 12.6 s). On this mat no can was flagged hidden: all 36 cylinder fits got 7 mm. The L06 can merged
into the cube's mask is the case that happens instead (eyes).
- **Paper cup at its own spread:** as a cylinder (7 mm) it is held deep, back 2-10 mm, 14 mm a side, 10/11 pass.
  As "points" (12 mm, or 27 mm when flagged hidden) it mostly gets no grip (17/19). The 2 points that did pass
  (L03_01 at 27 mm, L03_03 at 12 mm) are **backed out 34 mm** with 17-22 mm a side. The twin holds them only because
  a points item enters the twin as a flat-sided box. The real cup is round (lip 91 mm), so this is the can-slip
  geometry and a likely real slip. A twin pass on a "points" cup is not evidence it holds.
- **Sock at its own spread (5 mm):** never gets a grip (no clear approach / out of reach in 18/18), so it never
  reaches a hold. Backing out is not its problem; its height is.

**Three in a row (task 3)** (`demo1_readiness.py seq`: the voice path's rehearsal inputs, `merge_lift` off; pick
n+1 starts at the ready pose where pick n's rehearsal ended, and the last ends at the start pose; the picked item
leaves the table and stands in the bin where it was let go): **8 of 18 sequences pass**, 19-42 s of rehearsal per
sequence (median 25 s). By layout and order (each of the 6 looks per layout):

| layout (spots) | order | full passes | total s (passes) | first failure in the others |
|---|---|---|---|---|
| L08: bottle B1, can A3, cube C1 (+ cup D3) | bottle, can, cube | **4/6** (one with the cup as a 4th: 4/4, 40.1 s) | 23.4-40.1 | can's left-arm drop "arm 16-22 mm from something" 2 |
| L09b: can A2, cube B3 (45 deg), bottle C4 | can, cube, bottle | 2/6 | 19.2, 24.7 | bottle: fingers touch it at close 4 |
| L03: can A1, cube B3, bottle C4 | can, cube, bottle | 2/6 | 25.1, 42.2 | cube "no clear approach" (superquadric/box fit at B3) 3, can drop misses the bin 1 |

The order matters. Cube first, then can **fails** (L05 cube -> can, and L08 bottle -> cube -> can): the can's
left-arm drop reaches only the bin's nearest spot, and the cube already lies there. That holds both from the ready
pose and from the tucked pose (`--no-ready`), so it isn't the ready pose. The can **alone** from the same L05 look
passes (7.9 s). L05 fails the other order too: after the can, the cube's three tries are all left-arm grips whose
drop misses the bin (the right-arm grip that passed alone wasn't among them).

**Recommendation for tomorrow's first real tries (task 4): the coke can, the Rubik's cube and the clear bottle**,
the bin where it stood on 12-11:
Pass counts per spot below are over the 6 looks of each layout that used it (`table_side*.json`):
- **can on the left half, away from tall neighbours**: A2 (0.90, +0.155) 6/6, C3 (0.68, -0.20) 6/6, A1 (0.90,
  +0.23) 8/12. Avoid D1 (0.68, +0.23) 3/6, and the bottle standing beside the can's path to the bin (A3 with the
  bottle at B1: 2/6; the failures are the carry touching the bottle). Avoid B2 touching the cube (L06: 0/6, one mask).
- **cube at the centre or right**: C1 (0.68, -0.05) 6/6, D6 (0.62, +0.08) 6/6. **Not on the left far row** (A3, A5:
  0/12, "bin out of reach with the item held"). Only the right arm passes the cube.
- **bottle on the right far / centre**: B1 (0.90, -0.05) 6/6, D2 (0.68, +0.15) 4/6. C4 (0.62, -0.05) passes 9/12
  alone but was touched at close 4 times in sequences.
- **Say the can first** (then cube, bottle in any order), or the bottle, then the can, then the cube. Keep the items
  >= ~5 cm apart: L06's touching can + cube became one mask (can 0/6, cube 0/6).
- Why these three: they are the only kinds that are named (94 % / 91 % / 100 % without the VLM) **and** pass the
  rehearsal at their good spots, held at the fingers' depth (can back 0-12 mm, bottle 0-6 mm). The cube's 18-36 mm
  back is a flat face, which the hold-line analysis doesn't cover. The flashlight standing is 6/6 in the twin but 0/12
  named without the VLM. Balls, sock, screw and lying flashlight never pass. The cup passes only when fitted as a
  cylinder (11 of 32 ahead looks).

## Failures by class

**eyes (wrong shape / size / place, not offered, not named)**
- The paper cup is "points" in 19/32 looks ahead (+14 mm far bias, 21 mm centre error). 17 of its 24 rehearsal
  failures are points fits, plus 4 not offered. Proposal P5 of `capture_1211.md` (place hollow items from the colour
  outline). A points item enters the twin as a box (`roplay/perception/eyes/objects.py:1270`), so the 2 cup passes
  at back 34 mm are twin-only.
- L06: can and cube touching, under one mask: can not offered 2 / "points" 6 x 15 cm 4, cube not offered or points.
  Same as `capture_1211.md` section 2.
- Cube at B3 (far right, 0.90 m) as a superquadric / box with rounded ends: "no clear approach" in L03 (3/6). Corner-on
  (L09b) it is a 7.8 cm cylinder (P3), and that *passes*.
- Naming without the VLM: sock 0/36, flashlight 0/24, screw 0/12 (SAM 3's text head; P6).
- The clear bottle reads 20 mm narrow (box 4.1-4.5 cm vs 6.1). It still passes 19/24; the 3 "touched at close" at
  L09b C4 may be this (the twin's narrower bottle lets the fingers' second link reach it; unconfirmed).

**reach / plan (no grip, out of reach, collision)**, the largest class with the bin at (0.76, -0.44):
- The left arm reaches only the bin's near spot: can drops "misses by 42-63 mm" / "arm 16-22 mm from something"
  from A1, D1 and A3. Right-arm items held on the left far row: "bin out of reach with the item held; move the robot
  (or the bin) ~2-8 cm closer" (cube A3/A5 12, sock 6, flashlight lying D2 6). The bin's place on the table, not the
  items, decides these. Moving it ~5 cm toward the robot / centre is the cheapest thing to try (not rehearsed here:
  the side looks saw the bin where it was).
- Items 47 mm tall or less (sock, balls, screw): every grip's ghost is too close to the table or the item, or the top
  grips get < 8 mm of pad (`pad_min_engage_m`, `roplay/motion/fingers.py:483`). This is the planner's design limit,
  not changed here.
- The carry collides with a 15 cm neighbour (the can's carry vs the bottle at B1; 4 in L08) or drags the can on the
  table (L10 A1, 2).

**physics (slipped):** no final verdict in the sweep (0 of 198 rehearsals); one cup try slipped on the way to a
reach refusal. The only slips are the occluded-can case above (22 mm spread).

**tooling** (fixed on this branch, each with a test):
- `scripts/stage_sweep.py` built scenes from the look ahead alone; the live look adds the side shots. Now
  `--side` (and `--side-from '{layout}_sweep/look'`) adds them (`side_paths`, `tests/test_stage_sweep.py::
  test_side_paths_are_the_frames_own_sweep_shots`).
- `stage_sweep.py eyes` printed nothing when a look failed to load (a stale twin model in a fresh worktree failed
  silently); it now prints the reason.
- The rehearsal rows now carry the pick's finger fit (`geom`: back / side / open / stall mm) and `slip_risk`
  (`grip_geom_brief`, tested).

### Pipeline issues found (described, not changed: judgement calls, not crashes)

1. **Held firm can't hold: `roplay/sim/rehearse.py:869-883`** (`held_firm`) raises the item's friction to 1.5. The
   pad x item contact uses `min(pad_mu, item_mu)` (`roplay/sim/g2_model.py:604`), so the pads stay at 0.425 and the
   slip-risk re-rehearsal slips like the original. Repro: `demo1_readiness.py spread --scene
   out/demo1_1211/occluded/scene_p1.yaml --item obj_4 --pose-std 0.022 --joints out/demo1_1211/occluded/tucked.json`
   gives 3 slips, then "held firm it failed too: not the physics". Fixed on the unmerged
   `worktree-agent-adc329b557307290d` (`held_firm_grip`).
2. **The finger fit buys side clearance by backing out:** `roplay/motion/fingers.py:466` tries back 0..BACK_MAX
   for the full 2-sigma clearance before `roplay/motion/stance.py:1304` relaxes the clearance. So a round item with a
   large spread is planned at the fingertips (obj_4 at 22 mm: back 30-34 mm, slips; the points cup: back 34 mm). The
   hold line on the same unmerged branch addresses it. With P1 a clean can is fine (back 0-12 mm in all 25 can passes).
3. The unseen-space check depends on the side sweep being on. If a look runs without it (sweep failed or timed out,
   `scripts/eyes_scene.py` "side sweep still running ..."), most right-arm drops into this bin refuse.

## What would block tomorrow morning

- **The side sweep must run with every look.** Without it the cube is 0/7 and most right-arm drops refuse.
- **The bin's place.** At (0.76, -0.44) the left far row is out of the bin's reach for right-arm items, and the
  left arm reaches one drop spot, which a cube already in the bin blocks. Put the items as above and say the can
  first, or try the bin ~5 cm closer (untested).
- **No VLM:** the sock / flashlight / screw can't be asked for.
- **A partly hidden can (+15 mm) on HEAD slips in the rehearsal and is refused** (safe, but a refusal). Keep items
  apart so their outlines don't touch (`roplay/perception/eyes/objects.py:777`, `mark_occlusions`: 3 px).
- Not blocking: no rehearsal's final verdict was a slip. Passes take 6-30 s on the Mac (median 7-10 s per kind;
  64 of 83 pass on try 1).

## Files and how to rerun

Outputs (untracked) in `out/demo1_1211/`:
- `sweep/`: the eyes on all 60 straight-ahead frames, rehearsals of the `_00` frames without side looks
- `sweep_side/`: 10 sweep looks with their own side shots
- `sweep_side5/`: the 50 numbered frames with their layout's side shots
- `table_*.json`: per kind, every pick
- `occluded/`: the can-slip scene copy, `*_std22.json` / `*_std7.json`
- `spread/`: cup / sock at their own spreads
- `seq/`, `seq5/`: the sequences

```
E=~/.venvs/roplay-eyes/bin/python ; P=.venv/bin/python ; K=data/robot/capture_1211/answers.yaml   # (main checkout's data)
$E scripts/stage_sweep.py eyes --key $K --out out/demo1_1211/sweep --frames <60 straight-ahead frames>
$E scripts/stage_sweep.py eyes --side --key $K --out out/demo1_1211/sweep_side --frames L01_sweep/look,...,L10_sweep/look
$E scripts/stage_sweep.py eyes --side --side-from '{layout}_sweep/look' --key $K --out out/demo1_1211/sweep_side5 --frames L01_00,...,L10_04
$P scripts/stage_sweep.py rehearse --out out/demo1_1211/sweep_side5 --workers 3
$P scripts/demo1_readiness.py table --run out/demo1_1211/sweep_side5 --key $K --out out/demo1_1211/table_side5.json
$P scripts/demo1_readiness.py spread --scene <scene.yaml> --item obj_4 --pose-std 0.022 --joints <tucked.json> --out ...
$P scripts/demo1_readiness.py seq --run out/demo1_1211/sweep_side5 --frame L08_00 --order "clear bottle,coke can,rubiks cube" --out ...
```

The answer key fitted stage_sweep's format as generated (`scripts/mat_answer_key.py`); no converter was needed. A
fresh worktree needs `third_party/` (a link to the main checkout's) and `python -m roplay.sim.g2_model` with each
venv, or every look fails at "capture" (stale twin model).
