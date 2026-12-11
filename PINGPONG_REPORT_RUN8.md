# Ping pong run 8 (12-08): the playing grip, defined (twin only)

- **Twin only.** Nothing moved hardware and no robot was contacted. The robot profile's `control:` block is
  unchanged.
- **Caps.** 1.0 / 1.5 / 2.0 rad/s are labelled twin parameters. The real robot's ceiling is 2.0; 1.5 is its new
  operator-only transit speed.
- **No safety code touched:** safety.py, motion_gate.py, real_g2.py, speed_cap.py, speed_policy.py, profile.py, the
  gate, swing.check_plan, the self-body check, the person rule.
- **No config edited.** The profile's `rally.paddle_handle_box_m` still says 30 x 100 x 24 mm. The measured handle
  goes in as a twin-only override (`--handle measured`). Please update the profile by hand if wanted.
- **Every new behaviour is opt-in;** defaults are as before.
- **Protocol** (run 7's), unless stated:
  - 3 seeds (2, 7, 11) x 30 balls, gentle feed and DeepMind (DM) shots, clean return rule, published contact,
    spin predictor with the DM prior;
  - run 6/7's best natural configuration: stance, stand-back 0.764 m, kinetic chain, no IK prior at contact, 5 cm
    reach margin;
  - each grip's own ready pose, re-picked by `natural_ready.py`;
  - 90 balls per cell: a cell's binomial standard error is ~5 points at 50 % and ~3 at 10 %.

## 0. Summary

- **Grip B (pads on the flat faces) moves the hits off the friction axis, as the brief expected.**
  - The median hit's peak torque about the pads' normal is 0.5-0.8 N*m in B against 1.5-3.1 N*m in A.
  - Slip per hit about that axis: 0.004-0.03 deg in B (median per seed, before any loss), 0.14-7.5 deg in A.
  - B's hits load the flap axis instead. The fingers hold that one, after the V's free play.
- **The swing itself still overloads it, in both grips.** The real fingertips touch only at their ends (the V), so
  the friction axis holds ~0.11 N*m (assumed: 2 tip lines, mu 0.425, 25 N).
  - The paddle's gravity and the swing's inertia about that axis are 0.18-0.36 N*m (p99) and up to 0.56 N*m.
  - Bare A, bare B, B in a grip-aware ready pose, and B in the user's printed TPU tube all lose the paddle (turn
    > 30 deg) in 68 of 69 seed-runs, after 0-8 hits.
  - Returns with slip on: A 1.1 %, B 0.6 %, B grip-aware 8.1 %, B + tube 10.2 % mean.
  - On run 7's protocol (slip counted from the first tick) every friction grip is lost on the walk-up to the ready
    pose, before the first ball.
- **The friction at which each grip survives** (offline from the twin's load traces, checked online; section 3):

  | grip | keeps the paddle (< 30 deg) from | holds it within 5 deg from |
  |---|---|---|
  | A | 1.8-2.6x the V-tip assumption (0.19-0.28 N*m) | 2.4-3.4x (0.25-0.36 N*m) |
  | B | 2.0-3.7x (0.21-0.39 N*m) | 2.6-4.0x (0.28-0.43 N*m) |
  | B + printed TPU tube | 1.1-1.7x its own 0.21 N*m (0.23-0.36 N*m) | 1.3-2.0x (0.28-0.43 N*m) |

  - For reference, run 7's flat-pad assumption was 0.15 N*m. Every grip needs ~0.25-0.43 N*m about the pads'
    normal to keep the face within 5 deg, which is 2.4-4x the estimate.
  - That number is the cheapest thing to measure (bench: a lever and hanging weights).
- **Pick: grip B in a V-matched TPU sleeve with fingertip pockets** (definition in section 4, spec in
  `docs/research/ping_pong_run8_1208/part.md`).
  - Lost 0 of 18 seed-runs. Returns 29.8 % mean, the same as the welded grip B (29.6 %) and above welded A
    (22.2 %).
  - Paddle within 0.5 deg in its pocket. Face error at hits median <= 0.1 deg, p90 0.9 deg.
  - 0 faults. Joint 7 used -1.50 .. +1.00 rad of +-1.54.
- **The user's printed sleeve.** The 25.6 x 24.6 tube is loose. If the twin's sleeve is made:
  - **use TPU, not PLA**;
  - make the **bore 24.4 x 23.4 mm** (the middle fit ring), if that ring slides on with a firm push and does not
    turn when twisted by hand;
  - 25.0 x 24.0 if 24.4 won't seat;
  - 23.8 x 22.8 only if 24.4 still turns.

  A plain tube (the print as it is), even a tight one, isn't enough. Its tip-line contact still slips (B + tube
  above). The V-matched faces and the pockets do the holding; the bore only keeps the sleeve on the handle.
- **The shadow-swing test** (section 5, data in `docs/research/ping_pong_run8_1208/shadow/`):
  - 9 real twin strokes: 2 at cap 1.0, 3 at 1.5, 4 at 2.0;
  - peak joint speed 0.99 / 1.54 / 1.89 rad/s;
  - >= 0.41 m from the table at the robot's placement, body gap >= 0.10 m, every pose through the rally gate;
  - with the start pose -> ready-pose approach and what to measure.

## 1. Setup

- **Branch.** `pingpong` sits on 69390e8 (the g2-runtime head, which is `g2-latest`). It contains 1490d2a: run 7,
  the twin-only speed ceiling (twin marker), the dynamic speed classes and the accel fix. Nothing to merge.
- **Rally tests before any change:** 166 passed, 1 skipped (22 min, load ~15). The known failure,
  `test_rally_stereo::test_a_rally_runs_on_the_stereo_tracker`, passed this time.
  - Run 7 tied it to a wall-clock check, a frame stamp within 0.2 s of `time.monotonic`, under load average 30.
  - It is load-dependent, not broken. Not investigated further.
- **The DeepMind shots file was missing on this machine.**
  - Re-fetched from github.com/google-deepmind/competitive_robot_table_tennis at commit 54cf18e (`rallies.json`,
    sha256 300f4bf19556..., the same file as run 7). Data CC-BY-4.0, code Apache-2.0.
  - 38 MB in `data/pingpong/`, git-excluded locally (`.git/info/exclude`); not committed.

## 2. Grip A vs grip B vs B + sleeve / tube (stage 1)

### 2.1 What was built (twin options; defaults unchanged)

- **The measured handle**, 26 mm wide (in the blade's plane) x 97.5 mm x 25 mm thick (`mount.MEASURED_HANDLE_M`,
  `--handle measured`).
  - It goes in through `RallyTwin(mount={"handle_box": ...})`. The swing library's cache key includes a
    non-profile handle box (absent otherwise, so old keys are unchanged).
  - With the twin's paddle 120 mm from the TCP, the 97.5 mm handle's end sits 55 mm behind the TCP. The official
    mesh's palm is 55-59 mm behind it, so "pushed in fully" is the twin's geometry. The fingertips are 10 mm past
    the TCP, 32 mm from the blade's edge.
- **Grip B** = `paddle_grip="in_hand"` at mount 0 / 90 / 0.
  - The face normal is the pads' normal (tool y); the handle is along the approach axis.
  - A twist of 0 or 90 deg now seats the handle on its flats. Run 7's twisted in-hand grip still rides its corners.
- **The V-tip contact** (`--grip-contact vtip`; `docs/research/ping_pong_run8_1208/vtip.md`):
  - **V angle 5 deg a side, plausible 3-8 deg; confidence low to medium.**
    - From the stall: -0.120 rad against the official meshes' 17-18 mm, which takes up ~3.5 mm a side over
      the distal link's 43 mm.
    - From the wrist photo: a gap at the pads' back end, foreshortened.
  - Each finger touches along a 20 mm line at its end.
  - Pads' normal: friction 2 x mu N b / 4 = **0.106 N*m** (run 7's flat pads: 0.15).
  - Third axis: the handle pivots about the two tip lines, friction mu N d (0.27 N*m) inside **+-5 deg of free
    play**, then it meets the fingers. Nothing re-centres it.
  - Handle axis: seated, as before.
- **Which axis is which:**
  - In A the third axis is the blade's in-plane axis, and the friction axis is the face's flap axis (the hits).
  - In B the third axis is the face's flap axis (the hits go into the V's play), and the friction axis is the
    blade's in-plane spin (gravity and swing inertia).
- **The printed TPU tube** (`paddle_grip="tube"`): 2 mm wall, 50 mm long, 13.3 g, round the handle, no pocket and
  not V-matched. That is tip lines on TPU (mu 0.85): 0.21 N*m.
- **B + sleeve** = run 7's sleeve model at mount 0 / 90 / 0:
  - V-matched TPU faces in full pad contact (x seated);
  - a fingertip pocket about y (0.5 deg clearance, re-seated by its walls);
  - 16.6 g.
- **Grip-aware ready poses** (`natural_ready.py --hold-frac 0.8`): the library seed and the pick must keep the
  paddle's gravity torque about every friction axis under 80 % of its hold at the ready pose ("B_hold", "A_hold",
  "Btube_hold").
  - For A this changed nothing (A's ready pose loads its friction axis 0.05 N*m).
  - For B the most natural ready pose loads it 0.13-0.15 N*m, over the 0.106 hold. The grip-aware one keeps it at
    0.01-0.05.
- **When slip counts** (`--grip-slip-from serve`): from the first ball, with the paddle seated at the ready pose.
  - Run 7 counted from the twin's first tick, which includes the walk-up from the travel tuck. On that protocol
    every friction grip here is lost on the walk-up, before any ball (18 / 18 seed-runs A, 18 / 18 B: section 2.3).
  - Run 8's tables use "serve", so the grips are compared in play.
- **Logs:**
  - `GripSlip` also logs the face's error at each hit, and can save its load trace (`--grip-trace`).
  - `ArmDynLog` logs each joint's range.
  - Tests: `tests/test_rally_grip8.py` (8).

### 2.2 Results (slip on, V tips, from the first ball; "+noslip" = welded paddle, the same ready pose)

Returns (clean rule, %), lost = the paddle turned > 30 deg in the fingers (seed-runs), U = unnaturalness (0 = inside
every human band). Full per-cell rows: `results/ping_pong_run8_1208/grip8.md`.

| config | gentle 1.0 | dm 1.0 | gentle 1.5 | dm 1.5 | gentle 2.0 | dm 2.0 | mean | lost (seed-runs) | fewest hits before lost | face error at hits, med / p90 (deg) | ready U | contact U | joint 7 range (rad) | joint 5 range (rad) | faults |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A (pads on the thin edges) | - | 0.0 | 1.1 | 3.3 | 1.1 | 0.0 | 1.1 | 15 / 15 | 0 | 31.0-40.3 / 172.1 | 0.60-0.76 | 0.58-0.79 | 0.62 .. 1.50 | -0.69 .. 1.24 | 0 |
| A, welded | 7.8 | 7.8 | 26.7 | 25.6 | 34.4 | 31.1 | 22.2 | 0 / 0 | - | - | 0.60-0.76 | 0.57-0.85 | 0.62 .. 1.50 | -0.37 .. 1.25 | 0 |
| B (pads on the flat faces), most natural ready pose | 0.0 | 1.1 | 0.0 | 0.0 | 0.0 | 2.2 | 0.6 | 18 / 18 | 0 | 0.0-0.0 / 0.1 | 0.84-0.89 | 0.67-0.93 | -1.50 .. 1.00 | -2.22 .. 0.49 | 0 |
| B, welded | 4.4 | 14.4 | 45.6 | 38.9 | 33.3 | 41.1 | 29.6 | 0 / 0 | - | - | 0.84-0.89 | 0.67-0.93 | -1.50 .. 1.00 | -2.18 .. 0.49 | 0 |
| B, grip-aware ready pose | 4.4 | 2.2 | 12.3 | 8.5 | 12.2 | 8.9 | 8.1 | 18 / 18 | 0 | 0.0-2.0 / 3.7 | 1.03-1.04 | 0.65-0.76 | 0.29 .. 1.25 | -1.75 .. 0.49 | 0 |
| B grip-aware, welded | 12.2 | 10.0 | 22.1 | 17.8 | 27.8 | 20.0 | 18.3 | 0 / 0 | - | - | 1.03-1.04 | 0.67-0.74 | 0.39 .. 1.16 | -1.60 .. 0.49 | 0 |
| **B + V-matched sleeve (pick)** | 4.4 | 14.4 | 46.7 | 38.9 | 37.8 | 36.7 | 29.8 | 0 / 18 | - | 0.0-0.1 / 0.9 | 0.84-0.89 | 0.67-0.98 | -1.50 .. 1.00 | -2.16 .. 0.49 | 0 |
| B + printed TPU tube (as printed, 2 mm wall) | 5.6 | 7.8 | 11.1 | 20.0 | 5.6 | 11.1 | 10.2 | 17 / 18 | 0 | 0.0-0.2 / 0.6 | 0.84-0.89 | 0.67-0.98 | -1.50 .. 1.00 | -2.23 .. 0.49 | 0 |

`A` gentle at cap 1.0 with slip hung in the twin after the paddle was lost (section 7), so its mean is over 5 cells.

- **Without slip, B is the better geometry.** Welded B returns 29.6 % against welded A's 22.2 %, best at cap 1.5
  (45.6 / 38.9 vs 26.7 / 25.6).
  - Its ready pose is less natural (U 0.84-0.89 vs 0.60-0.76; run 7's -45 / -30 sleeve was 0.35). Its contact
    poses are about the same (0.67-0.93 vs 0.57-0.85).
- **With the V tips' friction, no bare grip keeps the paddle.**
  - A is lost after 0-1 hits: the hits pivot it about the flap axis, 0.14-7.5 deg per hit.
  - B is lost before its first hit: the ready pose's gravity load (0.13-0.15 N*m) is over the 0.106 hold.
  - B grip-aware is lost after 0-2 hits: the swings' in-plane load is p99 0.19-0.28 N*m.
  - The tube (0.21 N*m) is lost after 0-8 hits, all but 1 of 18 seed-runs.
- **Grip B's hits really are off the friction axis** (verified, median hit peak torque about each tool axis, 1 ms
  contact):

  | | about the pads' normal (y) | flap / third axis (x) | handle axis (z) |
  |---|---|---|---|
  | A (welded and slip cells) | 1.5-3.1 N*m | 0.33-0.90 | 0.38-0.83 |
  | B (welded and sleeve cells) | 0.53-0.82 | 2.4-3.2 | 0.41-0.66 |

  In B the flap hits go into the V's free play: the face's error at hits is p90 up to 3.7 deg bare, and 0.9 deg
  in the V-matched sleeve.
- **The sleeve keeps everything B has:** 0 lost, returns 29.8 % (welded B 29.6 %), the same poses. The paddle
  stays within its 0.5 deg pocket; the face's error at hits is median 0.0-0.1, p90 0.9 deg.
- **Grip-aware ready poses cost returns** (welded B_hold 18.3 % vs B's 29.6 %): the ready pose that rests the
  friction axis is less natural (U 1.04) and slower to reach. With the sleeve the ready pose doesn't need to.
- **Joint 7 (wrist roll) and joint 5:**
  - Grip B's ready pose turns the face with joint 5 (forearm roll) -1.6 .. -1.9 rad and joint 7 -0.94 .. -1.0, against
    A's joint 5 +0.15 .. +0.47 and joint 7 +1.1 .. +1.3. The 90 deg the brief expected is split across joint 5
    (~2 rad) and joint 7 (~2.1 rad) in another arm family.
  - In play, joint 7 spans -1.50 .. +1.00 rad in B and +0.62 .. +1.50 in A. Both touch 1.50 of the URDF's +-1.536,
    inside the profile's margin (the gate refuses beyond it).
  - Joint 6 sits at -0.95 .. -0.97 rad (of +-1.012) in B's ready pose and strokes: the tightest joint.
  - 0 faults, no saturated torque tick. Motor torque / URDF max 0.64 / 0.80 / 0.91 at caps 1.0 / 1.5 / 2.0 (B + sleeve).
  - The person rule's reach margin is 0.11-0.14 m at caps 1.5 / 2.0, 0.02 m at cap 1.0. These are maxima over the
    whole run, walk-up included; the 0.02 was not traced further.

### 2.3 Run 7's protocol (slip from the first tick: the walk-up included)

`results/ping_pong_run8_1208/grip8_fromstart.md`:
- every friction grip is lost at t = 16.2 s, on the move from the travel tuck to the ready pose, before any ball;
- A 18 / 18, B 18 / 18, B_hold 6 / 6 (only its cap-1.0 cells finished before the protocol switch).

For the robot, this means: hand the paddle to the arm at its ready pose, or move to the ready pose at a low speed,
unless the grip has a stop.

## 3. Friction sweep

- **Offline, exact.** Each grip axis is its own 1-DOF stick-slip. Only the friction axis depends on the unknown
  torsional friction, and in the twin its load does not depend on the slip (the planner isn't told). So the
  saved load traces (`--grip-trace`) were re-run for 57 friction scales at once (`scripts/analysis/grip_threshold.py`,
  numba, open loop in the hits).
  - The kernel matches the exact replay to 0.01 deg at 1x on every cell.
  - 12 s for 24 cells x 3 seeds x 57 scales, against ~6 min for one online cell.
- **Online check:** full twin cells at 2x and 4x (`+mt`), section 3.2.

### 3.1 The friction each grip needs (worst seed of the cell, x the grip's own 1x hold; 1x = 0.106 N*m bare, 0.213 tube)

| grip | cells | 1x hold (N*m) | kept (< 30 deg) from | within 5 deg from | within 1 deg from |
|---|---|---|---|---|---|
| A | 6 | 0.106 | 1.83-2.59x (0.19-0.28 N*m) | 2.38-3.36x (0.25-0.36 N*m) | 2.83-4.00x (0.30-0.43 N*m) |
| B, most natural ready pose | 6 | 0.106 | 2.00-3.67x (0.21-0.39 N*m) | 2.59-4.00x (0.28-0.43 N*m) | 4.36-5.66x (0.46-0.60 N*m) |
| B, grip-aware ready pose | 6 | 0.106 | 2.00-2.83x (0.21-0.30 N*m) | 2.38-3.36x (0.25-0.36 N*m) | 2.59-4.00x (0.28-0.43 N*m) |
| B + printed TPU tube | 6 | 0.213 | 1.09-1.68x (0.23-0.36 N*m) | 1.30-2.00x (0.28-0.43 N*m) | 1.41-2.18x (0.30-0.46 N*m) |

The range is over the six cells (gentle / DM x caps); the higher end is cap 2.0. In terms of the pads' torsional
friction length (hold / 2N): **~5-9 mm** to keep the face within 5 deg. Run 7 assumed 3 mm for flat pads; the V tips'
line contact is 2.1 mm.
Full grids (57 scales, 0.125-16x): `results/ping_pong_run8_1208/thresholds_serve.json` (`thresholds_fromstart.json`:
run 7's protocol).

### 3.2 Online cells at 2x / 4x (returns %, lost seed-runs)

| grip | friction (x the grip's 1x) | N*m about the pads' normal | gentle 1.0 | dm 1.0 | gentle 1.5 | dm 1.5 | gentle 2.0 | dm 2.0 | mean | lost (seed-runs) |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 1x | 0.106 | - | 0.0 | 1.1 | 3.3 | 1.1 | 0.0 | 1.1 | 15 / 15 |
| A | 2x | 0.213 | - | - | 31.1 | 22.2 | 28.9 | 23.3 | 26.4 | 2 / 12 |
| A | 4x | 0.425 | 7.8 | 6.7 | 32.2 | 25.6 | 26.7 | 30.0 | 21.5 | 0 / 18 |
| A | welded | - | 7.8 | 7.8 | 26.7 | 25.6 | 34.4 | 31.1 | 22.2 | - |
| B | 1x | 0.106 | 0.0 | 1.1 | 0.0 | 0.0 | 0.0 | 2.2 | 0.6 | 18 / 18 |
| B | 2x | 0.213 | 6.7 | 8.9 | 6.7 | 21.1 | 5.6 | 8.9 | 9.7 | 16 / 18 |
| B | 4x | 0.425 | 6.7 | 13.3 | 46.7 | 41.1 | 38.9 | 40.0 | 31.1 | 0 / 18 |
| B | welded | - | 4.4 | 14.4 | 45.6 | 38.9 | 33.3 | 41.1 | 29.6 | - |
| B grip-aware | 1x | 0.106 | 4.4 | 2.2 | 12.3 | 8.5 | 12.2 | 8.9 | 8.1 | 18 / 18 |
| B grip-aware | 2x | 0.213 | 10.0 | 7.8 | 13.5 | 8.7 | 11.1 | 22.2 | 12.2 | 13 / 18 |
| B grip-aware | 4x | 0.425 | 13.3 | 11.1 | 25.6 | 15.4 | 30.0 | 28.9 | 20.7 | 0 / 18 |
| B grip-aware | welded | - | 12.2 | 10.0 | 22.1 | 17.8 | 27.8 | 20.0 | 18.3 | - |
| B + tube | 1x | 0.213 | 5.6 | 7.8 | 11.1 | 20.0 | 5.6 | 11.1 | 10.2 | 17 / 18 |
| B + tube | 2x | 0.425 | 2.2 | 15.6 | 42.2 | 36.7 | 34.4 | 38.9 | 28.3 | 0 / 18 |
| B + tube | 4x | 0.850 | 3.3 | 13.3 | 42.2 | 36.7 | 34.4 | 42.2 | 28.7 | 0 / 18 |

- **The online cells agree with the offline thresholds:**
  - A at 2x loses 2 of 12 seed-runs (offline: kept from 1.8-2.6x);
  - B at 2x loses 16 / 18 and grip-aware B 13 / 18 (offline: 2.0-3.7x and 2.0-2.8x);
  - at 4x (0.425 N*m) nothing is lost and returns reach the welded paddle's: B 31.1 % against welded 29.6 %;
  - the tube at 2x (0.425 N*m) loses nothing either.
- A at 2x cap 1.0 (both cells) hung in the twin after a loss and was killed (section 7).

- 0.5x was not run online: every grip is already lost at 1x, and a lower hold only loses sooner. The offline sweep
  covers 0.125-16x.
- The sleeve's in-plane axis is a stop (the pocket), not friction, so it has no friction threshold. Its assumed
  limit is the pocket wall's bearing (`part.md` section 3).

## 4. The playing grip (stage 2)

**Grip B in the V-matched sleeve.**
1. Slide the TPU sleeve (`part.md`) onto the handle with its pocket ends toward the blade, so it covers 20-70 mm
   from the blade's edge.
2. Put the paddle in the open gripper so that each finger pad presses one of the sleeve's wide faces. These are the
   handle's flat faces, parallel to the blade. The fingers then close across the handle's 25 mm thickness, and the
   blade's faces are parallel to the pads.
3. The handle runs straight out of the fingers along the approach axis. Push it in until the handle's end touches
   the palm: the fingertips then sit ~32 mm from the blade's edge, each at its pocket's closed end.
4. The hitting face (the twin's +z face) is on the outer finger's side (`outer_link4`). Mark that rubber.
5. Close at the usual command. Expect the stall ~0.015 rad wider than the bare handle's -0.120 rad.
6. At the ready pose, the face points at the opponent, slightly up: face normal (0.96-0.99, -0.12..+0.14,
   0.11-0.27) in the table frame. On this arm that is forearm roll (joint 5) -1.6 .. -1.9 rad and wrist joint 7
   -0.94 .. -1.0 rad. Grip A's ready pose had joint 5 +0.15 .. +0.47 and joint 7 +1.1 .. +1.3.

**In one paragraph, at the robot:** slide the V-matched TPU sleeve onto the handle with its pocket ends toward the
blade, covering 20-70 mm from the blade's edge. Put the paddle into the open gripper with the blade's faces parallel
to the finger pads, so that each pad lands on one of the sleeve's wide faces (the handle's flat faces) and the
fingers close across the handle's 25 mm thickness. The handle runs straight out of the fingers. Push it in until its
end touches the palm: each fingertip then sits at its pocket's closed end, ~32 mm from the blade's edge. The hitting
rubber is on the outer finger's side. Close at the usual command; the stall should read ~0.015 rad wider than the
bare -0.120. At the ready pose the hitting face looks at the opponent, a little up, with the forearm rolled to
joint 5 ~-1.6 to -1.9 rad and the wrist at joint 7 ~-0.95 rad (grip A's was +1.1 to +1.3).

**Slip margin:**
- In the twin the sleeve's pocket carries the in-plane load: p99 0.22-0.34 N*m, max 0.51 N*m, median hit peak
  0.5-0.8 N*m over 1 ms. The paddle moves 0.005-0.03 deg per hit and stays within the 0.5 deg clearance, 0 lost.
  The margin is the pocket wall's bearing strength, assumed to hold (~0.2 mm wall bend at 0.3 N*m, `part.md`).
- **Bare** grip B would need 0.21-0.39 N*m about the pads' normal to keep the paddle at all, and 0.28-0.43 to keep
  it within 5 deg. That is 2.0-4.0x the V-tip estimate: the margin bare is 0.25-0.5, i.e. it fails.
- If the bench shows >= 0.45 N*m, bare B is playable and the sleeve optional.

## 5. The real shadow-swing test (stage 3)

`docs/research/ping_pong_run8_1208/shadow_swings.md` (the plan and what to measure) and
`docs/research/ping_pong_run8_1208/shadow/shadow_c{1.0,1.5,2.0}.json` (data: each stroke's 100 Hz command, the
ready pose, the stance, the approach).

- **The strokes.** Real twin strokes with B + sleeve that met the ball (1 seed x 30 gentle balls per cap), picked
  across the contact's sideways spread plus the fastest. All returned.
- **The start.**
  - Start pose: the robot's 12-08 reading, right arm hanging.
  - One straight joint leg to the ready pose passes the rally gate, the table's 17 cm rule and the body gap, with
    the table where the user said it is: 3.5-3.9 rad of joint travel, ~4-5 s at 1.0 rad/s.
  - The torso first goes into the twin's stance (listed).

| cap | # | contact (table frame, m: x, y, z over the top) | duration s (contact at) | peak joint speed rad/s (joint) | peak accel rad/s^2 | table: twin / robot (m) | twin tracking max (mrad) | grip load peak, in-plane / flap (N*m) | paddle turn in the sleeve (deg) |
|---|---|---|---|---|---|---|---|---|---|
| 1.0 | 1 | -1.487, +0.111, 0.24 | 2.61 (0.61) | 0.99 (j2) | 20.1 | 0.11 / 0.46 | 64 | 0.27 / 0.29 | 1.5 |
| 1.0 | 2 | -1.452, +0.160, 0.31 | 2.64 (0.65) | 0.97 (j2) | 19.2 | 0.09 / 0.41 | 72 | 0.32 / 0.33 | 1.6 |
| 1.5 | 1 | -1.438, -0.204, 0.32 | 2.93 (0.79) | 1.54 (j2) | 19.6 | 0.13 / 0.44 | 98 | 0.32 / 0.31 | 1.5 |
| 1.5 | 2 | -1.490, +0.070, 0.40 | 2.77 (0.76) | 1.44 (j6) | 29.2 | 0.13 / 0.47 | 98 | 0.33 / 0.45 | 1.5 |
| 1.5 | 3 | -1.493, +0.137, 0.33 | 2.89 (0.75) | 1.39 (j6) | 21.8 | 0.14 / 0.46 | 90 | 0.38 / 0.32 | 1.6 |
| 2.0 | 1 | -1.439, -0.100, 0.34 | 2.11 (0.74) | 1.86 (j6) | 16.1 | 0.11 / 0.45 | 124 | 0.26 / 0.28 | 1.3 |
| 2.0 | 2 | -1.599, +0.105, 0.18 | 2.76 (0.62) | 1.86 (j6) | 22.9 | 0.11 / 0.46 | 112 | 0.34 / 0.46 | 1.5 |
| 2.0 | 3 | -1.616, +0.212, 0.23 | 2.64 (0.71) | 1.86 (j6) | 25.9 | 0.14 / 0.46 | 112 | 0.62 / 0.55 | 1.6 |
| 2.0 | 4 | -1.334, -0.093, 0.45 | 2.66 (0.72) | 1.89 (j2) | 22.5 | 0.10 / 0.42 | 132 | 0.25 / 0.36 | 1.5 |

Command-side peaks step at the cap (0.98 / 1.47 / 1.96 rad/s); the speeds above are the twin arm's response.

Measure: tracking per joint against the twin's lag, the stop distance, wrist-camera frames for the paddle's in-plane
turn / flap before and after each swing, a chalk line on the sleeve and fingertip, and the gripper's stall angle /
effort before and after. Optionally, one tethered bare-B swing at cap 1.0 to read the real torsional friction.

## 6. Renders (stage 4)

`docs/research/ping_pong_run8_1208/`:
- `grip_closeup.png`: A / bare B / B + sleeve at their cap-1.5 ready poses. Two views: across the fingers, and
  along the pads' normal. The twin's official OmniPicker meshes, with the paddle boxes. The sleeve is the twin's
  box, not the wedge.
- `stroke_A_vs_Bsleeve_c1.5.{mp4,gif}` and `_sheet.jpg`:
  - grip A (welded, for the pose) and B + sleeve (slip on), the same seed and feed, cap 1.5;
  - the ready pose and two returns each, aligned on contact;
  - side view and behind the robot, next to the reference human.

## 7. Verified vs assumed

**Verified (in the twin, or by test):**
- the measured handle in every check (gate, self-body, payload);
- grip B's face normal = the pads' normal, and its ready poses and strokes through the gate and the self-body check;
- **hits move off the friction axis in grip B** (the torque table above);
- every grip's loss or survival under the stated friction, and the offline thresholds (exact against the online
  replay; online 2x / 4x cells);
- returns with and without slip; 0 faults in every cell;
- joint 5 / 6 / 7 use; reach margins and motor torques;
- the shadow strokes' clearances, speeds and accelerations, and the approach leg;
- the tests: `tests/test_rally_grip8.py` 8 new. Full rally suite: **173 passed, 1 skipped** (`tests/test_rally_*.py`, 12 min; the stereo test passed).

**Assumed (not measured):**
- the squeeze (25 N), pad mu (0.425), TPU mu (0.85);
- **the V-tip torsion (0.106 N*m): the number everything hangs on.** It comes from a 20 mm tip line, a 5 deg V
  and no measurement;
- the V angle itself (5 deg, plausible 3-8, low-medium confidence);
- that the V's free play is not re-centred;
- that the sleeve's pocket bears its load without cam-out (the stop model);
- the 1 ms ball contact behind the hit peaks;
- masses: blade 150 g, wood 0.45 g/cm^3, TPU 1.21 g/cm^3;
- the reading of "1.14 m from the head camera" as a straight line (the closer, conservative placement);
- that the real torso can take the twin's stance before the strokes;
- the slip model's loads after a paddle is lost: the payload is not turned in the load computation. "Lost" is
  judged at 30 deg, before that matters.

**Not done / blocked:**
- the friction bench test, a printed sleeve, a measured V angle;
- an online 0.5x sweep (not informative, above);
- the cell `A_hold_gentle_c1.0` (slip on) hung for 46 min on one seed after the paddle was lost (the twin spins the
  lost paddle), and was killed. A retry hung the same way; A at 2x cap 1.0 too. A cap-1.0 cell with a lost, spinning paddle loops on one seed. Not debugged: it only happens after the paddle is already counted lost.
- Warp/GPU batch rollouts don't fit here: the rally runs the CPU planner, gate and IK every tick. The GPU went to
  the renders; the friction sweep went to an offline numba kernel instead.

## 8. Installs, data, licences, compute

- **Installs:** none. numba 0.68.1 (BSD-2-Clause) was already in the reference venv (run 7).
- **Data:**
  - DeepMind competitive robot table tennis `rallies.json` (CC-BY-4.0; code Apache-2.0), commit 54cf18e,
    re-fetched, not committed.
  - The wrist photo `grip1_right_wrist_color.jpg` copied into `docs/research/ping_pong_run8_1208/`.
- **Compute** (timings per cell in `results/ping_pong_run8_1208/timings/`):
  - ready poses: 15 jobs, 9-15 min each in parallel (library builds); cached rebuilds 45-60 s;
  - main matrix: 48 cells, 4-8 min each at 5 jobs x 3 workers;
  - friction sweep: 48 online cells, plus offline 12 s;
  - shadow records: 3-5 min per cap;
  - renders: ~3 min.
  - Time lost:
    - a first pass on the profile's old handle box (the profile overrides the code default), redone;
    - the swing-library cache keyed without the handle box (fixed);
    - the missing DeepMind file.
- **Disk and GPU:** disk ~2.2 GB in ~/roplay_agents (limit 20 GB). GPU: renders only, < 1 GB, shared, checked.
