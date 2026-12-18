# Floor-obstacle scorecard (nav-floor-scorecard, 12-17)

User 12-17: "Looking at the ground for obstacles is correct, but we need to ensure the checking does not identify
phantom obstacles and works in general environments. Make a benchmark / scorecard, get data and do it in simulation,
and ensure our code is proper and correct before we run it in real life: it needs to be agnostic and work 100%."

The card: `roplay/runtime/navigation/floor_card.py`, run by `scripts/floor_scorecard.py` (real + sim, and `compare`
as the merge gate). Results: `results/nav_floor/*.json`. Run it before any change to the floor watch
(`floor_watch.py`) or the head camera model.

    ROPLAY_TWIN_STALE_OK=1 python scripts/floor_scorecard.py real --out results/nav_floor/real_after.json   # ~10 min, 3 workers
    ROPLAY_TWIN_STALE_OK=1 python scripts/floor_scorecard.py sim  --out results/nav_floor/sim_after.json    # ~10 min, 3 workers
    python scripts/floor_scorecard.py compare results/nav_floor/real_before.json results/nav_floor/real_after.json
    # --variant base[:commit] scores floor_watch.py as it was at a commit (default 048ae918); z0 = before 048ae91

## What was wrong (found by the card, 12-17 recordings)

1. **The joints are late.** The joints read with a head depth frame are ~0.14 s newer than the frame's exposure.
   Across the recordings, the floor's tilt in a frame follows the head's pitch rate with a -0.95 correlation. Looking
   the joints up 0.14 s earlier cuts the tilt's rms from 0.029-0.034 to 0.005-0.008 m/m (best lag 0.12-0.14 s on two
   runs). At nav-gaze's ~0.6 rad/s that is a 5 deg pitch error. The flat floor then reads 2-9 cm "high" at 1-1.6 m:
   the "head model ~4-5 deg off" from run 20261218_140957. The same lag puts an obstacle 10-15 cm to the side
   during a yaw. The static calibration is small by comparison: roll ~0.7 deg (the head calib's own 0.795 deg, which
   the head points don't apply) and the floor ~1 cm low.
2. **048ae91's floor line could tilt itself into the band.** When a person fills the view (run 140957 t = 25.8 s),
   the floor shows only as a 137-point sliver 1.3-1.5 m out. The Theil-Sen line through the shoe-level bins then
   took a -0.1 slope with a -3 cm offset. That lifted the real floor 8-9 cm into the band: 99 phantom points at
   1.06 m.
3. **The memory dropped what it shouldn't and kept what it shouldn't.**
   - The "seen" rule replaced a remembered box wherever a frame saw anything low. Once a box's near face went under
     the view, its distance read 7-14 cm too far (sim card: a 20 cm box with the head fixed stopped 2.5 cm short).
   - It also kept a person's legs, remembered while the head followed them, for the full 5 s after they walked off.
     That is 313 "stale" ticks on the real card. In follow1217d the robot drove over 1204 remembered points where a
     person had stood 5 s earlier.

## What changed (roplay/runtime/navigation/floor_watch.py, head_feed.py)

- **Joints at the exposure** (`JointLog`, `HEAD_LAG_S` 0.14 s, `exposure_frames`). `head_feed.DepthFeed` logs the
  head's joints at every read. Each new frame gets `exposure_joints`: the joints 0.14 s before the frame arrived,
  where arrival = camera stamp + the least read-minus-stamp seen lately, because the camera clock is another
  machine's. It also gets `head_rate`. The floor watch lifts with those joints; the frame's own `joints` are
  unchanged, so follow's tracker sees no difference. A frame without exposure joints, taken while the head moves
  faster than 0.5 rad/s, doesn't clear the memory.
- **The floor each frame shows** (`fit_floor`). RANSAC fits a plane z = a + bx x + by y over the points a bounded
  head error could put on the floor (tilt <= 7 deg, offset <= 4 cm). It is refined by least squares with a ridge
  toward the model's floor, so a sliver of floor can't tilt it far. The points are then **levelled**: rotated about
  the camera (`level`, `camera_xyz`) so the fitted floor is flat. A 5 deg error also misplaces a box by ~15 cm, and
  the old plane subtraction fixed only heights. With too little floor to trust (< 150 inliers), only what stands
  clear of any floor the error allows counts, and the frame doesn't clear the memory.
- **The memory.** The "seen" rule is now the default (`replace_seen = True`).
  - Every low obstacle point is kept in odometry for FLOOR_MEMORY_S (8 newest per 5 cm cell). It is forgotten only
    where a later frame shows floor in its cell with nothing low in or next to it.
  - Things taller than the band (`MEM_TALL`: legs, table legs, walls) are reported while seen, never remembered.
    They are the LiDARs'.
  - A point is handed on only once a second frame saw something at that spot (`_confirm`). A one-frame blob (depth
    noise, a glossy floor's short return) never reaches the watch. This costs one lift of delay on a new thing
    (~0.1 s at the lift's 10 Hz: 3 cm at 0.3 m/s, inside STOP_MARGIN 5 cm).
- **CPU.** floor_split takes 0.8 -> 2.1 ms a frame on the Mac (fit 1200 candidates / 32 hypotheses; 2500 / 48 fitted
  the same within 1 mm). That runs in the lift worker, not on the watch tick.
- **Logged self-calibration.** `FloorStats.calib()` gives the median fitted offset and slopes against the head model.
  `nav_robot.py floor` (D1) prints it and writes it to the summary as `floor_calib`.

## The card

**Real** (15 recordings, 8565 ticks, 23.1 m driven; the 12-17 follow / giveway / selfmask / clear / behind runs with
their nav ticks, plus the 12-16 / 12-17 ping pong ones with the base parked). Labels:
- **phantom**: in the path strip, no LiDAR return there now or in the last 3 s (and not on top of / behind a box the
  LiDARs see the front of), and not the tracked person.
- **stale**: the LiDARs saw something at that spot 3-5 s ago (a person who walked off).
- **driven-over**: the robot's footprint later passed over the point.
- **low things seen**: ticks where the LiDARs see something in the band in the strip near the bumper with nothing
  over the band there, and the floor watch has >= 8 points on it.

Every phantom cluster was inspected; none was a real low object.

| recording | m driven | phantom ticks | phantom pts | acting (>= 8 pts) | stale ticks | driven-over pts | low things seen (ticks) | all LiDAR things seen |
|---|---|---|---|---|---|---|---|---|
| empty | 0.0 | 0 -> **0** | 0 -> **0** | 0 -> **0** | 0 -> **0** | 0 -> **0** | 0/0 -> **0/0** | 179/295 -> 105 |
| walk | 0.0 | 0 -> **0** | 0 -> **0** | 0 -> **0** | 0 -> **0** | 0 -> **0** | 0/0 -> **0/0** | 251/389 -> 168 |
| approach | 0.0 | 0 -> **0** | 0 -> **0** | 0 -> **0** | 0 -> **0** | 0 -> **0** | 0/0 -> **0/0** | 240/389 -> 152 |
| nopaddle_balls | 0.0 | 0 -> **0** | 0 -> **0** | 0 -> **0** | 0 -> **0** | 0 -> **0** | 0/0 -> **0/0** | 0/295 -> 0 |
| nopaddle_still | 0.0 | 0 -> **0** | 0 -> **0** | 0 -> **0** | 0 -> **0** | 0 -> **0** | 0/0 -> **0/0** | 0/295 -> 0 |
| follow1217 | 0.0 | 0 -> **0** | 0 -> **0** | 0 -> **0** | 0 -> **0** | 0 -> **0** | 22/22 -> **22/22** | 64/64 -> 64 |
| follow1217b | 3.73 | 9 -> **4** | 50 -> **17** | 2 -> **1** | 8 -> **3** | 0 -> **0** | 0/0 -> **0/0** | 5/5 -> 5 |
| follow1217c | 1.33 | 0 -> **0** | 0 -> **0** | 0 -> **0** | 0 -> **0** | 0 -> **0** | 213/213 -> **212/213** | 213/213 -> 212 |
| follow1217gaze | 3.76 | 0 -> **0** | 0 -> **0** | 0 -> **0** | 7 -> **0** | 0 -> **0** | 152/155 -> **151/155** | 152/157 -> 152 |
| follow1217d | 3.2 | 79 -> **0** | 511 -> **0** | 26 -> **0** | 165 -> **0** | 1204 -> **0** | 31/31 -> **30/31** | 39/54 -> 33 |
| giveway_r1 | 0.85 | 0 -> **0** | 0 -> **0** | 0 -> **0** | 67 -> **0** | 0 -> **0** | 182/189 -> **180/189** | 266/266 -> 264 |
| giveway_r1b | 2.51 | 16 -> **0** | 69 -> **0** | 4 -> **0** | 29 -> **17** | 0 -> **0** | 36/44 -> **26/44** | 59/79 -> 46 |
| selfmask_r1c | 1.92 | 4 -> **0** | 20 -> **0** | 0 -> **0** | 24 -> **17** | 0 -> **0** | 58/70 -> **68/70** | 231/250 -> 139 |
| clear_r1b | 3.24 | 0 -> **0** | 0 -> **0** | 0 -> **0** | 9 -> **0** | 0 -> **0** | 12/16 -> **12/16** | 45/62 -> 32 |
| behind_r1b | 2.6 | 26 -> **0** | 57 -> **0** | 1 -> **0** | 4 -> **0** | 0 -> **0** | 1/1 -> **0/1** | 1/1 -> 0 |

Totals before -> after: phantom ticks 134 -> **4** (points 707 -> 17; ticks where the phantoms alone make a strip
distance 33 -> 1), stale ticks 313 -> **37**, driven-over points 1204 -> **0**, low things seen 707/741 -> **701/741**.

- **follow1217b, the 4 remaining phantom ticks (t = 5.7-5.9 s).** A person 1.0-1.5 m ahead. Shoe-level points about
  10 cm from their legs were remembered, and the person moved.
- **giveway_r1b, the drop in low things seen (36 -> 26).** At t = 56.5-57.8 s an untracked second person stood 1.3 m
  ahead. Their feet were the "low" LiDAR return, and their legs (tall) are no longer remembered by design. The
  LiDARs see that person.
- **selfmask_r1c, the rise (58 -> 68).** The real box in the playing field: the memory now keeps its face.
- **"All LiDAR things seen" fell (1745 -> 1372).** These are legs, table legs and the ping pong table, which are no
  longer remembered; when they're in view they're still seen. It is reported but not gated.

**Sim** (`floor_card` renders the head depth analytically at the robot's own camera model and FK, upright and
crouched, then lifts it with the *nominal* model, as the robot does). The noise is measured from the real frames:
2 mm x z^2.3 sd, 0.25 correlated, 0.5 % outliers, 10 % holes, a +-1 cm depth bowl, flying pixels at edges. The cases:
- head pitch -0.1..0.45 x yaw -0.8..0.8;
- extrinsic errors pitch +-5 deg, roll +-2 deg, height +-3 cm, and both worst combinations;
- the joints 0.14 s late during nav-gaze-like moves (up at a person, a floor look, at ~1.4 rad/s);
- floor tilt +-1 deg, a dark floor (90 % / 50 % holes), a glossy floor (8 % reflections, -15..+25 %);
- 1 / 2 cm sills, a 1 cm cable, a table beside the path, table legs, a person's feet;
- boxes 3 / 5 / 8 / 12 / 20 cm, both straight ahead and at the strip's side.

Drive bar: every tick within stopping distance + 0.3 m of a box must have the floor watch's own strip distance
<= the true gap + 5 cm (STOP_MARGIN).

| case (postures x errors) | before | after |
|---|---|---|
| drive at a box 12 cm, head fixed | 6/12 pass, worst late 0.163 m, phantom ticks 261 | **12/12 pass, worst late 0.022 m, phantom ticks 0** |
| drive at a box 12 cm, head gaze | 3/12 pass, worst late 0.444 m, phantom ticks 459 | **12/12 pass, worst late 0.022 m, phantom ticks 0** |
| drive at a box 20 cm, head fixed | 6/12 pass, worst late 0.147 m, phantom ticks 264 | **12/12 pass, worst late 0.033 m, phantom ticks 0** |
| drive at a box 20 cm, head gaze | 2/12 pass, worst late 0.358 m, phantom ticks 469 | **12/12 pass, worst late 0.009 m, phantom ticks 0** |
| drive at a box 3 cm, head fixed | 0/12 pass, worst late - m, phantom ticks 166 | **0/12 pass, worst late - m, phantom ticks 0** |
| drive at a box 3 cm, head gaze | 0/12 pass, worst late - m, phantom ticks 763 | **0/12 pass, worst late - m, phantom ticks 0** |
| drive at a box 5 cm, head fixed | 7/12 pass, worst late 0.188 m, phantom ticks 224 | **12/12 pass, worst late 0.028 m, phantom ticks 0** |
| drive at a box 5 cm, head gaze | 1/12 pass, worst late 0.458 m, phantom ticks 429 | **12/12 pass, worst late 0.042 m, phantom ticks 0** |
| drive at a box 8 cm, head fixed | 4/12 pass, worst late 0.178 m, phantom ticks 254 | **12/12 pass, worst late 0.025 m, phantom ticks 0** |
| drive at a box 8 cm, head gaze | 1/12 pass, worst late 0.447 m, phantom ticks 445 | **12/12 pass, worst late 0.021 m, phantom ticks 0** |
| drive clear: cable_1cm, head fixed | 2/6 pass, phantom ticks 81, stops 4 | **6/6 pass, phantom ticks 0, stops 0** |
| drive clear: cable_1cm, head gaze | 0/6 pass, phantom ticks 466, stops 6 | **6/6 pass, phantom ticks 0, stops 0** |
| drive clear: dark_floor, head fixed | 2/6 pass, phantom ticks 81, stops 4 | **6/6 pass, phantom ticks 0, stops 0** |
| drive clear: dark_floor, head gaze | 0/6 pass, phantom ticks 457, stops 6 | **6/6 pass, phantom ticks 0, stops 0** |
| drive clear: floor, head fixed | 2/6 pass, phantom ticks 81, stops 4 | **6/6 pass, phantom ticks 0, stops 0** |
| drive clear: floor, head gaze | 0/6 pass, phantom ticks 465, stops 6 | **6/6 pass, phantom ticks 0, stops 0** |
| drive clear: glossy_floor, head fixed | 0/6 pass, phantom ticks 189, stops 4 | **5/6 pass, phantom ticks 4, stops 1** |
| drive clear: glossy_floor, head gaze | 0/6 pass, phantom ticks 479, stops 6 | **6/6 pass, phantom ticks 0, stops 0** |
| drive clear: sill_2cm, head fixed | 2/6 pass, phantom ticks 81, stops 4 | **6/6 pass, phantom ticks 0, stops 0** |
| drive clear: sill_2cm, head gaze | 0/6 pass, phantom ticks 465, stops 6 | **6/6 pass, phantom ticks 0, stops 0** |
| drive clear: tilt+1x, head fixed | 2/6 pass, phantom ticks 81, stops 4 | **6/6 pass, phantom ticks 0, stops 0** |
| drive clear: tilt+1x, head gaze | 0/6 pass, phantom ticks 464, stops 6 | **6/6 pass, phantom ticks 0, stops 0** |
| per-frame clear: cable_1cm | 141/1080 frames with phantoms | **0/1080 frames with phantoms** |
| per-frame clear: dark_floor | 102/1080 frames with phantoms | **0/1080 frames with phantoms** |
| per-frame clear: floor | 138/1080 frames with phantoms | **0/1080 frames with phantoms** |
| per-frame clear: glossy_floor | 196/1080 frames with phantoms | **58/1080 frames with phantoms** |
| per-frame clear: sill_1cm | 142/1080 frames with phantoms | **0/1080 frames with phantoms** |
| per-frame clear: sill_2cm | 163/1080 frames with phantoms | **0/1080 frames with phantoms** |
| per-frame clear: table_beside | 133/1080 frames with phantoms | **0/1080 frames with phantoms** |
| per-frame clear: tilt+1x | 147/1080 frames with phantoms | **0/1080 frames with phantoms** |
| per-frame clear: tilt+1y | 120/1080 frames with phantoms | **0/1080 frames with phantoms** |
| per-frame clear: tilt-1x | 131/1080 frames with phantoms | **0/1080 frames with phantoms** |
| per-frame detect: box 12 cm @ 0.7 m | seen 75/81 in view, 58 phantom frames | **seen 81/81 in view** |
| per-frame detect: box 12 cm @ 0.9 m | seen 101/108 in view, 68 phantom frames | **seen 105/108 in view** |
| per-frame detect: box 12 cm @ 1.2 m | seen 136/143 in view, 79 phantom frames | **seen 138/143 in view** |
| per-frame detect: box 12 cm @ 1.5 m | seen 111/164 in view, 64 phantom frames | **seen 150/164 in view** |
| per-frame detect: box 20 cm @ 0.7 m | seen 79/85 in view, 62 phantom frames | **seen 81/85 in view** |
| per-frame detect: box 20 cm @ 0.9 m | seen 107/112 in view, 71 phantom frames | **seen 110/112 in view** |
| per-frame detect: box 20 cm @ 1.2 m | seen 146/150 in view, 79 phantom frames | **seen 146/150 in view** |
| per-frame detect: box 20 cm @ 1.5 m | seen 117/168 in view, 67 phantom frames | **seen 156/168 in view** |
| per-frame detect: box 3 cm @ 0.7 m | seen 15/80 in view, 35 phantom frames | **seen 0/80 in view** |
| per-frame detect: box 3 cm @ 0.9 m | seen 20/101 in view, 34 phantom frames | **seen 0/101 in view** |
| per-frame detect: box 3 cm @ 1.2 m | seen 28/135 in view, 36 phantom frames | **seen 0/135 in view** |
| per-frame detect: box 3 cm @ 1.5 m | seen 18/159 in view, 34 phantom frames | **seen 0/159 in view** |
| per-frame detect: box 5 cm @ 0.7 m | seen 66/80 in view, 54 phantom frames | **seen 75/80 in view** |
| per-frame detect: box 5 cm @ 0.9 m | seen 85/103 in view, 61 phantom frames | **seen 97/103 in view** |
| per-frame detect: box 5 cm @ 1.2 m | seen 106/138 in view, 63 phantom frames | **seen 126/138 in view** |
| per-frame detect: box 5 cm @ 1.5 m | seen 63/159 in view, 46 phantom frames | **seen 67/159 in view** |
| per-frame detect: box 8 cm @ 0.7 m | seen 73/81 in view, 56 phantom frames | **seen 80/81 in view** |
| per-frame detect: box 8 cm @ 0.9 m | seen 99/108 in view, 67 phantom frames | **seen 101/108 in view** |
| per-frame detect: box 8 cm @ 1.2 m | seen 131/139 in view, 75 phantom frames | **seen 134/139 in view** |
| per-frame detect: box 8 cm @ 1.5 m | seen 100/162 in view, 60 phantom frames | **seen 146/162 in view** |
| per-frame detect: feet 7 cm @ 0.7 m | seen 107/163 in view, 58 phantom frames | **seen 109/163 in view, 28 phantom frames** |
| per-frame detect: feet 7 cm @ 0.9 m | seen 143/175 in view, 80 phantom frames | **seen 145/175 in view, 43 phantom frames** |
| per-frame detect: feet 7 cm @ 1.2 m | seen 173/179 in view, 52 phantom frames | **seen 168/179 in view, 2 phantom frames** |
| per-frame detect: feet 7 cm @ 1.5 m | seen 111/180 in view, 52 phantom frames | **seen 121/180 in view** |
| per-frame detect: table_leg 72 cm @ 0.7 m | seen 39/90 in view, 62 phantom frames | **seen 69/90 in view, 9 phantom frames** |
| per-frame detect: table_leg 72 cm @ 0.9 m | seen 53/131 in view, 74 phantom frames | **seen 103/131 in view, 19 phantom frames** |
| per-frame detect: table_leg 72 cm @ 1.2 m | seen 80/166 in view, 98 phantom frames | **seen 148/166 in view, 29 phantom frames** |
| per-frame detect: table_leg 72 cm @ 1.5 m | seen 84/176 in view, 83 phantom frames | **seen 169/176 in view** |

Totals before -> after:
- clear-floor frames with phantoms 1413/10800 -> **58/10800**. All 58 are the glossy stress case; everything else is
  **0**.
- clear drives (72): phantom ticks 3390 -> **4**, stops 60 -> **1** (glossy, head fixed, worst- error).
- box drives >= 5 cm: 30/96 -> **96/96** within stopping distance, worst late reading 0.46 m -> 0.042 m; phantom
  ticks during them 3734 -> 0.

Gate: nothing worse beyond noise except **feet 7 cm @ 1.2 m per-frame, 0.966 -> 0.939** (5 of 179 frames). That is
the cost of the weak-fit rule: with the head up and < 150 floor inliers, only things clear of the error's floor
count. The feet belong to a person, whom the LiDARs see.

## The honest bars

| bar (user 12-17) | met? | why / the honest bar |
|---|---|---|
| 0 phantom points in the strip, real clear data | **4 ticks / 17 points in 23 m** (from 134 / 707) | The rest are a person's feet remembered after they moved. A shoe is a low obstacle while it's there; physics can't tell "moved" from "hidden" in the blind zone. Honest bar: **0 phantoms not caused by a moving person**, which is met. |
| 0 phantom points, sim clear cases | **0 on every case but the glossy floor** | Glossy at 8 % short and long reflections: 58 single frames carry a few points (never handed on: they're unconfirmed), and 1 of 12 glossy drives stopped once (worst- error, head fixed: 4 ticks). Honest bar: **0 phantoms on matte floors at any head pose and any +-5 deg / +-2 deg / +-3 cm error**; glossy is unproven until a real glossy floor is recorded. |
| >= 5 cm detected within stopping distance, 100 % | **96/96 (sim)**; real low things 701/741 ticks | Met in the sim at every head pose, error and posture. Real: the misses are people's feet, which the LiDARs hold. |
| 5 cm at 1.6 m | **no**: 67/159 frames at 1.5 m | A 5 cm box's top is *at* the band's 5 cm edge, and the noise at that range (~2.2 m from the camera) is 1.2 cm sd. Half its top reads under the band. Honest bar: **>= 5 cm reliably from ~1.2 m in** (91 %), 8 cm from 1.5 m (90 %). That is still long before the 0.2 m stopping distance at 0.3 m/s, and the memory carries it under the view. At 0.7 m/s (stop 0.68 m) a 5 cm box would want either a lower band edge or a slower approach. |
| 3 cm | not seen (0 %) | It is below the band (0.05 m), as designed. The old code "saw" 11-21 % of frames by chance, because of its tilt errors. |

## A short robot check (one session, ~10 min, base still unless said)

1. `nav_robot.py floor --secs 20` (D1) on a clear floor. Bars: 0 obstacle points; the near edge <= 0.60 m. Note
   `floor_calib` (expect |offset| <= 2 cm and slopes <= 0.02).
2. The same with nav-gaze moving the head: `ROPLAY_NAV_GAZE=1 nav_robot.py gaze-g1` on a clear floor, then with a
   10 cm box ~0.9 m out. Bars: 0 points on the clear floor at every hold; the box kept at the up / aside looks.
   This is the latency fix on the real joint feed: check the summary's floor fits are steady while the head moves.
3. `brake --speed 0.3` at a 5 cm box (the D2 row, lower box). Bar: stopped by our watch with >= 10 cm left.
4. One `follow --secs 60` in the empty room with a person walking off to the side. Bar: no hold / taper with nobody
   in the path. Record it with `watch_rec.py` so it joins the card.

Every new recording goes into the card. `scripts/floor_scorecard.py real` picks up any `data/robot/**/*_watchrec_*`.
