# Item memory and payload weighing (12-08)

The user's idea: "the first time it picks up an item (or fails), it weighs it, and that helps the retry or
the next time; or a database / lookup for item behaviour, size, weight". Built on branch `item-memory`
(from g2-runtime cb798e2), Mac only, nothing run on a robot.

## What it does

1. **Weighing on the real arm** (`roplay/motion/payload.py`). Held still, the arm's joint torques carry its
   own weight and the item's. The twin has the arm's inertias (vendor URDF), so the empty arm's gravity
   torque at any pose is MuJoCo inverse dynamics at zero speed (`ArmGravity.tau`); the item adds
   m * J_p(q)^T (0, 0, g) at its centre (`ArmGravity.per_kg`, checked against a real point mass added to the
   model: exact to 1e-6). m comes from a weighted least-squares fit over joints 1-4.
   - **Windows the plan already has.** Reference = the close's 0.4 s hold (fingers closed, the table carries
     the item). Loaded = the lift probe's 0.3 s hold 1.5 cm up. Same pose to 1-2 cm, so anything smooth in
     the pose cancels (the real arm's torque offsets, cable, model mass errors). No new motion. With the
     probe off (today's default), the weighing stays pending after the pick and the drop's start takes it
     (`grab.weigh_at_rest`, `RehearsedSkills._weigh_at_rest`): 8 quick readings (~80 ms) with the arm at rest
     at the top of the lift and the item in the hand, written to the pick's memory; a window that isn't still
     is `ok: false` and not used. Or `weigh_hold_s` (default 0) adds a hold at the top of the pick's own lift
     (the rehearsal holds too, so the real run still does what was rehearsed).
   - **Friction side.** What is left is the joints' static friction (twin: the fitted real-arm
     `ARM_FRICTION_FIT`, 0.2-0.7 N*m, the same size as a 100 g item's torque). A joint that came to rest
     moving one way keeps about alpha = 0.8 of its friction on that side. The weigher records where the
     line into the grasp started (stage "grasp") and the ref q, so each window's side is known; a joint
     the line hardly moved is taken as the reverse of the lift. Without this correction the 100 g cube read
     151 g; with it, see the table.
   - **Uncertainty.** Per joint: window noise / n + the friction band left ((1 - alpha) f, or the whole f
     when the side is unknown) (+ the bias model's residual when absolute); the fit's std is inflated by the
     reduced chi^2 and never below 10 g. A window that moved more than 4 mrad is not `ok`.
   - **Switch.** `weigh: on` (configs/motion_timing.yaml): the real robot weighs (read-only); the rehearsal
     twin does not (so every rehearsal, trajectory sample for sample, is unchanged: the 12-05 goldens pass).
     `twin` weighs in the twin too (bench, tests). Output: the robot log's `payload` entry, the pick
     receipt's `data.payload`, grips.jsonl, the item memory. RealG2 / SimRobot gained `joint_efforts()`.
   - **Width check.** The item's width along the grip from where the fingers stalled: planned width +
     (reading - the finger model's predicted stall reading) (`payload.width_check`, into `data.width_check`).
2. **Item memory** (`roplay/storage/item_memory.py`): `$ROPLAY_DATA/items/memory.jsonl`, one JSON line per
   observation (grasp outcome per grip family with conditions, weighing, width, sighting), the item's
   state a fold over its lines. jsonl over sqlite: one writer (the voice process) and readers in other
   processes and on two machines; an appended line needs no lock or migration and rsyncs Thor <-> Mac like
   grips.jsonl; the history is the data (the summary can be recomputed with a better rule); a few lines per
   pick fold in ms. Identity: a NAME word in common (the brain's phrase, the detector's label, the VLM's
   name) AND a look that agrees (shape family, sorted extents within 1.35x, mean colour within 0.25);
   nameless only for a very close look. No embedding model is in the eyes stack, so the signature is
   size + colour. Never a nameless new memory. Same-looking items under one name share a memory (what the
   robot learns about "the red can").
   - **Fail-safe.** Below 3 weighings that agree, the measured tier moves the mass but its spread is never
     narrower than the prior's and the rehearsal's heavy end (mean + std, `conservative_meas`) never lighter
     than the prior's. Never narrower than the standard error, the scatter, 10 g or 5 %. Last 10 weighings
     only. Weighings scattered > 30 % of their mean (a full and an empty can under one name) stay wide.
     A weighing with std > its mean is not used. Friction stays the prior's (no grip-force data yet; the
     fold takes friction bounds if they ever come).
   - `ObjectMemoryEntry` gained `item_id` and `frame`; `ItemMemory.object_memory_entry(id)` gives
     navigation the last sighting.
3. **Physics tiers** (`roplay/perception/eyes/physics.py`): measured (memory) > typical > catalogue > VLM >
   default, each answer with `source`, `note` and `provenance` per quantity (+ `memory_id`). The eyes
   (`objects.to_tabletop`) pass the robot's memory and the look's signature; ItemMeas carries `aka` (the
   names) and `memory_id` (both left out of the YAML when empty). No memory file, or an empty one, or
   `ROPLAY_ITEM_MEMORY=off`: every tier answers exactly as before.
4. **Typical tier** (`configs/library/objects/typical.yaml`, 21 entries, shipped offline, every entry with
   its source: ITTF / ITF / R&A / MLB / IFAB ball rules, IEC battery sizes, standard can and bottle volumes,
   USDA FoodData Central household weights). It answers before the catalogue only when at least as
   specific (a stated volume, "330 ml can"; a longer phrase, "golf ball" vs "ball"; or the catalogue's band
   is only an `estimate` and the size fits); otherwise the catalogue answers as before. No live web lookup
   (not on the robot, not on the Mac): the numbers were written from those references without a live
   check, so the kitchen-scale weighings are the ground truth. `ROPLAY_TYPICAL=0` turns it off.
5. **Retry and next time.** `RehearsedSkills._remember` writes each real grasp (and a carry slip, which
   turns that grasp's "held" into "slipped") under the look's names and signature. The next look matches
   the item: the rehearsal runs at the measured mass (heavy end of its band) and `rehearse()` multiplies
   the robot's grip prior with `learn.real_grips.ItemGripPrior` (this item's own outcomes per grip family,
   same family geometry, same small-data guard: one slip turns a family down to x0.6-0.8, never off).
   `ROPLAY_ITEM_MEMORY_WRITE=0` stops the writes.
6. **Console** (v3 Plan pane, also in next): each item card gets one line, `371±12 g · 3/4 held ·
   measured` (green when measured, blue when typical), the hover says where the mass came from and the
   grasps remembered. `/v3/look/<stamp>` returns `memory: {id: summary}` for the items the eyes matched.

## Twin accuracy (results/payload/payload_bench_1208.json)

`python -m roplay.sim.payload_bench`: full rehearsals of the 12-05 cube looks and the 12-01 can look with the
probe on, item mass set, friction 1.0 (so the heavy ones stay in the hand), the twin's joint friction on.

| mass | n | mean error | RMS error |
|---|---|---|---|
| 20 g | 2 | -0.2 g | 0.3 g |
| 50 g | 3 | -6 g | 8 g |
| 100 g | 3 | -7 g | 14 g |
| 200 g | 3 | -9 g | 18 g |
| 300 g | 1 | -28 g | 28 g |
| 400 g | 1 | -28 g | 28 g |
| 500 g | 1 | -32 g | 32 g |

All 14: RMS 17.5 g, max 32 g, 100 % within 2 std (mean reported std 34 g: conservative). Above 200 g only
the can stays in the hand (the cube's side grips slip at the probe, which is the probe doing its job).
The can reads ~6 % light at 300-500 g (likely the item turning a little in the grip, so its centre isn't
where the mirror believed it).

Noise (the same windows, Gaussian noise per effort reading, 40 draws each): RMS 17 g at 0.05 and 0.1 N*m,
24 g at 0.2 N*m, 51 g at 0.5 N*m; the reported std follows (34 -> 59 g). A 0.5 N*m offset on every joint
(an uncalibrated bias): the differential estimate is unchanged (17.5 g); weighing against the raw model
alone goes from 65 g to 121 g RMS, which is why the reference window is the default and the calibration
matters only for weighing without one.

At rest before the drop (probe off, `python -m roplay.sim.payload_bench --rest`,
results/payload/payload_bench_rest_1208.json; the loaded window ~10 cm above the reference instead of 1.5 cm):
the can 20-500 g reads +5, -1, -8, -17, -24, -30 g (20, 50, 100, 200, 300, 400 g), all within 1 std. The cube's
probe-off picks mostly slipped in this flow (no probe, no retry with another family), and its one 20 g case
read -87 g (z -1.7, `ok` but wide): the longer lift between the windows lets more model and friction error
in. So the probe's window stays the better one; the at-rest one is the free fallback.

Width check in the twin: 2.4-5.6 mm narrower than the true width (the soft-contact pads sink into the item);
the robot's own offset comes from the gauge-block calibration (`reading_offset_real_m`).

## Robot day (nothing here has run on the robot)

1. **Does the GDK's `effort` see the item at all, and how noisy is it?** Hold the empty arm still, then
   with a known weight: the calibration's per-pose std is the noise (the bench above says < 0.1 N*m keeps
   the twin's accuracy). If `effort` is a motor current with the gearbox's friction inside, the friction
   correction matters; if it's a joint torque sensor, alpha should come out ~0.
2. **Calibration run** (`roplay/runtime/g2/payload_calib.py`, on the Thor, gripper empty, workspace clear,
   typed "CALIB EMPTY", the usual Servo: NEAR cap <= 0.3 rad/s, motion gate, dead-man, one mover; joints 1-4
   only, within 0.15 rad of the start pose, 13 poses x 2 directions x 1.5 s holds, ~2-3 min). Then
   `python -m roplay.motion.payload fit <calib.json>` -> `$ROPLAY_DATA/payload/arm_bias.json`: per joint the
   torque-constant error k, the offset b, the friction f (half the up/down hysteresis) and the residual.
   Set FRICTION_ALPHA from the fit if it differs.
3. **Validation with weighed items**: weigh the demo items on a kitchen scale, write `weighed.yaml`
   ({item as said: grams}), run the demo picks with `lift_probe: on` (or `weigh_hold_s: 0.3` if the probe
   stays off), then `python -m roplay.motion.payload report weighed.yaml` -> per weighing error, RMS, share
   within 2 std. Pass line suggestion: RMS <= 30 g and >= 90 % within 2 std on 3 items x 3 picks.
4. **Memory in the loop**: after the first pick of an item, the next look's card should read `measured`
   and the rehearsal log should show the measured mass (heavy end); after a slip, that family x0.6-0.8.

## Files

- `roplay/motion/payload.py` (model, windows, estimate, Weigher, bias fit, `fit` / `report` CLI)
- `roplay/storage/item_memory.py` (memory, identity, fold, fail-safe physics, grip outcomes)
- `roplay/perception/eyes/physics.py` (measured + typical tiers), `configs/library/objects/typical.yaml`
- `roplay/learn/real_grips.py` (`ItemGripPrior`), `roplay/sim/rehearse.py` (`_item_prior`)
- `roplay/motion/grab.py` (the windows), `roplay/sim/skills.py` (`data.payload`, `data.width_check`, grip log)
- `roplay/runtime/g2/rehearsed.py` (`_remember`), `roplay/runtime/g2/real_g2.py` / `roplay/sim/robot.py`
  (`joint_efforts`), `roplay/runtime/g2/payload_calib.py` (robot day)
- `roplay/sim/payload_bench.py` (the twin numbers above)
- console: `console_app/src/v3/{items.ts,PlanPane.tsx,types.ts,v3.css}`, `roplay/runtime/g2/console/v3.py`
- tests: `tests/test_payload.py`, `tests/test_item_memory.py`, `tests/test_console_v3.py`, `console_app/src/v3/logic.test.ts`
