# nav sim round 12-22, sim2-realism: honest sensors, people, contact truth, follow_to_table

Branch `sim2-realism` (from g2-runtime cff5004f; g2-runtime merged in twice: sim2-world d15fdaf6, sim2-person 89cdb4a6).
Bench only, except one default-off perception flag. Spark, 3 cores (taskset 17-19), 8 proc + 8 ProcTHOR rooms per run.
Rows: `results/nav_simbench/sim2-realism/`.

## What changed (files, flags)

- `sim_sensors.py` (new). **Head depth**: the robot's MEASURED model (floor_card's z^2.3 noise, correlation, 10 % holes,
  outliers, flying pixels, bowl, 5 m range) is now one function, `depth_noise`; floor_card re-exports its old names and
  is bit-identical (pinned by hash). The bench uses it for the floor watch, landmark looks and eyes renders (the r^2
  guess stays only for HouseSim users outside the bench). **LiDAR** (`LidarModel`): incidence-dependent sigma, grazing
  loss, mixed edge points, random dropout (GUESS values, marked), and **self-occlusion** by the G2 body (3 cm voxels of
  the official model by FK in the hips carry, `configs/robots/agibot_g2_omnipicker_body_vox.npz`,
  `scripts/nav_body_boxes.py`). Materials: sim2-world's hook (`HouseSim.apply_material(hits)` dict) runs first; one
  interface. Its depth effects also apply to the eyes renders.
- `simbench_people.py` (new): articulated walkers (twin person capsules, gait phase from distance, 4 builds 1.55-1.90 m,
  30 % coat, 25 % bag) in LiDAR and depth; truth parts are boxes round each capsule. `RobotEyesFeed` (person_eyes
  `robot`): the robot's detect (people_seen + lidar_people) on rendered frames. `EmuFeed` (person_eyes `emu` or
  `ROPLAY_FOLLOW_DETECTOR=1`): sim2-person's detector + re-id emulation over every person in the scene.
- `simbench_walker.py` (Walker moved, re-exported): `behave` stop / turn / hesitate / mixed; walkers keep clear with
  their real body width (`extra_r`).
- `simbench_contact.py` (new): whole-body contacts (torso, head, arms, hands vs every solid in 3-D); Segment
  `body_contacts`, `body_parts` ("part~solid"), `min_body_clear`.
- `simbench_tasks_pp.py` (new): ping pong room (ITTF table, legs set in 0.30-0.40 m, net, 2nd table / chairs /
  divider / spectator, 0.80-0.95 m door; `pproom_wide` 1.4-1.8 m) and `follow_to_table`.
- Knobs: `sensors` (ROPLAY_BENCH_SENSORS=old), `people` (ROPLAY_BENCH_PEOPLE=boxes), `person_eyes`, `lidar_scale`,
  `posture`. nav_simbench.py: small hooks only (source/task registry, row extras, summary keys).
- Robot-path code: `table_eyes.pingpong_table` end-on fix behind **ROPLAY_PP_END_FIX=1 (off)**.

## Baseline: the CURRENT nav code on the honest bench (Spark, one run each; n small, thread-timed: +-1 row is noise)

| run | goto ok | goto contacts / box run-overs | follow ok | follow `following_open` | follow min gap | giveway ok |
|---|---|---|---|---|---|---|
| A old bench (r^2 depth, range-only LiDAR, boxes) | 15/48 | 0 / 0 | 6/11 | 0.87 | 0.25 | 5/5 |
| B1 measured sensors, boxes | 14/48 | **9 / 6** | 6/11 | 0.81 | 0.24 | 5/5 |
| B measured sensors + walkers | 14/48 | **3 / 1** | 4/11 | 0.87 | **0.165** | 3/4 |
| D B + robot eyes (people_seen on renders) | - | - | 4/11 | **0.67** | 0.16 | 3/4 |
| E robot eyes, boxes | - | - | 4/11 | 0.81 | 0.25 | 5/5 |
| F0 B rerun (detector off) | - | - | 5/11 | 0.86 | 0.16 | 3/4 |
| F detector emulated (ROPLAY_FOLLOW_DETECTOR=1) | - | - | 5/11 | **0.96** | 0.16 | 2/4 |

Body (non-base) contacts: **0 in every run** (the hips carry stays within ~0.37 m a side). Doorway unchanged (2/5 default,
4/5 tight).

**Failure buckets**
1. *Low boxes, turn in place* (B1, B): 6 run-overs + contacts at w = +-1 rad/s, v = 0, a corner over a 6-30 cm box
   (procthor 4, 5; proc 7). With holes / dropout / self-occlusion the box is not in the evidence when the turn starts.
2. *Person gap*: walkers' arms / bags / coats are ~0.07-0.22 m wider than the box person; follow and give-way keep
   their distance to the body's centre, so the footprint-to-body gap fell 0.25 -> 0.16 m (follow/give-way fail the
   0.20 / 0.15 m bars). Not a contact; a stand-off question for follow (proposal 3).
3. *Depth-clump person rule* (D vs B): the walker was found in 61 % of in-view frames (boxes 68 %), and 28 % of the
   rule's "people" were walls / door jambs (false_xy at wall faces and door edges with measured depth noise); following
   while the person is in the open 0.87 -> 0.67. The emulated detector + re-id restores it (0.96).
4. Emulator bug found and fixed (small): person_det_emul crashed on the first false person on clutter (negative seed).

## follow_to_table (20 rooms: 10 door 0.80-0.95 m, 10 opening 1.4-1.8 m): success 0/20

| stage | pproom (door) | pproom_wide | with ROPLAY_PP_END_FIX=1 |
|---|---|---|---|
| follow brings it to the table | **0/10** (stops 0.8 m before every door) | 6/10 | same |
| table seen within 10 cm | 7/10 | 2/10 (6 of 6 after a real follow were 0.6-1.2 m off) | 8/10 / 3/10 |
| stage 2 graded ok (pos <= 10 cm, yaw <= 5 deg, no contact, never under the top) | 3/10 | 0/10 | 4/10 / 1/10 |

- Where stage 2 arrived, it arrived **0.2-4.5 cm / 1 deg** off setup_stand, min clearance to the top's footprint
  0.11-0.58 m: the base never went under the top. **The known risk is real (the 0.76 m top is above the 0.05-0.60 m
  LiDAR band; a test pins it) but it did not bite**: the dock fitted the eyes' table, not the legs (0 of 7 arrivals).
- Stage-2 failures: the vendor's own check refused (5+4: the robot starts beside the standing person, whom normal_navi
  doesn't plan round) and our watch held on a wrong goal (the table misread).
- **Table misread** (robot-path bug, flag): from an end the eyes called the end a long side (90 deg, 0.6 m off);
  `ROPLAY_PP_END_FIX=1` fixes end-on views (1 cm). From BESIDE the table looking along it -- where a follow leaves the
  robot -- every look is still 0.6-1.6 m off (pingpong_table reads the long edge as the near edge); proposal 2.

## Proposals (not built)
1. Follow through a 0.8-0.95 m door: the follow stalls at the jambs (smart-mode envelope); let follow use the doorway
   squeeze (`ROPLAY_NAV_TIGHT`) when the person's trail passes a door.
2. After "stop": turn the base square to the table before looking (or reject a table whose near edge runs along the
   view); only then choose the end.
3. Follow stand-off from the person's outline (LiDAR clump width), not the centre.
4. Turn-in-place over low boxes: require floor evidence for the swept corners (seen_sweep) on every turn, not only
   gaze-on drives.

## Guesses (marked in code)
LiDAR dropout 2 %, incidence exponent, grazing loss, mixed-point rate; HOUSING_R / SELF_RETURN fitted to the 11-30
raw sweep (the FK hips carry puts the left gripper on the front-left Mid-360 -- check on the robot); body sizes,
coat/bag rates; walker behaviours; table leg inset; PERSON_SIGMA.

## Tests
`tests/test_nav_sim2_realism.py` (12: floor_card pinned, depth model, material hook order, LiDAR effects,
self-occlusion, walkers, whole-body contact, pp room / setup_stand, top above the band, flag default off, EmuFeed);
`scripts/quick_test.sh` on the changed files passed; lint ok; import edges ok.

