# Gestures that move like the maker's: the vendor envelope (12-12)

Branch `gesture-vendor-match`. Nothing here moved the robot. The Thor was read only (scp of AgiBot's files to
`~/roplay_data/gestures/vendor_src/` on the Mac, never into the repo). Read with `docs/research/speed_one_path_1212.md`
(the speed-limit inventory) and `docs/research/vendor_assets_thor_1212.md` (the survey of the maker's files).

## 1. What the maker's motions ask of the robot

### Sources

| set | where (Thor) | what |
|---|---|---|
| factory gestures | `~/app/conf/task_manager/guangtie/*` | 57 trajectory files, `G2_t2_crsB`, dt 0.01 s, played by MotionControl `replay` at speed_scale 1.0 (`guangtie_interact.json`) |
| dances | `~/app/gdk/aim_master/resources_data/*/*` | 8 dances, 13 files, `G2_t2_crs`, 100 Hz, 136-194 s |
| planning limits | `~/app/bin/motion-control/configuration/robot/G2_t2v2_crs/model/{left,right}_arm.yaml, waist.yaml, head_{yaw,roll,pitch}.yaml` | per joint position, velocity, acceleration, control_delay |
| firmware | `~/app/conf/hal/genie_arm_config/J1.xml .. J7.xml` | `link_velocity_limit` 7.33 rad/s |

### File format (verified on every file; `configs/gestures/vendor_gestures.yaml`)

Line 1 `<robot type> <dt>`. Each row: a token, then positions. The token names the column blocks, in this order:
body 5 (`idx01..05`), head 3 (`idx11..13`), left arm 7, left hand 10, right arm 7, right hand 10.

| token | columns | blocks | files |
|---|---|---|---|
| 959 | 42 | all | 49 |
| 575 | 22 | body, head, arms | idle_v2-v5, throughExit v3/v4 |
| 899 | 23 | head, hands | nod |
| 515 | 3 | head | idle_v1, idle_doze_v1 |

Read as a bit mask the tokens are consistent (head = bits 0, 1, 9; body + arms = bits 2-5; hands = bits 7, 8), but the
bit meanings are not documented, so the table above is what is used. Checks against our profile: every body, head and
arm column sits inside our reported ranges and the guard's safe ranges (one row of one file, gt_14_throughExit_left_v3
at 5.01 s, has the left elbow at -0.0986, past our -0.1 rule); the arms mirror each other; nod moves only the head's
third column (pitch, up to 0.213), idle_v1 the yaw (-0.47..0.42). The hand blocks are zeros in 51 files and a fixed
pose plus 0/1 flags in thinking / handShake / fistAndRaise: the vendor's dexterous-hand slots, dropped (we have
OmniPickers). The dances use the same blocks, but a row carries only some of them and the token changes from row to
row (927, 911, 543, 527, 0, ...), with 1- or 10-column hand blocks.

### Method (`roplay/factory/gesture/vendor.py envelope`)

Positions smoothed by a centred 5-row moving average (50 ms; a raw second difference at 100 Hz of positions written to
0.1 mrad is ~10 rad/s^2 of noise), speed and acceleration by central differences, the first and last 5 rows dropped.
Per file and joint the robust peak is the 99th percentile of |v| and |a| over the file's ticks (it drops ~4 ticks of a
4 s file: a one-tick spike is not what the robot follows). Per joint and per part: the largest robust peak over every
file. Dances (`scripts/analysis/vendor_dance_peaks.py`): the same, over the rows of a full layout only, in contiguous
runs.

### Result

Per part (99th-percentile peaks; "p95 files" = the 95th percentile of the per-file peaks, the typical top gesture):

| part | maker's planning limit (model files) | factory gestures: v / a | p95 files v / a | dances v / a |
|---|---|---|---|---|
| arm | 3.6-4.7 rad/s, 17.44 rad/s^2 (j4 20) | 4.81 / 25.1 | 3.58 / 21.8 | 4.16 / 25.3 |
| torso (waist) | 1.21 rad/s, 2.0 rad/s^2, delay 0.15 s | 0.53 / 1.23 | 0.41 / 0.87 | 1.10 / 2.43 |
| head | 2.5 rad/s, 40 rad/s^2 | 0.85 / 7.66 | 0.65 / 3.52 | 1.27 / 12.2 |

Per joint (factory gestures, robust peak and p95 over files; the file of the top one):

| joint | v rad/s | p95 files | a rad/s^2 | p95 files | top in |
|---|---|---|---|---|---|
| idx01_body_joint1 | 0.29 | 0.28 | 0.6 | 0.6 | gt_35_backpack_child_left_v1 |
| idx02_body_joint2 | 0.53 | 0.53 | 1.2 | 1.0 | gt_39_throughExit_child_right_v3 |
| idx03_body_joint3 | 0.43 | 0.32 | 0.8 | 0.7 | gt_39_throughExit_child_right_v2 |
| idx04_body_joint4 | 0.24 | 0.21 | 1.2 | 0.6 | gt_39_throughExit_child_right_v2 |
| idx05_body_joint5 | 0.50 | 0.43 | 1.1 | 0.9 | idle_v2 |
| idx11_head_joint1 | 0.85 | 0.66 | 3.9 | 3.4 | idle_v1 |
| idx12_head_joint2 | 0.40 | 0.30 | 3.4 | 1.9 | idle_v5 |
| idx13_head_joint3 | 0.76 | 0.68 | 7.7 | 6.0 | idle_doze_v1 |
| idx21_arm_l_joint1 | 3.03 | 2.52 | 21.5 | 12.1 | gt_39_throughExit_child_right_v2 |
| idx22_arm_l_joint2 | 1.17 | 0.73 | 5.6 | 3.8 | gt_14_throughExit_right_v3 |
| idx23_arm_l_joint3 | 2.98 | 2.55 | 21.8 | 20.8 | gt_39_throughExit_child_left_v2 |
| idx24_arm_l_joint4 | 3.62 | 3.58 | 24.8 | 24.5 | gt_33_noBackpack_child_right_v1 |
| idx25_arm_l_joint5 | 4.81 | 4.73 | 22.2 | 21.9 | gt_33_noBackpack_child_left_v1 |
| idx26_arm_l_joint6 | 3.23 | 2.51 | 22.6 | 21.8 | gt_14_throughExit_left_v3 |
| idx27_arm_l_joint7 | 3.75 | 3.02 | 22.3 | 21.8 | gt_25_wheelchair_left_v1 |
| idx61_arm_r_joint1 | 3.58 | 2.51 | 21.1 | 13.2 | handRaise |
| idx62_arm_r_joint2 | 1.51 | 0.98 | 6.7 | 4.7 | gt_14_throughExit_left_v3 |
| idx63_arm_r_joint3 | 3.51 | 2.74 | 21.6 | 21.5 | gt_14_throughExit_right_v3 |
| idx64_arm_r_joint4 | 3.66 | 3.62 | 25.1 | 23.9 | gt_33_noBackpack_child_right_v1 |
| idx65_arm_r_joint5 | 4.72 | 4.40 | 22.2 | 22.0 | gt_39_throughExit_child_left_v3 |
| idx66_arm_r_joint6 | 2.33 | 1.93 | 22.2 | 20.8 | gt_19_drink_left_v1 |
| idx67_arm_r_joint7 | 3.09 | 2.50 | 21.6 | 21.3 | gt_19_drink_left_v1 |

Read: the gestures run each arm joint at its planning velocity (j4 3.6, j5 4.7) and the arms and waist at about 1.2x
the planning acceleration, which is the maker's servo bound (mc_hal_app: 1.2 x model; arm 20.9, j4 24, waist 2.4).
The 12-12 hand-measured numbers (arms 2-4.8 rad/s, 20-25 rad/s^2, waist 0.37, head 0.7 / 7.5) stand; the waist reaches
0.53 in the throughExit gestures and 1.10 in the dances.

**The envelope in the profile** (`gesture_envelope`): per joint the planning limits from the model files (the
coordinator's instruction: the maker's own limits, preferred to the gesture peaks); the gesture and dance peaks per
part next to them (`used`), each with its source.

## 2. Hand and link-point speeds vs the operator link limit

`python -m roplay.factory.gesture.vendor hands`: every file at its own timing on the twin's kinematics, the top
link-point speed (what RealG2's link check measures) and each hand's tcp speed (99th percentile, same smoothing).

- 47 of 54 moving files go over 1.0 m/s. Median top hand speed 2.25 m/s, largest 3.38 m/s
  (gt_14_throughExit_right_v3, gt_16_throughExit_left_v2 3.38).
- waveOneHand 2.76 m/s, waveTwoHand 2.43, bow_v1 2.48, bow_v2 1.53, handRaise 2.44, thinking 2.33, fistAndRaise 2.36,
  handShake 0.93, the talking loops 1.4-1.9, nod / idle 0.03-0.04 (head only).

Today's operator link limit is 1.0 m/s (`operator_link_speed_m_s`, user 12-08). It binds wave_one_hand, bow_v1,
bow_v2 and thinking in the import below. To play the maker's gestures at their own pace the link limit would have to
be about 2.8 m/s (the waves, bows, handRaise) and 3.4 m/s for all of them: a decision for the user, not taken here.

## 3. The twin's torso and head

Before: `TORSO_KV` 600 as a passive joint damper against the URDF effort 50 N*m capped the twin torso at
50 / 600 = 0.083 rad/s (manifests recorded `track_limit_rad_s` 0.075), the head at 50 / 80 = 0.63 rad/s. No HAL config
holds waist gains (the `juxie_waist_config*.yaml` files carry CAN ids, offsets, reductions only); the maker's model
file gives kp/kd 15000 / 300 and control_delay 0.15 s, in its own units.

Fix (`roplay/sim/g2_model.py DamperFeedforward`, fed by `SimRobot` every physics step): the servo's velocity
feedforward. For every commanded robot joint whose damping is a passive joint damper (the torso's 600, the head's 80)
the twin applies the damper's force at the joint's COMMANDED velocity (`qfrc_applied`), so the damper acts on the
error's velocity, d (qdot_cmd - qdot), as a servo's D term does. Holding still it is exactly the old passive damper;
moving, it no longer brakes the joint. The compiled model is unchanged (`build_spec` untouched).

Two first tries are worth recording, because they failed the demo-1 twin tests: moving the torso's and head's D term
into the position actuator (as the arm's since the ping-pong fix) put it under the torso's 50 N*m motor limit, and
the torso then sagged 25 mrad through a base move (idx01 carries ~59 kg m^2; the passive damper had no limit); with
MuJoCo's implicit integrator for it, the torso still drifted past the stance tests' hold tolerance. 15-19 demo-1 twin
tests failed with these (soda cup creep, a station bump, the S9 gap, the burger demo, the 12-05 rehearsal goldens).
The feedforward keeps the damper where it was.

Demo-1 twin tests run with the final twin (test_a1, sim_robot, sim_skills, stance, reach, home_line, home, payload,
lift_probe, grab_gates, twin, twin_cap, realistic_twin, sim_calib, rehearsal_gate, rehearsal_speed, twin_vs_robot,
motion_timing): 183 passed, 5 failed, and those 5 fail the same on g2-runtime without this branch (stance: far item
lean, two looks of the left cube, real grip outcomes; payload can_live16 0.35 kg, 46.6 g off for a 40 g bar;
sim_skills burger-then-soda burnout).

Evidence:
- The 12-12 probes (`scripts/analysis/body_probe_fit.py`, records copied from `/data/roplay/{waist,head}_servo_probe/`)
  are a pure dead time: waist joints 3 / 4 / 5: 0.13 / 0.12 / 0.155 s (RMS left 0.27-0.64 mrad, against 3.0-3.7 with
  no delay); head joint 1: 0.105 s. The waist's matches the maker's `control_delay` 0.15 s. Kept as
  `BODY_RESPONSE_MEASURED` (opt-in hardware twins: `SimRobot.use_measured_body_response`), not in the rehearsal twin
  (its arms have no dead time either).
- `scripts/analysis/twin_body_follow.py` plays all 57 vendor files on the twin (position commands per servo period,
  no caps), fed and not fed. Torso: within 1-5 mrad at up to 0.53 rad/s (before: 2-556 mrad, stuck at 0.10-0.15
  rad/s). Head: within 0-5 mrad at up to 0.91 rad/s (before: up to 96 mrad, stuck at 0.63). Output:
  `~/roplay_data/gestures/vendor_envelope/twin_body_follow_1212.txt`.
- Holding through a base move (the `demo_booth` counter -> drinks drive): torso 0.0 mrad off its command, as before.
- Not modelled yet: the URDF's torso effort (50 N*m, also the maker's model file's `torque`) with idx01's inertia
  allows about 1.5 rad/s^2 there in the demo stance, under the envelope's 2.0; the maker's gestures ask 0.6 there.

`speeds.track_limits` now finds no ceiling for a fed damper; the twin's source hash changes (code), so the model is
rebuilt (the same XML) and copied with its stamp. The head's command limits change the reach maps' fingerprint (the
head joints' safe ranges), so both maps and the carry pose are rebuilt and copied too.

## 4. The evidence-gated ceiling and the robot-day stop tests

`roplay.embodiment.profile.evidence_ceiling(profile)`: the fastest cap among `speed_caps.measured_stops` whose stop
took at most `stop_pass_s` (0.4 s, the stop test's own bar), never above the envelope's fastest joint (4.7) nor the arm
firmware (7.33); no passing stop recorded: the NEAR cap. Today 2.0. `speed_ceiling` = min(HARD_CEILING_RAD_S, it).
`HARD_CEILING_RAD_S` (Mac) and `g2math.HARD_CEILING` (Thor) stay code constants, and
`tests/test_vendor_envelope.py` pins both equal to the profile's evidence ceiling: recording a faster passing stop test
fails the tests until the two lines are raised to it in the same change, and nothing raises them without one.

The stop test's ramp may now go above the hard ceiling, which is what it is for: `Servo.RAMP_MAX_VEL` =
`g2math.RAMP_CEILING` = 4.7 (the maker's fastest rated arm joint, under the firmware's 7.33), each swung joint at most
its own rating (`ramp_joint_cap`: j1-2 3.9, j3-4 3.6, j5-7 4.7), and the swing's acceleration inside the joint's
rated one (`VENDOR_ARM_ACC`, 17.44 / j4 20): without `--amp` the swing is the smallest that does, `amp = (5/6 cap)^2 /
acc` (at least 0.10); a given `--amp` larger than 0.15 only as far as that needs; the whole swing must fit the joints'
safe range (refused before moving otherwise). Still: `--ramp`, the typed phrase at a terminal, the console's dead-man
on every tick, only `stop_test.py` from its own folder.

Robot-day steps (after the agents finish, in the joint robot day; operator at the hardware e-stop, nobody else in the
room, console driving):
1. Deploy: Thor pull of this branch's `roplay/runtime/g2/{g2math,g2common,stop_test}.py` (or the merged branch),
   console up, `motion_gate` open.
2. Arm in a pose where the swing fits: right arm elbow bent (j4 near -1.2), j1 mid-range. The script refuses a swing
   that leaves the safe range.
3. Repeat 2.0 with tracking (both 12-08 runs at 2.0 aborted on tracking):
   `python3 stop_test.py --ramp --cap 2.0 --joints 1,4 --track --lookahead` and type `RAMP 2.00 EMPTY`
   (swing +-0.159 rad, 17.4 rad/s^2).
4. Step up, one run each, stop at the first FAIL or tracking abort:
   `--cap 2.5 --joints 1,4` (+-0.249 rad), `--cap 3.0 --joints 1,4` (+-0.358), `--cap 3.5 --joints 1,4` (+-0.488),
   then wrist only: `--cap 4.0 --joints 5` (+-0.637), `--cap 4.7 --joints 5` (+-0.88; hand travels far: clear 1 m).
   Each with `--track --lookahead`, each phrase `RAMP <cap> EMPTY`.
5. After each PASS: `python scripts/speed_ramp_check.py` on the JSON, enter the worst `[cap, stop m, stop s]` in the
   profile's `speed_caps.measured_stops`.
6. To lift the ceiling: raise `HARD_CEILING_RAD_S` and `g2math.HARD_CEILING` to the new evidence ceiling in the same
   commit (tests/test_vendor_envelope.py and test_dynamic_speed.py fail until both match), deploy g2math to the Thor.
   This does not raise the operator mode's joint cap (transit 1.5): that is its own decision (section 6).

## 5. The maker's gestures as library entries

`python scripts/factory/gesture.py vendor-import` (source kind `vendor_joints`, roplay/factory/gesture/stages.py): the
file read onto our joints and checked against the guard's ranges (evidence), nothing retargeted (the teacher passes it
on as it is, and the gate's fidelity reference is the trajectory itself on the robot's body), timed under the
`envelope` class at its own recorded timing (tempo 1: no moment faster than the file, slower only where a cap needs
it; the manifest's `time_scale` and `speed.slower_than_source` say by how much), the same gate and twin rehearsal as
ours, real_ok false. Jobs `~/roplay_data/gestures/jobs_vendor_agibot/`, manifests
`~/roplay_data/gestures/registry_vendor/` (the 12-09 URDF-class files there moved to `archive_urdf_class_1209/`), with
`params.origin` (file, Thor path, sha256, robot type, dt, rows, token, dropped blocks, licence "AgiBot G2 factory
content on our robot; internal use, not for redistribution").

| file | skill | recorded | under the envelope today | binds | what-if: joint 2.0, link 3.5 m/s | joint 4.7, link 3.5 |
|---|---|---|---|---|---|---|
| waveOneHand | vendor_wave_one_hand | 3.84 s | 6.30 s (x1.63) | link | 4.85 s | 4.20 s |
| waveTwoHand | vendor_wave_two_hand | 5.46 s | 7.65 s (x1.39) | acc | 6.55 s | 6.10 s |
| bow_v1 | vendor_bow_v1 | 5.79 s | 8.65 s (x1.49) | link | 7.10 s | 6.25 s |
| bow_v2 | vendor_bow_v2 | 5.17 s | 5.85 s (x1.13) | link | 5.40 s | 5.20 s |
| nod | vendor_nod | 4.80 s | 4.80 s (x1.00) | none | 4.80 s | 4.80 s |
| thinking | vendor_thinking | 6.58 s | 8.25 s (x1.25) | link | 6.75 s | 6.60 s |
| handRaise | vendor_hand_raise | 3.42 s | 6.50 s (x1.89) | speed | 5.25 s | 4.00 s |
| handShake | vendor_hand_shake | 9.04 s | 9.05 s (x1.00) | none | 9.05 s | 9.05 s |
| fistAndRaise | vendor_fist_and_raise | 5.49 s | 7.45 s (x1.35) | speed | 6.50 s | 5.75 s |
| idle_v1 | vendor_idle_v1 | 11.43 s | 11.45 s (x1.00) | none | 11.45 s | 11.45 s |

All 10 pass the gate (generation 6/6 from every start, fidelity 0.97-1.00, no contact anywhere). The arm gestures
start and end with the arms hanging straight down at the sides (the maker's standing rest): in the table / tight /
blocked scenes their way in would put the hands through the table, so the skill refuses before moving there (a correct
answer in the gate's adaptation part); they play in open space. nod and idle_v1 fit everywhere. The what-if columns
(twin timing only) show the operator link limit is what holds most of them; at the maker's full ratings the residual
over the recording is the acceleration (its model files say 17.44 rad/s^2; its own gestures use ~1.2x that).
Not imported: the 8 dances (rows carry per-row token masks whose meaning is not documented) and the gt_* service
gestures (cheap to add: name them in the config's `import`).

## 6. Our gestures under the envelope (operator mode)

`registry_modular_core` jobs copied to `~/roplay_data/gestures/jobs_modular_core_envelope/` with student speed
`envelope` (evidence and teacher reused; look_around_head's teacher re-run: its yaw no longer fits the head's command
limit), registered to `~/roplay_data/gestures/registry_modular_core_envelope/`, all 8 pass the gate (and all 10 imports, re-gated
on the final twin). Played main phase ("before": the bench's re-time of the stored manifests at the transit class, the
class operator mode used, never a moment faster than the person -- a fix in `run.retimed`, which could ask for a time
scale under 1):

| gesture | NEAR | operator before (transit class, stored twin ceilings) | operator now (envelope) | binds now | closest maker's gesture |
|---|---|---|---|---|---|
| bow | 30.65 s | 28.89 s | 6.15 s | link | bow_v1 8.4 s |
| nod | 9.55 s | 4.73 s | 2.75 s | speed | nod 4.8 s |
| shake_head | 8.25 s | 3.24 s | 1.25 s | acc | (none; nod) |
| thinking | 12.70 s | 12.25 s | 4.85 s | speed | thinking 8.0 s |
| wave (amp 0.5) | 13.95 s | 6.84 s | 2.60 s | link | waveOneHand 6.1 s |
| look_around_head | 74.35 s | 46.10 s | 23.30 s | speed | idle_v1 11.45 s |
| gangnam (amp 0.75) | 97.35 s | 47.30 s | 22.75 s | speed | (waveTwoHand) |
| gangnam_full (amp 0.65) | 111.15 s | 95.83 s | 23.70 s | acc | (waveTwoHand) |

Renders, ours left and the maker's right, same twin, same class: `~/roplay_data/gestures/renders_vendor_match/*_vs_*.mp4`.
Our bow is a much deeper bow than the maker's (a person's full bow, retargeted); the twin now follows it at speed.

**Gangnam, honestly.** The person's clip is one 8 s stroke (no repeating cycle found). Its cycles' pace as a share of
the person's (twin timing, the same retarget):

| caps | full size | 0.75 size |
|---|---|---|
| envelope today (1.5 rad/s, arm 17.44 rad/s^2, link 1.0) | 0.27 | 0.35 |
| 2.0 rad/s, 22 rad/s^2, link 1.0 | 0.34 | 0.44 |
| 2.0 rad/s, 22 rad/s^2, no link limit | 0.35 | 0.46 |
| 3.6 rad/s, 22 rad/s^2, no link limit | 0.47 | 0.56 |
| 4.7 rad/s, 22 rad/s^2, no link limit | 0.49 | 0.56 |

At the evidence ceiling and the maker's acceleration it reaches about a third of the dancer's tempo at full size and
under half at 0.75; even at the maker's full joint ratings with no link limit, about half. Acceleration is what holds
it there: a dancer's arms change direction faster than 22 rad/s^2 allows at this size. Source tempo needs a much
smaller amplitude or a faster arm than the G2's own planner allows.

## 7. Decisions for the user

1. **Operator link limit for gestures.** Today 1.0 m/s holds the maker's waves, bows and thinking. Their hands reach
   2.3-2.8 m/s (all files: median 2.25, max 3.38). Playing them at their own pace needs ~2.8 m/s (3.4 for all), only
   with the operator alone at the e-stop; or keep 1.0 and accept x1.1-1.9 slower.
2. **Operator joint cap for gestures.** The envelope class is capped by the operator mode's joint cap (transit 1.5,
   unchanged). The evidence ceiling is 2.0 (both 12-08 runs at 2.0 aborted on tracking, so a 2.0 gesture play wants
   the step-3 re-run first). Lifting the gesture cap to 2.0 buys little while the link limit stays at 1.0.
3. **Above 2.0**: only after the robot-day stop tests (section 4) record passing stops there.

## 8. Follow-ups found

- The maker's waist coupled bounds (`MC/general_coupled_bound/default.yaml`: rows such as 0.022 q2 + 0.449 q3 - 0.893 q4
  < 0.47 on idx02-04, and idx01-03) and its centre-of-mass box (`MC/mass_center_limits/default.yaml`, +-0.14 x
  +-0.11 m): a profile rule needs `roplay/robot/safety.position_violations` to check it (off-limits here). Not added.
- The talk session's registry (`registry_modular_core`, NEAR) still has look_around_head with yaw targets past the
  head's command limit (1.2217): with this branch the skill refuses it before moving; re-run its teacher at NEAR.
- The bench's speed slider (`speeds.caps_at`, decision 1/2 of speed_one_path_1212.md) is unchanged: pick the class
  `envelope` for operator-mode timing; the voice session uses it already (`class_for_mode`).
- The twin torso's effort (URDF 50 N*m) caps idx01 at about 1.5 rad/s^2 in the demo stance.
