# The real arm's lag and acceleration, fitted from the runs we already have (12-06)

Offline only. No robot was touched. Script: `scripts/analysis/arm_lag_fit.py` (numbers: `docs/research/arm_lag_fit.json`;
`--twin` adds the twin fit). Nothing in `configs/motion_timing.yaml`, the profile's `control:` or `speed_caps:`, the
gates, the tube or the cap was changed.

## What data exists (all of it)

| source | what | joints | command logged? | speed / amplitude |
|---|---|---|---|---|
| `arm_resp_1128_{left,right}.npz` (data/robot/g2_2026-11-28) | hold, +-0.04 rad sine at 4 s and 2 s, 0.03 rad step out and back; 50 Hz q / qd / effort | all 14 arm joints, one at a time | yes (100 Hz command, logged at 50 Hz) | <= 0.30-0.35 rad/s, +-0.04 rad |
| `arm_{stop,stop_cmd,lid,end,resp_gate,resp_gate2}_1130.npz` (~/roplay_data/thor_1205/roplay) | the same plan at +-0.06 rad, with console pauses / stops in some | right joint 7 | yes | <= 0.35 rad/s, +-0.06 rad |
| `stop_test_20261202_071945.json` (data/robot/a1) | 5 pauses + 1 STOP while swinging | right joints 4 + 7 | summary only (lag, travel, settle per hold) | 0.12-0.25 rad/s, +-0.10 rad |
| `a1/*.traj.json` with a `real` block, 12-04 / 12-05 (7 files; one has 43 samples and is skipped) | measured joints at 20 Hz next to the twin's rehearsal (25 Hz) | the moving arm, 5-8 joints | **no** (only the twin's response to it) | <= 0.285 rad/s, whole-arm moves of 0.1-3.5 rad |
| `a1/*_can_0.json` etc. 12-01 / 12-02 (11 with `real`) | receipts only, no joint trace | - | no | - |

So there are three kinds: small-amplitude bench records with the command (the only ones that give an absolute
lag), stop summaries, and full pick runs without the command. The pick runs give achieved speed and acceleration,
and the *shape* of the response against the twin's, but not an absolute lag: the real run's stage time stamps and
the rehearsal's differ by an unknown offset (it moves the whole segment, all joints alike).

## Fits (11-28 bench records, every arm joint)

Two models, fitted by simulating each on the logged command (1 kHz) and minimising the RMS of q:
- FO+D: `tau q' = c(t - d) - q`
- SO+D: `q'' = wn^2 (c(t - d) - q) - 2 zeta wn q'`

"explained" = the share of the tracking error (c - q, 4-6 mrad RMS) the model reproduces. Low-speed lag = d + tau
(FO) or d + 2 zeta / wn (SO).

| joint | SO dead ms | SO wn rad/s | SO zeta | low-speed lag ms | SO RMS mrad | SO explained | FO tau / dead ms | FO explained | step overshoot | max cmd / meas speed rad/s | peak meas accel rad/s² (from qd) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| r1 | 27.7 | 23.1 | 0.60 | 80 | 0.77 | 0.981 | 14 / 68 | 0.978 | 10 % | 0.30 / 0.29 | 3.5 |
| r2 | 40.3 | 29.4 | 0.67 | 86 | 1.04 | 0.967 | 19 / 68 | 0.967 | 8 % | 0.30 / 0.30 | 3.7 |
| r3 | 27.5 | 25.6 | 0.54 | 70 | 0.49 | 0.988 | 5 / 67 | 0.983 | 10 % | 0.30 / 0.31 | 4.2 |
| r4 | 53.7 | 65.8 | 0.81 | 78 | 1.34 | 0.957 | 15 / 64 | 0.957 | 9 % | 0.30 / 0.34 | 5.6 |
| r5 | 21.8 | 27.4 | 0.59 | 65 | 0.40 | 0.991 | 11 / 56 | 0.988 | 7 % | 0.30 / 0.31 | 4.4 |
| r6 | 44.7 | 31.0 | 0.62 | 85 | 1.81 | 0.962 | 12 / 74 | 0.961 | 15 % | 0.30 / 0.34 | 4.7 |
| r7 | 24.4 | 22.4 | 0.48 | 67 | 0.76 | 0.981 | 5 / 65 | 0.969 | 11 % | 0.30 / 0.35 | 5.2 |
| l1 | 27.8 | 24.8 | 0.60 | 77 | 1.03 | 0.961 | 13 / 65 | 0.958 | 12 % | 0.30 / 0.30 | 3.8 |
| l2 | 33.0 | 29.0 | 0.71 | 82 | 1.19 | 0.956 | 23 / 59 | 0.955 | 7 % | 0.30 / 0.31 | 4.1 |
| l3 | 30.3 | 29.4 | 0.58 | 70 | 0.72 | 0.977 | 5 / 66 | 0.974 | 10 % | 0.30 / 0.33 | 4.5 |
| l4 | 34.2 | 31.5 | 0.55 | 69 | 0.90 | 0.975 | 5 / 65 | 0.972 | 10 % | 0.30 / 0.34 | 5.2 |
| l5 | 29.3 | 29.9 | 0.63 | 71 | 0.79 | 0.989 | 11 / 61 | 0.988 | 5 % | 0.30 / 0.31 | 4.6 |
| l6 | 37.1 | 22.9 | 0.57 | 87 | 1.30 | 0.952 | 14 / 75 | 0.947 | 12 % | 0.30 / 0.33 | 4.6 |
| l7 | 32.3 | 22.9 | 0.49 | 75 | 1.53 | 0.975 | 7 / 71 | 0.967 | 18 % | 0.30 / 0.31 | 4.6 |

Held out, right joint 7 on 11-30 (+-0.06 rad, up to 0.35 rad/s): SO+D refits to wn 20-22, zeta 0.40-0.47, dead
14-33 ms, explaining 98-99 % of the tracking error in all six records (pauses and stops included). The 11-28
values carry over within a few ms.

What the fits say:
- **The real arm is a dead time plus a lightly damped joint, not a first-order lag.** About 20-45 ms of pure
  delay (command path + motor loop), then a joint with wn ~ 22-31 rad/s and zeta ~ 0.5-0.7: 5-18 % overshoot on a
  step. FO+D fits almost as well on RMS, but only by pushing tau to its 5 ms floor on six joints: it becomes a
  pure delay, and it can't make the overshoot. Low-speed lag 65-87 ms, both arms alike (r4's wn 66 is a fit that
  traded wn against a longer dead time; its lag agrees with the rest).
- **Fit quality:** the SO+D residual is 0.4-1.8 mrad RMS against 4-6 mrad of tracking error (96-99 % explained).
- **Rate limiting by the motor layer: none seen.** Wherever the linear model is fastest, the measured speed is
  0.95-1.09 x the model's (not below it), the measured joint speed reached 0.29-0.35 rad/s (above the 0.30
  command ramps, the overshoot), and on the pick runs the real joint speed is 0.99-1.02 x the twin's on every
  segment that matched (below). Nothing was commanded above 0.35 rad/s, so a limit above that can't be seen.
- **Acceleration:** the 0.03 rad steps are commanded as a 0.3 rad/s ramp from rest (an instant speed step). The
  joints answered with 3.5-5.6 rad/s² peak (from the robot's own velocity reading), with no sign of a ceiling
  (the peak scales with the step's demand, the response stays linear). The stop test and the 11-30 records give
  the braking: 3.6-4.8 rad/s² peak when a 0.29-0.35 rad/s ramp ends, and 0.9-2.5 rad/s² averaged over the stop
  (a hold's travel at an even deceleration, below).

### The stops (12-02 stop test, 11-30 pauses)

| when | speed rad/s | arm behind its command | travel after the hold seen | last moving after | "even" decel |
|---|---|---|---|---|---|
| 12-02 pause x4 (j4 + j7) | 0.21-0.25 | 13.3-14.7 mrad (59-63 ms) | 11.3-14.6 mrad | 70 ms | 1.9-2.1 rad/s² |
| 12-02 pause (slow part) | 0.12 | 8.9 mrad (73 ms) | 5.5 mrad | 70 ms | 1.3 |
| 12-02 STOP | 0.14 | 9.0 mrad (65 ms) | 6.7 mrad | 71 ms | 1.4 |
| 11-30 pauses (j7) | 0.09-0.18 | 6.3-9.8 mrad (55-68 ms) | 4.6-8.1 mrad | 60-80 ms | 0.9-2.5 |

The hold commands the joints where they were read, yet the arm runs on about as far as it was behind (travel ≈
the lag distance): the dead time lets the in-flight commands land, then the joint settles in ~70 ms whatever the
speed. That is the SO+D model's prediction too. The lag at speed (55-73 ms) is what the profile's
`speed_caps.tracking_lag_s: 0.075` already says. The profile's `brake_accel_rad_s2: 5.0` is a twin assumption;
the measured even-deceleration equivalents (0.9-2.5) are lower, and the peak decelerations (3.6-4.8) are close to it.
So the `StopModel` (lag + v/a) is not conservative for the *time*. The 70 ms settle is shorter than lag + v/5 at
these speeds, but the "even" figure says a stop is mostly lag, not braking. I'm reporting it, not changing it: it
is safety code, and the robot-day ramp measures stops at the speeds that matter.

### Whole pick runs (12-04 / 12-05, 6 usable)

| joint | runs | max speed rad/s | p99 accel rad/s² | max accel rad/s² |
|---|---|---|---|---|
| r1 | 5 | 0.21 | 0.53 | 1.55 |
| r2 | 5 | 0.18 | 0.20 | 0.75 |
| r3 | 5 | 0.20 | 0.28 | 0.79 |
| r4 | 5 | 0.29 | 0.36 | 1.19 |
| r5 | 5 | 0.21 | 0.40 | 0.64 |
| r6 | 5 | 0.19 | 0.32 | 0.60 |
| r7 | 5 | 0.29 | 0.49 | 0.91 |
| l1, l3-l5, l7 | 1 | <= 0.09 | <= 0.16 | <= 0.68 |

(20 Hz measured joints, Savitzky-Golay 0.25 s. The maxima are single events: a grip closing, a stage change.)
- The p99 accelerations sit at or under the planner's own 0.5 rad/s² limit: **these runs show what was
  commanded, not what the arm can do.** They can't support or refute a higher accel limit.
- Real vs twin on the replayed segments (reach and carry: the real run streamed the rehearsal's own commands),
  joints that moved > 0.05 rad/s, cross-correlation of the velocities: the speed profile matches to 0.99-1.02 in
  gain, R² 0.95-1.00. The time offset is 25-70 ms per segment (median over joints), the same for every joint of
  a segment within 10-40 ms on most segments: that is the stamp offset, so no absolute lag comes out of these.
  The joint-to-joint spread says the twin's per-joint lag is right to a few tens of ms at up to 0.29 rad/s, in
  whole-arm moves with the gripper loaded.
- The left arm moved in one run only, slowly. Its fit rests on the 11-28 bench record alone.

## What can and can't be extrapolated

- **Can:** the lag and its shape (dead time + second-order) at any joint speed up to ~0.35 rad/s, both arms, any
  amplitude the pick runs had (whole-arm moves, gripper loaded). The model is linear, and every check above
  agrees with linearity there.
- **Can't:** anything above ~0.35 rad/s. Speed saturation, torque limits (r1 / r2 carry the arm against gravity),
  and the accel the joint can really reach on a long fast move were never excited. The 3.5-5.6 rad/s² seen are
  short transients of a 0.03 rad step. Higher caps (0.5 / 0.75 / 1.0, `two_cap_speed.md`) still need the
  robot-day ramp.
- **Braking at speed:** the stops are at <= 0.25 rad/s. The v² term of a stop is unmeasured.

## What the data supports for the accel limit (not changed)

`configs/motion_timing.yaml` keeps `accel_rad_s2: 0.5`. The data supports more: every joint followed a
step-in-speed demand with 3.5-5.6 rad/s² peaks and stayed linear, and braked at 3.6-4.8 rad/s² peak from
0.3-0.35 rad/s. A plan limit of 1.0 rad/s² is a factor 3.5-5 under what was seen, at speeds inside the measured
range. So 1.0 at the 0.3 cap is supported by data; 2.0 would be under the seen peaks too, but with a thin margin
and on transients only. Above 0.35 rad/s nothing is supported. The cap sweep (`demo1_cap_sweep.md`) found the
0.5 accel limit binding from a 0.5 cap upward, so this is the number the robot-day ramp should check first.

## What changed in code

- **The twin's hardware model (opt-in):** `SimRobot.use_measured_arm_response()` gives each arm joint the
  measured command dead time and the D term (kv) that, with it, replays the real records closest
  (`g2_model.ARM_RESPONSE_MEASURED`, per joint, with provenance). It is for a bench's hardware twin; the
  rehearsal twin and every existing caller are unchanged (default off). Fit below.
- **FakeArm** (`tests/test_real_g2.py`): the unfitted first-order tau 80 ms became the fitted dead time 30 ms +
  second-order (wn 27, zeta 0.58: the medians above).
- Not changed, reported: `motion_timing.yaml` accel 0.5; the profile's `speed_caps.tracking_lag_s` 0.075 (the
  data agrees: 55-87 ms) and `brake_accel_rad_s2` 5.0 (see the stops).

## The twin fit (hardware model)

`scripts/analysis/arm_lag_fit.py --twin`: per joint, the twin (MuJoCo, the profile's kp, ARM_FRICTION_FIT) replays
the 11-28 command with a dead time d and a controller D term kv, searched coarse to fine (d in 5 ms, kv in
1 N*m*s/rad), minimising the RMS against the measured q.

| joint | kp | kv now (ARM_DAMPING_FIT) | twin RMS now mrad | fitted dead ms | fitted kv | twin RMS fitted mrad |
|---|---|---|---|---|---|---|
| r1 | 400 | 25.5 | 0.56 | 15 | 20.5 | 0.44 |
| r2 | 400 | 25.0 | 1.07 | 35 | 12.0 | 0.57 |
| r3 | 400 | 24.0 | 0.89 | 30 | 12.0 | 0.26 |
| r4 | 500 | 30.0 | 1.45 | 35 | 15.0 | 1.08 |
| r5 | 300 | 18.0 | 0.97 | 50 | 3.0 | 0.39 |
| r6 | 200 | 13.0 | 2.22 | 55 | 3.0 | 1.68 |
| r7 | 200 | 12.0 | 1.36 | 45 | 3.0 | 0.83 |
| l1 | 400 | 25.5 | 0.69 | 10 | 20.5 | 0.58 |
| l2 | 400 | 25.0 | 1.15 | 15 | 18.0 | 0.71 |
| l3 | 400 | 24.0 | 0.92 | 30 | 12.0 | 0.41 |
| l4 | 500 | 30.0 | 1.26 | 40 | 8.0 | 0.71 |
| l5 | 300 | 18.0 | 1.20 | 55 | 3.0 | 0.76 |
| l6 | 200 | 13.0 | 1.93 | 60 (search edge) | 2.0 | 1.31 |
| l7 | 200 | 12.0 | 1.96 | 55 | 3.0 | 1.51 |

Held out (right joint 7, 11-30, +-0.06 rad, not used in the fit): 1.57 / 1.62 / 1.55 mrad now -> 0.95 / 1.08 /
0.94 mrad with the fitted pair. The error falls 15-70 % on every joint, and on the held-out records.

Caveats:
- The wrists (5-7) land at kv 2-3 with 45-60 ms of delay: the model's wrist has little inertia, so the only way
  to make it overshoot like the real one is to take most of the D term away and let the delay do the lagging.
  That reproduces the small-amplitude records; at a fast, long wrist move it is an unchecked guess (it will
  ring more than the old twin). l6 sits at the search's 60 ms edge.
- This is why it is **opt-in for hardware twins** (`SimRobot.use_measured_arm_response()`, used by the
  realistic bench), not the rehearsal twin's default: the rehearsal's tube and gates were tuned on today's twin,
  and changing them is not in scope.
