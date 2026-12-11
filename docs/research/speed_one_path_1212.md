# One speed path: "I set a speed and it moves at that speed" (12-12)

Read-only review. No code, config or robot touched. Numbers below come from `roplay.factory.bench.run.retimed` and
`catalog.tape_peaks` on `~/roplay_data/gestures/registry_modular/{nod,wave,bow,gangnam}.yaml` (stored values), run
with `.venv/bin/python` on the Mac.

## Summary

- **Acceleration sets the pace, not speed.** At every slider value, acceleration is what limits nod, wave and
  gangnam, and it limits bow at 0.3. A uniform re-time by k multiplies joint speed by k and acceleration by k².
  The slider's rule raises acceleration only linearly (0.5 rad/s² at 0.3 → 2.0 at 1.5), so 5x the speed gets only
  4x the acceleration, and the gesture plays only √4 = 2x faster. Even at NEAR, no gesture reaches 0.3 rad/s: their
  peaks are 0.16-0.27.
- **Bow above 0.5 is held by a twin guess.** The twin torso's damper (`TORSO_KV` 600 against the URDF effort 50)
  caps the torso at 0.075 rad/s, but the vendor rates it at 1.21. Without that guess, bow at 1.5 is 16.5 s instead of
  31.9 s. Even then it is held by the **head's** acceleration, which has never been measured.
- **The slider mixes safety ceilings with the plan.** It moves the link-point limit (a safety number) up with the
  speed, but it does not show the mode the robot runs in. The page says "Twin only" above 0.3 even though the
  console's default mode, operator, plays up to 1.5.
- **The proposal:** the slider sets one joint speed. Acceleration becomes a measured per-group physical limit and
  no longer follows the slider. The link limit and the joint cap belong to the mode (who is near), never to the
  slider. Twin ceilings are fitted to the robot, not guessed. Then the motion reaches the speed you set, or the page
  names the one limit that stops it and what would lift it.

## 1. What happens today when you set X rad/s and press Play

1. The page sends the bench run `speed_rad_s = X` (`Panels.tsx:105` SpeedBox, step 0.05, range 0.2-2.0 from
   `catalog.speed_scale`, `catalog.py:287`).
2. `run.retimed` (`run.py:202`) builds the caps with `speeds.caps_at(X)` (`speeds.py:135`):
   - joint speed X × 0.95;
   - acceleration and link limit from `limits_at` (`speeds.py:127`): a straight line from (0.3, 0.5 rad/s², 0.25 m/s)
     to (1.5, 2.0 rad/s², 1.0 m/s), held flat above 1.5.
3. It then lowers each joint to the twin's own ceiling stored in the tape (`with_track_limits`, `run.py:228`).
4. It stretches the whole tape by one factor f, set by its single worst moment (`catalog.min_factor`, `catalog.py:253`).
5. X > 0.3 is rehearsed on an in-memory twin profile (`speeds.twin_profile`).
6. The robot then plays it only if all of these pass:
   - X ≤ the mode's joint cap and the rehearsed link ≤ the mode's link limit (`gesture_player.speed_fits:129`):
     near 0.3 / 0.25 m/s, operator 1.5 / 1.0 m/s;
   - every tick ≤ the cap (`check_plan:219`);
   - X ≤ the speed the gesture was cleared at (`console/bench.py:466`);
   - each tick passes RealG2's step and link check (`real_g2.py:599-640`) and the Servo's ceiling (`g2common.py:206`).

## 2. Every limit between the slider and the motor

Kind: **S** = safety ceiling (must never be exceeded), **M** = physics or model (what the robot or twin can do),
**P** = policy or default (a choice).

| # | limit | where | value | limits | source / evidence | kind |
|---|---|---|---|---|---|---|
| 1 | HARD_CEILING_RAD_S | `embodiment/profile.py:20`; `g2math.py:27`; `g2common.py:160` | 2.0 rad/s | any joint, any process | 12-08 stop tests ran to it (stops ≤ 160 ms); code, never config | S |
| 2 | Servo.RAMP_MAX_VEL | `g2common.py:164` | 2.0 rad/s | only `stop_test.py --ramp` | user 12-06 | S |
| 3 | NEAR cap `control.max_joint_vel_rad_s` | yaml `:24`; mirrored `g2math.NEAR_VEL:26`, `Servo.MAX_VEL:159` | 0.3 rad/s | every joint when a person may be near | user 12-06, standards review | S |
| 4 | CLEAR / operator top = transit class | yaml `:37`; `speed_policy.session_top:81`; `Servo.allow_session_cap:221` | 1.5 rad/s, 2.0 rad/s² | the operator-only session (console "operator", default since 12-10 D1, `server.py:124`) | user 12-08, "human speed or faster"; stop test with lookahead 16 mrad | S (vel) / P (acc) |
| 5 | approach / contact classes | yaml `:38-39` | 0.4 / 0.2 rad/s, 1.0 rad/s² | planner phases near items | 12-08 choice | P |
| 6 | `near_accel_rad_s2` | yaml `:40`; `speed_policy.class_limits:101` | 0.5 rad/s² | every class at NEAR | legacy `motion_timing.yaml accel_rad_s2` (pre-12-08). No measurement or standard behind it | P |
| 7 | LEGACY_ACCEL_RAD_S2 | `speed_policy.py:41` | 0.5 | profile without classes | fallback | P |
| 8 | `near_link_speed_m_s` | yaml `:86` | 0.25 m/s | every link point at NEAR | ISO 10218 reduced speed, user 12-06 | S |
| 9 | `operator_link_speed_m_s` | yaml `:93` | 1.0 m/s | link points, operator session | user 12-08 | S |
| 10 | slider rule `rule_points` / `limits_at` | `speeds.py:101-132` | acc 0.5→2.0, link 0.25→1.0, linear in X between 0.3 and 1.5 | acc and link of a rehearsal at X | derived from #4, #6, #8, #9; no measurement of its own | P (mixes in S) |
| 11 | vendor rated joint speed | URDF xacro `G2.body:127-264` (torso 1.21), `:306-360` (head 2.5), arm 3.6-4.7 | per joint | used only by the twin "vendor" class; **not enforced on the robot** | vendor | M |
| 12 | twin track limit `track_limits`, TRACK_SHARE 0.9 | `speeds.py:40,155` | torso 0.075, head 0.5625 rad/s | per-joint speed of tapes and re-times | 0.9 × F/d: torso 50/600 (`g2_model.TORSO_KV:75`, "vendor gains not measured"), head 50/80 (`g2_model.py:307` default). A twin artifact, not the robot | M (guess) |
| 13 | twin torso/head gains | `g2_model.py:74-75, 307, 323` | torso kp 20000, kv 600; head kv 80, kp 2000; effort 50 (URDF) | what the twin can follow | guesses; the arm was fitted (`ARM_DAMPING_FIT`, ≤ 0.35 rad/s, small amplitude) | M (guess) |
| 14 | vel_margin | `motion_timing.yaml:7`; `ik._vel_margin:83` (clamp 0.97) | 0.95 | planned peak = 0.95 × cap | stated margin | P |
| 15 | LINK_SHARE | `speed_cap.py:494` | 0.98 | planned link step | stated margin | P |
| 16 | SAFE_SHARE, CLASS_TOL | `motion/timing.py:52,58` | 0.98, 2 % | planner ticks against the cap and the class | stated | P |
| 17 | speed_scale, hand_speed_scale | `motion_timing.yaml:8,12` | 1.0 (≤ 1), 1.0 (≤ 4) | global plan scale; hand-line m/s | knobs | P |
| 18 | hand-line speeds | `shared.py:55` GRAB 0.08; `cartesian.py:17` TCP 0.10; `grab.py:67` lift 0.08; carry 0.12 | m/s | grasp, lift and carry lines (actions only) | "slow until tracking measured" (it is now) | P |
| 19 | jerk_time_s | `motion_timing.yaml:11` | 0.25 s | planner accel ramp (lowers effective accel at corners) | stated | P |
| 20 | SPEED_TOL | `real_g2.py:77` | +1 % | requested step over the cap | rounding | S |
| 21 | step check | `safety.step_violations:36` (cap = min(cap, clear, ceiling)) | the cap × dt | every command, twin and robot | rule | S |
| 22 | link check | `real_g2.py:631-640`, `speed_cap.link_violation` | mode link × (1+1 %) | every command | rule | S |
| 23 | Servo step clamp | `g2common.py:370` | min(max_step, ceiling)/rate | Thor-side last clamp | rule | S |
| 24 | JOIN_FRAC / JOIN_MAX_RAD | `real_g2.py:82-83` | 0.5 × cap, 0.05 rad | the glide into a new stream | robot 12-05 | S |
| 25 | RESUME_RAMP_S / RESUME_STEP_FLOOR | `g2common.py:145-146` | 0.3 s, 5 % | speed after a PAUSE | stated | S |
| 26 | TUBE_RAD_MAX | `real_g2.py:87` | 0.10 rad | command vs rehearsed path (tighten-only) | audit RT-13 | S |
| 27 | lookahead on above | yaml `:43`; `speed_policy.lookahead_default:135` | 0.5 rad/s | arm lag compensation (operator). **Gesture plays stream without `plan=`** (`gesture_player.py:647`), so they get none | 12-08 A/B: 66→7 mrad at 1.0 | M |
| 28 | tracking lag | yaml `:63,104,111` | 78 ms (100 ms at 1.4-2.0 rad/s) | how far the arm trails (≈ lag × v) | 12-08 fits | M |
| 29 | stop model | yaml `:52-58,70-73` | envelope decel 5.0; brake 3.6; even 1.0; measured stops to 2.0 | governor envelope, separation | 12-02 / 12-08 robot | S / M |
| 30 | governor (person watch) | `speed_cap.SpeedGovernor:127`, LINK_START `:120` | near ↔ clear | cap per tick (opt-in, not wired for demo) | ASSUMED SSM numbers (yaml `:74-81`) | S |
| 31 | head stream step | `robot_play.yaml:56`; `gesture_player.py:388` | cap × dt × 1.01 | the streamed head (uses the **arm's** cap) | = SPEED_TOL | S |
| 32 | head track stop | `robot_play.yaml:60-61` | 0.03 rad within a 0.25 s window | head lagging its command | probe 12-12: 5.4 mrad at 0.047 rad/s, ~110 ms trail | S (unfitted at speed) |
| 33 | head one-shot ratio | yaml `:99`; `g2math.HEAD_PEAK_RATIO:32` | 2.6 | `head_mode: oneshot` only (not the default) | robot 12-10 | M |
| 34 | head one-shot timing | `robot_play.yaml:36,42` | 1.5 s pieces, 2.0 s lead | one-shot only | stated | P |
| 35 | clearance ledger | `console/bench.py:466` | cleared speed | a play faster than a person watched | sign-off | S |
| 36 | rehearsal/skill timeouts | `skill.py:72-73`; `run.py:237`; `bench.py:80` | ×1.25 + 30 s, 600 s max; +60 s | the *slowest* run allowed | stated | P |
| 37 | move_joints accel | `real_g2.py:1031` | the default class accel | blocking min-jerk moves | RT-37 | P |
| 38 | page "safe on the robot" | `logic.ts:106` `onRobot` | v ≤ the NEAR cap | the label only; ignores operator mode | **bug-ish** | — |

Not on the robot path: acceleration (#4, #6, #10, #19) is a planning limit only. RealG2 checks no acceleration. It
has no safety ceiling and no measured physical one.

## 3. Which limit holds each gesture

Stored tapes are timed at NEAR with the twin's ceilings, then stretched uniformly (#4 in section 1).

| gesture | joints | X = 0.3 (NEAR) | X = 0.5 | X = 1.0 | X = 1.5 | X = 2.0 |
|---|---|---|---|---|---|---|
| nod | head | 14.7 s, peak 0.27, **acc** | 12.0 s, acc | 8.9 s, 0.44, acc | 7.3 s, 0.53, acc (twin head 0.5625 next, 0.466 vs 0.492) | = 1.5 |
| wave | head + r arm | 37.1 s, 0.24, **acc** (link 0.90 next) | 30.3 s, acc | 22.4 s, 0.40, acc | 18.6 s, 0.49, acc | = 1.5 |
| bow | torso + head | 32.9 s, 0.16, **acc** (twin torso 0.916 next) | 31.9 s, **twin torso 0.075** | 31.9 s, twin torso | 31.9 s, twin torso | = 1.5 |
| gangnam | both arms | 98.4 s, 0.25, **acc** | 80.4 s, acc | 59.4 s, 0.42, acc | 49.2 s, 0.51, acc | = 1.5 |

Why each gesture ends up slower than X:

- **The acceleration rule is linear but the need is quadratic.** For a back-and-forth motion of size A, the peak
  speed is v = Aω and the peak acceleration is a = Aω². To reach X, the acceleration needed is X²/A:
  | gesture | accel needed to reach 1.5 | rule gives |
  |---|---|---|
  | nod | 14 rad/s² | 2.0 |
  | wave | 17 rad/s² | 2.0 |
  | gangnam | 16 rad/s² | 2.0 |
  | bow (twin ceiling removed) | 40 rad/s² | 2.0 |
- **Above 1.5 nothing changes.** The rule is held flat there, and the robot refuses X > 1.5 anyway.
- **Bow:** the twin's torso ceiling (#12) holds from 0.5 up. With it removed, acceleration holds again (16.5 s at
  1.5). The acceleration that holds is the **head's** (joint 3, the nod inside the bow, 0.45 rad/s² in the tape),
  not the torso's (0.22).
- **One stretch factor for the whole tape:** the single worst moment slows every phase, including slow ones that
  had room.
- **On the robot:** in **near** mode any X > 0.3 is refused ("rehearse at 0.3 or slower"). In **operator** mode,
  X ≤ 1.5 plays as rehearsed, and gestures stream with no lookahead (#27).

## 4. The proposal: one path

**The rule (every skill: gestures, planned actions, later policies):**

```
v_joint(j)  = min( X,  mode_cap,  rated(j),  measured_ceiling(j) )        X = the slider
acc(j)      = min( a_measured(group(j)),  a_mode )                         not a function of X
link        = mode_link                                                   not a function of X
plan peak   = 0.95 x v_joint (one planning share), enforced at v_joint x 1.01
```

The motion is re-timed (time-optimally, each moment as fast as these allow) and the page shows one line: "reaches
0.77 rad/s, 11.7 s, held by **arm acceleration 5 rad/s² (measured 12-08)**, lift: a larger amplitude or an accel probe
above 5". If nothing holds it: "reaches X".

**What collapses into one:**
- The slider rule (#10) goes. Acceleration and link no longer ride on X.
- The class speeds (#4, #5) become ceilings under X: transit = min(X, 1.5), approach = min(X, 0.4), contact =
  min(X, 0.2).
- The global knobs go into X: `speed_scale` (#17) is just X below the cap.
- The planning shares (#14, #15, #16) become one share (0.95) and one enforcement tolerance (1 %), both shown on
  the page.
- The tape's single stretch factor becomes the per-moment re-time the factory already has (`modular.tape_for` with
  caps). Uniform stretching becomes an option (see decision 4).

**What stays a separate hard ceiling, never raised by the slider:**
- HARD_CEILING 2.0 (#1);
- the mode's joint cap (#3, #4) and link limit (#8, #9);
- RealG2 / Servo step and link checks (#20-#23), JOIN (#24), RESUME (#25), tube (#26);
- head step and track stop (#31, #32);
- the clearance ledger (#35);
- **new: the vendor's rated speed per joint (#11)** as a ceiling. The torso is rated 1.21, below the operator 1.5,
  and nothing enforces that today.
- The mode is set by who is near (Setup today, the governor #30 later), never by the slider.

**What is a twin guess and should be replaced by robot measurement:**
- **Torso ceiling** (#12, #13): model the torso like the arm, with the D term in the actuator and capped by the
  force limit (`g2_model.py:310-316` already does this for the arm). Then fit kv / dead time to the waist probes,
  and drop `track_limit_rad_s` for the torso. Until then, the robot's measured tracking is the evidence, not 600/50.
- **Head ceiling and accel** (#12, #13): head d 80 / F 50 is a default. Fit it to head stream probes.
- **Arm response above 0.35 rad/s:** fitted only at small amplitude (`g2_model.py:83-93`).
- **Track and lag stops at speed** (#32, contact_watch): set from p99 of measured runs.

**How acceleration should scale:** it should not follow X. It is a physical limit per joint group, measured once,
times one share:
- **Arm: 5 rad/s² now.** Evidence:
  - arm joints answered 3.5-5.6 rad/s² with no sign of a ceiling (`arm_lag_fit.md:64`);
  - 12-08 braking 9-40 rad/s² (`dynamic_speed.md:125`);
  - operator demo runs followed single 16 rad/s² ticks as a small jolt (`dynamic_speed.md:214-219`);
  - the governor already commands 5.0 (#29).
  10 rad/s² needs the probe below.
- **Torso and head: no measurement.** Keep today's 2.0 (operator) / 0.5 (near) until probed.
- Acceleration does not enter the stop distance: that is lag + braking at speed (#29).

**The slider's top in each mode:**
- **near: 0.3** (the cap; link 0.25).
- **operator: 1.5** (link 1.0, lookahead on).
- **2.0** only as a marked twin what-if, never offered for Play. The 2.0 stop tests passed, but both 2.0 runs
  aborted on tracking (yaml `:68`).
- The page takes its top and its "safe" line from the console's mode, not from the NEAR cap (#38).

**Projected (twin math, same tapes, link 1.0, vendor ceilings, twin ceilings removed):**

| gesture | today at 1.5 | arm a 5, torso/head a 2 | all groups a 5 | arm a 10, torso/head a 2 | holds then |
|---|---|---|---|---|---|
| nod | 7.3 s | 7.3 s | 4.6 s (0.84 rad/s) | 7.3 s | head acc |
| wave | 18.6 s | 16.4 s | 11.7 s (0.77) | 16.4 s | head acc, then arm acc |
| bow | 31.9 s | 16.5 s | 10.4 s (0.50) | 16.5 s | head acc |
| gangnam | 49.2 s | 31.1 s (0.80) | 31.1 s | 22.0 s (1.14) | arm acc |

**The head's acceleration is the next limit for 3 of 4 gestures.** It is the cheapest thing to measure.

## 5. What needs a robot measurement (smallest probe each)

| what | smallest probe | needs |
|---|---|---|
| Torso follow speed and lag (replace TORSO_KV / effort 50) | `waist_servo_probe.py --joint 5 --amp 0.1 --secs 1` reaches 0.19 rad/s and 0.7 rad/s². That is the most the script allows today: peak = 1.875 × amp / secs, with amp ≤ 0.1, secs ≥ 1 and an assert that peak ≤ NEAR 0.3. For 0.5 / 1.0 rad/s the script needs a variant under the operator flag (allow_session_cap). Then joints 3 and 4. Fit dead time + kv, and find where it trails | a probe change + operator session |
| Head stream speed and accel | `head_servo_probe.py`: the same limits (top 0.19 rad/s today). The same variant for peaks 0.5 / 1.0. Fit lag and set `head_track_stop_rad` from p99 | the same; the head stream uses the arm's mode cap |
| Head accel, no robot time | read the 12-10 one-shot head records (peak 0.75 rad/s): the vendor's own profile shows what accel the head takes | none |
| Arm accel above 5 | one joint (r1 or r4, not r2), min-jerk out and back 0.2 rad, durations chosen for peak accel 5 / 10 / 15 at ≤ 1.0 rad/s, lookahead on; pass = within the tube and plan error under 12-08 levels | operator session, e-stop |
| Gestures at speed, end to end | wave at operator 1.0 with a = 5, gesture player **with `plan=` lookahead**; compare record vs rehearsal (lag, link speed) | after the two probes above |

## 6. Decisions for the user

1. **Acceleration:** may it be a measured physical limit that does not follow the slider? Arm 5 rad/s² now from the
   12-08 evidence, torso and head after their probes. And at NEAR: keep 0.5 (a legacy number, not a standard), or
   use the same measured value? Speed and link stay capped at NEAR either way.
2. **Link limit per mode only:** take it off the slider, so it is 0.25 m/s whenever near and 1.0 m/s in operator,
   whatever X is. Today a 0.5 rad/s rehearsal gets 0.375 m/s. Also: add the vendor's rated speed per joint (torso
   1.21) as a hard ceiling.
3. **What the gesture slider means:** peak joint speed (what you asked for, with "held by …" when it can't be
   reached), or pace/duration (what you see; rad/s shown as a readout)? And re-time per moment (fastest, keeps the
   phases) or keep the uniform stretch (keeps the rhythm exactly)?
4. **Slider top:** near 0.3, operator 1.5, with 2.0 twin-only. Is that right, or should operator wait for the
   gesture-at-speed run before going above 1.0?

## 7. Small things found along the way

- `retimed` reports joint speed as the max reached over all joints against the min cap over all joints. Bow shows
  "0.158 / 0.075": the head's speed against the torso's cap. The ratio is right, but the label misleads; it should
  name the joint (`run.py:244`).
- The page's "Safe on the robot today" / "Twin only" uses the NEAR cap even when the console runs operator
  (`logic.ts:106`, `Panels.tsx:120`).
- Gesture plays stream with no lookahead (`gesture_player.py:647`). At 1.0 rad/s the arm trails about 78 mrad.
- The head stream uses the arm's cap (`gesture_player.py:592`). There is no head-specific ceiling (vendor 2.5).
