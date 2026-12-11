# Dynamic, human-like arm speed (12-08, twin only)

No robot was contacted. Branch `dynamic-speed` (from `g2-runtime` eaf43b7: includes the arm lookahead merge 02b7b92,
f7fbe29, 5c65f77 and the vel_ff commit, which this work does not use).

**The short version**
- Every arm speed limit now comes from the robot profile (`configs/robots/agibot_g2_omnipicker.yaml`). The only
  speed in code is the hard ceiling, 2.0 rad/s (`roplay.embodiment.profile.HARD_CEILING_RAD_S`, mirrored as
  `g2math.HARD_CEILING` for the Thor's standalone Servo). No profile value, env var or flag can raise anything past it.
- Each planned segment gets a **speed class** from what it is doing. `transit` covers free space: the reach toward
  the pre-grasp, the carry, and the way home. `approach` covers the last 10 cm in, the lines to the pre-grasp and
  grasp, the lift-off, the lower into the bin and the rise out of it. `contact` covers fingers on the item (the lift
  probe and the put-back). The profile defaults are transit 1.0 rad/s at 2.0 rad/s², approach 0.4 at 1.0, and
  contact 0.2 at 1.0. The timing (TOPP-RA plus jerk limiting) runs each segment as fast as its class allows. It
  blends down into a slower class without stopping, so one reach is one bell-shaped motion.
- **People rule unchanged.** At NEAR (the default, and demo 1 today) every class is capped at the NEAR values,
  which are unchanged: 0.3 rad/s, 0.5 rad/s², and link points at 0.25 m/s. Demo 1 at default settings therefore
  moves as it did before. A person watch that sees the area CLEAR uses the class speeds. The new explicit session
  flag `ROPLAY_OPERATOR_ONLY=1` means only the operator at the e-stop is near. It uses the class speeds, with link
  points under `speed_caps.operator_link_speed_m_s`. That value is **left unset**, and the flag refuses to start
  until the user sets it. When the flag is on, the run prints a loud line.
- **Lookahead** turns on by default whenever the session may run faster than 0.5 rad/s (the operator flag). The tube
  (100 mrad) is unchanged. The lead now comes from the profile: a starting value per joint, a speed table, and bounds.
  It is **adapted online** from clean streamed ticks and kept per robot. `ROPLAY_LEAD_FREEZE=1` freezes it for an A/B.

## 0. Every profile / config value changed (`configs/robots/agibot_g2_omnipicker.yaml`, `configs/motion_timing.yaml`)
- `control.max_joint_vel_rad_s: 0.3`: **unchanged**. It is now explicitly the NEAR cap.
- `control.max_joint_vel_clear_rad_s: 0.3`: **removed**. Unset means CLEAR = the transit class, 1.0. Ping pong's rig
  passes its own CLEAR = 0.3.
- **New** `speed_classes`: transit `{vel_rad_s: 1.0, accel_rad_s2: 2.0}`, approach `{0.4, 1.0}`, contact `{0.2, 1.0}`,
  `near_accel_rad_s2: 0.5`, `approach_dist_m: 0.10`, `default: approach`, `lookahead_above_rad_s: 0.5`.
- **New** `speed_caps.operator_link_speed_m_s: null` (left for the user).
- `speed_caps.near_link_speed_m_s: 0.25`: unchanged.
- **New** `lookahead`: `lead_s: 0.078`, `lead_per_joint_s` (r1 0.077, r2 0.080, r4 0.077),
  `lead_by_speed: [[0, 0.078], [1.2, 0.078], [1.4, 0.100], [2.0, 0.100]]`, `bounds_s: [0.030, 0.150]`, `adapt: true`,
  `adapt_rate: 0.02`, `adapt_min_speed_rad_s: 0.2`.
- `configs/motion_timing.yaml`: `accel_rad_s2: 0.5` **removed** (now the profile's `near_accel_rad_s2` and the class
  accels), and with it the env override `ROPLAY_ACCEL_RAD_S2`. `vel_margin`, `speed_scale`, `jerk_time_s` and
  `lift_probe` are unchanged.
- Code constants: `HARD_CEILING_RAD_S = 2.0` (profile.py) and `g2math.HARD_CEILING = 2.0` / `NEAR_VEL = 0.3`
  (Thor mirrors, test-checked).

New switches, all default off or unset: `ROPLAY_OPERATOR_ONLY=1`, `ROPLAY_LEAD_FREEZE=1`. `ROPLAY_LOOKAHEAD`
still overrides the lookahead default when set, including `0`.

## 1. What was hard-coded, and where it comes from now

| was | where | now |
|---|---|---|
| `control.max_joint_vel_rad_s: 0.3` | profile | unchanged value; renamed in meaning to **the NEAR cap** |
| `control.max_joint_vel_clear_rad_s: 0.3` | profile | removed from the file. Unset means the fastest class (transit, 1.0). Ping pong's rig pins its governor's CLEAR to the NEAR cap (`robot_rig.py`), so ping pong is unchanged |
| `Servo.MAX_VEL = 0.3`, `RAMP_MAX_VEL = 2.0`, `Servo(max_vel=0.3)` default | `g2common.py` | `MAX_VEL = g2math.NEAR_VEL`, `RAMP_MAX_VEL = HARD_CEILING` (g2math, checked against the profile by `tests/test_dynamic_speed.py`; the Thor's standalone scripts have no profile). New `Servo.allow_session_cap(vel)`: needs `ROPLAY_OPERATOR_ONLY=1` in the process, at most `HARD_CEILING`. If the flag goes away, the ceiling drops back to `MAX_VEL` on the next tick. `send()` / vel_ff untouched |
| `accel_rad_s2: 0.5` (+ env `ROPLAY_ACCEL_RAD_S2`) | `configs/motion_timing.yaml`, `timing.limits` | profile `speed_classes.*.accel_rad_s2` and `near_accel_rad_s2: 0.5`. motion_timing keeps only shaping values (vel_margin, speed_scale, jerk_time). The env override is gone |
| `timing.limits(profile)`: one vel / acc from the profile cap | `roplay/motion/timing.py` | `limits(profile, robot=, cls=)` / `limits_for(robot)`: a class table under the cap the robot enforces now (`speed_cap.current_cap`) |
| `vmax = profile.control.max_joint_vel_rad_s` | `grab.py` (lean, reach_while_leaning), `cartesian.move_tcp` fallback | `current_cap(robot)` (= 0.3 at NEAR, as before) |
| `min(0.3, profile cap)` | `navigation/trip.py`, `navigation/real_base.py` | `speed_policy.near_cap(profile)` (the arms fold before a drive at NEAR) |
| `max_vel=0.3`, `GO_VEL = 0.3` | `gpu_gate.py`, `arm_response.py`, `home.py` (Thor tools) | `g2math.NEAR_VEL` |
| SimRobot / FakeRobot / RealG2 checks at `profile.control.max_joint_vel_rad_s` | `sim/robot.py`, `robot/fake.py`, `real_g2.py` | `current_cap(robot)`: the governor's, the operator session's, else NEAR. `safety.step_violations` also caps at `HARD_CEILING_RAD_S` |
| link limit `near_link_speed_m_s` only | `speed_cap.current_link_limit` | + `speed_caps.operator_link_speed_m_s` under the operator flag (unset) |
| lookahead lead `TAU_UNIFORM = 0.078` | `arm_lookahead.py` | profile `lookahead:` (start per joint, speed table, bounds, adaptation). `TAU_UNIFORM` stays the stop test's standalone default (same number) |
| `RealG2` receipt `link_speed_m_s` = the NEAR one | `real_g2.py` | the limit in force, plus `speed_mode` |

Not changed, on purpose: `ik.step`'s 0.95 × NEAR cap. It only shapes the geometry of streamed IK rows, which the
timing then re-times. The head nod speeds (`character.py`, `capture_view.py`) are head joints, not the arm. The rally
code (ping pong) reads the profile's NEAR cap as before.

## 2. Design

### Phases, like a person's reach
A person's aimed reach has two parts: a fast, ballistic transport phase, then a slow homing-in phase under visual
feedback near the target (Woodworth 1899; the two-component model reviewed by Elliott, Helsen & Chua 2001,
*Psychol. Bull.* 127:342). Each part has a smooth, bell-shaped speed profile (minimum jerk: Flash & Hogan 1985,
*J. Neurosci.* 5:1688). The planner now gives every planned segment a class:

| class | what | where in the code | profile (vel rad/s, accel rad/s²) |
|---|---|---|---|
| transit | the reach toward the pre-grasp (up to the last 10 cm of hand travel), the carry to over the bin, the way home, the free arm's tuck | `grab._approach` (reach part, `tail_classes`), `stream_joint_path(classes="reach"/"transit")` for the lean reach, `bring_in`, `skills._transport` (carry, glide), `_rise_and_retreat` (way home), `_retreat`, `_retreat_carry`, `_carry` (`servo_path(classes="reach")`) | 1.0, 2.0 |
| approach | the last `approach_dist_m` (0.10) of a reach or carry, the lines in to the pre-grasp and the grasp, the lift-off, the lower into the bin, the rise out of it, every `move_tcp` near an item, anything unclassed (`speed_classes.default`) | as above + every default | 0.4, 1.0 |
| contact | the lift probe (fingers on the item, watching the width), its put-back | `grab.lift_probe` | 0.2, 1.0 |

Fingers closing and the release don't move the arm (it holds still while the gripper works), so they need no class.

### Timing
`timing.time_path(..., classes=[...])` gives each segment its class's joint speed cap and acceleration limit. Joint
speed goes in as a ds/dt cap per grid point. Acceleration that varies along the path goes into TOPP-RA by scaling
the path derivatives per grid point (`_accel_constraint`). The plain fallback pass uses it per interval. The
existing jerk limiting (a moving average over `jerk_time_s`) blends the speed between classes. There is no stop
between classes unless the path's geometry needs one. The TCP caps the motion code already had (hand m/s near an
item, wrist turn rate) were written for the NEAR cap. They now scale with class speed ÷ NEAR cap, so at NEAR they
are exactly as written, and under the operator flag the carry's hand line runs ×3.3. The servo-cap backstop
(no tick above 98 % of the robot's cap and link limit) is unchanged.

Each tick keeps its own class's speed and accel (the class of the segment its path position is in), within
`timing.CLASS_TOL` = 2 %: a slower class's limits reach past its segments by the path the moving average spans at that
class's speed, and any stretch still over its class after the averaging (corners, joins) has its path speed lowered
and the profile solved again (section 5b). Before 12-08 the first half jerk-window after a transit→approach boundary
ran up to 0.47 rad/s against approach's 0.4.

### Who may run what (`roplay/robot/speed_policy.py`, `speed_cap.current_cap / current_link_limit`)
- **NEAR** (no governor, no flag: every run today): every class at min(class, 0.3 rad/s), accel min(class, 0.5),
  link points 0.25 m/s. Only `contact` changes (0.2 instead of 0.3, used only by the lift probe, which is off by
  default). `timing.limits(profile)` for an unclassed stream gives exactly today's 0.285 rad/s / 0.5 rad/s².
- **CLEAR** (a `SpeedGovernor` whose watch positively sees the area clear): the class speeds under the governor's
  envelope. Its CLEAR level is now the transit class (1.0). The separation radius follows from that, as designed in
  two_cap_speed.md.
- **OPERATOR-ONLY** (`ROPLAY_OPERATOR_ONLY=1`, read once when a SimRobot / FakeRobot / RealG2 is made, so the
  rehearsal and its replay run at the same speeds): class speeds, robot cap = top class (1.0), link points under
  `speed_caps.operator_link_speed_m_s`. **Refuses to start while that is unset** (the profile ships it as `null`).
  Prints `!!! OPERATOR-ONLY SPEED ... Hand on the e-stop. !!!` to stdout and stderr, and the RealG2 log. RealG2
  raises the Thor Servo's ceiling to the session cap (`allow_session_cap`, which itself needs the flag, at most 2.0),
  and its receipt carries `speed_mode`. It is ignored on a robot with a governor (the watch rules there).

### Safety layers (all kept)
Gate every tick, dead-man, one mover, tube (100 mrad, `TUBE_RAD` unchanged), stop model, person rule (NEAR / CLEAR /
link limit), self-body / collision checks in planning and rehearsal, the requested-step check in RealG2 / SimRobot
(now against the cap in force), the Servo's clamp, and `HARD_CEILING` in code. No check was removed. A rehearsal
made at operator speeds and replayed without the flag fails the replay step check (`skills._replay`), so it is
re-timed at NEAR, never sent fast.

## 3. Defaults and why

| value | default | why |
|---|---|---|
| NEAR cap / accel / link | 0.3 rad/s, 0.5 rad/s², 0.25 m/s | unchanged (12-06 decisions); demo 1 is NEAR today |
| transit | 1.0 rad/s, 2.0 rad/s² | 12-08 stop tests: stops ≤ 160 ms at every step up to 2.0 rad/s, braking ~9-40 rad/s². With lookahead the arm stays within 7 mrad of its plan at 1.0 (16 at 1.5). 2.0 rad/s² is under 1/4 of the lowest measured braking |
| approach | 0.4 rad/s, 1.0 rad/s² | a little above NEAR's 0.3, so homing in is not slower than today. The hand-line TCP caps near the item (0.05-0.15 m/s) scale ×1.33 |
| contact | 0.2 rad/s, 1.0 rad/s² | the slowest: fingers on the item (lift probe; off by default) |
| approach_dist_m | 0.10 | "the last ~10 cm" of a reach / carry |
| lookahead_above_rad_s | 0.5 | lookahead on by default when the session may run faster than this; it passed on the robot at 1.0 and 1.5 |
| operator_link_speed_m_s | **unset** | the user's call (section 5 shows what values buy in the twin) |
| HARD_CEILING | 2.0 rad/s (code) | the stop tests' top step |

## 4. Tests (`tests/test_dynamic_speed.py`, 18; all quick)
- Single source of truth: no literal caps (0.3, accel 0.5) in the motion paths (17 files scanned). The Thor's
  mirrors (`g2math.NEAR_VEL`, `HARD_CEILING`) agree with the profile. The profile validates: no class above the
  ceiling, and contact ≤ approach ≤ transit.
- NEAR gives today's numbers exactly (an unclassed `limits(profile)` = 0.285 rad/s, 0.5 rad/s², cap 0.3). The
  operator flag refuses with no link value, is loud, and runs the class speeds under its link limit. A CLEAR
  governor runs the class speeds.
- The ceiling: a 2.5 rad/s step is refused even with the caps set to 5, and `current_cap` never goes above 2.0. The
  Servo's session cap needs its flag, refuses anything above 2.0, and drops back to 0.3 on the next tick when the
  flag goes away.
- Classes per segment: `tail_classes` marks the homing-in. A transit→approach path runs near 0.95 rad/s, then at or
  under the approach speed from one jerk window past the boundary. It never stops between the classes, keeps the
  class accel, and saves about a third of the time on a 1.2 rad path. TCP caps scale with the class and are
  unchanged at NEAR.
- Lookahead: on by default with fast classes, the env var still overrides it, the tube radius is still 0.10, the
  lead comes from the profile, and the code's `TAU_MAX` caps it. `advance` with a long lead never steps over the cap.
- The adaptive lead converges to 60 and 100 ms, persists and reloads, ignores unclean, slow and accelerating
  ticks, stays in bounds, and the freeze switch works.

Existing tests: a targeted run of 25 files: motion timing, speed cap, embodiment, stop-test ramp, motion gate, arm
lookahead, home, twin cap, real G2, **the rehearsal goldens** (`test_rehearsal_speed`, `test_split_rehearsal`), sim
skills, grab gates, stance, table-live safety, pick recovery, rehearsal gate, a1, navigation, rally low-cap / block,
ik, console ramp and lift probe. Result: **295 passed, 1 xfailed** (not slow). Two old tests were updated on
purpose. `test_speed_cap::test_profile_defaults_keep_one_cap_of_0_3`: CLEAR is now the transit class; with CLEAR
pinned to NEAR, as ping pong's rig does, it is still one 0.3 cap. `test_stop_test_ramp`: the ceiling literal moved to
`g2math.HARD_CEILING = 2.0`. **The full suite (1578 tests) was not run**: on the shared Mac it was on course to take
hours, so I stopped it after the first 63, which all passed.

## 5. Twin before / after (`scripts/analysis/dynamic_speed_twin.py`; `results/dynamic_speed/*/summary.json`)

This is the optimistic demo-1 bench: `three_twin --mode after` on the kept 12-06 scenes (cube_right 0-4 and
demo_table 0-4). It runs the full chain: TableLive → rehearsal → RealG2 over a hardware twin with the measured arm
response, the tube and the gate. The "operator" runs used `ROPLAY_OPERATOR_ONLY=1` with a **twin-only**
`operator_link_speed_m_s` patched in memory; the profile file keeps it unset.

| run | 3 in a row | in the bin | motion, sum of 10 scenes | per item (median, 3/3 scenes) | peak joint cmd | tube max | violations / safety stops |
|---|---|---|---|---|---|---|---|
| NEAR (default) | **8/10** | **28/30** | 801 s | 29.1 s | 0.285 rad/s | 9.5 mrad | 0 / 0 |
| operator, link 0.5 m/s (twin) | **8/10** | **28/30** | 441 s (−45 %) | 14.9 s (−49 %) | 0.95 rad/s | 22.6 mrad | 0 / 0 |
| operator, no link limit (twin) | 8/10 | 28/30 | 441 s | 14.9 s | 0.95 rad/s | 22.6 mrad | 0 / 0 |

NEAR reproduces the reference 8/10, 28/30. The misses are the known ones: the cube_right 0 can, which slips by the
bin wall, and the demo_table 3 sock roll. The operator runs miss the same two items. The NEAR row is the
"old settings" check: the default changes nothing.

Per scene (motion seconds NEAR → operator link 0.5; items cube / can / sock roll; tube max mrad NEAR / operator):

| scene | NEAR in bin | operator in bin | motion s | per item s | tube mrad |
|---|---|---|---|---|---|
| cube_right 0 | 2/3 | 2/3 | 58.2 → 31.8 | 24 / 10 / 24 → 12 / 8 / 12 | 7.4 / 17.7 |
| cube_right 1 | 3/3 | 3/3 | 86.3 → 50.6 | 30 / 31 / 26 → 17 / 18 / 15 | 9.5 / 20.3 |
| cube_right 2 | 3/3 | 3/3 | 89.4 → 47.4 | 31 / 24 / 34 → 15 / 14 / 18 | 9.3 / 20.5 |
| cube_right 3 | 3/3 | 3/3 | 63.8 → 37.1 | 22 / 19 / 23 → 12 / 12 / 13 | 9.3 / 17.7 |
| cube_right 4 | 3/3 | 3/3 | 92.1 → 48.2 | 30 / 32 / 31 → 13 / 18 / 17 | 8.0 / 21.0 |
| demo_table 0 | 3/3 | 3/3 | 94.5 → 48.6 | 37 / 26 / 32 → 18 / 14 / 17 | 8.5 / 21.6 |
| demo_table 1 | 3/3 | 3/3 | 86.7 → 41.9 | 27 / 29 / 30 → 14 / 15 / 14 | 9.2 / 20.3 |
| demo_table 2 | 3/3 | 3/3 | 76.9 → 41.3 | 26 / 27 / 25 → 16 / 11 / 14 | 9.3 / 21.1 |
| demo_table 3 | 2/3 | 2/3 | 62.9 → 49.5 | 27 / 28 / 7 → 13 / 31 / 6 | 8.8 / 19.3 |
| demo_table 4 | 3/3 | 3/3 | 89.8 → 44.8 | 35 / 26 / 29 → 17 / 13 / 15 | 9.4 / 22.6 |

Peaks per class come from every timed stream of the rehearsals (`timing.TRACE`). The link point is the fastest body
origin, centre of mass or geom centre the moving joints carry, from FK of each tick:

| run | transit joint / link | approach joint / link | time in transit / approach |
|---|---|---|---|
| NEAR | 0.285 rad/s / 0.245 m/s | 0.285 / 0.202 | 511 s / 687 s |
| operator link 0.5 | 0.95 / 0.49 | 0.47 / 0.30 | 208 s / 563 s |
| operator, no link limit | 0.95 / 0.71 | 0.47 / 0.31 | 208 s / 563 s |

What this says:
- The class speeds halve the motion time per item (29 → 15 s). Transit time drops 60 % (511 → 208 s). The approach
  and lift / lower lines barely change (687 → 563 s), because their hand-speed caps (0.05-0.15 m/s, ×1.33) bind, not
  the joint class. That is where the remaining time is. If the user wants it faster still, the next knob is the
  approach class or the hand-line speeds, which are a separate decision.
- At 1.0 rad/s the fastest link point reaches ~0.71 m/s with no link limit. A 0.5 m/s operator limit costs nothing
  measurable here (the same total, within 0.2 s), because it binds only on brief stretches. Below ~0.5 m/s it would
  start to cost transit time. The user picks the number.
- The approach class runs up to 0.47 rad/s against its 0.4 (0.38 planned). This is the blend right after a
  transit→approach boundary (section 2), and it stays under every robot limit. **Fixed 12-08: section 5b.**
- The tube max rises from 9.5 to 22.6 mrad at the higher speed. That is on the hardware twin with the measured arm
  response and lookahead on by default with the adapted lead. It is a quarter of the 100 mrad tube.
- Commanded acceleration: p99 is 2.0-2.2 rad/s² (= the transit class). Single-tick spikes reach 2.3-4.6 rad/s², with
  one 16 rad/s² tick in demo_table 3. NEAR has the same kind of spike (up to 2.8 against its 0.5; "the 2-3 rad/s²
  single-tick spikes" are already an open item in demo1_refusals.md), and the spikes grow with speed. My reading,
  not checked tick by tick: they come from the replay joining a rehearsed segment that starts mid-motion
  (`skills._replay`'s lead-in onto a sample where the rehearsal was already moving). **Look at this before the
  robot runs whole picks at 1.0.** The arm follows a 16 rad/s² tick as a small jolt. That is inside the stop tests'
  braking, but it is not human-like. **Found and fixed 12-08: section 5b. The reading above was wrong: no replay
  in the bench joined mid-motion.**
- On the hardware twin the adaptive lead learned 55-64 ms per joint (from 77-80), over ~800-2000 clean samples each. Each scene started from the profile values, because three_twin gives every run its own temporary `ROPLAY_DATA`.
  The twin's measured-response model lags less than the real arm at speed. On the robot it should settle near the
  fitted 78 ms, and above 1.2 rad/s the speed table adds to it.

How it looks (`docs/research/dynamic_speed_1208/`): the same rehearsal rendered at NEAR (`pick_near.mp4`, contact
sheet `sheet_near.png`) and operator-only with link 0.5 (`pick_operator_link0.5.mp4`, `sheet_operator.png`). Both
come from `scripts/render_rehearsal.py` on the 12-05 voice_1533 cube, played at 1×. The path is the same. The reach
and the way home are clearly quicker, and the hand still slows into the pre-grasp and the grasp. The rehearsal (start
to home) takes ~22 s against ~36 s at NEAR. In both renders the drop misses the bin ("too close ... at
discard:carry"; "missed the bin"). That failure happens the same way on an unmodified g2-runtime copy, so it comes
from the render harness's own scene and start pose, not from this change.

## 5b. Per-tick accel spikes: causes and fixes (12-08, twin only)

Branch `accel-spike-fix` (from `g2-runtime` 5939ec1, then e72e3e9 merged in). No robot was contacted.

**How it was found.** `three_twin` with every commanded tick the hardware twin's GDK received tagged with its source:
`timing.stream` (with its class per tick), `skills._replay` (lead-in / hold / body, `replay` or `replay_from`),
lookahead (warp / preroll), RealG2's join, gate hold / rejoin, Servo clipping, and a stack for anything else. Every
tick above the limit (+10 %) was traced to one mechanism. A second probe re-timed every `time_path` call of a run
(rehearsals and real-arm mirror) and checked each tick against its class. Scripts: the session's scratch
`spike_probe.py`, `tp_harvest.py`; the paths are kept as `data/bench/twin_pick_paths_1208.npz`.

| what the probe showed | mechanism | where | fix |
|---|---|---|---|
| operator demo_table 3: **16.0 rad/s²**, joint 5 from 0.19 rad/s to 0.03 in one tick, in a recovery's lift (after a failed pick) | `cartesian.move_tcp`'s fallback (the line couldn't be rehearsed) streamed the IK's steps tick by tick; a step the IK's limits cut short stopped the joint dead | `roplay/motion/cartesian.py` | the IK's steps are collected first (each still checked by the IK's limits) and streamed as one timed path (`servo_path`: class, TCP speed caps, accel) |
| NEAR demo_table 4: 2.8 rad/s² (against 0.5); operator demo_table 4: 4.6 | a rehearsed replay projected every sample 2 mrad inside the joint ranges (`project_to_safe`'s default), but `timing.stream` had kept the rehearsal's commands only 0.1 mrad inside: the wrist (joint 7) the rehearsal ran up to its range stopped in one tick at 1.4989 | `skills._replay` | a timed segment (the rehearsal's own commands) is projected with `timing.CLIP_HAIR` (0.1 mrad), the same hair `stream` clips with; measured (untimed) recordings keep the 2 mrad |
| operator: 2.2-2.45 rad/s² at transit, up to 1.68× the approach accel; approach 0.434 rad/s planned (0.38) | `timing.time_path`: TOPP-RA solves on a lightly smoothed shape; the 0.25 s moving average then turns the polyline's corners and averages the faster class into the slower one's first / last ~0.12 s | `roplay/motion/timing.py` | (a) each class's speed and accel reach past its segments by `jerk_time × class speed` of path (`_class_on_grid`); (b) every tick is checked against its class; where one is over by r, the path speed around it (the stretch its average spans) comes down by r (speed) or √r (accel) and TOPP-RA runs again (≤ 4 times); (c) the backstop then slows the move uniformly until no tick is over its class by more than CLASS_TOL (2 %), as it already did for the cap and the link limit |
| operator: led ticks at 1.2-1.6 rad/s² inside approach stretches (class 1.0) | the lookahead's warp was allowed the fastest class's accel (2.0) on every tick | `arm_lookahead.advance`, `timing.lookahead` | a led tick may accelerate at most as hard as the plan itself within the lead + 2 ticks, or the slowest class's accel (the floor `timing.lookahead` passes); stricter only: a stream that fails goes preroll, or un-led |
| (not seen in the bench; found in the code) a unit test reaches 28 rad/s² | `skills._replay`'s `replay_from`: the lead-in arrives at rest on a sample where the rehearsal was moving | `skills._replay` | joined mid-motion, the same samples are timed again (`stream_joint_path`), as an untimed recording already was |

Not changed: safety.py, motion_gate.py, real_g2.py, speed_cap.py, g2common's Servo, the tube, the gate, the self-body
check, the person rule, every limit, `ROPLAY_VEL_FF` (off), `enable_low_latency` (never). RealG2's join, gate holds /
rejoins and Servo clipping produced no tick over the limit in the bench.

**Twin before / after** (`scripts/analysis/dynamic_speed_twin.py`, the kept 12-06 scenes, cube_right + demo_table
seeds 0-4; operator-only with the twin-only link limit 0.5 m/s via `--operator-link 0.5`; the profile's
`operator_link_speed_m_s` stays null; `results/dynamic_speed_accel/`; before = `results/dynamic_speed/`):

| | three in a row | in the bin | motion | commanded peak accel (GDK, any tick) | per class peak speed / accel (timed streams) | tube max |
|---|---|---|---|---|---|---|
| NEAR before | 8/10 | 28/30 | 800.6 s | 2.81 rad/s² (limit 0.5) | transit 0.285 / -, approach 0.285 / - | 9.5 mrad |
| NEAR after | 8/10 | 28/30 | 803.8 s (+0.4 %) | **0.52** | transit 0.285 / 0.509, approach 0.285 / 0.510 | 9.5 mrad |
| operator before | 8/10 | 28/30 | 441.2 s | 16.03 (transit 2.0) | transit 0.95 / -, approach **0.466** / - | 22.6 mrad |
| operator after | 8/10 | 28/30 | 452.2 s (+2.5 %) | **2.03** | transit 0.950 / 2.039, approach **0.380** / 1.020 | 21.2 mrad |

(Before, the class accels weren't measured per class; the GDK peaks were 2.3-16 at operator and 0.57-2.81 at NEAR,
every run.) The time it costs is the honest price of the limits: the approach no longer borrows transit speed and the
corners no longer borrow accel. Contact (the lift probe, off by default) didn't run.

Tests: `tests/test_class_accel.py` (20, quick): every tick of four class layouts at both modes and of bent paths within
its class; `_class_on_grid`; the twin picks' own paths (74 `time_path` calls of demo_table 3 operator and demo_table 4
NEAR, re-timed without the link limit) within their classes; the replay at a joint's range and the replay joined
mid-motion (each fails on the old code: 4.6 and 28 rad/s²); move_tcp's fallback with an IK that stops dead half way;
the lead keeping the approach accel (fails on the old advance: 1.16 rad/s² deep in approach).
`tests/fixtures/rehearsal_1205_golden.json` regenerated: the same verdicts, grips, drops and stages; the rehearsals
run 0-0.3 s longer (traj 1-7 samples more), and their clearances moved by tenths of a mm.

Unverified: the real arm (nothing ran on it); the move_tcp fallback's new timing on the robot (it only runs when a line
can't be rehearsed, in recovery); whether the vendor's joint limits (GDK, minus 35 mrad in the Servo) are narrower than
the profile's safe ranges anywhere a replay now goes to 0.1 mrad of them (the Servo would clip there, as it already
did for every non-replayed stream).

## 6. The lookahead lead: from settings, adapted online (`roplay/runtime/g2/lead_adapt.py`)

Profile `lookahead:` block:
- `lead_s: 0.078` (the 12-08 shared fit), `lead_per_joint_s` (right joints 1 / 2 / 4: 77 / 80 / 77 ms), others start
  at `lead_s`;
- `lead_by_speed: [[0, 0.078], [1.2, 0.078], [1.4, 0.100], [2.0, 0.100]]`: the lead's shape over the stream's peak
  speed (~78 ms up to ~1.2 rad/s, ~100 ms at 1.4-1.8; stop_test_20261208_085746 / _094420, arm_lookahead.md). Used
  as a factor, table(v) ÷ table(0), on each joint's base;
- `bounds_s: [0.030, 0.150]` (code: `arm_lookahead.TAU_MAX` 0.15 s caps it too);
- `adapt: true`, `adapt_rate: 0.02`, `adapt_min_speed_rad_s: 0.2`.

Online: RealG2 (lookahead on) feeds `LeadEstimator.observe` in each tick's slack, after the command went out. A tick
counts only when it is **clean**: the joint commanded faster than 0.2 rad/s at a steady speed (its step within 5 % of
the last one), and no hold or pause, no RESUME ease-in, no Servo clip, no contact-watch flag. For a clean tick, the
lag over the commanded speed is that tick's delay. Divided by the speed factor, it is one sample of the joint's
base, and an EMA (2 % per sample) moves the base toward it, clamped to the bounds. A change of more than 1 ms is
logged (`[lead] idx64_arm_r_joint4: 78.0 -> 79.1 ms (230 samples)`). At each end_servo the bases are written to
`$ROPLAY_DATA/lookahead_lead.json` per embodiment, and the next session starts from there. The receipt's
`lookahead.lead` says where the lead came from and how many samples it has. `ROPLAY_LEAD_FREEZE=1`, or
`lookahead.adapt: false`, uses the profile values and reads and writes nothing: the A/B switch. The uniform mode
uses the median of the stream's joints' leads (each command stays a pose on the plan). The `joint` mode uses each
joint's own.

**Adaptation never changes a limit.** A lead only shifts a planned stream in time. `arm_lookahead.advance` still
checks every led tick against the cap in force, the accel limit (12-08: the plan's own accel within the lead + 2 ticks, at least the slowest class's accel) and the link
limit. A stream that fails goes out un-led, as before. Tests (`tests/test_dynamic_speed.py`): it converges to a
simulated arm's 60 ms and 100 ms delay (±4 ms) and persists, ignores unclean / slow / accelerating ticks, stays
inside the bounds under absurd lags either way, and the freeze switch gives the profile values and writes nothing.
`ROPLAY_VEL_FF` is not part of any of it (the 12-08 A/B showed it has no effect).
Cost on the Thor: one extra GDK joint read per tick in the slack while lookahead is on and not frozen. With the
contact watch also on, that makes two reads. Watch `servo_gaps` in the receipt. If it eats the slack,
freeze it (`ROPLAY_LEAD_FREEZE=1`).

## 7. Robot-day steps (in order; nothing here was run)

0. Deploy as usual, then check the profile: `grep -A3 operator_link configs/robots/agibot_g2_omnipicker.yaml`. It
   ships **unset**, and the flag refuses without it.
1. **Baseline at NEAR, no flags**, one pick (as every run today). The receipt should show `speed_mode: near`,
   `speed_cap_rad_s: 0.3`, `link_speed_m_s: 0.25`. It must behave exactly as 12-08 did.
2. **The user sets `speed_caps.operator_link_speed_m_s`** in the profile (the twin numbers in section 5 show what
   each value buys; nothing here picks it). The class speeds can also be lowered there for the first try
   (e.g. transit 0.6).
3. Re-capture the scene (fresh frame before every real attempt). Then **first pick at the class speeds**, the
   operator at the e-stop, nobody else within reach:
   `ROPLAY_OPERATOR_ONLY=1 <the usual pick / voice session command>`. Look for the `!!! OPERATOR-ONLY SPEED` line,
   `[servo] OPERATOR-ONLY: this stream's step cap is 1.00 rad/s`, and `[real] lookahead on by default (uniform, lead 78 ms)`.
   The rehearsal on the Thor runs under the same flag (same process), so the replay is what was rehearsed.
4. Compare with step 1 from the receipts: per-item time, `top_speed_rad_s`, `tube_max_mrad` (must stay well under
   100), `stops`, `violations` (none), `lookahead.lead` (samples, learned ms), `servo_gaps` p99. And watch it: is
   it fast in the open and slow at the item?
5. Lead A/B (optional): the same pick with `ROPLAY_LEAD_FREEZE=1`, then without it. Compare `tube_max_mrad` and
   `plan_gap_max_mrad`. Check `$ROPLAY_DATA/lookahead_lead.json` for the learned leads.
6. If anything looks wrong, drop the flag (the next RealG2 is NEAR again; a Servo whose flag disappears is back at
   0.3 on its next tick) or lower the class speeds in the profile.

## 8. Risks
- **The operator flag is a promise a person makes.** Nothing checks that only the operator is near. It stays an
  explicit, logged, default-off switch for that reason, and its link limit is the user's number.
- **No real run at class speeds through a whole pick yet.** The stop tests and the lookahead A/B were single-joint
  sines. A whole pick moves 7 joints and the torso at once, with the gripper loaded. Step 3 is the first test of
  that.
- **Approach blending.** For ~0.12 s after a transit→approach boundary the blended speed can sit slightly above the
  approach speed (always under the robot cap and the link limit). Raise `approach_dist_m` if the arm arrives at the
  pre-grasp too fast.
- **CLEAR now means 1.0 rad/s** for any governor built from the profile (ping pong's rig is pinned to 0.3). The
  separation radius grows with it, so the person watch must see further before it allows CLEAR.
- **A rehearsal made under the flag and replayed without it** fails the replay's step check, and the replay is
  re-timed at NEAR. That is safe but slower, and it isn't the same timing as the rehearsal (the tube is a path tube,
  so it still holds).
- **Lead adaptation on the Thor** adds one joint read per tick in the slack. It is freezable, and it is never
  allowed to change a limit.
- **Single-tick acceleration spikes grow with speed.** The twin saw p99 2.0 rad/s² but single ticks of 2.3-4.6
  rad/s², and once 16 rad/s² (section 5). At NEAR it is the known 2-3 rad/s² spike. I think it comes from a replay
  joining a rehearsed segment mid-motion. That is not verified; fix or confirm it before whole picks at 1.0.
- **Twin ≠ robot at speed.** The bench's hardware twin uses the arm response measured at ≤ 0.35 rad/s. Its tube
  (22.6 mrad) and learned lead (55-64 ms) at 1.0 rad/s are model numbers. The robot's receipts in step 4 are the
  real ones.
