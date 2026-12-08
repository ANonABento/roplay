# Command lookahead for the real arm's tracking lag (12-08, twin + offline only)

No robot was contacted. Everything here is offline fits of the 12-08 records and the twin. Switch:
`ROPLAY_LOOKAHEAD` (default **off**). Branch `arm-lookahead` (from `g2-runtime` dd477a9).

**The short version**
- The real right arm trails its command by **77-80 ms at low frequency** on joints 1, 2 and 4, the same
  for each joint to within the fits' noise. The 12-08 stop tests agree (a shared fit gives 75-81 ms). Above
  ~1.2 rad/s the measured lag grows past the linear model: about 100 ms of effective delay at 1.4-1.6 rad/s.
- Lookahead sends a planned stream 78 ms (8 ticks) ahead of its plan. On the twin with the fitted response,
  the arm's distance from the plan **at the same tick** drops 3-4x on the MuJoCo hardware twin and 10-60x on
  the linear fits. Example: the swing at 2.0 rad/s goes from 118 to 33 mrad (twin) and from 144 to 18 mrad
  (stop-test fit). One whole real pick replay, through RealG2 on twin hardware at 0.3 rad/s, goes from
  20.3 to 6.1 mrad.
- **What it does and does not change physically.** Every time-optimal move (timing.stream, the rehearsal's
  own replays) already runs at its speed and acceleration limits. You can't command such a move earlier
  without either moving faster than the plan or starting sooner. So inside the limits the lead is a
  **pre-roll**: each stream is sent exactly as planned, and the plan's clock starts 8 ticks later. The stream
  then holds its end point for those 8 ticks. Stage marks, the tube's plan check and the next action all go
  by that clock, so they happen when the arm is actually there. The arm's spatial path is the same.
- **The arm does not leave the path at speed, it trails along it.** On the twin, the arm's distance from the
  planned path (nearest planned pose, worst joint, which is what the nearest-pose tube measures) stays at
  **≤ 13 mrad up to 2.0 rad/s** with or without lookahead. That is about 1/10 of the 118 mrad time-indexed
  lag. The ramp check's "lag ≤ half the tube" rule compares the arm with its command at the same instant, so
  it counts lag *along* the path as distance *from* the path. Lookahead makes that time-indexed number small
  (`lag_plan`), and `speed_ramp_check.py --lag-vs-plan` lets the rule use it. Whether to use that flag is
  the user's call. It is off by default and nothing was loosened.
- The robot A/B: stop tests at 1.0 and 1.5 with and without `--lookahead --track`, plus one real pick each
  way (the commands are at the end of this doc).

## 1. Fits (scripts/analysis/arm_lag_fit.py, now with file arguments)

```
.venv/bin/python scripts/analysis/arm_lag_fit.py --resp /Users/bentomac/roplay/data/robot/a1/arm_resp_20261208.npz \
    --stops data/robot/a1/stop_test_20261208_*.json --out docs/research/arm_lag_fit_1208.json
```

### arm_resp_20261208.npz: right joints 1, 2, 4 (hold, ±0.04 rad sines at 4 s and 2 s, a 0.03 rad step, ≤ 0.35 rad/s)

Models (fitted on the logged command, simulated at 1 kHz):
- FO+D: `tau q' = c(t-d) - q`
- SO+D: `q'' = wn²(c(t-d) - q) - 2ζwn q'`

The low-frequency lag is `d + 2ζ/wn`.

| joint | SO wn rad/s | ζ | dead ms | **low-freq lag ms** | SO RMS mrad | explained | FO tau / dead ms | 11-28 lag ms |
|---|---|---|---|---|---|---|---|---|
| r1 | 25.5 | 0.66 | 25.8 | **77** | 1.03 | 0.970 | 18.7 / 59.6 | 80 |
| r2 | 26.5 | 0.65 | 31.5 | **80** | 0.88 | 0.974 | 18.9 / 62.7 | 86 |
| r4 | 48.6 | 0.65 | 50.2 | **77** | 1.12 | 0.965 | 9.0 / 68.3 | 78 |

The same shape as on 11-28: a dead time plus a lightly damped joint, explaining 97 % of the tracking error.
Joints 1, 2 and 4 moved 3-6 ms since 11-28. The spread between joints (77-80 ms) is no larger than that, so
the default lead is **one shared 78 ms** (`TAU_UNIFORM`). The per-joint table (`TAU_FIT`: r1/r2/r4 from
12-08, the other joints from 11-28) is available as `ROPLAY_LOOKAHEAD=joint`.

### The stop tests (12-08, joints 1+2+4 at 0.3, then joints 1+4 at 0.5 / 0.75 / 1.0 / 1.5 / 2.0, ±0.15 rad)

Each stop's `lag` (worst joint, command minus arm, at the hold) is compared with the interval the models give
at that commanded speed. A stop at a given speed can land on the swing's speeding-up or slowing-down half, so
each model gives a range rather than one value. `docs/research/arm_lag_fit_1208.json` has every row.

| cap | stops at ≥ 0.2 rad/s: speed → lag (mrad) | per-joint 12-08 fits' interval | lag / speed |
|---|---|---|---|
| 0.3 | 0.21-0.25 → 14-21 | 15-20 | 69-92 ms |
| 0.5 | 0.29-0.40 → 20-27 | 19-32 | 66-71 ms |
| 0.75 | 0.21-0.62 → 11-41 | 9-48 | 55-66 ms |
| 1.0 | 0.28-0.80 → 25-59 | 10-65 | 63-88 ms |
| 1.5 | 0.44-1.21 → 21-94 | 8-98 | 47-100 ms |
| 2.0 | 1.00-1.56 → 84-147 | 31-131 | 63-123 ms |

- Up to 1.5 rad/s the bench fits (made at ≤ 0.35 rad/s and ±0.04 rad) hold the measured stop lags to
  within a few mrad (a few 0.3 stops lag 2-5 mrad more, a few 0.5 / 0.75 stops 1-4 mrad less). At 2.0,
  three stops at 1.40-1.45 rad/s lagged 145-147 mrad against a model maximum of 129-130. **The real arm
  lags more than the linear model at the top speed** (about 100 ms effective delay against about 80).
- One shared SO+D fitted to all stops at ≥ 0.2 rad/s: **wn 18, ζ 0.60, dead 10 ms → 77 ms at low
  frequency**, missing the measured lags by 4.1 ms RMS. The per-joint fits miss by 4.8-6.3 ms. The next-best
  shared fits all land at 75-81 ms. In the twin study below this "stop fit" is the model closest to the
  real arm at high speed.

## 2. Design (roplay/runtime/g2/arm_lookahead.py; RealG2, timing.stream, the rehearsed replay)

- **Switch:** `ROPLAY_LOOKAHEAD` = unset / `0` (off, the default) / `1` (78 ms on every arm joint) /
  `joint` (the per-joint fits) / a number of seconds (≤ 0.15). RealG2 reads it once at start and refuses a
  bad value before it takes the motion lock. Joints outside the arms (torso, head) get no lead. The twin
  (SimRobot) never reads it, so the rehearsal can't be affected.
- **Where:** `timing.stream` (every timed move) and `SimSkills._replay` (the rehearsal's own reach / carry /
  retreat / back-off commands). Both stream a stream that is known in full before the first tick. With the
  switch on, they call `timing.lookahead(robot, names, samples, lim)`, which calls `arm_lookahead.advance`.
  Live loops (cartesian.py's servo loop, `move_joints`, the speed-cap Retimer, the rally) are not changed.
- **`advance(Q, dt, tau, cap_step, acc_step, link)` → (C, P, info).** C is what to send and P is the plan at
  the same tick. Plan sample k is tick `k + preroll`. It tries these in order:
  1. **warp:** the lead fades in over 0.25-2 s (a smoothstep of the time warp), and back out before an end
     that isn't at rest. The stream keeps its length. This only works where the plan has speed and accel
     room, because the command briefly runs faster than the plan while the lead grows.
  2. **pre-roll** (a move from rest to rest): the commands start `ceil(tau/dt)` = 8 ticks before the plan.
     Each joint is a pure time shift of its own samples, so the steps and the changes of step are the plan's
     own. The commands then hold the end point for the last 8 ticks.
  3. **as planned** (no lead), logged with the reason.

  Whatever it picks, every tick of C is checked:
  - per joint, no step over the plan's fastest step or the cap in force (`current_cap`);
  - no change of step over the larger of the plan's own and the timing's accel limit;
  - every value inside the plan's own range per joint, so the goal is never overshot;
  - the last command exactly the plan's end;
  - every link point under the link limit in force (`timing.link_for`, NEAR's 0.25 m/s).

  Each stream logs a `lookahead` entry (mode, pre-roll, reason).
- **RealG2.servo(names, positions, plan=None):** every existing check runs on `positions`, the command
  actually sent: the range, the speed rule on the requested step, the link-point rule and the tube. The tube
  **also** checks `plan`, so it is never looser. `TUBE_RAD` and its 100 mrad are unchanged. Pauses and
  STOP are untouched: the Servo still holds where the arm is, and a resume rejoins the sent path as before.
  The receipt gains a `lookahead` block (ticks, largest command-minus-plan) only when the switch is on, so a
  run with it off has the same receipt as before.
- **g2common.Servo:** one logging-only attribute, `plan`. When a caller sets it, a hold also records
  `lag_plan` (the arm behind the plan) next to `lag`. The hold itself is unchanged.
- **stop_test.py `--lookahead [1|joint|s]`:**
  - The swing is sent its lead early (`arm_lookahead.sine_command`). The lead fades in over 2 s after the
    1 s ease-in, so the command never jumps.
  - The command's peak speed is computed on a 1 ms grid before anything moves, and the test refuses to run
    above the cap. At the default swing the peak is 1.06 x the plan's peak, still below the cap because the
    swing peaks at 5/6 of it.
  - Each hold records `lag_plan`.
  - `--track` reads the joints every second tick, in the tick's slack. It writes `track`: arm vs plan and
    arm vs command, max / RMS, over the steady swing and outside holds. It also writes the samples to
    `stop_test_<time>_trace.json`.
  - Without the flags the swing code path is the original one, line for line.
- **speed_ramp_check.py `--lag-vs-plan`** (default off): the "trailed by > half the tube" rule reads
  `lag_plan` instead of `lag`. Every other rule (travel, halt time, scaling, braking) keeps `lag`, the arm's
  real physics behind what was sent. The summary prints both maxima when they are present.
- **Model-inverse feedforward (not used).** Sending `p(t+d) + (2ζ/wn)p'(t+d) + p''/wn²` cancels the model
  exactly only if the model is exact. With the two models that fit the real arm (bench j1, stop fit), using
  one model's inverse while the other is the real arm is no better than the plain 78 ms shift. On the swing
  at 2.0 rad/s, arm vs plan max:

  | command | bench-j1 arm | stop-fit arm |
  |---|---|---|
  | 78 ms shift | 4.8 mrad | 18.3 mrad |
  | bench-j1 inverse | 0.6 mrad | 13.0 mrad |
  | stop-fit inverse | 13.7 mrad | 0.7 mrad |

  The inverse is also not a time shift of the plan: it adds the acceleration of the plan to the command and
  steps past the goal, so the limit checks would no longer hold by construction. Not clearly better, so
  not built.

## 3. Twin: before / after (scripts/analysis/arm_lookahead_twin.py → docs/research/arm_lookahead_twin.json)

Three arms were each fed the same 100 Hz command streams:
- **twin:** the MuJoCo hardware twin, `SimRobot.use_measured_arm_response()`: the 11-28 per-joint dead time
  and controller D term, gravity and inertia included. It runs at a study cap (twin-only CLEAR cap and a
  stub governor, so SimRobot's own per-tick speed rule runs at that cap).
- **so:** the 12-08 per-joint SO+D fits.
- **stop fit:** the shared SO+D fitted to the 12-08 stop tests. This is the closest to the real arm's lag at
  1.5-2.0 rad/s.

Columns:
- "vs plan" is the arm minus the plan at the same tick, worst joint, max.
- "path" is the arm's distance from the planned path (nearest planned pose, worst joint).
- "lookahead off" is today's stream.

### The stop test's swing (joints 1+4, ±0.15 rad, peak 5/6 of the cap; steady part)

| cap | twin vs plan off → on | so off → on | stop fit off → on | path (twin / so / stop fit), off ≈ on | cmd peak (plan) rad/s |
|---|---|---|---|---|---|
| 0.3 | 16.7 → **3.3** | 19.3 → 0.2 | 19.3 → 0.4 | 0.7 / 0.4 / 0.4 | 0.264 (0.250) |
| 0.75 | 40.5 → **10.4** | 48.4 → 0.6 | 49.2 → 2.0 | 1.8 / 0.4 / 2.0 | 0.660 (0.625) |
| 1.0 | 54.4 → **14.6** | 64.7 → 0.7 | 66.8 → 3.6 | 3.0 / 0.7 / 3.2 | 0.879 (0.833) |
| 1.5 | 84.8 → **23.1** | 97.7 → 2.0 | 104.5 → 9.1 | 7.6 / 1.3 / 5.5 | 1.321 (1.250) |
| 2.0 | 117.8 → **33.3** | 130.6 → 4.8 | 143.9 → 18.3 | 13.0 / 2.8 / 4.8 | 1.763 (1.666) |

Measured on the real arm at 2.0 rad/s: up to 147 mrad. The stop fit (144) is the closest; the twin (118)
lags less than the real arm at speed.

### Planned moves: the live4 rehearsal's reach and carry (right arm, 7 joints), re-timed at the cap (accel 2 x cap rad/s²)

All of these went out as a pre-roll (+8 ticks).

| cap | move (s, peak rad/s) | twin vs plan off → on | so off → on | twin path off / on | arm overshoot past the goal off / on (twin) | arm within 2 mrad of the goal, ms after the stream starts, off / on (twin) |
|---|---|---|---|---|---|---|
| 0.75 | reach (2.95, 0.71) | 39.4 → 16.4 | 55.1 → 1.3 | 4.4 / 4.2 | 0 / 0 | 2950 / 2960 |
| 0.75 | carry (2.79, 0.70) | 45.5 → 15.5 | 53.9 → 1.7 | 4.8 / 4.8 | 1.3 / 1.3 | 2770 / 2780 |
| 1.0 | reach (2.45, 0.95) | 52.1 → 22.1 | 73.5 → 1.6 | 5.2 / 5.2 | 0 / 0 | 2470 / 2470 |
| 1.0 | carry (2.41, 0.81) | 51.8 → 18.2 | 62.8 → 2.0 | 5.7 / 5.6 | 2.9 / 2.9 | 2490 / 2490 |
| 1.5 | reach (1.96, 1.43) | 77.8 → 33.8 | 110.3 → 2.0 | 7.2 / 7.2 | 0 / 0 | 2040 / 2040 |
| 1.5 | carry (2.01, 0.96) | 62.3 → 21.7 | 74.7 → 2.7 | 6.9 / 6.8 | 5.4 / 5.4 | 2120 / 2120 |
| 2.0 | reach (1.70, 1.84) | 100.6 → 43.3 | 142.4 → 2.3 | 9.2 / 9.1 | 0 / 0 | 1800 / 1800 |
| 2.0 | carry (1.78, 1.08) | 71.3 → 24.6 | 84.2 → 3.2 | 8.0 / 7.9 | 7.1 / 7.1 | 1910 / 1910 |

- Commanded past the goal: 0.00-0.06 mrad with lookahead. That is the plan's own (time_path's smoothing),
  and the same with it off. The arm's overshoot is unchanged, because the commands are the same samples.
- The arm reaches the goal at the same moment after the stream starts. Relative to the plan's end it arrives
  80 ms earlier, because the plan's clock now starts 8 ticks later. The next action waits those 8 ticks.
- The twin keeps 16-43 mrad against the plan with lookahead. Its response at speed is not a pure 78 ms
  delay: the 11-28 dead time and D term in MuJoCo with gravity and inertia, wrists included. The linear
  fits keep 1-3 mrad.

### One whole real pick replay (live4 can, RealG2 on twin hardware, the real 0.3 rad/s cap, tube on)

The real streaming path end to end: rehearsal; then RealG2 over a SimRobot with the measured arm response
(the `test_a1` harness, with the Servo's tick pacing at one 10 ms physics tick per command); the rehearsal's
own reach / carry / retreat replayed; the 100 mrad tube on.

| | off | on |
|---|---|---|
| pick + drop | done, can in the bin, grip r:side10~ | same |
| arm vs plan, same tick: max / RMS | 20.3 / 13.8 mrad | **6.1 / 3.8 mrad** |
| arm vs what was sent: max | 20.3 mrad | 20.3 mrad (the same physics) |
| the measured arm's tube distance (nearest rehearsed pose) | 6.2 mrad | 5.8 mrad |
| tube max, commands (+ plan) | 7.1 mrad | 7.1 mrad |
| receipt | ok, no violations, top speed 0.285 rad/s (requested and sent) | same |
| lookahead per stream | - | 3 warped (replays with room), 3 pre-rolled |
| twin time for the whole pick | 26.63 s | 26.86 s (+0.23 s: the pre-rolls) |

### Unchanged with the switch off (and the twin even with it on)

- `tests/test_rehearsal_speed.py::test_recorded_looks_rehearse_exactly_as_before` (the 12-05 golden looks):
  5 passed **with `ROPLAY_LOOKAHEAD=1` set**. The twin never reads the switch.
- `tests/test_three_in_a_row.py` (the demo-1 bench): 8 passed.
- `tests/test_sim_skills.py`: the 1 test outside the burger / fries / burnout runs passed; those 6 heavier
  ones were not run.
- `tests/test_real_g2.py`, `tests/test_stop_test_ramp.py`, `tests/test_motion_timing.py` and
  `tests/test_console_ramp.py`: 55 passed.
- RealG2 on the twin with the switch **on**: `tests/test_a1.py::test_realg2_on_the_twin_plans_and_lands_like_the_rehearsal`
  (live4, cube_1205, cube_left_1305) and `tests/test_voice_real_on_twin.py`: 4 passed. That covers the
  receipt ok, the speed rule, the tube under 100 mrad, the replays as timed, and the can in the bin.
- New `tests/test_arm_lookahead.py` (29 tests):
  - Off: RealG2 sends what the plain loop sent, bit for bit.
  - On: the arm is within 0.35 x the off error of its plan.
  - Every limit is held: per-joint step, change of step, cap, link point.
  - The goal is never passed, and the stream ends on it.
  - A pause holds where the arm is (with and without lookahead), then rejoins.
  - The tube refuses a command whose plan pose is off the path.
  - Stage marks fire on the plan's tick.
  - stop_test `--lookahead --track` runs under the cap and records `lag_plan` and `track`. Without the flags
    its JSON is as before.
  - The ramp check's `--lag-vs-plan` changes only the tube rule.

## 4. On the robot: the A/B (the user and the orchestrator; nothing here was run)

The ramp rules are those of runbook section M:
- console driving (dead-man), the hardware E-stop in hand, console STOP in reach;
- the workspace EMPTY to the step's clear radius;
- `RAMP <cap> EMPTY` typed at the Thor.

Before starting, put this branch's `roplay/runtime/g2` on the Thor (`stop_test.py`, `arm_lookahead.py` and
`g2common.py`, plus `real_g2.py` and `roplay/motion/timing.py` / `roplay/sim/skills.py` for the pick).

**Stop tests: joints 1 + 4, ±0.15 rad, A = as today, B = lookahead.** Each run is one swing with 5 pauses
and a STOP.

```bash
cd ~/roplay_git/roplay/runtime/g2 && source ~/app/env.sh ~/app
python3 stop_test.py --ramp --cap 1.0 --joints 1,4 --amp 0.15 --track               # A  (type RAMP 1.00 EMPTY)
python3 stop_test.py --ramp --cap 1.0 --joints 1,4 --amp 0.15 --track --lookahead   # B  (type RAMP 1.00 EMPTY)
python3 stop_test.py --ramp --cap 1.5 --joints 1,4 --amp 0.15 --track               # A  (type RAMP 1.50 EMPTY)
python3 stop_test.py --ramp --cap 1.5 --joints 1,4 --amp 0.15 --track --lookahead   # B  (type RAMP 1.50 EMPTY)
```

B prints `LOOKAHEAD 1: leads [78, 78] ms; command peak ...` before it moves (0.88 at 1.0, 1.32 at 1.5),
and refuses if that peak is over the cap.

Then on the Mac, per step:

```bash
.venv/bin/python scripts/speed_ramp_check.py --cap 1.0 <A json>                  # as today
.venv/bin/python scripts/speed_ramp_check.py --cap 1.0 <B json>                  # same rules: lag vs the command
.venv/bin/python scripts/speed_ramp_check.py --cap 1.0 --lag-vs-plan <B json>    # the tube rule on lag_plan
```

What to read:
- `track.plan_max_mrad`, A against B. The twin and fits expect A at about 55-67 / 85-105 mrad (1.0 / 1.5)
  and B at about 1-15 / 2-23 mrad.
- Each stop's `lag_plan` in B.
- `track.cmd_max_mrad` and each stop's `halt_ms` / `travel_mrad`: these should be the same in A and B. It
  is the same arm, sent the same swing shifted in time. If they differ, the shift changed the physics, and
  you should stop and look.
- Pass for the lookahead: B's `lag_plan` and `plan_max_mrad` ≤ 50 mrad at 1.5, with A at 1.5 failing the
  lag rule as on 12-08 (94 mrad).

Only if 1.5 passes and the user says go: the same pair at 2.0. The linear model's residual there is
18-33 mrad, but the real arm lagged 15 % more than the model at 2.0 on 12-08.

**One real pick replay each way** (runbook step 2; a fresh eyes look before each run, never a reused one):

```bash
# Mac: $E scripts/eyes_scene.py --grab "<item>" --push   -> scene path + obj id
$B -m roplay.runtime.g2.pick_place /data/roplay/eyes/<stamp>/scene.yaml obj_N                         # rehearse
$B -u -m roplay.runtime.g2.pick_place /data/roplay/eyes/<stamp>/scene.yaml obj_N --real               # A
# a fresh look, the item back where it was:
ROPLAY_LOOKAHEAD=1 $B -u -m roplay.runtime.g2.pick_place /data/roplay/eyes/<stamp2>/scene.yaml obj_N --real   # B
```

What to read in B's `/data/roplay/a1/<time>_<item>.json`:
- `safety.ok`;
- `safety.lookahead`: ticks, and `lead_max_mrad` of about 22 at 0.3 rad/s;
- `safety.tube_max_mrad`: no higher than A's;
- no `safety_violation` entries;
- the grip result, and the run's time (about +0.08 s per pre-rolled stream).

The pick runs at today's 0.3 cap, so the expected gain is about 20 → 6 mrad against the plan. This checks
the plumbing on the real arm, not the speed. The real command isn't logged per tick, so the pick's lag drop
is measured by the stop tests, not here.

**Rollback:** unset `ROPLAY_LOOKAHEAD`, or drop `--lookahead`. Off is the default, and the streams are then
exactly today's.

## 5. Risks and what is not known

- **Above about 1.2 rad/s the real arm lags more than any linear fit.** On 12-08 it was about 100 ms
  effective at 1.4-1.6 rad/s, so a 78 ms lead leaves 20-35 mrad there. Possible causes, none measured: a rate
  limit, torque saturation on joint 1 against gravity, or a payload. A speed-dependent lead is the next step
  if B at 1.5 / 2.0 shows it. The per-joint fits exist only for r1 / r2 / r4 (12-08) and from 11-28 for the
  rest, at small amplitude.
- **Pre-roll is not free time.** Each pre-rolled stream is 80 ms longer (the commands hold the goal while the
  plan arrives). A whole pick took 0.23 s more on the twin. A stream that starts or ends moving, and has no
  speed room, is not advanced at all (logged `lookahead` with the reason).
- **The command leads the plan by up to v x 78 ms**: 22 mrad at 0.3 rad/s, 113 mrad at 1.47 rad/s. With the
  default shared lead, every command is still a pose on the planned path, so the nearest-pose tube on the
  commands is unaffected. `joint` mode (per-joint leads) puts commands off the path by up to v x 22 ms (the spread of the per-joint fits). Its
  link-point speed is checked, but it is not the default.
- **Stops are unchanged.** The Servo holds where the arm is, and the arm runs on by its in-flight commands
  as before. The stop happens about one lag further along the plan than today, because the arm *is* further
  along: it is where the plan says.
- **The ramp rule.** Using `--lag-vs-plan` changes what "lag ≤ half the tube" means: from "behind what was
  sent" to "behind the plan". That is the user's decision. The twin says the arm's distance from the path
  (what the tube is about) is ≤ 13 mrad at 2.0 rad/s either way.
- **The twin study's caps above 0.3 are twin-only** (a CLEAR cap in a profile copy and a stub governor).
  Nothing in the profile, `speed_cap.py`, `safety.py`, `motion_gate.py`, the gate margins, the tube or the
  0.3 `control:` cap was changed.
- `MeasuredRecorder` wraps `servo(names, positions)` on robots without an `on_slack` hook (the twin). The
  lookahead never runs there: only RealG2 has the switch, and RealG2 has the hook.
- Not run: the 6 heavier `test_sim_skills.py` runs, and the full test suite (the related sets above only).

## Files

- `roplay/runtime/g2/arm_lookahead.py`: the switch, the fitted leads, `advance`, the stop test's swing. Pure
  Python, plus numpy for `advance`; it sits next to g2common and is added to the deploy check's compile list.
- `roplay/runtime/g2/real_g2.py`: `servo(..., plan=)`, the receipt's `lookahead` block.
- `roplay/runtime/g2/g2common.py`: `Servo.plan` → `lag_plan` (logging only).
- `roplay/motion/timing.py`: `lookahead()`; `stream` sends C with plan P, and marks go by P.
- `roplay/sim/skills.py`: `_replay` builds its ticks first, then streams them (unchanged when off).
- `roplay/runtime/g2/stop_test.py`: `--lookahead`, `--track`.
- `scripts/speed_ramp_check.py`: `--lag-vs-plan`.
- `scripts/analysis/arm_lag_fit.py`: `--resp` / `--stops` / `--out`.
- `scripts/analysis/arm_lookahead_twin.py`: this study.
- `docs/research/arm_lag_fit_1208.json` and `docs/research/arm_lookahead_twin.json`: the numbers.
- `tests/test_arm_lookahead.py`.
