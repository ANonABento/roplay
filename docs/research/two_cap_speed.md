# Two-cap joint speed (NEAR / CLEAR), twin only — 2026-12-06

Branch `two-cap-speed` (from g2-runtime `f6ddca5`). Nothing here ran on a robot; nothing contacts hardware.
Opt-in and conservative: both caps 0.3 rad/s, so no robot runs faster than before. Since the 12-06
follow-ups (next section) NEAR also keeps every link point under 0.25 m/s, and the ping-pong rig attaches a
governor (at one cap: no change).

## 12-06: the stop model uses the measured stops (conservative only)

The lag fit (`arm_lag_fit.md`) found the real stops averaged **0.9-2.5 rad/s² over the whole stop**: the arm
runs on by its lag, then brakes at peaks of 3.6-4.8 rad/s². The stop model assumed lag + braking at 5.0. Two
quantities that were one number are now kept apart (`speed_caps`, with provenance):

- **What the separation assumes** (`StopModel`, the larger of two): lag (0.075 s) + braking at
  `stop_brake_rad_s2: 3.6` (the lowest measured peak), or an even `stop_even_decel_rad_s2: 1.0` over the
  whole stop. From the 12-02 stop test and 11-30 pauses (stops at <= 0.25 rad/s, nothing commanded above
  0.35); robot day re-measures. The even-decel term is the larger from ~0.2 rad/s up, so it sets every
  separation below. Stop time = max(lag + v/3.6, v/1.0).
- **What the governor commands** (`envelope_decel_rad_s2: 5.0`, `SpeedGovernor.decel`): the envelope's
  slow-down rate on a CLEAR -> NEAR switch, and the rally / Retimer speed-up rate. It must stay within what the
  arm can follow (braking peaks 3.6-4.8, accel transients 3.5-5.6 seen). **Unchanged at 5.0**: lowering it
  would make the commanded speed fall later (faster for longer); the ramp's measured braking decides it.
- The robot-day ramp check (`speed_ramp_check.py`) still predicts lag + braking at the envelope's 5.0: a stop
  must brake at least as hard as the envelope commands. It is not loosened to the separation's longer stop.
- Twin what-ifs (`from_profile(brake_accel=5 / 25)`, `RallyTwin(brake_accel=)`) model a different, simulated
  arm: lag + that braking, no even-decel term, as before.
- Only the separation grew; no cap, no command, no timing changed (both caps 0.3, `control:` untouched).

| cap rad/s | stop time s (before / now) | stop dist m, worst link | S_p m | clear radius m |
|---|---|---|---|---|
| 0.3 | 0.14 / 0.30 | 0.07 / 0.10 | 0.88 / 1.17 | 1.98 / 2.27 |
| 0.5 | 0.17 / 0.50 | 0.13 / 0.27 | 1.06 / 1.71 | 2.16 / 2.81 |
| 0.75 | 0.22 / 0.75 | 0.24 / 0.60 | 1.30 / 2.50 | 2.40 / 3.60 |
| **1.0** | 0.28 / **1.00** | 0.37 / **1.07** | 1.58 / **3.43** | 2.68 / **4.53** |
| 1.5 | 0.38 / 1.50 | 0.72 / 2.41 | 2.20 / 5.69 | 3.30 / 6.79 |
| **2.0** | 0.48 / **2.00** | 1.18 / **4.28** | 2.93 / **8.48** | 4.03 / **9.58** |

What it means: a CLEAR cap of 1.0 now needs nobody within 4.5 m of the shoulder (the ping-pong watch sees
3.0 m: no CLEAR at 1.0 with it), 2.0 needs 9.6 m. The 1.0 rad/s² is a whole-stop average from stops at <=
0.25 rad/s, where the lag dominates; at speed the braking (the v² term) should dominate and the average rise
toward the peaks, so these radii are likely pessimistic. The ramp's measured stops (`measured_stops`) override
the model wherever they are worse, never where they are better; replacing 1.0 needs a reviewed profile edit
after the ramp. Test: `test_the_profile_stop_model_uses_the_measured_stops_and_only_grows_the_separation`.

## 12-06 follow-ups (approved by the user 12-06; branch from g2-runtime `5616be8`)

What changed in behaviour: **NEAR now also limits every link point to 0.25 m/s** (demo 1 and ping pong at
NEAR). The joint cap stays 0.3; the profile keeps clear = near = 0.3, so no CLEAR mode runs on any robot.

1. **Link-point speed at NEAR: on** (`speed_caps.near_link_speed_m_s: 0.25`).
   - Points: every body the commanded joints move (links, flange, camera, gripper, fingers): its origin,
     centre of mass and geom centres (`speed_cap.LinkSpeed`, FK on a private MjData of the robot's model:
     the twin's, or RealG2's mirror).
   - Planning: `roplay.motion.timing` (TOPP-RA, every demo-1 move: `stream`, the replay lead-in, the lift
     probe's `_timed_line`) adds a ds/dt cap per grid point from the link points' travel per rad of path
     (0.98 x 0.25), and the backstop stretches a move whose smoothed ticks still step a link point too far.
     `move_joints` (SimRobot, RealG2) takes the tick count that keeps it under (`link_move_ticks`). A
     rehearsed replay whose recorded steps would be too fast here is re-timed as a path. The rally glide is
     played by the `Retimer` with the link limit, `Drive.go` shortens a step (direction kept) to fit.
   - Enforcement: SimRobot and RealG2 refuse a requested step that moves any link point more than the
     limit x dt (+1 % on RealG2, as its joint rule); refused, never slowed. A new stream's first step that
     is too fast for it is joined by the existing hand-off glide (`JOIN_MAX_RAD`), like a joint jump.
   - With a governor: no link limit above NEAR; when the joint envelope reaches NEAR the link limit starts
     at 1.25 x lever x near (0.80 m/s: above anything the NEAR joint cap allows) and falls by
     decel x L / near per second to 0.25 (57 ms at 5 rad/s^2, 11 ms at 25); where it binds, the joint speed
     it leaves falls no faster than decel. Up: the reverse, before the joint envelope rises.
   - Twin what-ifs that raise the joint cap (`RallyTwin(vel_override=)`, `three_twin --twin-cap` above 0.3)
     drop the link limit: they model a faster arm, not a NEAR rule.
   - **Per-tick check cost** (FK of one step, 72-body scene model): Mac P-core mean 0.030 ms, p99 0.048;
     on the Mac's efficiency cores (`taskpolicy -c background`, a stand-in for the Thor) mean 0.060 ms,
     p99 0.13 ms (one 8 ms outlier in 2900: scheduling). In the 10 demo-1 runs RealG2's receipt shows mean
     0.022-0.033 ms per tick, max 0.1-1.0 ms (one 6.1 ms max with two other jobs on the Mac). Budget ~1 ms:
     met with room; the receipt carries `link_check_ms_mean` / `_max` so robot day measures it on the Thor.
   - **Demo 1 before / after** (the 10 scenes of the cap sweep, cube_right 0-4 + demo_table 0-4, the same kept
     scenes, `three_twin --mode after` at 0.3; before = g2-runtime `5616be8`, after = this branch):

     | | 3 in a row | in bin | arm motion, all 10 runs | refusals |
     |---|---|---|---|---|
     | before (joint cap only) | 4/10 | 22/30 | 668.2 s | 1 (cube_right 3: the known 101 mrad tube stop) |
     | after (+ link 0.25 m/s) | 4/10 | 22/30 | 668.2 s (identical per run) | the same 1, no link refusal |

     Every timed move was timed both ways in the after run: of 304 moves (192 rehearsal, 44 RealG2, 68
     lead-ins / lift-probe lines) **one** got slower, a rehearsal move by 3 ticks (30 ms); none of the
     robot's. Peak link speed of the moves as timed without the limit (demo_table 2 and 3): robot (RealG2)
     moves median 0.09 m/s, max 0.11; rehearsal moves median 0.12, p90 0.18, max 0.27. Demo 1's moves are
     bound by the 0.5 rad/s^2 acceleration and the 0.10 m/s TCP caps near the items long before 0.25 m/s
     at a link point, so the ISO limit costs it nothing today. (It will bind if `accel_rad_s2` is raised.)
2. **Stop-test override for the ramp** (`stop_test.py --ramp --cap <v>`, runbook M): `g2common.Servo.allow_ramp`
   refuses any program but `stop_test.py` run as the main program from the g2 directory, any cap above
   `Servo.RAMP_MAX_VEL` = 2.0 (a code constant), any confirmation but `RAMP <v> EMPTY` typed at a terminal,
   and a missing console dead-man (the `ROPLAY_NO_DEADMAN` opt-out doesn't count). The dead-man is then
   checked every tick (0.5 s grace after a RESUME, which forgets the heartbeat); gone -> STOP latched, arm
   held. Every Servo now clamps every tick's step to its ceiling (MAX_VEL 0.3 unless that override), so a
   `max_step` set from outside can't exceed it either. The JSON carries `speed_cap_rad_s` (+ `ramp`,
   `peak_rad_s`); the console's Ramp page already files stop tests by it. Tests:
   `tests/test_stop_test_ramp.py` (the stop test as a subprocess over a fake GDK on a pty: runs at 0.6 above
   0.3 and never above it; refused without the flag, above 2.0, piped, wrong phrase, opt-out dead-man, a copy
   elsewhere; dead-man gone mid-ramp -> STOP; in process: no other caller gets above 0.3; source check that
   only stop_test.py calls `allow_ramp`).
3. **Ping pong watch range and wiring**: `head_depth.WATCH_RADIUS` 1.6 -> 3.0 m. At 3.0 m the **net posts**
   (15 cm past each sideline, under the old filter's footprint) read as two "persons" 1.9 m from the
   shoulder: the net filter now covers the posts (`NET_POST_M`). The far-end hitter (3.45 m) stays outside.
   `robot_rig.build_rally` puts `SpeedGovernor.from_profile(prof, speed_watch(rally))` on the arm; the watch
   reads `rally.persons` each tick and covers 3.0 m all round only with both LiDARs among its sources (else
   0 = NEAR). Profile clear = near = 0.3: behaviour unchanged ("one cap"). Twin tests
   (`test_rally_rig_watch_slows_or_stops_the_arm_when_the_hitter_steps_in`, CLEAR 1.0 / 2.0, 25 rad/s^2, the
   watch on rendered head depth + LiDAR): the stand-in steps in beside the table ~1.7 m from the shoulder;
   at 1.0 during the glide the cap falls from the next tick and the glide slows on its path (measured braking
   5.2 rad/s^2); at 2.0 mid-swing a smooth stop, `person_near` (measured braking 8.5 rad/s^2, limit 27.5).
4. **Defaults kept, marked "ASSUMED until robot day"** where defined (yaml `speed_caps`, `SpeedCapSpec`,
   `Separation`, `SpeedGovernor.hold_s / stale_s`, rally `person_reach_m`): C 0.20 m, Z_d 0.10 m,
   Z_r 0.05 m, 2 s clear hold, 0.2 s stale limit, 1.1 m reach.

## What changed (12-06, first pass)

| File | Change |
|---|---|
| `roplay/robot/speed_cap.py` (new) | `StopModel`, `Separation` + `separation_m` / `clear_radius_m` (SSM), `SpeedGovernor` (the per-tick cap), `Retimer` (same path, slower), `current_cap`, `path_distance`, `link_step_fn` |
| `roplay/embodiment/profile.py`, `configs/robots/agibot_g2_omnipicker.yaml` | `control.max_joint_vel_clear_rad_s: 0.3` (must be >= the near cap; unset = the near cap) and a `speed_caps:` block (stop + separation numbers; twin assumptions until the ramp). `max_joint_vel_rad_s: 0.3` untouched |
| `roplay/robot/safety.py` | `step_violations(..., cap_rad_s=None)`: the tick's cap, never above the profile's clear cap; default = today |
| `roplay/sim/robot.py`, `roplay/runtime/g2/real_g2.py` | optional `speed_cap` (a governor, default None): the speed rule checks each step against the tick's cap, the governor updates once per tick after the command went out. RealG2 also sets the Servo's step cap to it, **still under `g2common.Servo.MAX_VEL` = 0.3** (unchanged): on the robot nothing can go above 0.3 |
| `roplay/rally/*` | the glide to ready is retimed on the cap; `Drive` / `can_swing` read the current cap; a cap drop while the arm is above NEAR = smooth stop at the braking rate, abort `person_near`; `SafetyGate.speed_watch` (rally person watch -> governor reading); `RallyTwin(clear_cap=, brake_accel=)` twin parameters |
| `scripts/speed_ramp_check.py` (new) | robot-day ramp: checks a step's stop-test JSON against the stop model, prints abort reasons or the numbers for the profile |
| `docs/robot_day_runbook.md` section M | the ramp plan |

## How it works

- **NEAR** = `control.max_joint_vel_rad_s` (0.3): the default and the fallback whenever the watch is absent,
  failed, unhealthy, stale (> `watch_stale_s` 0.2 s), can't see as far as the clear radius, or sees anything
  inside it. **CLEAR** = `control.max_joint_vel_clear_rad_s`, only after the area read positively clear for
  `clear_hold_s` (2 s). `clear == near` (committed) keeps NEAR whatever the watch says.
- **Clear radius** = `arm_reach_m` (1.10, the rally's person-reach sphere about the shoulder) + S_p, with
  S_p = v_h (T_r + T_s) + v_r T_r + S_s + C + Z_d + Z_r (ISO/TS 15066 SSM; v_h = 1.6 m/s, ISO 13855).
  T_r = watch latency + one tick; T_s, S_s at the CLEAR cap from the stop model (worst case); v_r = worst link
  speed at the CLEAR cap; C 0.20, Z_d 0.10, Z_r 0.05 m.
- **Stop model** (`StopModel`): joint stop angle = max(v·lag + v²/(2a), v²/(2a_even)) (12-06: a = 3.6,
  a_even = 1.0, the measured stops; before, v·lag + v²/(2·5)); in metres × `lever_m_per_rad` (2.14: the
  worst link-point speed per joint rad/s with all 7 right-arm joints at the cap, twin FK over 300 random
  poses); stop time = max(lag + v/a, v/a_even). Robot-day `measured_stops` rows override it wherever they are worse (a faster
  measured stop bounds slower caps; above the fastest one it scales by (v/v_max)²). Lag 0.075 s covers the
  12-02 stop test (worst 73 ms).
- **The envelope**: the cap the robot enforces each tick. On a CLEAR -> NEAR switch it starts falling on the
  first tick the governor reads the watch after the person appears, at `envelope_decel_rad_s2` (5) per second, down
  to NEAR (and rises the same way after the hold). The robot's step check uses the envelope; a planner reads
  it with `current_cap(robot)`.
- **Retiming**: `Retimer` plays a planned sample path (one per tick, planned at up to CLEAR) at the longest
  step the envelope allows (bisection on the path parameter: the speed rides the envelope down, no harder),
  never faster than planned, ramping back up at the braking rate. Commands stay on the planned polyline, so a
  rehearsal's 100 mrad tube (a path tube) holds. Optional `link_step` + `link_limit_m_s` also bounds link-point
  speed.
- **Ping pong**: the swing loop's `_check_stop` sees the governor back at NEAR while the arm is above NEAR ->
  `smooth_stop` at the governor's braking rate (the envelope's own rate) -> abort `person_near`. The 1.1 m
  person-in-reach rule is unchanged and still checked first. The glide to ready is retimed instead of stopped.

Stop / separation numbers before 12-06 (lag 0.075 s + braking at 5 or 25 rad/s², lever 2.14, watch 0.10 s;
superseded for the profile by the 12-06 table at the top, which the twin's 5 / 25 what-ifs keep):

| cap rad/s | brake rad/s² | stop time s | stop dist m (worst link) | S_p m | clear radius m | worst link speed m/s |
|---|---|---|---|---|---|---|
| 0.3 | 5 / 25 | 0.14 / 0.09 | 0.07 / 0.05 | 0.88 / 0.79 | 1.98 / 1.89 | 0.64 |
| 0.5 | 5 / 25 | 0.17 / 0.10 | 0.13 / 0.09 | 1.06 / 0.89 | 2.16 / 1.99 | 1.07 |
| 0.75 | 5 / 25 | 0.22 / 0.10 | 0.24 / 0.14 | 1.30 / 1.01 | 2.40 / 2.12 | 1.60 |
| 1.0 | 5 / 25 | 0.28 / 0.11 | 0.37 / 0.20 | 1.58 / 1.15 | 2.68 / 2.25 | 2.14 |
| 1.5 | 5 / 25 | 0.38 / 0.14 | 0.72 / 0.34 | 2.20 / 1.43 | 3.30 / 2.53 | 3.21 |
| 2.0 | 5 / 25 | 0.48 / 0.15 | 1.18 / 0.49 | 2.93 / 1.74 | 4.03 / 2.84 | 4.28 |

The twin hitter stands 3.45 m from the shoulder: at 2.0 rad/s a rally can be CLEAR only if the measured
braking is well above 5 rad/s² (at 5 the radius, 4.0 m, reaches the hitter: NEAR, no rally).

## Where the person signal comes from

- **Ping pong**: reuses the rally `PersonWatch` (`roplay/rally/head_depth.py`: head depth + both LiDARs, a
  source quiet for 0.2 s reads as a point at the shoulder = NEAR) through `SafetyGate.speed_watch(persons,
  covers_m)`. Since 12-06 it looks 3.0 m out (`WATCH_RADIUS`; the net posts are filtered, the far-end
  hitter at 3.45 m is outside) and `robot_rig.build_rally` wires it to a governor on the arm (`speed_watch`:
  covers 3.0 m only with both LiDARs). At clear = near (the profile) it stays NEAR.
- **Demo 1: no live person watch exists, so demo 1 stays NEAR always.** What exists: the eyes' open-vocab
  person / hand masks (`roplay/perception/eyes/objects.py`), but only per look (a snapshot before planning),
  not during motion; RealG2 reads no LiDAR (`lidar_scan` raises). Test `test_demo_1_runs_at_near` pins that
  no demo-1 path attaches a governor.
- **Demo 1 "step back" design (not built)**: after giving the order, the person walks to a floor mark beyond
  the clear radius (~2.8 m for 0.5 rad/s, ~4.5 m for 1.0 with the 12-06 stop model; 2.2 / 2.7 m before). Watch = both chassis LiDARs (360°,
  10 Hz) + head depth, points 0.1–1.9 m above the floor inside the radius, minus the robot (self-filter at the
  measured joints) and minus the table / bin boxes the eyes already fit (with margin); any other clump = a
  person (conservative: a bag also keeps NEAR). Reading = nearest clump to the shoulder, covers = 3 m (the
  LiDAR obstacle range), stamp = the older of the two sweeps; a sensor quiet for 0.2 s = no reading = NEAR.
  The console shows NEAR / CLEAR and why; the voice says "step back to the mark for the fast move" and the move
  runs at NEAR if they don't. Latency at 10 Hz is ~0.1 s + processing: measure it (runbook M) before using.

## Twin tests (all pass)

`tests/test_speed_cap.py` (26 tests) + one in `tests/test_real_g2.py`:
- defaults = one cap of 0.3 whatever the watch says; a clear cap below near is refused by the profile;
- absent / no reading / stale / unhealthy / too short a view / someone inside / a watch that throws -> NEAR;
- CLEAR only after the hold; the envelope never moves faster than the braking rate (5 and 25 rad/s²);
- **someone walks in during a CLEAR move (SimRobot physics, 1.0 rad/s, 5 and 25 rad/s²)**: the next command
  is on a lower cap (one tick), every commanded step under the cap of its tick, deceleration no harder than
  the braking rate, at NEAR after the ramp, every command within 10 mrad of the planned path (the 100 mrad
  tube holds), no fault; a stream that ignores the drop is refused by the twin's own check;
- no watch on SimRobot -> NEAR (a 0.5 rad/s step refused); demo 1 at NEAR;
- the Retimer plays a plan at its own timing when the cap allows; keeps link points under 0.25 m/s;
- **ping pong at CLEAR 1.0 / 2.0 (twin parameters, 25 rad/s²)**: a rally refuses until the area has read clear
  for the hold; the hitter steps inside the clear radius (outside 1.1 m) while the arm is above NEAR — during
  the glide to ready (1.0 and 2.0: slowed on its path) and mid-swing (2.0: smooth stop, `person_near`); never
  above the tick's cap, the cap falls from the next tick, the measured arm (physics) brakes at <= 1.1 × the
  braking rate (23.5 rad/s² seen at 25), health clean. At 1.0 the twin's rally never swings above NEAR (its
  returns need more speed), so the mid-swing case runs at 2.0 only;
- RealG2 (stubbed GDK): near 0.15 / clear 0.3, someone walks in mid-move: retimed commands slow on the cap,
  on the path, nothing refused, receipt ok;
- `scripts/speed_ramp_check.py` passes the real 12-02 stop test and aborts a doctored long stop.

Full suite (`pytest tests`, one process, 50 min): **1271 passed, 1 failed, 43 skipped, 1 xfailed**. The one
failure, `test_rally_stereo.py::test_a_rally_runs_on_the_stereo_tracker` (hits [1, 0, 0] < 2), fails the same
way on the base `f6ddca5` with this branch's code reverted: pre-existing, not from this change. (The
`speed_caps.tracking_lag_s` 0.07 -> 0.075 edit landed mid-run; the speed-cap and RealG2 tests were rerun
after it: 43 passed.)

## The NEAR cap vs ISO 10218 reduced speed (0.25 m/s at every link point)

Twin FK, right arm, 300 random poses / moves:
- all 7 joints at 0.3 rad/s with the worst signs: up to **0.64 m/s** at a link point (median pose 0.52);
- straight joint-space moves (worst joint at 0.3, others in proportion: move_joints, glides): median
  0.18 m/s, p95 0.31, max 0.40; **18 % of moves exceed 0.25 m/s**; one joint alone tops out at 0.24 m/s;
- a joint cap keeping every link point under 0.25 m/s in the worst pose would be 0.117 rad/s.

So 0.3 rad/s per joint does **not** guarantee 0.25 m/s at every link point. **On since 12-06** (the user's
call): `speed_caps.near_link_speed_m_s: 0.25`, planned by the motion timing and checked per tick (see the
follow-ups section). The random straight moves above overstate demo 1: its real moves are acceleration- and
TCP-bound and peak at ~0.1 m/s on the robot side, so the limit slowed none of them.

## Needs robot-day numbers

`speed_caps.envelope_decel_rad_s2` (5 assumed), `stop_brake_rad_s2` (3.6) and `stop_even_decel_rad_s2` (1.0) from
stops at <= 0.25 rad/s only, `tracking_lag_s` (0.075 from 12-02 at <= 0.25 rad/s only),
`measured_stops`, `watch_latency_s` (0.10 assumed), `lever_m_per_rad` (twin FK), and then
`control.max_joint_vel_clear_rad_s`. Runbook section M.

## Open risks

- (12-06: the stop test's ramp override is written: `stop_test.py --ramp`, see the follow-ups.)
- Servo-only tools (`home.py` = the console's RESET, `stop_test.py`, other bring-up scripts) don't take the
  link-point rule: they stream through `g2common.Servo` (joint cap only), not RealG2.
- The link points are body origins, centres of mass and geom centres, not the mesh surfaces: a long link's
  far edge can move a little faster than its nearest sampled point.
- Paths that aren't cap-aware (block.py's own swing loops, lowcap, any planner streaming above NEAR without
  the Retimer) rely on the robot refusing a step above the envelope: safe (nothing exceeds the cap) but an
  abrupt hold, not a smooth slow-down. The rally swing loop and the glide are cap-aware.
- The rally's smooth stop decelerates each joint separately (pre-existing): the stop path bends from the
  plan; the clearance gate still checks the measured paddle every tick.
- The rally `PersonWatch` treats the stamp of its oldest source as the reading time; the hitter at the far end
  must be outside the watch radius or tracked as a point beyond the clear radius once the radius is raised.
- Lever 2.14 m/(rad/s) is the worst case of all 7 joints together; real stops are measured at the hand and
  elbow only (video), not every link point.
- The envelope ramps per control tick (one tick = 10 ms of braking). A late tick slows the wall-clock braking
  a little (more conservative on the arm, slightly longer to reach NEAR); watch staleness covers latency.
