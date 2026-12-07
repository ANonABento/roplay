# Two-cap joint speed (NEAR / CLEAR), twin only — 2026-12-06

Branch `two-cap-speed` (from g2-runtime `f6ddca5`). Nothing here ran on a robot; nothing contacts hardware.
Opt-in and conservative: **with the profile as committed, every robot behaves exactly as before** (both caps
0.3 rad/s, and no runtime path attaches a governor).

## What changed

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
- **Stop model** (`StopModel`): joint stop angle = v·lag + v²/(2a); in metres × `lever_m_per_rad` (2.14: the
  worst link-point speed per joint rad/s with all 7 right-arm joints at the cap, twin FK over 300 random
  poses); stop time = lag + v/a. Robot-day `measured_stops` rows override it wherever they are worse (a faster
  measured stop bounds slower caps; above the fastest one it scales by (v/v_max)²). Lag 0.075 s covers the
  12-02 stop test (worst 73 ms).
- **The envelope**: the cap the robot enforces each tick. On a CLEAR -> NEAR switch it starts falling on the
  first tick the governor reads the watch after the person appears, at `brake_accel_rad_s2` per second, down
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

Stop / separation numbers at the profile's defaults (lag 0.075 s, lever 2.14, watch 0.10 s):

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
  covers_m)`. **On the robot it cannot give CLEAR today**: it only looks 1.6 m out (`WATCH_RADIUS`), less
  than any clear radius (>= 1.9 m), so the governor stays NEAR by construction (`covers_m < radius`).
  Raising its radius to ~3 m (and checking the far-end hitter and the table edges come out right) is a
  prerequisite; not done here. Not wired into `robot_rig` either (one line, deliberately left out).
- **Demo 1: no live person watch exists, so demo 1 stays NEAR always.** What exists: the eyes' open-vocab
  person / hand masks (`roplay/perception/eyes/objects.py`), but only per look (a snapshot before planning),
  not during motion; RealG2 reads no LiDAR (`lidar_scan` raises). Test `test_demo_1_runs_at_near` pins that
  no demo-1 path attaches a governor.
- **Demo 1 "step back" design (not built)**: after giving the order, the person walks to a floor mark beyond
  the clear radius (~2.2 m for 0.5 rad/s, ~2.7 m for 1.0 at 5 rad/s²). Watch = both chassis LiDARs (360°,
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

So 0.3 rad/s per joint does **not** guarantee 0.25 m/s at every link point. Added (opt-in, off):
`speed_caps.near_link_speed_m_s` and the Retimer's link limit (tested at 0.25 m/s). Not enforced in the
robot's check or in today's (non-retimed) demo-1 planners: turning it on would slow ~1 in 5 demo-1 moves and
needs FK per tick in RealG2's check. **The near cap was not raised.** Decision for the user (below).

## Needs robot-day numbers

`speed_caps.brake_accel_rad_s2` (5 assumed), `tracking_lag_s` (0.075 from 12-02 at <= 0.25 rad/s only),
`measured_stops`, `watch_latency_s` (0.10 assumed), `lever_m_per_rad` (twin FK), and then
`control.max_joint_vel_clear_rad_s`. Runbook section M.

## Open risks

- `g2common.Servo.MAX_VEL` (0.3) and `stop_test.py`'s asserts still forbid anything faster on the Thor; the
  ramp needs a reviewed per-process override for the stop test (not written).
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
