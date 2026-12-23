# Demo 1 at higher joint-speed caps (twin only), 12-06

**All numbers here are labelled twin parameters.** The robot profile (`configs/robots/agibot_g2_omnipicker.yaml`,
`control.max_joint_vel_rad_s: 0.3`) is unchanged; nothing in this doc is a robot setting.

Question: demo 1 (voice: "put the cube, the can and the sock roll in the bin", three in a row) runs at the 0.3 rad/s
cap. What would raising the real cap to 0.5 / 0.75 / 1.0 rad/s buy?

Short answer: **0.5 buys most of what there is (about 5 s of arm time per item, about 8 s per three-item run).
Going above 0.75 buys nothing**, because the 0.5 rad/s² acceleration limit in `configs/motion_timing.yaml`
binds first. Success doesn't change with the cap. Every failure is a reach or planning failure on the same seeds
at every cap. The hardware twin showed no grip slips in carry or drop, and nothing was flung from the bin.

## How it was run

- Harness: `roplay/orchestrator/three_twin.py`, the same 10 scenes as the 12-06 fitted-contact run (cube_right 0-4,
  demo_table 0-4; kept scene files), mode `after`, with the default (fitted) grip contact.
- Cap: `--twin-cap <rad/s>`, a new **twin-only** flag. The bench process swaps the cap in every profile *it*
  loads (rehearsal twin, RealG2 mirror, hardware twin) and in the `g2common.Servo` it imported
  (`three_twin.twin_cap`). The profile file keeps 0.3, the robot's code never reads the flag
  (`tests/test_twin_cap.py` checks both), and the result JSONs carry `twin_cap_rad_s`.
- Unchanged: the acceleration/jerk limits (`accel_rad_s2: 0.5`, `jerk_time_s: 0.25`, `vel_margin: 0.95`),
  the gates and their margins, the 100 mrad tube, the per-tick speed check, and the TCP speed caps.
- New per-run `speed` block: every servo tick the hardware twin received (commanded and measured joints),
  with peaks and a split of the arm's time into classes (below).

### Harness bug found and fixed (affects older results)

The bench used to patch `g2common.time.sleep` / `real_g2.time.sleep`, but both of those are the process-wide
`time` module. **Every thread's sleep stepped the hardware twin.** That included the session's 50 ms polls and
the Servo's own pacing. Measured: 0.35 s of physics passed between consecutive 10 ms servo ticks, so the
hardware twin ran about 35x slower than its servo stream (in slow motion), and it was stepped from several
threads. Earlier hardware-twin outcomes (fit3 included) were therefore close to quasi-static, and they could not
show speed effects. The rehearsal twin was not affected, since it has its own clock.

Fix (`three_twin.sim_clocks`): g2common and real_g2 each get their own `time` stand-in. The Servo's pacing
sleep is a no-op because each tick already steps one period. RealG2's own waits (gripper, settle, `wait()`) step
the twin, and RealG2's clock is the twin's clock. All other threads sleep for real. `--legacy-clock` reproduces
the old behaviour. At 0.3 the outcome is the same either way (4/10, 22/30; see below).

## Results

Stage times are seconds per item record (28 item records per cap, failed attempts included).
**Robot time** = look + rehearse + motion + check + gripper and settle waits; this is what a person waits
through. Look, rehearse and check are wall time on this Mac (the Thor is slower). Motion is servo ticks at
100 Hz, which is real-arm time tick for tick.

| twin cap rad/s | 3 in a row | in bin | false "in the bin" | look | rehearse | motion | check | motion / item in bin | robot time / item in bin | robot time / 3-item run | Mac wall, 10 runs (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.3 (legacy clock) | 4/10 | 22/30 | 0 | 2.8 | 7.9 | 23.5 | 3.4 | 30.0 | n/a (clock bug) | n/a | 17.6 |
| **0.3** (reference) | 4/10 | 22/30 | 0 | 3.2 | 10.4 | 23.9 | 3.7 | 30.4 | 55.4 | 122 | 9.1 |
| 0.5 | 5/10 | 23/30 | 0 | 3.6 | 9.4 | 21.1 | 3.9 | 25.7 | 49.4 | 114 | 8.9 |
| 0.75 | 5/10 | 23/30 | 0 | 3.6 | 9.5 | 19.8 | 3.8 | 24.1 | 47.8 | 110 | 8.9 |
| 1.0 | 3/10 | 21/30 | 0 | 3.5 | 12.3 | 18.1 | 3.8 | 24.2 | 53.4 | 112 | 10.2 |

The last fit3 run had 5/10 and 23/30. The reference here has 4/10 and 22/30, and the gap is one seed:
demo_table 4's sock roll. Its pick planning found no reach at legacy 0.3 and at 1.0, but did at 0.3, 0.5
and 0.75. That is planner run-to-run variation, not speed. The 0.3 / 0.5 / 0.75 / 1.0 differences in
"3 in a row" are inside this noise (see the per-seed table).

### Peaks reached, safety

| twin cap | plan limits v / a | peak commanded v | peak measured v | p99 commanded accel | peak commanded accel | tube max (mrad) | safety refusals | clipped ticks |
|---|---|---|---|---|---|---|---|---|
| 0.3 | 0.285 / 0.5 | 0.285 | 0.29 | 0.56 | 2.81 | 100.6 | 1 (tube) | 0 |
| 0.5 | 0.475 / 0.5 | 0.475 | 0.477 | 0.57 | 2.24 | 14.1 | 0 | 0 |
| 0.75 | 0.712 / 0.5 | 0.713 | 0.713 | 0.58 | 2.40 | 15.8 | 0 | 0 |
| 1.0 | 0.95 / 0.5 | 0.95 | 0.95 | 0.60 | 2.63 | 17.6 | 0 | 0 |

(Velocities are rad/s and accelerations rad/s², at the lead joint. Peaks include the closing move home.)

- At every cap the plans run exactly to `vel_margin x cap` and never over it. Requested speed equals sent
  speed, and the Servo never had to clip a tick.
- The p99 acceleration stays at the 0.5 limit (plus the moving-average smoothing). **Isolated spikes
  of 2.2-2.8 rad/s²**, one or two ticks each, show up on wrist joints 6/7 while they run along the
  `|j6|+|j7| <= 1.92` rule. They appear at 0.3 too, so the cap doesn't cause them, but the retiming does not
  account for that coupled limit. I'm reporting it, not changing it.
- Tracking lag grows with the cap (largest distance from the rehearsed path: 7-9 mrad at 0.3, then 14 / 16 /
  18 mrad), still far inside the 100 mrad tube.
- **The one safety stop was at 0.3**, not at a higher cap. In cube_right 3, the sock roll's real discard ran
  101 mrad from the nearest rehearsed pose on arm joint 2. The tube stopped the arm and left it out of
  service, and the robot did not claim the item was in. At the other caps the same discard was either
  refused at planning ("can't reach the bin", 0.75 and 1.0) or went in (0.5). The legacy clock never showed
  this: its slow-motion hardware twin tracked perfectly. It is worth a look before robot day; it is not a cap
  question.

### New failures at higher caps: none from speed

Per seed, items in the bin, with the last failed pick or discard in brackets:

| scene | 0.3 legacy | 0.3 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|---|
| cube_right 0 | 1 (no reach) | 1 (no reach) | 1 (no reach) | 1 (no reach) | 1 (no reach) |
| cube_right 1 | 1 (rehearsal error) | 1 (rehearsal error) | 1 (rehearsal error) | 1 (rehearsal error) | 1 (rehearsal error) |
| cube_right 2 | 3 | 2 (too close to neighbour) | 2 (perched on the cube, check caught it) | 3 | 2 (too close to neighbour) |
| cube_right 3 | 2 (bin unreachable) | 2 (tube stop) | 3 | 2 (bin unreachable) | 2 (bin unreachable) |
| cube_right 4 | 3 | 3 | 3 | 3 | 3 |
| demo_table 0 | 2 (no reach) | 2 (no reach) | 2 (no reach) | 2 (no reach) | 2 (no reach) |
| demo_table 1 | 2 (slipped in rehearsal) | 2 (too close to bin) | 2 (slipped in rehearsal) | 2 (too close to bin) | 2 (too close to bin) |
| demo_table 2-3 | 3, 3 | 3, 3 | 3, 3 | 3, 3 | 3, 3 |
| demo_table 4 | 2 (no reach) | 3 | 3 | 3 | 2 (no reach) |

- In the hardware twin, nothing that was picked was lost in carry, and no item was flung from the bin or off
  the table at any cap. Every leftover item is standing on the table where it started, or is still in the
  hand after a refused discard.
- Rehearsal slips ("it slipped when I practised it first") show up 2-4 times per cap, with no trend (2, 4,
  4, 2). The rehearsal catches them before the arm moves.
- There were 0 false "in the bin" at every cap. The drop check caught the one perched drop (0.5).
- The rehearsal crash `sum|j6+j7| = 1.920 > 1.92` (cube_right 1, "something went wrong when I practised")
  happens at every cap and was already there at 0.3 before this work.

## What limits the arm's time

Each servo tick is classed by the lead joint's commanded speed v and acceleration a:
- **cruise**: v >= 0.9 x the plan's velocity limit (bound by the cap).
- **ramp**: |a| >= 0.25 x the acceleration limit (bound by the accel limit).
- **slow**: moving below the cap without ramping (the callers' TCP and turn caps near the item: 0.10 m/s mean,
  0.15 m/s peak, `cartesian.TCP_SPEED` / `PEAK`).
- **still**: v < 0.01 rad/s (holds inside a stream).

Waits are the gripper close/open, `SETTLE_BEFORE_CLOSE_S` 0.25, `HOLD_AFTER_CLOSE_S` 0.4 and settle waits.
They have no servo stream, so they are not in "motion".

Seconds per item that went in:

| twin cap | servo time | cruise (cap) | ramp (accel) | slow (TCP caps) | still | waits (gripper, settle) | look + rehearse + check |
|---|---|---|---|---|---|---|---|
| 0.3 | 30.4 | 15.2 | 11.6 | 1.8 | 1.9 | 3.0 | 17.3 |
| 0.5 | 25.7 | 5.9 | 16.1 | 1.8 | 1.9 | 3.1 | 17.0 |
| 0.75 | 24.1 | 1.6 | 18.8 | 1.8 | 1.9 | 3.0 | 16.9 |
| 1.0 | 24.2 | 0.3 | 20.1 | 1.9 | 1.9 | 3.0 | 19.7 |

- **At 0.3 the cap binds:** half of the servo time is cruising at the cap.
- **From 0.75 on, the 0.5 rad/s² acceleration limit binds:** 78-83% of the servo time is ramping, and at
  1.0 the arm reaches its cap for only 0.3 s per item. With a = 0.5, a joint move of D rad never reaches
  more than sqrt(a·D) (0.71 rad/s for a 1 rad move), and it takes at least 2·sqrt(D/a) (2.8 s for 1 rad)
  whatever the cap. So 1.0 ≈ 0.75.
- The parts that don't depend on the cap add up to about 6.7 s per item (TCP-capped approach and lift 1.8,
  holds 1.9, gripper and settle waits 3.0), plus about 17 s of look, rehearse and check (on this Mac; more
  on the Thor). Above 0.5, **look + rehearse + check is the biggest share of an item's time**, larger than
  the motion that's left to save.
- Gain from 0.3 to 0.5: -4.7 s servo per item. From 0.5 to 0.75: -1.6 s. From 0.75 to 1.0: 0.

The acceleration limit now binds. As instructed, I did not loosen it. Per `motion_timing.yaml`, the real
G2's acceleration hasn't been measured yet, and 0.5 is a conservative placeholder.

## Recommendation for the robot-day ramp

- **Ramp target: 0.5 rad/s.** It saves about 4.7 s of arm time per item (about 15%; about 8 s, or 7% of a
  three-item run's robot time). That is 75% of what any cap up to 1.0 saves under today's acceleration
  limit. Success, false "in the bin", and safety receipts in the twin are the same as at 0.3, and tracking
  lag stays at 14 mrad against the 100 mrad tube.
- Step it 0.3 → 0.4 → 0.5 on the robot, watching the receipt's `tube_max_mrad`, `clipped_ticks` and the
  stops, with a measured real acceleration in hand.
- **Don't go past 0.75 without raising `accel_rad_s2`.** 0.75 saves another 1.6 s per item, and 1.0 saves
  nothing on top of that. If the demo needs to be faster, the levers in order are:
  1. Measure the G2's real joint acceleration, then retime with it (accel-bound time scales as 1/sqrt(a)).
  2. Rehearse time (about 10 s per item on the Mac).
  3. The fixed 0.10 m/s TCP speed near the item and the gripper waits.
- Before robot day, look at the 0.3 tube stop (cube_right 3, sock roll discard, joint 2 at 101 mrad). The
  corrected hardware-twin clock found it, independent of the cap.

## Reproduce

```
for c in 0.3 0.5 0.75 1.0; do for t in cube_right demo_table; do
  python -m roplay.orchestrator.three_twin --mode after --table $t --seeds 0 1 2 3 4 --twin-cap $c \
    --out <dir>/cap$c      # <dir>/cap$c/scenes/: the kept 12-06 scenes (copy them in to get the same tables)
done; done
```
Each run's JSON includes `speed` (tick classes, peaks), `safety` (the RealG2 receipt) and `twin_cap_rad_s`.
