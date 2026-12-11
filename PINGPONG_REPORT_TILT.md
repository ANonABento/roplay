# Ping pong run 6 (2026-12-07): a tilted paddle mount and getting returns back with the natural stance (twin only)

Branch `pingpong`, not pushed.

- **Nothing touched the robot:** no ssh / scp, no hardware, no motion.
- **Caps:** the profile's `control:` block (0.3 rad/s) is unchanged. 1.0 and 2.0 rad/s are labelled twin
  parameters (`rally_eval.py --cap`).
- **No shared safety code changed:** `roplay/robot/safety.py`, the motion gate, `real_g2.py`, `speed_cap.py`, gate
  code, `swing.check_plan`, the self-body check and the person rule are untouched.
- **No config / CLAUDE.md / permission edits.**
- **Defaults unchanged:** every new behaviour is an option or parameter. With no option set, run 4 reproduces bit
  for bit (section 2).

## Summary

- **Why the mount.** The run-5 robot's remaining awkwardness is a 70-80 deg wrist and a raised upper arm. It comes
  from the blade face being perpendicular to the gripper's approach axis.
- **What was tested.** A rigid printed adapter that tilts the blade, modelled honestly:
  - its boxes are in the gate, the IK's self-body check and a new own-arm check;
  - its mass is on the twin.
  - A 276-case screen (tilt, twist, bend offset, two stances), then 3 seeds x 30 rallies per configuration, gentle
    and DeepMind shots, at twin caps 1.0 and 2.0. 0 faults in every valid run.
- **Chosen mount: tilt -45 deg, twist -30 deg, bend 50 mm past the TCP.** It has the best returns in both stances.
  - It brings the face normal to 52 deg from the approach axis.
  - It lowers the upper arm from 128-132 deg (run 4) / 75-80 deg (run 5) to 49-59 deg.
- **Returns, upright (run 4's stance)** (gentle / DeepMind %):

  | | cap 1.0 | cap 2.0 | mean |
  |---|---|---|---|
  | the mount | 26.7 / 31.1 | 66.7 / 57.8 | 45.6 % |
  | same pipeline, untilted | | | 37.5 % |
  | run 4 | 55.6 / 46.7 | 72.2 / 52.2 | 56.7 % |

  At 2.0 it beats run 4 on DeepMind shots but loses gentle ones; at 1.0 it stays well below run 4. Contact U is
  0.92-1.15, against run 4's 1.83-1.92.
- **Returns, natural stance (run 5's).** The mount alone is a wash: 33.6 % mean against run 5's 35.0 %.
  - **With the posture prior dropped at contact** (the ready pose keeps it), returns come back to **40.8 %**
    (14.4 / 25.6 % at 1.0, 63.3 / 60.0 % at 2.0) and the robot is as natural as run 5 (contact U 0.52-0.85 vs
    0.56-0.87, ready U 0.41-0.75 vs 0.78-0.91).
  - With the reach margin (below), the recommended natural configuration returns **39.7 %**.
  - At 1.0 the natural stance stays cap-bound (6.7-26.7 % across the variants).
- **Split step (the full glide):** no cell improves.
  - The mean falls 5 points on -45 / -30 and 17 on -60 / -45.
  - A rest-to-rest glide eats the run-up, and a moving-start stroke needs a reviewed `check_plan` change, which was
    left alone.
- **The wrist barely improves with -45 / -30** (contact deviation 62-86 deg). Only -60 / -45 fixes it (24-33 deg),
  at the cost of the upper arm (96-104 deg) and DeepMind returns (31 %).
- **Safety costs of the mount** (all checks in force, nothing relaxed):
  - **Reach:** the longer paddle reaches up to 6 cm past the person rule's 1.10 m radius. The opt-in
    `--reach-margin 0.05` keeps plans and zone poses inside: worst margin +0.057 m natural, +0.19 m upright.
  - **Table:** closer passes, 0.115 m upright at 2.0 (run 4: 0.16).
  - **Joint 3** reaches its URDF torque at twin cap 2.0 (1.03-1.07). It is 0.6-0.8 at 1.0, and the robot runs 0.3.
  - **Grip:** friction alone cannot hold any paddle against hits or hard swings, today's included. The twin turns
    this one 0.1-0.7 deg per hit and today's 0.1-1.4 deg. The part needs fingertip pockets and a strap, to be
    bench-tested.
- **The part.** A PETG grip block (30 x 24 x 117.5 mm, today's handle section) and a 36 x 30 mm socket at -45 deg,
  50 mm past the TCP. It adds 61 g: 243 g on the gripper. Spec in
  `docs/research/ping_pong_tilt_1208/part.md`.
- **Renders:** `docs/research/ping_pong_tilt_1208/natural_vs_tilt_human_c{1.0,2.0}.{mp4,gif}` + `_sheet.jpg`.

## 1. What was built (all opt-in, twin side)

- **The mount: three numbers** (`roplay/rally/mount.py`; `RallyConfig.paddle_mount_deg = (tilt, twist)`,
  `paddle_mount_offset_m`).
  - **tilt**: about the pads' normal (tool y).
  - **twist**: about the tilted handle.
  - **offset**: the bend this far past the TCP along the approach axis.
  - Blade centre = TCP + offset · z_tool + 0.12 m · handle direction.
  - Tilt 0 / offset 0 is today's geometry exactly (test).
- **An honest rigid model** (`paddle_model="body"`, the option every mount run uses). It is a printed adapter:
  - a **grip block** with today's handle section (30 x 24 mm), from 57.5 mm behind the TCP to 10 mm past the bend;
  - a **neck / socket** to the blade.
- **Where the model shows up:**
  - **Gate:** the boxes are in `geometry.paddle_corners`, so the rally gate (table, net), the twin's logged
    clearances and the arm-dynamics reach use them.
  - **IK and self-body check:** they are collision geoms on the gripper in the IK's model. That covers the self-body
    check every IK solution, glide leg and `check_plan` sample already passes.
  - **New own-arm check:** `PaddleKin.paddle_arm_gap` checks the paddle against the playing arm's own links 1-6. It
    is applied inside the same acceptance as the IK's `min_gap` and `Rally.body_gap`; the IK model's own-arm pairs
    are excluded and never see these.
  - **Mass:** the payload mass and inertia sit on the twin's gripper body.
  - **Swing library:** keyed by the mount; today's key is unchanged.
- **Naturalness features** (`natural.py`), read-only:
  - `wrist_bend`: forearm vs the gripper's approach axis, the bend the mount is meant to remove;
  - `elbow_drop`.
- **Grip loads** (`roplay/rally/grip_load.py`, `--grip-load`):
  - swing / gravity torque at the TCP per tool axis;
  - per-hit linear and angular impulse about the TCP;
  - peak torque assuming a 1 ms contact.
- **Stage 3 levers:**
  - `--prior-iters N` (a weaker posture prior);
  - `+noprior` (no prior in the planner's IK; the ready pose keeps it);
  - `--split-step R` (`roplay/rally/split_step.py`: a rest-to-rest glide toward the predicted backswing at the
    first read, through the gate, the leg checks and the position rules);
  - `--reach-margin M`. It is a planner constraint on top of `check_plan`. Strokes whose paddle passes the person
    rule's radius minus M are refused. A tilted mount's widest zone pose is pulled in until inside.
- **Route fallback** (`mount.install_route_fallback`, rigid paddle models only).
  - **The problem:** a longer or tilted paddle that stopped where no glide leg toward the called zone cleared the
    table had every later point refused. Some runs aborted 100-350 times in a row and played 20-41 of 90 balls.
  - **The fix:** retry toward the target pose's own blade point, then via the ready pose or another zone's pose.
    Every leg is still `Rally.leg` (gate, 17 cm from the table's body, self-body gap).
  - The runs that looped before the fix are moved to `out/ping_pong/tilt_1208/matrix_invalid/` and not counted.
- **Scripts:**
  - `scripts/analysis/mount_screen.py`: the kinematic screen, with `mount_screen_table.py` for its table;
  - `scripts/rally_tilt_ready.sh`: ready picks per mount;
  - `scripts/rally_tilt_matrix.sh`: the rally matrix;
  - `scripts/analysis/tilt_table.py`;
  - `scripts/analysis/grip_slip.py`;
  - `scripts/analysis/mount_sketch.py`;
  - `scripts/natural_render.py --mount`.

## 2. Default path: reproduced

3 seeds x 30 balls, gentle / DeepMind shots, 0 faults:

| config | cap 1.0 | cap 2.0 | earlier runs |
|---|---|---|---|
| `before` (run 4's P2 configuration, today's paddle site) | 55.6 / 46.7% | 72.2 / 52.2% | run 4: identical |
| `natural_chain` (run 5's best) | 18.9 / 17.8% | 52.2 / 51.1% | run 5: identical |

## 3. Stage 1-2: the sweep

### Kinematic screen (276 cases)

Source: `docs/research/ping_pong_tilt_1208/screen.md`.

- **Grid:** tilt -90..+60 deg, twist -45..+45, offset 0 / 3 / 5 / 8 cm, each in the natural stance and the
  upright (run 4) stance.
- **Per case:** the zones the arm can hold; whether the part clears the fingers; the most natural ready pose; 48
  contact targets (the share reached, contact U, wrist deviation and bend, elbow drop).
- **Buildable:** 172 cases.
  - **Offset 0 is never buildable:** the tilted blade cuts through the fingers (finger gap -4 to -23 mm). The bend
    must sit past the fingertips: 5 cm gives a 10-25 mm gap.
  - **Positive tilts** (the face normal leaning back toward the wrist) and tilt <= -60 with twist >= 0 lose the
    zones or the contact reach.
- **Best contact reach in the natural stance:** -45 / -30 and -60 / -45 at offset 5-8 cm reach 69-75 % of the
  contact targets, against 25 % for today's paddle in the same stance and 33 % upright.

### Rally sweep

3 seeds x 30 balls, gentle / DeepMind shots, rigid model with mass, 0 faults in every valid run. The ready pose is
picked per mount and cap (`rally_tilt_ready.sh`: reach-in-time, then U).

- **Stances:** "n" = run 5's natural stance (lean, stand-back, prior, chain); "u" = run 4's upright stance (no
  prior).
- **U:** the naturalness score, 0 = a person.
- **Mean:** of the 4 cells.

| config | cap 1.0 | cap 2.0 | mean | ready U | contact U | contact wrist dev / bend (deg) | contact upper arm (deg) | worst motor torque (URDF share) | person-rule margin, worst (m) | min table clearance (m) | aborts |
|---|---|---|---|---|---|---|---|---|---|---|---|
| before | 55.6 / 46.7% | 72.2 / 52.2% | 56.7% | 1.92-2.00 | 1.83-1.92 | 52-61 / 52-61 | 128-132 | 0.52-0.69 | +0.163 | 0.162 | 26 |
| before_body | - / 47.8% | 72.2 / 62.2% | 60.7% (3 of 4) | 1.92-2.00 | 1.83-1.90 | 52-60 / 52-60 | 128-131 | 0.59-0.75 | +0.163 | 0.157 | 22 |
| natural_chain | 18.9 / 17.8% | 52.2 / 51.1% | 35.0% | 0.78-0.91 | 0.56-0.87 | 70-77 / 70-77 | 75-80 | 0.62-0.84 | +0.163 | 0.147 | 3 |
| natural_chain_body | 17.8 / 22.2% | 50.0 / 47.8% | 34.4% | 0.78-0.91 | 0.56-0.87 | 70-77 / 70-77 | 74-80 | 0.66-0.96 | +0.123 | 0.141 | 8 |
| u_0_0_0 | 26.7 / 12.2% | 65.6 / 45.6% | 37.5% | 1.23-1.68 | 1.24-1.48 | 69-84 / 69-84 | 67-104 | 0.67-0.98 | +0.078 | 0.164 | 10 |
| n_0_0_0 | - / -% | 31.1 / 32.2% | 31.6% (2 of 4) | 0.64 | 0.81 | 79 / 79 | 65-67 | 0.94-0.98 | +0.014 | 0.152 | 15 |
| u_-45_-30_0.05 | 26.7 / 31.1% | 66.7 / 57.8% | 45.6% | 0.95-1.01 | 0.92-1.15 | 62-78 / 49-66 | 52-59 | 0.69-1.07 | -0.039 | 0.115 | 115 |
| u_-45_-30_0.05+reach | 26.7 / 31.1% | 66.7 / 53.3% | 44.5% | 0.95-1.01 | 0.92-1.15 | 62-78 / 49-66 | 53-59 | 0.69-1.07 | +0.192 | 0.116 | 117 |
| u_-60_-45_0.05 | 55.6 / 32.2% | 50.0 / 31.1% | 42.2% | 1.23-1.40 | 1.12-1.27 | 24-33 / 9-20 | 96-104 | 0.66-1.03 | +0.205 | 0.164 | 55 |
| n_-45_-30_0.05 | 6.7 / 20.0% | 60.0 / 47.8% | 33.6% | 0.41-0.75 | 0.69-0.98 | 76-86 / 66-74 | 49-51 | 0.64-0.99 | -0.060 | 0.141 | 25 |
| n_-60_-45_0.05 | 5.6 / -% | 55.6 / -% | 30.6% (2 of 4) | 0.67-0.74 | 0.34-0.81 | 62-78 / 46-62 | 67-76 | 0.72-1.08 | +0.219 | 0.146 | 16 |
| n_-30_15_0.05 | - / -% | 56.7 / 38.9% | 47.8% (2 of 4) | 0.79 | 0.70-0.81 | 73-77 / 66-70 | 76-80 | 1.01-1.03 | +0.188 | 0.136 | 24 |
| n_-45_30_0.05 | 2.2 / -% | 14.4 / 25.6% | 14.1% (3 of 4) | 0.19-0.22 | 0.00-0.34 | 16-41 / 14-49 | 50-71 | 0.64-0.76 | -0.045 | 0.125 | 8 |

"-" = no valid run for that cell. The (n of 4) means only average the valid cells:
- runs stuck in the pre-fix route loop: -60 / -45 natural DeepMind, -30 / +15 natural at 1.0, -45 / +30 natural
  DeepMind 1.0;
- runs stopped after one seed ground on for over 2 h: `before_body` gentle 1.0, `n_0_0_0` at 1.0.

Comparing the natural mounts on their 2.0 cells:
- -45 / -30: 60.0 / 47.8 %
- -60 / -45: 55.6 % gentle
- -30 / +15: 56.7 / 38.9 %
- -45 / +30: 14.4 / 25.6 %
- untilted `n_0_0_0`: 31.1 / 32.2 %
- run 5: 52.2 / 51.1 %

Full per-cell table: `docs/research/ping_pong_tilt_1208/table.md`; every row: `matrix.json`.

**Reading it:**

- **The rigid, massive model of today's paddle costs nothing.** `before_body` vs `before`, and
  `natural_chain_body` vs `natural_chain`, are within seed noise. A cell's standard error is about 5 points.
- **The same-pipeline untilted baselines are weaker than run 4 / run 5.** These are `u_0_0_0` / `n_0_0_0`.
  - The ready pick for today's paddle in the upright stance sits 14 cm off run 4's tuned P2 pose.
  - The natural `n_0_0_0` stands nearer the table than run 5's tuned ready.
  - So the mount's effect is read against those, and against runs 4 / 5.
- **Tilt -45 / twist -30 / 5 cm is the best mount in both stances:**
  - upright: mean 45.6 % against 37.5 % for the same pipeline untilted;
  - natural: 33.6 % alone, against 35.0 % for run 5. At 2.0 it is 60.0 / 47.8 % against 31.1 / 32.2 % for the
    same pipeline untilted. With no prior at contact it is 40.8 %.
  - It lowers the upper arm from 128-132 deg (run 4) to 52-60 deg, and contact U from 1.83-1.92 to 0.92-1.15.
- **-60 / -45 is the only mount that fixes the wrist.** Contact wrist deviation is 24-33 deg (bend 9-20) against
  52-84 deg.
  - It raises the upper arm to 96-104 deg and has worse U (1.12-1.27).
  - Its returns are lower: mean 42.2 %, 31 % DeepMind at both caps.
  - Upright at 1.0 it equals run 4's gentle returns (55.6 %).
- **The natural stance is still the slow one at 1.0.** Every natural mount returns 2-27 % there (cap-bound: the
  slow arm cannot reach the backswing in time). At 2.0 the -45 / -30 natural robot returns 48-63 % across the
  variants, against 51-52 % for run 5.

### The choice

**Tilt -45 deg, twist -30 deg, bend 50 mm past the TCP.**

1. **Returns first:** best mean in both stances.
   - Upright: 45.6 %, 44.5 % with the reach margin it needs.
   - Natural: 33.6 % alone (run 5: 35.0 %), 40.8 % with no prior at contact.
   - None of the 0-fault mounts beats run 4's 56.7 % mean.
2. **Naturalness second:** best contact U of the high-return mounts. The natural stance with no prior at contact is
   0.52-0.85, as natural as run 5 (0.56-0.87) and with the upper arm 50-60 deg against run 5's 75-80 deg.
3. **0 faults.**

The cost is the person-rule reach (section 6), handled by the reach margin.

## 4. Stage 3: getting returns back with the chosen mount (each idea alone)

All on -45 / -30 / 5 cm unless named; gentle / DeepMind.

| config | cap 1.0 | cap 2.0 | mean | ready U | contact U | contact wrist dev / bend (deg) | contact upper arm (deg) | worst motor torque (URDF share) | person-rule margin, worst (m) | min table clearance (m) | aborts |
|---|---|---|---|---|---|---|---|---|---|---|---|
| n_-45_-30_0.05 | 6.7 / 20.0% | 60.0 / 47.8% | 33.6% | 0.41-0.75 | 0.69-0.98 | 76-86 / 66-74 | 49-51 | 0.64-0.99 | -0.060 | 0.141 | 25 |
| n_-45_-30_0.05+noprior | 14.4 / 25.6% | 63.3 / 60.0% | 40.8% | 0.41-0.75 | 0.52-0.85 | 69-81 / 59-69 | 51-59 | 0.61-1.03 | -0.062 | 0.165 | 32 |
| n_-45_-30_0.05+p20 | 12.2 / 20.0% | 60.0 / 48.9% | 35.3% | 0.41-0.75 | 0.69-1.00 | 75-87 / 65-75 | 47-50 | 0.48-0.99 | -0.060 | 0.141 | 26 |
| n_-45_-30_0.05+reachplans | 6.7 / 20.0% | 60.0 / 50.0% | 34.2% | 0.41-0.75 | 0.69-0.98 | 76-86 / 66-74 | 49-51 | 0.64-0.99 | -0.060 | 0.141 | 27 |
| n_-45_-30_0.05+reach | 12.2 / 15.6% | 55.6 / 56.7% | 35.0% | 0.41-0.75 | 0.68-0.97 | 75-86 / 65-74 | 49-53 | 0.48-1.00 | +0.009 | 0.141 | 26 |
| n_-45_-30_0.05+noprior_reach | 13.3 / 26.7% | 60.0 / 58.9% | 39.7% | 0.41-0.75 | 0.53-0.84 | 69-81 / 59-69 | 53-57 | 0.54-1.00 | +0.057 | 0.168 | 38 |
| u_-45_-30_0.05 | 26.7 / 31.1% | 66.7 / 57.8% | 45.6% | 0.95-1.01 | 0.92-1.15 | 62-78 / 49-66 | 52-59 | 0.69-1.07 | -0.039 | 0.115 | 115 |
| u_-45_-30_0.05+reach | 26.7 / 31.1% | 66.7 / 53.3% | 44.5% | 0.95-1.01 | 0.92-1.15 | 62-78 / 49-66 | 53-59 | 0.69-1.07 | +0.192 | 0.116 | 117 |
| u_-45_-30_0.05+split | 25.6 / 31.1% | 62.2 / 43.3% | 40.5% | 0.95-1.01 | 0.92-1.17 | 62-79 / 49-66 | 52-59 | 0.69-1.12 | +0.192 | 0.122 | 98 |
| u_-60_-45_0.05 | 55.6 / 32.2% | 50.0 / 31.1% | 42.2% | 1.23-1.40 | 1.12-1.27 | 24-33 / 9-20 | 96-104 | 0.66-1.03 | +0.205 | 0.164 | 55 |
| u_-60_-45_0.05+split | 15.6 / 16.7% | 40.0 / 28.9% | 25.3% | 1.23-1.40 | 1.11-1.33 | 25-33 / 16-21 | 96-107 | 0.65-1.00 | +0.178 | 0.165 | 43 |
| u_-60_-45_0.05+split3 | 41.1 / 40.0% | - / -% | 40.5% (2 of 4) | 1.40 | 1.16-1.18 | 25 / 11 | 98-100 | 0.65-0.67 | +0.211 | 0.169 | 10 |

- **Less prior at contact (`+noprior`) is the one lever that helps.**
  - +7.2 points over the 4 cells (40.8 % against 33.6 %; every cell up).
  - More natural at contact (U 0.52-0.85 against 0.69-0.98), with the same ready U (the ready pose keeps the
    prior).
  - Why is not traced. Likely the prior pulls the contact pose off the one the planner scored.
  - A weaker prior (`+p20`, 20 null-space iterations instead of 60) does nothing measurable.
- **The full split step improves no cell** (mean -5 points on -45 / -30, -17 on -60 / -45).
  - The glide is rest-to-rest at the cap's minimum time, and the stroke plan can only start where it ends. At 1.0
    that eats the run-up: "no contact point in reach" rose from 15 to 56 balls on -60 / -45.
  - A 30 % glide is a trade: 41.1 / 40.0 % against 55.6 / 32.2 % at 1.0.
  - A real split step needs the stroke planned from a moving arm. `check_plan` only takes rest starts, and that
    check was left alone.
- **The reach margin** (5 cm, plans + zone poses) is needed for this mount in both stances (section 6).
  - Upright it costs about 4.5 points on DeepMind at 2.0 only. That run predates the zone pull-in, but no upright
    zone pose was past the limit (margin +0.19 m).
  - Natural with no prior at contact it costs 1.1 points (39.7 % against 40.8 %).
  - The strokes-only version (`+reachplans`) did not keep the natural robot inside: the widest zone pose was the
    excess. That is why the zone pull-in was added.

## 5. Stage 4: the part

Full spec: `docs/research/ping_pong_tilt_1208/part.md`. Sketch: `mount_sketch_-45_-30_0.05.png` (runner-up
`..._-60_-45_0.05.png`).

**Geometry**

- A printed PETG adapter:
  - a **grip block** 30 x 24 x 117.5 mm that the fingers close on, as on today's handle;
  - a hollow **neck / socket** 36 x 30 mm with 3 mm walls, 52.5 mm long, at -45 deg to the block 50 mm past the TCP
    (about 30 mm past the fingertips).
- The paddle's handle is cut to a stub, then bonded and M4-bolted into the socket. The socket's flats key the -30
  deg twist.
- The face normal ends up 52 deg from the approach axis (today 90). The blade centre moves from (0, 0, 120) to
  (-85, 0, 135) mm in the tool frame.

**Mass:** 243 g on the gripper against 182 g today: adapter 93 g (neck 28 g, block 64 g), head 150 g. These are
assumed densities. I_yy about the TCP goes from 0.0025 to 0.0044 kg m^2.

**Clearance:** the smallest finger gap to the twin's finger hulls is 16 mm.

**Turning in the grip** (`grip.md`)

- **Friction alone holds no paddle, today's included.**
  - The pads' torsional friction holds 0.15-0.18 N·m about the pads' normal (25-30 N squeeze, mu_t 3 mm).
  - Swing torques about that axis reach 0.4-1.0 N·m (p99 0.16-0.45).
  - Ball hits peak at 2.4-6.3 N·m about that axis (median 2.4-3.4), assuming a 1 ms contact.
- **The paddle creeps** on hard swings and turns about **0.1-0.7 deg per hit** with this mount. Today's paddle turns
  0.1-1.4 deg: the adapter's inertia helps.
- **Spec:**
  - fingertip pockets in the block (2-3 mm deep, where a chalk test shows the tips land), so turning bears on a
    wall instead of friction;
  - a strap around fingers and block against the fingers being pushed open;
  - a tether.
- **Pull-out** (about 5 N against about 21 N friction) and **adapter bending** (about 0.85 MPa at the neck against
  PETG's ~50 MPa) are not the limits.
- **Bench-test before any robot use:** a torque at a lever with the width reading watched, and a ball strike. The
  pockets and strap are not modelled.

## 6. Safety: what the mount changes (all checks in force, 0 faults)

- **Person rule (reach).**
  - **The problem:** the longer, tilted paddle reaches past the radius the person rule assumes around the shoulder
    (1.10 m).
    - -45 / -30 upright goes 3.9 cm past it at 2.0 (DeepMind).
    - In the natural stance it goes 5-6 cm past at both caps.
    - The source is the widest (forehand) zone pose held between points, 1.16 m, and some strokes.
  - **What `--reach-margin 0.05` does** (opt-in; the person rule itself is not changed):
    - it refuses strokes whose paddle passes 1.05 m;
    - it pulls the widest zone point 14 cm toward the shoulder until its pose is inside.
  - **Result:** margin +0.19 m upright, +0.057 m natural (with no prior at contact; with the prior, +0.009 m: the measured arm trails its plan) natural.
  - **For the safety owner:** a mounted paddle needs the person rule's radius to grow by the mount's extra reach, or
    this margin on.
- **Table clearance.**
  - The upright -45 / -30 at 2.0 passes the table's body at 0.115-0.126 m (measured), against 0.157-0.167 m for run
    4. That is still above the gate's minimum.
  - It also takes more measured-paddle watch aborts (45-61 against 11-12 for run 4). The watch and the gate did
    their jobs.
  - The natural-stance mount runs stay at 0.14-0.17 m.
- **Joint 3 torque** (motor torque against the URDF limit).
  - At twin cap 2.0 every tilted mount takes joint 3 to **1.03-1.07** of its URDF torque (4 saturated ticks in one
    run).
  - Today's paddle: 0.67-0.75 upright and 0.84 natural.
  - At 1.0 it is 0.6-0.8.
  - This only matters for a future cap raise. The robot runs 0.3 rad/s.
- **Stuck routes.** With any rigid paddle model the rally could stop where no route back to a zone cleared the
  table, and then refuse every point (no unsafe motion, but no play). The route fallback above fixes it without
  relaxing a leg check. A robot-side equivalent (a refused zone route falls back to the ready pose) is worth adding
  to the rally routine, after review.

## 7. Stage 5: renders

In `docs/research/ping_pong_tilt_1208/`:

- `natural_vs_tilt_human_c{1.0,2.0}.{mp4,gif}`, `_sheet.jpg`, `.json`: run 5's natural stance | the -45 / -30
  mount (natural stance, no prior at contact) | the human reference (published joint angles), aligned on contact,
  from two cameras (side, behind the robot), 0.25x.
  - Cap 1.0 uses DeepMind shots, seed 2: the gentle seed-2 feed gave the mounted robot no return in 10 balls.
- `extra/natural_vs_upright_-60_-45_human_c1.0.*`: the runner-up mount, upright, at 1.0.
- The robots carry the adapter's parts as drawn boxes.

## 8. Datasets, models, installs

No download, no dataset, no model, no install this run (`uv pip` not used).

## 9. Verified vs assumed

**Verified in the twin, this run:**

- The default path and today's library key are unchanged (tests, and the run 4 / run 5 reproduction).
- The part's boxes are in the gate, the IK self-body check and the own-arm check, and its mass is on the twin
  (tests).
- The sweep numbers: 3 seeds x 30 x 2 shot sets x 2 caps per row, 0 faults in every valid run.
- The grip loads and the twin-side reach, clearance and torque numbers.

**Assumed:**

- The masses and densities (blade 150 g, wood 0.45, PETG 1.27 at 60 % fill).
- The 1 ms ball contact behind every peak torque.
- The friction numbers (squeeze 25-30 N, mu 0.425, mu_t 3 mm) come from the grip study, not this part.
- The pockets' and strap's holding.
- PETG strength.
- That the real fingertips land where the twin's hulls are.
- That the TCP-to-blade transform of a mounted paddle matches the model (needs a calibration on the robot).

**Not done:**

- Printing, weighing, any bench or robot test.
- The person-rule change for a mounted paddle (owner's call).
- Runs not counted (logs in `out/ping_pong/tilt_1208/matrix_invalid/`):
  - stuck in the pre-fix route loop or killed in it: -60 / -45 natural DeepMind at 1.0 and 2.0, -30 / +15 natural
    at 1.0, -45 / +30 natural DeepMind at 1.0, and the first attempts of -60 / -45 upright at 2.0 and -45 / -30
    natural;
  - two -45 / -30 natural runs whose worker pool hung (rerun, counted);
  - stopped after one seed ground on for over 2 h: `before_body` gentle 1.0, `n_0_0_0` at 1.0.

## 10. Next steps

1. **Bench the part before anything else:**
   - print the -45 / -30 adapter with fingertip pockets, weigh it, and update `mount.py`'s masses;
   - run the torsion test and a ball strike at the gripper (no arm motion);
   - calibrate the TCP-to-blade transform.
2. **Person rule for a mounted paddle:** the safety owner decides between a larger radius by the mount's extra reach
   and the `--reach-margin` planner constraint (twin-tested here).
3. **1.0 rad/s in the natural stance is still cap-bound.** The next lever is a stroke that can start from a moving
   arm (a real split step). That needs a reviewed extension of `check_plan` for moving starts, not a bypass.
4. **Wrist:** -60 / -45 removes the wrist deviation but raises the arm and costs DeepMind returns. A mount between
   the two (for example -50 / -40), or a two-position part, is the next screen.
5. **Joint 3 torque at higher caps** with the heavier part: check before any cap above 1.0 is considered.
