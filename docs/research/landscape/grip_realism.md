# Grip realism: the twin says "held", the real gripper slipped (landscape, 2026-12-05)

Scope: why the MuJoCo twin's grip verdicts are optimistic for the OmniPicker, what the field offers
(2025-2026), what to measure on robot day, and what to do offline. Builds on
`docs/research/sim_realism.md` sections 4-7 (bench, squeeze-out depth, solver A/B), which this does
not repeat.

**Status (merged into g2-runtime branch `grip-realism-merge`, 2026-12-06):** the grid replay
(`python -m roplay.sim.calib.grip_grid`) and the fitted twin defaults are in (pads mu 0.425, torsion
3 mm, 3.75 N*m ~ 25 N, pad x item contact pairs so item friction reaches the grip). The pessimistic
contact draws (`roplay.sim.rehearse.PESSIMISTIC_DRAWS`) are **opt-in**: `ROPLAY_GRIP_DRAWS=on` or
`grip_draws: on` in configs/motion_timing.yaml (default off; with them on, the twin refused the 12-05
side50 and top grips that held on the robot). The fitted reading offset (+4.7 mm, sd 1.0 mm) is an
estimate only: `reading_offset_real_m` stays null until approved / the gauge-block test.

## 1. What we have, and why it is optimistic

**What the rehearsal runs with.** Nothing outside `roplay/sim/calib` calls `use_grip_contact`, so
every rehearsal uses the built default (`roplay/sim/g2_model.py`): pad friction `[1.5, 0.02, 0.002]`,
condim 4, pad priority 0, stiff `solref (0.004, 1)` (2x the 2 ms step: the stiffest MuJoCo
recommends), elliptic cone, `impratio 10`, `noslip_iterations 10`, grip torque 6 N·m (about 40 N,
a placeholder), vendor convex-hull pads, `multiccd` off. `BENCH_FIT` (CAD pads, mu 0.3,
priority 1) exists, but only the calib scripts use it.

**Five reasons the twin holds more than the robot does, each one checkable:**

| # | Hypothesis | Evidence / size |
|---|---|---|
| H1 | **Squeeze force too high.** The twin squeezes with about 40 N; AgiBot's manual gives the OmniPicker **30 N max**, and we never measured force at our stall (position-mode servo, stalled about 13 mm short of its command). | Spec [1]. Twin holding capacity is at least 1.33x too high before friction comes in. |
| H2 | **Pad friction 1.5, and it applies to every item.** With priority 0, MuJoCo takes the *max* of the two geoms' frictions [2], so every item gets 1.5. Rubber pads on printed cardboard, painted plastic or a cold can are more like 0.4-0.9 (unmeasured). The bench fit itself landed at 0.3. | Combined with H1, linear friction capacity is about 2.5-5x too high. |
| H3 | **Torsional friction 0.02 m on a one-point contact.** condim 4 resists twisting about the contact normal with mu_t·N, where mu_t is a length. With `multiccd` off, a hull pad on a box face makes **one contact point** per pad, so all of the anti-pivot moment comes from this number. A real pad loaded on its edge or tip has a patch a few mm across, so mu_t is about mu·(2/3)·a, roughly 1-4 mm. | The twin resists pivoting about 5-20x more than the robot. An item held off its centre of mass, as in a side grip near a face, swings out on the robot but not in the twin. |
| H4 | **No-slip pass plus impratio 10.** MuJoCo's docs say noslip "suppress[es] the drift or slip caused by the soft-constraint model" and is "no longer solving a well-defined optimization problem" [2]. In our A/B (sim_realism section 7), any noslip > 0 or impratio 10 turned every can replay into "held". | Known; turning it off trades the error for creep (1-2 mm/s), so it is not the fix on its own. |
| H5 | **Geometry and edge loading.** Rigid hull pads, no rubber compression, fingertips that sweep on an arc and splay into a V. The robot squeezes cans out with the centre 25-33 mm behind the tips; the twin only below about 19 mm (sim_realism section 5). | Known for round items. Flat items are untested on the default contact. |

**The two slips, read against the log** (`~/roplay_data/thor_1205/roplay/a3/grips.jsonl`):

- **12-05 cube, `side25` (slipped) vs `side50` (held), same cube, same day.** The `steps` field
  (commanded, settled) is `[68.7, 81.4]` mm for the slip and `[67.6, 81.9]` for the hold. Both real
  grips stalled at about **81-82 mm** on a 70-71 mm cube. The slip's `gap_m` of 67.9 mm is the
  fingers closing on air after the cube left, so it is not a stall. The twin's 76 mm stall is the
  same physical pose once you allow for the reading convention: twin tip gap is about reading + 7 mm,
  real pad gap about reading + 1.6 mm, so a real reading sits about 5.4 mm above the twin's, and
  76 + 5.4 = 81.4. So the **geometry at the stall agreed**, and the difference is holding (H1-H3).
  Both stalls sat about 11 mm wider than the cube, so the contact was where the V's faces converge:
  a line contact near the tips, not a pad pressed flat on the face. That is edge loading, and it is
  exactly where H3's single-point torsion is most wrong.
  - What differed: the slipped grasp point was 36 mm from the cube's centre, against a half-width
    of 37.9 mm, so the TCP was almost at the face. The held one was 27 mm from centre, about 9 mm
    more finger in the cube. Less pad on the item means a smaller patch and lower real torsion and
    friction.
  - **Main hypothesis (H3 + H1):** the cube pivoted about the line between the two pads and/or slid
    toward the tips under gravity plus lift acceleration. The twin's 0.02 m torsion and 40 N
    squeeze hid both.
  - The top grip held because the table side of the fingers and a centred grasp put the lever arm
    near zero.
  - Note: `reading_offset_real_m` is still `null`. The stall gate's expected value is about 5 mm off
    on the robot until the gauge-block test fills it.
- **12-04 full can (0.37 kg), stalled at a reading of 71 mm, about 10 mm wider than the can.** Same
  V contact. This is the known squeeze-out geometry (H5), with a heavy item, H2 (mu 1.5 on aluminium)
  and H4 holding it in the twin. The lift acceleration adds load on top of 3.6 N of weight.

## 2. Landscape (2025-2026)

| Name | What it does | Licence | Maturity | Compute | Link |
|---|---|---|---|---|---|
| MuJoCo 4.0.x, tuned (ours) | Soft contact; condim 3/4/6; elliptic cone; noslip; `priority` and friction mixing; `multiccd` for several points per convex pair; `solimp` width gives pad "give" | Apache-2.0 | Production | CPU, ms | [2] |
| MuJoCo Warp (MJWarp) | GPU MuJoCo, same contact model: runs a DR ensemble of rehearsals in parallel on the 5090 | Apache-2.0 | 2025-26, in Newton | GPU | [3] |
| Newton (NVIDIA/DeepMind/Disney) | Warp engine with MJWarp solver plus **hydroelastic** patch contact (deterministic since 1.5), VBD | Apache-2.0 | 1.x, moving fast | GPU | [3][4] |
| Drake hydroelastic + SAP | Pressure-field patch contact: friction and torsion come from real patch area. Documented argument for padded grippers [5] | BSD-3 | Mature | CPU, slower than MuJoCo | [5][6] |
| IPC / IPC-GraspSim | Barrier contact with compliant jaws: F1 0.85 on real parallel-jaw robustness vs Isaac Gym and analytic models, at 1.5x Isaac's compute (8000x the analytic models') | MIT (IPC toolkit) | Research 2022 | Slow (seconds/grasp) | [7] |
| Isaac Sim / Lab (PhysX 5) | SDF meshes, patch friction. 60/90 grasp retention in a 2026 sim-only test where MuJoCo got 0/90 at 2 ms (vendor paper, not a real-robot test) | NVIDIA / BSD-3 | Production | GPU | [8] |
| RLWRLD RIL-grasp-sim (internal, 5090) | MuJoCo grasp sim with contact-guided MPPI | Internal | Internal | GPU | 5090 `~/rlwrld-ro` |
| NVIDIA GraspGen | Diffusion grasp generator plus on-generator discriminator; 3 grippers (Robotiq 2F-140, Panda, suction); custom grippers need a URDF and a retrain via GraspDataGen | Code: NVIDIA (no OSS licence named; ask NVIDIA Research Licensing); dataset CC BY 4.0 | 2025, active | Inference about 20 Hz; training 8xA100 | [9] |
| Contact-GraspNet | 6-DoF grasps from point clouds (trained on ACRONYM) | NVIDIA non-commercial (verify) | 2021, widely used | GPU, about 0.2 s | [10] |
| AnyGrasp SDK | Grasp detection and tracking; library licensed per machine through an application form | Licensed binary | Mature | GPU | [11] |
| GraspNet-1Billion / ACRONYM / EGAD | Real cluttered grasp labels / 17.7M sim grasps (flex) / evolved test objects (49 printable) | 1B: check graspnet.net (NC likely); ACRONYM CC BY-NC 4.0; EGAD BSD-3 | Datasets | n/a | [10][12] |
| AnySkin | Magnetic skin on fingertips; **92 % slip detection on unseen objects** (LSTM, 100 Hz) on an RG-2 parallel gripper; skin swaps in about 12 s | Open source | 2024-25 | MCU | [13] |
| FORTE / A-SLIP | Barometric fin-ray fingers (slip from signal band power) / acoustic slip on parallel jaws | Research | 2025-26 | MCU | [14][15] |
| OmniPicker 3 | 140 N, 110 mm stroke; one reseller claims tactile | Product | Announced 10-2026 (reseller data) | n/a | [16] |

What sim-to-real grasp work agrees on:

- **Patch-based compliant contact predicts holding better than point contact.** IPC-GraspSim and
  Drake's own rationale both say so [5][7].
- **Friction thresholds in soft-constraint MuJoCo are biased.** A vendor benchmark on a Panda cube
  lift shows MuJoCo slipping at 1.1x the critical mu [17], the opposite sign to ours (we hold too
  well, because of noslip and impratio). Either way, calibrate the margin, not the coefficient.
- **The same engine name hides different contact physics** (PhysX TGS vs MJWarp soft constraints),
  so published engine rankings don't transfer [8].
- No 2025-26 study found that fits a learned residual on top of a grasp simulator from a few real
  outcomes. TossingBot's residual physics is the template [18].

## 3. Ranked recommendations

1. **Measure four numbers, then set the twin from them, not from fits** (robot day, section 4): the
   reading offset, the stall force vs command depth, pad mu per item material, and pad torsion mu_t.
   Put them into `GripContact` as the default: torque so the squeeze matches the measured force,
   `pad_priority=1` with the measured mu (per material class, through the eyes' friction bands,
   `perception/eyes/physics.py`), and torsion set from the measured patch. This attacks H1-H3
   directly and needs no new engine.
2. **Lift probe on the robot (cheap, general).** After the stall, lift 1-2 cm, hold 0.3 s, and watch
   the width reading. The servo is still driving inward, so any slip or pivot shows as the reading
   falling. A fall over about 0.5 mm, or the 12-05 signature of the reading going to the command,
   means put it down and regrasp with the next family. The signal is already logged (`gap_m`
   caught the 12-05 slip); this only moves the check before the carry.
3. **Pessimistic rehearsal ensemble.** Rehearse only the close, settle and lift-probe segment under
   about 4 contact draws (mu x0.6-1, force x0.7-1, mu_t x0.2-1, mass x1-1.5). Pass only if all of
   them hold. CPU cost is about 4x a short segment; MJWarp on the 5090 if it becomes the bottleneck.
   This turns "held in the nominal twin" into "held with margin", which is general rather than
   per-case.
4. **Physics margins as features plus a learned correction** (offline, section 5). Analytic
   margins (friction, torsion, wedge) per candidate, then a logistic correction fit on
   `grips.jsonl`, replacing the family-level `RealGripPrior` once there are about 50 real tries.
5. **Patch contact, later.** Enable `multiccd` on the pads, or try Newton hydroelastic (or Drake)
   on the bench cases. Only worth it if the calibrated point-contact twin still misses the 12-05
   pair. RIL-grasp-sim is worth a look first, since it is in-house MuJoCo.
6. **Tactile, if slips persist after 1-3:** AnySkin skins on the OmniPicker fingertips (open,
   cheap, slip detection proven on a parallel gripper), or the OmniPicker 3 if AgiBot confirms
   tactile. Learned grasp nets (GraspGen etc.) don't target this failure: they rank geometry, all
   need a retrain for the OmniPicker's V fingers, and the licences are mostly non-commercial.

## 4. Robot-day protocol (~45 min, gripper plus one arm)

Kit: gauge blocks or calipers-set blocks (30/50/70/90 mm), a digital push-pull force gauge or
luggage scale (0.1 N), chalk or lipstick (contact patch), string, a 10 cm stick, coins or a
water-filled cup as added mass, phone at 240 fps on a tripod, and tape fiducials on the cube.
Log every test to `/data/roplay/calib/`, together with the width reading (and the GDK effort) at
the highest rate the GDK gives.

| Min | Test | Trials | Gives |
|---|---|---|---|
| 0-8 | **Gauge blocks:** close on each block, held centred; read the width. Chalk the block faces: the mark on the pad shows where the contact patch is and how big it is. | 4 blocks x 2 | `reading_offset_real_m`, `centre_offset_m`, contact patch size and location (H3, H5) |
| 8-16 | **Stall force:** force gauge between the pads; command 2 / 5 / 12 mm inside contact, plus closed (0.0). | 4 x 3 | Force vs command depth and saturation (H1); GDK effort-to-force map |
| 16-26 | **Pull test (mu):** grip cube, can (full) and cup at the planned depth; pull along the approach with the gauge until it slides. mu = F / (2N). | 3 items x 3 | Per-material mu (H2) |
| 26-32 | **Torsion test (mu_t):** tape the stick across the gripped cube; pull the string at 5 cm until the cube turns. mu_t = M / (2N). Do it once with a deep grasp and once with a near-face grasp. | 2 x 3 | mu_t vs pad engagement (H3) |
| 32-45 | **Replay the 12-05 pair** (`side25` and `side50` on the cube, same spot, fresh frame each time). Film the slow-mo side-on along the closing axis. Then add mass to the held grasp until it slips. | 2 x 3, plus 1 | Pivot or slide; whether it goes during the close, the settle or the lift accel; holding capacity |

Three trials per condition gives mu to about ±15 %, enough to set the twin's margin. Video
answers H3 vs H5 directly: rotation about the pad line means torsion, translation toward the tips
means wedge or friction.

## 5. Offline plan with `grips.jsonl` (no robot)

1. **Replay the 12-05 pair now** (`roplay/sim/calib/replay.py` plus `tries.py`; the A3 records hold
   `grasp_tcp_base`, `approach_base`, extents and steps). Run DEFAULT vs {mu 0.6, priority 1} x
   {torque scaled to 30 N} x {mu_t 0.02, 0.005, 0.002} x {multiccd on/off}. Pass: `side25` slips
   while `side50` and the 12-05 top grip hold, and the robot bench stays at 8/8. That tells which
   of H1-H3 is enough before robot day, with the caution that 2 tries are only a smoke test.
2. **Fit the reading offset from logs.** Compute twin-predicted stall vs real stall for every logged
   try (A1 thor_logs plus A3). If the about 5.4 mm offset holds across tries, fill the calib before
   the gauge blocks confirm it.
3. **Log the features that matter** in `grip_log`: pad engagement (`Fit.engage_m`), contact z,
   stall minus item width, tilt, lever arm from the pad line to the item's centre of mass along
   gravity, estimated mass, the width trace through the lift probe, and lift acceleration.
4. **Margin model.** For each grip, compute
   - s_f = 2·mu·N / (m(g + a)·sin θ_load + wedge term), and
   - s_t = 2·mu_t·N / (m·g·d).

   Fit P(held) = σ(w0 + w1·log s_f + w2·log s_t + family terms) with strong priors on
   `grips.jsonl` (twin tries as weak data, robot tries as truth). Use it to rank and the ensemble
   rehearsal to veto. Every new robot try refits it, so the pipeline improves itself without
   hand-tuned grasps.

## 6. Open questions

- Is the OmniPicker's 30 N available at our stall (position error about 13 mm), or does the servo
  limit current lower? Does the GDK expose current, or only the "effort" that spikes to about 22?
- Real pad material and texture: a groove pattern changes mu_t and edge behaviour. Do the pads wear
  or pick up dust over a day?
- Do the fingertips splay under load (sim_realism section 5, item 1)? That would make every stall
  an edge contact on wide items.
- Does `multiccd` change the twin's verdicts, or only make them noisier? Check on the bench cases.
- OmniPicker 3 (140 N, tactile?): is it worth a hardware swap for demo 2's heavier items?

## Sources

[1] AgiBot OmniPicker manual: https://agibot.com/filepage/265.html ; RobotShop listing: https://www.robotshop.com/products/agibot-omnipicker-adaptive-gripper
[2] MuJoCo modeling docs (preventing slip, noslip, friction mixing, solref): https://mujoco.readthedocs.io/en/latest/modeling.html
[3] Newton announcement (MJWarp, hydroelastic): https://developer.nvidia.com/blog/announcing-newton-an-open-source-physics-engine-for-robotics-simulation/
[4] Newton releases: https://github.com/newton-physics/newton/releases
[5] Drake contact modelling: https://drake.mit.edu/doxygen_cxx/group__drake__contacts.html
[6] Castro et al., unconstrained convex compliant contact (SAP): https://arxiv.org/abs/2110.10107
[7] Kim et al., IPC-GraspSim (ICRA 2022): https://arxiv.org/abs/2111.01391
[8] GS-Playground (2026, sim-only grasp retention by engine): https://arxiv.org/abs/2604.25459 ; dexterous manipulation review (engine-name caveat): https://arxiv.org/abs/2610.33486
[9] GraspGen: https://arxiv.org/abs/2507.13097 , https://github.com/NVlabs/GraspGen
[10] Contact-GraspNet: https://arxiv.org/abs/2103.14127 ; ACRONYM (CC BY-NC 4.0): https://sites.google.com/view/graspdataset
[11] AnyGrasp: https://arxiv.org/abs/2212.08333 , https://github.com/graspnet/anygrasp_sdk
[12] EGAD (BSD-3): https://arxiv.org/abs/2003.01314
[13] AnySkin: https://any-skin.github.io , https://arxiv.org/abs/2409.08276
[14] FORTE: https://arxiv.org/abs/2506.18960
[15] A-SLIP: https://arxiv.org/abs/2604.08528
[16] OmniPicker 3 (reseller specs): https://globaldronehq.com/products/agibot-omnipicker-3-gripper
[17] MotrixSim grasp contact benchmark (vendor): https://motrixsim.readthedocs.io/en/latest/user_guide/overview/grasp_contact_bench.html
[18] TossingBot residual physics: https://arxiv.org/abs/1903.11239
