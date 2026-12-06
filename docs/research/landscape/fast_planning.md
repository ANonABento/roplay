# Fast planning + verification on the Thor: landscape and plan (2026-12-06)

Question: how do we get the pre-pick rehearsal (stance, up to 3 grips, collision-aware IK along
reach / grasp / lift / carry / drop / return, TOPP-RA, clearance gate) from ~120 s on the Thor down
to ~1-3 s, using the Thor's mostly idle GPU, with only ~3 CPU cores free?

**Short answer.** Split the rehearsal into three parts:
1. **Plan** with cuRobo v2 on the GPU, as one batched grasp-plan call over all grip candidates.
2. **Verify** the result kinematically with the existing MuJoCo meshes and the existing gate rules,
   on CPU, at the trajectory samples only.
3. **Simulate** only the grip close and lift with MuJoCo physics (a few hundred ms of contact). The
   whole 30 s skill no longer needs to be stepped.

cuRobo v2 has been Apache-2.0 since v0.8 and is actively developed (v0.9.0, November 2026). It is the
only candidate that documents a Jetson Thor (`sm_110`) deployment. It has a `plan_grasp`
(goalset → approach → grasp → lift with linear Cartesian tracking) that matches our pipeline almost
step for step. MuJoCo Warp is useful only for *batched* contact checks. It is not needed to reach the
target. None of the Thor timings below have been measured by us yet. Section 6 lists what to measure.

## 1. Where the time goes today (measured 12-06 on this Mac, M-series, one core)

The three golden 12-05 looks (`tests/test_rehearsal_speed.py::LOOKS`) were run with
`rehearse_grips(..., record=True, prior=False)` at HEAD `4b37118`, after the 2.6x speed-up and the
TOPP-RA re-timing. One of them was also run under cProfile.

| look | ok | wall (s) | sim time (s) | grips tried |
|---|---|---|---|---|
| cube_1205/right | yes | 6.7 | 27.7 | 1 |
| cube_right_1641/right | yes | 8.6 | 33.8 | 1 |
| cube_left_1446/left | yes | 21.0 | 37.2 | 1 |

The ~38 s Mac / ~120 s Thor figures are older or come from harder scenes. Thor ≈ 3.2x the Mac
per core, so these looks would take about 20-65 s on the Thor today.

Profile of cube_right_1641 (11.3 s under cProfile):
- **IK is about 50-60 %.** That is 250 `ArmIK.solve` calls. They run **16,286 mink QP iterations**
  (≈0.33 ms each, ~65 per solve). Inside them, 28,671 collision-limit row builds and 278k contact-normal
  Jacobians take ~3.1 s, and daqp takes only 0.65 s. Python overhead around the QP dominates, not the
  solver itself.
  - Cartesian line rehearsal (`cartesian.rehearse_poses` / `grab.line_reach`): 4.9 s.
  - Stance verification (`_verify`, `_reach_miss`): ~3.5 s.
- **Finger fit** (`fingers.fit_grip`, `_section`): ~1.1 s.
- **Physics:** 16,675 `mj_step` calls (33.8 s of sim at 2 ms) through `SimRobot._step`: ~1.6 s. The
  gate's `on_step` takes only 0.43 s in total for 3,336 checks.
- **RRT joint planner** (`jointplan`): 0.75 s. Import of toppra: 0.4 s, which is a one-off cost.

Consequences:
- Even a 10x faster CPU IK leaves several seconds on the Thor. The IK loop itself has to change, either
  to a batched GPU optimiser or to far fewer iterations.
- Physics stepping the whole skill (~1.6 s Mac ≈ 5 s Thor) on its own already exceeds the 1-3 s
  target. Only the contact phases should be stepped.
- Exact mesh-distance checks are cheap (~25-130 µs per check). Keeping them as the independent
  verifier costs very little.

## 2. Candidates

| name | what it gives us | licence | maturity (12-2026) | Thor / aarch64 | timings (published) | fit |
|---|---|---|---|---|---|---|
| **cuRobo v2** (NVlabs) | batched GPU IK (goalset), collision-free motion gen (IK + graph seeds + B-spline TrajOpt + TimeOpt), `plan_grasp` (approach/grasp/lift tracking a linear Cartesian path within a tolerance), `plan_pose_waypoints` (≤256 Cartesian poses), `plan_cspace`, attached objects, self-collision by spheres, world as cuboid/cylinder/capsule/mesh/voxel-ESDF, custom costs, C++ runtime | **Apache-2.0** from v0.8 (v0.7.x was the NVIDIA non-commercial licence: do not use) | v2 rewrite 2026 (arXiv 2603.05493), v0.9.0, last push 2026-11-20, API changed from v1 | **Documented:** export artifacts for `sm_110` "including an ARM64 Jetson Thor", build the C++ runtime on Thor with `CMAKE_CUDA_ARCHITECTURES=110`. Python path needs torch + CUDA 13 Warp on aarch64 (torch already runs on our Thor for SAM 3). No published Thor timings | Franka motion plan, mean incl. TimeOpt: **3.3 ms** RTX 5090, **20.8 ms** AGX Orin (C++, CUDA graphs, kinematic only). IK, 100-query batch on 5090: Franka 0.56 ms; dual UR10e 3.6 ms (8.5 ms collision-free); G1 humanoid 19 ms (138 ms collision-free). v2-Fast: 4.4 ms on a 5090 | **best fit.** Closest to our pipeline; batching covers 3 grips × 2 arms × stances in one call |
| Isaac ROS cuMotion | cuMotion library (cuRobo-derived) as a MoveIt 2 planner plus nvblox | NVIDIA Isaac ROS Software License (proprietary terms; read before commercial use) | Isaac ROS 4.x; tested on Thor T5000/T4000 with JetPack 7.1/7.2 | **Supported on Thor** (official matrix); a forum report shows the MoveIt launch broke on Thor until patched | none per platform ("a fraction of a second") | poor fit: brings ROS 2 / MoveIt / nvblox, which we don't run. Use cuRobo directly |
| **MuJoCo Warp (MJWarp)** | MuJoCo on GPU via Warp: kinematics, collision (CCD for meshes), Newton solver, `nworld` batching, per-world model variation (friction/mass draws) | Apache-2.0 | v4.1.0 (2026-12-01), co-developed by DeepMind + NVIDIA (Newton) | pure-Python wheel; `warp-lang` 1.20 ships `manylinux_2_34_aarch64` (CUDA 13). **No Thor/Jetson report found.** Docs: single mechanisms beyond ~60 DoF still being optimised; not differentiable | throughput tool; single-world latency is usually worse than CPU MuJoCo for small scenes (kernel launches) | **Tested 12-06:** our live10 twin (G2 + table, bin, items, nq 48, 27 convex meshes, 38 spheres, 14 JOINT equalities, elliptic cone, Newton, Euler + noslip 10) **loads with `put_model` and steps** in mujoco-warp 4.0.1 (CPU device on the Mac). Use: batch the grip close + lift under N pessimistic contact draws × grips |
| MJX (JAX impl) | MuJoCo in JAX, differentiable | Apache-2.0 | `mujoco-mjx` 4.1.0; MJX now also fronts MJWarp (`impl='warp'`) | jaxlib + `jax-cuda13-plugin` have aarch64 wheels; NVIDIA's JAX container lists Thor; pip JAX on Thor is unconfirmed (one forum crash report) | — | **poor fit:** convex-convex meshes should be under ~32 vertices, but our gripper hulls are 16-149 and the head is 2,708. Cylinders only collide with primitives. Use MJWarp |
| PyRoki (+ jaxls) | JAX kinematic optimisation: IK, collision costs (spheres/capsules), Levenberg-Marquardt, batched by `vmap` | MIT | 2025 paper (arXiv 2505.03728), last push 2026-04, not on PyPI | depends on JAX working on Thor (unverified) | claims 1.4-1.7x faster than cuRobo v1 IK; no ms numbers; "likely slower for collision-heavy" | backup for batched IK, offline data generation on the 5090 |
| **VAMP** (Kavraki lab) | SIMD (AVX2 / **NEON**) sampling planners (RRT-Connect, PRM, FCIT…), sphere robots vs spheres/cuboids/capsules/pointclouds (CAPT) | Apache-2.0 | active (push 2026-11), `vamp-planner` 0.6.4 (sdist only: builds from source) | NEON = runs on the Thor's ARM cores (build unverified on Thor) | Panda RRT-Connect median **35 µs** on one desktop core | CPU fallback for **joint-space** legs (retreat, home, carry). A new robot needs `cricket` code generation from the URDF plus a sphere model. No Cartesian line tracking |
| mink + daqp (today) | QP differential IK with collision rows | Apache-2.0 / MIT | in use | runs on the Thor | ~0.33 ms per QP iteration on the Mac in our setup | keep for the live servo checks and as a fallback; cut iterations (section 5) |
| Reach map / IK-seed database (ours: `roplay/motion/reach.py::ReachMap`) | per-arm grid of TCP cell × approach direction → best `q` and score | ours | exists (used for stance scoring) | trivial | lookup µs | densify offline on the 5090 (with cuRobo batched IK). Use as warm starts and goalset seeds; cuts iterations in any solver |
| Grasp database per item kind | grips that worked (`grips.jsonl`, `RealGripPrior`) | ours | exists | trivial | — | orders the goalset; doesn't reduce planning time by itself |
| Learned IK (IKFlow-style, diffusion seeds) | sample many IK solutions in ms | various | research | GPU | — | not needed once cuRobo is in. cuRobo's own seeding already covers it |
| Ruckig / TOPP-RA | timing of a fixed path | MIT | stable | CPU, µs-ms | — | keep TOPP-RA (ms). cuRobo also outputs time-optimal B-splines |

## 3. How our MuJoCo model maps into cuRobo

- **Robot.** cuRobo v2 builds from **URDF only**. We have `data/twin/g2/g2.urdf` and
  `g2_crs_omnipicker.urdf`. Spheres are fitted automatically per link mesh (MorphIt, `--sphere-density`).
  The self-collision ignore matrix comes from random joint sampling.
  - The twin's arms are already 38 spheres. Seed or compare the fit against those.
  - Torso links (`body_link2..5`), the head and the gripper links are convex meshes in MJCF. They need
    fitted spheres, plus a margin equal to the fit's protrusion error.
- **Joints to plan.** One arm (7) by default. Arm + torso (`body_joint1..5`) for the lean, with
  per-joint cost or weights in place of `TORSO_DAMP`.
  - Base shifts stay outside cuRobo, as a stance loop or virtual joints (`extra_links`). The stance
    search stays our code, but each stance becomes one more batch entry rather than a sequential solve.
- **OmniPicker linkage.** MJCF couples the fingers with polynomial `JOINT` equalities. cuRobo supports
  mimic joints, which are linear. We plan with the gripper **locked** at the phase's width (open 0.11 m
  on the approach, closed width while carrying), which is what `verify_in_scene` does now, so no coupling
  is needed. Pre-compute one sphere set per gripper width, or lock the finger joints at the width.
- **World.**
  - Table, bin, boxes and cylinders → cuRobo cuboids and cylinders.
  - Item meshes (`mesh_items.py`) → cuRobo meshes. This needs Warp's mesh backend in the C++ runtime;
    the docs say a cuboid-only export doesn't.
  - Unseen space (`keepout`) → a voxel grid, or cuboids built from its occupancy. Alternatively, cuRobo's
    depth → TSDF → ESDF could later replace both from the head camera.
- **Rules we enforce today.**
  - World gap (`COLLISION_GAP`) and self gap (`SELF_GAP` 12 mm) → per-pair activation distances.
  - Pads-may-touch-the-item (`TOUCH_GAP` for non-pad parts) → `disable_collision_links` /
    `grasp_contact_link_names` during the grasp, plus our verifier for the 5 mm non-pad rule.
  - Held item → attached object.
  - Joint safe ranges → joint limits.
  - The `|a|+|b|` wrist rule and "elbow must not straighten" → a custom cost or constraint
    (`docs/guides/custom_cost.rst`).
  - The natural-elbow null-space pull → a cost term with an elbow-height and side target.
  - The TCP straight-line approach and lift at our speeds → `plan_grasp` path tolerance. The default is
    2 cm / 10°; tighten it to our needs and measure.
- **Output.** Joint B-splines, sampled to `(t, q)`, feed the existing gate check, the tube and the
  real replay unchanged.

## 4. What must stay physics vs pure kinematics

| check | why | how fast |
|---|---|---|
| reach, approach, carry, drop-lower, retreat, home: clearances to world, self and unseen space | geometry only; the arm tracks well in position mode | **kinematic**: FK at each trajectory sample + `mj_geomDistance` on the real meshes (the gate's rules), CPU. Plan with cuRobo spheres, verify with MuJoCo meshes: two independent geometries, which is a feature |
| finger close on the item (contact, stall width), lift + hold (slip, twist out), held item touching nothing during transport | contact/friction outcome; can't be computed kinematically | **physics**, only these ~1-3 s of sim (≈500-1,500 steps). CPU MuJoCo ≈ 0.1-0.3 s on the Thor per run. Run the ~4 pessimistic contact draws from `grip_realism.md` in parallel: 3 CPU processes, or one MJWarp batch (`nworld` = draws × grips) |
| release into the bin (item falls inside) | outcome of a drop | physics, short (≤1 s sim), or a geometric "release point above bin interior" check |
| torso lean sag (`LEAN_SAG`), tracking lag | dynamics, but already a margin | margin in the kinematic check (as today) |

What disappears: physics-stepping the ~30 s of free-space motion (≈16k steps).
The rehearsal's `traj` stays the sampled plan, so the tube and replay don't change.

## 5. Target pipeline and time budget on the Thor (estimates, unverified)

| step | where | estimate |
|---|---|---|
| scene → cuRobo world update (cuboids, meshes, keepout voxels); warm planner resident since boot | GPU / 1 core | 10-50 ms |
| `plan_grasp` batch: (≤3 grips) × (arms) × (stance candidates) → approach / grasp / lift | GPU | 50-300 ms (Orin ≈ 21 ms per Franka plan in C++; Thor's FP32 is ~1.5x Orin's (8.1 vs 5.3 TFLOPS); Python + batch + 7-DoF + spheres add overhead) |
| carry → drop pose (`plan_pose`, item attached), retreat + home (`plan_cspace`) | GPU | 50-200 ms |
| kinematic gate on ~300-600 samples with exact meshes | CPU | 50-200 ms |
| grip close + lift physics, 4 contact draws for the chosen grip (fall back to the next grip on fail) | CPU ×3 or MJWarp | 150-500 ms |
| TOPP-RA / sampling | CPU | 10-50 ms |
| **total** | | **~0.4-1.3 s** (target 1-3 s leaves room for a second grip's physics) |

Risks:
- First-call warm-up and CUDA-graph capture take tens of seconds. The planner must be a long-lived
  service warmed at boot, like the Edge-LLM service, and the scene sizes must be fixed so graphs aren't
  re-captured.
- GPU sharing with SAM 3 / the VLM. Planning happens after the look, so this is probably fine, but it
  must be measured.
- cuRobo's spheres differ from the twin's meshes. A plan can fail our exact verifier. Mitigate with a
  sphere margin, and on failure re-plan with that pair's gap raised.
- `plan_grasp` tolerance vs our straight-line TCP rules.

**CPU-only stopgap** (no new deps, worth a day while cuRobo is prototyped):
- Warm-start every line solve from the `ReachMap` and from the previous sample.
- Solve the Cartesian line at fewer points and check the joint interpolation between them with the
  cheap mesh distances.
- Build collision rows once per solve, not once per iteration, when the arm moved less than X mm.
- Stop physics-stepping the free-space motion (section 4).
- Expect ~3-5x. That gets the Thor near 5-15 s, not 1-3 s.

## 6. Recommended plan

1. **Mac, no GPU (1-2 days).**
   - (a) Split the rehearsal into kinematic legs + physics contact windows behind a flag, and
     check verdicts against `rehearsal_1205_golden.json` plus the twin grasp bench. This is needed for
     any path and alone removes ~1.6 s (Mac) / ~5 s (Thor) of stepping.
   - (b) Turn the gate into a function over `(t, q)` samples, reusing the gate's rules and keepout.
   - (c) Write the G2 → cuRobo exporter: URDF + locked gripper widths + MuJoCo scene → cuRobo
     world YAML (cuboids, cylinders, meshes, keepout voxels).
2. **5090 laptop (2-4 days).**
   - (a) Install cuRobo v0.9 (`uv pip install .[cu13-torch]`).
   - (b) Fit G2 spheres (MorphIt) and compare them against the twin's arm spheres and convex hulls.
     Report the max protrusion per link.
   - (c) On the 3 golden looks plus ~50 random tabletops (`random_tabletop`):
     - Run `plan_grasp` batched over all grips / arms / stances, then carry / home.
     - Run every result through our exact kinematic gate plus the contact windows.
   - Metrics:
     - plan time p50/p95 (Python and C++ runtime)
     - success vs today's planner on the same scenes
     - gate pass rate of cuRobo plans
     - path length and leader-joint travel (the natural-motion floor)
     - min clearance
   - Pass: ≥ today's success, ≥95 % of cuRobo plans pass our gate, p95 under 100 ms.
   - (d) In parallel: MJWarp batch of the close + lift windows (N draws × 3 grips) against 3 CPU
     processes. Keep whichever is faster at N ≤ 12.
3. **Thor (on the batched robot day, or idle-robot compute per the Thor-as-compute rules).**
   - (a) Check JetPack / CUDA / torch versions. Install cuRobo (Python, CUDA 13 Warp aarch64 wheel).
     If the Python path fights the platform, export the `sm_110` artifacts from the 5090 and build the
     C++ runtime on the Thor as the cuRobo docs describe.
   - (b) Run the cuRobo benchmark smoke (`run_benchmarks.py --suite motion`) to get Thor vs Orin
     numbers.
   - (c) Run our G2 planner on the recorded looks.
   - Measure:
     - warm plan latency p50/p95 with SAM 3 and the VLM resident
     - warm-up time at boot
     - GPU memory
     - CPU cores used
     - end-to-end rehearsal wall time
   - (d) Optionally `pip install mujoco-warp warp-lang` and time the batched contact windows on the
     Thor GPU against 3 CPU processes.
4. **Switch-over.**
   - cuRobo plans + exact kinematic gate + physics contact windows become the rehearsal. The old
     mink planner stays as a fallback for scenes where cuRobo fails, and mink IK stays for live checks.
   - Keep the real replay, the 100 mrad tube and the 0.3 rad/s cap unchanged. Only the time to produce
     the rehearsed `(t, q)` changes.
5. **Later.**
   - Densify the `ReachMap` with cuRobo batched IK on the 5090 (goalset seeds).
   - Depth → ESDF in cuRobo in place of hand-built keepout.
   - VAMP only if the GPU path is blocked: CPU NEON joint-space legs, Cartesian legs still need IK.

## 7. Honest unknowns

- No published or measured cuRobo, MJWarp or JAX timing on a Jetson Thor. The Thor path is documented
  by cuRobo (C++ runtime, `sm_110`) but not benchmarked publicly.
- MJWarp: verified only that our scene loads and steps on the **CPU** Warp device (Mac). No Jetson
  report found, and GPU behaviour on Thor is untested.
- JAX on the Thor via pip is unconfirmed (forum crash report). NVIDIA's JAX container claims Thor
  support.
- cuRobo's linear tracking tolerance, custom costs for the wrist / elbow rules and the polynomial
  gripper linkage need to be tried on our robot. The mapping in section 3 is from reading the v0.9
  source and docs.
- The Thor robot was off on 12-06 (SSH timed out), so installed JetPack / CUDA / torch versions were
  not re-checked.

## Sources

- cuRobo repo, README (v2 rewrite, Apache-2.0, v0.7.8 pin for v1): https://github.com/NVlabs/curobo
- cuRobo v0.7.8 licence (NVIDIA non-commercial): https://github.com/NVlabs/curobo/blob/v0.7.8/LICENSE
- cuRobo docs: https://nvlabs.github.io/curobo/latest/ · installation: https://nvlabs.github.io/curobo/latest/getting-started/installation.html · robot model / sphere fitting: https://nvlabs.github.io/curobo/latest/getting-started/build_robot_model.html · benchmarks (5090 / Orin): https://nvlabs.github.io/curobo/latest/reference/benchmarks.html
- cuRobo C++ runtime export incl. Jetson Thor `sm_110`: `docs/guides/export_cpp_runtime.rst` in the repo (https://github.com/NVlabs/curobo/tree/main/docs/guides)
- cuRoboV2 paper: https://arxiv.org/abs/2603.05493
- Isaac ROS cuMotion: https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_cumotion/index.html · licence: https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_cumotion/blob/main/LICENSE · Thor launch issue: https://forums.developer.nvidia.com/t/isaac-manipulator-on-jetson-thor-isaac-ros-cumotion-moveit-fails-to-launch-while-other-isaac-ros-packages-work-correctly/356654 · Isaac ROS 4.0 for Thor: https://forums.developer.nvidia.com/t/nvidia-isaac-ros-4-0-for-thor-has-arrived/352109
- MuJoCo Warp: https://github.com/google-deepmind/mujoco_warp · docs: https://mujoco.readthedocs.io/en/latest/mjwarp/index.html · PyPI: https://pypi.org/project/mujoco-warp/
- MJX feature parity / mesh limits: https://mujoco.readthedocs.io/en/latest/mjx.html
- Warp installation (aarch64 wheels, CUDA 13): https://nvidia.github.io/warp/latest/user_guide/installation.html · PyPI: https://pypi.org/project/warp-lang/
- JAX on Thor: https://forums.developer.nvidia.com/t/how-to-install-jax-0-5-3-on-jetson-thor-device/362519 · NVIDIA JAX container notes: https://docs.nvidia.com/deeplearning/frameworks/jax-release-notes/rel-26-01.html
- PyRoki: https://github.com/chungmin99/pyroki · paper: https://arxiv.org/abs/2505.03728
- VAMP: https://github.com/KavrakiLab/vamp · paper: https://arxiv.org/abs/2309.14545
- Jetson Thor specs: https://developer.nvidia.com/blog/introducing-nvidia-jetson-thor-the-ultimate-platform-for-physical-ai/ · FP32 estimate: https://forums.developer.nvidia.com/t/how-the-2070-tflops-of-jetson-agx-thor-t5000-is-calculated/342806
- Our measurements: scratch scripts (not committed) ran `rehearse_grips` on `tests/test_rehearsal_speed.py::LOOKS` and loaded `data/robot/a1/live10/scene.yaml` into mujoco-warp 4.0.1 (CPU).
