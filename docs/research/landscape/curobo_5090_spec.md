# cuRobo on the 5090: what to run and the pass / fail spec (2026-12-06)

Step 2 of `fast_planning.md` section 6. Step 1 (Mac, no CUDA) is done on branch `fast-planning-step1`:

- `roplay/sim/split.py`: the split rehearsal behind `ROPLAY_REHEARSAL_SPLIT` (default off = today's
  rehearsal, bit for bit). `on`: reach, retreat and the way home run kinematically and are checked at their
  samples; the contact windows stay physics. `carry`: the carry is kinematic too.
- `roplay/sim/gate_traj.py`: the clearance gate as a function over a trajectory's samples. It uses the
  same `ClearanceGate` rules, gaps and keepout. There is no physics stepping.
- `roplay/sim/curobo_export.py`: the G2 -> cuRobo export.
- `scripts/curobo_5090_bench.py`: export / plan / verify.

## Run on the 5090

```bash
# on the 5090 laptop, in a roplay checkout of fast-planning-step1 (third_party symlinked as usual)
.venv/bin/python -m roplay.sim.g2_model                 # twin + g2.urdf for this MuJoCo, if not built yet
.venv/bin/python scripts/curobo_5090_bench.py export    # CPU: 5 golden looks -> out/curobo/<look>/
# cuRobo v0.9 (Apache-2.0; NOT v0.7.x, which is non-commercial) in its own venv:
git clone https://github.com/NVlabs/curobo && cd curobo && uv venv --python 3.11 && . .venv/bin/activate \
  && uv pip install .[cu13-torch] && uv pip install pyyaml numpy
python <roplay>/scripts/curobo_5090_bench.py plan --out <roplay>/out/curobo --repeats 20   # GPU
.venv/bin/python scripts/curobo_5090_bench.py verify    # back in roplay's venv: our gate -> out/curobo/spec.json
```

`plan --dry-run` uses the skills' own paths as the "plans". It checks export -> verify end to end on any
machine. On the Mac on 12-06 it ran on 22 legs from the 5 looks: 22/22 passed the fresh verifier, which
matches each leg's check inside the rehearsal. Today's verdicts are 4 PASS and 1 FAIL (cube_right_1641:
the carry slip, a physics outcome; its free legs pass).

What the 5090 run needs:

- CUDA 13 (driver >= 580) and cuRobo v0.9 with torch.
- The roplay repo at this branch, for `export` / `verify` (mujoco, scipy, pyyaml; no GPU).
- About 1 hour. Warm-up and CUDA-graph capture take tens of seconds per planner. The script builds one
  planner per (robot config, world) pair, about 4 per look.
- **The `Planner` adapter in the bench script is written against cuRobo v1's API**
  (`MotionGen.plan_single_js`). The v2 docs name `MotionPlanner` / `warmup` / `plan_pose` / `plan_grasp`,
  but on 12-06 they did not show v2's joint-space call or its config loader (`resolve_config`). If v1's
  import fails, the adapter stops and prints what the installed `curobo` exports. Fill in
  `Planner._init_v2` / `plan` from v2's `examples/getting_started`. The exported YAML uses v1's schema too:
  `robot_cfg.kinematics` with `collision_spheres`, `lock_joints` and `cspace`, and world
  `cuboid` / `cylinder` / `mesh` entries with pose `[x, y, z, qw, qx, qy, qz]`. v2 may need its keys
  renamed.

## Pass / fail (verify writes it to spec.json)

| line | rule | how it is measured |
|---|---|---|
| success | >= today's | Count the legs whose cuRobo plan passes our gate. This must be at least the number of legs whose skills' path passes the gate. Every look that passes today must have every leg planned and passing. |
| gate pass rate | >= 95 % of cuRobo plans | `TrajectoryGate.check_leg` on the plan's samples (dt 10 ms), from the leg's own start state, with the held item carried rigidly. Uses the gate's rules and gaps (world 20 mm, self 8 mm, no entry into unseen space, start floors). |
| plan time | p95 < 100 ms | Warm single joint-space plans, `torch.cuda.synchronize` around each one, 20 repeats per leg (the first one after warm-up is dropped). |
| speed cap | info | Largest joint speed in the plan vs 0.3 rad/s. The real run re-times to the cap anyway. |

The legs: reach, carry, retreat and home of the 5 golden 12-05 looks (`tests/test_rehearsal_speed.py::LOOKS`).
Each has a start, a goal and the skills' own path with its gate verdict. Plan only the arm (7 joints).
Torso, head and the other arm are locked where the leg starts. The gripper is locked at the leg's width,
including all mimic joints. Joint limits are the profile's safe ranges.

## Step 1 evidence (Mac, 12-06)

**Flag off is bit-identical.** `tests/test_rehearsal_speed.py` passes with the `step_mode` hook in
`SimRobot._step`: all 13 tests, including the 5 golden looks (verdict, grip, drop, tries, per-stage
clearances, violations, steps, checks, path).

**The trajectory gate equals the stepped gate** (`scripts/gate_traj_compare.py`, all 5 looks):

- A, replay of the stepped run's states through the trajectory gate: exactly the same per-stage minima
  and violations on all 5 looks.
- B, free-space legs only, at the measured states: the same verdict for every free stage (reach, carry,
  retreat, home) on all 5 looks. cube_right_1641's carry fails in both, with the held cube touching the
  table.
- C, free-space legs at the commanded joints (what a planner hands over), each from the leg's start
  state, held item carried rigidly: the same verdict on every free stage, all 5 looks. World and self
  minima are within 1 mm. Unseen-space minima come out up to 16.6 mm closer (snap_probe's second reach:
  the command runs ahead of the twin's tracking). In cube_right_1641's carry, the failing pair differs:
  the rigid cube sits 20 mm into the bin, while in physics the slipping cube touches the table. Both fail.
- S, split on (reach, retreat and home kinematic): the golden verdict, grip and tries on all 5 looks.
  Wall time is 5.3-6.3 s against 6.1-7.2 s stepped on this Mac: physics was only ~1.6 s of it, and the IK
  dominates (section 1 of fast_planning.md).
- Split `carry` (the carry kinematic too): 4/5 match. **cube_right_1641 passes** with grip r:side25@f1~,
  where stepped and golden refuse every side25 grip. That grip slipped on the robot, and in the stepped
  carry the twin sees the cube slip and touch the table. The hold during transport is a contact outcome,
  so by default the carry stays physics. A planner's carry path needs a physics hold check along it.

**Sphere coverage vs the twin's collision geoms.** Measured with `sphere_coverage` on fresh surface points
2 mm apart. "Under" is how far the twin's geometry sticks out of the spheres; "protrusion" is how far the
spheres stick out past the twin's geometry. The fit is the default covering fit (k-means groups of surface
points, the fewest spheres with protrusion <= 10 mm, at most 64). The left side matches the right.

| link (twin geoms) | spheres | max under-coverage | protrusion |
|---|---|---|---|
| arm_*_link1..7 (twin spheres, copied) | 2/3/2/3/5/1/3 | 0 mm | 0 mm |
| gripper fingers inner/outer link1..4 (meshes) | 4-48 | 0.4-4.2 mm | 7-10 mm |
| gripper_*_base_link (mesh) | 64 | 2.3 mm | 12 mm |
| gripper_*_camera_link (mesh) | 64 | 3.4 mm | 18 mm |
| head_link3 (2,708-vertex mesh) | 64 | 5.6 mm | 34 mm |
| body_link1..5 (torso: box + cylinder, meshes) | 64 each | 4.4-8.8 mm (body_link5 worst) | 35-65 mm |
| chassis wheels (cylinders) | 64 | 2.2 mm | 19 mm |

- Max under-coverage overall is **8.8 mm** (body_link5). For the gripper it is 4.2 mm (outer_link4), and
  for the arms it is 0. Each link's under-coverage becomes its `collision_sphere_buffer`, so the spheres
  cover the twin.
- An inscribed fit (no protrusion) leaves 26-65 mm of the torso, 42 mm of the gripper camera and 4-7 mm of
  the fingers uncovered, so it is not usable for checks.
- The torso's protrusion (up to 65 mm) would make cuRobo refuse arm paths that the gate allows: the 12-05
  retreats pass 18 mm from body_link5. So by default the bench gives cuRobo the **locked links (torso,
  head, base, other arm) as exact world meshes** at the leg's pose, and only the planned arm and its
  gripper as spheres (`--spheres-for-locked` for the sphere-only variant).
- One remaining mismatch: cuRobo's activation distance is a single number (20 mm, the world gap), while the
  gate allows the arm to come within 8 mm of the torso. A path that close will be refused by cuRobo and
  passed by our gate.
- MorphIt (cuRobo's own fit, `--sphere-density`) on the 5090 should be compared against this table.

**Other gaps to expect on the 5090.**

- The held item is left out of the world for the carry and is not attached. Our verifier checks it, as
  carried. The fix is to attach it (`attach_objects_to_robot` / `extra_links`).
- The item being picked is left out for the reach, because the gate lets the hand come to it at 0 mm.
  cuRobo then does not keep the arm links 20 mm from it. The verifier catches it if they get closer.
- Unseen space is exported as 2,266 merged cuboids for cube_1205 (the 2 cm grid, `keepout.npz`). For
  fixed CUDA-graph sizes, a voxel / ESDF world is the better fit.
- The wrist `|a|+|b|` rule, the natural-elbow pull and the straight-line approach / lift are not in the
  joint-space plan. Those legs are Cartesian (`plan_grasp`): this is step 2c of fast_planning.md.
