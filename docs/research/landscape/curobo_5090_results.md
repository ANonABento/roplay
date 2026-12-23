# cuRobo v0.9 on the 5090: results (2026-12-06)

Step 2 of `fast_planning.md` section 6, run against `curobo_5090_spec.md`: export -> plan -> verify on
the golden looks, the recorded live looks and 50 random tabletops. Our gate (`TrajectoryGate`, the
stepped gate's rules and gaps) judged every cuRobo plan. cuRobo never replaced it. Nothing touched
safety code, gate margins or the profile's `control:`. No robot was contacted.

**Summary.**

- **Setup.** cuRobo **v0.9.0 (Apache-2.0)** runs on the 5090 in its own venv: torch 2.14.1+cu130,
  warp 1.20.0, no nvcc, no C compiler. It took 14 adapter and export fixes (section 2), including a v0.9
  bug that makes a voxel world read as all-obstacle after `update_world`.
- **Spec.** With the configuration r6m (gap-shrunk item spheres for the reach and the carry, mixed
  linear + graph seeds, no finetune pass):

  | looks | legs planned | pass our gate | p95 | spec |
  |---|---|---|---|---|
  | golden | 22 / 22 | 22 / 22 | 46.8 ms | **PASS** |
  | live | 48 / 48 | 48 / 48 | 96.7 ms | **PASS** |
  | 50 random tabletops | 120, against today's 125 | 120 / 120 | 72.8 ms | **FAIL** on success |

- **Why random fails on success.** All 5 missing legs end with the open fingertip 22-28 mm from the bin
  wall, and spheres around that thin plate can't show the 20 mm gap. They need the fallback to today's
  planner.
- **Plans.** Every plan cuRobo returned passed our gate. Its paths are 0.76-0.97x today's length and
  0.60-0.86x its duration. None breaks a servo rule.
- **Grasps.** Batched grasp planning (one goalset over an arm's grips) works but isn't faster than today's
  grip choice yet (section 5.4).
- **Thor** is blocked on hardware access, not on licences (section 7). A checklist for robot day is in 9.5.
- **Step 3** (section 9) puts the planner into the split rehearsal as a warm service, with our gate and
  today's planner as the fallback. The verdict is the same as today on all 70 looks, and our gate refused
  none of the 103 legs cuRobo planned. There is no wall-time saving yet, because the hook runs after the
  skills.
- **Step 4** (section 10) has cuRobo plan before the skills. A rehearsal is **1.26x faster** than today
  over the 70 looks, short of the 3x target. 66 verdicts are unchanged and 4 change, none for the worse.
  What remains is CPU work that this step leaves to today: the carry, grip choice's IK checks, and finger
  fitting.

## 1. Setup (exact versions)

Machine: RTX 5090 Laptop GPU (sm_120, 24 GB), driver 595.99.02 (CUDA 13.2), x86_64 Linux. No sudo,
no system nvcc and **no C compiler**. The GPU was shared with the ping pong agent, which ran at up to
99 % utilisation during parts of the early runs (section 3.1). Our planner process used 0.8-1.2 GB of GPU memory.

```bash
~/.local/bin/uv venv --python 3.11 ~/roplay_agents/.venv-curobo                    # CPython 3.11.18
~/.local/bin/uv pip install --python ~/roplay_agents/.venv-curobo/bin/python torch \
    --index-url https://download.pytorch.org/whl/cu130                             # torch 2.14.1+cu130
git clone --depth 1 --branch v0.9.0 https://github.com/NVlabs/curobo ~/roplay_agents/curobo-src  # Apache-2.0
~/.local/bin/uv pip install --python ~/roplay_agents/.venv-curobo/bin/python \
    "/home/rlwrld-us-05/roplay_agents/curobo-src[cu13]"                            # nvidia-curobo 0.9.0
~/.local/bin/uv pip install --python ~/roplay_agents/.venv-curobo/bin/python mujoco==4.0.1 mink==1.4.0 \
    daqp==0.11.2 qpsolvers==4.13.0 pydantic==2.14.4 xacro==2.1.1 pytest==9.2.0 toppra   # the repo's CPU deps
```

Notes on the install:

- torch is installed first, from the cu130 index. The spec's `.[cu13-torch]` extra would let pip pick
  torch itself. `[cu13]` brings in the CUDA 13 pieces (warp, cuda-core / cuda-bindings, nvrtc / runtime
  wheels). No nvcc is needed: cuRobo v0.9 compiles its kernels at run time through Warp and NVRTC.
- cuRobo 0.7.x (NVIDIA non-commercial licence) was never installed. The clone's `LICENSE` is Apache-2.0.

| package | version |
|---|---|
| nvidia-curobo | 0.9.0 (tag v0.9.0) |
| torch | 2.14.1+cu130 (arch list sm_75, 80, 86, 90, 100, 120) |
| triton | 3.8.0 |
| warp-lang | 1.20.0 (bundled CUDA Toolkit 13.4) |
| cuda-core / cuda-bindings / cuda-pathfinder | 1.2.2 / 13.4.4 / 1.8.4 |
| nvidia-cuda-nvrtc / nvidia-cuda-runtime | 13.0.88 / 13.0.96 |
| numpy / scipy / trimesh / yourdfpy | 2.4.6 / 1.17.1 / 5.2.2 / 0.0.60 |
| mujoco / mink / daqp / qpsolvers | 4.0.1 / 1.4.0 / 0.11.2 / 4.13.0 |
| toppra / pydantic / PyYAML / xacro / pytest | 0.6.11 / 2.14.4 / 6.0.4 / 2.1.1 / 9.2.0 |

Disk used:

| what | size |
|---|---|
| venv | 6.4 GB |
| cuRobo source | 334 MB |
| ~/.cache/warp (kernel cache) | 75 MB |
| out/curobo, out/curobo_live, out/curobo_rand, out/curobo_grasp (exports, plans) | 65 + 55 + 105 + 1 MB |

~/.cache/uv is 53 GB, but it is shared with the other venvs. The disk had 142 GB free at the end.

The smoke test was `python -m curobo.examples.getting_started.motion_planning`. Pose planning succeeded
(solver 4.8 ms, RRT 8.4 ms) and so did grasp planning.

Running the bench (`TORCHDYNAMO_DISABLE=1`: without a C compiler, torch.compile / inductor fails and
falls back to eager anyway):

```bash
PY="env PYTHONPATH=. MUJOCO_GL=egl TORCHDYNAMO_DISABLE=1 $HOME/roplay_agents/.venv-curobo/bin/python"
$PY -m roplay.sim.g2_model                                               # twin + g2.urdf
$PY scripts/curobo_5090_bench.py export                                   # golden looks -> out/curobo (CPU)
$PY scripts/curobo_5090_bench.py plan --trajopt-seeds 2 --tag r2         # GPU
$PY scripts/curobo_5090_bench.py verify --tag r2                         # our gate -> spec_r2.json (CPU)
$PY scripts/curobo_5090_bench.py table --tag r2 [--by-look]
# live looks / random tabletops: the same with --out out/curobo_live|out/curobo_rand and
$PY scripts/curobo_random_looks.py --live --out out/curobo_live          # (live*/scene.yaml as recorded)
$PY scripts/curobo_random_looks.py --n 50 --seed 0 --out out/curobo_rand
$PY scripts/curobo_5090_bench.py export --out out/curobo_rand --looks-file out/curobo_rand/looks.json
# the configuration that meets the spec's gate and time lines (r6m):
$PY scripts/curobo_5090_bench.py plan --out <dir> --repeats 20 --trajopt-seeds 2 --fit 15:24 --held \
    --graph-attempt -2 --finetune 0 --tag r6m
$PY scripts/curobo_grasp_batch.py --look out/curobo/cube_1205__right --repeats 10   # step 5
```

Committed with this doc:

- each run's spec (`out/curobo*/spec_<tag>.json`);
- the live and random look lists (`looks.json`);
- the random r6m per-look table;
- the grasp-batch result (`out/curobo_grasp/.../grasp_batch.json`);
- the diagnostic scripts this doc cites (`out/*.py`).

The exports and plans themselves (~225 MB) are not committed; the commands above re-create them. Tags
s2b, s2f20, f15n24 and f10n24 were run with the voxel bug (section 2, item 10) and are invalid.

## 2. What it took to plan the G2 with v0.9 (the adapter and export fixes)

The spec's adapter was written against cuRobo v1 (`MotionGen.plan_single_js`). v0.9 is the v2 rewrite,
and the export's YAML needed more than renamed keys. In the order they came up:

1. **API.** `MotionPlannerCfg.create(robot=dict, scene_model=dict, ...)` -> `MotionPlanner` ->
   `warmup(enable_graph=True)` -> `plan_cspace(goal, start, max_attempts, enable_graph_attempt=1)`.
   The plan is read from `result.get_interpolated_plan()` at 10 ms.
2. **Robot schema.** `tool_frames` replaces `ee_link`. cspace takes `default_joint_position` and has no
   `position_limits` / `velocity_limits` / `retract_config`. Joint limits come from the URDF only. So
   the adapter writes a URDF copy (`out/curobo/_urdf/g2_curobo_<sha>.urdf`): the planned arm's limits
   are set to the profile's safe ranges and its velocity to the 0.3 rad/s cap, with mesh paths made absolute.
3. **Mimic joints.** v0.9 refuses to lock a mimic joint, and the OmniPicker linkage is 14 `<mimic>` tags.
   They are removed in the URDF copy. Every finger joint is then an ordinary joint, locked at the export's
   value (the twin's polynomial joint equalities), not at cuRobo's linear mimic.
4. **lock_joints** outside the pruned kinematic tree (the other arm, the head) are refused. They are
   dropped, because those links are world obstacles (item 7).
5. **Sphere obstacles are silently skipped** by v0.9's scene loader. Spheres are exported as capsules
   (base = tip +- 0.1 mm).
6. **Success means "no penetration" by default** (`metrics_base.yml` has activation distance 0). The
   bench passes its own metrics with 0.02 m, so cuRobo itself refuses any plan that comes within 20 mm
   (REHEARSE_GAP) of the world. The optimiser's activation is 0.03 m, so TrajOpt pushes past the gap.
7. **Every leg's start was "in collision".** At rest, arm_r_link1 sits 37 mm inside body_link5: the
   twin's shoulder geometry overlaps the torso, and the gate exempts it (`_SHOULDER`, arm links 1-2, is
   checked against the world only). cuRobo cannot exempt one link from one obstacle. So:
   - the shoulder links are left out of cuRobo's collision links and left to our gate;
   - the locked links (torso, head, base, other arm) are world meshes: convex hulls **shrunk by 12 mm**
     (`erode_hull`, directed Hausdorff <= 12 mm, so sharp corners shrink less). A plan that keeps cuRobo's
     single 20 mm gap from the shrunk hulls is then >= 8 mm from the true links, which is the gate's self
     gap. That closes the mismatch the spec named (one activation distance against the gate's 20 / 8 mm).
     Test: `tests/test_split_rehearsal.py::test_eroded_hull_keeps_every_point_of_the_hull_within_the_erosion`.
8. **Self-collision with every pair ignored** crashes v0.9 (ZeroDivisionError in
   `create_from_sphere_pair_distances`). With the locked links as world meshes, the planned arm and its
   own gripper are all that's left, and the gate never checks that pair. The bench patches the call to
   return an empty pair set and turns `self_collision_check` off.
9. **Unseen space as 2,266 cuboids** (the 2 cm keepout grid, merged) made every plan take 690-1000 ms. It is
   now **one 1 cm ESDF voxel grid** (`unseen_voxel`: signed EDT of keepout.npz shifted by
   world_gap - 8 mm, float16). Plans dropped to ~30 ms.
10. **A v0.9 bug: `update_world` with a voxel grid makes every state "in collision".** The voxel cache
    adopts the caller's feature tensor as its storage (same `data_ptr`). `update_world` -> `clear()`
    fills it in place with -max_esdf_distance (inside), and `load_batch` then copies the "new" features
    from that same storage. The whole grid reads as obstacle, in this planner and in every later planner
    built from the same tensor. Fix: each load gets its own copy (`_own_voxels`). Before the fix, the
    home legs on a reused planner failed 0/20 while they planned 20/20 on a fresh one. The runs made
    with the bug are invalid: tags s2b, s2f20, f15n24 and f10n24 in out/curobo.
11. **No C compiler** for torch.compile: `TORCHDYNAMO_DISABLE=1`. cuRobo's own kernels (Warp, NVRTC)
    don't need one.
12. **A bench bug of ours: the item was never removed.** The export names an item's geoms `<item>_geom`,
    and the bench popped `<item>`. So every reach and carry up to tag r2f15 planned around the item at its
    pre-pick spot. On the cube looks that only made cuRobo more cautious, and all of those plans pass our
    gate. On live16 / live17, the lifted can's grip still overlaps where the can stood, so cuRobo saw the
    carry start "in collision" and refused. Fixed (`_drop_item`; the bench now stops if the item isn't
    found).
13. **But the reach must not leave the item out entirely.** With the item removed (tag r3), cuRobo's
    reach on cube_right_1641 put a finger link 1.2 mm into the cube halfway along. The gate lets the hand
    come close to the item it's after but not push into it (need 0 mm), which the spec had flagged as a
    risk. So for the reach, the item stays in, **shrunk so its directed Hausdorff distance is <= the 20 mm
    gap**: boxes 11.5 mm per face, cylinders 14 mm in radius and half-height (`_shrink_item`). Then
    cuRobo's 20 mm from the shrunk item means >= 0 mm from the real one. From the carry on, the item is out:
    held, it's left to our gate; afterwards, world.yml's copy is stale. Tag r4 and later use this.
14. **The held item as spheres on the hand (`plan --held`, tags r5 and later).** Leaving the held item out
    lets cuRobo route the carry through things the item hits (live11, section 4). For the carry, the item is
    added to the gripper link that holds it as spheres (`held_item_spheres`):
    - the item's bounding box is cut into cells of at most 35 mm;
    - each cell gets one sphere at its centre, radius = the cell's half-diagonal minus the 20 mm gap
      (at least 1 mm).

    Every point of the item is then within 20 mm of a sphere. So cuRobo's 20 mm from the spheres means
    >= 0 mm from the item, the gate's rule for the held item. On live11's cube this is 27 spheres of
    1.65 mm, and the worst item point is 20.0 mm from them. Test:
    `test_held_item_spheres_keep_every_point_of_the_item_within_the_gap`. This takes the place of
    `attach_objects_to_robot`. The spheres are fixed per planner, so the bench builds one planner per
    (robot config, held item).

What cuRobo is given per leg:

- **Robot:** the planned arm (7 joints) and its gripper as fitted spheres (under-coverage as buffers;
  the shoulder links are left out).
- **Fixed world:** cuboids, cylinders and capsules from the twin; the eroded hulls of the locked links at
  the leg's start; the unseen voxel grid.
- **Items:** for the reach, the item being picked is shrunk by the 20 mm gap (item 13), so the hand can
  come close but not into it. For the carry, the item's copy at the pre-pick spot is taken out. Up to
  r4, the held item is not modelled at all, and our gate checks it, carried rigidly. From r5 (`--held`),
  it rides on the hand as spheres (item 14). After the carry, its stale copy is gone too. Before tag r4,
  this was handled wrongly (items 12, 13).
- **Planners:** one warm planner per robot config (one per gripper width), with later legs swapped in by
  `update_world`.

## 3. Golden looks (12-05 cubes)

The five looks of `tests/test_rehearsal_speed.py::LOOKS`: 22 free-space legs. Each leg was planned 20
times on a warm planner (`torch.cuda.synchronize` around each call). "first" is the first plan on a new
planner, right after `warmup()`. p50 / p95 are taken over the other 19. Times are on a quiet GPU (the ping
pong job idle) unless marked.

### 3.1 Configurations

All tags up to r2f10 were run with the item still in cuRobo's world at full size (section 2, item 12).
They compare fairly with each other. r3 left it out of the reach entirely: 22/22 planned, but 21/22
passed our gate, because cube_right_1641's reach put a finger 1.2 mm into the cube (item 13). The r4 rows
use the shrunk item.

| tag | gripper spheres (right) | conditions | legs planned / pass our gate | p50 ms | p95 ms | legs with p95 > 100 ms |
|---|---|---|---|---|---|---|
| s1 (cube_1205 only) | 250 (default fit), 4 TrajOpt seeds | GPU shared, ping pong at up to 99 % | 4 / 4 | 49.5 | 167.8 | - |
| s2 | 250, 2 seeds, a new planner per leg | GPU shared | 22 / 22 | 34.4 | 200.8 | 9 |
| r2 | 250, 2 seeds, planner reused per robot config | quiet | 22 / 22 | 31.9 | 152.2 | 3 |
| r2f20 | 64 (fit: <= 20 mm proud, <= 16 per link) | quiet | 19 / 19 (3 not planned) | 18.6 | 142.3 | 2 |
| r2f15 | 92 (fit: <= 15 mm proud, <= 24 per link) | quiet | 22 / 22 | 19.1 | 55.7 | 1 |
| r2f10 | 146 (fit: <= 10 mm proud, <= 24 per link) | quiet | 22 / 22 | 24.5 | 154.7 | 4 |
| r3 | 92, as r2f15; item left out of the reach | quiet | 22 / 21 | 19.0 | 80.1 | 3 |
| **r4** | **92, as r2f15; item shrunk for the reach** | **quiet** | **22 / 22** | **19.1** | **81.8** | **2** |
| r4b | r4 again (repeatability) | quiet | 22 / 22 | 19.0 | 82.9 | 3 |
| r4d | 250 (default fit), 2 seeds; as r4 | quiet | 22 / 22 | 31.6 | **168.3** | 2 |
| r5g | as r4, plus `--held` and graph seeds first (section 4.3) | quiet | 22 / 22 | 23.5 | 65.9 | 2 |
| **r6m** | **as r4, plus `--held`, mixed seeds, no finetune pass (section 3.3)** | **quiet** | **22 / 22** | **16.6** | **46.8** | **0** |

- **Two TrajOpt seeds instead of four** cost nothing in success and cut the easy legs from ~45 to ~30 ms.
- **Fewer gripper spheres are the biggest lever.** The OmniPicker's meshes take ~250 of the arm's ~265
  spheres in the default fit. With 92 spheres, the easy legs plan in 15-20 ms instead of 27-35 ms.
  Each refit link's buffer is its new under-coverage (at most 1.7 mm), so the spheres still cover the twin.
- **Too coarse fails.** At 20 mm protrusion, three legs whose path is tight never plan: snap_probe's
  second reach, and cube_right_1641's retreat and home. Coarse spheres plus the 20 mm success gap leave
  no room. The failures are cuRobo refusing, not bad plans: all 19 plans it returned pass our gate.
- **The p95 is set by a few hard legs, mostly not by retries.** In r2, 439 of 440 plans finished on their
  first attempt. On a hard leg, TrajOpt keeps optimising in chunks (`initial_check_interval`) until a seed
  meets the 20 mm gap, so its time varies from plan to plan: snap_probe's second reach takes 50-290 ms on
  the default fit. In r2f15, 4 of 440 plans needed a second, graph-seeded attempt (in r4, 7 of 440), all
  of them on snap_probe's way home from the probe pose. That leg sets the worst per-leg p95 (172 ms in
  r2f15, 110 ms in r4).
- GPU contention matters. Under the ping pong job, s2's easy legs had bursts at ~100 ms, and 9 of 22 legs
  had a p95 over 100 ms. On a quiet GPU, r2 had 3.

### 3.2 Per leg (r4: gripper fit 15 mm / 24, 2 seeds, item shrunk for the reach)

| look | leg | today's gate | cuRobo ok | first ms | p50 ms | p95 ms | our gate | path rad (today's) | duration s (today's) |
|---|---|---|---|---|---|---|---|---|---|
| cube_1205 | 0 reach | pass | 20/20 | 10259* | 18.0 | 18.5 | pass | 6.69 (6.69) | 6.82 (7.06) |
| cube_1205 | 1 carry | pass | 20/20 | 1644 | 14.8 | 15.1 | pass | 2.64 (2.83) | 3.35 (4.20) |
| cube_1205 | 2 retreat | pass | 20/20 | 1640 | 19.1 | 19.7 | pass | 4.44 (4.71) | 6.67 (7.67) |
| cube_1205 | 3 home | pass | 20/20 | 28** | 28.6 | 32.3 | pass | 0.05 (0.00) | 0.36 (0.80) |
| cube_1205_snap | 0 reach | pass | 20/20 | 1617 | 18.1 | 18.3 | pass | 6.73 (6.73) | 6.87 (7.09) |
| cube_1205_snap | 1 carry | pass | 20/20 | 1568 | 14.9 | 15.0 | pass | 2.64 (2.83) | 3.36 (4.20) |
| cube_1205_snap | 2 retreat | pass | 20/20 | 1697 | 19.1 | 19.3 | pass | 4.48 (4.74) | 6.68 (7.71) |
| cube_1205_snap | 3 home | pass | 20/20 | 21** | 21.4 | 25.1 | pass | 0.01 (0.00) | 0.25 (0.80) |
| cube_1205_snap_probe | 0 reach | pass | 20/20 | 1633 | 18.1 | 18.2 | pass | 6.81 (6.81) | 6.88 (7.11) |
| cube_1205_snap_probe | 1 home | pass | 20/20 | 2063 | 43.4 | **109.7** | pass | 7.11 (7.02) | 7.25 (7.59) |
| cube_1205_snap_probe | 2 reach | pass | 20/20 | 37** | 35.2 | 87.7 | pass | 7.10 (7.10) | 7.32 (7.50) |
| cube_1205_snap_probe | 3 carry | pass | 20/20 | 1672 | 14.9 | 15.0 | pass | 2.81 (3.03) | 3.15 (4.15) |
| cube_1205_snap_probe | 4 retreat | pass | 20/20 | 1707 | 19.2 | 19.5 | pass | 4.85 (5.14) | 7.24 (8.19) |
| cube_1205_snap_probe | 5 home | pass | 20/20 | 22** | 21.9 | 25.6 | pass | 0.02 (0.00) | 0.29 (0.80) |
| cube_left_1446 (left arm) | 0 reach | pass | 20/20 | 1631 | 16.7 | 17.2 | pass | 8.03 (8.03) | 10.37 (10.64) |
| cube_left_1446 | 1 carry | pass | 20/20 | 1695 | 14.4 | 14.6 | pass | 2.26 (2.60) | 2.63 (4.13) |
| cube_left_1446 | 2 retreat | pass | 20/20 | 1736 | 17.5 | 17.8 | pass | 6.59 (6.99) | 8.42 (10.17) |
| cube_left_1446 | 3 home | pass | 20/20 | 19** | 19.2 | 19.8 | pass | 0.00 (0.00) | 0.04 (0.80) |
| cube_right_1641 | 0 reach | pass | 20/20 | 1731 | 20.3 | 20.9 | pass | 5.24 (5.51) | 4.86 (6.66) |
| cube_right_1641 | 1 carry | pass | 20/20 | 1732 | 15.5 | 15.6 | pass | 2.91 (3.35) | 3.39 (4.61) |
| cube_right_1641 | 2 retreat | pass | 20/20 | 1779 | 91.1 | **111.0** | pass | 4.53 (4.67) | 4.59 (5.82) |
| cube_right_1641 | 3 home | pass | 20/20 | 24** | 24.7 | 26.4 | pass | 0.04 (0.00) | 0.49 (0.80) |

Spec on the golden looks (r4): success 22 / 22 >= today's 22, **PASS**; gate pass rate 1.000, **PASS**;
plan time p95 81.8 ms (p50 19.1) < 100 ms, **PASS**. No sample of any plan breaks a servo rule (safe
ranges, wrist |a|+|b|), and none of today's do either.

\* The process's very first plan: Warp / NVRTC kernel compiles (cached on disk after that; the first run
of all, with an empty cache, took ~16 s). Building and warming a planner took 2-10 s.
\*\* A leg on a planner already warm for its robot config, with the world swapped in by `update_world`
(~50 ms): no cold start. A new planner's first `plan_cspace` after `warmup()` takes ~1.6-2.2 s when the
world has the unseen-space voxel grid. In random r5 that was all 24 such first plans, against a median of
19 ms on the 73 without one; the golden looks all have the grid. The cost is in the voxel world's first
query, not in planning, so a planner service should warm up with a joint-space plan in a voxel world.

- **Path and duration.** Over the 22 legs, cuRobo's paths are 0.97x today's (joint-space L1). Equal on
  reaches, where both are straight in joint space, the lower bound. Its durations are 0.86x today's. All
  stay under the 0.3 rad/s cap: the URDF velocity limits are the cap; the fastest joint reached 0.285 rad/s.
  The real run re-times every path to the cap anyway (timing.py / TOPP-RA).
- **Today's "home" legs are holds** (start = goal, 0.00 rad). cuRobo still plans them and returns a
  0.01-0.05 rad wiggle in 20-30 ms. `plan --hold-below 1e-4` skips them (our gate still checks the
  hold). It is not used in the numbers above.
- cube_right_1641's look fails today (the side25 carry slip, a physics outcome), but its four free legs
  pass the gate both ways.

### 3.3 r6m: the held item as spheres, mixed seeds, no finetune pass (the configuration that passes everywhere)

`plan --trajopt-seeds 2 --fit 15:24 --held --graph-attempt -2 --finetune 0`. Sections 4.3-4.4 explain
the seeding.

| look | leg | cuRobo ok | p50 ms | p95 ms | our gate | path rad (today's) | duration s (today's) |
|---|---|---|---|---|---|---|---|
| cube_1205 | 0 reach | 20/20 | 15.8 | 16.3 | pass | 6.69 (6.69) | 6.89 (7.06) |
| cube_1205 | 1 carry | 20/20 | 21.5 | 21.9 | pass | 2.64 (2.83) | 3.42 (4.20) |
| cube_1205 | 2 retreat | 20/20 | 16.7 | 17.1 | pass | 4.44 (4.71) | 6.72 (7.67) |
| cube_1205 | 3 home | 20/20 | 17.9 | 18.1 | pass | 0.05 (0.00) | 0.36 (0.80) |
| cube_1205_snap | 0 reach | 20/20 | 15.9 | 16.3 | pass | 6.73 (6.73) | 6.98 (7.09) |
| cube_1205_snap | 1 carry | 20/20 | 21.5 | 22.0 | pass | 2.64 (2.83) | 3.42 (4.20) |
| cube_1205_snap | 2 retreat | 20/20 | 16.6 | 17.2 | pass | 4.48 (4.74) | 6.84 (7.71) |
| cube_1205_snap | 3 home | 20/20 | 16.3 | 16.4 | pass | 0.01 (0.00) | 0.29 (0.80) |
| cube_1205_snap_probe | 0 reach | 20/20 | 15.9 | 16.4 | pass | 6.81 (6.81) | 6.94 (7.11) |
| cube_1205_snap_probe | 1 home | 20/20 | 45.0 | 49.1 | pass | 7.02 (7.02) | 7.20 (7.59) |
| cube_1205_snap_probe | 2 reach | 20/20 | 51.7 | 75.6 | pass | 7.14 (7.10) | 7.42 (7.50) |
| cube_1205_snap_probe | 3 carry | 20/20 | 21.2 | 21.6 | pass | 2.81 (3.03) | 3.17 (4.15) |
| cube_1205_snap_probe | 4 retreat | 20/20 | 16.6 | 17.5 | pass | 4.85 (5.14) | 7.32 (8.19) |
| cube_1205_snap_probe | 5 home | 20/20 | 16.3 | 16.5 | pass | 0.02 (0.00) | 0.29 (0.80) |
| cube_left_1446 (left arm) | 0 reach | 20/20 | 15.2 | 16.0 | pass | 8.03 (8.03) | 10.34 (10.64) |
| cube_left_1446 | 1 carry | 20/20 | 16.3 | 16.6 | pass | 2.26 (2.60) | 2.69 (4.13) |
| cube_left_1446 | 2 retreat | 20/20 | 15.0 | 15.3 | pass | 6.59 (6.99) | 8.40 (10.17) |
| cube_left_1446 | 3 home | 20/20 | 14.7 | 15.0 | pass | 0.00 (0.00) | 0.04 (0.80) |
| cube_right_1641 | 0 reach | 20/20 | 42.9 | 46.3 | pass | 5.24 (5.51) | 4.96 (6.66) |
| cube_right_1641 | 1 carry | 20/20 | 17.3 | 17.9 | pass | 2.91 (3.35) | 3.45 (4.61) |
| cube_right_1641 | 2 retreat | 20/20 | 16.7 | 17.1 | pass | 4.53 (4.67) | 4.56 (5.82) |
| cube_right_1641 | 3 home | 20/20 | 16.3 | 17.8 | pass | 0.04 (0.00) | 0.60 (0.80) |

**Spec on the golden looks (r6m): PASS.**

- Success: 22 / 22.
- Gate pass rate: 1.000.
- Plan time: **p95 46.8 ms** (p50 16.6), and no leg has a p95 over 100 ms.
- Path and duration: 0.97x and 0.86x today's.
- Servo rules: no sample breaks one.

All 440 plans finished in one attempt. The two legs that set r4's p95 are fast now: snap_probe's way home
(110 -> 49 ms) and cube_right_1641's retreat (111 -> 17 ms). First plans after a planner's warmup are as in
3.2: ~1.7 s on a new planner, 15-100 ms on a reused one.

## 4. Live looks (live*/scene.yaml, snapshot pose, first item, right arm)

`scripts/curobo_random_looks.py --live` turns the 15 recorded `live*/scene.yaml` looks into bench looks
(out/curobo_live/looks.json): the scene as measured, the snapshot pose as the start, the first item, right
arm. The export rehearses each one with today's planner first:

- 12 looks pass today, with 4 free legs each (48 legs).
- live13 and live18 fail today before any free leg (the pick can't reach cleanly), so they give no legs.
- live10's export stops with a `SafetyViolation`: the servo's wrist rule (|j6| + |j7| = 1.922 > 1.92) on
  today's own path. The servo refuses that look today.

### 4.1 r4 (as the golden r4: fit 15 / 24, 2 seeds, item shrunk for the reach)

| look | today | legs | cuRobo planned | pass our gate | worst p50 ms | worst p95 ms | path / today's | duration / today's | failure |
|---|---|---|---|---|---|---|---|---|---|
| live2 | pass | 4 | 4 | 4 | 20.7 | 20.9 | 0.61 | 0.49 | - |
| live3 | pass | 4 | 4 | 4 | 20.7 | 21.2 | 0.65 | 0.54 | - |
| live4 | pass | 4 | 4 | 4 | 237.8 | **258.4** | 0.82 | 0.59 | - |
| live5 | pass | 4 | 4 | 4 | 22.5 | 23.1 | 0.83 | 0.62 | - |
| live6 | pass | 4 | 4 | 4 | 18.0 | 81.1 | 0.62 | 0.45 | - |
| live7 | pass | 4 | 3 | 3 | 167.0 | **173.3** | 0.77 | 0.67 | carry not planned (4 attempts) |
| live9 | pass | 4 | 4 | 4 | 22.7 | 23.3 | 0.83 | 0.63 | - |
| live11 | pass | 4 | 4 | **3** | 19.0 | 19.4 | 0.75 | 0.57 | carry: held cube_0 into the bin (gate) |
| live14 | pass | 4 | 4 | 4 | 185.7 | **266.2** | 0.92 | 0.83 | - |
| live15 | pass | 4 | 4 | 4 | 287.5 | **310.5** | 0.82 | 0.65 | - |
| live16 | pass | 4 | 4 | 4 | 17.6 | 19.1 | 0.64 | 0.41 | - |
| live17 | pass | 4 | 4 | 4 | 21.8 | 22.3 | 0.73 | 0.65 | - |
| live13, live18 | FAIL | 0 | - | - | - | - | - | - | today fails before any free leg |

Over all 48 legs: 47 planned, 46 pass our gate (0.979). p50 17.9 ms, **p95 224.1 ms**. Paths are 0.75x
today's and durations 0.58x. No sample breaks a servo rule.

Today's live paths are much longer than the golden ones, because the retreat and carry go around more. cuRobo
shortens them most there (live6's retreat: 4.11 rad against 7.56).

What fails, and why:

- **live11's carry** is the one plan our gate refused: the held cube passes through the bin wall (-20 mm).
  cuRobo was not told about the held item (section 2), so it routed the hand alone. That is the
  gate doing its job, and it is the case for fix 14 below.
- **live7's carry** is never planned: 4 attempts, ~167 ms each time.
- **The slow legs are all one pattern.** On live4's reach, live15's reach, live14's retreat and live7's carry,
  *every* plan needs the second attempt: the first, from linear seeds, runs its full TrajOpt and fails,
  then the graph-seeded attempt succeeds. live15's carry is slow on its first attempt (TrajOpt runs in
  chunks until a seed meets the gap). Out of 960 plans, 881 needed one attempt, 59 two, and 20 four (live7's
  carry).

### 4.2 r5: the held item as spheres (`--held`, fix 14)

Everything else is as in r4.

| look | legs | cuRobo planned | pass our gate | worst p50 ms | worst p95 ms | path / today's | duration / today's |
|---|---|---|---|---|---|---|---|
| live2 | 4 | 4 | 4 | 20.8 | 21.0 | 0.61 | 0.49 |
| live3 | 4 | 4 | 4 | 20.7 | 20.9 | 0.65 | 0.54 |
| live4 | 4 | 4 | 4 | 244.2 | **254.8** | 0.82 | 0.59 |
| live5 | 4 | 4 | 4 | 23.1 | 23.5 | 0.83 | 0.63 |
| live6 | 4 | 4 | 4 | 50.4 | 64.0 | 0.62 | 0.45 |
| live7 | 4 | **4** | **4** | 44.8 | **106.3** | 0.78 | 0.70 |
| live9 | 4 | 4 | 4 | 22.6 | 23.0 | 0.83 | 0.63 |
| live11 | 4 | 4 | **4** | 41.7 | 49.0 | 0.78 | 0.63 |
| live14 | 4 | 4 | 4 | 197.1 | **222.7** | 0.93 | 0.84 |
| live15 | 4 | 4 | 4 | 233.7 | **254.9** | 0.82 | 0.64 |
| live16 | 4 | 4 | 4 | 17.4 | 19.0 | 0.64 | 0.41 |
| live17 | 4 | 4 | 4 | 23.5 | 23.7 | 0.73 | 0.65 |

Results:

- **Success and gate:** 48 / 48 planned and 48 / 48 pass our gate (1.000). Both PASS.
- **Plan time:** p50 18.1 ms, but **p95 197.6 ms, FAIL**.
- **Path and duration:** 0.76x and 0.59x today's. No servo-rule breaks.

What changed from r4:

- **live11's carry** now keeps the cube clear of the bin and passes our gate. The carry takes 42 ms instead
  of 18, which is the cost of the 27 extra spheres and a longer way around.
- **live7's carry** now plans on its first attempt (45 ms). In r4 it failed all four attempts, with no
  start or end in collision. Both runs built a fresh planner for that leg, so planner reuse is not the
  cause. The held item's spheres only add constraints, so I can't say they made the leg plannable. The
  most likely reason is TrajOpt being sensitive to its seeds on a tight leg. I have not explained it.
- **What's left over the 100 ms bar** is the same three legs: live4's reach, live15's reach and live14's
  retreat. All 20 of their plans need the second, graph-seeded attempt. 900 of the 960 plans finished on
  the first attempt.

### 4.3 The p95: how cuRobo seeds TrajOpt

`plan_cspace(..., enable_graph_attempt=1)`, which every run above uses, works in two stages:

1. **First attempt:** TrajOpt from straight joint-space lines.
2. **If that fails:** attempts seeded from the PRM graph planner.

On live4's reach, live15's reach and live14's retreat, the straight line is blocked. The first attempt
fails on every plan, and the leg costs ~200-250 ms. I timed the pieces with the bench's mixed mode below:

- the graph search costs 2-30 ms;
- the TrajOpt initial phase is capped at 50 iterations (`initial_max_iters` = `initial_check_interval` = 50);
- most of the time goes to TrajOpt's later phases (time-optimal and finetune passes) and the final
  validation that rejects their result.

New `plan` options (defaults unchanged):

- `--graph-attempt N`: plan_cspace's `enable_graph_attempt`. 0 = graph seeds from the first attempt.
- `--graph-attempt -1` (auto): graph seeds first when the straight line leaves cuRobo's gap somewhere
  (`graph_planner.check_samples_feasibility` on 32 points). Linear first when it's clear, or when the
  start or goal itself reads infeasible.
- `--graph-attempt -2` (mixed): one TrajOpt attempt whose seeds mix the two kinds. Seed 0 is the straight
  line and the rest are graph paths. TrajOpt stops at the first check where any seed meets the gap. If that
  attempt fails, plan_cspace's graph attempts follow. It is built from plan_cspace's own pieces
  (`_fit_linear_seed_trajectories`, `_get_graph_seed_trajectories`, `trajopt_solver.solve_cspace`).
- `--finetune N`: TrajOpt's `finetune_attempts` (v0.9 default 1).

Live looks, all with `--held`, 960 plans per row:

| tag | seeding | p50 ms | p95 ms | worst legs (p95 ms) |
|---|---|---|---|---|
| r5 | linear first (default) | 18.1 | 197.6 | live15 reach 254.9, live4 reach 254.8, live14 retreat 222.7 |
| r5g | graph first (`--graph-attempt 0`) | 20.2 | 122.1 | live14 reach 202.1, live4 carry 187.2, live14 retreat 175.6 |
| r5a | auto (`-1`) | 19.2 | 133.9 | live4 carry 232.8, live14 reach 219.7, live9 reach 158.1 |
| (best of r5 / r5g per leg) | an oracle, for reference | 18.1 | 56.3 | |

Graph seeds fix the blocked legs: live4's reach drops from 244 to 51 ms and live15's from 234 to 56.
They hurt other legs: live4's carry goes from 23 to 153 ms and live9's reach from 23 to 97. TrajOpt
spends longer on a jagged graph path than on a straight line that only needs a small repair.

A blocked straight line doesn't predict which seed wins. Auto sends live4's carry and live9's reach graph-first,
because their lines clip something, but TrajOpt repairs those lines in ~20 ms. So auto is no better than
graph-first. Choosing per leg from the two runs' times (the oracle row) would give p95 56 ms. That is the
target for a runtime rule. r5g and r5a were checked for plan time only; r5g also passed our gate (48 / 48).

On the golden looks, graph first (r5g, with `--held`) gives 22 / 22, all passing our gate. p95 is 65.9 ms
against r4's 81.8, and p50 is 23.5 against 19.1.

### 4.4 r6m: mixed seeds, no finetune pass (`--held --graph-attempt -2 --finetune 0`)

| tag | seeding | finetune | p50 ms | p95 ms | worst legs (p95 ms) |
|---|---|---|---|---|---|
| r6 | linear first | 0 | **11.3** | 170.5 | live15 reach 248.7, live4 reach 245.0, live14 retreat 200.2 |
| **r6m** | **mixed** | **0** | **15.1** | **96.7** | live4 carry 164.6, live14 reach 152.1, live14 retreat 117.0 |

- Dropping the finetune pass is the cheapest change: the easy legs go from 15-23 ms to 11-15 ms. It
  doesn't help the blocked legs.
- Mixed seeds take the blocked reaches from ~250 ms to 40-56 ms (live15 50 / 56, live4 ~40).
- What's left over 100 ms:
  - live4's carry: mixed seeds make TrajOpt itself take ~105 ms against 13 ms with linear seeds only;
  - live14's reach and retreat.

r6m on the live looks:

| look | legs | planned | pass our gate | worst p50 ms | worst p95 ms | path / today's | duration / today's |
|---|---|---|---|---|---|---|---|
| live2 | 4 | 4 | 4 | 18.1 | 18.2 | 0.61 | 0.50 |
| live3 | 4 | 4 | 4 | 32.0 | 33.2 | 0.65 | 0.54 |
| live4 | 4 | 4 | 4 | 136.1 | **164.6** | 0.82 | 0.60 |
| live5 | 4 | 4 | 4 | 54.0 | 59.6 | 0.83 | 0.63 |
| live6 | 4 | 4 | 4 | 15.5 | 15.7 | 0.62 | 0.45 |
| live7 | 4 | 4 | 4 | 45.6 | 48.1 | 0.78 | 0.71 |
| live9 | 4 | 4 | 4 | 56.2 | 60.3 | 0.84 | 0.63 |
| live11 | 4 | 4 | 4 | 39.3 | 42.3 | 0.78 | 0.64 |
| live14 | 4 | 4 | 4 | 130.5 | **152.1** | 0.93 | 0.87 |
| live15 | 4 | 4 | 4 | 50.0 | 56.1 | 0.82 | 0.65 |
| live16 | 4 | 4 | 4 | 30.6 | 32.0 | 0.64 | 0.42 |
| live17 | 4 | 4 | 4 | 18.7 | 19.0 | 0.73 | 0.67 |

**Spec on the live looks (r6m): PASS.**

- Success: 48 / 48 planned, against today's 48.
- Gate pass rate: 48 / 48 (1.000).
- Plan time: **p95 96.7 ms** (p50 15.1), under 100 ms with little margin. Three legs have their own
  p95 over 100 ms.
- Path and duration: 0.76x and 0.60x today's.
- Servo rules: no sample breaks one.

Without the finetune pass the paths are no longer (path ratio 0.755, as in r5). Durations are 0.60x
against r5's 0.59x.

## 5. 50 random tabletops

`scripts/curobo_random_looks.py --n 50 --seed 0` builds the tabletops. Each one starts from a recorded look
(the 12-05 cube looks and the live looks, with their start joints and arm), with things moved within the
ranges the recorded looks span:

- the target item by up to +-6 cm in x and +-8 cm in y;
- the other items by +-4 cm;
- the bin and the seen obstacle boxes by +-5 cm;
- box items' yaw by +-0.3 rad.

Overlaps are resolved as the rehearsal does. Looks built on cube_1205 keep its views, so their unseen space
is the keepout grid (sent to cuRobo as the voxel ESDF). Then the export and our gate decide, as for the golden
looks. Today's planner on the 50:

| outcome | looks | free legs |
|---|---|---|
| today passes | 30 | 4 each (120) |
| today fails, but some legs exist | 3 (rand_025, rand_043: release touches the can; rand_048: the reach comes 10 mm from the bin) | 2, 2, 4 (8; today's gate passes 5 of them) |
| today fails before any free leg | 15 (11 can't reach the item cleanly; 3 start touching a seen obstacle, gripper camera at -0 / -1 mm; 1 reach into unseen space) | 0 |
| export stops: `SafetyViolation`, wrist |j6| + |j7| = 1.921 > 1.92 | 2 (rand_036, rand_038) | 0 |

So 128 free legs, and today's gate passes 125. cuRobo plans the free legs between today's waypoints.
Where today never gets to a free leg, there is nothing to compare. Choosing the grasp and the IK goal is
step 5 (section 5.4).

### 5.1 Free legs (r4: as golden r4, held item not modelled)

- **Success:** 120 / 128 planned, and **115 pass our gate** (0.958). Today's gate passes 125. Success
  **FAIL**.
- **Plan time:** p50 17.6 ms, **p95 76.5 ms**, PASS. 8 of 128 legs have a p95 over 100 ms.
- **Path and duration:** paths 0.77x today's, durations 0.65x. No servo-rule breaks.
- **Attempts:** 2,320 of 2,560 plans needed one, 80 needed two and 160 needed four (rand_048's retreat
  and home, which fail).

Failures:

- **5 carries whose held item goes into the bin wall** (rand_014, 034, 037, 046, 047; our gate refuses
  them). This is live11's case, and `--held` is the fix (r5 below).
- **6 legs not planned on rand_002, rand_010, rand_015:** the retreat, and the home hold after it. cuRobo's
  planner reports "Start or End state in collision". The retreat ends with the open hand above the bin.
  - **The twin** puts the outer fingertip (`gripper_r_outer_link4`) at this distance from the bin wall at
    that pose: 24 mm on rand_002, 28 mm on rand_010 and 22 mm on rand_015. Our gate passes it (>= 20 mm).
  - **cuRobo's spheres** put it at 15 mm, 19 mm and 12 mm with the default fit (`out/diag_link.py`), and
    further in with the 15 mm fit.
  - The fingertip is a thin plate. Covering spheres stick out 13 mm with the 15:24 fit, and still 8.5 mm
    with 64 spheres (`out/tipfit.py`).
  - So an end pose 20-28 mm from an obstacle can't be shown to keep 20 mm with spheres. The sphere fit
    can't fix this on the export side. These legs need the fallback to today's planner, or cuRobo
    given the finger as a mesh or cuboid (v0.9 robot links are spheres only).
- **rand_048's retreat and home** (4 attempts, not planned): today's own gate refuses this look (the
  reach comes 10 mm from the bin), so these legs don't count against cuRobo.

### 5.2 r5: the held item as spheres (`--held`)

- **Gate:** 120 / 128 planned, and **all 120 pass our gate (1.000)**. The five bin-wall carries are fixed.
- **Success:** 120 against today's 125, **FAIL**. What's left is the 6 fingertip retreats and holds
  (rand_002 / 010 / 015). rand_048's 2 legs fail today too.
- **Plan time:** p50 18.3 ms, **p95 128.1 ms, FAIL**. 13 legs have a p95 over 100 ms.
- **Path and duration:** 0.78x and 0.65x today's.

The p95 got worse than r4's for a good reason: carries now have to keep the item clear. The median change
per leg is -0.1 ms. But some carries that cuRobo used to route straight through the item's space now take
much longer: rand_040 32 -> 175 ms, rand_020 and rand_039 ~18 -> ~102 ms, rand_041 21 -> 70 ms. r4's 76.5 ms
p95 was partly bought with carries our gate refuses.

### 5.3 r6m: mixed seeds, no finetune pass (as golden 3.3 and live 4.4)

- **Gate:** 120 / 128 planned, and **all 120 pass our gate (1.000)**.
- **Success:** 120 against today's 125, **FAIL**. The same 6 fingertip legs plus rand_048's 2.
- **Plan time:** p50 15.1 ms, **p95 72.8 ms, PASS**. 6 legs have a p95 over 100 ms: rand_009's carry
  202, rand_043's reach 189, rand_024's reach 175, rand_034's retreat 169, rand_040's carry 150, and
  rand_015's failing retreat 370.
- **Path and duration:** 0.78x and 0.66x today's.
- **Servo rules:** no sample breaks one.
- **Attempts:** 2,400 plans finished in one; the 160 that took four are the 8 legs that never plan.

Per look, r6m, the looks with free legs:

| look | legs (today passes) | planned | pass our gate | worst p50 ms | worst p95 ms | path / today's | duration / today's |
|---|---|---|---|---|---|---|---|
| rand_001 | 4 (4) | 4 | 4 | 42.5 | 45.5 | 0.82 | 0.66 |
| rand_002 | 4 (4) | **2** | 2 | 51.1 | 55.6 | 0.84 | 0.71 |
| rand_003 | 4 (4) | 4 | 4 | 14.1 | 14.3 | 0.72 | 0.51 |
| rand_005 | 4 (4) | 4 | 4 | 14.8 | 15.1 | 0.75 | 0.58 |
| rand_006 | 4 (4) | 4 | 4 | 14.1 | 14.2 | 0.70 | 0.52 |
| rand_007 | 4 (4) | 4 | 4 | 43.7 | 46.3 | 0.59 | 0.56 |
| rand_009 | 4 (4) | 4 | 4 | 170.4 | **202.3** | 0.83 | 0.72 |
| rand_010 | 4 (4) | **2** | 2 | 50.3 | 55.4 | 0.77 | 0.66 |
| rand_013 | 4 (4) | 4 | 4 | 54.3 | 59.7 | 0.59 | 0.55 |
| rand_014 | 4 (4) | 4 | 4 | 42.4 | 45.6 | 0.96 | 0.78 |
| rand_015 | 4 (4) | **2** | 2 | 276.4 | **370.4** | 0.95 | 0.86 |
| rand_017 | 4 (4) | 4 | 4 | 60.7 | 64.5 | 0.60 | 0.54 |
| rand_020 | 4 (4) | 4 | 4 | 61.0 | 64.0 | 0.64 | 0.59 |
| rand_021 | 4 (4) | 4 | 4 | 14.0 | 14.2 | 0.68 | 0.48 |
| rand_022 | 4 (4) | 4 | 4 | 41.4 | 43.5 | 0.80 | 0.69 |
| rand_023 | 4 (4) | 4 | 4 | 53.4 | 60.4 | 0.93 | 0.80 |
| rand_024 | 4 (4) | 4 | 4 | 168.2 | **175.0** | 0.93 | 0.85 |
| rand_025 (today FAIL) | 2 (2) | 2 | 2 | 48.7 | 56.3 | 0.94 | 0.86 |
| rand_026 | 4 (4) | 4 | 4 | 37.5 | 40.0 | 0.87 | 0.63 |
| rand_029 | 4 (4) | 4 | 4 | 42.7 | 45.5 | 0.79 | 0.68 |
| rand_030 | 4 (4) | 4 | 4 | 60.4 | 68.7 | 0.69 | 0.60 |
| rand_034 | 4 (4) | 4 | 4 | 139.9 | **169.0** | 0.93 | 0.86 |
| rand_037 (left arm) | 4 (4) | 4 | 4 | 35.6 | 38.3 | 0.97 | 0.85 |
| rand_039 | 4 (4) | 4 | 4 | 30.5 | 33.0 | 0.71 | 0.59 |
| rand_040 | 4 (4) | 4 | 4 | 130.5 | **149.9** | 0.64 | 0.53 |
| rand_041 | 4 (4) | 4 | 4 | 24.5 | 53.8 | 0.72 | 0.66 |
| rand_042 | 4 (4) | 4 | 4 | 46.6 | 50.7 | 0.97 | 0.88 |
| rand_043 (today FAIL) | 2 (2) | 2 | 2 | 166.2 | **188.5** | 0.88 | 0.73 |
| rand_044 | 4 (4) | 4 | 4 | 17.4 | 17.7 | 0.64 | 0.56 |
| rand_045 | 4 (4) | 4 | 4 | 14.7 | 14.7 | 0.57 | 0.49 |
| rand_046 | 4 (4) | 4 | 4 | 36.4 | 40.1 | 0.75 | 0.63 |
| rand_047 | 4 (4) | 4 | 4 | 48.0 | 53.2 | 0.93 | 0.80 |
| rand_048 (today FAIL) | 4 (1) | **2** | 2 | 61.3 | 70.6 | 0.93 | 0.69 |

The worst p50 / p95 columns include the plans that fail: rand_015's 370 ms is its retreat failing after
four attempts. The 15 looks where today never reached a free leg, and the 2 the export refused, aren't listed.

### 5.4 Step 5: batched grasp planning, grips x arms (`scripts/curobo_grasp_batch.py`)

**Today:** `GrabPlanner.plan_with` tries the fitted grip options one at a time (approach sweep, stance
ranking, IK checks) and picks one.

**The batch version:** every option of an arm becomes one cuRobo goalset (the pre-grasp poses), and one
`plan_pose` call plans the reach to whichever goal it reaches best. The world is the reach's: the item shrunk
by the gap, the locked links as eroded hulls, the voxel. Our gate checks the plan as a reach leg.

Run on cube_1205 (right arm, default spheres, 2 seeds, 10 timed plans after one warm-up):

| | options | result | time |
|---|---|---|---|
| today: the pick's `plan_with` | 70 (34 right, 36 left) | chose `r:side25@f2^7~` | 405 ms (the grip choices over the rehearsal's tries: 1,092 ms) |
| cuRobo goalset, right arm | 34 | 10 / 10, reached `r:side50@f2^12~`, ends on the goal (0.0 mm), 5.48 s reach, **our gate passes** | first 522 ms, p50 373 ms, p95 588 ms |
| cuRobo goalset, left arm | 36 | 0 / 10 | p50 859 ms to fail |

- **The frames are right.** cuRobo's FK of today's reach goal is 20.9 mm and 3.1 deg from the chosen
  option's pre-grasp pose (TCP site -> `gripper_r_base_link`, `[R | p - R @ site_pos]`). A wrong
  convention would be off by about the 138 mm TCP site offset or by tens of degrees. Today's reach goal is an
  IK solution, and the ~21 mm is most likely its tolerance. I didn't check that.
- **It isn't faster yet.** One arm's goalset plan takes about as long as today's whole grip choice. The
  failing arm costs more than twice that. It also only plans the reach: today's choice also checks the
  approach, grasp and lift (the Cartesian legs), and ranks the stance.
- **It picks a different grip.** cuRobo reaches whichever goal TrajOpt converges to (side50) instead of
  today's best-ranked one (side25).
- To be useful, this needs:
  - goal costs or weights per option (today's ranking);
  - the Cartesian legs (`plan_grasp`) in the same batch;
  - an IK-only reachability pass first, to drop the other arm's or unreachable options cheaply.

  Not done here.

## 6. Spec: pass / fail

The spec (`curobo_5090_spec.md`):

- success >= today's (free legs that pass our gate);
- >= 95 % of cuRobo's plans pass our gate;
- p95 plan time < 100 ms (warm planner, every plan after the first, all legs pooled).

The configuration to take forward is **r6m**: `plan --trajopt-seeds 2 --fit 15:24 --held --graph-attempt
-2 --finetune 0`.

| set | legs | success: cuRobo planned / today's | pass our gate | p50 ms | p95 ms | path / duration vs today's | servo-rule breaks | spec |
|---|---|---|---|---|---|---|---|---|
| golden (5 looks) | 22 | 22 / 22 PASS | 22 / 22 (1.000) PASS | 16.6 | **46.8** PASS | 0.97 / 0.86 | 0 | **PASS** |
| live (12 looks with legs) | 48 | 48 / 48 PASS | 48 / 48 (1.000) PASS | 15.1 | **96.7** PASS | 0.76 / 0.60 | 0 | **PASS** |
| random (33 looks with legs) | 128 | **120 / 125 FAIL** | 120 / 120 (1.000) PASS | 15.1 | **72.8** PASS | 0.78 / 0.66 | 0 | **FAIL (success)** |

What each line rests on:

- **Success, random: FAIL.**
  - The 5 legs short are rand_002, rand_010 and rand_015's retreat and home hold. Each ends with the open
    fingertip 22-28 mm from the bin wall, and cuRobo's spheres can't show 20 mm there (section 5.1).
  - rand_048's 2 unplanned legs don't count: today's gate refuses that look.
  - With the planner service falling back to today's planner when cuRobo fails (next steps), success
    would equal today's by construction. cuRobo alone does not meet it.
- **Gate pass rate: PASS everywhere, at 1.000.** Every plan cuRobo returned passed our gate. Getting there
  took two export fixes:
  - the shrunk reach item (fix 13);
  - the held item as spheres (fix 14). Without it, 5 of 120 random carries (r4) and live11's carry went into
    the bin wall, and our gate caught them.
- **p95 < 100 ms: PASS on all three sets with r6m.** The margin is thin on the live looks (96.7 ms), and
  individual legs still go over 100 ms: 3 of 48 live legs, 6 of 128 random and none of the golden.
  - With the earlier default seeding, the live looks fail this line: r5 197.6 ms, r4 224.1 ms.
  - When I checked during the r5 / r6m runs, ours was the only process on the GPU. I didn't watch it
    continuously. Under the ping pong job's load, s2 showed that easy legs get bursts at ~100 ms
    (section 3.1).
- **Not in these numbers:**
  - The first plan on each new planner: ~1.6-2.2 s in a voxel world, ~20 ms without one.
  - Building and warming a planner: 2-20 s.
  - The ~50 ms `update_world`.

  A runtime has to keep warm planners.
- **Path and duration.** cuRobo's paths are 0.76-0.97x today's joint-space length, and its durations
  0.60-0.86x, all under the 0.3 rad/s cap. Its plans are shorter mostly on retreats and carries, where
  today's paths go around more.
- **The servo rules** (safe ranges, wrist |j6| + |j7| <= 1.92, via `roplay.robot.safety.position_violations`)
  are not broken by any sample of any cuRobo plan, or of today's. Separately, today's planner can't export
  live10, rand_036 or rand_038: its own path breaks the wrist rule (1.921-1.922), and the servo refuses it.

## 7. Thor (aarch64, sm_110): what blocks running this there

No Thor was reachable, so everything here is checked from this machine.

- **torch.** The x86 cu130 wheel's arch list is sm_75 ... sm_120, **without sm_110** (Thor). For aarch64,
  `uv pip install --dry-run --python-platform aarch64-manylinux_2_39 --python-version 3.12 torch --index-url .../cu130`
  resolves torch 2.14.1+cu130 and triton 3.8.0. Whether that wheel carries sm_110 kernels (or PTX it can
  JIT) can only be seen on the device: `torch.cuda.get_arch_list()`. NVIDIA's JetPack 7 torch wheels are
  the fallback.
- **Warp / CUDA Python.** warp-lang 1.20.0, cuda-core 1.3.1 and cuda-bindings 13.5.0 resolve for
  aarch64 manylinux_2_39 (glibc 2.39, which JetPack 7 / Ubuntu 24.04 has). At manylinux_2_28, warp only
  resolves to 1.6.2, too old for cuRobo 0.9.
- **Kernels.** cuRobo 0.9 compiles at run time (Warp, NVRTC). This venv's NVRTC (cuda.core) compiles the
  same test kernel to cubins for sm_110, sm_120 and sm_87 (`out/thor_check.py`), so the toolchain can target
  Thor. Running them needs the device.
- **C++ runtime** (cuRobo's `export_cpp_runtime`, no Python on the robot):
  1. `export_device.py` on the Thor writes `thor.json`.
  2. `export_robot.py --target-device thor.json` exports the robot.
  3. On the Thor: `cmake -DCMAKE_CUDA_ARCHITECTURES=110`, which needs nvcc and a C++17 compiler.
  Mesh scenes need Warp's library (`warp.so`, `CUROBO_WARP_LIBRARY`); voxel and primitive scenes don't.
  Our world has meshes (the eroded locked-link hulls), so either ship warp.so or turn the hulls into
  cuboids / capsules for Thor.
- **Memory / speed.** Unknown until it runs. The voxel grid is 8.1 M float16 cells (16 MB). The 5090
  numbers here are an upper bound on speed.

## 8. Next steps

1. **Planner service in the runtime (behind a flag, gate unchanged).**
   - Keep one warm planner per (arm, gripper width) and swap each leg's world in with `update_world`
     (~50 ms, no cold start).
   - Clone voxel features on every load (the v0.9 bug above).
   - Warm up with a joint-space plan in a voxel world as well, because there the first `plan_cspace` after
     `warmup()` costs ~2 s.
   - Plan as r6m: mixed linear + graph seeds in one attempt, `finetune_attempts=0`, held item as spheres.
   - Fall back to today's planner when cuRobo fails or misses a time budget (e.g. 150 ms). That covers
     the 5 random legs cuRobo can't plan (fingertip 22-28 mm from the bin) and the slow tail.
   - `TrajectoryGate` stays the judge, and the servo's `position_violations` check runs before a plan is
     handed over.
2. **Gripper spheres.** Make the 15 mm / 24-per-link fit the export default for the OmniPicker, and
   re-check the coverage test with it. The fingertip plates (`outer_link4` / `inner_link4`) can't be
   covered tightly with spheres (>= 8.5 mm proud even with 64). If the fallback is used too often near the
   bin, the options are a different success gap at the ends of a leg, which v0.9 doesn't have, or
   finger collision as cuboids, which needs a v0.9 change.
3. **The p95 tail.** With r6m, what's left over 100 ms is live4's carry, live14's reach and retreat, and a
   few random carries and reaches. On live4's carry, TrajOpt is slower with a graph seed in the batch
   (105 ms against 13 ms with linear seeds only).
   - A per-leg rule could reach the oracle's 56 ms on the live looks (section 4.3): for example, a short
     linear-only attempt first (one 50-iteration check, ~10 ms), then the mixed attempt. That needs a
     `plan_cspace` variant with a per-attempt iteration cap.
   - Another option is to run linear and graph seeds as two batch entries in `MotionPlannerBatch` and take
     the first success.
   - Measure each against today's planner, under the ping pong job's GPU load as well as on a quiet GPU.
4. **The held item.** `--held` (fix 14) gives cuRobo the held item as gap-shrunk spheres. The runtime
   needs the same, one planner per (arm, width, held item), or v0.9's `attach_objects_to_robot` on a
   shared one. The gate keeps checking the carried item either way.
5. **Cartesian legs** (approach, grasp, lift): `plan_grasp` with our pre-grasp / lift offsets. The
   batched grip choice (section 5.4) is the first half of that. It needs today's grip ranking as goal
   weights, and a cheap IK reachability pass to drop the other arm's options (it spent ~860 ms failing
   on the left arm).
6. **Thor.** Run `export_device.py` and `torch.cuda.get_arch_list()` on the robot's Thor. Then decide
   between the Python stack (JetPack 7 torch + warp 1.20) and the C++ runtime (hulls -> primitives, or
   ship warp.so).
7. **Report upstream** (NVlabs/curobo, v0.9.0):
   - the voxel feature-tensor alias in `update_world`;
   - sphere obstacles silently skipped by the scene loader;
   - the ZeroDivisionError when every self-collision pair is ignored.
8. **Spec gaps.**
   - The gate's 8 mm self gap is met through the eroded hulls (one 20 mm activation), at some cost in
     caution near the torso (up to 12 mm).
   - The wrist |a|+|b| rule and the natural-elbow pull are not in cuRobo's cost, and our gate does not
     check the wrist rule either. The servo does: live10 is refused by it today.
   - `verify` now runs the servo's own check (`roplay.robot.safety.position_violations`: safe ranges, the
     wrist rule) on every plan sample and reports the legs it would refuse, for cuRobo and today's planner
     alike (section 6). Before a plan is handed over, that check belongs in the runtime too. Adding the rule
     as a cspace cost would stop cuRobo from proposing such plans.

## 9. Step 3 (2026-12-06): end-to-end rehearsal with cuRobo free-space legs (offline)

The planner from step 2, now as a long-lived service that the split rehearsal calls
(`rehearse(split=..., planner=CuroboLegs())`). We timed the whole rehearsal on the golden, live and random
looks, three ways per look in one process: today (split off), split, and split + cuRobo. The 5090 only:
no robot, nothing moved. Our gate judged every leg. Safety code, gate margins and the 0.3 rad/s cap are
unchanged.

**Summary.**

- **Same verdicts everywhere.** Across 70 looks (5 golden, 15 live, 50 random), split + cuRobo gives the
  same verdict as today on every look. It gives the same grip on 69. The exception is rand_015, where the
  split rehearsal alone already chooses `side10@+35` instead of today's `side25@+35`; both pass.
- **Every cuRobo leg passed our gate.** 103 legs were planned and used, and our gate refused none. 9 legs
  went to today's planner because cuRobo's spheres put an end of the leg inside the 20 mm gap (below).
  48 legs are holds (start = goal) and stay today's.
- **No wall-time saving, as built.** The hook sits after the skills have planned each leg, so split +
  cuRobo is 1-6 s slower than split per set, and still 0.5-6 s faster than today. To save time, cuRobo has
  to plan before the skills, not after them (9.4).
- **Service.** Warm-up 27 s (4 planners). GPU 961 MB allocated, 1.8 GB on the device; 1.1 GB / 2.0 GB
  after all 70 looks. Per leg on the service: p50 28-45 ms, p95 76-102 ms.
- **Thin fingertips** (item 3): with 128 spheres per fingertip plate, a retry planner rescues 5 legs.
  rand_015 (fingertip 22 mm from the bin wall in the twin) stays out of reach of any sphere fit we tried,
  up to 512 spheres.
- **What dominates now:** grip choice and its IK (20-40 % of a look), and today's RRT joint planner where
  it runs (up to 4.2 s, 40 %, on live14, mostly reaches around obstacles inside grip choice). That RRT is
  the next thing for cuRobo to take over.

### 9.1 The service (`roplay/sim/curobo_service.py`)

```bash
PY="env PYTHONPATH=. MUJOCO_GL=egl TORCHDYNAMO_DISABLE=1 $HOME/roplay_agents/.venv-curobo/bin/python"
$PY -m roplay.sim.curobo_service serve &            # warm at start; --retry-tip-max 0: no retry planners
$PY scripts/curobo_rehearsal_e2e.py run --set golden live rand --tag final
$PY scripts/curobo_rehearsal_e2e.py table --set golden live rand --tag final
$PY -m roplay.sim.curobo_service stats | shutdown
```

- **Shape.**
  - One process, one GPU, a Unix socket (4-byte length + JSON: ping, plan, put, stats, shutdown).
  - One thread per client, with a lock around the GPU.
  - The client (`CuroboLegs`) needs only numpy, mujoco and this repo. With no service (not running, no
    CUDA, an error, a time-out) every leg is today's.
- **What is kept warm, per arm.**
  - One `MotionPlanner` with the robot model: 106 spheres, worst under-coverage 1.72 mm, gripper refit
    15 mm / 24 per link.
  - The base is `arm_base_link`, so the torso pose goes into the world transform and one planner serves
    every torso pose.
  - Fingers are locked at the open command. Any other finger state moves the finger links' spheres in
    place (`update_link_spheres`).
  - The held item: gap-shrunk spheres in 64 fixed slots of an `attached_object` link.
  - A second "fine tips" planner with 128 spheres per fingertip plate (9.3).
- **The world per leg.** Exactly what our gate checks at the leg's start, in the arm base's frame:
  - table, bin (its walls are 8 mm box geoms, so cuRobo gets them as exact cuboids), seen obstacles;
  - items: the one being reached for shrunk by the gap, the held one on the hand;
  - the other arm, torso and head as hulls eroded by 12 mm;
  - unseen space as one 1 cm ESDF grid of fixed dims (2.6 x 2.6 x 1.58 m).
  - Meshes and grids are sent once and cached by key.
  - The world is updated in place when only poses or the enabled set change (~0.1-5 ms), and fully
    otherwise (~20-60 ms). Over the final run: 43 full updates, 69 in place.
- **Per leg (`CuroboLegs`).**
  1. Holds, legs where both arms move, and legs that move the torso or hand go straight to today's.
  2. Otherwise: build the request (~2 ms), then the service checks both ends against its world (~1 ms).
  3. The service plans: first one 50-iteration TrajOpt from straight-line seeds (~18 ms). Only if that
     fails does it run the mixed linear + graph attempt (r6m's).
  4. If an end is in collision, the leg is planned once more on the fine-tips planner.
  5. Back in the client: the plan's end is snapped onto the goal (refused if it ends more than 0.01 rad
     off). The servo's own `position_violations` (safe ranges, wrist rule) runs on every sample, and a plan
     it would refuse goes to today's.
  6. `SplitRun` trial-checks the plan with our gate (`TrajectoryGate.snapshot` / `restore`). If the gate
     refuses it, the gate is restored and the skills' own leg is checked instead.
- **Two findings that changed the design.**
  - **`update_world` empties the graph planner's roadmap** (`reset_buffer`). In a runtime every leg has a
    new world, so r6m's mixed attempt pays a fresh PRM search on every leg: reach p50 50 ms, of which
    ~30 ms is the graph. The step-2 bench repeated each plan on one world and reused the roadmap, so its
    p50s are optimistic for a runtime. Linear first: easy legs take 18-22 ms.
  - **Ends inside the gap.** Without the end check, plan_cspace spends all its attempts (90 ms - 2 s) to
    find that out. The first full run (`*_s3.json`, no end check, no retry) had a service p95 of 208 ms
    on the random looks. With both: 102 ms.
- **Warm-up** (`service4.log`).
  - 27.4 s total for 4 planners (right / left, each with a fine-tips twin). The first planner takes 15.8 s
    (imports, Warp kernels from the cache), each later one ~3.6 s.
  - Without the retry planners: 20-23 s.
  - The first plan in a voxel world is 0.01 s after the warm-up (the ~2 s first voxel query is spent at
    start). A warm plan takes 10 ms (14 ms on fine tips).
  - A cold machine (no Warp kernel cache) took ~34 s, with 2 planners.
- **GPU memory** (RTX 5090 Laptop, `torch.cuda`).

  | | allocated | reserved | device used |
  |---|---|---|---|
  | warm, 2 planners (no retry) | 381 MB | 528 MB | 1031 MB |
  | after golden + live + random (2 planners) | 515 MB | 694 MB | 1237 MB |
  | warm, 4 planners (final) | 961 MB | 1258 MB | 1795 MB |
  | after golden + live + random (final) | 1095 MB | 1424 MB | 2003 MB |

### 9.2 End to end: today vs split vs split + cuRobo (`out/curobo_e2e/*_final.json`)

Wall time of `rehearse_grips` per look (one arm, `prior=False`, all grips tried as today), same process,
service warm:

| looks | today: pass / wall s | split | split + cuRobo | same verdict / grip as today (cuRobo) |
|---|---|---|---|---|
| golden (5) | 4 / 40.3 (median 7.48) | 4 / 36.3 (6.49) | 4 / 39.8 (7.26) | 5 / 5 |
| live (15) | 12 / 41.4 (2.63) | 12 / 36.8 (2.25) | 12 / 38.0 (2.31) | 15 / 15 |
| random (50) | 30 / 157.5 (2.74) | 30 / 145.2 (2.47) | 30 / 151.4 (2.50) | 50 / 49 |

- **Verdicts.** No look changes verdict. The one grip difference (rand_015) comes from the split rehearsal
  itself, and cuRobo doesn't change it. cube_right_1641 fails in all three modes (carry slip, as before).
- **Free legs.**

  | looks | free legs | asked cuRobo | planned and used | refused by our gate | to today's (end in gap) | holds |
  |---|---|---|---|---|---|---|
  | golden | 21 | 16 | 16 | 0 | 0 | 5 |
  | live | 37 | 25 | 25 | 0 | 0 | 12 |
  | random | 102 | 71 | 62 | 0 | 9 | 31 |

  The 9 are rand_015's reach and retreat, rand_002's reach, and 6 legs on rand_048. Today's own gate
  refuses rand_048 (fingertip 12 mm from the bin on the reach).
- **Per-leg latency** (ms).

  | looks | cuRobo plan p50 / p95 | service p50 / p95 | client (build + round trip) p50 / p95 / max |
  |---|---|---|---|
  | golden | 18.5 / 29.1 | 45.1 / 76.2 | 54.8 / 745 / 751 |
  | live | 18.9 / 73.8 | 28.1 / 87.0 | 33.9 / 99.9 / 452 |
  | random | 17.3 / 36.3 | 44.3 / 101.6 | 53.3 / 720 / 806 |

  - The service time over the plan is mostly the world update: a full update for the look's first leg,
    in place after that.
  - The client's p95 is the look's first leg when the look has unseen space. Building the 1 cm ESDF is
    ~0.66 s per look, sent once (`put`). It ran on 4 golden looks and 6 random ones; the live looks have no
    unseen grid. That ESDF is most of what cuRobo adds to a look.
- **Where the extra wall time goes** (split + cuRobo minus split).
  - golden: +3.6 s. The client spends 3.5 s, of which the service is 0.7 s and the ESDF puts 2.7 s.
  - live: +1.2 s. Client 1.5 s.
  - random: +6.3 s. Client 8.0 s, service 3.5 s. Physics noise makes the per-look difference smaller than
    the client time.
  - The trial check by our gate adds another ~0.1 s per look.
- **The legs cuRobo planned vs today's legs** (same start and goal):

  | looks | stage | used | duration cuRobo / today | path rad cuRobo / today |
  |---|---|---|---|---|
  | golden | reach | 10 | 72.0 / 73.5 s | 66.6 / 65.5 |
  | golden | retreat + home | 6 | 41.1 / 53.4 s | 31.9 / 36.6 |
  | live | reach | 13 | 72.3 / 99.2 s | 52.1 / 66.0 |
  | live | retreat | 12 | 59.8 / 102.4 s | 57.5 / 74.4 |
  | random | reach | 33 | 182.7 / 219.0 s | 140.7 / 160.6 |
  | random | retreat | 29 | 153.1 / 262.2 s | 130.6 / 183.8 |

  Across all three sets cuRobo's legs are 0.72x today's duration and 0.82x their path. The biggest gain is
  on retreats (0.60x). Golden reaches are a tie.
- **What is replayed.** `SplitRun` asks the planner at a leg's end, after the skills planned the leg and
  ran it kinematically, so:
  - cuRobo can't remove any of the skills' planning time;
  - the recording (`traj["cmd"]`) keeps the skills' commands, so a real run would still replay today's
    path.

  Step 3 measures whether cuRobo's leg would do (it would, every time it planned one) and what it costs.

### 9.3 Item 3: the thin fingertip plates near the bin wall

- **The bin walls are already exact.** They are 8 mm box geoms in the twin, and cuRobo gets them as exact
  cuboids, so a finer world object can't help.
- **The robot side is the limit.** cuRobo v0.9 models robot links as spheres only. The fingertip links
  (`gripper_*_outer_link4` 60 x 57 x 22 mm, `inner_link4` 57 x 26 x 23 mm, convex hulls) are thin
  plates. Covering spheres stick out:

  | spheres per tip (tight fit, protrude 0) | outer link4 proud / buffer | inner link4 proud / buffer |
  |---|---|---|
  | r6m's 15 mm / 24 fit (16 outer, 4 inner) | ~13 mm (section 5.1) | - |
  | 24 | 10.8 / 2.0 mm | 8.0 / 1.6 mm |
  | 64 | 8.5 / 4.1 | 5.4 / 2.5 |
  | 128 | 6.2 / 1.6 | 4.1 / 1.7 |
  | 256 | 4.4 / 1.4 | 3.4 / 2.0 |
  | 512 | 3.1 / 0.9 | 2.7 / 1.3 |

  "Buffer" = the fit's worst under-coverage, added to the link so the spheres still cover the twin.
  The 512 fit takes 1.4 s per link on the CPU (`out/step3/tipfit2.py`), and fits are cached on disk.
- **The bench test.** `curobo_5090_bench.py plan --tip-fit N:STEP_MM` (r6m settings + held item, 20
  repeats; `out/curobo_rand/spec_t*.json`) on the looks whose retreat and home failed in step 2:

  | tips | rand_002 retreat / home | rand_010 retreat / home | rand_015 retreat / home | rand_048 (today fails) | legs planned / 16 | p50 / p95 of these 16 legs |
  |---|---|---|---|---|---|---|
  | r6m | fail / fail | fail / fail | fail / fail | fail / fail | 8 | - / 72.8 ms (all random) |
  | 64 | fail / fail | fail / fail | fail / fail | fail / fail | 8 | 40.5 / 66.7 ms |
  | **128** | **ok / ok** | **ok / ok** | fail / fail | fail / fail | 12 | 24.0 / 138.8 ms |
  | 256 | ok / ok | ok / ok | fail / fail | fail / fail | 12 | 33.3 / 143.4 ms |
  | 512 | ok / ok | ok / ok | fail / fail | fail / fail | 12 | 53.0 / 188.3 ms |

  - Every planned leg passes our gate.
  - rand_015's fingertip is 22 mm from the wall in the twin, so it needs less than 2 mm of protrusion
    plus buffer. 512 spheres still give ~4 mm.
  - Fine tips slow every plan. rand_002's reach takes 14 / 21 / 28 / 42 ms (r6m / 128 / 256 / 512), and
    rand_015's carry next to the bin 40 / 141 / 198 / 277 ms.
- **What the service does with this.**
  - It keeps a fine-tips (128) twin of each arm's planner, used only as a retry when the first planner
    finds an end in collision.
  - In the final run it was asked 14 times and planned 5 legs: rand_002's retreat, rand_010's reach and
    retreat, and rand_042's reach (twice).
  - A retry costs 15-140 ms, mostly its own full world update.
  - Still to today's: rand_015 (22 mm), rand_048 (today's own gate refuses it), and rand_002's reach. The
    reach's start stays in collision on the fine planner too; I did not find which link that is.
  - The fallback covers all of these. The cost: +580 MB allocated on the GPU and +7 s of warm-up.
- **Not tried:** a capsule or cuboid model of the finger. v0.9 robot links have no such primitive, so it
  would need a cuRobo change, or a smaller success gap at a leg's ends, which v0.9 doesn't have either.

### 9.4 Where the time goes now, and what cuRobo could take over next

cProfile of `rehearse_grips` (split + cuRobo; `out/step3/prof_e2e*.log`). Times are inclusive and
nested: the IK and the joint planner run partly inside grip choice. Profiling inflates the walls by
~20 %.

| look | wall s | grip choice (`stance.plan_with`) | `_reach_miss` | IK (`ArmIK.solve`, all) | `line_reach` | `rehearse_poses` | `fit_grip` | today's RRT (`plan_joint_path`) | `mj_step` | gate `on_step` | `_end_leg` (trial + check + cuRobo) | cuRobo client |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cube_1205 | 8.88 | 2.04 | 0.71 | 2.17 | 1.03 | 1.05 | 1.61 | 0 | 0.48 | 0.34 | 1.11 | 0.87 |
| cube_right_1641 | 15.13 | 3.81 | 2.59 | 3.90 | 2.71 | 2.82 | 2.16 | 2.02 | 0.95 | 0.55 | 1.09 | 0.84 |
| cube_left_1446 | 9.39 | 3.80 | 2.71 | 4.97 | 2.98 | 4.00 | 0.79 | 0 | 0.64 | 0.30 | 0.95 | 0.75 |
| live14 | 10.48 | 4.24 | 2.80 | 2.39 | 1.16 | 1.17 | 0.33 | 4.24 | 0.59 | 0.37 | 0.73 | 0.60 |
| live4 | 2.28 | 0.44 | 0.11 | 0.50 | 0.15 | 0.17 | 0.01 | 0 | 0.35 | 0.20 | 0.15 | 0.10 |

- **IK dominates the pick.**
  - `ArmIK.solve` (mink QP, ~6 ms a call, 300-800 calls a look) takes 22-53 % of a look.
  - Its callers are `rehearse_poses` (the Cartesian approach, grasp and lift lines, waypoint by waypoint)
    and grip choice's `verify_in_scene` / `_reach_miss` (line reaches per candidate).
  - `fit_grip` (finger fitting, CPU) adds 0.3-2.2 s on the cube looks.
- **Today's RRT** (`plan_joint_path`) is zero on most looks but 2.0 s on cube_right_1641 and 4.2 s on
  live14. On live14, 3.5 s of that is `reach_path`: reaches around an obstacle, tried per grip inside
  grip choice (150 RRT samples each). The rest is the homes.

What cuRobo could take over next, by expected saving:

1. **Today's RRT joint planner, before the skills instead of after.** Call the service from
   `reach_path`, `_planned_home`, `_home_in_joints` and the carry-spot search in place of
   `plan_joint_path`, with today's RRT as the fallback, and the gate judging the result. Those are the
   same joint-space problems cuRobo already solves here in 20-100 ms. live14 would lose ~4 s of 10.5,
   cube_right_1641 ~2 s. The end check makes "no" cheap (~1 ms), which matters inside grip choice where
   most candidates fail. This is also where the split rehearsal's free legs should be planned: once the
   planned leg drives the skills, the recording replays cuRobo's path and the hook stops being latency.
2. **Batched IK for grip choice** (`IKSolver`, many seeds, all candidates in one batch).
   - Grip choice solves the same 7-DoF IK for every grip option x stance x waypoint, one at a time on
     the CPU.
   - One batched GPU call per look (candidates x the pre-grasp, grasp and lift poses) would answer "which
     grips reach" in ~10-20 ms. Then only the survivors go through today's checks (`verify_in_scene`,
     the gate).
   - The step-5 goalset test (section 5.4) did this for the grasp pose alone. It also needs the line
     waypoints and today's ranking.
3. **Line reaches** (`line_reach`, `rehearse_poses`). The straight Cartesian approach and lift are an IK
   per waypoint in sequence, so a batched IK over all waypoints, seeded in a chain, or cuRobo's Cartesian
   `plan_grasp` (approach / lift offsets) replaces 1-4 s of sequential QPs per look.
4. **Not cuRobo's:** `fit_grip` (geometry on the CPU, worth vectorising), physics (~5-7 %), the gate
   (3-4 %).

### 9.5 Thor (aarch64, sm_110): checklist for robot day

Nothing here has run on a Thor. Section 7 covers the blockers seen from this machine. Offline only: the
service plans and moves nothing, and the servo stays off for all of it.

1. **The box.**
   - [ ] JetPack 7 (L4T r38, Ubuntu 24.04, glibc 2.39, CUDA 13).
   - [ ] `nvidia-smi` and `tegrastats` work.
   - [ ] Note the power mode (`nvpmodel -q`). Measure in the mode the robot runs in, and once more after
     `jetson_clocks`.
   - [ ] Free disk: ~6 GB for the venv and caches.
2. **Python stack** (uv, Python 3.12, aarch64 manylinux_2_39).
   - [ ] torch 2.14.1 from the cu130 index.
   - [ ] Check `python -c "import torch; print(torch.cuda.get_arch_list(), torch.cuda.get_device_capability())"`:
     it needs `sm_110` (or `compute_110` PTX) and capability (11, 0). If either is missing, use NVIDIA's
     JetPack 7 torch wheel instead.
   - [ ] warp-lang 1.20.0, cuda-core 1.3.1, cuda-bindings 13.5.0 (warp 1.6.2 at manylinux_2_28 is too old).
   - [ ] cuRobo v0.9.0 from `curobo-src`, as on the 5090 (`pip install -e .`): pure Python plus Warp, no
     nvcc or C compiler needed.
   - [ ] `TORCHDYNAMO_DISABLE=1`.
   - [ ] `out/versions.py` and `out/thor_check.py`: versions, and NVRTC compiles a test kernel for sm_110
     and runs it.
3. **This repo.**
   - [ ] Check out the commit. `data/twin/g2` is untracked: copy it from a checkout at the same commit, or
     rebuild with `python -m roplay.sim.g2_model` (needs `third_party/genie_sim_robot_model`).
   - [ ] Copy `~/.cache/roplay/curobo` (sphere fits, eroded hulls, the URDF). It is arch-independent JSON
     and npz and saves ~15 s of first-run fitting.
   - [ ] The Warp kernel cache is per arch. Let it rebuild: the first warm-up compiles.
   - [ ] `pytest tests/test_curobo_service.py`: 11 CPU tests, plus the GPU test, which must run, not skip.
4. **Measure first, in this order** (each against the 5090's figure):
   1. [ ] Service warm-up, cold (kernel compile) and warm (5090: ~34 s cold with 2 planners; 27.4 s
      warm with 4), via `python -m roplay.sim.curobo_service serve`.
   2. [ ] `stats`: GPU memory (5090: 961 MB allocated / 1.8 GB device, 4 planners). Thor's memory is
      shared with the CPU and the other jobs. With `--retry-tip-max 0` it's 381 MB / 1.0 GB.
   3. [ ] `scripts/curobo_rehearsal_e2e.py run --set golden --tag thor`, then `table`. Read the per-leg
      service p50 / p95 (5090: 45 / 76 ms) and the plan p50 (18.5 ms). The spec line is p95 <= 100 ms.
   4. [ ] The ESDF `put` per look (5090 host CPU: ~0.66 s). It runs on Thor's ARM cores, and on the 5090 it
      is already the largest per-look cost.
   5. [ ] The same golden run with the robot's other GPU jobs running (vision, ping pong). Watch
      `tegrastats` for throttling.
   6. [ ] `--set live` for the slower legs (live14 / live4 reaches and carries).
5. **If it's too slow.** Try these in order, re-checking our gate's verdicts each time:
   - `--retry-tip-max 0` (half the planners);
   - `trajopt_seeds` 1;
   - a coarser gripper fit (20:16);
   - a smaller voxel grid (`voxel_dims_m`), or the ESDF moved to the GPU;
   - the C++ runtime (section 7: hulls to primitives, or ship `warp.so`).
6. **Don't.** No hardware motion, no change to the servo, safety code, gate margins or the speed cap. The
   gate judges every leg on Thor exactly as here.

### 9.6 Tests and checks

- `tests/test_curobo_service.py`: 11 tests without CUDA (fakes in place of the service), plus 1 GPU test
  that skips cleanly without cuRobo or CUDA. On the 5090 all 12 pass. They cover:
  - trial restore exactness;
  - the skills' leg standing in when the gate refuses cuRobo's;
  - a passing planner leg being used;
  - a planner without fallback behaving as before;
  - the leg's world (frame, shrink, locked hulls);
  - finger link moves;
  - held-item slots;
  - end blending;
  - the wire with resend on missing caches;
  - no service means today's legs;
  - a plan the servo would refuse going to today's;
  - the GPU request path.
- Flag-off goldens (`tests/test_rehearsal_speed.py`) and `tests/test_split_rehearsal.py`: 22 pass and 1
  fails. The failure is `test_recorded_looks_rehearse_exactly_as_before[cube_right_1641/right]`: one
  clearance in the second try's message reads -1 mm against the golden's -2 mm. It **fails the same way
  on a clean checkout of 7acdfa2** (this branch's base, run in a scratch worktree on this machine), so it
  predates this step and doesn't come from it. Flag-off code paths are untouched: `gate_traj` only gained
  `snapshot` / `restore`, and `split.py` changes only act with a fallback planner.
- New in this step:
  - `roplay/sim/curobo_plan.py`: the bench's planner and helpers, shared;
  - `roplay/sim/curobo_service.py`;
  - `scripts/curobo_rehearsal_e2e.py`;
  - `TrajectoryGate.snapshot` / `restore`;
  - `SplitRun` fallback (`FreeLeg.alt`, `planner.bind` / `judged`);
  - `curobo_export.fit_link_spheres(ks=, step=)`, `refit_spheres(suffixes=, ks=, step=)`;
  - bench `--tip-fit`.

## 10. Step 4 (2026-12-06): cuRobo before the skills (offline)

In step 3, cuRobo planned each free leg only after the skills had already planned it. Here it plans
first, and the skills plan for themselves only when cuRobo has no path, or when our checks refuse
cuRobo's. As before: the 5090 only, no robot, and nothing moved. Our gate judged every leg as it ran.
Safety code, gate margins, the 0.3 rad/s cap and the config are unchanged.

**Summary.**

- **Speed: 1.26x, not 3x.** Wall time over the 70 looks is 242.4 s today, 222.0 s with split, and
  192.1 s with split + step 4. By set:

  | set | speed-up vs today |
  |---|---|
  | golden | 1.59x |
  | live | 1.23x |
  | random | 1.21x |

  The 3x target is out of reach under this step's rules. The carry, grip choice's per-grip IK checks and
  finger fitting stay as today, and even if everything else cost nothing, the bound is ~2.2x (10.4).
- **Verdicts.** 66 of 70 are the same as today. 4 change, and none gets worse:
  - live10 and rand_036 go from a SafetyViolation (today's reach breaks the servo's wrist rule by
    1-2 mrad) to PASS;
  - rand_038 goes from that same SafetyViolation to FAIL at the drop;
  - rand_011 goes from FAIL to PASS, because cuRobo's reach stays out of unseen space where today's
    reach goes in.

  In each case our gate passed every leg of the run.
- **Grips.** Where both modes pass, the grip changes on 2 looks:
  - cube_left_1446, for the same unseen-space reason as rand_011;
  - rand_015, a change the split rehearsal itself already made in step 3.

  Grip ranking changed no final grip.
- **Batched grip ranking (item 2) works but saves nothing.** With ranking, step 4 takes 192.1 s; without
  it, 192.2 s. Ranking is now cheap (p50 57 ms per shortlist), but today's own cheap first IK check
  already throws out the grips that cuRobo would demote.
- **Thor estimate:** about 1.2x there too, since step 4 leaves the CPU work, not the GPU work (10.5).

### 10.1 What was built (`roplay/sim/curobo_legs.py`: `ServiceLegs`)

```bash
$PY -m roplay.sim.curobo_service serve &       # --ik BATCH SEEDS ITERS (default 32 8 40; BATCH 0: no ranking)
$PY scripts/curobo_rehearsal_e2e.py run --set golden live rand --modes today split step4 step4-norank --tag final4
$PY scripts/curobo_rehearsal_e2e.py table --set golden live rand --tag final4
```

`rehearse(split=..., planner=ServiceLegs())` turns it on. `SplitRun` binds the planner when a rehearsal
starts and unbinds it at the end (`unbind` removes every hook). Its leg hooks now only keep the books.

- **Where cuRobo plans first**, one arm at a time. The planner declines any leg where the arm is holding
  something or the torso moves, and those legs are today's. A path is used only after it passes the same
  checks as the path it replaces:

  | where | replaces | checks on cuRobo's path |
  |---|---|---|
  | grip choice's reach dry run (`GrabPlanner._reach_miss`), per shortlisted grip | `line_reach` → `joint_reach_clear` → `reach_path` (RRT) | the RRT's own rule on the thinned path (`jointplan.path_clear`: every pose 0.015 rad apart keeps 23 mm, less where an end is closer); the gate's unseen-space rule (`GrabPlanner._unseen`) |
  | the grab's reach (`grab()`) | the same chain | grip choice's accepted path, from a per-run cache keyed by the same start and goal; then a trial on our trajectory gate (`snapshot` / check / `restore`) before it streams |
  | the retreat after the drop (`SimSkills._retreat_path`) | the hand line home | RRT rule (ignoring the item just let go), unseen-space rule, gate trial |
  | every other RRT call (`plan_joint_path`, after its straight-line check) | the RRT search | the RRT's own `edge()` and safe ranges (a hook in `jointplan`; `set_hook(None)` = today) |

  All of these also pass the servo's `position_violations` on every sample, in the client, as in step 3.

- **The RRT hook was never used in these 70 looks.** Every RRT call was for a holding arm (the carry's
  and drop's own planning stays today's: physics follows, with no fallback after it), or was for a reach
  cuRobo had just failed on (it isn't asked twice). The homes went straight. The RRT time still dropped,
  from 26.8 to 9.7 s profiled, because cuRobo's reach replaces `reach_path`.
- **Grip ranking** (`ServiceLegs.rank_grips`, called from `GrabPlanner.plan_with`).
  - One `ik` request per arm covers all its shortlisted grips × 3 waypoints (pre-grasp, grasp, lift). It
    runs in the arm base's frame, on the tool link (TCP site pose × link-from-site), and leaves the item
    out.
  - The service runs it on a batched `IKSolver` per arm, sharing the arm planner's scene collision
    checker, so it sees the same world. Finger and held-item sphere updates go to both kinematics.
  - A grip counts as out of reach when cuRobo finds no collision-free solution and its best one is still
    more than 10 mm or 0.1 off the pose. Such grips move behind the others, and each part keeps its order.
  - It only reorders: every grip is still checked by today's IK, so the verdict can't change. Grips cuRobo
    can't judge keep their place: a base shift, a lean, an open approach.
- **Tries share work** (`rehearse_grips` runs up to 3 tries per look, on the same scene).
  - Finger fits are memoised per look (`GrabPlanner.fit_memo`). The key is every number the fit depends
    on, so a hit returns the same answer.
  - The unseen-space KeepOut is built once per look (`keepout_for`).
  - The look's ESDF `put` (~0.69 s) starts in a thread at bind and overlaps grip choice: total wait
    0.06 s over 70 looks.
- **Ends inside the gap stay cheap:** the service checks the leg's ends first (~1 ms), as in step 3.

### 10.2 End to end: today vs split vs split + step 4 (`out/curobo_e2e/*_final4.json`)

Wall time of `rehearse_grips` per look: one arm, `prior=False`, all modes in one process, service warm.

| set | today: pass / wall s (median) | split | step 4 | step 4, no ranking | step 4 vs today |
|---|---|---|---|---|---|
| golden (5) | 4 / 40.6 (7.49) | 4 / 36.5 (6.52) | 4 / 25.5 (4.82) | 4 / 25.0 (4.70) | 1.59x |
| live (15) | 12 / 41.8 (2.68) | 12 / 37.6 (2.35) | 13 / 34.1 (2.04) | 13 / 33.3 (2.06) | 1.23x |
| random (50) | 30 / 160.0 (2.81) | 30 / 147.9 (2.52) | 32 / 132.5 (2.29) | 32 / 133.9 (2.29) | 1.21x |
| all 70 | 46 / 242.4 | 46 / 222.0 | 49 / 192.1 | 49 / 192.2 | **1.26x** |

A first full run (`*_step4.json`) gave the same verdicts at 194.3 s. That run used ranking at 64 × 16 seeds
× 80 iterations (see 10.3).

**Verdicts that differ from today.** In all 4, today's own path is what fails, and the step-4 run passed
our gate on every leg:

| look | today | step 4 | why |
|---|---|---|---|
| live10 | error: SafetyViolation, servo `\|j6 + j7\| = 1.922 > 1.92` | PASS `r:side25@f1^12~` | Today's reach (streamed in `grab._approach`) breaks the servo's wrist rule by 2 mrad. cuRobo's reach is checked against that rule on every sample, and its path stays inside it. |
| rand_036 | error: the same, 1.921 | PASS `r:side25@f1^8~` | The same. |
| rand_038 | error: the same, 1.921 | FAIL: "Can't reach the bin with cube_0 (`spot0t10`: waypoint 0 misses by 268.6 mm)", after 3 tries | Past the reach, it fails at the drop: FAIL both ways, for a different reason. |
| rand_011 | FAIL: every shortlisted grip's reach refused, the last one because "the reach takes `arm_r_link5` -0 mm into space the eyes didn't see" | PASS `r:side50@f2^12~` | cuRobo's world includes the unseen space (ESDF), so its reach goes around it. That reach passes the RRT rule, our unseen-space rule and the gate trial. |

The 3 SafetyViolations predate step 4: they happen today, and with split alone.

**Grips that differ where both pass:**

- **cube_left_1446:** today `l:side50@f0^12~`, step 4 `l:side50@f0^12` (its 180° roll twin).
  - Today refuses `side50@f0^12` because "the reach takes the `arm_l_link5` -0 mm into space the eyes
    didn't see" (`out/step4/why_grip.py`). Today then checks the twin and takes it.
  - cuRobo's reach for `f0^12` stays out of that space, so the first grip of the pair passes.
- **rand_015:** today `side25@+35~`. Split and step 4 both give `side10@+35~`, so the change comes from
  the split rehearsal (step 3), not from step 4.
  - In the first run, ranking demoted `side10@+35~` (cuRobo's best IK was 18 mm off; it's the
    bin-wall look) and step 4 chose `side10~`, which also passes.
  - With the final IK settings it isn't demoted.

**What step 4 asked of cuRobo** (every try, all 70 looks):

| where | asked | cuRobo planned | passed our checks | used | client ms p50 |
|---|---|---|---|---|---|
| grip ranking | 78 | 78 | - | 14 reordered | 57 |
| reach dry run | 85 | 68 | 56 | (the grab's cache) | 31-56 |
| grab | 66 | (cache) | 52 | 52 | 0 |
| retreat | 52 | 50 | 50 | 50 | 44-67 |

- **Reach dry runs that fell back to today's: 29.**
  - 17 were not asked: cuRobo's spheres put an end of the leg in collision, as in step 3.
  - 10 were refused at 21-23 mm: cuRobo keeps the gate's 20 mm, and our RRT rule asks 23 mm.
  - 2 were refused as passing at -0 mm, at a start that is itself in contact.
- **Service time** (plans, IK, world updates) totals 10.9 s of the 192.1 s (golden 1.4, live 2.4,
  random 7.1). The client's asks total 12.1 s.

### 10.3 Batched grip ranking (item 2): what it does and costs

- **What it changed.** It reordered 14 of 78 shortlists:
  - the order of tries on 2 looks:
    - live14: the first try is `side50@f0^8~` instead of `f0^8`, and both fail in physics;
    - rand_024: it demoted `f0^8`, which today's IK passes but which then fails in the rehearsal, which
      saved a physics try;
  - no final grip and no verdict.
- **Cost, first configuration** (64 problems × 16 seeds × 80 L-BFGS iterations).
  - 2.5 ms when cuRobo's seeds already solve every pose (it exits early).
  - Otherwise ~100 ms: the L-BFGS pass runs its fixed 80 iterations.
  - The warm-up had only used solvable poses, so the first L-BFGS call in a rehearsal captured its CUDA
    graph: 1.24 s.
  - Ranking cost 9.4 s over the 70 looks, the same as it saved.
- **Final configuration** (32 × 8 × 40, warmed up with half the poses out of reach).
  - ~5 ms with the L-BFGS pass.
  - Per shortlist, client time p50 57 ms, mostly the look's first full world update, which the first
    reach would otherwise pay.
  - 4.15 s in total, against 192.2 s without ranking.
- **Why it saves nothing.** `verify_in_scene` already starts each grip with a cheap collision-free IK and
  drops grips more than `FREE_MISS` off. Those are the grips cuRobo demotes. The shortlist is at most 6
  grips, and the first is usually reachable.
- **Not tried: stances.** The ranking skips base shifts and leans. Ranking them would mean the arm base
  pose per stance in the request, and nothing here suggests it would pay.
- **Recommendation.** Keep it (it's neutral, and it once saved a physics try), or drop it with
  `ServiceLegs(rank=False)` / `serve --ik 0 0 0`. That also saves ~2.6 s of warm-up and ~200 MB of GPU
  memory.

### 10.4 Where the time goes now (cProfile, `out/step4/prof_*_{today,curobo4}.json`)

Inclusive seconds summed over the looks. Pieces nest (the RRT and the Cartesian lines run partly inside
grip choice and the carry; cuRobo asks run inside the reach dry run, the ranking and the retreat), so the
column doesn't add up. cProfile inflates Python-heavy code, and the client's asks most of all (16.5 s
profiled against 7.9 s unprofiled on random), so 10.2 gives the true wall times.

| stage | today | step 4 | change |
|---|---|---|---|
| wall (profiled) | 320.4 | 281.7 | -12 % |
| Cartesian lines (`rehearse_poses`: reach lines) | 56.0 | 21.3 | **-62 %** |
| RRT (`plan_joint_path`, all callers) | 26.8 | 9.7 | **-64 %** |
| physics (`mj_step`) | 40.9 | 23.3 | -43 % (split's kinematic free legs) |
| `ArmIK.solve` (all callers) | 109.7 | 77.8 | -29 % |
| grip choice: reach dry run (`_reach_miss`, cuRobo asks inside) | 56.0 | 53.0 | -5 % |
| grip choice: finger fit | 27.7 | 21.5 | -22 % (memo across tries) |
| grip choice: IK check (`verify_in_scene`) | 39.7 | 41.3 | 0 |
| grip choice: contact lines (`_lines`) | 6.7 | 6.8 | 0 |
| grip choice: cuRobo ranking | - | 8.3 | (profiled; 4.2 s real) |
| carry (`_transport`) | 47.3 | 51.5 | 0 (not cuRobo's) |
| gate (`on_step` + leg ends) | 21.4 | 19.8 | 0 |
| set-up (twin, KeepOut) | 12.8 | 10.9 | -15 % (KeepOut kept across tries) |
| cuRobo asks (client) | - | 22.9 | (profiled; 12.1 s real) |

**Why not 3x.**

- **What step 4 leaves alone.** The largest pieces left are:
  - the carry, 18 % of step 4's profiled wall. It is physics with a holding arm. Its IK runs per tick to
    keep the item upright, and nothing can stand in for it once physics has run.
  - grip choice's IK check, 15 %.
  - finger fitting, 8 %, which is geometry on the CPU.
  - the gate, 7 %, which must judge every leg.
  - set-up, 4 %.
- **The bound.** These come to ~145 of the 282 profiled seconds. If every reach, RRT, cuRobo and
  dry-run cost dropped to zero, the best case is 320 / 145 ≈ **2.2x** against today.
- **Reaching 3x would take:**
  1. **The carry.** Plan it with cuRobo and the held item (step 2's r6m passed our gate on every carry
     leg) and stream it in physics. That needs a ruling first: a carry cuRobo planned has no fallback once
     physics has run it.
  2. **Grip choice's IK check.** Seed `verify_in_scene` from the batched IK's solutions, which the `ik` op
    already returns, so each mink solve starts at the answer. The check itself would be unchanged, but the
    arm branch it lands on, and so the grip twin, could change.
  3. **Finger fitting** (`fit_grip`), vectorised.
- **Smaller.** Ask cuRobo for the reach with a 23 mm world gap (a planner setting only, not the gate's):
  that turns the 10 dry runs refused at 21-23 mm into used paths. A finer fingertip model or a smaller
  end gap would turn the 17 "end in collision" into used paths too (9.3).

### 10.5 Thor estimate (not measured)

- **The machines.**
  - Host here: Intel Core Ultra 9 290HX Plus (~5.3 GHz) and an RTX 5090 Laptop (10496 cores, 896 GB/s).
  - Jetson AGX Thor: 14 × Neoverse V3AE (≤ 2.6 GHz), and a Blackwell GPU (2560 cores) on 273 GB/s
    LPDDR5X that it shares with the CPU.
- **Assumptions.** The rehearsal is single-threaded CPU work. Thor's single-thread speed is 2.0-2.5x
  slower and its GPU 3-5x slower.
- **The estimate, all 70 looks.**
  - Today: 242 s × 2.0-2.5 = **485-605 s** (median look 5.4-6.7 s).
  - Step 4: (192 - 11 service) × 2.0-2.5 + 11 × 3-5 = **395-505 s**, about **1.2x**, as here. The GPU
    part stays ~10 %.
  - The look's ESDF `put` (CPU, in the service) would take ~1.4-1.7 s. Grip choice also runs 2x longer
    there, so the put should stay hidden behind it.
- **To check on robot day.** Section 9.5's checklist, plus:
  - `run --set golden --modes today step4 --tag thor`;
  - per-look walls;
  - the ESDF put's `wait_ms` in each row's `puts`.

### 10.6 Flags, tests, files

- **Flags.**
  - Split off: today's rehearsal, bit for bit. `ServiceLegs.bind` is the only thing that sets the hooks
    (`leg_planner` on the robot, the skills and the grab planner; `fit_memo`; `jointplan._HOOK`), and
    `unbind` clears them. With `git diff -w`, `grab.py`'s change is one guarded block in front of today's
    reach.
  - No service: every ask fails fast, and the result is the split rehearsal's exactly, the gate's report
    included (test below).
- **`tests/test_curobo_legs.py`**: 6 tests, none needing CUDA.
  - The RRT is unchanged with no hook, or a hook that declines. The hook is asked only once the straight
    move has failed, and gets the RRT's own `edge`.
  - A hook's path is what `plan_joint_path` returns.
  - `path_clear` is the RRT's rule, and puts the IKs back.
  - An unbound planner answers nothing.
  - `thin` keeps the ends.
  - Slow test: no service gives the split rehearsal exactly (verdict, grip, tries, the twin's time, the
    gate's report), the memo is used, and no hook is left behind.
- **Test results on the 5090** (`tests/test_curobo_legs.py tests/test_curobo_service.py
  tests/test_split_rehearsal.py tests/test_rehearsal_speed.py`): **40 passed, 1 failed.**
  - The failure is the pre-existing `test_recorded_looks_rehearse_exactly_as_before[cube_right_1641/right]`
    (9.6: one clearance in a try's message, -1 against -2 mm).
  - Step 3 reproduced it on a clean 7acdfa2. A clean-checkout run at this step's base (e6303db) wasn't
    possible here: the scratch worktree needs the untracked `data/twin` linked in, which needs a
    permission this session doesn't have.
  - The flag-off diff above leaves that path untouched.
- **The cuRobo tests without cuRobo, torch or Warp** (imports blocked, `out/step4/pytest_no_curobo.py`):
  17 passed; the GPU test skips cleanly.
- **Files.**
  - New: `roplay/sim/curobo_legs.py`, `tests/test_curobo_legs.py`.
  - Changed:
    - `roplay/sim/curobo_service.py`: the `ik` op, the batched IK solver and `--ik`; the request builder
      split out as `plan_arm`.
    - `roplay/motion/jointplan.py`: `set_hook`, `path_clear`.
    - `roplay/motion/stance.py`: `_reach_miss`, `plan_with` ranking, `fit_fingers` memo.
    - `roplay/motion/grab.py`, `roplay/sim/skills.py`, `roplay/sim/rehearse.py`, `roplay/sim/split.py`:
      the hooks.
    - `scripts/curobo_rehearsal_e2e.py`: the `step4` and `step4-norank` modes and the asks table.
  - Scratch and logs: `out/step4/`.
