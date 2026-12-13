# MuJoCo Warp on the 5090: a batched GPU twin (offline only)

2026-12-06, branch `warp`. Nothing here touches the robot, safety code, gate margins, the profile's
`control:` cap (0.3 rad/s) or config. **The CPU MuJoCo twin is still the reference and the default.**
Every Warp result below was checked against it.

## Summary

| Question | Answer |
|---|---|
| Do our twins run on MuJoCo Warp? | **Yes.** The rally twin (ball scene and full G2) and the pick twin all load and step. Contact counts match the CPU. Nothing raised "unsupported". |
| Batched ping pong | **Ready.** `WarpPingPong` (ball scene) and `WarpRally` (reduced right arm + ball, 10 ms servo ticks). Agreement with the CPU twin: 58/58 flights have the same hit, the same return-in and the same touch sequence, with path error ≤ 0.025 mm through the hit. Speed: ~15k two-second points/s at N=16384, against 9.4/s on one CPU core and ~100/s on 24 cores. |
| Batched grip candidates | **Works, but it does not make rehearsal faster.** 14 candidates × 5 draws run as one batch take 33-40 s on Warp against 12 s on one CPU core. Verdicts agree on 62-66 of 70 pairs; the disagreements are marginal grips. At contact-grid scale (3360 pairs) Warp is 7× one core and 0.3× the 24-core host. |
| Rehearsal time removable | **About none.** Physics is ~1-1.7 s of a ~10 s rehearsal; IK and finger fit are ~70%. Warp is slower than the CPU at rehearsal batch sizes (per-step floor ~1 ms, ~3-5 ms with 14-56 worlds). |
| Thor | **Probably yes, for the libraries.** There are aarch64 wheels, and Warp 1.20 builds sm_110 natively. Our own toy-scene check on the Thor passed (plan.md, 11-28). **Unknown:** our G2 and ball scenes on the Thor. |

## 1. Versions and setup

| | |
|---|---|
| GPU | RTX 5090 Laptop GPU, 24 GB, sm_120, driver 595.99.02 (CUDA 13.2) |
| Host | 24 cores, 30 GB RAM |
| Venv | `~/roplay_agents/.venv-warp`, **Python 3.12.3**. The brief said 3.11, but the repo pins (contourpy 1.4.0 and others) need ≥ 3.12, and the reference venv is 3.12.3. |
| mujoco | 4.1.0 (the reference venv has 4.0.1) |
| mujoco-warp | 4.1.0 (pure Python, py3-none-any) |
| warp-lang | 1.20.0 (bundles CUDA Toolkit 13.4) |
| numpy | 2.4.6 |
| Other deps | The main venv's `uv pip freeze`, minus torch, tensorrt, onnx and cuda; roplay installed with `-e . --no-deps` |
| MJX | Not installed and not compared. MuJoCo Warp is the maintained GPU path, and the time went to the agreement checks instead. |

**mujoco 4.0.1 (reference) vs 4.1.0 (this venv), both on CPU:** ball replays are identical (≤ 6e-10 m, the
same touch sequences on all 58 points). Grip segments weren't cross-checked: the 4.1.0 pickles don't load
under 4.0.1.

`third_party` is a symlink to the pingpong worktree and is not committed. Large pickles
(`results/warp/*.pkl`; the grip segments are ~2 GB) are excluded and can be regenerated with the scripts below.

## 2. Feature check (step 1)

`scripts/warp/feature_check.py` → `results/warp/feature_check.json`. Each model ran 500 steps on Warp (float32) and on the CPU (float64) from the same state.

| Model | nq / nv / nu | Collision features used | Solver options | Warp vs CPU after 500 steps | First compile |
|---|---|---|---|---|---|
| Ball scene, soft contact | 7/6/0 | 5 pairs (box-sphere, plane-sphere), direct solref, mocap paddle | implicitfast, elliptic, Newton, 0.5 ms | qpos ≤ 5e-7 | 10.6 s |
| Ball scene, published contact | 7/6/0 | 4 pairs, one with solreffriction | same | ≤ 5e-7 | (cached) |
| Rally robot (full G2) | 97/89/27 | 101 colliding geoms (plane, cylinder, box, 27 meshes of 16-2708 vertices, sphere); 48 pairs (box-mesh, cylinder-mesh, condim 4); 32 excludes; 14 joint equalities | Euler, elliptic, Newton, impratio 10, **noslip 10**, 2 ms | qpos ≤ 5e-5; contacts 32 = 32 | 51.7 s |
| Pick twin, side25 look 1643 | 62/59/27 | + item free body, 12 pad×item pairs | same | item quaternion drift 6e-4 (~0.07°); contacts 12 = 12 | 1.1 s (cached kernels) |
| Pick twin, live10 | 48/47/27 | 4 pairs | same | ≤ 6e-8; 4 = 4 | 1.9 s |

None of these models has tendons or sensors.

### Gaps, differences and workarounds

| Item | What happens on Warp | Workaround used here |
|---|---|---|
| Precision | float32 throughout. `d.time` is float32 too, so after a few seconds time stops being exact to the 0.5 ms step. | Paths agree to µm anyway. Any chunk or time indexing in the env uses a tolerance (`_chunk_of`). |
| `multiccd` | Supported, but it is a whole-model option, not a per-world field. | `run_batch` splits pairs into multiccd-on and multiccd-off groups (two batches). |
| NATIVECCD flag | Ignored (from reading the code; it didn't matter for our models). | None needed. |
| Per-world parameters | Only fields marked batchable can differ per world (`put_model(batch_sizes=…)`). That covers geom_friction, pair_friction, body_mass and inertia, actuator gain, bias and forcerange, dof_damping, geom_solref and pair_solref. **geom_priority is not batchable.** | Grip draws only change batchable fields. Priority is set to the maximum over the batch (it only picks which geom's friction wins, and the draw sets both). |
| Determinism | By default contact and constraint order across worlds is not deterministic. Our grip models use noslip, which is order-dependent, so **two identical worlds could give different held/slipped verdicts** on marginal grips. | `opt.deterministic` bits. CONTACTS + CONSTRAINT (3) cost no extra memory. ATOMICS (and ALL = 7) cost **~330 MB per world** (56 worlds = 18.5 GB; this blew the memory budget and was dropped). Default in `run_batch`: 3. |
| noslip cost | Noslip (10 iterations) is about half the per-step time of the G2 models (§4.3). Setting it to 0 is not an option: every grip slips at once. | None. This is the main reason Warp has a ~1 ms per-step floor on the G2. |
| `xmat` | Not in Warp's Data. | Rotations come from `xquat`, `site_xquat` (wxyz). |
| CUDA graphs | A capture needs every kernel already compiled, and a warm-up step advances state. | `_warm()` steps once, then `reset_data`, before capturing. Graphs are cached per substep count or chunk length. |
| Warp kernels with `from __future__ import annotations` | Kernels defined inside functions fail (NameError on `wp`). | All kernels are defined at module level. |
| Compile time | The first G2 step takes 52 s to compile; later runs load from the kernel cache in ~1-2 s. | Compile once per machine. |

## 3. Batched ping pong (step 2): what's ready

### 3.1 Ball scene: `roplay.sim.warp_pingpong.WarpPingPong`

N worlds of the same MJCF the CPU `PingPongScene` builds (`pps._mjcf(contact)`), so table, net and floor are the same.
The same code also provides air drag + Magnus (soft) or the published `accel` + spin decay, the mocap paddle, the
analytic published blade impact (`paddle_hit_moving`), and a per-world touch log.

```python
from roplay.sim.warp_pingpong import WarpPingPong
env = WarpPingPong(n=4096, contact="published")            # or "soft"; air=BallParams
env.launch(pos, vel, spin, mask=None)                       # (n,3) numpy or wp arrays; mask: worlds to (re)launch
env.set_paddle(pos, quat_wxyz, use=None)                    # blade in the table frame; velocity from the previous pose
env.step(dt)                                                 # 0.5 ms substeps, graph-captured per substep count
env.step_with_paddle(pos_wp, quat_wp, use_wp, dt)            # set + step in one graph (all on device)
env.hold(mask) / env.park_ball(mask) / env.clear_touches()
env.ball_pos(), env.ball_vel(), env.ball_spin(), env.now()   # (n,3) numpy
env.touches()        # per world [(t, "table_far" | "net" | "blade" | ...)], first 16 events
env.touch_arrays()   # the same as device-side arrays, for an RL reward without host copies
```

### 3.2 Rally env: `roplay.sim.warp_rally.WarpRally`

Arm + ball, with one call per 10 ms servo tick, as in the CPU `RallyTwin.tick`.

- `arm_model(tw)` reduces the G2 to the right arm. Every other joint is frozen into its body frame at the twin's
  current pose. Arm dof, joint and actuator parameters are copied from the live twin model, and the paddle site is the twin's.
- `tick(q_cmd)` is one servo tick for every world:
  1. **Clip** the targets to the profile's safe range and to `cap / rate` per tick (default: the profile's 0.3 rad/s), and count clipped ticks in `env.clipped`.
  2. Run 5 arm steps of 2 ms, then FK to the blade in the table frame.
  3. Run 5 interpolated paddle chunks × 4 ball substeps, then set the final paddle pose (`RallyTwin.tick`).

  All of this is one CUDA graph.
- `reset(qpos, qvel, ctrl, mask)` restarts all worlds, or only those in `mask` (needed for RL episodes):
  their arm goes to the twin's current state, their blade velocity to zero and their ball is parked. Other worlds
  are left untouched (checked).
- `launch`, `arm_q()`, `arm_qd()`, `blade()`, and `env.ball` (the `WarpPingPong` above).

```python
from roplay.rally.twin import RallyTwin
from roplay.sim.warp_rally import WarpRally
tw = RallyTwin(seed=0, stand_name="twin_stand", contact="published")
env = WarpRally(tw, n=4096)                                  # cap = profile 0.3 rad/s unless given
env.launch(pos, vel, spin)
for t in range(200):
    env.tick(policy(env.arm_q(), env.ball.ball_pos()))      # (n,7) targets, numpy or wp array
done = ...; env.reset(mask=done)
```

### 3.3 Agreement with the CPU twin (the same points, replayed)

`scripts/warp/bench_pingpong.py record|replay`. The CPU `RallyTwin` plays points (the block game with
the spin predictor and the profile cap; or rally mode). Every scene call is logged, and each point is
replayed from its launch on Warp: all points as worlds of one batch, with paddle poses streamed from device arrays.
Each point is compared over a 2 s horizon.

| Set | Points | Same hit | Same return in | Same touch sequence | Path error before first touch | Error up to the hit | Ball error 50 ms after the hit |
|---|---|---|---|---|---|---|---|
| Published contact, block game (`pp_agree_pub.json`) | 36 | 36/36 | 36/36 | 36/36 | ≤ 0.003 mm | ≤ 0.010 mm | ≤ 0.010 mm |
| Soft contact, rally mode (`pp_agree_soft.json`) | 22 | 22/22 | 22/22 | 22/22 | ≤ 0.003 mm | ≤ 0.023 mm | ≤ 0.025 mm |

Hits and returns-in are identical: 35/13 (published) and 16/14 (soft). One published point clips the net cord and
then diverges by up to 85 mm (touch timing differs by up to 15 ms), but its outcome is the same. The CPU replay of
each point reproduces the twin exactly (36/36), so the replay harness itself adds no error.

**Arm (`scripts/warp/bench_rally_arm.py` → `rally_arm.json`).** The CPU twin played 6 block points (75 s of sim, 37,555 steps), and
its arm commands were replayed in the reduced model.

| Check | Result |
|---|---|
| Reduced model FK vs the twin's `PaddleKin` | ≤ 0.0005 mm, 0.028° |
| Joint error over the replay | median 2e-5, p99 4.6e-4, max 8.4e-4 rad |
| Blade position error | median 0.009 mm, max 0.43 mm |
| Torso motion in the full CPU model (which the reduction freezes) | ≤ 0.0005 rad |

### 3.4 Speed

Ball flights, published contact (`pp_speed_pub.json`). A "point" is a 2 s ball flight with the paddle streamed.

| Setup | Ball substeps/s | Points/s | GPU memory |
|---|---|---|---|
| CPU, 1 core | 34k | 9.4 | – |
| CPU, 24-process pool | 369k | 101 | – |
| Warp, N=1 | 9.1k | 2.3 | – |
| Warp, N=64 | 0.49M | 123 | – |
| Warp, N=1024 | 7.2M | 1,808 | – |
| Warp, N=4096 | 26M | 6,558 | – |
| Warp, N=16384 | 59M | 14,649 | 450 MB |
| Warp, N=65536 | 68M | 17,122 | 898 MB |

Rally env, arm + ball (`rally_arm.json`). One tick is 10 ms of sim.

| N | ms per tick | World-ticks/s | Sim s per wall s |
|---|---|---|---|
| 1 | 3.2 | 313 | 3.1 |
| 64 | 3.36 | 19k | 190 |
| 1024 | 3.78 | 271k | 2,712 |
| 4096 | 5.67 | 723k | 7,225 |
| 16384 | 16.2 | 1.01M | 10,143 |
| CPU twin raw tick (servo + `tw.tick`), 1 core | 1.10 | 907 | 9.1 (~218 on 24 cores, estimated) |
| CPU twin playing block points (with planning) | – | – | 0.64 (0.051 points/s) |

Put another way: a stroke-learning run of 10⁹ ticks (~116 days of sim) takes ~17 min on Warp at N=16384,
against ~13 h for raw CPU ticks on all 24 cores, and ~13 days on one core.

### 3.5 Full G2 raw step throughput (for reference)

`scripts/warp/g2_throughput.py` → `g2_throughput.json`. Robot at rest with controls held, graph-captured.

| Model | CPU ms/step (1 core) | Warp ms/step at N = 1 / 8 / 64 / 256 / 1024 / 4096 | Best × one CPU core |
|---|---|---|---|
| Pick twin (look 1643) | 0.058 | 0.92 / 1.07 / 1.31 / 1.42 / 2.23 / – | 27× at N=1024 (459k steps/s) |
| Rally G2 (full) | 0.059 | 1.87 / – / 3.35 / – / 7.49 / 17.5 | 14× at N=4096 (234k steps/s) |

What the pick model's per-step time is made of, in ms/step:

| Setting | N=1 | N=64 |
|---|---|---|
| As built | 0.92 | 1.31 |
| noslip 0 | 0.41 | 0.48 |
| Solver iterations 10 (from 100) | 0.92 | 1.31 |
| Contacts off | 0.42 | 0.50 |
| Constraints off | 0.22 | 0.25 |

Noslip roughly doubles the step. The Newton iteration cap doesn't matter, because it converges early.

**The full G2 is not an RL model.** At one world, Warp is 30× slower than the CPU. Batched, it is 14-27× one core,
which is only about the size of the 24-core host. Learning needs a reduced model, like `WarpRally`'s arm.

## 4. Grip candidates batched (step 3)

**Setup.** One saved look (`data/robot/a1/cube_right_1641`, item obj_2). `scripts/warp/grip_candidates.py` collects
every candidate the `GrabPlanner` offers: 72 across both arms. Each is pinned (`only_grip`) and run through pick + discard in the CPU
twin with `grip_draws.SegmentRecorder`. **14 reach a close and give a segment** (close → lift → carry, 1,779-4,725 steps):

- Left arm: `l:side25@f0`, `l:side25@f0^12`, `l:side50@f0^12`, `l:side50@f0^12~`, `l:side25@f0^7`, `l:side50@f0^7`, `l:side50@f0^7~`.
- Right arm: `r:side25@f1~`, `r:side25@f1^12~` (the real 12-05 slip), `r:side50@f1^12~`, `r:side25@f1^7~`, `r:side50@f1^7~`, `r:topa`, `r:topb`.

`roplay.sim.warp_grips.run_batch(pairs)` runs every (segment, contact draw) pair as one world of a Warp
batch. Each world has its own start state, per-world draw fields, and its own segment's control stream.
It checks with the same verdict logic as CPU `run_draw` (pinched, held, shift, turn, squeeze via `contact_force`).
`scripts/warp/bench_grips.py` compares against CPU `run_draw` one pair at a time.

### 4.1 Verdicts (14 segments × default + 4 pessimistic draws = 70 pairs)

| Warp ordering | Same held/slipped | Same where + why | Warp held (CPU: 24) |
|---|---|---|---|
| det 0 (unordered) | 66/70 | 58/70 | 24 |
| det 1 (contacts) | 62/70 | 56/70 | 30 |
| det 3 (contacts + constraints) | 65/70 | 61/70 | 29 |

- Stall widths agree to ~0.1 mm.
- The disagreements are marginal grips. On the CPU, 5 of the 70 pairs flip their own verdict when mu or squeeze is nudged by 0.1%
  (`grip_cpu_sensitivity.json`), and 2 of det 0's 4 flips are among them.
- The ordered modes lean toward "held". That includes the default draw on `r:side25@f1^12~`, where the CPU twin correctly
  predicts the real slip and Warp det 1/3 says held.

**Warp verdicts can screen grips, but marginal grips must be confirmed on the CPU.**

### 4.2 Time

| Run | Warp | CPU `run_draw` (1 core) | Warp vs 1 core |
|---|---|---|---|
| 70 pairs, 14 segments × 5 draws (`grip_batch_det*.json`) | 33-40 s (4-5 ms/step at 56 worlds) | 11.7-12 s (0.12 s per pair) | **0.3-0.37×, slower** |
| 1 segment × 240-draw FINE grid (`grip_grid_1seg.json`) | 35.7 s (3.1 ms/step at 120 worlds); 48/48 checked verdicts agree | ~50 s (estimated) | 1.4× |
| 14 segments × 240 = **3,360 pairs** (`grip_grid_all.json`) | **76.8 s** (2 groups of 1,680 worlds, 6.4-8.2 ms/step, ~1 GB GPU) | ~548 s (estimated from 70 sampled pairs) | **7.1×** (~0.3× a 24-core pool, which would need ~23 s if ideal) |

In the 3,360-pair run, 68 of 70 sampled pairs agree (18 held on both sides). The 2 mismatches are the 12-05 slip
grip and `r:topb`, both on the mu 0.45 / 30 N / 2 mm torsion draw, one in each direction.

### 4.3 How much rehearsal time this could remove

Rehearsal takes ~6-10 s per item. Measured warm `rehearse_grips` on this look: 9.3-10.7 s for 31.9 s of sim.
It chose `l:side50@f0^7`.

| Part | Time |
|---|---|
| Planning (IK + grip choice) | 3.7-4.6 s |
| Physics (`SimRobot._step`, instrumented) | 1.5-1.7 s |
| — of which bare `mj_step` (cProfile) | 0.94 s (9%) |
| — mink `solve_ik` (cProfile) | 4.9 s (48%) |
| — `fit_fingers` (cProfile) | 1.9 s |
| — gate | ~0.3 s |

The first, cold call took 89.6 s. The whole 72-candidate sweep with segment recording took 115 s, of which 12.6 s was physics and 15.6 s planning.

- **If physics cost nothing**, rehearsal would save ≤ 1.5 s of ~10 s.
- **With Warp as measured**, it saves nothing. Rehearsal batches (tens of pairs, a few thousand steps each) are below
  Warp's break-even of roughly 200 pairs, because every step costs ≥ ~1 ms on the GPU against ~0.03-0.06 ms on the CPU.
  docs/plan.md's 150 ms rehearsal target is far below what any Warp batch of G2 steps can meet (150 steps at the floor).
- **The levers for rehearsal time are IK and finger fit** (~70%), and CPU process parallelism over candidates.
  The GPU isn't one of them.

Where Warp grips do pay off: big offline sweeps (grip_grid calibration, domain-randomisation studies, contact
parameter fits) of thousands of pairs, with marginal verdicts re-run on the CPU.

## 5. Thor (step 4)

**Known:**

- **warp-lang 1.20.0** ships a `manylinux_2_34_aarch64` wheel built with CUDA 13.4, which needs an R580+ driver (JetPack 7 has it).
  - The build compiles native **sm_110** code, with a compute_121 PTX fallback.
  - Warp's CI has a Thor (linux-aarch64, cu13) test job. Thor fixes landed in 1.10.
  - In containers it needs L4T R38.4 or `/dev/nvidia-uvm` (warp issue #2160).
- **mujoco 4.1.0** ships aarch64 wheels. **mujoco-warp** is pure Python (py3-none-any, Python ≥ 3.11).
- **Newton's nightly benchmarks** run on a Jetson AGX Thor, including MuJoCo Warp solver benchmarks. Humanoid at 8,192 worlds: ~1.09M steps/s
  on Thor against ~8.3M on a 5090 (~8× slower). A single world steps in 0.41 ms against 0.26 ms.
- **Our own check, 2026-11-28 (docs/plan.md):** MuJoCo Warp from pip wheels with CUDA graphs runs on our Thor. On a toy scene of 16 boxes,
  64 worlds took 0.97 ms/step and 1,024 worlds 5 ms/step.

**Unknown:**

- Our G2, pick and ball scenes on the Thor: compile time, ms/step, and memory next to the 100 Hz servo and the vision models.
- Whether noslip's cost scales like Newton's numbers.
- Upstream: mujoco-warp doesn't mention Jetson or Thor anywhere. On an AGX Orin question (#841), its maintainers said CPU
  MuJoCo beats Warp for single-world latency.

**Expectation, from the 5090 numbers divided by ~8:**

- A single-world G2 step on the Thor would be ≥ 2 ms, against ~0.06 ms on a CPU core.
- **On-robot rehearsal should stay on the CPU.** The Thor GPU is only worth it for batched offline work, and it shares the GPU with perception.

## 6. Blocked, limited, or not done

- **Grip rehearsal latency.** Not improved (§4.3). This is blocked by Warp's per-step floor and noslip cost, not by a feature gap.
- **Marginal grip verdicts.** They depend on solver ordering (det 0 vs 1 vs 3 give different answers on ~5% of pairs).
  The CPU twin stays the judge.
- **Deterministic ATOMICS.** It costs ~330 MB per world, too much for more than a handful of G2 worlds.
- **Single-world speed.** 30× slower than the CPU for the G2, and 4× slower for the ball. Warp is only for batches.
- **The full G2 for RL.** Too slow batched (14× one core). Use the reduced arm (`WarpRally`).
- **The rally env does not include:**
  - the CPU twin's planning layers (stroke library, spin predictor, BlockGame); a policy replaces these
  - torso or base motion (frozen)
  - camera or vision noise

  An RL run needs its own reward and observation code on top of `touch_arrays()`.
- **Not done:**
  - MJX comparison
  - grip verdicts on mujoco 4.0.1
  - moving-paddle (stroke) agreement for the published contact's tick-boundary velocity (next point)
  - a CPU process-pool baseline for the grip grid (estimated, not run)

**CPU twin note for the ping pong owner (not changed here; `pp_paddle_v_quirk.json`).** In published-contact mode,
the tick-end `set_paddle(blade)` is called at a new instant, so its velocity is computed as 0. The next tick's first 2 ms chunk then uses
v = 0. In the block recordings, 4 of 35 hits fell in such a chunk, but the paddle was at rest each time (no effect).
A moving stroke that meets the ball in that 2 ms would get the wrong blade velocity. `WarpRally` copies this behaviour, to stay
the same as the reference.
**Fixed 12-13** (`9840ec1` CPU twin, `37825bf` WarpRally): it did hit moving strokes. On gentle c2.0, 4 seeds,
9 of the 17 returns that bounced on our half came off a blade at zero velocity, 7 of them mid-swing. The tick
no longer re-poses the blade after its chunks, and the turn is interpolated with the position.
`rally_eval --legacy-paddle-step` and `warp_rally.PADDLE_STEP_FIX = False` keep the old stepping.

## 7. Recommended next steps

1. **Stroke learning on `WarpRally`.** Add the reward and observation wrapper (hit, return-in, landing target from `touch_arrays()`,
   clipped-tick penalty), plus per-world launch randomisation. Expect ~10⁴ sim-s per wall-s at N=16384. Keep the 0.3 rad/s cap in
   the env. Check learned strokes in the CPU `RallyTwin` before anything else.
2. **Use `run_batch` for grip_grid calibration and contact domain-randomisation sweeps** (thousands of pairs). Use det 3, and re-run marginal or near-threshold verdicts with CPU `run_draw`.
3. **Keep the CPU for rehearsal.** For speed, look at mink IK (`solve_ik` ~48%), `fit_fingers`, and a process pool over candidates.
4. **Time the G2 and ball scenes on the Thor** with `scripts/warp/g2_throughput.py` and `bench_pingpong.py speed`.
   It's offline and nothing moves.
5. **Ask upstream** (mujoco_warp) about the noslip cost and memory-light deterministic contact order. These two decide whether
   batched grip verdicts could ever be fast and exact.
6. **Ping pong owner:** decide on the tick-boundary paddle velocity (above) and test with moving-stroke points.

## Files

| Kind | Files |
|---|---|
| Code | `roplay/sim/warp_pingpong.py`, `roplay/sim/warp_rally.py`, `roplay/sim/warp_grips.py` |
| Scripts (`scripts/warp/`) | `feature_check.py`, `bench_pingpong.py` (record, replay, speed), `bench_rally_arm.py`, `g2_throughput.py`, `grip_candidates.py`, `bench_grips.py` |
| Results (`results/warp/`, JSON) | `feature_check`, `pp_agree_pub`, `pp_agree_soft`, `pp_speed_pub`, `pp_paddle_v_quirk`, `rally_arm`, `rally_cpu_tick`, `g2_throughput`, `grip_segments`, `grip_batch_det{0,1,3}`, `grip_cpu_sensitivity`, `grip_grid_1seg`, `grip_grid_all` |
