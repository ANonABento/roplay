# Stage 2 (2026-12-05 overnight): the spin-aware predictor under 5 ms a frame (doc §6 R0.3)

Twin / offline only. Nothing here touched a robot, a safety layer or the robot profile.

## TL;DR

- **22.0 ms -> 1.10 ms a frame (median), 38.2 -> 1.39 ms p90, 68 -> 2.1 ms max** on this laptop (Intel
  Core Ultra 9 290HX, one core), on 88 recorded twin tracks / 2,285 frames, measured as the planner calls it
  (`SpinAwareEKF.update` + `path(1.2)` every frame). ~20x; target < 5 ms met at median, p90 and max.
- **Identical outputs, verified bit for bit:** on all 2,285 frames the fit (p0, v0, spin, rms) and the
  predicted contact point (t, y, z) are *bitwise equal* between the compiled and the numpy model (max
  abs difference 0.0); also on 300 random flights with 330 table bounces (`fly`, `fly_batch`).
- **Early-track spin prior:** a prior centred on DeepMind's amateur spin at the track's speed
  (`prior="dm"`) is the one change that helps on real human shots, replicated on two independent
  seeds (below): e.g. 0.4 s before contact, within 10 cm 58-60% -> 66-71%, median 8.6-9.1 -> 7.1-7.6 cm.
  It costs a little on our scripted big-spin shots (0.3 s lead: 3.5 -> 4.3 cm median). Narrower/ramped
  flat priors and more LM iterations change nothing material. **The default stays "flat"** (unchanged);
  using `dm` for the friendly rally is a one-line change in `rally_play.make_predictor` (not done here:
  another fork owns that file).
- **Very early predictions stay poor** (0.15-0.25 s after the person's hit, 20-38 cm median, and the
  spin fit's path misses the contact plane in 12-30% of those commits): noise-limited at the far end
  (twin eyes sigma ~5 cm at 3.5-4 m, 4-5 frames). No spin prior fixes that; it needs better far-range eyes
  or a game prior on where the ball lands.

## What was built (files)

| file | what |
|---|---|
| `roplay/rally/flight_jit.py` (new) | numba `step` / `fly` / `fly_batch`: the same arithmetic in the same order as `ball_physics` (no fastmath, no FMA contraction) -> bit-identical. `cache=True`; `warm()` |
| `roplay/rally/ball_physics.py` | `fly` / `fly_batch` dispatch to the compiled model when numba imports; `fly_np` / `fly_batch_np` = the numpy reference; `bp.USE_JIT = False` or `ROPLAY_NO_JIT=1` forces the reference. Every user of `fly` / `fly_batch` (spin fit, block, swing, cap analysis, ball_calib) gets the speed-up with the same numbers |
| `roplay/rally/spin_fit.py` | `_spin_basis` written out (bitwise equal to `bp.topspin_axis` on 200k random vectors; np.cross was ~0.6 ms a frame); `prior_for` + `SpinAwareEKF(prior=..., warm_iters=...)` (flat = the original, ramp, dm, dm_ramp, dm_wide); per-component prior widths in `fit_track`; **bug fix**: the fit was cached on the frame count, which stops changing once the 30-frame window is full, so tracks longer than 1 s froze their prediction -- now keyed on (count, newest stamp) |
| `scripts/rally_predict_bench.py` (new) | `record` tracks into a fixture; `bench` replays them frame by frame through both backends: ms per frame + equality |
| `scripts/rally_predict_eval.py` | shared `make_tracks` (scripted mix, or `--shots dm`: DeepMind hits flown from where they were measured); `--pred` variants; per-frame timing; fair metrics (a path that never crosses the contact plane counts as a miss: `median_cm_all`, `within_10cm_all`) |
| `tests/data/spin_tracks.npz`, `spin_tracks_dm.npz` (new) | 37 scripted-mix + 51 DeepMind tracks (published physics, the twin's 30 Hz noisy eyes), 2,285 frames, 94 kB |
| `tests/test_rally_spin_fast.py` (new) | bitwise equality (random flights; recorded tracks frame by frame), lenient timing, numpy fallback, priors, window-refresh regression, kwargs survive reset |

## Per-frame cost (`scripts/rally_predict_bench.py bench tests/data/spin_tracks*.npz`)

88 tracks, 2,285 frames, `SpinAwareEKF(BallParams())` (flat prior), every frame update + path(1.2).
Numpy: one pass; compiled: best of 3 passes per frame (single-pass numbers in the eval runs below agree:
median 1.0-1.2, p90 1.4-1.9, max 2.1-3.4 ms with 2 processes sharing the CPU).

| | median | p90 | p99 | max |
|---|---|---|---|---|
| before (numpy) | 21.98 ms | 38.24 | 58.38 | 68.06 |
| **after (numba)** | **1.10 ms** | **1.39** | **2.01** | **2.10** |

- JIT: first call in a fresh environment compiles in **2.5 s**; with the on-disk cache, later processes
  load it in **0.11 s** (`flight_jit.warm()` at start-up, never mid-rally).
- What is left in the ~1.1 ms: about half is the *base EKF* (`ekf.py`, still Python: numerical Jacobian
  through `ballistics.step`, ~17 steps x 7 calls a frame; it runs alongside the fit and gates planning
  on its velocity sigma), the rest the LM's Python loop + compiled flights. Compiling `ballistics.step`
  would roughly halve it again; not done (not needed for 5 ms; `ekf.py` outside this stage's files).
- Equality (`equality` in `out/ping_pong/predict_bench_flat.json`): same NaN pattern, **2,285 / 2,285
  frames bitwise equal**, every max abs difference 0.0.

**Thor estimate (not measured):** the Thor's CPU (Arm Neoverse-V3AE, ~2.6 GHz; spec from NVIDIA, not
checked on our unit) has maybe half this laptop core's single-thread speed for Python-heavy code, so
expect **~2-2.5 ms median, ~4-5 ms worst** a frame, if nothing else holds the core. Measure on robot day:
`python scripts/rally_predict_bench.py bench tests/data/spin_tracks.npz` on the Thor (no hardware, no
motion; needs numba installed there). numba 0.68.1 has manylinux **aarch64** wheels for Python 3.10 and
3.12 (`uv pip compile --python-platform aarch64-unknown-linux-gnu --only-binary :all:` resolves it with
llvmlite); its numpy pin must match the Thor venv's numpy (check before installing: numba 0.68.1
accepted numpy 2.4.6 here).

## Early-track spin prior: before / after

`scripts/rally_predict_eval.py`, published physics, the twin's 30 Hz eyes (sigma 0.4 cm + 0.3 cm/m^2 of
range), contact plane x = -1.75 m. "after hit" = commit s after the person's hit; "lead" = s before
the ball reaches the plane. Cells: median cm over **all** commits (a path that never crosses the plane =
a miss) / share within 10 cm / misses. Variants: `spin_fit` = the original (sigma 120 rad/s, zero mean);
`ramp` = half as wide until 0.15 s of track, full by 0.35 s; `sig60` = 60 rad/s flat; `dm` = centred on
DeepMind's top = -78 + 17.6 |v_h| rad/s (fitted on 12k hits toward the robot, residual sigma 32; overall
top 37 +- 38, side -1 +- 26), widths (40, 30); `dm_ramp` = dm widening to 120 as the track grows;
`dm_wide` = dm centre, widths (60, 60). `warm6` (6 LM iterations a frame instead of 2) matched
`spin_fit` within 0.4 cm everywhere: the fit converges; dropped.

**DeepMind human hits** (flown as measured; seed 0: 107 tracks, 80 top / 15 flat / 9 side / 3 back):

| predictor | 0.15 s after hit | 0.25 s | 0.35 s | lead 0.4 s | lead 0.3 s | lead 0.2 s |
|---|---|---|---|---|---|---|
| EKF | 19.9 / 0.24 / 3 | 15.0 / 0.31 / 3 | 11.7 / 0.44 / 3 | 11.6 / 0.43 / 0 | 9.7 / 0.51 / 1 | 7.0 / 0.77 / 0 |
| spin_fit (before) | 23.2 / 0.21 / 14 | 13.5 / 0.36 / 13 | 9.6 / 0.52 / 7 | 9.1 / 0.60 / 1 | 6.3 / 0.77 / 2 | 3.1 / 0.93 / 1 |
| ramp | 22.1 / 0.27 / 13 | 11.8 / 0.41 / 12 | 9.5 / 0.54 / 7 | 8.7 / 0.64 / 1 | 6.0 / 0.78 / 2 | 3.1 / 0.93 / 1 |
| sig60 | 22.1 / 0.27 / 13 | 10.9 / 0.43 / 12 | 8.4 / 0.60 / 7 | 7.7 / 0.63 / 2 | 6.1 / 0.81 / 2 | 3.1 / 0.93 / 1 |
| **dm** | 19.3 / 0.26 / 13 | **10.5 / 0.49** / 12 | **8.0 / 0.63** / 9 | **7.6 / 0.71** / 2 | **5.2 / 0.83** / 1 | 3.0 / 0.94 / 1 |
| dm_ramp | 19.3 / 0.26 / 13 | 10.9 / 0.42 / 14 | 9.3 / 0.55 / 7 | 8.4 / 0.67 / 1 | 5.9 / 0.79 / 2 | 3.1 / 0.93 / 1 |
| dm_wide | 19.2 / 0.27 / 13 | 11.2 / 0.43 / 14 | 8.5 / 0.59 / 10 | 7.4 / 0.67 / 1 | 6.1 / 0.81 / 2 | 3.1 / 0.93 / 1 |

Replication, independent seed 1 (123 DeepMind tracks: 82 top / 14 flat / 17 side / 10 back):

| predictor | 0.25 s after hit | 0.35 s | lead 0.4 s | lead 0.3 s |
|---|---|---|---|---|
| spin_fit (before) | 15.3 / 0.35 / 14 | 10.7 / 0.45 / 9 | 8.6 / 0.58 / 5 | 5.8 / 0.83 / 2 |
| ramp | 12.8 / 0.40 / 14 | 10.3 / 0.45 / 9 | 8.4 / 0.59 / 5 | 5.7 / 0.84 / 2 |
| **dm** | **12.1 / 0.42** / 16 | **8.6 / 0.58** / 12 | **7.1 / 0.66** / 4 | **5.1 / 0.87** / 2 |
| dm_wide | 12.4 / 0.40 / 17 | 8.7 / 0.55 / 10 | 7.9 / 0.62 / 4 | 5.8 / 0.87 / 2 |

**Scripted mix** (the rally doc's person: 40% gentle no-spin, 20% each topspin 90-180, backspin 60-140,
sidespin 60-140 rad/s -- far more spin than DeepMind's amateurs; seed 0, 108 tracks):

| predictor | 0.15 s after hit | 0.25 s | 0.35 s | 0.45 s | lead 0.4 s | lead 0.3 s | lead 0.2 s |
|---|---|---|---|---|---|---|---|
| EKF | 32.0 / 0.06 / 11 | 23.7 / 0.15 / 0 | 22.4 / 0.19 / 1 | 23.3 / 0.23 / 0 | 20.0 / 0.28 / 0 | 12.8 / 0.31 / 0 | 6.9 / 0.81 / 0 |
| spin_fit (before) | 37.4 / 0.08 / 30 | 27.5 / 0.13 / 16 | 18.9 / 0.22 / 8 | 11.6 / 0.44 / 3 | 5.4 / 0.79 / 1 | **3.5 / 0.97** / 0 | 2.6 / 0.99 / 0 |
| ramp | 34.9 / 0.07 / 31 | 22.7 / 0.14 / 19 | 19.3 / 0.23 / 8 | 11.6 / 0.44 / 3 | 5.4 / 0.79 / 1 | 3.5 / 0.97 / 0 | 2.6 / 0.99 / 0 |
| dm | 38.7 / 0.07 / 31 | 20.4 / 0.27 / 20 | 16.1 / 0.32 / 15 | 12.4 / 0.44 / 5 | 5.9 / 0.75 / 2 | 4.3 / 0.94 / 0 | 2.5 / 0.99 / 0 |
| dm_wide | 36.6 / 0.08 / 32 | 21.1 / 0.19 / 19 | 17.9 / 0.27 / 15 | 11.3 / 0.45 / 4 | 5.4 / 0.79 / 1 | 4.0 / 0.96 / 0 | 2.6 / 0.99 / 0 |

(The original doc's 40-shot numbers -- 4.6 cm at 0.3 s lead -- are within this sample's spread: 3.5 cm on 108.)

Reading it:
- **What helps:** centring the prior on the spin real amateurs put on a ball of that speed (`dm`). On
  DeepMind shots it is better in every column from 0.25 s after the hit to 0.3 s before contact, on both
  seeds; the gain is largest where the planner commits a coarse run-up (0.25-0.4 s out: within 10 cm
  +7 to +13 points). The cost: on the scripted mix (unrealistically large side / back spin) it is
  ~1 cm worse at 0.3-0.4 s lead, and it misses the plane a little more often at 0.35 s after the hit.
- **What doesn't:** narrowing / ramping a zero-centred prior (`ramp`, `sig60`) moves the early numbers
  1-3 cm (within sample noise) and nothing late; more LM iterations nothing.
- **Recommendation:** use `SpinAwareEKF(prm, prior="dm")` for the friendly rally / low-cap stroke
  (stage 4), where the person is an amateur; keep the block game's own attack-centred prior
  (`rally_play.make_predictor` already passes spin_mean / sigma for it). The default stays "flat"
  until a robot-day test with real people says otherwise (DeepMind's players are not ours).
- **Not fixed:** the first 0.15-0.25 s. All predictors are 20-38 cm off there and the spin fit's path
  misses the plane in 12-30% of commits (the EKF in 3-10%). That's the far-end noise (sigma ~5 cm at
  3.5-4 m, 4-5 frames); a stroke that starts that early should use it as a coarse zone only, or fall
  back to the EKF's path while the fit's path misses the plane.

## Verified vs assumed

- Verified (this laptop): timings; bitwise equality on recorded tracks and random flights; all 104 rally
  tests pass (`tests/test_rally_*.py`, MUJOCO_GL=egl), incl. the 8 new ones.
- Assumed: the twin's eye noise model (0.4 cm + 0.3 cm/m^2; robot day stage 0 measures it); published
  ball physics as the truth; DeepMind's players as the spin prior for ours; the Thor's speed (estimate).

## Installs

`~/.local/bin/uv pip install --python ~/roplay_agents/.venv/bin/python numba` -> numba 0.68.1, llvmlite 0.50.0.
Optional at run time: without numba everything runs the numpy reference (same numbers, ~20x slower).

## Needs the robot / Thor

- Thor per-frame time (the bench above, CPU only); numba installed in the Thor's rally venv.
- Real eye noise vs range (stage 0 `analyse`) -- the early-prediction quality is set by it.
