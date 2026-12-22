# Stroke learning on the batched GPU twin (WarpRally) with a human-motion style term

2026-12-07/08, branch `warp`, offline and twin-only. Nothing here touched the robot. No ssh or scp was used and no
hardware moved. The profile's `control:` cap (0.3 rad/s) is unchanged: 1.0 and 2.0 rad/s are labelled twin
parameters (`--cap`, `StrokeEnv(cap=)`). No safety code changed (safety.py, motion_gate.py, real_g2.py,
speed_cap.py, `swing.check_plan`, the self-body check, the person rule), and there were no config, CLAUDE.md or
permission edits. **The CPU `RallyTwin` is the judge.** Every result in the results table comes from
`scripts/rally_eval.py`, not from Warp numbers.

## Summary

- **Env (step 1): works and agrees with the CPU twin.** `StrokeEnv` on `WarpRally` replays CPU-recorded planner
  strokes. Per-world launch jitter covers gentle and DeepMind shots, the cap is enforced per tick in the env, and
  scoring uses `touch_arrays()`. The planner's strokes give the same touches on Warp as on the CPU for 99.4-99.5% of
  balls and the same clean returns for 97-99%. Warp alone runs ~2,700 sim-s per wall-s, using < 0.7 GB of GPU.
- **Policy (step 2): a residual on the planner's contact choice** (timing ± 30 ms, contact point ± 3 cm, face tilt
  ± 0.15 rad, push speed × exp(± 0.25)). The planner rebuilds the stroke and `check_plan` checks it; if either fails, the
  planner's stroke is used. Training was PPO with paired rollouts, plus a style term from run 5's U. **On Warp it
  learned nothing about returns** (held-out validation flat at both caps). It did learn a slightly more human
  contact pose at cap 2.0 (U 0.83 → 0.80).
- **Judge (step 3, CPU RallyTwin)**, planner → learned, pooled over 5-9 seeds × 30 balls:
  - cap 2.0 gentle: 52.7% → **62.7%** (z 1.8), with contact U 0.92 → 0.82;
  - cap 2.0 DM: 51.7% → 50.0%;
  - cap 1.0 gentle: 23.9% → 23.3%;
  - cap 1.0 DM: 16.7% → **25.9%** (z 2.6), with contact U 0.56 → 0.60-0.65.

  There were 0 faults in every run. Two cells improved and two didn't move. Run 4's returns (72% / 52% at 2.0;
  56% / 47% at 1.0) were **not reached**. The two gains are suggestive, not proven.
- **Why the ceiling is low:** when the planner makes its last plan, its predicted contact point is 6.7 cm off
  (median) on returned balls and 22 cm off on missed ones. Strokes with ≥ 10 cm error (39%) return 29% of the time;
  the rest return about 85%. A small stroke residual that only sees the prediction can't fix that (section 5).
- **Found on the way** (for the ping pong owner):
  - the twin's standard `return_rate` counts own-half dribbles as returns (a clean rule was added alongside);
  - a dead ball resting on the robot's half never ends a point in `rally_play` (it hung one eval seed; section 7.1).
- **Safety:** no safety code was touched, and the profile cap stays 0.3. Every learned stroke passed `check_plan`
  or fell back to the planner's.

## 1. Setup and versions

| | |
|---|---|
| GPU | RTX 5090 Laptop, 24 GB, shared with ping pong run 6. My GPU use stayed well under the 12 GB budget (section 3.2). |
| Venv | `~/roplay_agents/.venv-warp`, Python 3.12.3 |
| mujoco / mujoco-warp / warp-lang | 4.1.0 / 4.1.0 / 1.20.0. The run 5 reference numbers were made with mujoco 4.0.1, so the baseline is re-run here. |
| torch | **2.11.0+cu128**, installed for this run (`uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128`; BSD-3). It is the same version as the main venv. |
| numpy | 2.4.6 |
| Merge | `g2-latest` fast-forwarded into `warp`. It brings in run 5 (natural stance, `roplay/rally/natural.py`, U) and the two-cap work. |

### Data and models (licences)

| Item | Licence / URL | Used for | Commercial-OK? |
|---|---|---|---|
| DeepMind competitive robot table tennis ball states (`data/pingpong/rallies.json`, copied read-only from the pingpong worktree, not committed) | CC-BY-4.0 data, https://github.com/google-deepmind/competitive_robot_table_tennis | The "DeepMind" shot set: training-bank balls and eval balls | Yes (with attribution) |
| Gentle feed | Procedural (`SimHuman`, our code) | Training-bank balls and eval balls | Yes |
| Run 5 human bands / U | Published joint-angle numbers (docs/reports/PINGPONG_REPORT_NATURAL.md stage 1). Facts from papers; no dataset. | Style term (contact-pose U) | Yes |
| OpenTTGames, T3Set, TT4D, AMASS, etc. | Non-commercial | **Not used** | – |
| Learned residual policies (`docs/research/ping_pong_learned_1208/*.npz`) | Ours. Trained only on twin rollouts of the two shot sets above. | – | Yes |

No new dataset or model was downloaded. The only install was torch.

## 2. The env: `StrokeEnv` on `WarpRally` (step 1)

### 2.1 What a world is

The planner (`roplay.rally.lowcap`, the IK prior, the gate, `check_plan`, the EKF) is CPU-only. The GPU twin plays
**the arm and the ball**. Episodes therefore come from a **stroke bank** recorded in the CPU `RallyTwin`. The recording
uses `scripts/rally_eval.py --record DIR`, which installs `roplay.rally.stroke_residual.Recorder` as read-only hooks.

For each incoming ball, the bank stores:

- the arm's state at the end of the tick before the person's hit;
- the shot (position, velocity, spin);
- the next servo commands the planner and `Drive` actually sent (feedforward, late re-aims and clipping included);
- the planner's last accepted plan for that ball, with its `_build` arguments (choice, start state, limits, chain flag);
- the CPU outcome (touched / returned / touch log).

```python
from roplay.sim.warp_stroke_env import StrokeEnv, load_bank
bank = load_bank(glob("out/strokes/bank/natural_chain/*_c2.0_*.pkl"))
env = StrokeEnv(tw, n=4096, bank=bank, cap=2.0, horizon=190,       # cap: labelled twin parameter (None = profile 0.3)
                jitter={"pos_m": 0.002, "vel_frac": 0.005, "spin_frac": 0.05})   # per-world launch randomisation
idx = env.reset()                 # random records (gentle + DeepMind shots), arm -> start state, ball launched + jittered
obs = env.obs()                   # (n, 36): the planner's choice for that ball (stroke_residual.obs_of)
out = env.run(cmds)               # cmds (190, n, 7) servo targets; default = the recorded ones (the scripted planner)
out["returned"], out["returned_any"], out["touched"], out["land"], out["net"], out["clipped"]
```

| Part | How |
|---|---|
| Cap in the env | `WarpRally._cmd` clips every target to the profile's safe range and to `cap / rate` per tick, and counts clipped ticks per world. The trainer's command builder also steps at most 0.98 × cap per tick, as `Drive` does. |
| Launch randomisation | Each world draws a record from a bank mixing the gentle feed and DeepMind shots (`rally_eval`'s `dm_shot_at`: real DeepMind speed and spin aimed at the robot's zone), plus a Gaussian jitter on launch position, speed and spin. `reset(paired=True)` gives world h+i world i's draw (common random numbers). |
| Re-hits | A rally re-hit (`RallyTwin._rally_person`) is launched *after* the tick's ball step, a serve before it. Warp launches re-hit balls one tick later (`delay`). The recorder flags it; for the first gentle recordings, which predate the flag, a timing rule infers it (11/11 against flagged records). |
| Horizon | 190 ticks (1.9 s). Recorded returns land up to 1.85 s after the launch. Past the recording, the arm holds its last command (every contact is before 1.12 s). |
| Score | `touched` = first blade/handle event. **`returned` (clean)** = the first table or net touch after the hit is the far half's table. `returned_any` = `metrics.ball_rows`' rule: any far-half table touch after the hit. |
| Reward (trainer) | returned +1, touched +0.2, landing near the planner's aim (0.75, 0) up to +0.2, −0.002 per clipped tick, −0.05 for a refused residual, −w_style × (contact-pose U increase over the planner's), −0.02·\|a\|². |

### 2.2 Scripted policy: Warp vs the CPU twin (`scripts/warp/stroke_check.py` → `results/warp/stroke_check.json`)

The bank is run 5's natural_chain config (stance, stand back 0.764 m, IK prior, natural ready, kinetic chain). It
covers training seeds 100-115 (15-16 seeds × 60 balls per shot set and cap; eval seeds 2, 7 and 11 are not
used). Each recorded ball was replayed on Warp from its start state with the recorded commands and no jitter. All
balls of a cap run in one batch: 1,865-1,910 worlds in 1.35 s, ~2,700 sim-s per wall-s.

| Cap | Balls (with a plan) | Same touched | Clean returns, CPU vs Warp (DM balls with a touch log) | Same clean verdict | Any-bounce returns, CPU vs Warp (all) | Same any-bounce verdict |
|---|---|---|---|---|---|---|
| 1.0 | 1910 (846) | **1898 / 1910** | 133 vs 139 of 954 | **944 / 954** | 409 vs 324 | 1789 / 1910 |
| 2.0 | 1865 (1445) | **1855 / 1865** | 351 vs 346 of 961 | **930 / 961** | 935 vs 861 | 1713 / 1865 |

**Today's planner strokes give the same touches and the same clean returns on Warp as on the CPU (97-99% of balls).**

The any-bounce rule disagrees more. That is not physics: under that rule the CPU counts balls that hit the robot's
own half after the stroke and dribble over the net 1-3 bounces later. Warp shows the same bounces but its
horizon ends first.

**The twin's standard metric counts those dribbles as returns.** On these DM balls, the any-bounce return rate is
43.5% at cap 2.0 against 36.5% clean, and 21.4% at 1.0 against 13.9% clean. The CPU judge below reports both
(`return_rate` and the new `return_rate_clean`). The ping pong owner may want the clean rule; nothing existing was
changed.

The command rebuilder (below) reproduces the recorded commands exactly for a zero action (max difference 0.0 rad).

### 2.3 The action: a residual on the planner's contact choice (`roplay/rally/stroke_residual.py`)

The policy doesn't output servo commands. It outputs a small change to the **contact the low-cap planner chose**.
The planner (`LowCapStroke._build`) then rebuilds the stroke from that change, and `swing.check_plan` checks it like
any other stroke (the gate with FAST_MARGIN every 5 ms, position rules, body gap, stop from contact). If the stroke
can't be built or fails the check, the planner's own stroke is used. Nothing downstream changes: `Drive` and the
feedforward command it under the cap, and `SimRobot.servo` can still refuse it.

| a[i] in [-1, 1] | Change |
|---|---|
| 0 | contact time ± 30 ms |
| 1-3 | blade contact point ± 3 cm (table frame) |
| 4-5 | face tilt ± 0.15 rad (two directions across the face) |
| 6 | push speed: contact joint velocity × exp(± 0.25), kept under the planner's own bound |

The pose change is one damped least-squares step on the blade position and normal Jacobian at the planner's contact
pose. The step is **limit-aware**: joints that would come within 0.03 rad of the safe range are locked and the step
is re-solved. Without that, most residuals were refused, because the planner's contact poses sit on joint limits.

The observation has 36 numbers: the planner's choice at plan time (predicted contact point, ball velocity and spin,
face normal, blade velocity, contact joint velocity and pose, lead time, predicted landing, re-plan / chain flags, cap).

**On Warp**, a world's commands are the recorded commands plus (feedforward of the modified plan − feedforward of
the recorded plan) from the plan's first tick on (`Rebuilder.commands`). The result is then clipped to the safe range
and to 0.98 × cap per tick, as `Drive` does. Only the planner's *last* plan for the ball is modified.
**On the CPU twin**, `stroke_residual.install(lc, policy)` wraps `_build`, so every plan and re-plan gets the
residual. That is a train/judge mismatch: it is one reason the Warp and CPU numbers below differ.

## 3. Training (step 2)

All training uses cap 2.0 and 1.0 banks of run 5's natural_chain strokes. The validation records are seeds 113-115;
the CPU eval seeds (2, 7, 11) are never seen. Episodes are one stroke long, so this is a contextual bandit.
Each iteration:

1. CPU workers rebuild n/2 residual strokes (planner + `check_plan`).
2. Warp plays them, plus the planner's own stroke on the same jittered balls (`--paired`, common random numbers).
3. PPO updates (MLP 128-128, tanh, clip 0.2, 8 epochs, advantage = R(residual) − R(planner, same ball)).

The reward:

- +1 for a clean return;
- +0.2 for a touch;
- up to +0.2 for landing near the planner's aim;
- −0.002 per clipped tick;
- −0.05 for a refused residual;
- −0.3 × (increase in contact-pose U over the planner's), the style term from run 5's prior;
- −0.02·|a|².

![PPO curves, cap 2.0](ping_pong_learned_1208/ppo_curves_c2.0.png)
![PPO curves, cap 1.0](ping_pong_learned_1208/ppo_curves_c1.0.png)

`scripts/warp/stroke_curves.py`: validation on Warp (held-out strokes: 275 at cap 2.0, 162 at 1.0; exact launch and 4 jittered copies),
paired training returns, contact-pose U, against simulated seconds.

### 3.1 What I tried, in order (cap 2.0; the last row is cap 1.0)

| Run | Setup | Warp result |
|---|---|---|
| CEM, constant residual | 10 iterations, 1,024 worlds, early 5-seed bank | val 67% vs planner 71% (49 strokes): **no gain** |
| Headroom check | 251 strokes × 16 random residuals (± 0.3 and ± 0.7 of full scale) + the planner under jitter | planner 68% exact; **80% of strokes flip outcome under a 2 mm / 0.5% / 5% launch jitter**; the best of 16 random residuals returns 84% of strokes, random ones 65% on average |
| PPO v1 | unpaired (advantage R − V), 2,048 worlds, 100 iterations | val 60-63% vs 61% (exact), 58-61% vs 57% (jittered); `used` fell to 0.36 (the policy learned to be refused and fall back) |
| PPO v2, clip penalty 0.02 | paired, 4,096 worlds | penalties alone made the paired gain negative (−0.12 to −0.16); stopped after 24 iterations |
| **PPO v2** | paired, clip 0.002, 4,096 worlds, 120 iterations | train: residual 0.57-0.58 vs planner 0.555-0.56 on the same jittered balls (+1 to +2 points, about 1-2 SE); val 59-63% vs 61% (exact), 58-62% vs 59% (jittered), i.e. flat; **contact-pose U 0.83 → 0.80** |
| **PPO v2, cap 1.0** | paired, clip 0.002, 2,048 worlds, 80 iterations, 3 workers (RAM was short) | train: residual 0.32-0.34 vs planner 0.30-0.33 on the same balls (+1 to +2 points); val (162 strokes) 35-37% vs 36% (exact), 32-38% vs 33% (jittered): flat; U unchanged (0.61-0.62) |

The headroom check says what the problem is. A stroke's outcome is mostly decided by small differences in the
incoming ball, which the policy can't see (it sees the planner's *prediction*; section 5). Some residual would help
most strokes, but which one is close to noise given the observation. PPO finds about one point of mean gain on
training balls and nothing on held-out balls. What it does find is a **more human contact pose at no Warp cost**:
the style term works, the return term doesn't move.

### 3.2 Compute (RTX 5090 laptop, shared)

| Run | Worlds | Iterations | Simulated seconds | Wall | Per iteration: CPU rebuild / GPU rollout | GPU memory (process) |
|---|---|---|---|---|---|---|
| PPO v1 | 2,048 | 100 | 0.59 M | 822 s | 4.6 s / 1.3 s (8 workers) | 522 MB |
| PPO v2 | 4,096 (half replay the planner) | 120 | 1.41 M | 2,227 s | 7.4 s / 1.7 s (7 workers) | 640 MB |
| PPO v2, cap 1.0 | 2,048 (half replay the planner) | 80 | 0.47 M | 1,266 s | 7.7 s / 1.2 s (3 workers) | 522 MB |
| Step-1 check | 1,865-1,910 | 1 | 3.6 k | 1.35 s | – (recorded commands) | not logged separately (same Warp model) |

The GPU is not the bottleneck. The CPU planner rebuild and `check_plan` for each residual stroke take 75-80% of the
wall time. Warp alone runs ~2,700 sim-s per wall-s at n ≈ 1,900. GPU memory stayed under 0.7 GB, far below the
12 GB budget. torch's own allocation was ~23 MB.

## 4. The judge: CPU RallyTwin (step 3)

Settings are run 5's natural_chain config with `--diag --natural`. Each 3-seed group is 30 balls per seed and shot
set (`scripts/warp/stroke_eval.sh`); the same configuration is run with and without
`--residual docs/research/ping_pong_learned_1208/ppo_residual_c{cap}.npz`. The brief's eval seeds are 2, 7 and
11. Because the first results were within noise, I added seeds 17, 19, 23 and, for cap 1.0 DM, 29, 31, 37. None of
them was used in training (100-115). All rows are in `results/warp/stroke_cpu_table.md`; the per-run summaries are
in `results/warp/stroke_cpu_eval/`.

**Seeds 2, 7, 11** (the brief's protocol). Run 4 and run 5 are quoted from `docs/research/ping_pong_natural_1207/table.md`:

| Cap, shots | Run 4 (before) | Run 5 natural_chain | Planner, re-run here | **+ learned residual** | Clean: planner → learned | Contact U: planner → learned (run 4) | Faults |
|---|---|---|---|---|---|---|---|
| 2.0 gentle | 72.2% | 52.2% | 52.2% | **58.9%** | 47.8% → 56.7% | 0.92 → **0.82** (1.92) | 0 / 0 |
| 2.0 DM | 52.2% | 51.1% | 51.1% | 50.0% | 41.1% → 45.6% | 0.81 → 0.84 (1.88) | 0 / 0 |
| 1.0 gentle | 55.6% | 18.9% | 16.7% | 17.8% | 15.6% → 14.4% | 0.56 → 0.61 (1.87) | 0 / 0 |
| 1.0 DM | 46.7% | 17.8% | 17.8% | **31.1%** | 12.2% → 21.1% | 0.56 → 0.60 (1.83) | 0 / 0 |

The planner re-run reproduces run 5 exactly except 1.0 gentle (two balls fewer).
Run 5 used mujoco 4.0.1 and this run 4.1.0. Aborts are 0-2 per cell for both policies.

**Pooled over all seed groups** (`scripts/warp/stroke_pool.py` → `results/warp/stroke_cpu_pooled.json`). The rallies
diverge once a stroke changes, so the comparison is unpaired; SE is the standard error of the difference.

| Cap, shots | Seeds | Balls each | Planner | Learned | Difference (SE, z) | Clean returns: planner → learned (z) |
|---|---|---|---|---|---|---|
| 2.0 gentle | 2 7 11 17 19 | 150 | 52.7% | **62.7%** | **+10.0 (5.7, 1.8)** | 47.8% → 56.7% (seeds 2 7 11 only; 1.2) |
| 2.0 DM | 2 7 11 17 19 23 | 180 | 51.7% | 50.0% | −1.7 (5.3, −0.3) | 43.9% → 46.7% (0.5) |
| 1.0 gentle | 2 7 11 17 19 23 | 180 | 23.9% | 23.3% | −0.6 (4.5, −0.1) | 15.6% → 18.9% (0.8) |
| 1.0 DM | 2 7 11 17 19 23 29 31 37 | 270 | 16.7% | **25.9%** | **+9.3 (3.5, 2.6)** | 11.1% → 17.4% (2.1) |

The cap 2.0 gentle learned run has no seed 23: it never finished (section 7.1). Seeds 17 and 19 came from
`scripts/warp/seed_hang_check.py`, which logs only return counts. The planner's seed 23 is left out of the pooled
row to keep the seeds matched.

What the CPU judge says:

- **Cap 1.0 DM: a gain, +9.3 points (z 2.6).** It is positive in all three seed groups (+13.3, +6.7, +7.8) and also
  shows on the clean rule (z 2.1). The policy plays more strokes (104 vs 87 of 270 balls) and fewer of them go into
  the net or wide (24 vs 34). The mechanism shows in `stroke_residual.install`: a residual candidate can pass
  `check_plan` where the planner's own candidate fails ("run-up: not enough time"), so the planner gets a stroke it
  would not have had. That path doesn't exist on Warp, where only recorded strokes are trained and validated. It
  would explain why Warp's validation was flat at 1.0 while the CPU moved. The price is contact U 0.56 → 0.60-0.65,
  still far from run 4's 1.83.
- **Cap 2.0 gentle: probably a gain, +10 points (z 1.8),** with a *lower* contact U (0.92 → 0.82; seeds 2 7 11).
  This is the one cell with run 5's look and better returns. It is not significant on its own.
- **Cap 2.0 DM and cap 1.0 gentle: no change.**
- With four cells tested, a single z of 2.6 is suggestive, not proven. Even the two improved cells stay well
  below run 4: 62.7% vs 72.2% (2.0 gentle) and 25.9% vs 46.7% (1.0 DM). **Run 5's look with run 4's returns is not
  reached.**

Clip: `docs/research/ping_pong_learned_1208/before_learned_c2.0.{mp4,gif}` and `_sheet.jpg`. It shows cap 2.0, gentle,
seed 2, the first two returns of each robot aligned on contact, from side and back views, next to the human reference
pose. **The strokes look almost the same**, as expected from a ±3 cm / ±0.15 rad nudge: contact U 1.15 → 0.97 on the
first return and 0.82 → 0.85 on the second (different balls). It is included as a record, not as a highlight.

## 5. Why the stroke residual can't buy much: the planner's prediction (`scripts/warp/stroke_pred_error.py`)

For every recorded cap 2.0 stroke with a plan (1,445), I measured how far the planner's predicted contact point
was from the true ball at that instant. The prediction comes from the planner's **last accepted plan** for the
ball, made from the EKF / spin predictor track. The true ball comes from replaying the recorded launch on Warp,
ball only. Results are in `results/warp/stroke_pred_error_c2.0.json`.

| CPU outcome of the stroke | Strokes | Prediction error, median | p90 | Plan made before contact (median) |
|---|---|---|---|---|
| returned | 911 | **6.7 cm** | 11.7 cm | 0.39 s |
| touched, not returned | 206 | 8.9 cm | 24.0 cm | 0.42 s |
| missed | 328 | **22.4 cm** | 46.4 cm | 0.65 s |

| Prediction error | Strokes | Return rate |
|---|---|---|
| < 3 cm | 70 | 81% |
| 3-5 cm | 226 | 87% |
| 5-10 cm | 585 | 84% |
| ≥ 10 cm | 564 | **29%** |

The residual can move the contact point by at most 3 cm, and it only sees the planner's prediction. Above 10 cm
of error, 39% of strokes, the return rate falls from about 85% to 29%. A stroke-shape correction can't fix that.
The missed balls are also the ones whose last plan was made earliest (0.65 s before contact): the planner stopped
re-planning on them. In the CPU planner's stats, most re-plans are refused for "run-up: not enough time at this
cap" or "chain: no time to stage".

Caveat: in the CPU twin, `rally_play._correct` adds a late across-face re-aim to the commands, so the paddle ends up
closer than the plan says. Still, the errors on missed balls are many times larger than anything a re-aim or
residual can absorb.

## 6. What transfers from Warp to the CPU twin

- **Physics: yes.** With the same commands, Warp and the CPU twin agree on touches for 99.4-99.5% of balls and on clean
  returns for 97-99% (section 2.2). A stroke that returns on Warp returns on the CPU.
- **The cap and the safety checks: by construction.** Every residual stroke on the CPU is built by the planner and
  passes `check_plan`; the CPU runs show 0 faults. Warp enforces the cap per tick in `WarpRally._cmd` and counts
  clipped ticks. The recorded planner commands clip 0 ticks there. Residual strokes clip a mean of 6 ticks per
  stroke at cap 2.0 and 12 at 1.0, counting the command builder's 0.98 × cap step clip and the env's clip together.
  The planner's commands already run at `Drive`'s step limit in places, so any feedforward change on top of them
  gets clipped back. The physics plays the clipped commands, and the training reward charges for them.
- **The policy's effect: only partly.** On Warp the residual modifies the planner's *last* plan for a recorded ball.
  On the CPU it wraps every `_build` call, so it also acts on early plans, re-plans and candidates the planner
  later drops. Per 90-ball eval, 61-77 (cap 1.0) and 382-401 (cap 2.0) residual strokes were built and passed
  `check_plan`, against 29-37 and 60-70 strokes played. So most played strokes carry the residual; there are several
  plans per ball. Most `_build` calls fail for the planner itself as well ("chain: no time to stage", "run-up: not
  enough time at this cap") and then fall back to the same failure. The rallies also diverge: once one stroke
  changes, the next incoming balls differ, so the CPU numbers are not paired.
- **The style term: the direction transfers, the size does not.** Warp contact-pose U fell 0.83 → 0.80 at cap 2.0.
  On the CPU, contact U fell 0.92 → 0.82 on gentle balls but rose 0.81 → 0.84 on DM balls, and rose 0.56 → 0.60 at
  cap 1.0. All of these are small next to the run 4 → run 5 gap (1.9 → 0.6-0.9).

## 7. What's blocked

- **The return-rate ceiling isn't in the stroke.** Section 5: 39% of strokes have a contact prediction ≥ 10 cm off
  when the last plan is made, and those return 29% of the time. A 3 cm, ± 30 ms residual on the planner's choice
  can't recover them, and the policy only sees the prediction. The headroom check (80% of outcomes flip under a few
  mm of launch jitter) says the same: outcomes are decided by what the planner doesn't know.
- **The CPU planner is the training bottleneck.** 75-80% of wall time is the CPU rebuild and `check_plan` per
  residual stroke. Warp's GPU side is idle most of the time. A GPU port of `LowCapStroke._build` + `check_plan`
  would be needed for ~10x more samples. That is a big port of safety-relevant code and was not attempted.
- **Cap 1.0 has few strokes to learn from.** Only 846 of 1,910 recorded balls have a plan at cap 1.0. Most never
  get a stroke ("run-up: not enough time at this cap"), and a residual on a stroke that doesn't exist can't help.
- **Cap 0.3 (the profile's cap) was not trained.** At 0.3 rad/s (0.18 m/s at the paddle) no swung return is possible
  (`docs/research/ping_pong.md`). The only return there is the block (P1, `roplay.rally.block`), which isn't the low-cap
  stroke this residual sits on. It stays the robot's cap; nothing here changes it.
- **The AMP-style discriminator was not tried.** The simple U term already moved U the right way on Warp. The
  limit was returns, not style, so a discriminator would not have addressed it.

### 7.1 A twin liveness bug: a ball resting on the robot's half never ends the point (pre-existing; reported, not changed)

The learned-policy eval at cap 2.0, gentle, seed 23, never finished: one worker ran at 100% CPU for 3 h.
Re-running that seed alone with a traceback dump (`scripts/warp/seed_hang_check.py`) showed the cause. On the
seed's last ball (ball 30), the robot's return bounced on its own half, touched the net and rolled back. It then
lay on the robot's half of the table (x = −0.47 m, 1 cm/s). After the robot's contact, `rally_play._one_ball`
ends a point only on "returned", "long" (x past the far end) or "track lost for 0.5 s". A ball resting on the table
stays tracked, so the loop never exits. Each tick, `RallyTwin._rally_person` also rescans the growing touch log,
which had 3,000 `table_top` touches after 38 simulated seconds. Files: `results/warp/stroke_hang_s23_traceback.log`
and `results/warp/stroke_hang_s23_state.json`.

- It is not a safety issue: the arm holds its pose under the same gate. It *is* a liveness gap that the robot
  would share in principle (a dead ball on our half after a net cord: the play loop would wait until the ball is
  taken away and the track is lost).
- The planner alone never hit it: not in the 810 CPU-judged balls here, nor in the ~3,800 balls of the bank
  recordings. A residual stroke made the weak net-cord return that triggered it once.
- I didn't change `rally_play` or the twin: they are the judge, and the fix belongs to the ping pong owner. The
  fix would be a dead-ball rule after contact, e.g. ball speed < 0.1 m/s on our half for 0.5 s → "return_out: net".

## 8. Next steps

1. **Train where the CPU path acts.** The CPU gain at 1.0 DM seems to come from residual candidates that rescue a
   stroke the planner's own candidate couldn't build. Warp training never sees that, because the bank only holds
   recorded strokes. A bank recorded *with* the residual policy installed (`rally_eval --record --residual`),
   followed by retraining, would close the loop (DAgger-style).
2. **Fix prediction before stroke shape.** Section 5: the misses are 20-45 cm prediction errors from plans made
   0.65 s before contact that are never refined. The levers are re-plan acceptance late in the run-up (why
   "run-up: not enough time at this cap" refuses refinements) and the predictor itself. This is planner work, not
   learning work.
3. **Get the judge's noise down.** With unpaired rallies, a ±5-point SE on the difference takes ~130-200 balls
   per policy and cell. A ball-by-ball paired judge would serve each recorded ball from the same arm state to both
   policies, as the Warp bank does, which means a `rally_eval` mode that serves the recorded balls instead of a
   live rally. How much it saves depends on how correlated paired outcomes are. On Warp, outcomes flip often under
   launch jitter, so the saving may be modest.
4. **A GPU build + check** (`LowCapStroke._build`, `check_plan`) would remove the CPU bottleneck (75-80% of training
   wall time). It is safety-relevant code, so a Warp port would need its own agreement test against the CPU
   version: the same plan accepted or refused for every banked stroke.
5. **For the ping pong owner:** (a) the dead-ball liveness gap (7.1); (b) `metrics.ball_rows` counts own-half dribbles
   as returns (section 2.2; `return_rate_clean` added alongside, nothing existing changed). At cap 1.0 gentle,
   seeds 17 19 23, the planner shows 31.1% any-bounce returns but only 15.6% clean.

