# Stroke learning on the batched GPU twin (WarpRally) with a human-motion style term

2026-12-07/08, branch `warp`, offline and twin-only. Nothing here touched the robot. No ssh or scp was used and no
hardware moved. The profile's `control:` cap (0.3 rad/s) is unchanged: 1.0 and 2.0 rad/s are labelled twin
parameters (`--cap`, `StrokeEnv(cap=)`). No safety code changed (safety.py, motion_gate.py, real_g2.py,
speed_cap.py, `swing.check_plan`, the self-body check, the person rule), and there were no config, CLAUDE.md or
permission edits. **The CPU `RallyTwin` is the judge.** Every result in the results table comes from
`scripts/rally_eval.py`, not from Warp numbers.

<!-- RESULTS-SUMMARY -->

## 1. Setup and versions

| | |
|---|---|
| GPU | RTX 5090 Laptop, 24 GB, shared with ping pong run 6. My GPU use stayed well under the 12 GB budget (section 4). |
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
| Run 5 human bands / U | Published joint-angle numbers (PINGPONG_REPORT_NATURAL.md stage 1). Facts from papers; no dataset. | Style term (contact-pose U) | Yes |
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

![PPO curves](ping_pong_learned_1208/ppo_curves_c2.0.png)

`scripts/warp/stroke_curves.py`: validation on Warp (275 held-out strokes, exact launch and 4 jittered copies),
paired training returns, contact-pose U, against simulated seconds.

### 3.1 What I tried, in order (cap 2.0)

| Run | Setup | Warp result |
|---|---|---|
| CEM, constant residual | 10 iterations, 1,024 worlds, early 5-seed bank | val 67% vs planner 71% (49 strokes): **no gain** |
| Headroom check | 251 strokes × 16 random residuals (± 0.3 and ± 0.7 of full scale) + the planner under jitter | planner 68% exact; **80% of strokes flip outcome under a 2 mm / 0.5% / 5% launch jitter**; the best of 16 random residuals returns 84% of strokes, random ones 65% on average |
| PPO v1 | unpaired (advantage R − V), 2,048 worlds, 100 iterations | val 60-63% vs 61% (exact), 58-61% vs 57% (jittered); `used` fell to 0.36 (the policy learned to be refused and fall back) |
| PPO v2, clip penalty 0.02 | paired, 4,096 worlds | penalties alone made the paired gain negative (−0.12 to −0.16); stopped after 24 iterations |
| **PPO v2** | paired, clip 0.002, 4,096 worlds, 120 iterations | train: residual 0.57-0.58 vs planner 0.555-0.56 on the same jittered balls (+1 to +2 points, about 1-2 SE); val 59-63% vs 61% (exact), 58-62% vs 59% (jittered), i.e. flat; **contact-pose U 0.83 → 0.80** |

The headroom check says what the problem is. A stroke's outcome is mostly decided by small differences in the
incoming ball, which the policy can't see (it sees the planner's *prediction*; section 5). Some residual would help
most strokes, but which one is close to noise given the observation. PPO finds about one point of mean gain on
training balls and nothing on held-out balls. What it does find is a **more human contact pose at no Warp cost**:
the style term works, the return term doesn't move.

### 3.2 Compute (twin cap 2.0, RTX 5090 laptop, shared)

| Run | Worlds | Iterations | Simulated seconds | Wall | Per iteration: CPU rebuild / GPU rollout | GPU memory (process) |
|---|---|---|---|---|---|---|
| PPO v1 | 2,048 | 100 | 0.59 M | 822 s | 4.6 s / 1.3 s (8 workers) | 522 MB |
| PPO v2 | 4,096 (half replay the planner) | 120 | 1.41 M | 2,227 s | 7.4 s / 1.7 s (7 workers) | 640 MB |
| Step-1 check | 1,865-1,910 | 1 | 3.6 k | 1.35 s | – (recorded commands) | not logged separately (same Warp model) |

The GPU is not the bottleneck. The CPU planner rebuild and `check_plan` for each residual stroke take 75-80% of the
wall time. Warp alone runs ~2,700 sim-s per wall-s at n ≈ 1,900. GPU memory stayed under 0.7 GB, far below the
12 GB budget. torch's own allocation was ~23 MB.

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
