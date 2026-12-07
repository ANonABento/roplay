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
