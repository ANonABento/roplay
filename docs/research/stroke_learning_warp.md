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
