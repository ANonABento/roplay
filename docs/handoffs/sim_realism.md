# Handoff: a better, more realistic twin (Track C+)

Read `docs/handoffs/_common.md` first.

## Why
The twin said "success" on every real A1 try that failed (roadmap, Track C): its grip is more
generous than real aluminium and soft pads, the fingertips' forward sweep pushes items out of the
real hand but not the twin's, light items get flicked on the robot but not in sim. Every twin
result (A3 grasp rates, the A4 bench, demo 2's sweep) is only as good as this. Second goal: the
twin's cameras should look real enough to test the eyes (A2) in sim.

## Phase 1: research (write `docs/research/sim_realism.md`)
Survey how the best do sim-to-real for manipulation, 2024-2026, and what we'd adopt:
- physics engines and contact: MuJoCo 3.x (soft contacts, `solref`/`solimp`, elliptic cones,
  MJX / MuJoCo Warp), Isaac Sim / Isaac Lab, Genesis, ManiSkill3 / SAPIEN, Drake (hydroelastic
  contact); which models soft pads + thin aluminium best and runs on our Mac + Thor;
- system identification / real-to-sim calibration of grippers and contact from logged robot data
  (friction, compliance, finger dynamics), e.g. differentiable-sim fitting, Bayesian / CMA-ES
  parameter search, ASID-style active exploration;
- domain randomisation vs calibration: what the best grasping work does now;
- visual realism: Gaussian-splat / NeRF real-to-sim scenes, photoreal rendering, depth-noise
  models of RGB-D cameras (our head camera), for testing perception in the twin;
- what vendors ship for our hardware (AgiBot G2 / OmniPicker models, Genie Sim, any official MJCF).
Recommend one path. Note cost (GPU, time) and what runs where.

## Phase 2: build (after the user OKs the recommendation)
1. **Contact calibration from the robot's logs.** Real runs already log the measured hand pose,
   every close step and the result (`data/robot/a1/live*`, `$ROPLAY_DATA/a3/grips.jsonl` on the
   Thor, `data/robot/a4/*.json`). Fit pad friction, compliance, finger sweep / splay (the roadmap
   lists the measured angles) and closing speed so the twin reproduces each logged outcome.
2. **Test:** the twin's verdict matches the robot's on the logged A1/A3 tries, >= 90 % agreement,
   held-out tries included. A script prints the agreement table.
3. **Camera realism (if Phase 1 says it's affordable):** head RGB-D in the twin with a measured
   depth-noise model (the depth error numbers are in the roadmap's A0) so `roplay/perception`
   can be tested on twin frames.

## You own
New modules under `roplay/sim/calib/` (or as your research decides), the gripper / contact
parameters in the robot model files (`roplay/sim/g2_model.py` and the MJCF / profile files it
loads: coordinate with the arm session before changing defaults that make their tests move),
`scripts/sim_calib_*.py`, `tests/test_sim_calib*.py`, `docs/research/sim_realism.md`.
Don't edit `roplay/sim/skills.py` or `roplay/sim/rehearse.py` (arm session). When your calibrated
parameters are ready, the switch-over is a one-line default the arm session agrees to; run their
tests (`tests/test_table_job.py`, `tests/test_a1.py`) before and after and report the changes.
