# RoPlay

Modular, neuro-symbolic robotics stack for the **Fast-Food Worker** portfolio demo on AgiBot G2 (Jetson Thor) + RB-Y1 cross-embodiment validation.

## Quick Start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,sim-cpu,console]"
# G2 model sources for the digital twin (git-ignored)
git clone --depth 1 https://github.com/AgibotTech/genie_sim_robot_model third_party/genie_sim_robot_model
python -m roplay.sim.g2_model          # build the twin -> data/twin/g2/g2.xml
MUJOCO_GL=egl pytest -n 8              # after the twin is built (most tests need it); MUJOCO_GL=egl on a headless Linux box
# (the robot runs mujoco 4.0.1 -- configs/thor/brain-venv.lock.txt -- and the tests are tuned there: `pip install
#  mujoco==4.0.1` for the same numbers; on 4.1.0 the left-arm cube replay in tests/test_a1.py fails)
mjpython -m roplay.sim.view            # look at it (macOS viewer needs mjpython)
mjpython -m roplay.sim.scene --venue demo_booth --seed 3   # our demo booth around it
python -m roplay.sim.venue demo_booth --png plan.png        # its floor plan
mjpython -m roplay.sim.robot --venue demo_booth            # watch the robot visit every station
python -m roplay.motion.reach --png out/                    # build the reach maps, draw comfort at table height
python -m roplay.sim.sensors --png out/ --station fries     # what the head color + depth cameras see
pytest tests/test_twin_vs_robot.py                          # twin vs the real robot (data/robot/<date>/)
# on the robot (read-only): python3 roplay/runtime/g2/twin_snapshot.py /data/roplay/snap_<date>
```

## Ownership Split
* **Person A (Offline Vid2Sim — NVIDIA GPU):** `roplay/vid2sim/` — compiles human demo videos into verified `SkillPackage` JSON artifacts.
* **Person B (Brain, Memory, Sim & Character — Mac CPU / Jetson Thor):** `roplay/orchestrator/`, `roplay/runtime/`, `roplay/character/` — builds the Pre-MVP Steel Thread using `tests/fixtures/mock_soda_can_skill.json`.

## Plan
See [`docs/plan.md`](docs/plan.md) — fast-food demo, 3 personas (Hothead / Rookie / Slacker), hardware-agnostic design (tested on G2 + 2-finger gripper), procedural digital twin, navigation, phases.

## Robot
The demo runs entirely on the AgiBot G2's Jetson Thor against the vendor GDK — see
[`docs/g2_robot.md`](docs/g2_robot.md) for robot facts and the bring-up test order, and [`roplay/runtime/g2/`](roplay/runtime/g2/) for the onboard scripts.
