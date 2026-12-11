# RoPlay

Modular, neuro-symbolic robotics stack for the **Fast-Food Worker** portfolio demo on AgiBot G2 (Jetson Thor) + RB-Y1 cross-embodiment validation.

## Quick Start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,sim-cpu]"
# G2 model sources for the digital twin and its test fixtures (git-ignored)
git clone --depth 1 https://github.com/AgibotTech/genie_sim_robot_model third_party/genie_sim_robot_model
python -m roplay.sim.g2_model          # build the twin -> data/twin/g2/mj<MuJoCo version>/g2.xml
python -m pytest -m smoke
```

Run `python -m pytest` for the full suite. The `console` and `capture` extras add dependencies for those areas.

The [pull request checks](.github/workflows/pr-checks.yml) run Python and console frontend tests on GitHub-hosted runners. The offline twin job builds the G2 model from a pinned public revision. The smoke report lists skips for optional local data such as saved robot-day looks.

```bash
mjpython -m roplay.sim.view            # look at it (macOS viewer needs mjpython)
mjpython -m roplay.sim.scene --venue demo_booth --seed 3   # our demo booth around it
python -m roplay.sim.venue demo_booth --png plan.png        # its floor plan
mjpython -m roplay.sim.robot --venue demo_booth            # watch the robot visit every station
python -m roplay.motion.reach --png out/                    # build the reach maps, draw comfort at table height
python -m roplay.sim.sensors --png out/ --station fries     # what the head color + depth cameras see
pytest tests/test_twin_vs_robot.py                          # twin vs the real robot (data/robot/<date>/)
# on the robot (read-only): python3 roplay/runtime/g2/twin_snapshot.py /data/roplay/snap_<date>
```

## Code map

- [Vid2Sim](roplay/vid2sim/) extracts task evidence from video. The [Skill Factory](roplay/factory/) builds assets and evaluates skills.
- [Orchestrator](roplay/orchestrator/) handles task decisions. [Voice](roplay/voice/) handles conversation and [persona configs](configs/personas/) define the available characters.
- [Simulation](roplay/sim/) and [motion](roplay/motion/) implement the twin and planning. The [G2 runtime](roplay/runtime/g2/) connects to the robot.
- [Console source](console_app/) and [local setup instructions](docs/console_plan.md#current-local-setup) cover the operator UI.

## Plan
See [`docs/plan.md`](docs/plan.md) for the fast-food demo, three personas (Hothead, Rookie, Burnout), embodiment design, procedural digital twin, and navigation.

## Robot
The demo runs entirely on the AgiBot G2's Jetson Thor against the vendor GDK — see
[`docs/g2_robot.md`](docs/g2_robot.md) for robot facts and the bring-up test order, and [`roplay/runtime/g2/`](roplay/runtime/g2/) for the onboard scripts.
