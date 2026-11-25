# RoPlay (Stage 0 Scaffold)

Modular, neuro-symbolic robotics stack for the **Fast-Food Worker** portfolio demo on AgiBot G2 (Jetson Thor) + RB-Y1 cross-embodiment validation.

## Quick Start

```bash
git init
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Ownership Split
* **Person A (Offline Vid2Sim — NVIDIA GPU):** `roplay/vid2sim/` — compiles human demo videos into verified `SkillPackage` JSON artifacts.
* **Person B (Brain, Memory, Sim & Character — Mac CPU / Jetson Thor):** `roplay/orchestrator/`, `roplay/runtime/`, `roplay/character/` — builds the Pre-MVP Steel Thread using `tests/fixtures/mock_soda_can_skill.json`.
