#!/bin/bash
cd /home/rlwrld-us-05/roplay_agents/curobo
export PYTHONPATH=. MUJOCO_GL=egl TORCHDYNAMO_DISABLE=1
PY=/home/rlwrld-us-05/roplay_agents/.venv-curobo/bin/python
$PY out/step3/prof_backend.py rec 2>&1 | tail -1
for v in base novoxel nomesh; do $PY out/step3/prof_backend.py $v 2>&1 | grep "^$v"; done
$PY out/step3/prof_backend.py slots0 '{"held_slots": 1}' 2>&1 | grep "^slots0"
$PY out/step3/prof_backend.py cache80 '{"cache_sizes": {"cuboid": 80, "mesh": 48, "cylinder": 8, "capsule": 48}}' 2>&1 | grep "^cache80"
