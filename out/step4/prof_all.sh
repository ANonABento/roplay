#!/bin/bash
# cProfile every look, today and split + step 4 (out/step4/prof_{set}_{mode}.json + prof4_*.log)
cd "$(dirname "$0")/../.."
export PYTHONPATH=. MUJOCO_GL=egl TORCHDYNAMO_DISABLE=1
PY=$HOME/roplay_agents/.venv-curobo/bin/python
for s in golden live rand; do
  for m in today curobo4; do
    $PY out/step4/prof_split.py $s $m > out/step4/prof4_${s}_${m}.log 2>&1
  done
done
echo done
