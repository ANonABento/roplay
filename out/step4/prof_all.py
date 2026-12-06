"""cProfile every look, today and split + step 4: prof_split.py per set and mode (-> prof_{set}_{mode}.json,
prof4_{set}_{mode}.log), one after the other."""
import os
import subprocess
import sys

env = {**os.environ, "PYTHONPATH": ".", "MUJOCO_GL": "egl", "TORCHDYNAMO_DISABLE": "1"}
modes = sys.argv[1:] or ["today", "curobo4"]
for s in ("golden", "live", "rand"):
    for m in modes:
        with open(f"out/step4/prof4_{s}_{m}.log", "w") as f:
            subprocess.run([sys.executable, "out/step4/prof_split.py", s, m], stdout=f, stderr=subprocess.STDOUT, env=env)
        print(s, m, "done", flush=True)
