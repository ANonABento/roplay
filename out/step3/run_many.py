"""Run several python commands in sequence (each its own process), printing the lines that match a prefix.
usage: run_many.py JOBS.json  -- [[prefix, script, arg...], ...]"""
import json
import os
import subprocess
import sys

env = dict(os.environ, PYTHONPATH=".", MUJOCO_GL="egl", TORCHDYNAMO_DISABLE="1")
PY = "/home/rlwrld-us-05/roplay_agents/.venv-curobo/bin/python"
jobs = json.loads(open(sys.argv[1]).read())
for job in jobs:
    prefix, cmd = job[0], job[1:]
    p = subprocess.run([PY, *cmd], env=env, capture_output=True, text=True)
    lines = [ln for ln in (p.stdout + p.stderr).splitlines() if not prefix or ln.startswith(prefix)]
    err = (p.stdout + p.stderr).split("Exception ignored in: <function MotionPlanner.__del__")[0]
    print("\n".join(lines[-20:]) if lines else f"[{cmd}] rc={p.returncode} {err[-1500:]}", flush=True)
