"""Run pytest args (or a script: first arg *.py, an absolute path) inside the clean-HEAD worktree
out/step3/base (baseline for the flag-off goldens)."""
import os
import subprocess
import sys

base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "base")
env = dict(os.environ, PYTHONPATH=base, MUJOCO_GL="egl")
py = "/home/rlwrld-us-05/roplay_agents/.venv-curobo/bin/python"
cmd = [py, *sys.argv[1:]] if sys.argv[1].endswith(".py") else [py, "-m", "pytest", "-q", "-p", "no:cacheprovider", *sys.argv[1:]]
p = subprocess.run(cmd, cwd=base, env=env, capture_output=True, text=True)
print((p.stdout + p.stderr)[-3000:])
