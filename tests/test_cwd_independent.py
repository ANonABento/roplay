"""The same inputs whatever the process' working directory (12-15: a saved look's rehearsal ranked different grips run
from a checkout's root and from a scratch folder).

What changed with the cwd was the `roplay` package itself, and everything it reads relative to its own file (configs/,
data/reach, data/twin): a `python scripts/x.py` without a sys.path pin imported the Mac venv's editable install (the
main checkout, whatever branch it is on) -- not its own checkout's code -- while `python -m` / `-c` /
`PYTHONPATH=.` took the cwd's. And the voice process' relative defaults (configs/voices.yaml,
data/robot/a4/demo_table.yaml) were opened relative to the cwd (load_voices falls back to its defaults silently when
the file isn't there). Each check below runs from the checkout's root and from an empty folder: the same answer."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# a pinned script, loaded as the interpreter would run it (-I: no cwd, no PYTHONPATH on sys.path; the venv's
# site-packages and its editable install stay)
PROBE_SCRIPT = r"""
import json, runpy, sys
runpy.run_path(sys.argv[1], run_name="__probe__")  # module level only: its imports and the pin, not main()
import roplay
print(json.dumps({"roplay": roplay.__file__}))
"""

# the rehearsal's and the voice session's inputs, from code imported as `python -m` from the checkout's root does
LOADER = r"""
import hashlib, json, sys
sys.path.insert(0, sys.argv[1])
import roplay
from roplay.motion.reach import CACHE_DIR
from roplay.paths import repo_path
from roplay.runtime.g2.voice.run import anchor_file_opts, build_parser
from roplay.sim.tabletop import load
from roplay.voice.voices import load_voices

a = anchor_file_opts(build_parser().parse_args(["loop", "--persona-file", "configs/personas/rookie.yaml"]))
meas = load(a.table_scene)
print(json.dumps({
    "roplay": roplay.__file__, "reach_cache": str(CACHE_DIR), "voices": a.voices, "table_scene": a.table_scene,
    "persona_file": a.persona_file, "repo_path": repo_path("data/robot/a4/demo_table.yaml"),
    "voices_table": {k: repr(v) for k, v in sorted(load_voices(a.voices).items())},
    "scene": hashlib.sha1(json.dumps(meas, sort_keys=True, default=str).encode()).hexdigest()}))
"""


def _run(cwd, *args):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    p = subprocess.run([sys.executable, "-I", *args], cwd=cwd, env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


def test_a_script_imports_its_own_checkout_from_any_cwd(tmp_path):
    script = str(REPO / "scripts" / "grade_twin.py")  # one of the scripts pinned 12-15 (a main guard: nothing runs)
    here, there = _run(REPO, "-c", PROBE_SCRIPT, script), _run(tmp_path, "-c", PROBE_SCRIPT, script)
    assert here == there == {"roplay": str(REPO / "roplay" / "__init__.py")}


def test_voice_and_rehearsal_inputs_resolve_the_same_from_any_cwd(tmp_path):
    here, there = _run(REPO, "-c", LOADER, str(REPO)), _run(tmp_path, "-c", LOADER, str(REPO))
    assert here == there
    assert here["roplay"] == str(REPO / "roplay" / "__init__.py")
    assert here["voices"] == str(REPO / "configs" / "voices.yaml")
    assert here["table_scene"] == here["repo_path"] == str(REPO / "data" / "robot" / "a4" / "demo_table.yaml")
    assert here["persona_file"] == str(REPO / "configs" / "personas" / "rookie.yaml")
    assert here["reach_cache"] == str(REPO / "data" / "reach")


def test_repo_path():
    from roplay.paths import repo_path

    assert repo_path(None) is None and repo_path("") == ""
    assert repo_path("/abs/x.yaml") == "/abs/x.yaml"
    assert repo_path("configs/voices.yaml") == str(REPO / "configs" / "voices.yaml")


# scripts that pick the code they run on purpose (an A/B's code dirs, the scorecard's code under test via PYTHONPATH,
# --repo): a pin to their own checkout would run the wrong code
UNPINNED_ON_PURPOSE = {"rehearse_ab.py", "console_v3_fixtures.py", "robot_day_twin_check.py", "scorecard_jobs.py"}
PIN = re.compile(r"sys\.path\.insert\(0, str\((ROOT|REPO|Path\(__file__\)\.resolve\(\)\.parents\[1\]|"
                 r"Path\(__file__\)\.resolve\(\)\.parent\.parent)\)\)")


def test_every_script_that_imports_roplay_pins_its_checkout():
    missing = []
    for f in sorted((REPO / "scripts").glob("*.py")):
        src = f.read_text()
        if f.name in UNPINNED_ON_PURPOSE or not re.search(r"^\s*(from roplay[\. ]|import roplay)", src, re.M):
            continue
        if not PIN.search(src):
            missing.append(f.name)
    assert not missing, ("these scripts import roplay without `sys.path.insert(0, str(Path(__file__).resolve()"
                         f".parents[1]))`: from a worktree they run the venv's editable install's code: {missing}")
