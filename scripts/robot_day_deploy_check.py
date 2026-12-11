"""Robot-day deploy dry run (Mac only; nothing is sent, nothing on the Thor is touched).

    .venv/bin/python scripts/robot_day_deploy_check.py                     # HEAD vs the last recorded Thor deploy
    .venv/bin/python scripts/robot_day_deploy_check.py --thor-head <sha>   # the Thor's HEAD (preflight prints it)

What the runbook's step 0 would bring to the Thor, worked out here first:
1. the package: `git archive HEAD roplay configs scripts` (what the roplay_src recipe copies; ~/roplay_git pulls the
   same tree), its file count and size, written to --out;
2. the diff against what the Thor runs (--thor-head; default the last deploy written down in
   docs/robot_day_runbook.md, 12-05): files added / changed / deleted (deleted ones have to be removed by hand in
   the plain-copy fallback), and whether the twin model's stamp inputs changed (then the Mac's rebuilt
   data/twin/g2/mj4.0.1/ and the reach maps / carry pose keyed on it must be copied: step 0.5);
3. the Thor's venvs: every entry point the Thor runs is imported here with only the standard library, roplay, a
   stand-in agibot_gdk and the packages of that venv's lock (configs/thor/*.lock.txt) importable. A missing package
   is reported as a WARN to check on the Thor, not proof: both venvs see the system site packages, and the locks
   were frozen 2026-12-01 (the voice venv got mujoco 4.0.1 + mink 1.4.0 on 12-04, decision G4: RECORDED below).
Exit 0 when nothing FAILs.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAST_RECORDED_DEPLOY = "467f8b2"  # docs/robot_day_runbook.md "Results, robot day 2026-12-05": the last pull
STAMP_INPUTS = ["roplay/sim/g2_model.py", "roplay/embodiment/profile.py", "configs/robots"]
# (venv lock, the modules the Thor imports from it): the console + voice process, and the brain-venv tools
ENTRIES = {
    "venv": ["roplay.runtime.g2.console.server", "roplay.runtime.g2.voice.run", "roplay.voice.table_live",
             "roplay.runtime.g2.eyes_look", "roplay.motion.timing"],
    "brain-venv": ["roplay.runtime.g2.real_g2", "roplay.runtime.g2.pick_place", "roplay.runtime.g2.talk_table",
                   "roplay.runtime.g2.carry_pose_test", "roplay.runtime.g2.go_station", "roplay.sim.skills",
                   "roplay.rally.live", "roplay.motion.timing"],
}
# installed on the Thor after the locks were frozen (docs/robot_day_runbook.md "Results, robot day 2026-12-04")
RECORDED = {"venv": {"mujoco", "mujoco-core", "mink", "qpsolvers", "daqp"}}
# stand-alone scripts next to g2common (run as `python3 <script>` from roplay/runtime/g2 with the system python)
G2_SCRIPTS = ["stop_test.py", "home.py", "gpu_gate.py", "drive.py", "arm_response.py", "capture_view.py",
              "twin_snapshot.py", "cam_snap.py", "arm_lookahead.py"]  # (arm_lookahead: imported by stop_test.py)

BLOCKER = r'''
import importlib.abc, importlib.metadata as md, sys, types
allowed_dists = set(sys.argv[1].split(","))
mods = sys.argv[2].split(",")
pkgs = md.packages_distributions()
std = set(sys.stdlib_module_names) | {"roplay", "agibot_gdk", "_distutils_hack", "__main__"}
blocked = []
def norm(n): return n.lower().replace("_", "-").replace(".", "-")
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        top = name.split(".")[0]
        if top in std or top.startswith("_"):
            return None
        dists = pkgs.get(top, [])
        if any(norm(d) in allowed_dists for d in dists):
            return None
        blocked.append(f"{top} ({'/'.join(dists) or 'not installed here'})")
        raise ModuleNotFoundError(f"No module named '{top}' (not in the Thor lock)", name=top)
sys.meta_path.insert(0, Block())
fake = types.ModuleType("agibot_gdk"); fake.JointServoControlReq = lambda: types.SimpleNamespace()
sys.modules["agibot_gdk"] = fake
import json, importlib
res = {}
for m in mods:
    before = len(blocked)
    try:
        importlib.import_module(m)
        res[m] = None if len(blocked) == before else "ok, but tried: " + ", ".join(sorted(set(blocked[before:])))
    except Exception as e:
        res[m] = f"{type(e).__name__}: {e}"
print(json.dumps(res))
'''


def git(*a: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *a], check=True, capture_output=True, text=True).stdout


def lock_dists(lock: Path) -> set:
    out = set()
    for line in lock.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.add(re.split(r"[=<> @]", line, 1)[0].lower().replace("_", "-").replace(".", "-"))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--thor-head", default=LAST_RECORDED_DEPLOY, help="what the Thor runs (default: last recorded deploy)")
    ap.add_argument("--out", default=str(ROOT / "out" / "robot_day"), help="where the package tar goes")
    ap.add_argument("--no-imports", action="store_true", help="skip the venv import check (~1 min)")
    a = ap.parse_args(argv)
    fails = warns = 0

    def say(kind: str, text: str) -> None:
        nonlocal fails, warns
        fails += kind == "FAIL"
        warns += kind == "WARN"
        print(f"{kind:4s}  {text}", flush=True)

    head = git("rev-parse", "--short", "HEAD").strip()
    dirty = git("status", "--porcelain", "--untracked-files=no", "--", "roplay", "configs", "scripts").strip()
    say("WARN" if dirty else "PASS", f"HEAD {head}: " + (f"{len(dirty.splitlines())} uncommitted edits in roplay/ "
                                                          f"configs/ scripts/ (they won't be in the package)" if dirty
                                                          else "no uncommitted edits in roplay/ configs/ scripts/"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tar = out / f"deploy_{head}.tar"
    git("archive", "-o", str(tar), "HEAD", "roplay", "configs", "scripts")
    with tarfile.open(tar) as t:
        files = [m for m in t.getmembers() if m.isfile()]
    say("INFO", f"package {tar}: {len(files)} files, {sum(m.size for m in files) / 1e6:.1f} MB "
                f"(git archive HEAD roplay configs scripts)")

    try:
        thor = git("rev-parse", "--short", a.thor_head).strip()
    except subprocess.CalledProcessError:
        say("FAIL", f"--thor-head {a.thor_head} is not a commit here")
        return 1
    if subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", thor, "HEAD"]).returncode != 0:
        say("WARN", f"the Thor's {thor} is not an ancestor of HEAD: `git pull --ff-only` there will refuse")
    n = len(git("rev-list", f"{thor}..HEAD").split())
    st = [ln.split("\t") for ln in git("diff", "--name-status", thor, "HEAD", "--", "roplay", "configs", "scripts").splitlines()]
    kinds = {k: sum(1 for s in st if s[0][0] == k) for k in "AMDR"}
    say("INFO", f"Thor {thor} -> {head}: {n} commits; files added {kinds['A']}, changed {kinds['M']}, "
                f"deleted {kinds['D']}, renamed {kinds['R']}")
    gone = [s[1] for s in st if s[0][0] in "DR"]
    if gone:
        say("INFO", "deleted / renamed away (remove by hand in a plain-copy fallback): " + ", ".join(gone[:20])
            + (" ..." if len(gone) > 20 else ""))
    stamp = git("diff", "--name-only", thor, "HEAD", "--", *STAMP_INPUTS).split()
    if stamp:
        say("WARN", "twin model stamp inputs changed (" + ", ".join(stamp) + "): rebuild on the Mac "
                    "(scripts/robot_day_twin_check.py all PASS) and copy data/twin/g2/mj4.0.1/ + the reach maps / carry "
                    "pose it names (runbook step 0.5); the Thor hard-errors on a stale model")
    else:
        say("PASS", "twin model stamp inputs unchanged since the Thor's deploy")
    deps = [ln[1:].strip() for ln in git("diff", thor, "HEAD", "--", "pyproject.toml").splitlines()
            if ln.startswith("+") and not ln.startswith("+++") and '"' in ln]
    if deps:
        say("INFO", "pyproject lines added since the Thor's deploy: " + " | ".join(deps))

    if not a.no_imports:
        for venv, mods in ENTRIES.items():
            allowed = lock_dists(ROOT / "configs" / "thor" / f"{venv}.lock.txt") | RECORDED.get(venv, set())
            r = subprocess.run([sys.executable, "-c", BLOCKER, ",".join(sorted(allowed)), ",".join(mods)], cwd=ROOT,
                               capture_output=True, text=True, timeout=600)
            try:
                res = json.loads(r.stdout.strip().splitlines()[-1])
            except (ValueError, IndexError):
                say("FAIL", f"{venv}: the import check crashed: {(r.stderr or r.stdout)[-300:]}")
                continue
            for m, why in res.items():
                if why is None:
                    say("PASS", f"{venv} lock imports {m}")
                elif why.startswith("ok"):
                    tried = why.split(": ", 1)[1].split(", ")
                    if any(t.startswith("toppra") for t in tried):
                        say("WARN", f"{venv} lock has no toppra: {m} times moves with its numpy fallback (same caps; "
                                    f"runbook: pip install toppra==0.6.3)")
                    say("INFO", f"{venv} lock imports {m} ({len(tried)} optional imports missing, caught inside: "
                                f"{', '.join(t.split(' ')[0] for t in tried[:6])}{' ...' if len(tried) > 6 else ''})")
                else:
                    # (both venvs see the system site packages: a miss needs a look on the Thor, not a stop)
                    say("WARN", f"{venv} lock: import {m} failed: {why}")
        for s in G2_SCRIPTS:
            r = subprocess.run([sys.executable, "-m", "py_compile", str(ROOT / "roplay" / "runtime" / "g2" / s)],
                               capture_output=True, text=True)
            say("PASS" if r.returncode == 0 else "FAIL", f"compiles: roplay/runtime/g2/{s}")
    print(f"== {fails} FAIL, {warns} WARN (nothing sent; the Thor not contacted)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
