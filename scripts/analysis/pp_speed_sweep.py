"""pp-speed (12-18): the twin's returns stage (scripts/play_rally_robot.py returns --twin, the robot's own code path)
over a grid of cells -- joint cap x one relaxed check at a time -- with the real-noise eye (ROPLAY_TWIN_REAL_NOISE=2)
and the in-play ball detector (ROPLAY_BALL_DETECT2=1,multi,still_span,bounce_slack). Twin only; nothing moves.

    PYTHONPATH=. .venv/bin/python scripts/analysis/pp_speed_sweep.py --root OUT --cells base_c2.0 ... --seeds 2 7 11 \
        --points 30 --workers 2

A cell name is  <label>_c<cap>[_a<acc>]  with <label> one of CELLS' keys (its ROPLAY_PP_RELAX what-if; "base" = the
checks as they are). Each (cell, seed) is one process: OUT/<cell>/s<seed>/ping_pong/<time>_returns/{summary.json,
points/}. Done jobs (a summary.json there) are skipped. Plans are charged in simulated time (--twin-charge-latency,
deterministic) on one process (--plan-procs 0): the Mac is shared.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = os.environ.get("PY", str(Path.home() / "roplay" / ".venv" / "bin" / "python"))

# label -> ROPLAY_PP_RELAX (twin what-ifs, roplay.rally.fast_mode.RELAX_KEYS); cap_whatif is added for caps above 2.0
CELLS = {
    "base": "",
    "link2": "link=2.0",          # the link-point limit 1.5 -> 2.0 m/s (pending user decision)
    "link3": "link=3.0",
    "linkoff": "link=none",       # the link-point limit off (joint cap only)
    "watch": "watch_lag=0.08",    # in-swing table watch: the arm may trail its plan window by 8 cm (was 3)
    "watchoff": "watch_lag=inf,watch_m=off",  # in-swing table / net watch off (the plan gate still clears every pose)
    "ballspd": "ball_speed=12",   # the fast-ball rule 6.5 -> 12 m/s
    "margin": "fast_margin=0.03", # the plan gate's swing room 5 -> 3 cm over the 12 cm table rule
    "minlead": "min_lead=0.08",   # shortest stroke 0.12 -> 0.08 s
    "pfrac": "plan_frac=1.0",     # plans use the whole cap (was 0.93)
    "corr": "correct_min=0.03",   # re-aims until 30 ms before contact (was 60)
    "cmdt": "cmdtime=1",          # re-plans / re-aims branch at the command's path time (a fix, rally_play.UPDATE_AT_CMD)
    "all": "link=none,watch_lag=0.08,ball_speed=12,fast_margin=0.03",
    "fast": "watch_near=0.06",           # fast mode's thresholds (with _a22: its plan acceleration)
    "fastc": "watch_near=0.06,cmdtime=1",
    "fastb": "watch_near=0.06,ball_speed=10",  # + the fast-ball rule at 10 m/s (a profile number: the user's call)
}


def parse(cell: str):
    m = re.fullmatch(r"(?P<label>[a-z0-9]+)_c(?P<cap>[0-9.]+)(?:_a(?P<acc>[0-9.]+))?", cell)
    if not m or (m["label"] not in CELLS and not m["label"].startswith("x")):
        raise SystemExit(f"bad cell {cell!r} (labels: {', '.join(CELLS)})")
    return m["label"], float(m["cap"]), float(m["acc"]) if m["acc"] else None


def run(root: Path, cell: str, seed: int, points: int, extra_env: dict) -> str:
    label, cap, acc = parse(cell)
    d = root / cell / f"s{seed}"
    if list(d.glob("ping_pong/*_returns/summary.json")):
        return f"skip {cell} s{seed}"
    d.mkdir(parents=True, exist_ok=True)
    relax = [r for r in (CELLS.get(label) or os.environ.get(f"PP_X_{label}", ""),) if r]
    if cap > 2.0 + 1e-9:
        relax.append("cap_whatif=1")
    if acc is not None and acc > 22.0 + 1e-9:
        relax.append(f"acc={acc:g}")
    env = {**os.environ, "ROPLAY_DATA": str(d), "ROPLAY_TWIN_REAL_NOISE": "2",
           "ROPLAY_BALL_DETECT2": "1,multi,still_span,bounce_slack", "PYTHONPATH": str(ROOT), "PYTHONUNBUFFERED": "1",
           "MUJOCO_GL": os.environ.get("MUJOCO_GL", ""), **extra_env}
    if relax:
        env["ROPLAY_PP_RELAX"] = ",".join(relax)
    else:
        env.pop("ROPLAY_PP_RELAX", None)
    args = [PY, str(ROOT / "scripts" / "play_rally_robot.py"), "returns", "--twin", "--cap", f"{cap:g}",
            "--points", str(points), "--seed", str(seed), "--plan-procs", "0", "--twin-charge-latency"]
    if acc is not None and acc <= 22.0 + 1e-9:
        args += ["--acc", f"{acc:g}"]
    t0 = time.time()
    with open(d / "run.log", "w") as f:
        p = subprocess.run(args, env=env, stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT))
    return f"{time.strftime('%H:%M:%S')} {cell} s{seed}: exit {p.returncode} in {time.time() - t0:.0f} s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--cells", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[2, 7, 11, 13])
    ap.add_argument("--points", type=int, default=30)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--env", nargs="*", default=[], help="KEY=VALUE for every job")
    a = ap.parse_args()
    extra = dict(kv.split("=", 1) for kv in a.env)
    jobs = [(c, s) for s in a.seeds for c in a.cells]  # seed-major: every cell gets its first seeds early
    with ThreadPoolExecutor(a.workers) as ex:
        for msg in ex.map(lambda j: run(Path(a.root), j[0], j[1], a.points, extra), jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    sys.exit(main())
