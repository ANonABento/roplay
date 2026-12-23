"""Grip trials report: every try joined with its eyes check (scripts/grip_trials.py), per item.

Runs on the Thor (reads $ROPLAY_DATA/grip_trials/*/trials.jsonl and each try's pick_place log + trajectory) or on the
Mac against a copied tree (--data). Prints one line per real try and a per-item table:

    tries  rehearsal-refused  real  back-in-place (eyes)  stall_off median  finger reading on the command at the top

    $B scripts/grip_trials_report.py [--since 20261214_150721] [--json out.json]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
from pathlib import Path


def _gripper_trace(log_path: str):
    """The right gripper's reading (rad) at the lift's start and at the release's start, from the measured trajectory."""
    try:
        t = json.loads(Path(log_path[:-5] + ".traj.json").read_text())["real"]
        gi = t["names"].index("idx71_gripper_r_inner_joint1")
    except Exception:  # noqa: BLE001
        return {}
    T, Q = t["t"], [row[gi] for row in t["q"]]
    st = {(b.split(":")[1] if ":" in b else b): a for a, b in t["stages"] if b}

    def at(tt):
        k = min(range(len(T)), key=lambda i: abs(T[i] - tt))
        return round(Q[k], 3)

    out = {}
    if "lift" in st:
        out["at_lift"] = at(st["lift"] - 0.1)
    if "lower" in st:
        out["at_lower"] = at(st["lower"] + 0.05)
    return out


def load(data: Path, since: str = ""):
    tries, checks = [], {}
    for f in sorted(glob.glob(str(data / "grip_trials" / "*" / "trials.jsonl"))):
        run = Path(f).parent.name
        if run < since:
            continue
        for line in open(f):
            r = json.loads(line)
            r["run"] = run
            if "verify_of" in r:
                checks[(run, r["verify_of"])] = r
            else:
                tries.append(r)
    for r in tries:
        c = checks.get((r["run"], r["k"]))
        r["back"] = None if c is None else c.get("back")
        r["moved_m"] = None if c is None else c.get("moved_m")
        if r.get("log") and os.path.exists(r["log"]):
            r.update(_gripper_trace(r["log"]))
    return tries


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.environ.get("ROPLAY_DATA", "/data/roplay"))
    ap.add_argument("--since", default="", help="first run dir name to include (e.g. 20261214_150721)")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    tries = load(Path(args.data), args.since)
    for r in tries:
        if r.get("look") != "chosen":
            continue
        print(f"{r['run']} {r['k']:3d} {r['phrase'][:18]:18s} reh {str(r.get('rehearsal_ok'))[0]} real "
              f"{str(r.get('real_ok'))[0]} back {str(r.get('back'))[:5]:5s} moved {r.get('moved_m')} stall_off "
              f"{r.get('stall_off_m')} grip {r.get('grip')} lift {r.get('at_lift')} air "
              f"{(r.get('left_behind') or {}).get('points')} | {str(r.get('why'))[:60]}")
    print()
    print(f"{'item':18s} {'tries':>5s} {'refused':>7s} {'closed':>6s} {'back':>4s} {'checked':>7s} {'held(air+back)':>14s} {'stall_off med mm':>16s}")
    for ph in dict.fromkeys(r["phrase"] for r in tries):
        rs = [r for r in tries if r["phrase"] == ph and r.get("look") == "chosen"]
        real = [r for r in rs if r.get("real") and r.get("at_lift") is not None]  # the fingers closed on it
        chk = [r for r in real if r.get("back") is not None]
        air = [r for r in chk if isinstance(r.get("left_behind"), dict) and "points" in r["left_behind"]]
        held = sum(1 for r in air if r["back"] and not r["left_behind"]["left_behind"])
        so = [r["stall_off_m"] for r in real if r.get("stall_off_m") is not None]
        print(f"{ph[:18]:18s} {len(rs):5d} {sum(1 for r in rs if r.get('rehearsal_ok') is False):7d} {len(real):6d} "
              f"{sum(1 for r in chk if r['back']):4d} {len(chk):7d} {f'{held}/{len(air)}':>14s} "
              f"{(statistics.median(so) * 1e3 if so else float('nan')):16.1f}")
    if args.json:
        Path(args.json).write_text(json.dumps(tries, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
