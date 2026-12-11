"""Per-stage breakdown from prof_split.py's json (out/step4/prof_{set}_{mode}.json): summed over the looks.
Stages are inclusive cProfile times of disjoint top-level pieces of a look (the rest = 'other').
    prof_table.py MODE [MODE...]"""
import json
import sys
from pathlib import Path

STAGES = [  # (label, pieces summed; disjoint at the top level of a look)
    ("set-up (twin, unseen space)", ["SimRobot.__init__", "_keepout"]),
    ("grip choice: finger fit", ["fit_fingers"]),
    ("grip choice: IK verify (verify_in_scene)", ["verify_in_scene"]),
    ("grip choice: reach dry run (_reach_miss)", ["_reach_miss"]),
    ("grip choice: contact lines (_lines)", ["_lines"]),
    ("grip choice: cuRobo ranking", ["rank_grips"]),
    ("RRT (plan_joint_path), all callers", ["plan_joint_path"]),
    ("Cartesian lines (rehearse_poses), all", ["rehearse_poses"]),
    ("carry (_transport)", ["_transport"]),
    ("physics (mj_step)", ["mj_step"]),
    ("gate (on_step + leg ends)", ["gate.on_step", "SplitRun._end_leg"]),
    ("cuRobo asks (client, incl. wait)", ["cuRobo asks"]),
]
NOTE = {"plan_joint_path": "partly inside grip choice", "rehearse_poses": "partly inside grip choice and the carry"}


def main():
    modes = sys.argv[1:] or ["today", "curobo4"]
    for s in ("golden", "live", "rand"):
        R = {}
        for m in modes:
            f = Path(f"out/step4/prof_{s}_{m}.json")
            if f.exists():
                R[m] = json.loads(f.read_text())
        if not R:
            continue
        print(f"\n### {s}\n")
        print("| stage | " + " | ".join(f"{m} s (%)" for m in R) + " |")
        print("|---|" + "---|" * len(R))
        walls = {m: sum(r["wall"] for r in rows.values()) for m, rows in R.items()}
        print("| wall (profiled) | " + " | ".join(f"{walls[m]:.1f}" for m in R) + " |")
        for label, pcs in STAGES:
            vals = {m: sum(sum(r["pieces"].get(p, 0.0) for p in pcs) for r in rows.values()) for m, rows in R.items()}
            if not any(vals.values()):
                continue
            print(f"| {label} | " + " | ".join(f"{vals[m]:.1f} ({100 * vals[m] / walls[m]:.0f})" for m in R) + " |")
        for m, rows in R.items():
            gp = sum(r["pieces"].get("GrabPlanner.plan", 0.0) for r in rows.values())
            pw = sum(r["pieces"].get("plan_with", 0.0) for r in rows.values())
            ik = sum(r["pieces"].get("ArmIK.solve", 0.0) for r in rows.values())
            print(f"- {m}: GrabPlanner.plan (all grip choice, picks + drops) {gp:.1f} s; plan_with {pw:.1f}; "
                  f"ArmIK.solve (all) {ik:.1f}")


main()
