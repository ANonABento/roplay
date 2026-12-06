"""Per look: profiled wall and a few pieces, today vs curobo4 (prof_{set}_{mode}.json).  prof_looks.py SET [piece...]"""
import json
import sys

s = sys.argv[1]
pcs = sys.argv[2:] or ["_reach_miss", "verify_in_scene", "rank_grips", "cuRobo asks", "plan_joint_path", "line_reach",
                       "reach_path", "joint_reach_clear", "ServiceLegs.reach", "path_clear", "_unseen"]
T = json.load(open(f"out/step4/prof_{s}_today.json"))
C = json.load(open(f"out/step4/prof_{s}_curobo4.json"))
tot = {}
print("look | wall t / c | " + " | ".join(f"{p} t / c" for p in pcs))
for n in T:
    if n not in C:
        continue
    t, c = T[n], C[n]
    cells = []
    for p in pcs:
        a, b = t["pieces"].get(p, 0.0), c["pieces"].get(p, 0.0)
        tot.setdefault(p, [0.0, 0.0])
        tot[p][0] += a
        tot[p][1] += b
        cells.append(f"{a:.2f} / {b:.2f}")
    print(f"{n} | {t['wall']:.2f} / {c['wall']:.2f} | " + " | ".join(cells))
print("total | " + " | ".join(f"{p} {a:.1f} / {b:.1f}" for p, (a, b) in tot.items()))
