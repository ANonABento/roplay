"""Run 8: the grip A / B / sleeve / tube table from rally_run8_matrix.sh's cells (markdown on stdout).

    PYTHONPATH=. python scripts/analysis/grip8_table.py OUT/matrix > results/ping_pong_run8_1208/grip8.md
"""

import glob
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

J7_LIM = 1.5359 - 0.05  # rad, the URDF limit less the profile's limit margin (approximate; the gate uses the profile's)


def cell(p):
    d = json.loads(Path(p).read_text())
    s = d["summary"]
    gl = s.get("grip_load") or {}
    slips = [x for x in gl.get("slip_per_seed", []) if x]
    ad = s.get("arm_dyn") or {}
    nat = s.get("natural") or {}
    lost = [x["lost"] for x in slips if x.get("lost")]
    fe = [x.get("face_err_at_hit_deg", {}) for x in slips]
    return {"rr": s["return_rate"], "per_seed": s["per_seed"], "faults": len(s["faults"]), "n": s["balls"],
            "lost": len(lost), "seeds": len(slips), "lost_hits_min": min((x["hits"] for x in lost), default=None),
            "lost_t_min": min((x["t"] for x in lost), default=None),
            "turn_final_max": max((x["total_turn_deg"] for x in slips), default=None),
            "face_err_med": (sorted(v["med"] for v in fe if v.get("med") is not None) or [None])[len(fe) // 2] if fe else None,
            "face_err_p90": max((v["p90"] for v in fe if v.get("p90") is not None), default=None),
            "axes_max": {k: max(x["axes"][k]["max_deg"] for x in slips) for k in (slips[0]["axes"] if slips else {})},
            "ready_U": nat.get("ready_U"), "contact_U": (nat.get("median") or {}).get("contact_U"),
            "j7": (ad.get("qmin", [None] * 7)[6], ad.get("qmax", [None] * 7)[6]),
            "j5": (ad.get("qmin", [None] * 7)[4], ad.get("qmax", [None] * 7)[4]),
            "reach_margin": ad.get("reach_margin_m"), "tau_frac": ad.get("tau_motor_frac_urdf"),
            "vmax": ad.get("vmax"), "hit_peak_med": gl.get("hit_peak_torque_med_tool_Nm"),
            "inertial_p99": gl.get("inertial_tau_p99_tool_Nm"), "wall_s": s.get("wall_s")}


def main():
    root = Path(sys.argv[1])
    cells = {}
    for p in sorted(x for x in glob.glob(str(root / "*.json")) if not x.endswith("grip8_cells.json")):
        name = Path(p).stem
        try:
            cells[name] = cell(p)
        except Exception as e:  # noqa: BLE001
            print(f"<!-- {name}: {e} -->")
    groups = defaultdict(dict)
    for name, c in cells.items():
        cfg, shots, cap = name.rsplit("_", 2)
        groups[cfg][(shots, cap)] = c
    caps = ["c1.0", "c1.5", "c2.0"]
    print("| config | " + " | ".join(f"{s} {c[1:]}" for c in caps for s in ("gentle", "dm")) + " | mean | lost (seed-runs) | "
          "fewest hits before lost | face error at hits, med / p90 (deg) | ready U | contact U | joint 7 range (rad) | joint 5 range (rad) | faults |")
    print("|" + "---|" * 15)
    for cfg in sorted(groups):
        g = groups[cfg]
        rr = [g.get((s, c), {}).get("rr") for c in caps for s in ("gentle", "dm")]
        vals = [x for x in rr if x is not None]
        mean = sum(vals) / len(vals) * 100 if vals else float("nan")
        lost = sum(x["lost"] for x in g.values())
        seeds = sum(x["seeds"] for x in g.values())
        lh = [x["lost_hits_min"] for x in g.values() if x["lost_hits_min"] is not None]
        fem = [x["face_err_med"] for x in g.values() if x["face_err_med"] is not None]
        fep = [x["face_err_p90"] for x in g.values() if x["face_err_p90"] is not None]
        rU = sorted({round(x["ready_U"], 2) for x in g.values() if x["ready_U"] is not None})
        cU = [x["contact_U"] for x in g.values() if x["contact_U"] is not None]
        j7 = [x["j7"] for x in g.values() if x["j7"][0] is not None]
        j5 = [x["j5"] for x in g.values() if x["j5"][0] is not None]
        f = sum(x["faults"] for x in g.values())
        fmt = lambda v: "-" if v is None else f"{v * 100:.1f}"  # noqa: E731
        print(f"| {cfg} | " + " | ".join(fmt(x) for x in rr) + f" | {mean:.1f} | {lost} / {seeds} | "
              f"{min(lh) if lh else '-'} | {(f'{min(fem):.1f}-{max(fem):.1f} / {max(fep):.1f}') if fem else '-'} | "
              f"{'-'.join(f'{u:.2f}' for u in (rU[:1] + rU[-1:])) if rU else '-'} | "
              f"{(f'{min(cU):.2f}-{max(cU):.2f}') if cU else '-'} | "
              f"{(f'{min(a for a, _ in j7):.2f} .. {max(b for _, b in j7):.2f}') if j7 else '-'} | "
              f"{(f'{min(a for a, _ in j5):.2f} .. {max(b for _, b in j5):.2f}') if j5 else '-'} | {f} |")
    print()
    print("Per cell (slip axes' max turn, deg; final total turn; reach margin m; motor torque / URDF max; wall s):")
    print()
    for name, c in cells.items():
        lt = "" if c["lost_t_min"] is None else " (first at t %s s)" % c["lost_t_min"]
        print(f"- `{name}`: {c['rr'] * 100:.1f} % (seeds {c['per_seed']}), lost {c['lost']}/{c['seeds']}"
              f"{lt}, "
              f"axes max {c['axes_max']}, final turn max {c['turn_final_max']}, reach margin {c['reach_margin']}, "
              f"tau/URDF max {max(c['tau_frac']) if c['tau_frac'] else None}, wall {c['wall_s']} s")
    json.dump(cells, open(root / "grip8_cells.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
