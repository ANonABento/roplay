"""pp6 (12-16): the calibrated grip holds (roplay.rally.grip_cal) against robot 1's hand-push observation (12-15: grip B
in the TPU sleeve at force 0.85 turns about the pinch axis when pushed side to side by hand, and stays turned).

Per hold x squeeze (force 0.85, 1.0, the crept sleeve's ~8 N) x friction (the hold's low / nominal / high mu): the pinch
axis' holding torque, and a quasi-static hand push about it at HAND_PUSH_NM (0.3-0.5 N*m, estimated): peak and residual
turn. Also the paddle's own gravity torque about the pinch axis at its worst (handle level, face vertical) -- the floor
any hold must clear before a swing. Writes JSON + prints a markdown table.

    PYTHONPATH=. python scripts/analysis/grip_cal.py --out results/pp6_grip/grip_cal.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from roplay.rally import grip_cal as gc
from roplay.rally import mount as mnt
from roplay.rally.config import load_rally


def paddle_cfg(tilt=0.0, twist=90.0, out=None, grip="in_hand"):
    cfg = load_rally().model_copy()
    cfg.paddle_mount_deg = (tilt, twist)
    cfg.paddle_grip = grip
    cfg.paddle_handle_box_m = mnt.MEASURED_HANDLE_M
    if out is not None:
        cfg.paddle_out_m = out
    return cfg


def inertia_y(cfg) -> float:
    R_tool, tcp = mnt.tool_in_blade(cfg)
    M, com_b, I_b = mnt.inertia_about(cfg, tcp)
    T = R_tool.T
    return float((T @ I_b @ T.T)[1, 1]), M, float(np.linalg.norm(T @ (com_b - tcp)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/pp6_grip/grip_cal.json")
    a = ap.parse_args()
    cfg = paddle_cfg()
    I, M, r_com = inertia_y(cfg)
    g_tau = M * 9.81 * r_com  # gravity about the pinch axis at its worst (the lever horizontal, in the pinch plane)
    rows = []
    squeezes = {"force 0.85": gc.squeeze_n(0.85), "force 1.0": gc.squeeze_n(1.0), "crept (~8 N)": gc.SQUEEZE_CREPT_N}
    for hold, h in gc.HOLDS.items():
        for sq_name, N in squeezes.items():
            for mu_name, mu in (("low", h["mu_range"][0]), ("nom", h["mu"]), ("high", h["mu_range"][1])):
                y = gc.axes(hold, N, mu)[0]
                pushes = [gc.push_test(y, I, t) for t in (0.2, *gc.HAND_PUSH_NM)]
                rows.append({"hold": hold, "squeeze": sq_name, "N": round(N, 1), "mu": mu, "mu_case": mu_name,
                             "kind": y["kind"], "cap_Nm": round(y["cap"], 3),
                             "holds_gravity": y["cap"] > g_tau or y["kind"] == "stop",
                             "pushes": pushes})
    out = {"paddle": {"mass_kg": round(M, 4), "com_from_tcp_m": round(r_com, 4), "I_y_tcp_kgm2": round(I, 6),
                      "gravity_worst_Nm": round(g_tau, 3)},
           "hand_push_Nm": gc.HAND_PUSH_NM, "rows": rows,
           "holds": {k: {kk: v for kk, v in h.items() if kk != "r"} | {"r_patch_mm": round(h["r"] * 1000, 2)}
                     for k, h in gc.HOLDS.items()}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"paddle {M * 1000:.0f} g, com {r_com * 100:.1f} cm from the TCP, gravity about the pinch axis up to {g_tau:.3f} N*m")
    print("| hold | squeeze | mu | pinch-axis hold N*m | 0.3 N*m push: peak / left turned (deg) | 0.5 N*m push |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        if r["mu_case"] != "nom" and r["squeeze"] != "force 0.85":
            continue
        p3, p5 = r["pushes"][1], r["pushes"][2]
        kind = "" if r["kind"] == "friction" else f" + stop"
        print(f"| {r['hold']} | {r['squeeze']} | {r['mu']} | {r['cap_Nm']:.3f}{kind} | {p3['peak_deg']} / {p3['residual_deg']} "
              f"| {p5['peak_deg']} / {p5['residual_deg']} |")


if __name__ == "__main__":
    main()
