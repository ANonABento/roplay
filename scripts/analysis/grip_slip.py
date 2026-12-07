"""Run 6, stage 4: will the paddle (+ adapter) turn in the OmniPicker's grip? From the twin's grip loads
(rally_eval --grip-load: roplay.rally.grip_load) against the grip's holding torque, per tool axis.

Holding (friction only, two flat pads on the 30 mm x 24 mm handle / grip block; numbers from
docs/research/landscape/grip_realism.md: squeeze 25 N (the twin's fit) .. 30 N (the vendor's max), pad mu 0.425,
torsional mu_t 3 mm (the twin's fitted pad torsion; a few mm for a real pad patch)):
    y (pads' normal, pivot between the pads)   2 * mu_t * N                       -> 0.15 .. 0.18 N*m
    x (tipping in the fingers' plane)          ~ N * L_pad / 3 before a pad edge unloads (L_pad ~25 mm) -> ~0.2 N*m
    z (twist about the approach axis)          2 * mu * N * 15 mm + the flat faces' wedge -> >= 0.32 N*m
A hit is an impulse: during the ~1 ms contact friction is negligible, the paddle leaves with dw = L / I about the
axis and friction stops it after theta = L^2 / (2 I tau_f) (slip per hit). Inertial loads (swing + gravity) are
compared with tau_f directly (> 1: it creeps every swing).

    python scripts/analysis/grip_slip.py out/ping_pong/tilt_1208/matrix > docs/research/ping_pong_tilt_1208/grip.md
"""

import glob
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")

N_GRIP = (25.0, 30.0)
MU, MU_T, L_PAD = 0.425, 0.003, 0.025


def capacity(n):
    return {"y": 2 * MU_T * n, "x": n * L_PAD / 3, "z": 2 * MU * n * 0.015}


def main():
    from roplay.rally import mount as mnt
    from roplay.rally.config import RallyConfig

    rows = []
    for p in sorted(glob.glob(str(Path(sys.argv[1]) / "*.json"))):
        d = json.loads(Path(p).read_text())
        s = d["summary"]
        gl = s.get("grip_load")
        if not gl or not gl.get("hits"):
            continue
        a = d["args"]
        t, w, o = a.get("mount") or (0.0, 0.0, 0.0)
        cfg = RallyConfig(paddle_mount_deg=(t, w), paddle_mount_offset_m=o, paddle_model="body")
        I = np.array(mnt.summary(cfg)["inertia_tcp_tool_kgm2"])
        cs = gl["contact_s_assumed"]
        Lmax = np.array(gl["hit_ang_impulse_max_tool_Nms"])
        Lmed = np.array(gl["hit_peak_torque_med_tool_Nm"]) * cs / (math.pi / 2)
        cap = capacity(N_GRIP[0])
        th = lambda L, k, ax: math.degrees(L[k] ** 2 / (2 * I[k][k] * cap[ax]))  # noqa: E731
        rows.append((Path(p).stem, t, w, o, gl["payload_kg"], I[1][1], gl["inertial_tau_max_tool_Nm"], gl["inertial_tau_p99_tool_Nm"],
                     gl["hit_peak_torque_med_tool_Nm"], gl["hit_peak_torque_max_tool_Nm"], th(Lmed, 1, "y"), th(Lmax, 1, "y"),
                     th(Lmax, 0, "x"), gl["hits"]))
    c25, c30 = capacity(N_GRIP[0]), capacity(N_GRIP[1])
    print(f"Holding torque, friction only (25 N / 30 N squeeze): y {c25['y']:.2f} / {c30['y']:.2f}, x ~{c25['x']:.2f} / {c30['x']:.2f}, "
          f"z >= {c25['z']:.2f} / {c30['z']:.2f} N*m\n")
    print("| run | tilt / twist / offset | payload (g) | I_yy about TCP (kg m^2) | inertial tau max x / y / z (N*m) | p99 x / y / z | "
          "hit peak tau (1 ms) median x / y / z | hit peak max x / y / z | slip per hit about y: median / max hit (deg) | "
          "about x, max hit (deg) | hits |")
    print("|" + "---|" * 11)
    for r in rows:
        name, t, w, o, M, Iyy, im, ip, hm, hx, sm, sx, sxx, n = r
        fmt = lambda v: " / ".join(f"{x:.2f}" for x in v)  # noqa: E731
        print(f"| {name} | {t:g} / {w:g} / {o:g} | {M * 1e3:.0f} | {Iyy:.4f} | {fmt(im)} | {fmt(ip)} | {fmt(hm)} | {fmt(hx)} | "
              f"{sm:.2f} / {sx:.2f} | {sxx:.2f} | {n} |")


if __name__ == "__main__":
    main()
