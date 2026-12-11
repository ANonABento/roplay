"""Run 6, stage 4: a dimensioned sketch of the printed paddle adapter for one mount (roplay.rally.mount), drawn from
the same part boxes the twin checks, with the OmniPicker's finger geoms (the twin model's convex hulls, as boxes)
for scale. Two views in the gripper's tool frame (TCP = origin): side (x-z: the tilt) and front (y-z: the fingers).

    MUJOCO_GL=egl PYTHONPATH=. python scripts/analysis/mount_sketch.py --mount -45 -30 0.05 --out docs/research/ping_pong_tilt_1208/mount_sketch.png
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys

import numpy as np

sys.path.insert(0, ".")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mount", type=float, nargs=3, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--paddle-grip", default="handle", choices=["handle", "in_hand", "sleeve"])  # run 7
    a = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mujoco

    from roplay.rally import mount as mnt
    from roplay.rally.config import RallyConfig
    from roplay.sim.g2_model import load_model

    cfg = RallyConfig(paddle_mount_deg=(a.mount[0], a.mount[1]), paddle_mount_offset_m=a.mount[2], paddle_model="body",
                      paddle_grip=a.paddle_grip)
    R_tool, tcp = mnt.tool_in_blade(cfg)
    T = R_tool.T

    def box_pts(p):
        out = []
        for s in itertools.product((-0.5, 0.5), repeat=3):
            out.append(T @ (p.centre + p.R @ (np.array(s) * np.array(p.size)) - tcp))
        return np.array(out)

    # the gripper's finger / palm geoms (the twin model, fingers as the model has them), in the tool frame
    spec = load_model()
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    sid = m.site("right_tool_tcp").id
    Rs, ps = d.site_xmat[sid].reshape(3, 3), d.site_xpos[sid]
    fingers = []
    for g in range(m.ngeom):
        bn = m.body(m.geom_bodyid[g]).name
        if bn.startswith("gripper_r_") and m.geom_contype[g] and "camera" not in bn:
            c = Rs.T @ (d.geom_xpos[g] - ps)
            Rg = Rs.T @ d.geom_xmat[g].reshape(3, 3)
            hs = m.geom_aabb[g][3:]
            cen = m.geom_aabb[g][:3]
            pts = np.array([c + Rg @ (cen + np.array(s) * hs) for s in itertools.product((-1, 1), repeat=3)])
            fingers.append((bn, pts))

    fig, axs = plt.subplots(1, 2, figsize=(13, 7))
    colors = {"blade": "#b22", "neck": "#888", "grip": "#555", "handle": "#a75", "sleeve": "#2a6"}
    for ax, (i, j, lab) in zip(axs, ((0, 2, "side view (tool x-z): the tilt"), (1, 2, "front view (tool y-z): across the fingers"))):
        for bn, pts in fingers:
            P = pts[:, [i, j]]
            ax.fill([P[:, 0].min(), P[:, 0].max(), P[:, 0].max(), P[:, 0].min()],
                    [P[:, 1].min(), P[:, 1].min(), P[:, 1].max(), P[:, 1].max()], color="#9bd", alpha=0.25, lw=0)
        for p in mnt.parts(cfg):
            P = box_pts(p)[:, [i, j]] * 1000
            from scipy.spatial import ConvexHull

            h = ConvexHull(P)
            ax.fill(P[h.vertices, 0] / 1000, P[h.vertices, 1] / 1000, color=colors[p.name], alpha=0.55, label=f"{p.name} {p.mass * 1e3:.0f} g")
        ax.plot([0], [0], "k+", ms=14)
        ax.annotate("TCP", (0, 0), (8, -12), textcoords="offset points")
        ax.axhline(a.mount[2], color="k", lw=0.6, ls=":")
        ax.annotate(f"bend {a.mount[2] * 1000:.0f} mm past TCP", (0, a.mount[2]), (10, 4), textcoords="offset points", fontsize=8)
        ax.set_aspect("equal")
        ax.set_title(lab)
        ax.set_xlabel(["x (m)", "y (m): fingers close along y"][i])
        ax.set_ylabel("z (m): approach")
        ax.grid(alpha=0.3)
    axs[0].legend(loc="lower left", fontsize=8)
    s = mnt.summary(cfg)
    fig.suptitle(f"paddle grip '{a.paddle_grip}': tilt {a.mount[0]:g} deg (about the pads' normal y), twist {a.mount[1]:g} deg (about the handle), "
                 f"bend {a.mount[2] * 1e3:.0f} mm\npaddle + adapter {s['mass_kg'] * 1e3:.0f} g (adapter {s['adapter_kg'] * 1e3:.0f} g), "
                 f"face normal {s['face_vs_approach_deg']:.0f} deg from the approach axis; blade centre {np.round(np.array(s['blade_centre_tool_m']) * 1e3, 0)} mm "
                 f"(tool); fingers (blue) from the twin model", fontsize=10)
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)
    print(json.dumps(s))


if __name__ == "__main__":
    main()
