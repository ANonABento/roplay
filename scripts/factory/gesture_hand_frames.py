"""The person's hand frame against the robot's along a retargeted gesture: is the palm where the person's was?

For a gesture job (its evidence track and its teacher's retargeted joints), per arm the gesture moves, over the
frames where the arm is wholly in the gesture, in the chest's own axes (forward, left, up):

    hand direction   the person's wrist -> knuckles against the robot's wrist -> TCP (deg)
    palm             the person's palm normal against the robot axis that plays it (the embodiment's hand frame,
                     roplay.factory.gesture.retarget.hand_frame: either face of a two-faced gripper), and against
                     the gripper's other two axes, so a fixed offset (a wrong axis) shows as one axis fitting better
    offset           the mean rotation from the person's hand frame to the robot's and its spread: a large mean with
                     a small spread is a missing fixed rotation; a large spread is tracking
    wrist bend       the angle between forearm and hand, person and robot (a straight hand is along the forearm)

and a picture (<out>/<job>_hand.png): at a few moments, the robot rendered from the front with its hand's axes
drawn (red: hand axis, green: the palm axis), beside the person's forearm, hand and palm normal seen the same way.

    .venv/bin/python scripts/factory/gesture_hand_frames.py wave [--root ~/roplay_data/gestures/jobs] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

DATA = Path.home() / "roplay_data" / "gestures"
FULL_WEIGHT = 0.95  # (roplay.factory.gesture.timing.FULL_WEIGHT: the arm wholly in the gesture)
MOMENTS = 4  # pictures per arm
VIEW_W, VIEW_H = 360, 360
ARROW_M, ARROW_W = 0.15, 0.012  # drawn axis length and width in the render (m)
TCP_ARROW_AT = 0.24  # m out along the gripper's axis from the wrist: the arrows start at about the tool centre
HAND_DRAW, PALM_DRAW = 0.1, 0.25  # m of the person's hand drawn; palm arrows as a share of the arm's length
HAND_CAM = {"azimuth": 180.0, "elevation": -5.0, "distance": 1.1}  # from the front, a little above, at the hand


def _unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _ang(a, b):
    return np.degrees(np.arccos(np.clip(np.sum(_unit(a) * _unit(b), -1), -1.0, 1.0)))


def measure(job_dir: Path):
    from scipy.spatial.transform import Rotation

    from roplay.factory.gesture import worlds as W
    from roplay.factory.gesture.body import body_motion, hold_ends
    from roplay.factory.gesture.retarget import RobotBody, hand_frame
    from roplay.factory.gesture.track import load_track

    st = job_dir / "stages"
    ev_dir, te_dir = next(st.glob("*_evidence")), next(st.glob("*_teacher"))
    tr = load_track(ev_dir / "track.npz")
    ev = json.loads((ev_dir / "evidence.json").read_text())
    rt = json.loads((te_dir / "retarget.json").read_text())
    mo = body_motion(tr, None if ev.get("rest_s") is None else int(round(ev["rest_s"] * tr.fps)))
    held, env = hold_ends(mo, float(rt["hold_s"]))
    z = np.load(te_dir / "retarget.npz")
    Q, names = z["Q"], [str(x) for x in z["names"]]
    if len(Q) != len(held):
        raise SystemExit(f"{job_dir.name}: the retarget has {len(Q)} frames, the held motion {len(held)}")
    r = W.build("open", W.REFERENCE)
    qpos = np.array(r.d.qpos)
    for n, v in W.neutral_pose().items():
        qpos[r.m.jnt_qposadr[r.m.joint(n).id]] = v
    body = RobotBody(r.profile, r.m, qpos)
    A = body.anat_to_chest()
    hf = hand_frame(r.profile)
    out, series = {}, {}
    for part in rt["parts"]:
        if not part.endswith("_arm"):
            continue
        s = part[0]
        arm, h = body.arms[s], held.arms[s]
        if h.hand_dir is None:
            out[part] = "the source has no hand points"
            continue
        axes_local = {"hand": arm.hand_axis, "closing": arm.side_axis, "across": np.cross(arm.hand_axis, arm.side_axis)}
        rob = {k: [] for k in axes_local}
        fore_r, chain = [], []
        tcp = body.m.site(f"{r.profile.arms[arm.name].end_effector}_tcp").id
        sh_anat = A.T @ arm.shoulder_in_chest
        for t in range(len(Q)):
            body.set(dict(zip(names, Q[t])))
            Rc, pc = body.d.xmat[body.chest].reshape(3, 3), body.d.xpos[body.chest]
            Rw = body.d.xmat[arm.wrist].reshape(3, 3)
            for k, v in axes_local.items():
                rob[k].append(A.T @ (Rc.T @ (Rw @ v)))
            fore_r.append(A.T @ (Rc.T @ (body.d.xpos[arm.wrist] - body.d.xpos[arm.elbow])))
            # shoulder, elbow, wrist, tool centre: from the shoulder, chest axes, over the arm's length
            chain.append([(A.T @ (Rc.T @ (x - pc)) - sh_anat) / arm.length_m for x in
                          (body.d.xpos[arm.shoulder], body.d.xpos[arm.elbow], body.d.xpos[arm.wrist], body.d.site_xpos[tcp])])
        rob = {k: np.array(v) for k, v in rob.items()}
        rob["chain"] = np.array(chain)
        w = (h.weight * env) >= FULL_WEIGHT
        palm_axis = hf.palm_axis if hf is not None else "closing"
        e_dir = _ang(rob["hand"], h.hand_dir)[w]
        either = lambda a: np.minimum(_ang(a, h.palm), _ang(-a, h.palm))[w]  # noqa: E731
        row = {"frames": int(w.sum()),
               "hand_direction_deg": {"median": round(float(np.median(e_dir)), 1), "p90": round(float(np.percentile(e_dir, 90)), 1),
                                      "max": round(float(e_dir.max()), 1)},
               "palm_vs_robot_axes_deg": {k: {"median": round(float(np.median(either(rob[k]))), 1),
                                              "p90": round(float(np.percentile(either(rob[k]), 90)), 1)}
                                          for k in ("closing", "across")},
               "palm_axis": palm_axis}
        sgn = np.sign(np.sum(rob[palm_axis] * h.palm, 1))[:, None]
        def frame(x, nrm):
            x = _unit(x)
            nrm = _unit(nrm - np.sum(nrm * x, 1, keepdims=True) * x)
            return np.stack([x, np.cross(nrm, x), nrm], -1)
        rel = Rotation.from_matrix(np.einsum("tji,tjk->tik", frame(h.hand_dir, h.palm)[w], frame(rob["hand"], rob[palm_axis] * sgn)[w]))
        mean = rel.mean()
        row["offset_person_to_robot"] = {"mean_deg": round(float(np.degrees(mean.magnitude())), 1),
                                         "about_axis_in_hand_frame": np.round(mean.as_rotvec() / max(mean.magnitude(), 1e-9), 2).tolist(),
                                         "spread_median_deg": round(float(np.degrees(np.median((rel * mean.inv()).magnitude()))), 1)}
        fp = _unit(h.wrist - h.elbow)
        row["wrist_bend_deg"] = {"person_median": round(float(np.median(_ang(fp, h.hand_dir)[w])), 1),
                                 "robot_median": round(float(np.median(_ang(np.array(fore_r), rob["hand"])[w])), 1)}
        out[part] = row
        series[part] = {"w": w, "rob": rob, "h": h, "palm_axis": palm_axis}
    return out, series, (r, body, names, Q, held)


def picture(job: str, series, ctx, out_dir: Path):
    """The robot from the front at a few moments, its hand axes drawn, beside the person's hand seen the same way."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mujoco

    from roplay.sim import gl

    r, body, names, Q, held = ctx
    adr = [int(r.m.jnt_qposadr[r.m.joint(j).id]) for j in names]
    ren = gl.renderer(r.m, VIEW_H, VIEW_W)
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = HAND_CAM["azimuth"], HAND_CAM["elevation"], HAND_CAM["distance"]
    made = []
    for part, s in series.items():
        idx = np.flatnonzero(s["w"])
        picks = idx[np.linspace(0, len(idx) - 1, MOMENTS).astype(int)] if len(idx) else []
        arm = body.arms[part[0]]
        rob, h = s["rob"], s["h"]
        fig, axes = plt.subplots(3, len(picks), figsize=(3.2 * len(picks), 9.6), dpi=100)
        for col, t in enumerate(picks):
            r.d.qpos[adr] = Q[t]
            mujoco.mj_kinematics(r.m, r.d)
            Rw = r.d.xmat[arm.wrist].reshape(3, 3)
            cam.lookat[:] = r.d.xpos[arm.wrist] + Rw @ arm.hand_axis * 0.1
            mujoco.mj_camlight(r.m, r.d)
            ren.update_scene(r.d, cam)
            scn = ren.scene
            p0 = r.d.xpos[arm.wrist] + Rw @ arm.hand_axis * TCP_ARROW_AT
            palm_local = {"closing": arm.side_axis, "across": np.cross(arm.hand_axis, arm.side_axis)}[s["palm_axis"]]
            for vec, rgba in ((Rw @ arm.hand_axis, (1, 0, 0, 1)), (Rw @ palm_local, (0, 0.8, 0, 1))):
                if scn.ngeom >= scn.maxgeom:
                    break
                g = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9), np.array(rgba, np.float32))
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, ARROW_W, p0, p0 + vec * ARROW_M)
                scn.ngeom += 1
            axes[0, col].imshow(ren.render())
            axes[0, col].set_title(f"robot from the front, clip {t / held.fps:.2f} s", fontsize=8)
            # the two arms in the chest's axes from the shoulder, over each one's arm length: the person black (hand
            # 0.1 long; green: out of the palm), the robot blue (to its tool centre; green: its palm axis, the face
            # nearer the person's). Front view (the viewer's left = the person's right) and top view (forward up)
            pts_h = np.array([np.zeros(3), h.elbow[t], h.wrist[t], h.wrist[t] + h.hand_dir[t] * HAND_DRAW]) / h.length_m
            pts_r = rob["chain"][t]
            pr = rob[s["palm_axis"]][t] * (1.0 if float(np.dot(rob[s["palm_axis"]][t], h.palm[t])) >= 0 else -1.0)
            for row, (i, j, what) in enumerate(((1, 2, "front"), (1, 0, "top"))):
                ax = axes[row + 1, col]
                ax.plot(pts_h[:, i], pts_h[:, j], "-o", color="0.15", ms=3, label="person")
                ax.plot(pts_r[:, i], pts_r[:, j], "-o", color="tab:blue", ms=3, label="robot")
                for base, v in ((pts_h[3], h.palm[t]), (pts_r[3], pr)):
                    ax.arrow(base[i], base[j], v[i] * PALM_DRAW, v[j] * PALM_DRAW, color="g", width=0.006)
                ax.set_aspect("equal")
                ax.invert_xaxis()  # (+y, the person's left, on the picture's right as seen from the front)
                ax.set_title(f"{what} view: palm fwd person {h.palm[t][0]:+.2f}, robot {pr[0]:+.2f}", fontsize=8)
                ax.tick_params(labelsize=6)
        for ax in axes[0]:
            ax.axis("off")
        axes[1, 0].legend(fontsize=7)
        fig.suptitle(f"{job} {part}: red hand axis, green palm axis ({s['palm_axis']}); person (black) and robot (blue) "
                     f"arms in the chest's axes", fontsize=9)
        fig.tight_layout()
        p = out_dir / f"{job}_{part}_hand.png"
        fig.savefig(p)
        plt.close(fig)
        made.append(p)
    return made


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job")
    ap.add_argument("--root", default=str(DATA / "jobs"))
    ap.add_argument("--out", default=str(DATA / "renders_modular" / "hand_frames"))
    ap.add_argument("--tag", default="", help="a suffix for the output names (before / after)")
    a = ap.parse_args(argv)
    out_dir = Path(a.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, series, ctx = measure(Path(a.root).expanduser() / a.job)
    name = a.job + (f"_{a.tag}" if a.tag else "")
    (out_dir / f"{name}.json").write_text(json.dumps(rows, indent=1))
    print(json.dumps(rows, indent=1))
    for p in picture(name, series, ctx, out_dir):
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
