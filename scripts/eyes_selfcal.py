"""Head camera check with the robot's own arms as the ruler (roplay/perception/eyes/selfcal.py).

    .venv/bin/python scripts/eyes_selfcal.py out/eyes/*/2026*_look data/robot/a1/live*
    .venv/bin/python scripts/eyes_selfcal.py LOOKS --calib configs/robots/agibot_g2_omnipicker_head_calib.json
    .venv/bin/python scripts/eyes_selfcal.py LOOKS --fit 6 --save out/head_calib.json --holdout OTHER_LOOKS
    .venv/bin/python scripts/eyes_selfcal.py --poses [--json poses.json]   # the arm poses to take looks at

Per look: how far the depth points on the arms sit from the arm model at the logged joints (misfit
rms) and the shift that would remove it (overall, left arm, right arm), for the depth image read as
the raw depth sensor ("sensor": own intrinsics + 24 mm mount, the chain before 12-04) and as
registered to colour ("reg": the profile's reading since 12-04, registered_to_color: true); the depth<->colour pixel offset (raw: same pixel in
both images; chain: through the profile's mounts); the colour image vs the arm model's outline.
Then one correction fitted over all looks (residual after the reading), held-out looks before/after,
and what it means at a table spot (default: the cube's, 0.64 / -0.13 / 0.81).

A look is any folder the eyes load (load_head_frames). Robot side: park the arms at --poses, take a
look at each (the eyes' look recorder or capture_view), copy the folders back, run this on them.
Nothing here moves the robot.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roplay.perception.eyes import selfcal as S  # noqa: E402
from roplay.perception.eyes.scene import load_head_frames  # noqa: E402

CUBE = (0.64, -0.13, 0.81)


def _looks(args: List[str]) -> List[str]:
    out = []
    for a in args:
        hits = sorted(glob.glob(a)) or [h[: -len("_head_depth.npy")] for h in sorted(glob.glob(a + "_head_depth.npy"))] or [a]
        out += [h.rstrip("/") for h in hits]
    return out


def _arm_key(j: Dict[str, float]) -> tuple:
    return tuple(round(v, 2) for k, v in sorted(j.items()) if "arm_" in k or "head_" in k)


def report_looks(paths: List[str], chains: Dict[str, S.HeadCalib], colour: bool = True) -> List[Dict]:
    rows = []
    for p in paths:
        try:
            fr = load_head_frames(p)
        except Exception as e:  # noqa: BLE001
            print(f"  {p}: can't load ({e})")
            continue
        for tag, c in chains.items():
            r = S.check_look(fr, c, dofs=("3",), colour=colour)
            r.update(path=p, chain=tag, arm_key=_arm_key(fr.joints))
            rows.append(r)
            if "error" in r:
                print(f"  {p[-40:]:40s} {tag:4s} {r['error']}")
                continue
            d3 = r["depth_3"]
            line = (f"  {p[-40:]:40s} {tag:4s} head {r['head'][2]:+.2f} pts {r['n_data']:5d} misfit {d3['rms_before_mm']:4.1f} mm"
                    f" | shift needed {_v(d3['t_mm'])} L {_v(r.get('arm_l_3', {}).get('t_mm'))} R {_v(r.get('arm_r_3', {}).get('t_mm'))}")
            if colour:
                rg = r["registration"]
                line += (f" | depth->colour px raw {_v(rg['raw_shift_px'], 1)} chain {_v(rg['shift_px'], 1)}"
                         f" | model->colour px {_v(r['colour_vs_model']['shift_px'], 1)}")
            print(line)
    return rows


def _v(x, n=0) -> str:
    if x is None:
        return "  -  "
    return "(" + ",".join(f"{v:+.{n}f}" for v in x) + ")"


def summary(rows: List[Dict]) -> Dict:
    out: Dict = {}
    for tag in sorted({r["chain"] for r in rows}):
        rs = [r for r in rows if r["chain"] == tag and "error" not in r]
        if not rs:
            continue

        def ms(key, sub="t_mm"):
            a = np.array([r[key][sub] for r in rs if key in r])
            return dict(mean=np.round(a.mean(0), 1).tolist(), std=np.round(a.std(0), 1).tolist()) if len(a) else None

        out[tag] = dict(looks=len(rs), misfit_mm=round(float(np.mean([r["depth_3"]["rms_before_mm"] for r in rs])), 2),
                        shift_all=ms("depth_3"), shift_left=ms("arm_l_3"), shift_right=ms("arm_r_3"))
        if "registration" in rs[0]:
            out[tag].update(raw_px=ms("registration", "raw_shift_px"), chain_px=ms("registration", "shift_px"),
                            model_colour_px=ms("colour_vs_model", "shift_px"))
    return out


def verdict(summ: Dict) -> List[str]:
    lines = []
    now = summ.get("sensor")
    if now and now.get("raw_px"):
        raw = np.abs(now["raw_px"]["mean"])
        chain = np.abs(now["chain_px"]["mean"])
        if raw.max() < 2.5 and chain.max() > raw.max() + 2:
            lines.append(f"depth image is REGISTERED to colour: same pixel in both images is off by {_v(now['raw_px']['mean'], 1)} px, "
                         f"through the profile's depth mount + intrinsics by {_v(now['chain_px']['mean'], 1)} px")
    reg = summ.get("reg")
    if now and reg:
        lines.append(f"arm misfit: read as the raw sensor {now['misfit_mm']} mm rms -> registered reading {reg['misfit_mm']} mm")
        for tag, s in (("sensor", now), ("registered", reg)):
            lines.append(f"  {tag}: shift left arm {_v((s['shift_left'] or {}).get('mean'))} mm, "
                         f"right arm {_v((s['shift_right'] or {}).get('mean'))} mm "
                         "(depth optical frame: x right, y down, z forward)")
    return lines


def distinct_poses(rows: List[Dict]) -> int:
    return len({r["arm_key"] for r in rows})


def fit_and_hold(train: List[str], hold: List[str], base: S.HeadCalib, dof: str) -> Dict:
    Ltr = [S.prepare(load_head_frames(p), base) for p in train]
    Ltr = [L for L in Ltr if len(L.pc) >= 300]
    f = S.fit_many(Ltr, dof)
    calib = S.HeadCalib(depth_registered=base.depth_registered, depth_t_mm=tuple(np.round(f.t_mm, 2)),
                        depth_r_deg=tuple(np.round(f.r_deg, 3)), depth_scale=round(float(f.scale), 5),
                        color_t_mm=base.color_t_mm, color_r_deg=base.color_r_deg)
    out = dict(dof=dof, looks=len(Ltr), t_mm=_r(f.t_mm, 1), r_deg=_r(f.r_deg, 2), scale=round(f.scale, 4),
               rms_mm=[round(f.rms_before_mm, 2), round(f.rms_after_mm, 2)], calib=calib)
    if hold:
        res = {}
        for tag, c in (("base", base), ("fitted", calib)):
            a = []
            for p in hold:
                L = S.prepare(load_head_frames(p), c)
                if len(L.pc) < 300:
                    continue
                g = S.fit_look(L, "3")
                a.append([g.rms_before_mm, float(np.linalg.norm(g.t_mm))])
            a = np.array(a)
            res[tag] = dict(misfit_mm=round(float(a[:, 0].mean()), 2), shift_needed_mm=round(float(a[:, 1].mean()), 2))
        out["holdout"] = res
    return out


def _r(x, n):
    return [round(float(v), n) for v in np.ravel(x)]


# --- the robot-side pose set ----------------------------------------------------------------------------
TABLE_TOP = 0.77  # m, floor frame: every arm point stays TABLE_CLEAR above it
TABLE_CLEAR = 0.04
TARGETS = {  # name: TCP x, y, z (floor frame; y for the right arm, mirrored for the left), head pitch
    "near_high": (0.45, -0.22, 1.12, 0.50), "near_mid": (0.50, -0.12, 1.00, 0.50),
    "near_out": (0.50, -0.30, 1.02, 0.50), "mid_in": (0.60, -0.06, 0.93, 0.35),
    "mid_high": (0.62, -0.25, 1.08, 0.35), "far_low": (0.75, -0.15, 0.90, 0.35),
    "far_high": (0.80, -0.30, 1.08, 0.35), "far_in": (0.78, -0.02, 0.98, 0.35),
    "reach": (0.90, -0.20, 0.92, 0.20),
}


def pose_set(base_joints: Optional[Dict[str, float]] = None) -> List[Dict]:
    """Arm poses (one arm moves, the other stays at its ready pose) that put each gripper at spots
    across the view, near/far and low/high, checked in the model: IK reaches, safe ranges, no
    self-collision, every arm point >= TABLE_CLEAR above a TABLE_TOP table, the gripper inside the
    head colour image. One look per pose; the set separates camera rotation from translation."""
    import mujoco

    from roplay.motion.ik import ArmIK
    from roplay.perception.camera import project
    from roplay.perception.eyes.scene import _Robot

    R = _Robot.get()
    P, m = R.P, R.m
    if base_joints is None:  # the eyes' ready look (2026-12-04)
        base_joints = load_head_frames(str(Path(__file__).resolve().parents[1] / "out/eyes/20261204_115815/20261204_115852_399_look")).joints \
            if (Path(__file__).resolve().parents[1] / "out/eyes/20261204_115815").exists() else {}
    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0
    for k, v in base_joints.items():
        try:
            d.qpos[m.jnt_qposadr[m.joint(k).id]] = v
        except KeyError:
            pass
    mujoco.mj_kinematics(m, d)
    cc = P.cameras["head_color"]
    am = S.arm_model(m)
    out = []
    for arm in P.arms:
        ik = ArmIK(P, m, arm)
        ik.sync(d.qpos)
        side = "l" if arm.startswith("l") else "r"
        sgn = 1.0 if side == "l" else -1.0
        for name, (x, y, z, pitch) in TARGETS.items():
            tgt = np.array([x, sgn * abs(y), z])
            T_c = R.to_floor(R.geo.pose("head_color", {**base_joints, "idx13_head_joint3": pitch}))
            r = ik.solve(tgt, None, frame="world")
            q = {**base_joints, **r.q, "idx13_head_joint3": pitch}
            pts, _, bq = am.surface(q, fingers=False)
            mine = np.array([m.body(int(b)).name.split("_")[1] == side for b in bq])
            grip = np.array([m.body(int(b)).name.startswith(f"gripper_{side}") for b in bq])
            low = float(pts[mine, 2].min())
            uv = project(pts[grip], T_c, cc.intrinsics, cc.distortion)[0]
            w, h = cc.size
            inside = float(np.mean((uv[:, 0] > 10) & (uv[:, 0] < w - 10) & (uv[:, 1] > 10) & (uv[:, 1] < h - 10)))
            rng = float(np.linalg.norm(pts[grip].mean(0) - T_c[:3, 3]))
            ok = r.ok and low >= TABLE_TOP + TABLE_CLEAR and inside > 0.9
            why = [] if ok else ([] if r.ok else [f"IK {r.pos_err * 1000:.0f} mm off {r.problems}"]) + \
                ([f"lowest arm point {low:.3f} m"] if low < TABLE_TOP + TABLE_CLEAR else []) + \
                ([f"gripper {inside:.0%} in view"] if inside <= 0.9 else [])
            out.append(dict(name=f"{side}_{name}", arm=arm, ok=bool(ok), why=why, tcp=_r(tgt, 3), range_m=round(rng, 3),
                            in_view=round(inside, 2), lowest_m=round(low, 3), head_joint3=pitch,
                            joints={k: round(float(v), 4) for k, v in r.q.items()}))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("looks", nargs="*")
    ap.add_argument("--calib", help="read the looks with this calibration (default: compare the raw-sensor reading with the registered one (the profile's))")
    ap.add_argument("--fit", choices=("none", "3", "6", "6+s"), default="6+s", help="residual correction fitted over all looks")
    ap.add_argument("--save", help="write the fitted calibration here")
    ap.add_argument("--holdout", nargs="*", default=[], help="looks kept out of the fit, to test it on")
    ap.add_argument("--at", nargs=3, type=float, action="append", help="floor-frame point to report the placement error at")
    ap.add_argument("--no-colour", action="store_true", help="skip the image (edge) checks: faster")
    ap.add_argument("--json", help="write everything here")
    ap.add_argument("--poses", action="store_true", help="print the robot-side arm pose set and exit")
    a = ap.parse_args()

    if a.poses:
        ps = pose_set()
        for p in ps:
            print(f"{p['name']:14s} {'OK ' if p['ok'] else 'NO '} head {p['head_joint3']:.2f} tcp {p['tcp']} range {p['range_m']:.2f} m  in view {p['in_view']:.0%}"
                  f"  lowest {p['lowest_m']:.3f}  {'; '.join(p['why'])}")
            print("               " + json.dumps(p["joints"]))
        if a.json:
            Path(a.json).write_text(json.dumps(ps, indent=1))
        return

    paths = _looks(a.looks)
    hold = _looks(a.holdout)
    if not paths:
        ap.error("no looks")
    if a.calib:
        chains = {"calib": S.HeadCalib.load(a.calib)}
        base = chains["calib"]
    else:
        chains = {"sensor": S.HeadCalib(depth_registered=False), "reg": S.HeadCalib()}
        base = chains["reg"]
    print(f"{len(paths)} looks, read as: {', '.join(chains)}" + (f" ({a.calib})" if a.calib else " (raw depth sensor / registered to colour = the profile)"))
    rows = report_looks(paths, chains, colour=not a.no_colour)
    summ = summary(rows)
    print("\nsummary (mean +- std over looks; shifts in mm, depth optical frame x right / y down / z forward):")
    for tag, s in summ.items():
        print(f"  {tag}: {json.dumps(s)}")
    for line in verdict(summ):
        print("  " + line)
    n_pose = distinct_poses([r for r in rows if "error" not in r])
    out: Dict = dict(summary=summ, rows=rows, distinct_arm_head_poses=n_pose)
    if a.fit != "none":
        fh = fit_and_hold(paths, hold, base, a.fit)
        print(f"\nfit ({a.fit}) over {fh['looks']} looks on top of '{list(chains)[-1]}': t {fh['t_mm']} mm  r {fh['r_deg']} deg  "
              f"scale {fh['scale']}  misfit {fh['rms_mm'][0]} -> {fh['rms_mm'][1]} mm")
        if n_pose < 3 and a.fit.startswith("6"):
            print(f"  ! {n_pose} distinct arm/head pose(s): rotation and translation trade off (the arms sit at one range);"
                  " take looks at the --poses set before trusting the 6-DOF numbers")
        if "holdout" in fh:
            print(f"  held-out ({len(hold)} looks): {json.dumps(fh['holdout'])}")
        out["fit"] = {k: (v if k != "calib" else asdict(v)) for k, v in fh.items()}
        if a.save:
            fh["calib"].note = f"eyes_selfcal fit {a.fit} over {fh['looks']} looks"
            fh["calib"].save(a.save, fit={k: v for k, v in out["fit"].items() if k != "calib"})
            print(f"  saved {a.save}")
        best = fh["calib"]
    else:
        best = base
    pts = a.at or [CUBE]
    j = load_head_frames(paths[0]).joints
    print("\nplacement error of the profile's chain if the camera is as fitted (floor frame mm: x forward, y left, z up):")
    for X in pts:
        e = 1000 * S.placement_error(np.array(X), j, best, None)[0]
        e0 = 1000 * S.placement_error(np.array(X), j, base, None)[0] if base is not best else None
        print(f"  at {X}: {_v(e, 1)} (|e| {np.linalg.norm(e):.1f})" + (f"; reading alone {_v(e0, 1)}" if e0 is not None else ""))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


if __name__ == "__main__":
    main()
