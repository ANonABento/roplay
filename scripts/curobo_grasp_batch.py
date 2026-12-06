"""Batched grip choice with cuRobo v0.9 (step 5 of curobo_5090_results.md): the grip options today's grab planner
chooses from, for both arms, as one goalset per arm (MotionPlanner.plan_pose: IK over every candidate +
TrajOpt from the start), against today's sequential search (GrabPlanner.plan_with: approach sweep, stance
ranking, IK checks one grip at a time). Our gate judges every cuRobo reach.

    python scripts/curobo_grasp_batch.py --look out/curobo/cube_1205__right [--repeats 10]   # GPU

1. Today: the look rehearsed with both arms (rehearse_grips, split off), GrabPlanner.plan_with wrapped: the
   options of the pick call that chose the grip (after the finger fit; both arms), its wall time, the grip.
2. Frames: an option's pre-grasp waypoint is the TCP site's target (base_link frame; rotation z = approach,
   y = finger opening, the site has no rotation of its own) -> gripper_<s>_base_link (cuRobo's tool frame)
   = [R | p - R @ site_pos]. Checked against cuRobo's FK of today's reach-leg goal (the chosen grip).
3. Per arm: robot config at the look's start (gripper open as the options), world as the bench's reach
   (item shrunk by the 20 mm gap, locked links as 12 mm-eroded hulls, unseen voxel), goalset = that arm's pre-grasp poses;
   warm-up, then `--repeats` timed plan_pose calls; the reached candidate = nearest goal to the plan's end.
4. Our gate (TrajectoryGate) on each arm's plan, as the reach leg (from the look's start state)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def today_options(meas, item, joints):
    """Rehearse with both arms; the pick's grip options (both arms) and timings from GrabPlanner.plan_with."""
    from roplay.motion.stance import GrabPlanner
    from roplay.sim.rehearse import rehearse_grips

    calls = []
    orig = GrabPlanner.plan_with
    depth = {"n": 0}

    def wrapped(self, qpos, options, touch, *a, **k):
        depth["n"] += 1
        t0 = time.perf_counter()
        try:
            res = orig(self, qpos, options, touch, *a, **k)
        finally:
            depth["n"] -= 1
        if depth["n"] == 0 and item in tuple(touch):  # (top level: the torso pass recurses)
            calls.append({"options": list(options), "ok": bool(res.ok), "s": time.perf_counter() - t0,
                          "grip": getattr(getattr(res, "option", None), "name", None), "qpos": np.array(qpos)})
        return res

    GrabPlanner.plan_with = wrapped
    try:
        t0 = time.perf_counter()
        out = rehearse_grips(meas, item, joints, arms=["right", "left"], record=False, prior=False, split=False)
        wall = time.perf_counter() - t0
    finally:
        GrabPlanner.plan_with = orig
    chosen = ((out.get("pick") or {}).get("data") or {}).get("grip")
    # the call that chose the final grip (a rehearsal may try several grips; place / drop moves at "spot"s
    # also touch the item and are left out)
    pick = [c for c in calls if c["ok"] and c["grip"] == chosen]
    return out, wall, calls, (pick[-1] if pick else None), chosen


def ee_goal(opt, site_pos):
    """(position, quaternion wxyz) of gripper_<s>_base_link at the option's pre-grasp waypoint (base_link)."""
    from scipy.spatial.transform import Rotation

    R = opt.rotation()
    p = np.asarray(opt.waypoints[0].pos, float) - R @ np.asarray(site_pos, float)
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return p, np.array([w, x, y, z])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--look", default=str(ROOT / "out" / "curobo" / "cube_1205__right"))
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=4, help="cuRobo num_trajopt_seeds (the IK returns this many)")
    a = ap.parse_args()

    import mujoco
    import torch
    import yaml

    from curobo_5090_bench import SHOULDER, Planner, _own_voxels, _shrink_item, unseen_voxel
    from roplay.embodiment.profile import load_profile
    from roplay.sim.curobo_export import _mimics, _width_of, gripper_q, locked_links_world, robot_config
    from roplay.sim.g2_model import OUT_DIR
    from roplay.sim.gate_traj import TrajectoryGate
    from roplay.sim.rehearse import _keepout
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import load, to_scene

    d_look = Path(a.look)
    L = json.loads((d_look / "legs.json").read_text())
    s = L["summary"]
    meas = load(s["scene"])
    item, joints = s["item"], s["start_joints"]
    out_dir = ROOT / "out" / "curobo_grasp" / d_look.name
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. today's grip choice over both arms
    today, wall, calls, pick, chosen = today_options(meas, item, joints)
    if pick is None:
        print(f"today: no pick plan (rehearsal {today.get('ok')}, {today.get('why')})")
        return
    opts = pick["options"]
    picks = [c for c in calls if not (c["grip"] or "").split(":")[-1].startswith("spot")]
    print(f"today: rehearsal {'PASS' if today.get('ok') else 'FAIL'} in {wall:.2f} s, grip {chosen}; the pick's plan_with "
          f"chose {pick['grip']} from {len(opts)} options ({sum(o.arm == 'right' for o in opts)} right, "
          f"{sum(o.arm == 'left' for o in opts)} left) in {pick['s'] * 1e3:.0f} ms; grip choices over the rehearsal's "
          f"tries: {[c['grip'] for c in picks]}, {sum(c['s'] for c in picks) * 1e3:.0f} ms in all", flush=True)

    r = SimRobot(scene=to_scene(meas), start_joints=joints, sensor_noise=False)
    m, P = r.m, r.profile
    q0 = np.array(L["start_qpos"])
    d0 = mujoco.MjData(m)
    d0.qpos[:] = q0
    mujoco.mj_kinematics(m, d0)
    spheres_all = json.loads((d_look / "spheres.json").read_text())
    spheres = spheres_all["spheres"]
    buffers = {k: (v.get("under_max_m") or 0.0) for k, v in spheres_all["coverage"].items()}
    world0 = yaml.safe_load((d_look / "world.yml").read_text())
    world0["cuboid"] = {n: v for n, v in (world0.get("cuboid") or {}).items() if not n.startswith("unseen_")}
    for objs in world0.values():
        for v in objs.values():
            if "file_path" in v:
                v["file_path"] = str((d_look / v["file_path"]).resolve())
    if not _shrink_item(world0, item, 0.02):  # (the reach: the item shrunk by the gap, as the bench's reach legs)
        raise ValueError(f"item {item} not in world.yml")
    vox = None
    if (d_look / "keepout.npz").exists():
        vox = unseen_voxel(d_look, 0.02)
        vox.pop("_note")
    ko = _keepout(meas, r)
    tg = TrajectoryGate(m, item=item, keepout=ko, start_qpos=q0)
    reach = next(lg for lg in L["legs"] if lg["stage"] == "pick:reach")
    urdf = str((OUT_DIR / "g2.urdf").resolve())
    report = {"look": d_look.name, "today": {"ok": today.get("ok"), "grip": chosen, "rehearsal_s": round(wall, 2),
                                             "pick_plan_with_ms": round(pick["s"] * 1e3, 1), "options": len(opts),
                                             "grip_choices": [c["grip"] for c in picks],
                                             "grip_choices_ms": round(sum(c["s"] for c in picks) * 1e3, 1)}, "arms": {}}

    for arm in ("right", "left"):
        A = [o for o in opts if o.arm == arm and o.rotation() is not None]
        if not A:
            print(f"{arm}: no options")
            continue
        sx = "r" if arm == "right" else "l"
        ee_name = P.arms[arm].end_effector
        site_pos = m.site(f"{ee_name}_tcp").pos.copy()
        width = max(o.open_m or 0.0 for o in A) or P.end_effectors[ee_name].max_width_m
        locked = {j: float(q0[m.jnt_qposadr[m.joint(j).id]]) for j in P.joints}
        for a2 in P.arms:
            w2 = width if a2 == arm else _width_of(m, q0, P, a2)
            locked.update(_mimics(m, P.end_effectors[P.arms[a2].end_effector].joint, gripper_q(P, a2, w2)))
        rc = robot_config(m, P, arm, urdf, spheres, buffers, locked)
        moving = [f"arm_{sx}_link{i}" for i in range(1, 8)] + [f"gripper_{sx}_"]
        kin = rc["robot_cfg"]["kinematics"]
        keep = lambda n: n.startswith(tuple(moving)) and not n.startswith(SHOULDER)  # noqa: E731
        kin["collision_link_names"] = [n for n in kin["collision_link_names"] if keep(n)]
        kin["collision_spheres"] = {n: v for n, v in kin["collision_spheres"].items() if keep(n)}
        wl = locked_links_world(m, d0, out_dir, moving)
        wl.pop("_note", None)
        world = json.loads(json.dumps(world0))
        for kind, objs in wl.items():
            for v in objs.values():
                if "file_path" in v:
                    v["file_path"] = str((out_dir / v["file_path"]).resolve())
            world.setdefault(kind, {}).update(objs)
        if vox is not None:
            world["voxel"] = {"unseen": vox}
        t0 = time.perf_counter()
        p = Planner(rc, _own_voxels(world), 0.01, 0.02, 0.03, d_look.parent / "_urdf", max_attempts=4,
                    num_trajopt_seeds=a.seeds, max_goalset=len(A))
        warm = time.perf_counter() - t0
        ee = kin["ee_link"]
        G = [ee_goal(o, site_pos) for o in A]
        from curobo._src.types.tool_pose import GoalToolPose
        from curobo.types import JointState

        dev = torch.device("cuda")
        pos = torch.tensor(np.array([g[0] for g in G]), dtype=torch.float32, device=dev).view(1, 1, 1, len(G), 3)
        quat = torch.tensor(np.array([g[1] for g in G]), dtype=torch.float32, device=dev).view(1, 1, 1, len(G), 4)
        goal = GoalToolPose(tool_frames=[ee], position=pos, quaternion=quat)
        names = p.joint_names
        start = JointState.from_position(torch.tensor([[float(q0[m.jnt_qposadr[m.joint(j).id]]) for j in names]],
                                                      device=dev), joint_names=names)
        # frame check: cuRobo's FK of today's reach goal vs the chosen grip's pre-grasp pose (this arm's)
        fk_note = None
        if reach["arm"] == arm and chosen and any(o.name == chosen for o in A):
            qg = torch.tensor([[reach["goal"][j] for j in names]], device=dev)
            st = p.mp.kinematics.compute_kinematics(JointState.from_position(qg.view(1, 1, -1), joint_names=names))
            tp = st.tool_poses.get_link_pose(ee)
            gp, gq = G[[o.name for o in A].index(chosen)]
            dp = float(np.linalg.norm(tp.position.view(-1).cpu().numpy() - gp))
            qa = tp.quaternion.view(-1).cpu().numpy()
            da = float(np.degrees(2 * np.arccos(min(1.0, abs(float(np.dot(qa, gq)))))))
            fk_note = {"grip": chosen, "pos_err_mm": round(dp * 1e3, 1), "rot_err_deg": round(da, 1)}
            print(f"{arm}: frame check, FK of today's reach goal vs {chosen}'s pre-grasp: {dp * 1e3:.1f} mm, {da:.1f} deg")
        T, oks, res = [], [], None
        for _ in range(a.repeats + 1):
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            rr = p.mp.plan_pose(goal, start, max_attempts=4)
            torch.cuda.synchronize()
            T.append((time.perf_counter() - t1) * 1e3)
            ok = rr is not None and bool(rr.success.view(-1).any())
            oks.append(ok)
            if ok:
                res = rr
        row = {"options": len(A), "warm_s": round(warm, 1), "ok_each": f"{sum(oks[1:])}/{a.repeats}",
               "first_ms": round(T[0], 1), "p50_ms": round(float(np.median(T[1:])), 1),
               "p95_ms": round(float(np.percentile(T[1:], 95)), 1), "frame_check": fk_note}
        if res is not None:
            plan = res.get_interpolated_plan()
            P_ = plan.position
            print(f"{arm}: interpolated plan position {tuple(P_.shape)}, joint names "
                  f"{list(getattr(plan, 'joint_names', None) or [])[:12]}", flush=True)
            while P_.ndim > 2:  # (batch, goalset / seeds, time, dof) -> the first row, as the bench's Planner.plan
                P_ = P_[0]
            Q = P_.cpu().numpy()
            jn = list(getattr(plan, "joint_names", None) or names)
            if Q.shape[1] != len(names):
                Q = Q[:, [jn.index(n) for n in names]]
            dt = float(np.asarray(plan.dt.cpu()).reshape(-1)[0]) if hasattr(plan, "dt") and plan.dt is not None else 0.01
            st = p.mp.kinematics.compute_kinematics(JointState.from_position(
                torch.tensor(Q[-1:], device=dev).view(1, 1, -1), joint_names=names))
            end = st.tool_poses.get_link_pose(ee).position.view(-1).cpu().numpy()
            k = int(np.argmin([np.linalg.norm(end - g[0]) for g in G]))
            samples = [(i * dt, dict(zip(names, map(float, q))), "pick:reach") for i, q in enumerate(Q)]
            chk = tg.check_leg(q0, samples, held=None, phase=reach["phase"])
            row.update(grip=A[k].name, end_err_mm=round(float(np.linalg.norm(end - G[k][0])) * 1e3, 1),
                       duration_s=round(dt * (len(Q) - 1), 2), gate_ok=chk["ok"], violations=chk["violations"][:3])
        report["arms"][arm] = row
        print(f"{arm}: {len(A)} options, warm {warm:.1f} s; plan_pose(goalset) ok {row['ok_each']}, first {T[0]:.0f} ms, "
              f"p50 {row['p50_ms']} p95 {row['p95_ms']} ms; reached {row.get('grip')} (end {row.get('end_err_mm')} mm off), "
              f"{row.get('duration_s')} s, our gate {'pass' if row.get('gate_ok') else row.get('violations')}", flush=True)
        del p
        torch.cuda.empty_cache()
    (out_dir / "grasp_batch.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
