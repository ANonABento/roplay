"""The batched rally env's arm (roplay.sim.warp_rally) vs the CPU twin's arm (docs/research/mujoco_warp_5090.md section 3).

1. Run the CPU rally twin (block points, published contact, the profile's 0.3 rad/s cap) and keep every robot
   physics call: the arm's 7 commands and how many 2 ms steps, plus the arm's joints after.
2. Kinematics: the reduced Warp model's blade pose at the twin's own joints vs the twin's PaddleKin FK.
3. Dynamics: replay the commands in the reduced arm (torso frozen) and compare joints and blade.
4. Speed: WarpRally.tick (arm + ball scene, graph-captured) for N = 1 .. 16384 vs the CPU twin.

    $PY scripts/warp/bench_rally_arm.py --seed 0 --points 6 --n 1 64 1024 4096 16384 --out results/warp/rally_arm.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np
import warp as wp


def record(seed: int, points: int):
    from roplay.rally import ball_physics as bp
    from roplay.rally.block import BlockGame
    from roplay.rally.sim_launcher import ATTACK
    from roplay.rally.twin import RallyTwin

    tw = RallyTwin(seed=seed, stand_name="twin_stand", contact="published", shots=ATTACK)
    r = tw.robot
    joints = list(tw.kin.joints)
    acts = [r.m.actuator(j).id for j in joints]
    qadr = [r.m.jnt_qposadr[r.m.joint(j).id] for j in joints]
    body = r.profile.groups["body"]
    bqadr = [r.m.jnt_qposadr[r.m.joint(j).id] for j in body]
    log = []
    o_step = r._step

    def step(n):
        c = r.d.ctrl[acts].copy()
        o_step(n)
        log.append((n, c, r.d.qpos[qadr].copy(), r.d.qpos[bqadr].copy()))

    start = {"q": r.d.qpos[qadr].copy(), "qd": np.array([r.d.qvel[r.m.jnt_dofadr[r.m.joint(j).id]] for j in joints]),
             "ctrl": r.d.ctrl[acts].copy(), "body": r.d.qpos[bqadr].copy()}
    r._step = step
    prm = tw.scene.air or bp.BallParams()
    tw.rally.predictor, tw.rally.ball_prm = "spin", prm
    game = BlockGame(tw.rally, prm=prm, seed=seed)
    zones = [z for z in ("middle", "forehand", "backhand") if z in tw.rally.zones]
    t0 = time.perf_counter()
    for k in range(points):
        game.play(zones[k * len(zones) // points])
    wall = time.perf_counter() - t0
    r._step = o_step
    return tw, start, log, wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--points", type=int, default=6)
    ap.add_argument("--n", type=int, nargs="+", default=[1, 64, 1024, 4096, 16384])
    ap.add_argument("--out", default="results/warp/rally_arm.json")
    a = ap.parse_args()
    wp.config.quiet = True
    from roplay.sim.warp_rally import WarpRally

    # the template twin, before any point (the env is built from this state)
    from roplay.rally.twin import RallyTwin

    t0 = time.perf_counter()
    tw, start, log, cpu_wall = record(a.seed, a.points)
    steps = sum(n for n, *_ in log)
    out = {"seed": a.seed, "points": a.points, "robot_steps": steps, "sim_s": steps * tw.robot.m.opt.timestep,
           "cpu_twin_wall_s": cpu_wall, "cpu_twin_points_per_s": a.points / cpu_wall}
    print(json.dumps(out), flush=True)
    tw0 = RallyTwin(seed=a.seed, stand_name="twin_stand", contact="published")  # same start state as the recorded one
    env = WarpRally(tw0, n=1, cap=100.0)  # (no clipping: replay the twin's own commands)
    mjw = env.mjw
    out["arm_model"] = {"nq": env.mjm.nq, "nv": env.mjm.nv, "nu": env.mjm.nu, "nbody": env.mjm.nbody,
                        "ngeom_colliding": int(np.sum((env.mjm.geom_contype != 0) | (env.mjm.geom_conaffinity != 0)))}
    assert np.allclose(env.arm_q()[0], start["q"], atol=1e-6)
    # 2. kinematics: blade at the twin's own joints (each recorded tick)
    kin_err_p, kin_err_r = [], []
    qa = env._qadr
    sel = np.linspace(0, len(log) - 1, 200).astype(int)
    for i in sel:
        q = log[i][2]
        Q = env.d.qpos.numpy()
        Q[0, qa] = q
        env.d.qpos.assign(Q)
        mjw.kinematics(env.m, env.d)
        env._blade()
        p, qq = env.blade()
        pos_b, R_b = tw0.kin.fk(dict(zip(tw0.kin.joints, q)))
        pt, Rt = tw0.table.to_table(pos_b), tw0.table.rot_to_table(R_b)
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, qq[0])
        kin_err_p.append(float(np.linalg.norm(p[0] - pt)))
        kin_err_r.append(float(np.degrees(np.arccos(np.clip((np.trace(Rt.T @ R.reshape(3, 3)) - 1) / 2, -1, 1)))))
    out["fk_vs_paddlekin"] = {"pos_mm_max": max(kin_err_p) * 1e3, "rot_deg_max": max(kin_err_r)}
    print(json.dumps(out["fk_vs_paddlekin"]), flush=True)
    # 3. dynamics: replay the commands
    env.reset()
    acts = env._act.numpy()
    qerr, berr, body_dev = [], [], []
    C = env.d.ctrl.numpy()
    for i, (n, c, q_cpu, qb) in enumerate(log):
        C[0, acts] = c
        env.d.ctrl.assign(C)
        for _ in range(n):
            mjw.step(env.m, env.d)
        qw = env.d.qpos.numpy()[0, qa]
        qerr.append(float(np.max(np.abs(qw - q_cpu))))
        body_dev.append(float(np.max(np.abs(qb - start["body"]))))
        if i in set(sel):
            mjw.kinematics(env.m, env.d)
            env._blade()
            p, _ = env.blade()
            pos_b, _ = tw0.kin.fk(dict(zip(tw0.kin.joints, q_cpu)))
            berr.append(float(np.linalg.norm(p[0] - tw0.table.to_table(pos_b))))
    qerr = np.array(qerr)
    out["replay"] = {"joint_err_rad_max": float(qerr.max()), "joint_err_rad_p99": float(np.percentile(qerr, 99)),
                     "joint_err_rad_median": float(np.median(qerr)), "blade_err_mm_max": max(berr) * 1e3,
                     "blade_err_mm_median": float(np.median(berr)) * 1e3,
                     "cpu_torso_moved_rad_max": max(body_dev)}
    print(json.dumps(out["replay"]), flush=True)
    del env
    # 4. speed: arm + ball, one tick = 10 ms (5 arm steps + 20 ball substeps)
    out["speed"] = []
    for n in a.n:
        env = WarpRally(tw0, n=n)
        q0 = np.tile(env.arm_q()[0], (n, 1)).astype(np.float32)
        qc = wp.array(q0, dtype=float)
        env.launch(np.tile([1.2, 0.0, 0.25], (n, 1)), np.tile([-5.0, 0.0, 1.0], (n, 1)))
        env.tick(qc)
        wp.synchronize()
        K = 100
        t1 = time.perf_counter()
        for _ in range(K):
            env.tick(qc)
        wp.synchronize()
        w = (time.perf_counter() - t1) / K
        row = {"n": n, "ms_per_tick": w * 1e3, "world_ticks_per_s": n / w, "sim_s_per_s": n * 0.01 / w,
               "arm_steps_per_s": n * env.substeps / w, "ball_substeps_per_s": n * 20 / w}
        print(json.dumps(row), flush=True)
        out["speed"].append(row)
        del env
    out["total_wall_s"] = time.perf_counter() - t0
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
