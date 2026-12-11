"""MuJoCo Warp feature check on our twins (docs/research/mujoco_warp_5090.md section 2).

Builds the models the CPU twin uses, lists what they use (geom pairs, condim, equality, tendons,
solver options), loads each into MuJoCo Warp (put_model / put_data, nworld=1), steps both from the
same state with the same controls and compares.

    ~/roplay_agents/.venv-warp/bin/python scripts/warp/feature_check.py [--steps 500] [--out results/warp/feature_check.json]
"""
from __future__ import annotations

import argparse
import collections
import json
import time
import traceback
from pathlib import Path

import mujoco
import numpy as np

def _enum(e, prefix):
    return {int(v): k.replace(prefix, "").lower() for k, v in e.__members__.items()}


GEOM = _enum(mujoco.mjtGeom, "mjGEOM_")
EQ = _enum(mujoco.mjtEq, "mjEQ_")


def model_report(m: mujoco.MjModel) -> dict:
    coll = [(g) for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    types = collections.Counter(GEOM[int(m.geom_type[g])] for g in coll)
    mesh_v = sorted({int(m.mesh_vertnum[m.geom_dataid[g]]) for g in coll if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH})
    pair_types = collections.Counter(
        "-".join(sorted((GEOM[int(m.geom_type[m.pair_geom1[k]])], GEOM[int(m.geom_type[m.pair_geom2[k]])])))
        for k in range(m.npair))
    condim_geom = collections.Counter(int(m.geom_condim[g]) for g in coll)
    condim_pair = collections.Counter(int(c) for c in m.pair_dim)
    return {
        "nq": m.nq, "nv": m.nv, "nu": m.nu, "nbody": m.nbody, "ngeom": m.ngeom, "ngeom_colliding": len(coll),
        "collide_types": dict(types), "mesh_vertices": mesh_v, "nmesh": m.nmesh,
        "npair": m.npair, "pair_types": dict(pair_types), "nexclude": m.nexclude,
        "condim_geoms": condim_geom, "condim_pairs": condim_pair,
        "neq": m.neq, "eq_types": dict(collections.Counter(EQ[int(t)] for t in m.eq_type)),
        "ntendon": m.ntendon, "nmocap": m.nmocap, "nsensor": m.nsensor,
        "timestep": float(m.opt.timestep),
        "integrator": mujoco.mjtIntegrator(m.opt.integrator).name, "cone": mujoco.mjtCone(m.opt.cone).name,
        "solver": mujoco.mjtSolver(m.opt.solver).name, "impratio": float(m.opt.impratio),
        "noslip_iterations": int(m.opt.noslip_iterations), "iterations": int(m.opt.iterations),
        "jacobian": mujoco.mjtJacobian(m.opt.jacobian).name,
        "disableflags": [k for k, b in mujoco.mjtDisableBit.__members__.items() if m.opt.disableflags & int(b)],
        "enableflags": [k for k, b in mujoco.mjtEnableBit.__members__.items() if m.opt.enableflags & int(b)],
        "solref_direct_pairs": int(sum(1 for k in range(m.npair) if m.pair_solref[k][0] < 0)),
        "solreffriction_pairs": int(sum(1 for k in range(m.npair) if np.any(m.pair_solreffriction[k] != 0))),
        "actuator_gain": sorted({mujoco.mjtGain(int(x)).name for x in m.actuator_gaintype}),
        "actuator_bias": sorted({mujoco.mjtBias(int(x)).name for x in m.actuator_biastype}),
        "actuator_forcelimited": int(np.sum(m.actuator_forcelimited)),
        "jnt_actfrclimited": int(np.sum(m.jnt_actfrclimited)),
    }


def compare(name: str, m: mujoco.MjModel, d0: mujoco.MjData, steps: int, xfrc=None) -> dict:
    """Step CPU and Warp (nworld 1) from d0 with d0's ctrl held; compare qpos and contacts."""
    import mujoco_warp as mjw
    import warp as wp

    out: dict = {"model": name}
    t0 = time.perf_counter()
    try:
        mw = mjw.put_model(m)
    except Exception as e:  # what isn't supported
        out.update(put_model="FAIL", error=f"{type(e).__name__}: {e}")
        return out
    out["put_model"] = "ok"
    out["put_model_s"] = round(time.perf_counter() - t0, 2)
    dc = mujoco.MjData(m)
    mujoco.mj_copyData(dc, m, d0)
    mujoco.mj_forward(m, dc)
    nconmax = max(64, 4 * dc.ncon + 64)
    njmax = max(256, 4 * dc.nefc + 256)
    try:
        dw = mjw.put_data(m, dc, nworld=1, nconmax=nconmax, njmax=njmax)
    except Exception as e:
        out.update(put_data="FAIL", error=f"{type(e).__name__}: {e}")
        return out
    t0 = time.perf_counter()
    try:
        mjw.step(mw, dw)  # compiles
        wp.synchronize()
    except Exception as e:
        out.update(step="FAIL", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-1500:])
        return out
    out["first_step_compile_s"] = round(time.perf_counter() - t0, 1)
    # restart both from d0 (the compile step moved dw)
    dw = mjw.put_data(m, dc, nworld=1, nconmax=nconmax, njmax=njmax)
    err, ncon_c, ncon_w = [], [], []
    for k in range(steps):
        mujoco.mj_step(m, dc)
        mjw.step(mw, dw)
        if (k + 1) % max(1, steps // 10) == 0 or k == steps - 1:
            qw = dw.qpos.numpy()[0]
            err.append(float(np.max(np.abs(qw - dc.qpos))))
            ncon_c.append(int(dc.ncon))
            ncon_w.append(int(dw.nacon.numpy()[0]))
    qw = dw.qpos.numpy()[0]
    out.update(step="ok", steps=steps, sim_s=round(steps * m.opt.timestep, 3),
               max_abs_qpos_err=[round(e, 6) for e in err], ncon_cpu=ncon_c, ncon_warp=ncon_w,
               final_qpos_err=float(np.max(np.abs(qw - dc.qpos))), nan=bool(np.isnan(qw).any()))
    return out


def pingpong(contact: str):
    from roplay.sim.ping_pong_scene import PingPongScene

    sc = PingPongScene(contact=contact)
    # a ball falling onto the table from 30 cm with some spin, the paddle parked
    sc.launch([0.5, 0.1, 0.3], [0.0, 0.0, 0.0], [0.0, 30.0, 0.0])
    return sc.m, sc.d


def rally_robot():
    from roplay.sim.robot import SimRobot

    r = SimRobot(seed=0, sensor_noise=False)
    return r.m, r.d


def pick_twin(scene_yaml: str, joints_json: str | None):
    import yaml

    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import TabletopMeas, to_scene

    meas = TabletopMeas(**yaml.safe_load(Path(scene_yaml).read_text()))
    joints = json.loads(Path(joints_json).read_text()) if joints_json else None
    r = SimRobot(scene=to_scene(meas), start_joints=joints, sensor_noise=False)
    return r.m, r.d


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--out", default="results/warp/feature_check.json")
    a = ap.parse_args(argv)
    import mujoco_warp
    import warp as wp

    wp.config.quiet = True
    rows = []
    cases = [
        ("pingpong_soft", lambda: pingpong("soft")),
        ("pingpong_published", lambda: pingpong("published")),
        ("rally_robot_G2", rally_robot),
        ("pick_side25_1643", lambda: pick_twin("data/robot/a1/cube_right_1641/scene.yaml",
                                               "data/robot/a1/cube_right_1641/start_joints.json")),
        ("pick_live10", lambda: pick_twin("data/robot/a1/live10/scene.yaml", None)),
    ]
    for name, build in cases:
        print(f"== {name}", flush=True)
        m, d = build()
        rep = {"name": name, "features": model_report(m)}
        rep["warp"] = compare(name, m, d, a.steps)
        print(json.dumps(rep, default=str)[:3000], flush=True)
        rows.append(rep)
    meta = {"mujoco": mujoco.__version__, "mujoco_warp": getattr(mujoco_warp, "__version__", "?"), "warp": wp.__version__,
            "device": str(wp.get_device()), "gpu": wp.get_device().name}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"meta": meta, "rows": rows}, indent=1, default=str))
    print(meta)


if __name__ == "__main__":
    main()
