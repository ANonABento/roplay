"""cuRobo on the 5090 vs today's planner, judged by our own gate (docs/research/landscape/curobo_5090_spec.md).

Three steps; `export` and `verify` need only this repo (CPU, any machine), `plan` needs cuRobo + CUDA:

    python scripts/curobo_5090_bench.py export [--out out/curobo]            # golden looks -> robot/world/legs
    python scripts/curobo_5090_bench.py plan   [--out out/curobo] [--repeats 20] [--dt 0.01]   # GPU
    python scripts/curobo_5090_bench.py verify [--out out/curobo]            # plans through our gate -> spec.json

export: each golden 12-05 look (tests/test_rehearsal_speed.py::LOOKS) rehearsed with split="carry"
(roplay.sim.curobo_export.export_look): robot_*.yml (one per gripper width), world.yml (+ meshes,
keepout.npz), legs.json (every free-space leg: start / goal joints, the skills' own path + its gate check,
the twin state at the leg start), spheres.json (the fitted spheres and their coverage of the twin).

plan: per leg, a joint-space plan start -> goal on the leg's robot config + the look's world (the item
being picked left out for the reach, as the gate lets the hand come to it; the held item left out of the
world for the carry and NOT attached yet -- our gate checks it), warm-up first, then `--repeats` timed
plans (torch.cuda.synchronize around each); the last plan's trajectory sampled at --dt -> plans.json.

verify: every successful plan through roplay.sim.gate_traj.TrajectoryGate (the stepped gate's rules and
gaps on the plan's samples, from the leg's own start state, the held item carried rigidly), its joint
speeds against the 0.3 rad/s cap; then the spec: success >= today's, >= 95 % of cuRobo plans pass our gate,
p95 plan time < 100 ms -> spec.json, PASS / FAIL per line.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SPEC = {"success_vs_today": ">=", "gate_pass_rate_min": 0.95, "p95_plan_ms_max": 100.0}
SHOULDER = ("arm_r_link1", "arm_r_link2", "arm_l_link1", "arm_l_link2")  # = roplay.sim.gate._klass's _SHOULDER


def _pf(a, kind: str = "plans") -> str:
    """plans.json / spec.json, or plans_<tag>.json / spec_<tag>.json with --tag (configurations side by side)."""
    return f"{kind}_{a.tag}.json" if getattr(a, "tag", None) else f"{kind}.json"


def _mins(book: dict):
    """A leg's per-stage smallest clearance -> (m, pair) of the smallest, or None."""
    if not book:
        return None
    st, v = min(book.items(), key=lambda kv: kv[1]["m"])
    return [v["m"], v["pair"]]


def cmd_relock(a) -> None:
    from roplay.sim.curobo_export import relock

    for d in sorted(Path(a.out).iterdir()):
        if not (d / "legs.json").exists() or (a.looks and d.name not in [x.replace("/", "__") for x in a.looks]):
            continue
        notes = relock(d, erode=a.erode)
        print(f"{d.name}: locked links rewritten, {notes}", flush=True)


# --- export (CPU) -------------------------------------------------------------------------------------------
def cmd_export(a) -> None:
    from roplay.sim.curobo_export import export_look
    from tests.test_a1 import _snap_joints
    from tests.test_rehearsal_speed import LOOKS

    import os

    a1 = ROOT / "data" / "robot" / "a1"
    table = dict(LOOKS)
    if a.looks_file:  # random tabletops (scripts/curobo_random_looks.py): {look: {scene, item, joints, arm}}
        table = {k: (v["scene"], v["item"], v["joints"], v["arm"], False)
                 for k, v in json.loads(Path(a.looks_file).read_text())["looks"].items()}
    for look in a.looks or list(table):
        sf, item, jf, arm, probe = table[look]
        os.environ["ROPLAY_LIFT_PROBE"] = "on" if probe else "off"
        joints = _snap_joints() if jf == "snap" else json.loads((a1 / jf).read_text()) if jf else None
        out = Path(a.out) / look.replace("/", "__")
        if (out / "legs.json").exists() and a.skip_done:
            continue
        try:
            s = export_look(a1 / sf, item, joints, arm, out)
        except Exception as e:  # (a scene the rehearsal can't set up: reported, the rest go on)
            print(f"{look}: export FAILED {type(e).__name__}: {e}", flush=True)
            continue
        cov = s.pop("coverage")
        worst = max((v.get("under_max_m") or 0.0, k) for k, v in cov.items())
        print(f"{look}: rehearsal {'PASS' if s['rehearsal_ok'] else 'FAIL'} ({s['rehearsal_wall_s']} s), {s['legs']} legs, "
              f"world {s['world']}, worst sphere under-coverage {worst[0] * 1e3:.1f} mm ({worst[1]}) -> {out}", flush=True)


# --- plan (GPU) ---------------------------------------------------------------------------------------------
def v2_robot_cfg(rc: dict, urdf_dir: Path) -> dict:
    """The export's robot_cfg (v1 schema: ee_link, cspace retract_config / position_limits /
    velocity_limits, mimic joints locked) -> cuRobo v0.9's (tool_frames, cspace default_joint_position;
    joint limits are read from the URDF only, and a mimic joint may not be locked). So a URDF copy is
    written with the planned joints' limits = the profile's safe ranges and velocity = the 0.3 rad/s cap,
    and the <mimic> tags removed: every finger joint of the OmniPicker linkage then is an ordinary joint,
    locked at the export's value (the twin's own polynomial JOINT equalities), not cuRobo's linear mimic."""
    import copy
    import hashlib
    import xml.etree.ElementTree as ET

    rc = copy.deepcopy(rc)
    kin = rc["robot_cfg"]["kinematics"]
    cs = kin["cspace"]
    lim, vel = cs.pop("position_limits"), cs.pop("velocity_limits")
    tree = ET.parse(kin["urdf_path"])
    src_dir = Path(kin["urdf_path"]).parent
    for j in tree.getroot().findall("joint"):
        for mm in j.findall("mimic"):
            j.remove(mm)
        n = j.get("name")
        if n in lim:
            el = j.find("limit")
            el.set("lower", repr(float(lim[n][0])))
            el.set("upper", repr(float(lim[n][1])))
            el.set("velocity", repr(float(vel[n])))
    for mesh in tree.getroot().iter("mesh"):
        fn = mesh.get("filename")
        if fn and not Path(fn).is_absolute():
            mesh.set("filename", str((src_dir / fn).resolve()))
    txt = ET.tostring(tree.getroot(), encoding="unicode")
    urdf_dir.mkdir(parents=True, exist_ok=True)
    out = urdf_dir / f"g2_curobo_{hashlib.sha1(txt.encode()).hexdigest()[:10]}.urdf"
    if not out.exists():
        out.write_text(txt)
    kin["urdf_path"] = str(out.resolve())
    kin["asset_root_path"] = str(src_dir.resolve())
    kin["tool_frames"] = [kin.pop("ee_link")]
    kin["format_version"] = 2.0
    # cuRobo keeps only the links between base_link and the collision links / tool frames: locks on joints
    # outside that tree (the other arm, the head, when they're world meshes) are refused, so drop them
    parent = {j.find("child").get("link"): (j.find("parent").get("link"), j.get("name"))
              for j in tree.getroot().findall("joint")}
    need = set()
    for ln in list(kin["collision_link_names"]) + kin["tool_frames"]:
        while ln in parent and ln != kin["base_link"]:
            p, jn = parent[ln]
            need.add(jn)
            ln = p
    kin["lock_joints"] = {k: v for k, v in kin["lock_joints"].items() if k in need}
    cs["default_joint_position"] = cs.pop("retract_config")
    cs.pop("velocity_scale", None)
    return rc


def unseen_voxel(d: Path, world_gap: float, margin: float = 0.008, up: int = 2) -> dict:
    """Unseen space (the look's keepout grid, keepout.npz) as one cuRobo ESDF voxel grid instead of ~2,300
    merged cuboids (those cost ~1 s per plan: every robot sphere against every box).

    The gate's rule for unseen space is "no entry" (UNSEEN_GAP 0: no robot surface point in an unseen cell),
    while cuRobo holds every obstacle to the one world gap. So the ESDF (distance to the unseen cells'
    union, m, negative inside; the 2 cm grid split into `up`^3 sub-cells for a finer distance) is shifted
    up by world_gap - margin: a robot sphere then keeps `margin` from unseen space instead of world_gap
    (margin: for the grid's distance error and the interpolation). Outside the grid cuRobo reads "free",
    as the gate does."""
    import numpy as np
    import torch
    from scipy import ndimage

    z = np.load(d / "keepout.npz")
    U, lo, res, Tfb = z["unseen"].astype(bool), np.asarray(z["lo"], float), float(z["res"]), z["T_floor_to_base"]
    if up > 1:
        U = U.repeat(up, 0).repeat(up, 1).repeat(up, 2)
    r = res / up
    sdf = np.where(U, -(ndimage.distance_transform_edt(U) * r - r / 2), ndimage.distance_transform_edt(~U) * r - r / 2)
    feat = torch.tensor(sdf + (world_gap - margin), dtype=torch.float16, device="cuda").reshape(-1)
    centre = lo + np.array(U.shape) * r / 2
    q = np.zeros(4)
    import mujoco

    mujoco.mju_mat2Quat(q, np.ascontiguousarray(Tfb[:3, :3]).ravel())
    c = Tfb[:3, :3] @ centre + Tfb[:3, 3]
    return {"dims": [float(n * r) for n in U.shape], "voxel_size": r, "feature_tensor": feat,
            "pose": [float(x) for x in (*c, *q)], "_note": {"shape": list(U.shape), "cells_unseen": int(U.sum()),
                                                             "margin_m": margin, "shift_m": world_gap - margin}}


def _metrics(world_gap: float) -> dict:
    """cuRobo's metrics rollout (what decides a plan's success) with the world gap as its scene-collision
    activation distance: a plan is only a success if every robot sphere keeps world_gap from the world
    (cuRobo's default is 0: no penetration)."""
    import yaml
    from curobo.content import get_task_configs_path

    m = yaml.safe_load((Path(get_task_configs_path()) / "metrics_base.yml").read_text())
    m["rollout"]["constraint_cfg"]["scene_collision_cfg"]["activation_distance"] = float(world_gap)
    return m


def _patch_curobo() -> None:
    """cuRobo v0.9.0 bug: a robot whose every self-collision pair is ignored (here: the planned arm + its
    own gripper, the locked links being world meshes) dies in a debug log line (skip_count / 0) of
    SelfCollisionKinematicsCfg.create_from_sphere_pair_distances: return the empty pair set instead."""
    import torch
    from curobo._src.robot.types import self_collision_params as S

    C = S.SelfCollisionKinematicsCfg
    if getattr(C, "_roplay_patched", False):
        return
    orig = C.create_from_sphere_pair_distances

    def safe(sphere_pair_distances, sphere_padding):
        try:
            return orig(sphere_pair_distances, sphere_padding)
        except ZeroDivisionError:
            return C(num_spheres=int(sphere_padding.shape[0]), sphere_padding=sphere_padding,
                     collision_pairs=torch.zeros((0, 2), dtype=torch.int16, device=sphere_pair_distances.device))

    C.create_from_sphere_pair_distances = staticmethod(safe)
    C._roplay_patched = True


def _drop_item(world: dict, item: str) -> list:
    """Remove an item's geoms from a world dict in place. The export names them `<item>_geom` (or
    `<item>_g<k>`), not `<item>`. Returns the names removed."""
    gone = []
    for kind, objs in world.items():
        if kind == "voxel" or not isinstance(objs, dict):
            continue
        for n in [n for n in objs if n == item or n.startswith(item + "_")]:
            objs.pop(n)
            gone.append(n)
    return gone


def _shrink_item(world: dict, item: str, gap: float) -> list:
    """The item being reached for, shrunk so that every point of it lies within `gap` of the shrunk shape
    (directed Hausdorff <= gap). cuRobo then keeps `gap` from the shrunk item = at least 0 mm from the real
    one: what the gate asks of the hand on the item it's after (may come close, not push into it). Cuboid:
    each face in by gap/sqrt(3) (corner: sqrt(3) * that); cylinder / capsule: radius and half-height in by
    gap/sqrt(2); at least 1 mm of each half-size kept (less shrink: still within gap). Other kinds: dropped.
    Returns the names changed."""
    import math

    out = []
    for kind, objs in world.items():
        if kind == "voxel" or not isinstance(objs, dict):
            continue
        for n in [n for n in objs if n == item or n.startswith(item + "_")]:
            v = objs[n]
            if kind == "cuboid":
                e = gap / math.sqrt(3)
                v["dims"] = [max(0.002, x - 2 * e) for x in v["dims"]]
            elif kind == "cylinder":
                e = gap / math.sqrt(2)
                v["radius"], v["height"] = max(0.001, v["radius"] - e), max(0.002, v["height"] - 2 * e)
            elif kind == "capsule" and "radius" in v:
                v["radius"] = max(0.001, v["radius"] - gap)
            else:
                objs.pop(n)
            out.append(f"{kind}:{n}")
    return out


def _own_voxels(world_cfg: dict) -> dict:
    """The world dict with each voxel grid's feature tensor cloned. cuRobo v0.9 keeps the caller's feature
    tensor as its voxel cache's storage (VoxelGrid -> collision cache, same data_ptr); update_world then
    clears the cache in place (every voxel -max_esdf_distance = inside) and copies the 'new' features from
    that same storage: the whole grid reads as obstacle, every state 'in collision', in this planner and
    in any later one built from the same tensor. A fresh copy per load keeps the caller's tensor intact."""
    if not world_cfg.get("voxel"):
        return world_cfg
    w = dict(world_cfg)
    w["voxel"] = {n: {**v, "feature_tensor": v["feature_tensor"].clone()} if "feature_tensor" in v else v
                  for n, v in world_cfg["voxel"].items()}
    return w


class Planner:
    """cuRobo v0.9 (Apache-2.0; the v2 rewrite: curobo.motion_planner.MotionPlanner) for one robot config +
    world: MotionPlannerCfg.create(robot dict, scene dict) -> warmup -> plan_cspace (joint-space goal).

    act_dist: the world gap a plan must keep to count as a success (metrics rollout, see _metrics);
    opt_act: the optimiser's collision activation distance (> act_dist, so TrajOpt pushes past the gap)."""

    def __init__(self, robot_cfg: dict, world_cfg: dict, dt: float, act_dist: float, opt_act: float,
                 urdf_dir: Path, graph: str = "prm", max_attempts: int = 4, graph_attempt: int = 1,
                 finetune: int = 1, **cfg_kw):
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg

        _patch_curobo()
        self.dt, self.max_attempts, self.graph_attempt, self.finetune = dt, max_attempts, graph_attempt, finetune
        rc = v2_robot_cfg(robot_cfg, urdf_dir)
        # room for the next legs' worlds (update_world: the item back, other locked links) without a new planner
        cache = {k: len(world_cfg.get(k) or {}) + 16 for k in ("cuboid", "mesh", "cylinder", "capsule")}
        m = _metrics(act_dist)
        # self-collision only if some pair of the robot's collision links is checked (with the locked links as
        # world meshes, the planned arm vs its own gripper is all that's left, and the gate never checks it)
        kin = rc["robot_cfg"]["kinematics"]
        links, ign = kin["collision_link_names"], kin.get("self_collision_ignore") or {}
        self.self_pairs = sum(1 for i, x in enumerate(links) for y in links[i + 1:]
                              if y not in ign.get(x, []) and x not in ign.get(y, []))
        if not self.self_pairs:
            m["rollout"]["constraint_cfg"].pop("self_collision_cfg", None)
        cfg = MotionPlannerCfg.create(robot=rc, scene_model=_own_voxels(world_cfg), collision_cache=cache or None,
                                      self_collision_check=self.self_pairs > 0,
                                      interpolation_dt=dt, optimizer_collision_activation_distance=opt_act,
                                      metrics_rollout=m, graph_planner_rollout=m, graph_planner_algorithm=graph,
                                      use_cuda_graph=True, **cfg_kw)
        self.mp = MotionPlanner(cfg)
        self.mp.warmup(enable_graph=True, num_warmup_iterations=3)
        self.last_split = None
        tc = self.mp.trajopt_solver.config
        self.trajopt_budget = {"initial_max_iters": getattr(tc, "initial_max_iters", None),
                               "initial_check_interval": getattr(tc, "initial_check_interval", None),
                               "num_seeds": getattr(tc, "num_seeds", None)}
        self.joint_names = list(self.mp.joint_names)
        self.api = "v0.9 MotionPlanner.plan_cspace"

    def update_world(self, world_cfg: dict) -> float:
        """Swap the world (same robot, same warm planner and CUDA graphs: MotionPlanner.update_world). ms."""
        import torch
        from curobo._src.geom.types import SceneCfg

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        self.mp.update_world(SceneCfg.create(_own_voxels(world_cfg)))
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1e3

    def plan(self, start, goal):
        """(ok, [[q...]...] sampled at dt, solve ms, info)."""
        import torch
        from curobo.types import JointState

        s = JointState.from_position(torch.tensor([start], device="cuda", dtype=torch.float32), joint_names=self.joint_names)
        g = JointState.from_position(torch.tensor([goal], device="cuda", dtype=torch.float32), joint_names=self.joint_names)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if self.graph_attempt == -2:
            ga = "mix"
            res, attempts = self._plan_mixed(g, s)
        else:
            ga = self.graph_attempt if self.graph_attempt >= 0 else self._auto_graph_attempt(s.position, g.position)
            res = self.mp.plan_cspace(g, s, max_attempts=self.max_attempts, enable_graph_attempt=ga,
                                      finetune_attempts=self.finetune)
            attempts = getattr(self.mp, "_last_planning_attempts", None)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1e3  # (auto's line check / mix's graph search included)
        ok = bool(res is not None and res.success.any().item())
        q, dt = [], self.dt
        if ok:
            tr = res.get_interpolated_plan()
            P = tr.position
            while P.ndim > 2:
                P = P[0]
            q = P.cpu().numpy().tolist()
            if tr.dt is not None:
                dt = float(tr.dt.reshape(-1)[0].item())
        info = {"source": getattr(res, "trajectory_source", None) if res is not None else None,
                "attempts": attempts, "dt": dt, "graph_attempt": ga,
                "split": self.last_split if ga == "mix" else None}
        return ok, q, ms, info

    def _plan_mixed(self, g, s):
        """--graph-attempt -2: one TrajOpt attempt whose seeds are mixed, seed 0 the straight joint-space line
        and the others graph (PRM) paths, so TrajOpt stops as soon as either kind meets the gap; if it fails,
        plan_cspace's own attempts (graph seeds) for the rest. Built from plan_cspace's pieces (v0.9.0)."""
        import torch
        from curobo._src.motion.motion_planner import _fit_linear_seed_trajectories

        mp = self.mp
        mp._reset_graph_telemetry()
        ns = mp.trajopt_solver.config.num_seeds
        gc = g.position.view(1, 1, -1).repeat(1, ns, 1)
        seed = _fit_linear_seed_trajectories(s.clone(), gc, mp.trajopt_solver.action_horizon,
                                             getattr(mp, "graph_seed_fitter", None))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        gs = mp._get_graph_seed_trajectories(s.clone(), gc) if (mp.graph_planner is not None and ns > 1) else None
        if gs is not None:
            seed = seed.clone()
            seed[:, 1:] = gs[:, 1:]
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        res = mp.trajopt_solver.solve_cspace(g, s.clone(), seed_traj=seed, finetune_attempts=self.finetune,
                                             finetune_dt_scale=0.6)
        torch.cuda.synchronize()
        self.last_split = {"graph_ms": round((t1 - t0) * 1e3, 1), "trajopt_ms": round((time.perf_counter() - t1) * 1e3, 1),
                           "initial_iters": getattr(res, "debug_info", {}).get("initial_iterations") if res is not None else None}
        if res is not None and torch.count_nonzero(res.success) > 0:
            res.trajectory_source = "trajopt"
            return res, 1
        if self.max_attempts <= 1:
            return res, 1
        res = mp.plan_cspace(g, s, max_attempts=self.max_attempts - 1, enable_graph_attempt=0,
                             finetune_attempts=self.finetune)
        return res, 1 + (getattr(mp, "_last_planning_attempts", 0) or 0)

    def _auto_graph_attempt(self, s, g, n: int = 32) -> int:
        """--graph-attempt -1: graph seeds first (0) when the straight joint-space line from start to goal
        leaves cuRobo's gap somewhere in between (graph planner's feasibility check, the same 20 mm metric),
        else linear seeds first (1). Linear first too when the start or goal itself reads infeasible: the
        graph planner refuses those, and TrajOpt is the only attempt that can work."""
        import torch

        a = torch.linspace(0.0, 1.0, n, device=s.device, dtype=s.dtype)[:, None]
        X = s.reshape(1, -1) * (1 - a) + g.reshape(1, -1) * a
        ok = self.mp.graph_planner.check_samples_feasibility(X)
        if not (bool(ok[0]) and bool(ok[-1])):
            return 1
        return 1 if bool(ok.all()) else 0


def cmd_plan(a) -> None:
    import numpy as np
    import yaml

    for d in sorted(Path(a.out).iterdir()):
        if not (d / "legs.json").exists() or (a.looks and d.name not in [x.replace("/", "__") for x in a.looks]):
            continue
        legs = json.loads((d / "legs.json").read_text())["legs"]
        world0 = yaml.safe_load((d / "world.yml").read_text())
        for kind in ("mesh",):
            for v in (world0.get(kind) or {}).values():
                v["file_path"] = str((d / v["file_path"]).resolve())
        planners, out = {}, []
        item = json.loads((d / "legs.json").read_text())["summary"]["item"]
        if a.dry_run:  # no cuRobo: the skills' own paths as the "plans" (checks export -> verify end to end)
            for leg in legs:
                sp = leg["skills_path"]
                out.append({"k": leg["k"], "stage": leg["stage"], "ok": True, "plan_ms": [0.0], "dt": None,
                            "t": sp["t"], "joint_names": sp["joint_names"], "q": sp["q"],
                            "skills_duration_s": leg["duration_s"]})
            (d / _pf(a)).write_text(json.dumps({"api": "dry-run (the skills' own paths)", "plans": out}))
            print(f"{d.name}: {len(out)} dry-run plans")
            continue
        vox = None
        if a.unseen == "voxel" and (d / "keepout.npz").exists():
            world0["cuboid"] = {n: v for n, v in (world0.get("cuboid") or {}).items() if not n.startswith("unseen_")}
            vox = unseen_voxel(d, a.act_dist, margin=a.unseen_margin)
            print(f"{d.name}: unseen space as an ESDF voxel grid {vox['_note']}", flush=True)
            vox.pop("_note")
        carried = False
        for leg in legs:
            names = leg["skills_path"]["joint_names"]
            start, goal = [leg["start"][j] for j in names], [leg["goal"][j] for j in names]
            dq = max(abs(g - s) for g, s in zip(goal, start))
            if a.hold_below is not None and dq <= a.hold_below:
                # (start == goal, e.g. "home" right after a retreat that ended at home: nothing to plan; the
                # hold is the plan -- our gate still checks it -- and it is left out of the plan times)
                out.append({"k": leg["k"], "stage": leg["stage"], "ok": True, "plan_ms": [], "ok_each": [True],
                            "attempts": [], "dt": a.dt, "source": "hold", "warm_s": 0.0, "world_ms": None,
                            "joint_names": names, "q": [start, goal], "skills_duration_s": leg["duration_s"]})
                print(f"  leg {leg['k']} {leg['stage']}: hold (max |goal - start| {dq:.2g} rad), no plan", flush=True)
                continue
            world = json.loads(json.dumps(world0))
            if vox is not None:
                world["voxel"] = {"unseen": vox}
            carried |= bool(leg["held"])
            if carried or leg["stage"] in ("pick:reach",):
                # once carried: out (held: our gate checks it carried rigidly; after: world.yml's copy is stale,
                # the look before the pick). The reach: shrunk by the world gap (_shrink_item: >= 0 mm from it)
                gone = _drop_item(world, item) if carried else _shrink_item(world, item, a.act_dist)
                if not gone:
                    raise ValueError(f"{d.name}: item {item} not found in world.yml")
            if a.locked_as_world:  # the links that don't move as exact world meshes, not fitted spheres
                wl = yaml.safe_load((d / leg["world_locked"]).read_text()) or {}
                for kind, objs in wl.items():
                    for v in objs.values():
                        if "file_path" in v:
                            v["file_path"] = str((d / v["file_path"]).resolve())
                    world.setdefault(kind, {}).update(objs)
            # one warm planner per robot config (gripper width; its locked joints): later legs on the same
            # robot swap the world in (update_world), as a planner service warmed at boot would
            held = leg["held"] if a.held else None
            key = leg["robot_cfg"] + (f"+{held['item']}" if held else "")
            world_ms = None
            if key in planners:
                world_ms = round(planners[key].update_world(world), 1)
            else:
                t0 = time.perf_counter()
                rc = yaml.safe_load((d / leg["robot_cfg"]).read_text())
                if a.fit:  # the grippers' spheres refitted (fewer / more), buffers = their new under-coverage
                    from roplay.sim.curobo_export import refit_spheres

                    p_mm, n_max = a.fit.split(":")
                    sp, buf = refit_spheres(d, float(p_mm) / 1e3, int(n_max))
                    kin = rc["robot_cfg"]["kinematics"]
                    kin["collision_spheres"].update(sp)
                    kin["collision_sphere_buffer"].update({k: round(float(v), 5) for k, v in buf.items()})
                if a.locked_as_world:
                    kin = rc["robot_cfg"]["kinematics"]
                    mv = tuple(leg["moving_links"])
                    # (the shoulder, arm links 1-2, sits on the torso: the gate checks it against the world only
                    # (gate._SHOULDER); cuRobo can't exempt it from the locked links alone, so it is left to the gate)
                    keep = lambda n: n.startswith(mv) and not n.startswith(SHOULDER)  # noqa: E731
                    kin["collision_link_names"] = [n for n in kin["collision_link_names"] if keep(n)]
                    kin["collision_spheres"] = {n: v for n, v in kin["collision_spheres"].items() if keep(n)}
                if held:  # the held item carried with its hand link, covered and shrunk by the gap
                    from roplay.sim.curobo_export import held_item_spheres

                    kin = rc["robot_cfg"]["kinematics"]
                    hs = held_item_spheres(held, a.act_dist)
                    kin["collision_spheres"][held["link"]] = list(kin["collision_spheres"].get(held["link"], [])) + hs
                    if held["link"] not in kin["collision_link_names"]:
                        kin["collision_link_names"].append(held["link"])
                    print(f"  held {held['item']}: {len(hs)} spheres on {held['link']}", flush=True)
                kw = {"num_trajopt_seeds": a.trajopt_seeds} if a.trajopt_seeds else {}
                planners[key] = Planner(rc, world, a.dt, a.act_dist, a.opt_act, Path(a.out) / "_urdf", graph=a.graph,
                                        max_attempts=a.attempts, graph_attempt=a.graph_attempt,
                                        finetune=a.finetune, **kw)
                planners[key].warm_s = round(time.perf_counter() - t0, 1)
                print(f"{d.name}: planner {key} warm in {planners[key].warm_s:.1f} s ({planners[key].api}) "
                      f"trajopt {planners[key].trajopt_budget}", flush=True)
            p = planners[key]
            assert names == p.joint_names, (names, p.joint_names)
            times, oks, q, info, atts, gas, splits = [], [], [], {}, [], [], []
            for _ in range(a.repeats):
                ok, qq, ms, inf = p.plan(start, goal)
                times.append(ms)
                oks.append(ok)
                atts.append(inf.get("attempts"))
                gas.append(inf.get("graph_attempt"))
                splits.append(inf.get("split"))
                if ok or not q:
                    q, info = qq, inf
            ok = any(oks)  # (a success's trajectory is kept; ok_each: how many of the repeats succeeded)
            out.append({"k": leg["k"], "stage": leg["stage"], "ok": ok, "plan_ms": times, "ok_each": oks, "attempts": atts,
                        "graph_attempt_each": gas, "split_each": splits if any(splits) else None,
                        "dt": info.get("dt", a.dt), "source": info.get("source"),
                        "warm_s": p.warm_s if world_ms is None else 0.0, "world_ms": world_ms,
                        "joint_names": names, "q": q, "skills_duration_s": leg["duration_s"]})
            print(f"  leg {leg['k']} {leg['stage']}: {'ok' if ok else 'FAILED'} ({sum(oks)}/{len(oks)}) first {times[0]:.1f} ms, "
                  f"warm median {np.median(times[1:] or times):.1f} ms p95 {np.percentile(times[1:] or times, 95):.1f} ms, "
                  f"{len(q)} samples ({info.get('source')})"
                  + (f" last split {splits[-1]} attempts {atts[-1]}" if splits[-1] else ""), flush=True)
        (d / _pf(a)).write_text(json.dumps({"api": next(iter(planners.values())).api if planners else None,
                                                  "act_dist": a.act_dist, "opt_act": a.opt_act, "graph": a.graph,
                                                  "fit": a.fit, "trajopt_seeds": a.trajopt_seeds, "unseen": a.unseen,
                                                  "attempts": a.attempts, "graph_attempt": a.graph_attempt,
                                                  "finetune": a.finetune,
                                                  "hold_below": a.hold_below, "held": a.held,
                                                  "plans": out}))
        del planners
        import gc

        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except ImportError:
            pass


# --- verify (CPU) -------------------------------------------------------------------------------------------
def cmd_verify(a) -> None:
    import numpy as np

    from roplay.embodiment.profile import load_profile
    from roplay.robot.safety import position_violations
    from roplay.sim.gate_traj import TrajectoryGate
    from roplay.sim.rehearse import _keepout
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import load, to_scene

    P = load_profile("agibot_g2_omnipicker")
    cap = P.control.max_joint_vel_rad_s
    rows, today_ok, curobo_ok, n_legs, times = [], 0, 0, 0, []
    looks = {}
    for d in sorted(Path(a.out).iterdir()):
        if not (d / _pf(a)).exists() or (a.looks and d.name not in [x.replace("/", "__") for x in a.looks]):
            continue
        L = json.loads((d / "legs.json").read_text())
        plans = {p["k"]: p for p in json.loads((d / _pf(a)).read_text())["plans"]}
        s = L["summary"]
        meas = load(s["scene"])
        r = SimRobot(scene=to_scene(meas), start_joints=s["start_joints"], sensor_noise=False)
        ko = _keepout(meas, r)
        tg = TrajectoryGate(r.m, item=s["item"], keepout=ko, start_qpos=np.array(L["start_qpos"]))
        look_ok = True
        for leg in L["legs"]:
            p = plans.get(leg["k"])
            n_legs += 1
            today_ok += bool(leg["skills_gate"]["ok"])
            SQ = np.array(leg["skills_path"]["q"])
            row = {"look": d.name, "k": leg["k"], "stage": leg["stage"], "today_gate_ok": leg["skills_gate"]["ok"],
                   "curobo_ok": bool(p and p["ok"]), "skills_duration_s": leg["duration_s"],
                   "skills_path_rad": round(float(np.abs(np.diff(SQ, axis=0)).sum()), 3) if len(SQ) > 1 else 0.0,
                   "skills_servo_refuses": sorted({v.split("=")[0] for q in SQ for v in position_violations(
                       P, dict(zip(leg["skills_path"]["joint_names"], map(float, q))))}) or None}
            if p and p.get("source") == "hold":
                row.update(hold=True, ok_each="hold")
            elif p:
                pm = p["plan_ms"]
                row.update(plan_first_ms=round(pm[0], 1), plan_p50_ms=round(float(np.median(pm[1:] or pm)), 1),
                           plan_p95_ms=round(float(np.percentile(pm[1:] or pm, 95)), 1), warm_s=p.get("warm_s"),
                           ok_each=f"{sum(p.get('ok_each', [p['ok']]))}/{len(p.get('ok_each', [p['ok']]))}",
                           attempts=sorted({x for x in p.get("attempts") or [] if x is not None}) or None,
                           world_ms=p.get("world_ms"))
            if p and p["ok"]:
                curobo_ok += 1
                times += p["plan_ms"][1:] or p["plan_ms"]  # (the first after warm-up aside)
                names = p["joint_names"]
                ts = p.get("t") or [k * p["dt"] for k in range(len(p["q"]))]
                st = leg["skills_path"]["stage"]
                samples = [(t, dict(zip(names, q)), st[min(k, len(st) - 1)] if p.get("t") else st[0])
                           for k, (t, q) in enumerate(zip(ts, p["q"]))]
                held = (leg["held"]["item"], leg["held"]["arm"]) if leg["held"] else None
                chk = tg.check_leg(np.array(leg["qpos0"]), samples, held=held, phase=leg["phase"])
                Q, T = np.array(p["q"]), np.array(ts)
                dT = np.maximum(np.diff(T), 1e-9)
                vmax = float((np.abs(np.diff(Q, axis=0)).max(1) / dT).max()) if len(Q) > 1 else 0.0
                # what the servo would refuse (roplay.robot.safety: safe ranges, the wrist |a|+|b| rule), per sample
                sv = sorted({v.split("=")[0] for q in p["q"] for v in position_violations(P, dict(zip(names, q)))})
                row.update(servo_refuses=sv or None)
                row.update(gate_ok=chk["ok"], violations=chk["violations"][:3], vmax_rad_s=round(vmax, 3),
                           over_cap=vmax > cap + 1e-3, duration_s=round(float(T[-1] - T[0]), 2),
                           path_rad=round(float(np.abs(np.diff(Q, axis=0)).sum()), 3) if len(Q) > 1 else 0.0,
                           min_world_m=_mins(chk["min_world_m"]), min_self_m=_mins(chk["min_self_m"]),
                           min_unseen_m=_mins(chk["min_unseen_m"]))
            look_ok &= bool(row.get("gate_ok"))
            rows.append(row)
        looks[d.name] = {"today_rehearsal_ok": s["rehearsal_ok"], "curobo_all_legs_pass_gate": look_ok}
    passed = [r for r in rows if r.get("gate_ok")]
    p95 = float(np.percentile(times, 95)) if times else None
    spec = {
        "success": {"today_legs_pass_gate": today_ok, "curobo_legs_planned": curobo_ok,
                    "curobo_legs_pass_gate": len(passed), "legs": n_legs,
                    "holds_not_planned": sum(bool(r.get("hold")) for r in rows),
                    "PASS": len(passed) >= today_ok and all(v["curobo_all_legs_pass_gate"] for v in looks.values()
                                                            if v["today_rehearsal_ok"])},
        "gate_pass_rate": {"value": round(len(passed) / curobo_ok, 3) if curobo_ok else None,
                           "min": SPEC["gate_pass_rate_min"],
                           "PASS": bool(curobo_ok) and len(passed) / curobo_ok >= SPEC["gate_pass_rate_min"]},
        "p95_plan_ms": {"value": round(p95, 1) if p95 is not None else None, "p50": round(float(np.median(times)), 1) if times else None,
                        "max": SPEC["p95_plan_ms_max"], "PASS": p95 is not None and p95 < SPEC["p95_plan_ms_max"]},
        "speed_cap": {"over_cap_legs": sum(bool(r.get("over_cap")) for r in rows), "cap_rad_s": cap,
                      "note": "info: the real run re-times to the cap anyway (timing.py / TOPP-RA)"},
        "servo_rules": {"legs_the_servo_would_refuse": sum(bool(r.get("servo_refuses")) for r in rows),
                        "todays_legs_the_servo_would_refuse": sum(bool(r.get("skills_servo_refuses")) for r in rows),
                        "note": "info: roplay.robot.safety.position_violations on every plan sample (safe ranges, "
                                "sum_abs_max wrist rule); our gate checks clearance only"},
        "looks": looks}
    spec["PASS"] = all(spec[k]["PASS"] for k in ("success", "gate_pass_rate", "p95_plan_ms"))
    spec["planned_with"] = {d.name: {k: v for k, v in json.loads((d / _pf(a)).read_text()).items() if k != "plans"}
                            for d in sorted(Path(a.out).iterdir()) if (d / _pf(a)).exists()}
    Path(a.out, _pf(a, "spec")).write_text(json.dumps({"spec": spec, "legs": rows}, indent=1, default=str))
    print(json.dumps(spec, indent=1, default=str))


def cmd_table(a) -> None:
    """Markdown table of spec_<tag>.json (one row per leg) for the results doc."""
    z = json.loads(Path(a.out, _pf(a, "spec")).read_text())

    def f(v, nd=1):
        return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))

    if a.by_look:  # one row per look: legs, gate verdicts, plan times, path / duration vs today's
        import numpy as np

        print("| look | today | legs (today pass) | cuRobo planned | pass our gate | worst p50 ms | worst p95 ms "
              "| path / today's | duration / today's | failures |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        looks = {}
        for r in z["legs"]:
            looks.setdefault(r["look"], []).append(r)
        for name, v in z["spec"]["looks"].items():
            R = looks.get(name, [])
            okr = [r for r in R if r.get("gate_ok")]
            pr = sum(r["path_rad"] for r in okr) / max(1e-9, sum(r["skills_path_rad"] for r in okr)) if okr else None
            dr = sum(r["duration_s"] for r in okr) / max(1e-9, sum(r["skills_duration_s"] for r in okr)) if okr else None
            p50 = max((r["plan_p50_ms"] for r in R if r.get("plan_p50_ms") is not None), default=None)
            p95 = max((r["plan_p95_ms"] for r in R if r.get("plan_p95_ms") is not None), default=None)
            bad = [f"{r['k']} {r['stage']}: " + ("not planned" if not r["curobo_ok"] else "gate " + "; ".join(map(str, r["violations"]))[:60])
                   for r in R if not r.get("gate_ok")]
            print(f"| {name} | {'pass' if v['today_rehearsal_ok'] else 'FAIL'} | {len(R)} ({sum(bool(r['today_gate_ok']) for r in R)}) "
                  f"| {sum(bool(r['curobo_ok']) for r in R)} | {len(okr)} | {f(p50)} | {f(p95)} | {f(pr, 2)} | {f(dr, 2)} "
                  f"| {'; '.join(bad) or '-'} |")
        T = [r for r in z["legs"] if r.get("gate_ok")]
        if T:
            print(f"\nall legs passing our gate: path {sum(r['path_rad'] for r in T) / sum(r['skills_path_rad'] for r in T):.3f} "
                  f"x today's, duration {sum(r['duration_s'] for r in T) / sum(r['skills_duration_s'] for r in T):.3f} x today's; "
                  f"per-leg p95 > 100 ms: {sum((r.get('plan_p95_ms') or 0) > 100 for r in z['legs'])} of "
                  f"{sum(r.get('plan_p95_ms') is not None for r in z['legs'])} planned legs")
        s = z["spec"]
        print(f"\nsuccess {s['success']}\ngate pass rate {s['gate_pass_rate']}\nplan time {s['p95_plan_ms']}\nPASS {s['PASS']}"
              f"\nservo rules {s.get('servo_rules')}")
        return
    print("| look | leg | today gate | cuRobo ok | first ms | p50 ms | p95 ms | our gate | path rad (today) "
          "| duration s (today) | min world mm |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in z["legs"]:
        mw = r.get("min_world_m")
        print(f"| {r['look']} | {r['k']} {r['stage']} | {'pass' if r['today_gate_ok'] else 'FAIL'} "
              f"| {r.get('ok_each') or ('yes' if r['curobo_ok'] else 'no')} | {f(r.get('plan_first_ms'), 0)} "
              f"| {f(r.get('plan_p50_ms'))} | {f(r.get('plan_p95_ms'))} "
              f"| {'-' if 'gate_ok' not in r else ('pass' if r['gate_ok'] else 'FAIL: ' + '; '.join(map(str, r['violations']))[:80])} "
              f"| {f(r.get('path_rad'), 2)} ({f(r['skills_path_rad'], 2)}) "
              f"| {f(r.get('duration_s'), 2)} ({f(r['skills_duration_s'], 2)}) "
              f"| {f(mw[0] * 1e3 if mw and mw[0] is not None else None)} |")
    s = z["spec"]
    print(f"\nsuccess {s['success']}\ngate pass rate {s['gate_pass_rate']}\nplan time {s['p95_plan_ms']}\nPASS {s['PASS']}"
          f"\nservo rules {s.get('servo_rules')}")
    bad = [f"{r['look']} {r['k']}: {r.get('servo_refuses')}" for r in z["legs"] if r.get("servo_refuses")]
    if bad:
        print("servo would refuse:", "; ".join(bad))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("export", "relock", "plan", "verify", "table"))
    ap.add_argument("--erode", type=float, default=None,
                    help="relock: m the locked links' hulls shrink by (default REHEARSE_GAP - SELF_GAP; 0 = as the twin)")
    ap.add_argument("--out", default=str(ROOT / "out" / "curobo"))
    ap.add_argument("--looks", nargs="*")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--dt", type=float, default=0.01, help="s between plan samples (the servo's 100 Hz)")
    ap.add_argument("--act-dist", type=float, default=0.02,
                    help="m: the world gap a cuRobo plan must keep to succeed (its metrics rollout; = REHEARSE_GAP)")
    ap.add_argument("--opt-act", type=float, default=0.03, help="m: cuRobo's optimiser collision activation distance")
    ap.add_argument("--graph", default="prm", choices=("prm", "rrt"), help="cuRobo's graph planner (seeds)")
    ap.add_argument("--unseen", default="voxel", choices=("voxel", "cuboids"),
                    help="unseen space as one ESDF voxel grid (default) or as the merged cuboids in world.yml")
    ap.add_argument("--unseen-margin", type=float, default=0.008, help="m cuRobo keeps from unseen space (voxel)")
    ap.add_argument("--looks-file", default=None, help="export: looks.json of scripts/curobo_random_looks.py")
    ap.add_argument("--skip-done", action="store_true", help="export: skip looks already exported")
    ap.add_argument("--tag", default=None, help="plan / verify: plans_<tag>.json, spec_<tag>.json")
    ap.add_argument("--fit", default=None, help="plan: refit the grippers' spheres, 'PROTRUDE_MM:MAX_PER_LINK' (e.g. 20:16)")
    ap.add_argument("--trajopt-seeds", type=int, default=None, help="plan: cuRobo's num_trajopt_seeds (default: its 4)")
    ap.add_argument("--attempts", type=int, default=4, help="plan: plan_cspace max_attempts")
    ap.add_argument("--graph-attempt", type=int, default=1,
                    help="plan: plan_cspace enable_graph_attempt (0: graph seeds from the first attempt; 1: linear "
                         "first; -1: auto per plan, graph first if the straight joint-space line leaves the gap; "
                         "-2: mixed, one attempt with a linear seed and graph seeds together, then graph attempts)")
    ap.add_argument("--finetune", type=int, default=1,
                    help="plan: TrajOpt finetune_attempts (extra 25-iteration refinement passes; v0.9 default 1)")
    ap.add_argument("--by-look", action="store_true", help="table: one row per look instead of per leg")
    ap.add_argument("--held", action="store_true",
                    help="plan: the held item in cuRobo's model, as spheres on the hand link covering it, shrunk by "
                         "the gap (curobo_export.held_item_spheres); default: left out (our gate checks it)")
    ap.add_argument("--hold-below", type=float, default=None,
                    help="plan: rad; a leg whose goal is this close to its start (every joint) is a hold, not planned "
                         "(left out of the plan times; our gate still checks it). Default: every leg planned")
    ap.add_argument("--dry-run", action="store_true", help="plan: no cuRobo, the skills' own paths as the plans")
    ap.add_argument("--spheres-for-locked", dest="locked_as_world", action="store_false",
                    help="check the torso / head / other arm by their fitted spheres (self-collision) instead of "
                         "as exact world meshes (default: world meshes, the planned arm's spheres only)")
    a = ap.parse_args()
    {"export": cmd_export, "relock": cmd_relock, "plan": cmd_plan, "verify": cmd_verify, "table": cmd_table}[a.step](a)


if __name__ == "__main__":
    main()
