"""cuRobo v0.9 (Apache-2.0) planning pieces shared by the 5090 bench (scripts/curobo_5090_bench.py) and the
planner service (roplay.sim.curobo_service): the robot config in v0.9's schema, the world items' handling,
the unseen-space ESDF, the v0.9 workarounds, and `Planner` (one warm MotionPlanner, r6m seeding).

Nothing here imports torch / cuRobo at module level: the CPU-only helpers (`shrink_item`, `drop_item`,
`unseen_esdf_np`) work without CUDA; `Planner` and the tensor helpers import cuRobo when called.
docs/research/landscape/curobo_5090_results.md section 2 explains each workaround.
"""

from __future__ import annotations

import copy
import hashlib
import math
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Optional

import numpy as np


# --- robot config -------------------------------------------------------------------------------------------
def v2_robot_cfg(rc: dict, urdf_dir: Path) -> dict:
    """The export's robot_cfg (v1 schema: ee_link, cspace retract_config / position_limits /
    velocity_limits, mimic joints locked) -> cuRobo v0.9's (tool_frames, cspace default_joint_position;
    joint limits are read from the URDF only, and a mimic joint may not be locked). So a URDF copy is
    written with the planned joints' limits = the profile's safe ranges and velocity = the 0.3 rad/s cap,
    and the <mimic> tags removed: every finger joint of the OmniPicker linkage then is an ordinary joint,
    locked at the export's value (the twin's own polynomial JOINT equalities), not cuRobo's linear mimic."""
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
    urdf_dir = Path(urdf_dir)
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
    extra = {k: v.get("parent_link_name") for k, v in (kin.get("extra_links") or {}).items()}
    need = set()
    for ln in list(kin["collision_link_names"]) + kin["tool_frames"]:
        ln = extra.get(ln, ln)
        while ln in parent and ln != kin["base_link"]:
            p, jn = parent[ln]
            need.add(jn)
            ln = p
    kin["lock_joints"] = {k: v for k, v in kin["lock_joints"].items() if k in need}
    cs["default_joint_position"] = cs.pop("retract_config")
    cs.pop("velocity_scale", None)
    return rc


def metrics_cfg(world_gap: float) -> dict:
    """cuRobo's metrics rollout (what decides a plan's success) with the world gap as its scene-collision
    activation distance: a plan is only a success if every robot sphere keeps world_gap from the world
    (cuRobo's default is 0: no penetration)."""
    import yaml
    from curobo.content import get_task_configs_path

    m = yaml.safe_load((Path(get_task_configs_path()) / "metrics_base.yml").read_text())
    m["rollout"]["constraint_cfg"]["scene_collision_cfg"]["activation_distance"] = float(world_gap)
    return m


def patch_curobo() -> None:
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


# --- the item in the world ----------------------------------------------------------------------------------
def drop_item(world: dict, item: str) -> list:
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


def shrink_item(world: dict, item: str, gap: float) -> list:
    """The item being reached for, shrunk so that every point of it lies within `gap` of the shrunk shape
    (directed Hausdorff <= gap). cuRobo then keeps `gap` from the shrunk item = at least 0 mm from the real
    one: what the gate asks of the hand on the item it's after (may come close, not push into it). Cuboid:
    each face in by gap/sqrt(3) (corner: sqrt(3) * that); cylinder / capsule: radius and half-height in by
    gap/sqrt(2); at least 1 mm of each half-size kept (less shrink: still within gap). Other kinds: dropped.
    Returns the names changed."""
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


# --- unseen space -------------------------------------------------------------------------------------------
def unseen_esdf_np(unseen: np.ndarray, res: float, world_gap: float, margin: float = 0.008, up: int = 2,
                   dims_cells: Optional[List[int]] = None, fast_inside: bool = False) -> np.ndarray:
    """Unseen space (the keepout grid: True = nobody saw it) as the ESDF cuRobo reads, float32 (m).

    The gate's rule for unseen space is "no entry" (UNSEEN_GAP 0) while cuRobo holds every obstacle to the
    one world gap, so the signed distance to the unseen cells' union (negative inside; each cell split into
    `up`^3 sub-cells for a finer distance) is shifted up by world_gap - margin: a robot sphere then keeps
    `margin` from unseen space instead of world_gap (margin: the grid's distance error and the
    interpolation). dims_cells: pad (with free space) to this many sub-cells per axis, from the grid's low
    corner (a planner's voxel cache has fixed dims). fast_inside: the depth inside unseen space by the
    chessboard distance (<= the Euclidean one: same sign and zero crossing, a shallower pull out; ~0.4 s
    less on a 1 cm grid); the distance outside, the one the gap is read from, stays the exact EDT."""
    from scipy import ndimage

    U = unseen.astype(bool)
    if up > 1:
        U = U.repeat(up, 0).repeat(up, 1).repeat(up, 2)
    r = res / up
    if dims_cells is not None:
        P = np.zeros(dims_cells, bool)
        n = [min(a, b) for a, b in zip(U.shape, dims_cells)]
        P[:n[0], :n[1], :n[2]] = U[:n[0], :n[1], :n[2]]
        U = P
    if U.any():
        inside = (ndimage.distance_transform_cdt(U, "chessboard") if fast_inside
                  else ndimage.distance_transform_edt(U)).astype(np.float32)
        outside = ndimage.distance_transform_edt(~U).astype(np.float32)
        sdf = np.where(U, -(inside * r - r / 2), outside * r - r / 2)
    else:
        sdf = np.full(U.shape, 10.0, np.float32)
    return (sdf + (world_gap - margin)).astype(np.float32)


def unseen_voxel_world(sdf: np.ndarray, voxel_size: float, pose: List[float]) -> dict:
    """A cuRobo voxel world entry from an ESDF (unseen_esdf_np) and its centre pose in the planner's base
    frame ([x, y, z, qw, qx, qy, qz]). Needs CUDA."""
    import torch

    feat = torch.tensor(sdf, dtype=torch.float16, device="cuda").reshape(-1)
    return {"dims": [float(n * voxel_size) for n in sdf.shape], "voxel_size": float(voxel_size),
            "feature_tensor": feat, "pose": [float(x) for x in pose]}


def own_voxels(world_cfg: dict) -> dict:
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


# --- the planner --------------------------------------------------------------------------------------------
class Planner:
    """cuRobo v0.9 (Apache-2.0; the v2 rewrite: curobo.motion_planner.MotionPlanner) for one robot config +
    world: MotionPlannerCfg.create(robot dict, scene dict) -> warmup -> plan_cspace (joint-space goal).

    act_dist: the world gap a plan must keep to count as a success (metrics rollout, see metrics_cfg);
    opt_act: the optimiser's collision activation distance (> act_dist, so TrajOpt pushes past the gap).
    rc_v2: the robot config already in v0.9's schema (v2_robot_cfg done); else it is converted here.
    cache: the world's collision cache sizes (default: this world's counts + 16 of each)."""

    def __init__(self, robot_cfg: dict, world_cfg: dict, dt: float, act_dist: float, opt_act: float,
                 urdf_dir: Path, graph: str = "prm", max_attempts: int = 4, graph_attempt: int = 1,
                 finetune: int = 1, rc_v2: bool = False, cache: Optional[dict] = None, warmup_iters: int = 3,
                 **cfg_kw):
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg

        patch_curobo()
        self.dt, self.max_attempts, self.graph_attempt, self.finetune = dt, max_attempts, graph_attempt, finetune
        rc = robot_cfg if rc_v2 else v2_robot_cfg(robot_cfg, urdf_dir)
        # room for the next legs' worlds (update_world: the item back, other locked links) without a new planner
        if cache is None:
            cache = {k: len(world_cfg.get(k) or {}) + 16 for k in ("cuboid", "mesh", "cylinder", "capsule")}
        m = metrics_cfg(act_dist)
        # self-collision only if some pair of the robot's collision links is checked (with the locked links as
        # world meshes, the planned arm vs its own gripper is all that's left, and the gate never checks it)
        kin = rc["robot_cfg"]["kinematics"]
        links, ign = kin["collision_link_names"], kin.get("self_collision_ignore") or {}
        self.self_pairs = sum(1 for i, x in enumerate(links) for y in links[i + 1:]
                              if y not in ign.get(x, []) and x not in ign.get(y, []))
        if not self.self_pairs:
            m["rollout"]["constraint_cfg"].pop("self_collision_cfg", None)
        cfg = MotionPlannerCfg.create(robot=rc, scene_model=own_voxels(world_cfg), collision_cache=cache or None,
                                      self_collision_check=self.self_pairs > 0,
                                      interpolation_dt=dt, optimizer_collision_activation_distance=opt_act,
                                      metrics_rollout=m, graph_planner_rollout=m, graph_planner_algorithm=graph,
                                      use_cuda_graph=True, **cfg_kw)
        self.mp = MotionPlanner(cfg)
        self.mp.warmup(enable_graph=True, num_warmup_iterations=warmup_iters)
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
        self.mp.update_world(SceneCfg.create(own_voxels(world_cfg)))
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
        elif self.graph_attempt == -3:
            ga = "lin+mix"
            res, attempts = self._plan_linear_then_mixed(g, s)
        else:
            ga = self.graph_attempt if self.graph_attempt >= 0 else self._auto_graph_attempt(s.position, g.position)
            res = self.mp.plan_cspace(g, s, max_attempts=self.max_attempts, enable_graph_attempt=ga,
                                      finetune_attempts=self.finetune)
            attempts = getattr(self.mp, "_last_planning_attempts", None)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1e3  # (auto's line check / mix's graph search included)
        ok = bool(res is not None and res.success.any().item())
        q, dt, names = [], self.dt, None
        if ok:
            tr = res.get_interpolated_plan()
            P = tr.position
            while P.ndim > 2:
                P = P[0]
            q = P.cpu().numpy().tolist()
            names = list(getattr(tr, "joint_names", None) or []) or None  # (v0.9: the locked joints come along)
            if tr.dt is not None:
                dt = float(tr.dt.reshape(-1)[0].item())
        info = {"source": getattr(res, "trajectory_source", None) if res is not None else None,
                "attempts": attempts, "dt": dt, "graph_attempt": ga, "joint_names": names,
                "split": self.last_split if ga in ("mix", "lin+mix") else None}
        return ok, q, ms, info

    def _plan_linear_then_mixed(self, g, s):
        """graph_attempt -3: one TrajOpt attempt from straight joint-space lines only (its initial iteration
        cap, 50: ~15 ms), and only if that fails the mixed attempt (_plan_mixed: graph seeds next to the line).
        Every update_world empties the graph planner's roadmap, so a graph search costs 2-30 ms on every
        leg in a runtime (the bench's repeats on one world reused it); the easy legs skip it here."""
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
        res = mp.trajopt_solver.solve_cspace(g, s.clone(), seed_traj=seed, finetune_attempts=self.finetune,
                                             finetune_dt_scale=0.6)
        torch.cuda.synchronize()
        lin_ms = round((time.perf_counter() - t0) * 1e3, 1)
        if res is not None and torch.count_nonzero(res.success) > 0:
            res.trajectory_source = "trajopt-linear"
            self.last_split = {"linear_ms": lin_ms}
            return res, 1
        res, att = self._plan_mixed(g, s)
        self.last_split = {"linear_ms": lin_ms, **(self.last_split or {})}
        return res, 1 + att

    def _plan_mixed(self, g, s):
        """graph_attempt -2: one TrajOpt attempt whose seeds are mixed, seed 0 the straight joint-space line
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
        """graph_attempt -1: graph seeds first (0) when the straight joint-space line from start to goal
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


__all__: List[str] = ["Planner", "v2_robot_cfg", "metrics_cfg", "patch_curobo", "drop_item", "shrink_item",
                      "unseen_esdf_np", "unseen_voxel_world", "own_voxels"]
