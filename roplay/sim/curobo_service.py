"""cuRobo planner service: one long-lived GPU process, warm at start, that plans the rehearsal's free-space
legs, and the small client that plugs it into the split rehearsal (`rehearse(split=..., planner=...)`).

    # the service (its own process, the cuRobo venv, one GPU):
    python -m roplay.sim.curobo_service serve [--sock /tmp/roplay_curobo.sock] [--arms right left]
    # the rehearsal (any venv; the client needs only numpy + mujoco + this repo):
    from roplay.sim.curobo_service import CuroboLegs
    legs = CuroboLegs()                                  # connects to the service
    out = rehearse_grips(meas, item, joints, split=True, planner=legs)
    legs.records                                         # per leg: cuRobo's outcome, the gate's, the times

Per free-space leg (roplay.sim.split: reach, retreat, home; + the carry with split="carry"):
cuRobo plans start -> goal in joint space, our trajectory gate judges the plan (TrajectoryGate, the stepped
gate's rules and gaps), and if cuRobo fails or the gate refuses its plan, today's planner's leg (the skills'
own, already run kinematically) is checked instead (SplitRun's fallback: CuroboLegs.fallback). cuRobo never
replaces the gate. Without the service (not running, no CUDA, an error, a time-out) every leg is today's.

What the service keeps warm (docs/research/landscape/curobo_5090_results.md, "step 3"):
- one MotionPlanner per arm, built and warmed at start (CUDA graphs captured, the voxel world's first
  query done), configured close to the 5090 bench's r6m: 2 TrajOpt seeds, the gripper refit 15 mm / 24
  spheres per link, no finetune pass, 20 mm success gap; but seeded linear first (one 50-iteration TrajOpt
  from straight-line seeds, ~18 ms) and only if that fails the mixed linear + graph attempt (r6m's), because
  every new world resets the graph planner's roadmap (update_world -> reset_buffer), so r6m's mixed
  attempt pays a fresh PRM search (~30 ms) on every leg here (ServiceCfg.graph_attempt = -3);
- the world is updated in place when only poses change (same obstacles by name and kind, same meshes and
  voxel grid: enable_obstacle / update_obstacle_pose, ~0.1 ms), else rebuilt (update_world, ~50 ms);
- the planner's base is `arm_base_link` (the arms' mount on the torso), so the torso's pose is the
  world's business, not the robot model's: one planner serves every torso pose;
- the open hand's fingers are locked at the open command; any other finger state (the hand closed on
  an item, a half-open hand) moves the finger links' spheres in place (KinematicsParams.update_link_spheres,
  the same CUDA graphs): exact for a hand that doesn't open or close during the leg;
- the held item rides on the hand as gap-shrunk spheres (curobo_export.held_item_spheres) in an
  `attached_object` link's fixed slots; empty slots are radius -100 (off);
- the world per leg (MotionPlanner.update_world): what the gate checks at the leg's start state, in the
  arm base's frame: table, bin, seen obstacles, items (the one being reached for shrunk by the gap; the
  held one on the hand; after the carry it is left out, as in the bench), the locked links (torso, head,
  base, the other arm) as hulls eroded by 12 mm (curobo_export.erode_hull: cuRobo's 20 mm = the gate's
  8 mm self gap), unseen space as one 1 cm ESDF voxel grid of fixed dims (cached per look);
- meshes and voxel grids are sent once and cached by key (the client re-sends when told they're missing).

The wire: a Unix socket, each message a 4-byte big-endian length + JSON. Ops: ping, plan, put, stats,
shutdown. One thread per connection, one lock around the GPU (plans are served one at a time). Nothing
here moves hardware; the service only plans.

Where the hook sits: SplitRun asks the planner at a leg's end, after the skills planned (and kinematically
ran) the leg, so cuRobo adds its latency to the rehearsal and saves none of the skills' time; and the
recording (traj["cmd"]) keeps the skills' commands, so a real run still replays today's path. The point of
this step is the measurement (does cuRobo's leg pass our gate, how long it takes, how it compares).
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import struct
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SOCK = os.environ.get("ROPLAY_CUROBO_SOCK") or f"/tmp/roplay_curobo_{os.getuid()}.sock"
CACHE_DIR = Path(os.environ.get("ROPLAY_CUROBO_CACHE") or Path.home() / ".cache" / "roplay" / "curobo")
ATTACHED = "attached_object"
FINE = "+fine_tips"  # the planner id suffix of an arm's fine-fingertip twin (ServiceCfg.retry_tip_max)
SHOULDER_LINKS = (1, 2)  # arm links 1-2 sit on the torso: the gate checks them against the world only (left to it)


@dataclass
class ServiceCfg:
    act_dist: float = 0.02  # m: cuRobo's success gap (= REHEARSE_GAP)
    opt_act: float = 0.03  # m: the optimiser's collision activation (pushes past the gap)
    dt: float = 0.01  # s between plan samples (the servo's 100 Hz)
    trajopt_seeds: int = 2
    fit_protrude: float = 0.015  # the grippers' spheres: <= 15 mm proud, <= 24 per link (r6m)
    fit_max: int = 24
    tip_protrude: Optional[float] = None  # the fingertip links (outer / inner link4) fitted finer (step 3, item 3)
    tip_max: int = 24
    tip_step: float = 0.003  # m: the fit's grid step for the fingertip links (finer for more spheres)
    # a second warm planner per arm whose fingertip links (thin plates) are covered by this many spheres
    # (~6 mm proud instead of ~13): a leg whose start or goal the first planner finds in collision is planned
    # once more on it (step 3, item 3: 128 is where the bin-wall ends of rand_002 / rand_010 start to plan;
    # every plan on it is ~1.5x slower, so it is the retry, not the default). 0 = no retry planner.
    retry_tip_max: int = 128
    retry_tip_step: float = 0.002
    graph_attempt: int = -3  # linear seeds first, then mixed linear + graph seeds (r6m's) only if that fails
    finetune: int = 0
    max_attempts: int = 4
    held_slots: int = 64  # attached_object sphere slots
    held_cell: float = 0.035  # m: the held item's cover cells (grown until the spheres fit the slots)
    unseen_margin: float = 0.008
    unseen_up: int = 2  # the 2 cm keepout grid split into 1 cm cells
    voxel_dims_m: Tuple[float, float, float] = (2.6, 2.6, 1.58)  # the planner's voxel cache (fixed)
    erode: Optional[float] = None  # locked links' hull erosion (default REHEARSE_GAP - SELF_GAP)
    # step 4: a batched IK solver per arm (grip choice's reachability ranking); ik_batch 0 = none. Its cost is
    # the L-BFGS pass (fixed iterations) whenever a seed doesn't already solve every pose: 64 x 16 seeds x 80
    # iterations ~100 ms; 32 x 8 x 40 ~ see section 10
    ik_batch: int = 32
    ik_seeds: int = 8
    ik_iters: int = 40
    released_item: str = "drop"  # after the carry: "drop" (bench r6m) or "keep" (the item where it lies)
    cache_sizes: Dict[str, int] = field(default_factory=lambda: {"cuboid": 128, "mesh": 64, "cylinder": 16,
                                                                  "capsule": 64})

    def key(self) -> str:
        return hashlib.sha1(json.dumps(asdict(self), sort_keys=True, default=str).encode()).hexdigest()[:10]


# --- the wire -----------------------------------------------------------------------------------------------
def send_msg(sock: socket.socket, obj: Dict) -> None:
    b = json.dumps(obj, separators=(",", ":")).encode()
    sock.sendall(struct.pack(">I", len(b)) + b)


def recv_msg(sock: socket.socket) -> Optional[Dict]:
    def exact(n):
        buf = bytearray()
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                return None
            buf += chunk
        return bytes(buf)

    h = exact(4)
    if h is None:
        return None
    b = exact(struct.unpack(">I", h)[0])
    return None if b is None else json.loads(b)


# --- geometry helpers (both sides) --------------------------------------------------------------------------
def _side(arm: str) -> str:
    return "r" if arm == "right" else "l"


def moving_links(arm: str) -> Tuple[str, ...]:
    """The planned arm's links and its gripper (prefixes): what moves in a leg."""
    s = _side(arm)
    return tuple(f"arm_{s}_link{i}" for i in range(1, 8)) + (f"gripper_{s}_",)


def _T(pos, mat) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = np.asarray(mat, float).reshape(3, 3)
    T[:3, 3] = pos
    return T


def _pose7(T: np.ndarray) -> List[float]:
    import mujoco

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(T[:3, :3]).ravel())
    return [float(v) for v in (*T[:3, 3], *q)]


def _mesh_key(V: np.ndarray, F: np.ndarray) -> str:
    h = hashlib.sha1(np.ascontiguousarray(V, np.float32).tobytes())
    h.update(np.ascontiguousarray(F, np.int32).tobytes())
    return h.hexdigest()[:16]


def finger_q(m, profile, arm: str, driver_q: Optional[float] = None) -> Dict[str, float]:
    """The arm's finger joints for its driver at driver_q (default: the open command), by the linkage's own
    JOINT equalities (as TrajectoryGate / SplitRun set them)."""
    from roplay.sim.curobo_export import _mimics

    ee = profile.end_effectors[profile.arms[arm].end_effector]
    return _mimics(m, ee.joint, ee.open_command if driver_q is None else float(driver_q))


# --- the robot (service side; CPU) --------------------------------------------------------------------------
def service_model():
    """The twin with a minimal scene: the robot's links are the same whatever the scene."""
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import BinMeas, ItemMeas, TableMeas, TabletopMeas, to_scene

    meas = TabletopMeas(table=TableMeas(near_x=0.46, height=0.76),
                        bin=BinMeas(x=0.66, y=-0.55, size=(0.25, 0.2, 0.15), z=0.76),
                        items=[ItemMeas(name="cube_0", kind="thing", shape="box", dims=[0.075, 0.075, 0.075],
                                        x=0.64, y=-0.12, yaw=0.0, mass=0.1)])
    r = SimRobot(scene=to_scene(meas), sensor_noise=False)
    return r.m, r.profile


def collision_links(m, arm: str) -> List[str]:
    """The planned arm's links cuRobo checks: arm links 3-7 and the gripper's, those with collision geoms."""
    s = _side(arm)
    want = tuple(f"arm_{s}_link{i}" for i in range(1, 8) if i not in SHOULDER_LINKS) + (f"gripper_{s}_",)
    out = []
    for b in range(m.nbody):
        n = m.body(b).name
        if n.startswith(want) and any(m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g])
                                      for g in range(m.ngeom)):
            out.append(n)
    return out


def _bodies_hash(m, bodies: Sequence[str], extra: Any) -> str:
    h = hashlib.sha1(json.dumps(extra, sort_keys=True, default=str).encode())
    for n in bodies:
        b = m.body(n).id
        h.update(n.encode())
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != b:
                continue
            h.update(np.array([m.geom_type[g], m.geom_contype[g], m.geom_conaffinity[g]], np.int32).tobytes())
            h.update(np.concatenate([m.geom_size[g], m.geom_pos[g], m.geom_quat[g]]).astype(np.float64).tobytes())
            if m.geom_type[g] == 7:  # mesh
                k = m.geom_dataid[g]
                h.update(m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]].tobytes())
    return h.hexdigest()[:16]


def arm_spheres(m, arm: str, cfg: ServiceCfg) -> Tuple[Dict, Dict, Dict]:
    """Spheres per collision link (link frame), each link's buffer (its spheres' under-coverage of the twin)
    and the coverage report. Arm links keep the twin's own spheres; gripper links are refitted
    (fit_protrude / fit_max; the fingertip links tip_protrude / tip_max when set). Cached on disk."""
    from roplay.sim.curobo_export import fit_link_spheres, sphere_coverage

    links = collision_links(m, arm)
    key = _bodies_hash(m, links, [cfg.fit_protrude, cfg.fit_max, cfg.tip_protrude, cfg.tip_max, cfg.tip_step, 2])
    f = CACHE_DIR / f"spheres_{arm}_{key}.json"
    if f.exists():
        z = json.loads(f.read_text())
        return z["spheres"], z["buffers"], z["coverage"]
    sp, buf, cov = {}, {}, {}
    for n in links:
        b = m.body(n).id
        if n.startswith("gripper_"):
            tip = n.endswith("_link4") and cfg.tip_protrude is not None
            S = (fit_link_spheres(m, b, protrude=cfg.tip_protrude, max_spheres=cfg.tip_max, ks=(cfg.tip_max,),
                                  step=cfg.tip_step) if tip else
                 fit_link_spheres(m, b, protrude=cfg.fit_protrude, max_spheres=cfg.fit_max))
        else:
            S = fit_link_spheres(m, b)
        sp[n] = [{"center": [round(float(x), 5) for x in c], "radius": round(float(r), 5)} for c, r in S]
        cov[n] = sphere_coverage(m, b, S)
        buf[n] = float(cov[n].get("under_max_m") or 0.0)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"spheres": sp, "buffers": buf, "coverage": cov}))
    return sp, buf, cov


def robot_cfg(m, profile, arm: str, cfg: ServiceCfg) -> Tuple[Dict, Dict]:
    """The arm's cuRobo robot config (v1 schema, roplay.sim.curobo_export.robot_config, then:
    base_link = arm_base_link, the fingers locked at the open command, an attached_object link on the hand
    with cfg.held_slots sphere slots). Returns (config, note)."""
    from roplay.sim.curobo_export import robot_config
    from roplay.sim.g2_model import OUT_DIR
    from roplay.sim.gate_traj import hand_body

    sp, buf, cov = arm_spheres(m, arm, cfg)
    locked = {j: 0.0 for j in profile.joints}
    locked.update(finger_q(m, profile, arm))
    rc = robot_config(m, profile, arm, str((OUT_DIR / "g2.urdf").resolve()), sp, buf, locked)
    kin = rc["robot_cfg"]["kinematics"]
    kin["base_link"] = "arm_base_link"
    hand = m.body(hand_body(m, arm, profile)).name
    kin["extra_links"] = {ATTACHED: {"parent_link_name": hand, "link_name": ATTACHED, "joint_name": "attach_joint",
                                     "joint_type": "FIXED", "fixed_transform": [0, 0, 0, 1, 0, 0, 0]}}
    kin["extra_collision_spheres"] = {ATTACHED: int(cfg.held_slots)}
    kin["collision_link_names"] = list(kin["collision_link_names"]) + [ATTACHED]
    kin["collision_sphere_buffer"][ATTACHED] = 0.0
    kin["self_collision_buffer"][ATTACHED] = 0.0
    kin["self_collision_ignore"] = {n: [x for x in kin["collision_link_names"] if x != n]
                                    for n in kin["collision_link_names"]}  # (the gate never checks arm vs own hand)
    note = {"spheres": sum(len(v) for v in sp.values()), "per_link": {k: len(v) for k, v in sp.items()},
            "worst_under_mm": round(1e3 * max(buf.values()), 2), "hand_link": hand, "slots": cfg.held_slots}
    return rc, note


def finger_link_T(m, profile, arm: str, fingers: Dict[str, float]) -> Dict[str, np.ndarray]:
    """Each gripper link's pose in the hand link's frame with the finger joints at `fingers` (the rest of
    the twin as built: the hand's own frame doesn't depend on anything else)."""
    import mujoco

    from roplay.sim.gate_traj import hand_body

    d = mujoco.MjData(m)
    for j, v in fingers.items():
        d.qpos[m.jnt_qposadr[m.joint(j).id]] = v
    mujoco.mj_kinematics(m, d)
    hb = hand_body(m, arm, profile)
    Th = np.linalg.inv(_T(d.xpos[hb], d.xmat[hb]))
    s = _side(arm)
    return {m.body(b).name: Th @ _T(d.xpos[b], d.xmat[b]) for b in range(m.nbody)
            if m.body(b).name.startswith(f"gripper_{s}_")}


def held_spheres(held: Dict, gap: float, cell: float, slots: int) -> Tuple[List[Dict], float]:
    """curobo_export.held_item_spheres with the cell grown until the spheres fit the slots (bigger cells:
    bigger spheres, still every item point within `gap` of one). Returns (spheres, cell used)."""
    from roplay.sim.curobo_export import held_item_spheres

    c = cell
    for _ in range(20):
        S = held_item_spheres(held, gap, cell=c)
        if len(S) <= slots:
            return S, c
        c *= 1.25
    raise ValueError(f"held item needs more than {slots} spheres")


# --- the backend (service side; GPU) ------------------------------------------------------------------------
class Backend:
    """The warm planners and the per-leg updates. Needs cuRobo + CUDA (imported here)."""

    def __init__(self, cfg: ServiceCfg = ServiceCfg(), arms: Sequence[str] = ("right", "left"),
                 urdf_dir: Path = CACHE_DIR / "urdf", log=print):
        import torch

        from roplay.sim.curobo_plan import Planner

        self.cfg, self.log = cfg, log
        t0 = time.perf_counter()
        self.m, self.P = service_model()
        r = cfg.unseen_up
        self.voxel_size = 0.02 / r
        self.voxel_cells = [int(round(x / self.voxel_size)) for x in cfg.voxel_dims_m]
        self.meshes: Dict[str, Tuple[list, list]] = {}
        self.voxels: Dict[str, Any] = {}  # key -> float16 feature tensor (GPU)
        self.voxel_order: List[str] = []
        self.planners: Dict[str, Planner] = {}
        self.iks: Dict[str, Any] = {}  # arm -> a batched IKSolver on the arm planner's own world (ik op)
        self.state: Dict[str, Dict] = {}
        self.loaded: Dict[str, Dict] = {}  # arm -> the world in its planner: obstacle signatures, poses, enabled
        self.notes: Dict[str, Dict] = {}
        self.warm = {"model_s": round(time.perf_counter() - t0, 2)}
        free = torch.full((int(np.prod(self.voxel_cells)),), 10.0, dtype=torch.float16, device="cuda")
        self.free_voxel = free
        from dataclasses import replace

        jobs = [(arm, arm, cfg) for arm in arms]
        if cfg.retry_tip_max:  # the fine-fingertip twin of each arm's planner (the retry, see plan())
            jobs += [(f"{arm}{FINE}", arm, replace(cfg, tip_protrude=0.0, tip_max=cfg.retry_tip_max,
                                                    tip_step=cfg.retry_tip_step)) for arm in arms]
        for pid, arm, pcfg in jobs:
            ta = time.perf_counter()
            rc, note = robot_cfg(self.m, self.P, arm, pcfg)
            world = self._warm_world()
            cache = dict(cfg.cache_sizes)
            cache["voxel"] = {"layers": 1, "dims": [n * self.voxel_size for n in self.voxel_cells],
                              "voxel_size": self.voxel_size}
            p = Planner(rc, world, cfg.dt, cfg.act_dist, cfg.opt_act, urdf_dir, graph="prm",
                        max_attempts=cfg.max_attempts, graph_attempt=cfg.graph_attempt, finetune=cfg.finetune,
                        cache=cache, num_trajopt_seeds=cfg.trajopt_seeds)
            note["build_warm_s"] = round(time.perf_counter() - ta, 2)
            kp = p.mp.kinematics.config.kinematics_config
            self.planners[pid] = p
            self.state[pid] = {"arm": arm, "fingers": None, "held": None, "kp": kp, "kps": [kp],
                               "T_ref": finger_link_T(self.m, self.P, arm, finger_q(self.m, self.P, arm))}
            if cfg.ik_batch and FINE not in pid:  # (step 4: grip choice's batched reachability check)
                ti = time.perf_counter()
                self.iks[pid] = self._build_ik(p, rc, urdf_dir)
                self.state[pid]["kps"].append(self.iks[pid].kinematics.config.kinematics_config)
                note["ik_build_s"] = round(time.perf_counter() - ti, 2)
            # the first plan in a voxel world costs ~2 s (the voxel query's first call): spend it now, and once
            # with the attached slots and moved fingers in use, so no rehearsal pays it
            tw = time.perf_counter()
            js = [float(x) for x in rc["robot_cfg"]["kinematics"]["cspace"]["retract_config"]]
            j2 = list(js)
            j2[3] += 0.2
            p.plan(js, j2)
            note["first_voxel_plan_s"] = round(time.perf_counter() - tw, 2)
            tw = time.perf_counter()
            for _ in range(3):
                p.plan(js, j2)
            note["warm_plan_ms"] = round((time.perf_counter() - tw) / 3 * 1e3, 1)
            self.notes[pid] = note
            log(f"[curobo] {pid} planner warm: {note}")
        torch.cuda.synchronize()
        self.warm["total_s"] = round(time.perf_counter() - t0, 2)
        self.warm["gpu"] = self.gpu()

    def _build_ik(self, p, rc: Dict, urdf_dir: Path):
        """A batched IK solver (cfg.ik_batch problems at once) for the arm, on its planner's scene collision checker
        (so the planner's world is its world) with the planner's success metric (cuRobo's spheres + the gap), warmed
        once with a full batch (its CUDA graphs captured now)."""
        import torch
        from curobo._src.solver.solver_ik import IKSolver
        from curobo._src.solver.solver_ik_cfg import IKSolverCfg
        from curobo._src.types.tool_pose import GoalToolPose
        from curobo.types import JointState

        from roplay.sim.curobo_plan import metrics_cfg, v2_robot_cfg

        cfg = self.cfg
        m = metrics_cfg(cfg.act_dist)
        if not p.self_pairs:
            m["rollout"]["constraint_cfg"].pop("self_collision_cfg", None)
        import curobo
        import yaml

        oc = yaml.safe_load((Path(curobo.__file__).parent / "content" / "configs" / "task" / "ik" / "lbfgs_ik.yml").read_text())
        oc["optimizer"]["num_iters"] = oc["optimizer"]["inner_iters"] = int(cfg.ik_iters)  # (fixed iterations)
        ic = IKSolverCfg.create(robot=v2_robot_cfg(rc, urdf_dir), optimizer_configs=[oc], metrics_rollout=m,
                                num_seeds=cfg.ik_seeds, self_collision_check=p.self_pairs > 0,
                                optimizer_collision_activation_distance=cfg.opt_act, max_batch_size=cfg.ik_batch,
                                use_cuda_graph=True)
        ik = IKSolver(ic, p.mp.scene_collision_checker)
        names = p.joint_names
        q = torch.zeros((1, len(names)), device="cuda")
        q[0, 3] = -1.2
        st = ik.compute_kinematics(JointState.from_position(q.view(1, 1, -1), joint_names=names))
        tp = st.tool_poses.get_link_pose(ik.tool_frames[0])
        B = cfg.ik_batch
        pos = tp.position.view(1, 1, 1, 1, 3).repeat(B, 1, 1, 1, 1).clone()
        pos[B // 2:] += 3.0  # out of reach: the L-BFGS pass runs (its CUDA graph captured now, not in a rehearsal)
        goal = GoalToolPose(tool_frames=[ik.tool_frames[0]], position=pos,
                            quaternion=tp.quaternion.view(1, 1, 1, 1, 4).repeat(B, 1, 1, 1, 1))
        for _ in range(2):
            ik.solve_pose(goal)
        torch.cuda.synchronize()
        return ik

    def ik(self, req: Dict) -> Dict:
        """Batched IK for one arm in a leg-like world (req as plan's, with "poses": the arm's tool link (cuRobo's
        tool frame) as [x, y, z, qw, qx, qy, qz] in the arm base's frame, any number): per pose, whether cuRobo
        finds a collision-free solution within its tolerances (its spheres + the gap), the position / rotation
        error and the solution."""
        import torch
        from curobo._src.types.tool_pose import GoalToolPose

        t0 = time.perf_counter()
        arm = req["arm"]
        ik = self.iks.get(arm)
        if ik is None:
            return {"ok": False, "why": f"no IK solver for the {arm} arm"}
        W = req["world"]
        missing = {"mesh": sorted({v["key"] for v in (W.get("mesh") or {}).values()} - set(self.meshes)),
                   "voxel": [req["voxel"]["key"]] if req.get("voxel") and req["voxel"]["key"] not in self.voxels else []}
        if missing["mesh"] or missing["voxel"]:
            return {"ok": False, "missing": missing}
        world, vkey, mesh_keys = self._world_of(req)
        if isinstance(world, str):
            return {"ok": False, "why": world}
        self._set_fingers(arm, req.get("fingers") or {})
        nheld = self._set_held(arm, req.get("held"))
        world_ms, how = self._apply_world(arm, self.planners[arm], world, vkey, mesh_keys)
        X = np.asarray(req["poses"], np.float32).reshape(-1, 7)
        B = self.cfg.ik_batch
        ok, perr, rerr, sol = [], [], [], []
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        for i in range(0, len(X), B):
            chunk = X[i:i + B]
            n = len(chunk)
            pad = np.concatenate([chunk, np.repeat(chunk[-1:], B - n, 0)]) if n < B else chunk
            T = torch.tensor(pad, device="cuda")
            goal = GoalToolPose(tool_frames=[ik.tool_frames[0]], position=T[:, :3].reshape(B, 1, 1, 1, 3).contiguous(),
                                quaternion=T[:, 3:].reshape(B, 1, 1, 1, 4).contiguous())
            r = ik.solve_pose(goal)
            ok += r.success.reshape(B, -1)[:n, 0].tolist()
            pe = getattr(r, "position_error", None)
            re_ = getattr(r, "rotation_error", None)
            perr += pe.reshape(B, -1)[:n, 0].tolist() if pe is not None else [None] * n
            rerr += re_.reshape(B, -1)[:n, 0].tolist() if re_ is not None else [None] * n
            sol += r.solution.reshape(B, -1, r.solution.shape[-1])[:n, 0].tolist()
        torch.cuda.synchronize()
        return {"ok": True, "success": [bool(x) for x in ok], "pos_err": perr, "rot_err": rerr, "q": sol,
                "joint_names": list(ik.joint_names), "held_spheres": nheld, "world_how": how,
                "ms": {"world": round(world_ms, 2), "ik": round((time.perf_counter() - t1) * 1e3, 2),
                       "server": round((time.perf_counter() - t0) * 1e3, 2)}}

    def _world_of(self, req: Dict):
        """The request's world as cuRobo's scene dict (meshes from the cache, the voxel grid placed), the voxel key and
        the mesh keys; or a string saying why not."""
        W = req["world"]
        world = {k: v for k, v in W.items() if k in ("cuboid", "cylinder", "capsule") and v}
        if W.get("mesh"):
            world["mesh"] = {n: {"vertices": self.meshes[v["key"]][0], "faces": self.meshes[v["key"]][1],
                                 "pose": v["pose"]} for n, v in W["mesh"].items()}
        vx = req.get("voxel")
        if vx:
            Tbw = np.asarray(vx["T_base_world"], float)
            centre = np.asarray(vx["lo"], float) + np.array(self.voxel_cells) * self.voxel_size / 2
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = Tbw[:3, :3], Tbw[:3, :3] @ centre + Tbw[:3, 3]
            feat = self.voxels[vx["key"]]
        else:
            T, feat = np.eye(4), self.free_voxel
            T[2, 3] = -10.0
        world["voxel"] = {"unseen": {"dims": [n * self.voxel_size for n in self.voxel_cells],
                                     "voxel_size": self.voxel_size, "feature_tensor": feat, "pose": _pose7(T)}}
        world.setdefault("cuboid", {})["_far"] = {"dims": [0.01, 0.01, 0.01], "pose": [5.0, 5.0, 5.0, 1, 0, 0, 0]}
        counts = {k: len(v) for k, v in world.items() if k != "voxel"}
        over = {k: n for k, n in counts.items() if n > self.cfg.cache_sizes.get(k, 0)}
        if over:
            return f"world bigger than the planner's cache: {over}", None, None
        return world, (vx["key"] if vx else None), {n: v["key"] for n, v in (W.get("mesh") or {}).items()}

    def _warm_world(self) -> Dict:
        return {"cuboid": {"_far": {"dims": [0.01, 0.01, 0.01], "pose": [5.0, 5.0, 5.0, 1, 0, 0, 0]}},
                "voxel": {"unseen": {"dims": [n * self.voxel_size for n in self.voxel_cells],
                                     "voxel_size": self.voxel_size, "feature_tensor": self.free_voxel,
                                     "pose": [0.0, 0.0, -10.0, 1, 0, 0, 0]}}}

    @staticmethod
    def gpu() -> Dict:
        import torch

        free, total = torch.cuda.mem_get_info()
        return {"name": torch.cuda.get_device_name(0), "allocated_mb": round(torch.cuda.memory_allocated() / 2 ** 20),
                "reserved_mb": round(torch.cuda.memory_reserved() / 2 ** 20),
                "max_allocated_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20),
                "device_used_mb": round((total - free) / 2 ** 20)}

    # --- caches ---
    def put(self, msg: Dict) -> Dict:
        import torch

        from roplay.sim.curobo_plan import unseen_esdf_np

        t0 = time.perf_counter()
        for k, v in (msg.get("mesh") or {}).items():
            self.meshes[k] = (v["v"], v["f"])
        for k, v in (msg.get("voxel") or {}).items():
            U = np.unpackbits(np.frombuffer(base64.b64decode(v["bits"]), np.uint8))[: int(np.prod(v["shape"]))]
            U = U.reshape(v["shape"]).astype(bool)
            sdf = unseen_esdf_np(U, float(v["res"]), self.cfg.act_dist, margin=self.cfg.unseen_margin,
                                 up=self.cfg.unseen_up, dims_cells=self.voxel_cells, fast_inside=True)
            self.voxels[k] = torch.tensor(sdf, dtype=torch.float16, device="cuda").reshape(-1)
            self.voxel_order.append(k)
            while len(self.voxel_order) > 4:  # (a few looks' grids: ~21 MB each)
                self.voxels.pop(self.voxel_order.pop(0), None)
        return {"ok": True, "ms": round((time.perf_counter() - t0) * 1e3, 1)}

    # --- one leg ---
    def plan(self, req: Dict) -> Dict:
        t0 = time.perf_counter()
        arm = req["arm"]
        p = self.planners.get(arm)
        if p is None:
            return {"ok": False, "why": f"no planner for the {arm} arm"}
        W = req["world"]
        missing = {"mesh": sorted({v["key"] for v in (W.get("mesh") or {}).values()} - set(self.meshes)),
                   "voxel": [req["voxel"]["key"]] if req.get("voxel") and req["voxel"]["key"] not in self.voxels else []}
        if missing["mesh"] or missing["voxel"]:
            return {"ok": False, "missing": missing}
        world, vkey, mesh_keys = self._world_of(req)
        if isinstance(world, str):
            return {"ok": False, "why": world}
        prep_ms = (time.perf_counter() - t0) * 1e3
        out = self._plan_on(arm, req, world, vkey, mesh_keys)
        out["ms"]["prep"] = round(out["ms"]["prep"] + prep_ms, 2)
        fine = f"{arm}{FINE}"
        if not out["ok"] and fine in self.planners and not all((out.get("status") or {}).get(k, True)
                                                               for k in ("start_free", "goal_free")):
            # an end the coarse fingertip spheres (up to ~13 mm proud of the thin finger plates) put in
            # collision: once more on the arm's fine-fingertip planner (128 spheres per tip, ~6 mm proud)
            o2 = self._plan_on(fine, req, world, vkey, mesh_keys)
            o2["first"] = {k: out[k] for k in ("why", "status", "ms", "attempts") if k in out}
            o2["ms"] = {k: round(out["ms"].get(k, 0) + o2["ms"].get(k, 0), 2) for k in ("prep", "world", "plan")}
            o2["planner"] = "fine tips (retry)"
            if not o2["ok"]:
                o2["why"] = f"{out['why']}; fine tips: {o2['why'].split(': ', 1)[-1]}"
            out = o2
        out["ms"]["server"] = round((time.perf_counter() - t0) * 1e3, 2)
        return out

    def _plan_on(self, pid: str, req: Dict, world: Dict, voxel_key: Optional[str], mesh_keys: Dict) -> Dict:
        """One plan on planner `pid` (an arm's, or its fine-fingertip twin): fingers, held item, world, plan;
        when it fails, whether its ends are clear by its own spheres (graph planner's feasibility check)."""
        import torch

        p, st = self.planners[pid], self.state[pid]
        t0 = time.perf_counter()
        self._set_fingers(pid, req.get("fingers") or {})
        nheld = self._set_held(pid, req.get("held"))
        t1 = time.perf_counter()
        world_ms, how = self._apply_world(pid, p, world, voxel_key, mesh_keys)
        counts = {k: len(v) for k, v in world.items() if k != "voxel"}
        base = {"held_spheres": nheld, "world_counts": counts, "world_how": how, "planner": pid}
        # the ends first (~1 ms): an end inside cuRobo's world (its spheres + the gap) can't be planned from or
        # to, and plan_cspace would spend all its attempts finding that out (90 ms - 2 s)
        status, tc = self._ends_free(p, req), time.perf_counter()
        if status.get("start_free") is False or status.get("goal_free") is False:
            bad = " and ".join(w for w in ("start", "goal") if status.get(f"{w}_free") is False)
            out = {"ok": False, "q": [], "attempts": 0, "status": status, **base,
                   "why": f"cuRobo not asked: {bad} in collision by cuRobo's spheres",
                   "ms": {"prep": round((t1 - t0) * 1e3, 2), "world": round(world_ms, 2),
                          "plan": round((time.perf_counter() - tc) * 1e3, 2), "ends": status.get("ms")}}
            st["last"] = out["ms"]
            return out
        ok, q, ms, info = p.plan(req["start"], req["goal"])
        torch.cuda.synchronize()
        names = info.get("joint_names") or p.joint_names
        if q and len(q[0]) != len(names):
            return {"ok": False, "why": f"plan has {len(q[0])} columns for {len(names)} joint names",
                    "ms": {"prep": 0.0, "world": 0.0, "plan": 0.0}}
        out = {"ok": ok, "q": q, "dt": info.get("dt"), "attempts": info.get("attempts"), "joint_names": names,
               "ms": {"prep": round((t1 - t0) * 1e3, 2), "world": round(world_ms, 2), "plan": round(ms, 2),
                      "ends": status.get("ms")},
               "split": info.get("split"), "status": status, **base}
        if not ok:
            out["why"] = f"cuRobo found no plan ({info.get('attempts')} attempts)"
        st["last"] = out["ms"]
        return out

    @staticmethod
    def _ends_free(p, req: Dict) -> Dict:
        """Are the leg's start and goal clear of the planner's world, by its own spheres + the gap (the graph
        planner's feasibility check, the one behind plan_cspace's "Start or End state in collision")?"""
        import torch

        t0 = time.perf_counter()
        try:
            x = torch.tensor([req["start"], req["goal"]], device="cuda", dtype=torch.float32)
            mask = p.mp.graph_planner.check_samples_feasibility(x).reshape(-1).tolist()
            torch.cuda.synchronize()
            return {"start_free": bool(mask[0]), "goal_free": bool(mask[1]),
                    "ms": round((time.perf_counter() - t0) * 1e3, 2)}
        except Exception as e:  # noqa: BLE001 -- (no graph planner, an API change: plan as before)
            return {"error": f"{type(e).__name__}: {e}"}

    def _apply_world(self, arm: str, p, world: Dict, voxel_key: Optional[str],
                     mesh_keys: Dict[str, str]) -> Tuple[float, str]:
        """Put the leg's world into the arm's planner. When every obstacle of it is already loaded with the
        same geometry (the look's next leg: the item gone, poses moved), only enable / disable and pose
        updates (~1 ms); else a full update_world (~40-50 ms, the meshes rebuilt). Either way the graph
        planner's roadmap is emptied (its edges were checked against the old world). Returns (ms, how)."""
        import torch
        from curobo.types import Pose

        sig, poses = {}, {}
        for kind in ("cuboid", "cylinder", "capsule", "mesh"):
            for n, v in (world.get(kind) or {}).items():
                sig[n] = (kind, mesh_keys[n] if kind == "mesh" else
                          json.dumps({k: x for k, x in v.items() if k != "pose"}, sort_keys=True))
                poses[n] = [float(x) for x in v["pose"]]
        sig["unseen"] = ("voxel", voxel_key)
        poses["unseen"] = [float(x) for x in world["voxel"]["unseen"]["pose"]]
        L = self.loaded.get(arm)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if L is not None and all(L["sig"].get(n) == s for n, s in sig.items()):
            cc = p.mp.scene_collision_checker
            for n in L["sig"]:
                want = n in sig
                if L["on"][n] != want:
                    cc.enable_obstacle(n, want)
                    L["on"][n] = want
            for n, ps in poses.items():
                if max(abs(a - b) for a, b in zip(ps, L["pose"][n])) > 1e-7:
                    cc.update_obstacle_pose(n, Pose.from_list(ps))
                    L["pose"][n] = ps
            if p.mp.graph_planner is not None:
                p.mp.graph_planner.reset_buffer()
            how = "incremental"
        else:
            p.update_world(world)
            self.loaded[arm] = {"sig": sig, "pose": poses, "on": {n: True for n in sig}}
            how = "full"
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1e3, how

    def _set_fingers(self, pid: str, fingers: Dict[str, float]) -> None:
        """Finger links' spheres where the leg's finger joints put them: each link's reference spheres
        (fingers locked at the open command) moved by T_ref^-1 T_actual (both in the hand's frame)."""
        import torch

        st = self.state[pid]
        key = tuple(sorted((k, round(float(v), 6)) for k, v in fingers.items()))
        if st["fingers"] == key:
            return
        Ta = finger_link_T(self.m, self.P, st["arm"], fingers) if fingers else st["T_ref"]
        for kp in st.get("kps") or [st["kp"]]:  # (the planner's kinematics, and its batched IK solver's)
            for n, Tr in st["T_ref"].items():
                if n not in kp.link_name_to_idx_map:
                    continue
                ref = kp.get_reference_link_spheres(n)
                if ref.shape[0] == 0:
                    continue
                M = np.linalg.inv(Tr) @ Ta[n]
                Mt = torch.tensor(M, dtype=ref.dtype, device=ref.device)
                c = ref[:, :3] @ Mt[:3, :3].T + Mt[:3, 3]
                kp.update_link_spheres(n, torch.cat([c, ref[:, 3:4]], dim=1))
        st["fingers"] = key

    def _set_held(self, pid: str, held: Optional[Dict]) -> int:
        import torch

        st = self.state[pid]
        key = json.dumps(held, sort_keys=True) if held else None
        if st["held"] == key:
            return st.get("nheld", 0)
        kp = st["kp"]
        n = self.cfg.held_slots
        S = torch.zeros((n, 4), dtype=kp.link_spheres.dtype, device=kp.link_spheres.device)
        S[:, 3] = -100.0
        k = 0
        if held:
            sp, _ = held_spheres(held, self.cfg.act_dist, self.cfg.held_cell, n)
            k = len(sp)
            S[:k] = torch.tensor([[*s["center"], s["radius"]] for s in sp], dtype=S.dtype, device=S.device)
        for kp in st.get("kps") or [kp]:
            if ATTACHED in kp.link_name_to_idx_map:
                kp.update_link_spheres(ATTACHED, S)
        st["held"], st["nheld"] = key, k
        return k

    def stats(self) -> Dict:
        return {"ok": True, "warm": self.warm, "planners": self.notes, "gpu": self.gpu(), "cfg": asdict(self.cfg),
                "cached": {"meshes": len(self.meshes), "voxels": len(self.voxels)}}


def serve(sock_path: str = SOCK, cfg: ServiceCfg = ServiceCfg(), arms: Sequence[str] = ("right", "left"),
          log=print) -> None:
    """Run the service: warm the planners, then answer one client at a time until `shutdown`."""
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")  # (no C compiler for torch.compile; cuRobo's kernels are Warp)
    if log is print:
        import functools

        log = functools.partial(print, flush=True)
    be = Backend(cfg, arms, log=log)
    if os.path.exists(sock_path):
        os.unlink(sock_path)
    import threading

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    srv.listen(8)
    log(f"[curobo] serving on {sock_path}: warm-up {be.warm}")
    lock = threading.Lock()  # one GPU, one planner per arm: one request at a time, whoever's connection it is
    stop = threading.Event()

    def handle(conn):
        with conn:
            while not stop.is_set():
                try:
                    msg = recv_msg(conn)
                except (ConnectionError, OSError):
                    return
                if msg is None:
                    return
                op = msg.get("op")
                try:
                    with lock:
                        if op == "ping":
                            out = {"ok": True, "arms": list(be.planners), "cfg_key": cfg.key(), "warm": be.warm}
                        elif op == "plan":
                            out = be.plan(msg["leg"])
                        elif op == "put":
                            out = be.put(msg)
                        elif op == "ik":
                            out = be.ik(msg["leg"])
                        elif op == "stats":
                            out = be.stats()
                        elif op == "shutdown":
                            stop.set()
                            out = {"ok": True}
                        else:
                            out = {"ok": False, "why": f"unknown op {op}"}
                except Exception as e:  # noqa: BLE001 -- a bad leg must not take the service down
                    out = {"ok": False, "why": f"{type(e).__name__}: {e}"}
                try:
                    send_msg(conn, out)
                except (ConnectionError, OSError):
                    return
                if stop.is_set():
                    srv.close()  # (wakes the accept below)
                    return

    try:
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except OSError:
                break
            threading.Thread(target=handle, args=(conn,), daemon=True).start()
    finally:
        srv.close()
        if os.path.exists(sock_path):
            os.unlink(sock_path)


# --- the client (rehearsal side; CPU) -----------------------------------------------------------------------
class Client:
    """A connection to the service. send(): one request -> its answer (None if the service isn't there)."""

    def __init__(self, sock_path: str = SOCK, timeout_s: float = 5.0):
        self.path, self.timeout = sock_path, timeout_s
        self.sock: Optional[socket.socket] = None
        self.sent_mesh: set = set()
        self.sent_voxel: set = set()
        self.error: Optional[str] = None

    def connect(self) -> bool:
        if self.sock is not None:
            return True
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(self.timeout)
            s.connect(self.path)
        except OSError as e:
            self.error = f"no planner service at {self.path} ({e})"
            return False
        self.sock = s
        self.sent_mesh, self.sent_voxel = set(), set()
        return True

    def send(self, msg: Dict) -> Optional[Dict]:
        if not self.connect():
            return None
        try:
            send_msg(self.sock, msg)
            out = recv_msg(self.sock)
        except (OSError, ValueError) as e:
            self.error = f"{type(e).__name__}: {e}"
            self.close()
            return None
        if out is None:
            self.error = "the service hung up"
            self.close()
        return out

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None


class LocalClient:
    """The same calls on a Backend in this process (one process for rehearsal + GPU; tests use a fake)."""

    def __init__(self, backend):
        self.be = backend
        self.sent_mesh: set = set()
        self.sent_voxel: set = set()
        self.error = None

    def send(self, msg: Dict) -> Optional[Dict]:
        op = msg.get("op")
        if op == "plan":
            return self.be.plan(msg["leg"])
        if op == "put":
            return self.be.put(msg)
        if op == "ik":
            return self.be.ik(msg["leg"])
        if op == "stats":
            return self.be.stats()
        return {"ok": True}


# --- the per-leg request (rehearsal side; CPU) --------------------------------------------------------------
_HULLS: Dict[Tuple, Tuple[Optional[np.ndarray], Optional[np.ndarray], float]] = {}


def _eroded(m, g: int, e: float):
    """The geom's convex hull (body frame) eroded by e (curobo_export.erode_hull), cached by its points."""
    from roplay.sim.curobo_export import _geom_points, erode_hull

    P = _geom_points(m, g)
    if P is None:
        return None, None, 0.0
    key = (hashlib.sha1(np.ascontiguousarray(P, np.float64).tobytes()).hexdigest(), round(e, 6))
    if key not in _HULLS:
        f = CACHE_DIR / "hulls" / f"{key[0][:16]}_e{int(round(e * 1e4))}.npz"
        if f.exists():
            z = np.load(f)
            _HULLS[key] = (z["V"], z["F"], float(z["H"])) if z["V"].size else (None, None, 0.0)
        else:
            V, F, H = erode_hull(P, e)
            _HULLS[key] = (V, F, H)
            f.parent.mkdir(parents=True, exist_ok=True)
            np.savez(f, V=V if V is not None else np.zeros((0, 3)), F=F if F is not None else np.zeros((0, 3), int), H=H)
    return _HULLS[key]


def leg_world(m, d, arm: str, item: Optional[str], mode: str, gap: float, erode: float,
              meshes: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> Tuple[Dict, np.ndarray, Dict]:
    """What the gate checks at state d, as a cuRobo world in the arm base's frame (d: kinematics done).
    mode: what the item being picked is in this leg: "reach" (shrunk by the gap), "held" or "drop" (left
    out), "keep" (as it is). meshes: filled with key -> (V, F) for every mesh used. Returns
    (world, T_base_world 4x4, note)."""
    import mujoco

    from roplay.sim.curobo_export import ROBOT_PREFIXES, _geom_points
    from roplay.sim.curobo_plan import drop_item, shrink_item
    from roplay.sim.g2_model import collision_geometry

    G = mujoco.mjtGeom
    ab = m.body("arm_base_link").id
    Tbw = np.linalg.inv(_T(d.xpos[ab], d.xmat[ab]))
    w: Dict[str, Dict] = {"cuboid": {}, "cylinder": {}, "capsule": {}, "mesh": {}}
    mv = moving_links(arm)
    roles = collision_geometry(m).roles
    note = {"locked_meshes": 0, "unsupported": []}
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]) or m.geom_type[g] == G.mjGEOM_PLANE:
            continue
        b = int(m.geom_bodyid[g])
        bn = m.body(b).name
        t, s = m.geom_type[g], m.geom_size[g]
        name = f"{bn}_g{g}"
        if bn not in roles and m.geom(g).name != "floor":
            T = Tbw @ _T(d.geom_xpos[g], d.geom_xmat[g])
            if t == G.mjGEOM_BOX:
                w["cuboid"][name] = {"dims": [2 * float(x) for x in s[:3]], "pose": _pose7(T)}
            elif t == G.mjGEOM_CYLINDER:
                w["cylinder"][name] = {"radius": float(s[0]), "height": 2 * float(s[1]), "pose": _pose7(T)}
            elif t == G.mjGEOM_SPHERE:
                w["capsule"][name] = {"radius": float(s[0]), "base": [0, 0, -1e-4], "tip": [0, 0, 1e-4], "pose": _pose7(T)}
            elif t == G.mjGEOM_CAPSULE:
                w["capsule"][name] = {"radius": float(s[0]), "base": [0, 0, -float(s[1])], "tip": [0, 0, float(s[1])],
                                      "pose": _pose7(T)}
            elif t == G.mjGEOM_MESH:  # (MuJoCo collides a mesh geom's hull: the hull is what the gate checks)
                P = _geom_points(m, g)  # body frame
                from scipy.spatial import ConvexHull

                h = ConvexHull(P)
                V, F = h.points[h.vertices], None
                h2 = ConvexHull(V)
                V, F = h2.points, h2.simplices
                k = _mesh_key(V, F)
                meshes[k] = (V, F)
                w["mesh"][name] = {"key": k, "pose": _pose7(Tbw @ _T(d.xpos[b], d.xmat[b]))}
            else:
                note["unsupported"].append(name)
        elif bn.startswith(ROBOT_PREFIXES) and not bn.startswith(mv):  # a locked link: eroded hull / shrunk sphere
            Tb = Tbw @ _T(d.xpos[b], d.xmat[b])
            if t == G.mjGEOM_SPHERE:
                c = Tb[:3, :3] @ m.geom_pos[g] + Tb[:3, 3]
                w["capsule"]["robot_" + name] = {"radius": max(float(s[0]) - erode, 0.001), "base": [0, 0, -1e-4],
                                                 "tip": [0, 0, 1e-4], "pose": [*map(float, c), 1.0, 0.0, 0.0, 0.0]}
                continue
            V, F, _H = _eroded(m, g, erode)
            if V is None:
                continue
            k = _mesh_key(V, F)
            meshes[k] = (V, F)
            w["mesh"]["robot_" + name] = {"key": k, "pose": _pose7(Tb)}
            note["locked_meshes"] += 1
    if item:
        if mode == "reach":
            note["item"] = shrink_item(w, item, gap)
            for objs in w.values():  # (its own name: the service keeps the full one too, for a later "keep")
                for n in [n for n in objs if n == item or n.startswith(item + "_")]:
                    objs[n + "@shrunk"] = objs.pop(n)
        elif mode in ("held", "drop"):
            note["item"] = drop_item(w, item)
    return {k: v for k, v in w.items() if v}, Tbw, note


def warm_client(m=None, erode: Optional[float] = None) -> Dict:
    """The client's one-off work before the first leg: every robot link's eroded hull (both arms' locked
    sets), so no rehearsal pays it (~15 s the first time on this machine, then read from CACHE_DIR)."""
    import mujoco

    from roplay.sim import gate as G
    from roplay.sim.curobo_export import ROBOT_PREFIXES

    t0 = time.perf_counter()
    if m is None:
        m, _ = service_model()
    e = G.REHEARSE_GAP - G.SELF_GAP if erode is None else erode
    n = 0
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]) or m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_PLANE,
                                                                                    mujoco.mjtGeom.mjGEOM_SPHERE):
            continue
        if m.body(int(m.geom_bodyid[g])).name.startswith(ROBOT_PREFIXES):
            _eroded(m, g, e)
            n += 1
    return {"hulls": n, "s": round(time.perf_counter() - t0, 2)}


def _leg_mode(leg) -> str:
    if leg.stage == "pick:reach":
        return "reach"
    if leg.held is not None:
        return "held"
    return "after"


class CuroboLegs:
    """The split rehearsal's planner (roplay.sim.split.SplitRun `planner`): each free-space leg asked of the
    cuRobo service; `fallback`: a leg cuRobo can't plan, or whose plan the gate refuses, is today's.

    client: Client (the service's socket; default) or LocalClient. records: one dict per leg (the arm, what
    cuRobo did, its times, the gate's word, which leg was used). Thread: the rehearsal's own."""

    fallback = True

    def __init__(self, client=None, cfg: ServiceCfg = ServiceCfg(), end_fix: float = 0.01, log=None):
        self.client = client if client is not None else Client()
        self.cfg = cfg
        self.end_fix = end_fix  # rad: a plan ending this close to the goal is blended onto it (else refused)
        self.records: List[Dict] = []
        self.log = log
        self.sr = None
        self.look = None
        self.run = 0  # rehearsals bound so far (each try of rehearse_grips is one)

    # --- SplitRun's hooks ---
    def bind(self, sr) -> None:
        self.sr = sr
        self.run += 1
        g = sr.gate
        self.item = g.body_name[g.item_body] if getattr(g, "item_body", -1) >= 0 else None
        self.keepout = g.keepout
        self.voxel_key = None
        if self.keepout is not None:
            U = np.asarray(self.keepout.unseen, bool)
            h = hashlib.sha1(np.packbits(U).tobytes())
            h.update(np.asarray(self.keepout.lo, np.float64).tobytes())
            h.update(np.array([self.keepout.res, *U.shape], np.float64).tobytes())
            self.voxel_key = h.hexdigest()[:16]

    def __call__(self, leg) -> Optional[List]:
        t0 = time.perf_counter()
        rec = {"look": self.look, "run": self.run, "stage": leg.stage, "t_sim": round(leg.t0, 2),
               "skills_samples": len(leg.samples),
               "skills_s": round(leg.samples[-1][0] - leg.samples[0][0], 3) if leg.samples else 0.0}
        self.records.append(rec)
        try:
            out = self._plan(leg, rec)
        except Exception as e:  # noqa: BLE001 -- the planner can only ever fall back, never break a rehearsal
            rec["curobo"] = f"error {type(e).__name__}: {e}"
            out = None
        rec["client_ms"] = round((time.perf_counter() - t0) * 1e3, 2)
        return out

    def judged(self, leg) -> None:
        if not self.records:
            return
        rec = self.records[-1]
        rec["used"] = "curobo" if leg.source == "planner" else "today"
        rec["gate_ok"] = bool(leg.check.get("ok"))
        if leg.alt is not None:
            rec["curobo_gate"] = "refused"
            rec["curobo_violations"] = leg.alt.get("violations")
        elif leg.source == "planner":
            rec["curobo_gate"] = "pass"
        rec["used_s"] = round(leg.samples[-1][0] - leg.samples[0][0], 3) if leg.samples else 0.0

    # --- one leg ---
    def _plan(self, leg, rec: Dict) -> Optional[List]:
        import mujoco

        tb = time.perf_counter()
        sr = self.sr
        if sr is None or not leg.samples:
            rec["curobo"] = "not bound"
            return None
        m, P = sr.r.m, sr.r.profile
        q0, q1 = leg.q_start(), leg.q_end()
        moved = [a for a, sp in P.arms.items() if max(abs(q1.get(j, 0) - q0.get(j, 0)) for j in sp.joints) > 1e-4]
        if not moved:
            rec["curobo"] = "hold (start = goal): today's"
            return None
        if len(moved) > 1:
            rec["curobo"] = "both arms move: today's"
            return None
        arm = moved[0]
        rec["arm"] = arm
        joints = list(P.arms[arm].joints)
        still = {k: v for k, v in q0.items() if k not in joints}
        if any(abs(q1.get(k, v) - v) > 1e-4 for k, v in still.items()):
            rec["curobo"] = "joints besides the arm move (torso / hand): today's"
            return None
        d = mujoco.MjData(m)
        d.qpos[:] = leg.qpos0
        links = sr._links
        for j, v in q0.items():  # the leg's start as the gate checks it (fingers by the linkage)
            a = m.jnt_qposadr[m.joint(j).id]
            d.qpos[a] = v
            for a1, r1, c0, c1, ref in links.get(j, ()):
                d.qpos[a1] = r1 + c0 + c1 * (v - ref)
        mujoco.mj_kinematics(m, d)
        mode = _leg_mode(leg)
        if mode == "after":
            mode = "drop" if self.cfg.released_item == "drop" else "keep"
        rec["build_ms"] = round((time.perf_counter() - tb) * 1e3, 2)  # (plan_arm adds the request's own build)
        Q, dt = self.plan_arm(m, P, d, arm, [q0[j] for j in joints], [q1[j] for j in joints], mode, leg.held, rec,
                              stage=leg.stage)
        if Q is None:
            return None
        stage = leg.samples[-1][2]
        out = [(leg.t0 + k * dt, {**still, **dict(zip(joints, map(float, q)))}, stage) for k, q in enumerate(Q)]
        rec["curobo"] = "planned"
        rec["curobo_s"] = round((len(Q) - 1) * dt, 3)
        rec["curobo_samples"] = len(Q)
        rec["path_rad"] = round(float(np.abs(np.diff(Q, axis=0)).sum()), 3)
        S = np.array([[x[1][j] for j in joints] for x in leg.samples])
        rec["skills_path_rad"] = round(float(np.abs(np.diff(S, axis=0)).sum()), 3) if len(S) > 1 else 0.0
        return out

    def plan_arm(self, m, P, d, arm: str, start: Sequence[float], goal: Sequence[float], mode: str,
                 held: Optional[Tuple[str, str]], rec: Dict, stage: str = "") -> Tuple[Optional[np.ndarray], float]:
        """One arm's joint-space plan start -> goal (the arm's joints, in profile order) in the world of twin state
        `d` (kinematics done; the moving arm's own pose in it doesn't matter, its fingers do). mode: the picked
        item in this leg ("reach": shrunk by the gap; "held" / "drop": left out; "keep": as it is); held: (item,
        arm) in the hand. Returns (samples x joints, dt) put exactly on start and goal and through the servo's
        own position check, or (None, 0) with rec["curobo"] saying why (rec gets the service's times too)."""
        tb = time.perf_counter()
        joints = list(P.arms[arm].joints)
        meshes: Dict = {}
        from roplay.sim import gate as G

        erode = G.REHEARSE_GAP - G.SELF_GAP if self.cfg.erode is None else self.cfg.erode
        world, Tbw, note = leg_world(m, d, arm, self.item, mode, self.cfg.act_dist, erode, meshes)
        s = _side(arm)
        fingers = {m.joint(j).name: float(d.qpos[m.jnt_qposadr[j]]) for j in range(m.njnt)
                   if m.joint(j).name.startswith("idx") and f"gripper_{s}_" in m.joint(j).name}
        req = {"arm": arm, "stage": stage, "start": [float(x) for x in start], "goal": [float(x) for x in goal],
               "fingers": fingers, "world": world, "held": None, "voxel": None}
        if held is not None:
            req["held"] = self._held(m, d, P, held)
        if self.voxel_key is not None:
            req["voxel"] = {"key": self.voxel_key, "lo": [float(x) for x in self.keepout.lo],
                            "T_base_world": Tbw.tolist()}
        rec["build_ms"] = round(rec.get("build_ms", 0.0) + (time.perf_counter() - tb) * 1e3, 2)
        resp = self._send_plan(req, meshes)
        if resp is None:
            rec["curobo"] = f"no service: {self.client.error}"
            return None, 0.0
        rec["ms"] = resp.get("ms")
        rec["world_how"] = resp.get("world_how")
        rec["planner"] = resp.get("planner")
        for k in ("status", "first"):
            if resp.get(k):
                rec[k] = resp[k]
        rec["attempts"] = resp.get("attempts")
        if resp.get("held_spheres"):
            rec["held_spheres"] = resp["held_spheres"]
        if not resp.get("ok"):
            rec["curobo"] = resp.get("why") or "failed"
            return None, 0.0
        Q = np.asarray(resp["q"], float)
        names = resp["joint_names"]
        if names != joints:
            Q = Q[:, [names.index(j) for j in joints]]
        err = np.abs(Q[-1] - np.array(req["goal"]))
        rec["end_err_rad"] = round(float(err.max()), 5)
        if err.max() > self.end_fix:
            rec["curobo"] = f"plan ends {err.max():.4f} rad off the goal"
            return None, 0.0
        Q = _blend_end(Q, np.array(req["start"]), np.array(req["goal"]))
        # the servo's own position check (safe ranges, the wrist rule) on every sample, which the gate doesn't
        # do and cuRobo's cost doesn't know: a plan the servo would refuse goes to today's leg
        from roplay.robot.safety import position_violations

        for k, q in enumerate(Q):
            bad = position_violations(P, dict(zip(joints, map(float, q))))
            if bad:
                rec["curobo"] = f"servo rule broken at sample {k}: {bad[0]}"
                return None, 0.0
        return Q, float(resp.get("dt") or self.cfg.dt)

    def _held(self, m, d, P, held) -> Dict:
        """The held item's geoms in its hand link's frame (curobo_export's legs.json `held`)."""
        from roplay.sim.curobo_export import _quat_mat
        from roplay.sim.gate_traj import hand_body

        item, arm = held
        hb, ib = hand_body(m, arm, P), m.body(item).id
        T = np.linalg.inv(_T(d.xpos[hb], d.xmat[hb])) @ _T(d.xpos[ib], d.xmat[ib])
        import mujoco

        geoms = [{"type": mujoco.mjtGeom(m.geom_type[g]).name[7:].lower(), "size": [float(x) for x in m.geom_size[g]],
                  "pose_in_item": _pose7(_T(m.geom_pos[g], _quat_mat(m.geom_quat[g])))}
                 for g in range(m.ngeom) if m.geom_bodyid[g] == ib and (m.geom_contype[g] or m.geom_conaffinity[g])]
        return {"item": item, "arm": arm, "link": m.body(hb).name, "pose_in_link": _pose7(T), "geoms": geoms}

    def _send_plan(self, req: Dict, meshes: Dict, op: str = "plan") -> Optional[Dict]:
        c = self.client
        put: Dict = {"op": "put", "mesh": {}, "voxel": {}}
        for k in {v["key"] for v in (req["world"].get("mesh") or {}).values()} - c.sent_mesh:
            V, F = meshes[k]
            put["mesh"][k] = {"v": np.round(V, 6).tolist(), "f": np.asarray(F, int).ravel().tolist()}
        if req["voxel"] and req["voxel"]["key"] not in c.sent_voxel:
            put["voxel"][req["voxel"]["key"]] = self._voxel_msg()
        for _ in range(2):
            if put["mesh"] or put["voxel"]:
                r = c.send(put)
                if r is None:
                    return None
                c.sent_mesh |= set(put["mesh"])
                c.sent_voxel |= set(put["voxel"])
            resp = c.send({"op": op, "leg": req})
            if resp is None or not resp.get("missing"):
                return resp
            miss = resp["missing"]  # (the service restarted, or dropped an old grid): send them again
            put = {"op": "put", "mesh": {}, "voxel": {}}
            for k in miss.get("mesh") or []:
                V, F = meshes[k]
                put["mesh"][k] = {"v": np.round(V, 6).tolist(), "f": np.asarray(F, int).ravel().tolist()}
            for k in miss.get("voxel") or []:
                put["voxel"][k] = self._voxel_msg()
        return {"ok": False, "why": "the service kept asking for its caches"}

    def _voxel_msg(self) -> Dict:
        U = np.asarray(self.keepout.unseen, bool)
        return {"shape": list(U.shape), "res": float(self.keepout.res),
                "bits": base64.b64encode(np.packbits(U.ravel()).tobytes()).decode()}

    # --- the books ---
    def summary(self) -> Dict:
        R = self.records
        planned = [r for r in R if r.get("curobo") == "planned"]
        used = [r for r in R if r.get("used") == "curobo"]
        lat = [r["ms"]["server"] for r in R if r.get("ms")]
        cl = [r["client_ms"] for r in R if r.get("ms")]
        return {"legs": len(R), "asked": len(lat), "planned": len(planned), "used": len(used),
                "refused_by_gate": sum(r.get("curobo_gate") == "refused" for r in R),
                "server_ms_p50": round(float(np.median(lat)), 1) if lat else None,
                "server_ms_p95": round(float(np.percentile(lat, 95)), 1) if lat else None,
                "client_ms_p50": round(float(np.median(cl)), 1) if cl else None,
                "client_ms_p95": round(float(np.percentile(cl, 95)), 1) if cl else None}


def _blend_end(Q: np.ndarray, start: np.ndarray, goal: np.ndarray, n: int = 50) -> np.ndarray:
    """The plan put exactly on its start and goal: the residuals (float32 rounding, TrajOpt's goal
    tolerance; <= CuroboLegs.end_fix) faded in linearly over the first / last n samples."""
    Q = Q.copy()
    k = min(n, len(Q) - 1)
    if k <= 0:
        return Q
    w = np.linspace(0.0, 1.0, k + 1)[:, None]
    Q[-k - 1:] += w * (goal - Q[-1])
    Q[:k + 1] += (1 - w) * (start - Q[0])
    return Q


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("op", choices=("serve", "stats", "shutdown"))
    ap.add_argument("--sock", default=SOCK)
    ap.add_argument("--arms", nargs="*", default=["right", "left"])
    ap.add_argument("--tip-protrude", type=float, default=None, help="m: fit the fingertip links finer")
    ap.add_argument("--tip-max", type=int, default=24)
    ap.add_argument("--tip-step", type=float, default=0.003, help="m: the fingertip fit's grid step")
    ap.add_argument("--retry-tip-max", type=int, default=ServiceCfg.retry_tip_max,
                    help="spheres per fingertip link of each arm's retry planner (0: no retry planner)")
    ap.add_argument("--graph-attempt", type=int, default=ServiceCfg.graph_attempt,
                    help="-3 linear then mixed (default), -2 mixed (r6m), 1 plan_cspace linear first, 0 graph first")
    ap.add_argument("--ik", nargs=3, type=int, metavar=("BATCH", "SEEDS", "ITERS"),
                    default=[ServiceCfg.ik_batch, ServiceCfg.ik_seeds, ServiceCfg.ik_iters],
                    help="the batched IK solver for grip ranking (step 4); BATCH 0: none")
    a = ap.parse_args(argv)
    if a.op == "serve":
        serve(a.sock, ServiceCfg(tip_protrude=a.tip_protrude, tip_max=a.tip_max, tip_step=a.tip_step, retry_tip_max=a.retry_tip_max,
                                 graph_attempt=a.graph_attempt, ik_batch=a.ik[0], ik_seeds=a.ik[1], ik_iters=a.ik[2]), a.arms)
    else:
        print(json.dumps(Client(a.sock).send({"op": a.op}), indent=1))


if __name__ == "__main__":
    main()
