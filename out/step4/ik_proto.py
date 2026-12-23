"""Prototype: batched IK on the service's warm planner (MotionPlanner.ik_solver.solve_pose), batch sizes and time."""
import time

import numpy as np
import torch

from roplay.sim.curobo_service import Backend, ServiceCfg

be = Backend(ServiceCfg(retry_tip_max=0), arms=("right",))
p = be.planners["right"]
mp = p.mp
ik = mp.ik_solver
print("ee / tool frames", mp.tool_frames, "joint names", mp.joint_names)
print("ik cfg num_seeds", getattr(ik.config, "num_seeds", None), "max_goalset", getattr(ik.config, "max_goalset", None))
from curobo._src.types.tool_pose import GoalToolPose  # noqa: E402
from curobo.types import JointState  # noqa: E402

names = mp.joint_names
q0 = torch.zeros((1, len(names)), device="cuda")
q0[0, 3] = -1.2
st = mp.compute_kinematics(JointState.from_position(q0.view(1, 1, -1), joint_names=names))
tp = st.tool_poses.get_link_pose(mp.tool_frames[0])
P0, Q0 = tp.position.view(-1).cpu().numpy(), tp.quaternion.view(-1).cpu().numpy()
print("fk", P0, Q0)
for B in (1, 8, 32, 96, 96, 128, 128):
    pos = torch.tensor(P0, dtype=torch.float32, device="cuda").view(1, 3).repeat(B, 1)
    pos += torch.randn_like(pos) * 0.05
    quat = torch.tensor(Q0, dtype=torch.float32, device="cuda").view(1, 4).repeat(B, 1)
    goal = GoalToolPose(tool_frames=[mp.tool_frames[0]], position=pos.view(B, 1, 1, 1, 3), quaternion=quat.view(B, 1, 1, 1, 4))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        r = ik.solve_pose(goal)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1e3
        print(B, f"{ms:.1f} ms", "success", int(r.success.sum()), tuple(r.success.shape), "sol", tuple(r.solution.shape),
              "perr", tuple(getattr(r, "position_error", torch.zeros(1)).shape), flush=True)
    except Exception as e:  # noqa: BLE001
        print(B, "error", type(e).__name__, str(e)[:300], flush=True)
