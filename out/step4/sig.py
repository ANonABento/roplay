import inspect

from curobo._src.motion.motion_planner_cfg import MotionPlannerCfg
from curobo._src.solver.solver_ik_cfg import IKSolverCfg

print(inspect.signature(IKSolverCfg.create))
sig = inspect.signature(MotionPlannerCfg.create)
for k in ("ik_optimizer_configs", "ik_transition_model", "position_tolerance", "orientation_tolerance", "num_ik_seeds",
          "max_batch_size", "random_seed", "transition_model_config_instance_type",
          "cost_manager_config_instance_type", "device_cfg"):
    print(k, sig.parameters[k].default)
src = inspect.getsource(MotionPlannerCfg.create)
i = src.find("def create")
print(src[src.find("robot_config = RobotCfg"):][:200])
