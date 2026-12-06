from roplay.sim.curobo_plan import v2_robot_cfg
from roplay.sim.curobo_service import CACHE_DIR, ServiceCfg, robot_cfg, service_model

m, P = service_model()
rc, note = robot_cfg(m, P, "right", ServiceCfg())
k1 = rc["robot_cfg"]["kinematics"]
print("v1 locks", len(k1["lock_joints"]), [j for j in k1["lock_joints"] if "gripper_r" in j])
rc2 = v2_robot_cfg(rc, CACHE_DIR / "urdf")
k = rc2["robot_cfg"]["kinematics"]
print("v2 locks", k["lock_joints"])
print("cspace", k["cspace"]["joint_names"])
print(k["base_link"], k["tool_frames"], k["collision_link_names"])
