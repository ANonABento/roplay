"""Scratch: how many covering spheres the fingertip links need for a given protrusion."""
import json
import sys

from roplay.sim import curobo_export as ce
from roplay.sim.robot import SimRobot
from roplay.sim.tabletop import load, to_scene

s = json.load(open(sys.argv[1] + "/legs.json"))["summary"]
m = SimRobot(scene=to_scene(load(s["scene"])), start_joints=s["start_joints"], sensor_noise=False).m
print("FIT_KS", ce.FIT_KS)
for name in ("gripper_r_outer_link4", "gripper_r_inner_link4"):
    b = m.body(name).id
    for pro, mx in ((0.008, 48), (0.005, 64), (0.004, 96)):
        S = ce.fit_link_spheres(m, b, protrude=pro, max_spheres=mx)
        c = ce.sphere_coverage(m, b, S)
        print(name, pro, mx, "->", c["n"], "spheres, protrusion", c["protrusion_max_m"], "under", c["under_max_m"])
