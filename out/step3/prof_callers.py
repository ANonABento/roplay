"""Who calls today's joint planner (plan_joint_path) and the IK, on one look (split on, no planner)."""
import cProfile
import os
import pstats
import sys

sys.path.insert(0, "scripts")
from curobo_rehearsal_e2e import _joints, looks_of  # noqa: E402

from roplay.sim.rehearse import rehearse_grips  # noqa: E402
from roplay.sim.tabletop import load  # noqa: E402

s, n = sys.argv[1], sys.argv[2]
sf, item, jf, arm, probe = looks_of(s)[n]
os.environ["ROPLAY_LIFT_PROBE"] = "on" if probe else "off"
meas = load(sf)
joints = _joints(meas, jf)
pr = cProfile.Profile()
pr.enable()
rehearse_grips(meas, item, joints, arms=[arm], prior=False, split="on")
pr.disable()
st = pstats.Stats(pr)
st.sort_stats("cumulative").print_callers(r"plan_joint_path|ik.py:\d+\(solve\)|fit_grip|line_reach")
