import numpy as np

import tests.test_curobo_service as T
from roplay.sim.split import _same

tw = T.twin.__wrapped__() if hasattr(T.twin, "__wrapped__") else None
from roplay.sim.robot import SimRobot
from roplay.sim.tabletop import BinMeas, ItemMeas, TableMeas, TabletopMeas, to_scene

meas = TabletopMeas(table=TableMeas(near_x=0.46, height=0.76), bin=BinMeas(x=0.66, y=-0.55, size=(0.25, 0.2, 0.15), z=0.76),
                    items=[ItemMeas(name="cube_0", kind="thing", shape="box", dims=[0.075, 0.075, 0.075], x=0.64,
                                    y=-0.12, yaw=0.0, mass=0.1)])
twin = SimRobot(scene=to_scene(meas), sensor_noise=False)
p = T._Planner(lambda leg: None)
sr, leg, q0, q1 = T._split_run(twin, p)
qs, qe = leg.q_start(), leg.q_end()
alt = []
for k, t in enumerate(np.linspace(0, 1, 60)):
    q = {j: qs[j] + t * (qe[j] - qs[j]) for j in qs}
    alt.append(q)
print(_same(alt[0], qs), _same(alt[-1], qe))
print({k: (alt[-1][k], qe[k]) for k in qe if abs(alt[-1][k] - qe[k]) > 1e-6})
