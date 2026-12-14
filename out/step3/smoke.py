import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ["ROPLAY_LIFT_PROBE"] = "off"
from roplay.sim.curobo_service import Backend, CuroboLegs, LocalClient, ServiceCfg
from roplay.sim.rehearse import rehearse_grips
from roplay.sim.tabletop import load

arms = sys.argv[1:] or ["right"]
t = time.perf_counter()
be = Backend(ServiceCfg(), arms=arms)
print("warm", be.warm, round(time.perf_counter() - t, 1))
legs = CuroboLegs(LocalClient(be))
a1 = Path("data/robot/a1")
meas = load(a1 / "cube_1205/scene.yaml")
for split in ("carry", True):
    legs.records.clear()
    t = time.perf_counter()
    out = rehearse_grips(meas, "obj_4", dict(meas.views[0].joints), arms=["right"], prior=False, split=split, planner=legs)
    print("split", split, "ok", out["ok"], out.get("why"), "grip", out["pick"]["data"].get("grip"), round(time.perf_counter() - t, 1), "s")
    for r in legs.records:
        print(json.dumps(r, default=str))
    print(legs.summary())
print(be.gpu())
