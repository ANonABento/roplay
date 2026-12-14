"""Record one look's leg requests, then replay them against backends with different settings."""
import copy
import json
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ["ROPLAY_LIFT_PROBE"] = "off"
import numpy as np

from roplay.sim.curobo_service import Backend, CuroboLegs, LocalClient, ServiceCfg

REC = Path("out/step3/reqs_cube_1205.pkl")


class Rec(LocalClient):
    def __init__(self, be):
        super().__init__(be)
        self.msgs = []

    def send(self, msg):
        self.msgs.append(copy.deepcopy(msg))
        return super().send(msg)


if not REC.exists():
    from roplay.sim.rehearse import rehearse_grips
    from roplay.sim.tabletop import load

    be = Backend(ServiceCfg(), arms=["right"])
    c = Rec(be)
    legs = CuroboLegs(c)
    meas = load(Path("data/robot/a1/cube_1205/scene.yaml"))
    rehearse_grips(meas, "obj_4", dict(meas.views[0].joints), arms=["right"], prior=False, split="carry", planner=legs)
    REC.write_bytes(pickle.dumps(c.msgs))
    print("recorded", len(c.msgs))
    sys.exit(0)

msgs = pickle.loads(REC.read_bytes())
variant = sys.argv[1]
kw = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
cfg = ServiceCfg(**kw)
be = Backend(cfg, arms=["right"], log=lambda *a: None)
import torch

for m in msgs:
    if m["op"] == "put":
        be.put(m)
plans = [m for m in msgs if m["op"] == "plan"]
res = {}
for k, m in enumerate(plans):
    leg = m["leg"]
    if variant == "novoxel":
        leg = dict(leg, voxel=None)
    if variant == "nomesh":
        leg = dict(leg, world={kk: v for kk, v in leg["world"].items() if kk != "mesh"})
    T = []
    for rep in range(6):
        out = be.plan(leg)
        T.append(out["ms"])
    res[f"{k}:{leg['stage']}"] = {"ok": out["ok"], "world": np.median([t["world"] for t in T[1:]]).round(1),
                                  "plan": np.median([t["plan"] for t in T[1:]]).round(1), "split": out.get("split"),
                                  "att": out.get("attempts")}
print(variant, kw, json.dumps(res, default=str))
print(be.gpu())
