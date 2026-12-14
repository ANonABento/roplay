"""Replay the robot's 12-12 11:36 full-can pick in the twin (docs/research/pick_fixes_1212.md section 0).

The real pick's own look (scene, start joints) from data/robot/grip_tries/can_1212_1136/pick.json, the grip pinned
(l:side20@-35^34, as the real run pinned it), the plan made on what the eyes saw (a 72 x 118 mm cylinder, 0.385 kg),
the physics on a chosen truth:

    --truth eyes    the rehearsal's world: the eyes' cylinder (the twin said "held")
    --truth can     the real can: the 355 ml mesh (66 mm body, tapered shoulder; configs/items/soda_can_355), 0.37 kg
    --truth cyl66   a plain 66 x 122 mm cylinder, 0.37 kg
    --dxy dx,dy     the real can that far off the eyes' centre (m; the eyes' spread was 7 mm)
    --lag-mm 2.3    after the close, the command this far inside the settled reading (the real close: 68.2 / 70.5)
    --no-miss       the narrow-stall miss off (grab.STALL_MISS_TOL_M), to see the squeeze alone
    env HOLD=0      the finger fit's hold line off (the grip geometry the robot ran; on, the fit holds the can deeper)
    env ROPLAY_GRIP_SQUEEZE=0   stop at the first stall (before 12-12)

Prints one JSON line: the outcome, the close's steps (commanded, settled), the squeeze (N, mean of the two fingers,
right after the close), where the can ended.

    PYTHONPATH=. .venv/bin/python scripts/analysis/replay_pick_1212.py --truth cyl66
"""
import argparse
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "data" / "robot" / "grip_tries" / "can_1212_1136" / "pick.json"
ITEM = "obj_3"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", default="can", choices=["eyes", "can", "cyl66"])
    ap.add_argument("--mass", type=float, default=0.37)
    ap.add_argument("--mu", type=float, default=None, help="the can's friction (default: the scene's 0.4)")
    ap.add_argument("--dxy", default="0,0")
    ap.add_argument("--grip", default="l:side20@-35^34")
    ap.add_argument("--free", action="store_true", help="no pinned grip: the planner's own choice")
    ap.add_argument("--lag-mm", type=float, default=None)
    ap.add_argument("--no-miss", action="store_true")
    a = ap.parse_args()

    if os.environ.get("HOLD") is not None:
        from roplay.motion import fingers as F

        F.calibration.cache_clear()
        orig = F.calibration.__wrapped__

        def cal(pid="agibot_g2_omnipicker"):
            c = orig(pid)
            c["hold_depth_m"] = float(os.environ["HOLD"])
            return c

        F.calibration = cal
    if a.no_miss:
        import roplay.motion.grab as G

        G.STALL_MISS_TOL_M = 1.0
    from roplay.embodiment.end_effector import ParallelGripper
    from roplay.sim.grip_draws import _finger_bodies, finger_squeeze
    from roplay.sim.rehearse import run_pick_place
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import TabletopMeas, pose_stds, to_scene

    log = json.loads(LOG.read_text())
    meas = TabletopMeas(**log["scene"])
    meas.views = []
    eyes = meas.item(ITEM).model_copy(deep=True)
    it = meas.item(ITEM)
    dx, dy = map(float, a.dxy.split(","))
    it.x, it.y = it.x + dx, it.y + dy
    if a.truth == "can":
        it.shape, it.mesh, it.dims, it.kind = "mesh", "soda_can_355", [0.066, 0.066, 0.122], "can"
    elif a.truth == "cyl66":
        it.dims = [0.033, 0.122]
    if a.truth != "eyes":
        it.mass, it.mass_std = a.mass, None
    if a.mu is not None:
        it.friction = a.mu
    it.friction_std = None
    r = SimRobot(scene=to_scene(meas), start_joints=dict(log["start_joints"]), sensor_noise=False)
    sk = SimSkills(r, stationary=True, allow_torso=False, arms=["left", "right"])
    sk.pose_std = pose_stds(meas)
    if not a.free:
        sk.only_grip = a.grip
    see = sk.perceive

    def perceive(place):  # the planner sees what the eyes saw (the plan the robot ran), whatever the physics' truth
        out = see(place)
        for k, o in enumerate(out):
            if o.object_id == ITEM:
                h = eyes.dims[1]
                out[k] = o.model_copy(update=dict(pose=(eyes.x, eyes.y, float(meas.table.height) + h / 2, 0.0),
                                                  extents=(2 * eyes.dims[0], 2 * eyes.dims[0], h), shape="cylinder"))
        return out

    sk.perceive = perceive
    grasp, squeeze = ParallelGripper.grasp, {}
    lag = None if a.lag_mm is None else a.lag_mm / 1000

    def close(self, *args, **kw):
        grasp(self, *args, **kw)
        if lag is not None and self.steps:
            got = self.steps[-1][1]
            self._send_width(got - lag)
            self._grasp_target = got - lag
            self.steps.append((round(got - lag, 4), round(self._settled_width(), 4)))
        side = "l" if "left" in self.name else "r"
        squeeze["close_n"] = finger_squeeze(r.m, r.d, r.m.body(ITEM).id, _finger_bodies(r.m, side))
        squeeze["steps"] = list(self.steps)

    ParallelGripper.grasp = close
    arm_names = [j for arm in r.profile.arms.values() for j in arm.joints]
    home = dict(zip(arm_names, r.joint_positions(arm_names), strict=True))
    sk.rest = home
    t0, z0 = time.time(), float(r.d.body(ITEM).xpos[2])
    out = run_pick_place(r, sk, ITEM, home)
    pk = (out.get("pick") or {}).get("data") or {}
    dr = out.get("drop") or {}
    print(json.dumps({"truth": a.truth, "mass": it.mass, "mu": it.friction, "dxy": [dx, dy], "ok": out.get("ok"),
                      "why": out.get("why"), "grip": pk.get("grip"), "grasp_rel_item": pk.get("grasp_rel_item"),
                      "squeeze_plan": pk.get("squeeze"), "width_check": pk.get("width_check"),
                      "pick_say": (out.get("pick") or {}).get("say"), "drop_say": dr.get("say"),
                      "item_end": [round(float(v), 3) for v in r.d.body(ITEM).xpos],
                      "item_rose_m": round(float(r.d.body(ITEM).xpos[2]) - z0, 3), "squeeze": squeeze,
                      "secs": round(time.time() - t0, 1)}, default=str))


if __name__ == "__main__":
    main()
