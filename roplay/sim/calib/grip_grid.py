"""Replay the robot's real 12-04/12-05 grips in the twin over a grid of contact physics.

    python -m roplay.sim.calib.grip_grid                     # the full grid, every try (3 workers)
    python -m roplay.sim.calib.grip_grid --only side --quick  # a few points

Each try is a real pick (data/robot/grip_tries/*, data/robot/a1/cube_right_1641): the scene the robot
measured, its joints before the pick and the grip it ran, pinned. The twin rehearses look -> pick
-> carry to the bin once with that grip (nominal contact), the close -> lift -> carry segment is
recorded (roplay.sim.grip_draws), and the segment is played again under every grid point. A grid
point passes when the twin's verdict matches the robot on every try: the 12-05 side25 cube slips,
the side50 cube and the top grips hold, the full can (0.37 kg; the eyes said 0.05) is lost at the lift.
(12-06 replay with every grip pinned: no point of mu 0.3-0.8 x 20-30 N x torsion 1-20 mm matches all of
them -- the can holds at every one, the 12-04 12:59 topa cube slips below mu 0.55 while the side25 cube
holds from mu 0.475; tries with the hand far off the plan, contact_test False, don't count.)

The item's physics in the replay is its best estimate, not the rehearsal's fail-safe end (the grid
is fitting the contact, not checking a plan): the cube at the catalogue's 0.105 kg, the can at 0.37 kg.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from roplay.embodiment.profile import REPO_ROOT
from roplay.sim.grip_draws import ContactDraw

TRY_DIR = REPO_ROOT / "data" / "robot" / "grip_tries"


@dataclass(frozen=True)
class RealGrip:
    name: str
    scene: Path
    joints: Optional[Path]
    item: str
    grip: str  # the grip the robot ran (pinned)
    held: bool  # what the robot did with it: held through the lift (and carry) or lost
    real_stall_m: float  # the robot's settled width reading after the close
    mass: Optional[float] = None  # the item's real mass, if the scene's is wrong
    note: str = ""
    grasp_err_m: float = 0.0  # the robot's measured hand vs the planned grasp point (its grasp_log)

    @property
    def contact_test(self) -> bool:
        """The real outcome says something about the contact: the hand got to the planned grasp (the twin
        replays the plan, not the robot's miss)."""
        return self.grasp_err_m <= MAX_GRASP_ERR_M


MAX_GRASP_ERR_M = 0.02  # past this the real hand closed somewhere else than the twin's plan


REAL_GRIPS = [
    RealGrip("side25_1643", REPO_ROOT / "data/robot/a1/cube_right_1641/scene.yaml",
             REPO_ROOT / "data/robot/a1/cube_right_1641/start_joints.json", "obj_2", "r:side25@f1^12~", False, 0.0814,
             note="12-05 16:43 cube, 25 deg side grip 36 mm off centre: slipped at the lift (reading 67.9 mm after)"),
    RealGrip("side50_1713", TRY_DIR / "side50_1713/scene.yaml", TRY_DIR / "side50_1713/start_joints.json", "obj_3",
             "r:side50@f1^12~", True, 0.0819, note="12-05 17:13 cube, 50 deg side grip 27 mm off centre: held, carried, dropped in the bin"),
    RealGrip("topa_spot2_1250", TRY_DIR / "topa_spot2_1250/scene.yaml", TRY_DIR / "topa_spot2_1250/start_joints.json",
             "obj_3", "r:topa", True, 0.0828, note="12-05 12:50 cube at spot 2, top grip: held"),
    RealGrip("topa_0905", TRY_DIR / "topa_0905/scene.yaml", TRY_DIR / "topa_0905/start_joints.json", "obj_4",
             "r:topa~", True, 0.0832, note="12-05 09:05 cube, top grip: held"),
    RealGrip("can_1204_0953", TRY_DIR / "can_1204_0953/scene.yaml", TRY_DIR / "can_1204_0953/start_joints.json", "obj_2", "r:side10@+35~", False, 0.0710,
             mass=0.37, note="12-04 09:53 full can (0.37 kg; the eyes said 0.05), side grip: squeezed out at the lift (joints: the 10:24 try's, same crouch; none logged for 09:53)"),
    # more ramp-close tries (after b6352f5) from the Thor's a1 logs (~/roplay_data/thor_1205/roplay/a1)
    RealGrip("topa_1204_1259", TRY_DIR / "topa_1204_1259/scene.yaml", TRY_DIR / "topa_1204_1259/start_joints.json",
             "obj_2", "r:topa", True, 0.0927, grasp_err_m=0.0095,
             note="12-04 12:59 cube (81 x 80 mm seen), top grip: held, carried, dropped in the bin"),
    RealGrip("topb_1204_1212", TRY_DIR / "topb_1204_1212/scene.yaml", TRY_DIR / "topb_1204_1212/start_joints.json",
             "obj_2", "r:topb", False, 0.0874, grasp_err_m=0.0326,
             note="12-04 12:12 cube, top grip b: slipped at the lift -- but the hand stopped 28 mm above the planned "
                  "grasp (measured 33 mm off): a shallow grip the twin's plan doesn't make; not a contact test"),
    RealGrip("sock_1202_0616", TRY_DIR / "sock_1202_0616/scene.yaml", None, "sock_0", "r:side10^26~", False, 0.0397,
             grasp_err_m=0.0008, note="12-02 06:16 sock roll (soft; the twin's is a rigid cylinder), side grip: slipped "
                                     "at the lift (no joints logged: the twin's start pose)"),
]

# The asked-for ranges (mu 0.4-1.5, 20-40 N, torsion 1-20 mm) plus a lower band: at 0.105 kg nothing in
# the asked-for box drops the side25 cube, so the grid reaches down to where it does.
GRID = dict(mu=(0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1.1, 1.5), squeeze_n=(10.0, 15.0, 20.0, 25.0, 30.0, 40.0),
            torsion=(0.0005, 0.001, 0.003, 0.006, 0.01, 0.02), multiccd=(True, False))
# The cube's side25 / side50 split sits between mu 0.3 and 0.5 on the coarse grid: this one resolves it.
FINE = dict(mu=(0.35, 0.4, 0.425, 0.45, 0.475, 0.5), squeeze_n=(15.0, 20.0, 25.0, 30.0, 40.0),
            torsion=(0.002, 0.003, 0.006, 0.02), multiccd=(True, False))
QUICK = dict(mu=(0.5, 1.5), squeeze_n=(30.0, 40.0), torsion=(0.003, 0.02), multiccd=(True,))


def grid_draws(grid: Dict[str, Sequence]) -> List[ContactDraw]:
    return [ContactDraw(mu=mu, squeeze_n=f, torsion=t, multiccd=mc)
            for mu, f, t, mc in itertools.product(grid["mu"], grid["squeeze_n"], grid["torsion"], grid["multiccd"])]


def load_meas(rg: RealGrip):
    import yaml

    from roplay.sim.tabletop import TabletopMeas

    d = yaml.safe_load(rg.scene.read_text())
    meas = TabletopMeas(**d)
    for it in meas.items:
        if it.name == rg.item and rg.mass is not None:
            it.mass, it.mass_std = rg.mass, None
    return meas


def nominal_segment(rg: RealGrip, fail_safe: bool = False):
    """The twin's rehearsal of this real pick with its grip pinned (nominal contact), recorded."""
    import tempfile

    from roplay.sim.grip_draws import SegmentRecorder
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import pose_stds, to_scene

    os.environ.setdefault("ROPLAY_DATA", tempfile.mkdtemp(prefix="grip_grid_"))  # the twin's grip log
    meas = load_meas(rg)
    joints = json.loads(rg.joints.read_text()) if rg.joints else None
    r = SimRobot(scene=to_scene(meas, fail_safe=fail_safe), start_joints=joints, sensor_noise=False)
    sk = SimSkills(r, stationary=True, allow_torso=False, arms=["right"])
    sk.pose_std = pose_stds(meas)
    sk.only_grip = rg.grip
    sk.at = "table"
    rec = SegmentRecorder(r, sk, rg.item).attach()
    _, objs = sk.look("table")
    obj = next(o for o in objs if o.object_id == rg.item)
    pick = sk.pick(obj)
    pinned = True
    if pick.stage == "plan" and "isn't available" in (pick.say or ""):
        # grip names changed since that day (12-04: "side10@+35~"): the twin's own first choice, said so
        pinned = False
        pick = sk.pick(obj)
    data = pick.data or {}
    out = {"pinned": pinned, "pick": pick.status, "stage": pick.stage, "say": pick.say, "grip": data.get("grip"),
           "gap_m": data.get("gap_m"), "stall_expected_m": data.get("stall_expected_m"),
           "grasp_rel_item": data.get("grasp_rel_item")}
    if pick.ok:
        drop = sk.discard(obj)
        out["drop"] = drop.status
    rec.detach()
    return rec.segment(out), out


def run_try(args) -> Dict:
    from roplay.sim.grip_draws import calibrate_squeeze, run_draw

    rg, draws = args
    t0 = time.perf_counter()
    seg, nom = nominal_segment(rg)
    out = {"try": rg.name, "real_held": rg.held, "contact_test": rg.contact_test, "real_stall_m": rg.real_stall_m, "nominal": nom,
           "nominal_s": round(time.perf_counter() - t0, 1)}
    if seg is None:
        out["error"] = "the twin never closed on it"
        return out
    out["segment_s"] = round(seg.secs, 2)
    out["marks_s"] = {k: round(v * seg.model.opt.timestep, 2) for k, v in seg.marks.items()}
    out["squeeze_n_per_nm"] = calibrate_squeeze(seg)
    out["draws"] = [run_draw(seg, d).to_dict() | {"key": [d.mu, d.squeeze_n, d.torsion, d.multiccd]} for d in draws]
    return out


def passing(results: List[Dict]) -> Dict[tuple, bool]:
    """grid point -> the twin matched the robot on every try."""
    keys: Dict[tuple, bool] = {}
    for r in results:
        for d in r.get("draws", []):
            k = tuple(d["key"])
            if r.get("contact_test", True):
                keys[k] = keys.get(k, True) and (d["held"] == r["real_held"])
    return keys


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", help="substring of the try names")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--fine", action="store_true", help="the fine grid round the cube's split")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default=None, help="write every result here (json)")
    a = ap.parse_args(argv)
    tries = [t for t in REAL_GRIPS if not a.only or a.only in t.name]
    draws = grid_draws(QUICK if a.quick else FINE if a.fine else GRID)
    jobs = [(t, draws) for t in tries]
    if a.workers <= 1:
        res = [run_try(j) for j in jobs]
    else:
        with ProcessPoolExecutor(min(a.workers, len(jobs))) as ex:
            res = list(ex.map(run_try, jobs))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    for r in res:
        print(r["try"], "real", "held" if r["real_held"] else "lost", "| nominal:", r["nominal"], r.get("error", ""),
              "| segment", r.get("segment_s"), "s, marks", r.get("marks_s"), "| N per N*m", r.get("squeeze_n_per_nm"))
        for d in r.get("draws", [])[:: max(1, len(r.get("draws", [])) // 12)]:
            print("   ", d["draw"], "held" if d["held"] else f"lost@{d['lost_at']}", f"stall {d['stall_m']}",
                  f"shift {d['shift_mm']} mm turn {d['turn_deg']} deg squeeze {d['squeeze_n']} N ({d['wall_s']} s)")
    ok = passing(res)
    print(f"grid points matching the robot on all {len(res)} tries: {sum(ok.values())}/{len(ok)}")
    for k, v in sorted(ok.items()):
        if v:
            print("   PASS", k)


if __name__ == "__main__":
    main()
