"""One scorecard case in the twin, run on the code under test (scripts/scorecard.py starts this with PYTHONPATH and
cwd set to that checkout). Prints one JSON line (the last line of stdout) and exits.

    grid  <scene.yaml> <item> <x,y> <joints.json>    rehearse_grips from the tucked start, 1 try, both arms, the
                                                     unseen-space check off (scratchpad/can_slip/rh.py's grid)
    agree <log.json> <outcomes.yaml> <as_run|current>   the real try replayed in the twin from the robot's own look,
                                                     joints and grip (roplay.sim.calib.replay.replay_one)

`agree as_run` turns off what the robot did not run that day when the code under test has it (the 12-12 pick fixes:
the squeeze past the stall, the narrow-stall miss, the hold line), so the verdict is the twin's physics on the
robot's own close. `current` is the code's own pick on the same inputs.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path


def _joints(path) -> dict:
    j = json.loads(Path(path).read_text())
    j = j.get("joints", j)
    return {k: float(v) for k, v in j.items() if isinstance(v, (int, float)) and ("_arm_" in k or "_body_" in k or "_head_" in k)}


def grid(scene: str, item: str, xy: str, joints: str) -> dict:
    os.environ.setdefault("ROPLAY_REHEARSAL_PAR", "off")
    from roplay.sim.rehearse import rehearse_grips
    from roplay.sim.tabletop import load

    m = load(scene)
    m.views = []
    for it in m.items:
        if it.name == item:
            it.x, it.y = map(float, xy.split(","))
    t0 = time.perf_counter()
    r = rehearse_grips(m, item, _joints(joints), arms=["left", "right"], tries=1)
    pick = r.get("pick") or {}
    return dict(ok=bool(r.get("ok")), why=None if r.get("ok") else str(r.get("why"))[:300],
                grip=(pick.get("data") or {}).get("grip"), picked=pick.get("status") == "done",
                slip_risk=bool(r.get("slip_risk")), secs=round(time.perf_counter() - t0, 1))


def _as_run() -> list:
    """Turn off what postdates the robot's runs, where the code has it. Returns what was turned off."""
    off = []
    os.environ["ROPLAY_GRIP_SQUEEZE"] = "0"  # the squeeze past the stall (12-12 pick fixes); ignored by older code
    try:
        import roplay.motion.grab as G

        if hasattr(G, "STALL_MISS_TOL_M"):
            G.STALL_MISS_TOL_M = 1.0
            off.append("narrow-stall miss")
    except ImportError:
        pass
    from roplay.motion import fingers as F

    orig = getattr(F.calibration, "__wrapped__", None)
    if orig is not None and "hold_depth_m" in orig("agibot_g2_omnipicker"):
        F.calibration.cache_clear()

        def cal(pid="agibot_g2_omnipicker"):
            c = dict(orig(pid))
            c["hold_depth_m"] = 0.0
            return c

        F.calibration = cal
        off.append("hold line")
    import roplay.motion as M

    if (Path(M.__file__).parent / "squeeze.py").exists():
        off.append("squeeze past the stall")
    return off


def agree(log: str, outcomes: str, mode: str) -> dict:
    import yaml

    off = _as_run() if mode == "as_run" else []
    from roplay.sim.calib import tries as T
    from roplay.sim.calib.replay import replay_one

    name = Path(log).stem
    lab = yaml.safe_load(Path(outcomes).read_text())["tries"][name]
    d = json.loads(Path(log).read_text())
    real = d["real"]
    t = datetime.strptime(d["t"], "%Y-%m-%d %H:%M:%S") if d.get("t") else datetime.strptime(name[:15], "%Y%m%d_%H%M%S")
    if d.get("start_joints"):
        joints, jsrc = {k: float(v) for k, v in d["start_joints"].items()}, "log start_joints"
    elif lab.get("joints"):
        joints, jsrc = _joints(Path.cwd() / lab["joints"]), lab["joints"]
    else:
        snaps = [p for ts, p in T._snapshots(T.LOG_DIR) if ts <= t]
        joints, jsrc = (T._arm_joints(snaps[-1]), f"snapshot {snaps[-1].name}") if snaps else (None, "none")
    it = next(i for i in d["scene"]["items"] if i["name"] == d["item"])
    steps = [tuple(s) for g in real.get("grasp_log", []) if g.get("kind") == "grasp_steps" for s in g["steps"]]
    grip = ((real.get("pick") or {}).get("data") or {}).get("grip") or real.get("grip")
    tr = T.Try(name=name, t=t, scene=d["scene"], item=d["item"], kind=lab["kind"], mass=float(it.get("mass", 0.0)),
               arms=d.get("arms") or ["right"], torso=bool(d.get("torso")), joints=joints, grip=grip, grasp_err_m=None,
               steps=steps, held=bool(lab["held"]))
    _tolerant_snap_close()
    t0 = time.perf_counter()
    r = replay_one(tr)
    pinned = True
    if r.twin_held is None and "isn't available" in str(r.twin_say):
        # the grip names changed since that day (12-02: 'r:side25@f0^26~'): the twin's own first choice, said so
        # (roplay/sim/calib/grip_grid.py does the same)
        pinned = False
        tr.grip = None
        r = replay_one(tr)
    return dict(twin_held=r.twin_held, real_held=bool(lab["held"]), twin_say=str(r.twin_say)[:240], twin_grip=r.twin_grip,
                real_grip=grip, pinned=pinned, twin_steps=[[round(a * 1e3, 1), round(b * 1e3, 1)] for a, b in r.twin_steps][:8],
                real_steps=[[round(a * 1e3, 1), round(b * 1e3, 1)] for a, b in steps][:8], close=tr.close,
                joints=jsrc, turned_off=off, secs=round(time.perf_counter() - t0, 1))


def _tolerant_snap_close() -> None:
    """replay._close_as("snap") swaps the gripper's pre-shape and ramp for lambdas that take one argument; the gripper
    now passes open_m= too (a TypeError on every 12-01 can). Same switch, any arguments."""
    import roplay.sim.calib.replay as R
    from roplay.embodiment.end_effector import ParallelGripper

    orig = dict(pre_shape=ParallelGripper.pre_shape, _ramp_to=ParallelGripper._ramp_to)

    def close_as(mode: str) -> None:
        if mode == "snap":
            ParallelGripper.pre_shape = lambda self, *a, **k: None
            ParallelGripper._ramp_to = lambda self, *a, **k: None
        else:
            ParallelGripper.pre_shape, ParallelGripper._ramp_to = orig["pre_shape"], orig["_ramp_to"]

    R._close_as = close_as


def main(argv) -> int:
    cmd, *args = argv
    try:
        out = {"grid": grid, "agree": agree}[cmd](*args)
    except Exception as e:  # noqa: BLE001 -- a crash is the case's result, with its reason
        import traceback

        traceback.print_exc()
        out = dict(ok=False, error=f"{type(e).__name__}: {e}"[:300])
    print(json.dumps(out, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
