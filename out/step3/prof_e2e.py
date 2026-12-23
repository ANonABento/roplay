"""Where does a split + cuRobo rehearsal spend its wall time? cProfile per look, then inclusive time of the
main pieces (they nest: grip choice contains IK; percentages are of the look's total)."""
import cProfile
import json
import os
import pstats
import sys
import time

sys.path.insert(0, "scripts")
from curobo_rehearsal_e2e import _joints, looks_of  # noqa: E402

from roplay.sim.curobo_service import Client, CuroboLegs, SOCK, warm_client  # noqa: E402
from roplay.sim.rehearse import rehearse_grips  # noqa: E402
from roplay.sim.tabletop import load  # noqa: E402

PIECES = [  # (label, file suffix, function)
    ("rehearse_grips (total)", "sim/rehearse.py", "rehearse_grips"),
    ("grip choice: stance.plan_with", "motion/stance.py", "plan_with"),
    ("  stance._verify", "motion/stance.py", "_verify"),
    ("  stance._reach_miss", "motion/stance.py", "_reach_miss"),
    ("line_reach (pick IK lines)", "motion/grab.py", "line_reach"),
    ("rehearse_poses (IK along poses)", "motion/cartesian.py", "rehearse_poses"),
    ("ArmIK.solve (all IK calls)", "motion/ik.py", "solve"),
    ("fit_grip", "motion/fingers.py", "fit_grip"),
    ("joint_reach_clear", "motion/grab.py", "joint_reach_clear"),
    ("plan_joint_path", "motion/jointplan.py", "plan_joint_path"),
    ("_home", "sim/rehearse.py", "_home"),
    ("SimRobot._step (physics)", "sim/robot.py", "_step"),
    ("mj_step (MuJoCo)", "~", "<built-in method mujoco._functions.mj_step>"),
    ("ClearanceGate.on_step", "sim/gate.py", "on_step"),
    ("SplitRun._end_leg", "sim/split.py", "_end_leg"),
    ("TrajectoryGate.check_leg", "sim/gate_traj.py", "check_leg"),
    ("CuroboLegs.__call__ (client + service)", "sim/curobo_service.py", "__call__"),
    ("  socket recv (waiting on the service)", "~", "<method 'recv' of '_socket.socket' objects>"),
    ("load (scene)", "sim/tabletop.py", "load"),
]


def main():
    only = sys.argv[1:]
    sets = {"golden": ["cube_1205/right", "cube_right_1641/right", "cube_left_1446/left"],
            "live": ["live14/right", "live4/right"]}
    sets = {k: v for k, v in sets.items() if not only or k in only}
    client = Client(SOCK, timeout_s=10)
    assert client.send({"op": "stats"}) is not None, "no service"
    warm_client()
    rows = {}
    for s, names in sets.items():
        L = looks_of(s)
        for n in names:
            if n not in L:
                print("no look", n)
                continue
            sf, item, jf, arm, probe = L[n]
            os.environ["ROPLAY_LIFT_PROBE"] = "on" if probe else "off"
            meas = load(sf)
            joints = _joints(meas, jf)
            for mode in ("split", "curobo"):
                planner = CuroboLegs(client) if mode == "curobo" else None
                pr = cProfile.Profile()
                t0 = time.perf_counter()
                pr.enable()
                out = rehearse_grips(meas, item, joints, arms=[arm], prior=False, split="on", planner=planner)
                pr.disable()
                wall = time.perf_counter() - t0
                st = pstats.Stats(pr).stats
                got = {}
                for label, fsuf, fn in PIECES:
                    tot = 0.0
                    for (f, line, func), (cc, nc, tt, ct, callers) in st.items():
                        if func == fn and (fsuf == "~" or f.endswith(fsuf)):
                            # inclusive time, without double counting recursion: only the outermost calls
                            tot += ct if not any(k[2] == fn and (fsuf == "~" or k[0].endswith(fsuf)) for k in callers) else 0
                    got[label] = round(tot, 3)
                rows[f"{n} {mode}"] = {"wall_s": round(wall, 3), "ok": bool(out.get("ok")), "pieces_s": got}
                print(f"\n== {n} {mode}: {'PASS' if out.get('ok') else 'FAIL'} wall {wall:.2f} s (profiled)", flush=True)
                for label, v in got.items():
                    print(f"  {label:44s} {v:7.3f} s  {100 * v / wall:5.1f} %")
                if n == "cube_1205/right" and mode == "curobo":
                    pstats.Stats(pr).sort_stats("cumulative").print_stats(45)
    json.dump(rows, open(f"out/step3/prof_e2e{'_' + '_'.join(only) if only else ''}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
