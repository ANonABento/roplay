"""Step 4: where a rehearsal spends its wall time, per look. cProfile, inclusive times of the main pieces + the
top functions by own time.   prof_split.py SET [MODE: split|today|curobo4] [looks...]"""
import cProfile
import json
import os
import pstats
import sys
import time

sys.path.insert(0, "scripts")
from curobo_rehearsal_e2e import _joints, looks_of  # noqa: E402

from roplay.sim.rehearse import rehearse_grips  # noqa: E402
from roplay.sim.tabletop import load  # noqa: E402

PIECES = [("GrabPlanner.plan", "motion/stance.py", "plan"), ("plan_with", "motion/stance.py", "plan_with"),
          ("rank_grips", "sim/curobo_legs.py", "rank_grips"), ("ServiceLegs.reach", "sim/curobo_legs.py", "reach"),
          ("ServiceLegs.retreat", "sim/curobo_legs.py", "retreat"), ("_rrt_hook", "sim/curobo_legs.py", "_rrt_hook"),
          ("rehearse", "sim/rehearse.py", "rehearse"), ("_keepout", "sim/rehearse.py", "_keepout"),
          ("verify_in_scene", "motion/stance.py", "verify_in_scene"), ("chooser.choose", "motion/stance.py", "choose"),
          ("_reach_miss", "motion/stance.py", "_reach_miss"), ("_lines", "motion/stance.py", "_lines"),
          ("_unseen", "motion/stance.py", "_unseen"), ("clear_options", "motion/stance.py", "clear_options"),
          ("fit_fingers", "motion/stance.py", "fit_fingers"),
          ("grab", "motion/grab.py", "grab"), ("line_reach", "motion/grab.py", "line_reach"),
          ("turn_on_the_way", "motion/grab.py", "turn_on_the_way"), ("blend_corners", "motion/grab.py", "blend_corners"),
          ("joint_reach_clear", "motion/grab.py", "joint_reach_clear"), ("reach_path", "motion/grab.py", "reach_path"),
          ("plan_joint_path", "motion/jointplan.py", "plan_joint_path"),
          ("rehearse_poses", "motion/cartesian.py", "rehearse_poses"), ("straight_path", "motion/cartesian.py", "straight_path"),
          ("ArmIK.solve", "motion/ik.py", "solve"), ("ArmIK.step", "motion/ik.py", "step"),
          ("ArmIK.min_gap", "motion/ik.py", "min_gap"),
          ("pick", "sim/skills.py", "pick"), ("discard", "sim/skills.py", "discard"),
          ("_release_at", "sim/skills.py", "_release_at"),
          ("_transport", "sim/skills.py", "_transport"), ("_rise_and_retreat", "sim/skills.py", "_rise_and_retreat"),
          ("_retreat_path", "sim/skills.py", "_retreat_path"), ("_planned_home", "sim/skills.py", "_planned_home"),
          ("_carry_path", "sim/skills.py", "_carry_path"),
          ("_home", "sim/rehearse.py", "_home"), ("look", "sim/skills.py", "look"),
          ("SimRobot._step", "sim/robot.py", "_step"), ("mj_step", "~", "<built-in method mujoco._functions.mj_step>"),
          ("gate.on_step", "sim/gate.py", "on_step"), ("SplitRun._end_leg", "sim/split.py", "_end_leg"),
          ("timing.stream", "motion/timing.py", "stream"), ("SimRobot.__init__", "sim/robot.py", "__init__"),
          ("KeepOut.from_meas", "sim/keepout.py", "from_meas"),
          ("cuRobo asks", "sim/curobo_legs.py", "_ask"), ("path_clear", "motion/jointplan.py", "path_clear"),
          ("gate trial", "sim/curobo_legs.py", "trial"), ("socket recv", "~", "<method 'recv' of '_socket.socket' objects>")]


def main():
    s = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 else "split"
    names = sys.argv[3:]
    L = looks_of(s)
    names = names or list(L)
    rows = {}
    planner = None
    if mode == "curobo4":
        from roplay.sim.curobo_legs import ServiceLegs
        planner = ServiceLegs()
    for n in names:
        sf, item, jf, arm, probe = L[n]
        os.environ["ROPLAY_LIFT_PROBE"] = "on" if probe else "off"
        meas = load(sf)
        joints = _joints(meas, jf)
        if mode == "curobo4":
            planner = ServiceLegs()
            planner.look = n
        pr = cProfile.Profile()
        t0 = time.perf_counter()
        pr.enable()
        kw = {} if mode == "today" else {"split": "on"}
        if planner is not None:
            kw["planner"] = planner
        try:
            out = rehearse_grips(meas, item, joints, arms=[arm], prior=False, **kw)
        except Exception as e:  # noqa: BLE001 -- (today's SafetyViolation on live10 / rand_036 / rand_038)
            out = {"ok": None, "why": f"error {type(e).__name__}: {e}", "tries": []}
        pr.disable()
        wall = time.perf_counter() - t0
        st = pstats.Stats(pr).stats
        got = {}
        for label, fsuf, fn in PIECES:
            tot = 0.0
            for (f, line, func), (cc, nc, tt, ct, callers) in st.items():
                if func == fn and (fsuf == "~" or f.endswith(fsuf)):
                    tot += ct if not any(k[2] == fn and (fsuf == "~" or k[0].endswith(fsuf)) for k in callers) else 0
            got[label] = round(tot, 3)
        own = sorted(((v[2], f"{k[0].split('/')[-1]}:{k[1]}:{k[2]}") for k, v in st.items()), reverse=True)[:25]
        rows[n] = {"wall": wall, "ok": out.get("ok"), "tries": out.get("tries"), "pieces": got, "own": own}
        print(f"\n== {n} {mode}: {'PASS' if out.get('ok') else 'FAIL'} wall {wall:.2f} "
              f"tries {[t['grip'] for t in out.get('tries', [])]}", flush=True)
        for label, v in got.items():
            if v:
                print(f"  {label:28s} {v:7.3f} s {100 * v / wall:5.1f} %")
        print("  own time:")
        for v, k in own[:15]:
            print(f"    {v:7.3f} {k}")
        json.dump(rows, open(f"out/step4/prof_{s}_{mode}.json", "w"), indent=1, default=str)


main()
