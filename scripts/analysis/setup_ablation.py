"""12-13: split the self-calibrated scorecard's change into its parts (twin). From the setup twin test's session files
(scripts/rally_setup_eval.py --session-dir SRC) write three session dirs rally_eval --session-dir reads:

  null       the hand-entered state through the session path (truth = the spot, table 0.76, belief = truth, the
             nominal stance): must reproduce the base exactly (a plumbing check)
  calib      the robot on the spot, table 0.76, the belief off by each seed's measured fit error (fit vs truth)
  place      the setup's final placement + the seed's table height + its crouch, the table known exactly

    PYTHONPATH=. python scripts/analysis/setup_ablation.py out/ping_pong/setup_cal out/ping_pong/setup_abl
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def frame(d):
    from roplay.rally.geometry import TableFrame

    return TableFrame(np.array(d["R"], float), np.array(d["t"], float))


def as_dict(t):
    return {"R": np.asarray(t.R).tolist(), "t": np.asarray(t.t).tolist()}


def main(src, dst):
    from roplay.embodiment.profile import load_profile
    from roplay.rally.geometry import TableFrame
    from roplay.rally.head_depth import _robot
    from roplay.rally.table_setup import SESSION_VERSION, stance_for_table, target_stand

    bz = float(_robot().base_z)
    tgt = target_stand()
    prof = load_profile("agibot_g2_omnipicker")
    q_nom, _, _ = stance_for_table(prof, 0.76)
    nominal = TableFrame.behind_end(standoff=tgt["standoff"], y=tgt["y"], base_z=bz - 0.76)
    for kind in ("null", "calib", "place"):
        (Path(dst) / kind).mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(src).glob("cal_s*.json")):
        d = json.loads(f.read_text())
        tr = d["truth"]
        t_true = TableFrame.behind_end(standoff=tr["standoff"], y=tr["y"], base_z=bz - tr["table_h"], yaw=tr["yaw"])
        fit = frame(d["table"])
        # the fit's error as a table -> table map, applied to the spot's true table
        T_f, T_t, T_n = (np.block([[x.R, x.t[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]) for x in (fit, t_true, nominal))
        E = T_f @ np.linalg.inv(T_t) @ T_n
        calib_belief = TableFrame(E[:3, :3], E[:3, 3])
        spot = {"standoff": tgt["standoff"], "y": tgt["y"], "yaw": 0.0, "table_h": 0.76}
        rows = {"null": (spot, nominal, q_nom), "calib": (spot, calib_belief, q_nom),
                "place": (tr, t_true, d["posture"])}
        for kind, (truth, belief, posture) in rows.items():
            (Path(dst) / kind / f.name).write_text(json.dumps({
                "version": SESSION_VERSION, "source": f"ablation:{kind}", "table": as_dict(belief),
                "truth": {k: float(v) for k, v in truth.items()}, "posture": posture}))
    print("written", dst)


if __name__ == "__main__":
    main(*sys.argv[1:3])
