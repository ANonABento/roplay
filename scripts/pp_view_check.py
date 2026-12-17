"""Read-only check of the ping pong setup's head choice (12-17, pp8): no robot connection, nothing moves.

From the latest (or given) setup session (its table and posture), the robot's body as a sensors run recorded it, and
the robot's stereo lens (the check stage's stereo_calib.json), the head pose the setup picks

* as before pp8: judged in the stance posture (torso leaned ~21 deg forward), which the robot never takes, and
* as now: judged in the robot's measured body, ranked by the flight corridor (table_setup.flight_corridor),

and, for each and for the head the session holds, where the camera really points (deg down / left) and the share of
the flight corridor in both images.

    python scripts/pp_view_check.py                       # latest *_setup, *_sensors/joints.json, *_check calib
    python scripts/pp_view_check.py --setup /data/roplay/ping_pong/<run>_setup --joints <sensors run>/joints.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

DATA = Path(os.environ.get("ROPLAY_DATA", "/data/roplay"))


def _latest(pattern: str) -> Path:
    runs = sorted((DATA / "ping_pong").glob(pattern))
    if not runs:
        raise SystemExit(f"no {pattern} under {DATA / 'ping_pong'}")
    return runs[-1]


def main(argv=None) -> int:
    from roplay.embodiment.profile import load_profile
    from roplay.rally import table_setup as ts
    from roplay.rally.geometry import TableFrame
    from roplay.rally.head_view import head_range
    from roplay.rally.robot_rig import head_pose_table
    from roplay.rally.routine import READY_X
    from roplay.rally.stereo import StereoRig

    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", help="a setup run dir (default: the latest *_setup)")
    ap.add_argument("--joints", help="a joints.json with the robot's body (default: the latest *_sensors run's)")
    ap.add_argument("--calib", help="stereo_calib.json (default: the latest *_check run's)")
    a = ap.parse_args(argv)
    setup = Path(a.setup) if a.setup else _latest("*_setup")
    jpath = Path(a.joints) if a.joints else _latest("*_sensors") / "joints.json"
    cpath = Path(a.calib) if a.calib else _latest("*_check") / "stereo_calib.json"
    sess = json.loads((setup / "session_cal.json").read_text())
    joints = json.loads(jpath.read_text())
    calib = json.loads(cpath.read_text())
    rig = StereoRig.from_robot(calib["intrinsics"], calib["extrinsics"])
    table = TableFrame(np.array(sess["table"]["R"]), np.array(sess["table"]["t"]))
    lo, hi = head_range(load_profile("agibot_g2_omnipicker"))
    zones = [z + sess["pose"]["y"] - ts.target_stand()["y"] for z in (0.0, -0.3, 0.3)]
    kp = ts.key_points(READY_X, zones)
    C = ts.flight_corridor(READY_X, zones)
    print(f"setup {setup.name}, body from {jpath.parent.name}, lens {cpath.parent.name}")
    print("  body joints: " + ", ".join(f"{k} {joints[k]:+.3f}" for k in sorted(joints) if "body" in k))

    def report(name, q, body):
        T_model = head_pose_table({**joints, **body, **q}, table)
        T_real = head_pose_table({**joints, **q}, table)  # the robot's own body: where the camera really points
        blind = [k for k, m in ts.view_of(T_model, rig, kp).items() if m < 0 and k.startswith(ts.PLAY_POINTS)]
        blind_real = [k for k, m in ts.view_of(T_real, rig, kp).items() if m < 0 and k.startswith(ts.PLAY_POINTS)]
        share = float(np.mean(ts.view_margins(T_real[None], rig, C)[0] >= 0))
        print(f"  {name}: head ({q[ts.HEAD_YAW]:+.3f}, {q[ts.HEAD_PITCH]:+.3f}); judged blind {blind or 'nothing'}; "
              f"really blind {blind_real or 'nothing'}; camera axis modelled {ts.camera_axis(T_model, rig)} real "
              f"{ts.camera_axis(T_real, rig)} (deg down, deg left); flight corridor in view {share:.3f}")

    t0 = time.perf_counter()
    q_old, _ = ts.pick_head(lambda q: head_pose_table({**joints, **sess["posture"], **q}, table), rig, kp, lo, hi)
    t1 = time.perf_counter()
    q_new, _ = ts.pick_head(lambda q: head_pose_table({**joints, **q}, table), rig, kp, lo, hi, corridor=C)
    t2 = time.perf_counter()
    if sess.get("head"):
        judged = sess.get("view_body") or "stance"  # sessions before pp8 judged the view in the stance
        report(f"session's head (judged in body: {judged})", sess["head"], sess["posture"] if judged == "stance" else {})
    report("before pp8 (stance model)", q_old, sess["posture"])
    report("pp8 (measured body + corridor)", q_new, {})
    print(f"  pick ms: before {1e3 * (t1 - t0):.0f}, pp8 {1e3 * (t2 - t1):.0f} (setup only; nothing in the ball path)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
