"""Run a teleop session: an operator's hand drives the arm and episodes are recorded (roplay/teleop).

    # the twin, a headset (Quest or Pico browser): see docs/teleop_headset_run_sheet.md
    python scripts/teleop/teleop_session.py --source webxr --out ~/roplay_data/teleop/close_box_twin

    # the twin, no device: a scripted hand closes the lid on 3 layouts, then the intake checks what was recorded
    python scripts/teleop/teleop_session.py --source scripted --layouts 3 --out /tmp/teleop_proof --check

    # a logged stream again (every session writes <out>/poses_<time>.jsonl)
    python scripts/teleop/teleop_session.py --source replay --replay <out>/poses_....jsonl --out /tmp/teleop_replay

--robot twin (default) drives the learned task's twin world; --robot real refuses and says what is missing.
Episodes are written as roplay_teleop/1 folders under --out; check them with scripts/factory/teleop_check.py.
One process; the twin renders three cameras while recording.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from roplay.teleop import pose as P  # noqa: E402
from roplay.teleop.controller import ArmOptions  # noqa: E402
from roplay.teleop.rig import RealRigNotReady, make_rig  # noqa: E402
from roplay.teleop.session import TeleopSession  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="where episode folders (and the pose log) go")
    ap.add_argument("--robot", choices=("twin", "real"), default="twin")
    ap.add_argument("--task", default="close_box", help="a learned task (roplay/factory/teleop/tasks.py)")
    ap.add_argument("--layout", type=int, default=0, help="the first layout number")
    ap.add_argument("--source", choices=("webxr", "scripted", "replay"), default="webxr")
    ap.add_argument("--arm", default="right")
    ap.add_argument("--hand", default="right", help="which controller drives the arm")
    ap.add_argument("--scale", type=float, default=1.0, help="gripper travel per hand travel")
    ap.add_argument("--position-only", action="store_true", help="the gripper keeps its orientation")
    ap.add_argument("--facing-deg", type=float, default=0.0,
                    help="the operator's facing relative to the robot's: 0 looking the way it looks, 180 facing it")
    ap.add_argument("--gripper", choices=("hold", "toggle"), default="toggle",
                    help="trigger: closed while held, or each press flips it")
    ap.add_argument("--stale-ms", type=float, default=None, help="the watchdog (default: the controller's)")
    ap.add_argument("--shadows", action="store_true", help="twin: colour images with shadows (slower)")
    ap.add_argument("--viewer", action="store_true", help="twin: show it in a MuJoCo window (run with mjpython on macOS)")
    ap.add_argument("--max-min", type=float, default=None, help="end the session after this many minutes of robot time")
    # scripted
    ap.add_argument("--layouts", type=int, default=1, help="scripted: how many layouts (one episode each)")
    ap.add_argument("--script-facing-deg", type=float, default=35.0,
                    help="scripted: its operator stands turned by this much in the device frame (tests the calibration)")
    ap.add_argument("--seed", type=int, default=0, help="scripted: the operator's variation")
    # replay
    ap.add_argument("--replay", type=Path, default=None)
    # webxr
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8443)
    ap.add_argument("--cert", type=Path, default=None, help="TLS certificate (scripts/teleop/make_cert.sh); with --key")
    ap.add_argument("--key", type=Path, default=None)
    ap.add_argument("--plain-http", action="store_true",
                    help="serve http (only for localhost: a desktop browser, or a headset through `adb reverse`)")
    ap.add_argument("--check", action="store_true", help="afterwards run the intake's checks on what was recorded")
    ap.add_argument("--json", type=Path, default=None, help="write the session's numbers here")
    a = ap.parse_args(argv)

    try:
        rig = make_rig(a.robot, task=a.task, layout=a.layout, shadows=a.shadows) if a.robot == "twin" else make_rig(a.robot)
    except RealRigNotReady as e:
        print(f"--robot real: {e}")
        return 3
    viewer = None
    if a.viewer:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(rig.robot.m, rig.robot.d)
        rig.viewer = rig.robot.viewer = viewer
        print("the viewer follows the first layout's world only (a new layout builds a new world)")
    arms = (ArmOptions(arm=a.arm, hand=a.hand, workspace_scale=a.scale, track_orientation=not a.position_only,
                       operator_yaw_rad=math.radians(a.facing_deg), gripper_mode=a.gripper),)
    live = a.source == "webxr"
    a.out.mkdir(parents=True, exist_ok=True)
    if a.source == "scripted":
        import numpy as np

        from roplay.teleop.close_box import close_box_hand

        if a.task != "close_box":
            ap.error("the scripted hand exists for close_box only")
        arms = (ArmOptions(arm=a.arm, hand=a.hand, gripper_mode="hold"),)
        source = P.ScriptedSource(close_box_hand(rig, a.layouts, np.random.default_rng(a.seed),
                                                 facing_rad=math.radians(a.script_facing_deg)),
                                  device="scripted hand in the twin (synthetic)")
    elif a.source == "replay":
        if a.replay is None:
            ap.error("--source replay needs --replay <pose log>")
        source = P.ReplaySource(a.replay)
    else:
        from roplay.teleop.webxr import WebXRSource

        if not a.plain_http and (a.cert is None or a.key is None):
            ap.error("a headset needs https: --cert and --key (scripts/teleop/make_cert.sh), or --plain-http for "
                     "localhost / adb reverse")
        source = WebXRSource(host=a.host, port=a.port, cert=None if a.plain_http else a.cert,
                             key=None if a.plain_http else a.key)
        print(f"open {source.url()} in the headset's browser (docs/teleop_headset_run_sheet.md)")
    log = P.PoseLog(a.out / f"poses_{time.strftime('%Y%m%d_%H%M%S')}.jsonl", source.device) if a.source != "replay" else None
    ses = TeleopSession(rig, source, out=a.out, arms=arms, layout=a.layout, clock=time.monotonic if live else None,
                        realtime=live, stale_s=None if a.stale_ms is None else a.stale_ms / 1e3, pose_log=log)
    t0 = time.perf_counter()
    try:
        ses.run(until=(None if live else (lambda s: s.source_done)),
                max_s=None if a.max_min is None else a.max_min * 60.0)
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        stats = ses.stats()
        ses.close()
        source.close()
    stats["wall_s"] = round(time.perf_counter() - t0, 1)
    stats["episode_list"] = ses.episodes
    print(json.dumps({k: v for k, v in stats.items() if k != "episode_list"}, indent=1))
    code = 0
    if a.check and ses.episodes:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "factory"))
        import teleop_check

        code = teleop_check.main([str(a.out)] + (["--json", str(a.out / "intake_report.json")]))
    if a.json:
        a.json.write_text(json.dumps(stats, indent=1, default=str))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
