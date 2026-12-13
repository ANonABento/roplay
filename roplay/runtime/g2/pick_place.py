"""A1: pick one item and drop it in the bin, from a measured scene (runs ON the Thor; rehearses anywhere).

    # rehearse only (Mac: robot pose from a snapshot; Thor: the robot's joints now, nothing moves)
    python -m roplay.runtime.g2.pick_place data/robot/a1/scene.yaml can_0
    # on the Thor, for real: a fresh eyes look, rehearse, then run it on the robot if the rehearsal passed
    python -m roplay.runtime.g2.pick_place /data/roplay/eyes/<stamp>/scene.yaml obj_3 --real
    # bring the arm home from wherever it stopped (straight up 6 cm, then the usual way home)
    python -m roplay.runtime.g2.pick_place data/robot/a1/scene.yaml can_0 --recover

The scene file (roplay.sim.tabletop) says where the table, the bin and the items are. A real run
refuses unless it is a fresh eyes look (roplay.runtime.g2.freshlook: look.json / result.json beside
it, captured less than --look-max-age s ago -- default $ROPLAY_LOOK_MAX_AGE_S or the profile's scene_checks.max_look_age_s (120) -- and after
the robot last moved). It also needs the dead-man (a console open and driving; ROPLAY_NO_DEADMAN=1
for a bench run) and no other process moving the robot (motion_gate.own_motion).

The real run is the same skill code as the rehearsal, on RealG2: right arm only by default, torso
still (`--torso` lets it lean: not cleared on the robot yet), base still. It runs what was rehearsed:
- the live joints must still be the rehearsal's start (else it rehearses again from where they are);
- the pick uses exactly the rehearsal's grip (`only_grip`: no unrehearsed retry);
- every real command stays within --tube rad (worst joint; default $ROPLAY_TUBE_RAD or 0.10) of
  the rehearsal's joint path, or the run stops there (SafetyViolation, the arm holds).
The motion gate holds it (PAUSE / RESUME) or ends it (STOP) on any tick; the physical E-stop stays
the real one. Every run is logged to $ROPLAY_DATA/a1/<time>_<item>.json -- also when it fails to
start, is stopped, interrupted (Ctrl-C) or terminated (SIGTERM) -- with the rehearsed twin
trajectory and the real run's measured joints (~20 Hz) beside it in <time>_<item>.traj.json, and
what the rehearsal's gate checked against (the eyes' obstacles, the unseen space as boxes) in
<time>_<item>.gate.json (both for the console's plan view).

A real run that finishes says "DONE (unchecked)", not PASS: nothing looks at the bin afterwards yet
(the skills' landed check is the twin's truth only).

When the run goes wrong in software (a bug), the arm retreats on its own: straight up, then home --
unless the robot refused (a HAL refusal, a joint out of range), it isn't healthy, another process
moves it, or the hand holds the item: then it stays put. An operator stop (PAUSE/STOP,
MotionStopped) or a safety violation leaves it where it is too: the human is in charge then, and
`--recover` brings it home when they say so.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

DATA = Path(os.environ.get("ROPLAY_DATA", "/data/roplay"))
HOME_FILE = DATA / "a1" / "last_home.json"  # the last real run's start pose (arm joints), for --recover
SNAPSHOT = Path(__file__).resolve().parents[3] / "data" / "robot" / "snap_1130" / "pose_tf.json"
START_TOL = 0.01  # rad, worst joint: the live joints still at the rehearsal's start


class Terminated(BaseException):
    """SIGTERM: ends the run like Ctrl-C (the stream stops, the arm holds), and the log is written."""


def _snapshot_joints(path: Path):
    j = json.loads(path.read_text())["joints"]
    return {k: v for k, v in j.items() if "_arm_" in k or "_body_" in k or "_head_" in k}


def main(argv=None) -> int:
    from roplay.runtime.g2.freshlook import LOOK_MAX_AGE_S

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene")
    ap.add_argument("item")
    ap.add_argument("--real", action="store_true", help="after a passing rehearsal, do it on the robot")
    ap.add_argument("--recover", action="store_true", help="only bring the arm home (last run's start pose)")
    ap.add_argument("--arms", default="right", help="right, left or both")
    ap.add_argument("--torso", action="store_true", help="let the torso lean (not cleared on the robot yet)")
    ap.add_argument("--joints", default=None, help="rehearse from these joints (snapshot json) instead of the robot's")
    ap.add_argument("--look-max-age", type=float, default=LOOK_MAX_AGE_S,
                    help="--real: the eyes look may be at most this old (s)")
    ap.add_argument("--tube", type=float, default=None,
                    help="--real: how far (rad, worst joint) real commands may get from the rehearsed path")
    ap.add_argument("--stop-at", choices=("pregrasp",), default=None,
                    help="--real: the reach check -- run the rehearsed reach only as far as the pre-grasp (the "
                         "fingers never close), hold, take one shot from every camera, then home the rehearsed way")
    args = ap.parse_args(argv)
    if args.stop_at and not args.real:
        ap.error("--stop-at needs --real (without it nothing moves anyway: the rehearsal alone runs)")

    log = {"item": args.item, "t": time.strftime("%Y-%m-%d %H:%M:%S"), "argv": list(argv if argv is not None else sys.argv[1:]),
           "scene_file": str(Path(args.scene).resolve()), "models": _models()}

    def on_term(sig, _frame):
        raise Terminated(signal.Signals(sig).name)

    old = None
    try:
        old = signal.signal(signal.SIGTERM, on_term)
    except ValueError:  # not the main thread (a test): no handler
        pass
    try:
        return _run(args, log)
    except BaseException as e:  # noqa: BLE001 -- whatever ended it (init failure, Ctrl-C, SIGTERM): in the log
        log.setdefault("error", f"{type(e).__name__}: {e}")
        if isinstance(e, (KeyboardInterrupt, Terminated)):
            print(f"[real] {type(e).__name__} {e}: ended; the arm holds where it is", flush=True)
            return 130
        raise
    finally:
        _save_once(log)
        if old is not None:
            signal.signal(signal.SIGTERM, old)


def _run(args, log) -> int:
    from roplay.sim.rehearse import rehearse_grips, summary
    from roplay.sim.tabletop import conservative_meas, load, to_scene

    meas = load(args.scene)
    scene = to_scene(meas)  # fail-safe physics for banded items (the eyes' scenes): heavy, slippery end
    for line in conservative_meas(meas)[1]:
        print(f"[physics] fail-safe {line}", flush=True)
    arms = ["left", "right"] if args.arms == "both" else [args.arms]
    on_robot = args.real or args.recover or (args.joints is None and _have_gdk())
    log.update(scene=meas.model_dump(), arms=arms, torso=args.torso)

    if not on_robot:
        joints = _snapshot_joints(Path(args.joints) if args.joints else SNAPSHOT)
        t0 = time.time()
        log["start_joints"] = joints
        reh = rehearse_grips(meas, args.item, joints, torso=args.torso, arms=arms, record=True,
                             log=lambda m: print(m, flush=True))
        print(f"[rehearse] {summary(reh)}  ({time.time() - t0:.1f} s)", flush=True)
        log["rehearsal"] = reh
        return 0 if reh["ok"] else 1

    if args.real and not args.recover and not _fresh(args, log, "before"):
        return 1

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from g2common import gdk  # noqa: E402  (needs the vendor GDK: only on the Thor)

    with gdk() as g:
        try:
            return _on_robot(args, log, g, meas, scene, arms)
        except BaseException as e:  # noqa: BLE001 -- in the log before it is written
            log.setdefault("error", f"{type(e).__name__}: {e}")
            raise
        finally:
            _save_once(log)  # inside: gdk_release can abort the process on the way out (GDK 4.1.5)


def _fresh(args, log, when: str) -> bool:
    from roplay.runtime.g2.freshlook import check_look

    fl = check_look(args.scene, max_age_s=args.look_max_age)
    log.setdefault("fresh_look", {})[when] = fl
    if not fl["ok"]:
        print(f"[real] refused: {fl['why']}", flush=True)
    return bool(fl["ok"])


def _on_robot(args, log, g, meas, scene, arms) -> int:
    from real_g2 import RealG2  # noqa: E402

    from roplay.sim.rehearse import recover, rehearse_grips, run_pick_place, session_cap_rad_s, summary
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import pose_stds

    from motion_gate import MotionStopped  # noqa: E402

    from roplay.robot.safety import SafetyViolation

    robot = RealG2(g.Robot(), scene, torso=args.torso, motion=args.real or args.recover)
    try:
        names = list(robot.profile.joints)
        if robot.gate.head_busy() is not None:  # an eyes look's head still turning back (12-11): the rehearsal's
            # start must hold the head where it will be (the tucked hands sit beside it), not mid-turn
            try:
                print(f"[real] waited {robot.gate.wait_head(gate=False):.1f} s for the head to come back", flush=True)
            except robot.gate.MotionStopped as e:
                print(f"[real] refused: {e}", flush=True)
                return 1
        now = dict(zip(names, robot.joint_positions(names), strict=True))
        if args.recover:
            if (st := robot.gate.state()) is not None:
                print(f"[recover] the motion gate is closed ({st[0]}: {st[1]}): open it first", flush=True)
                return 1
            home = json.loads(HOME_FILE.read_text())
            body = set(robot.profile.groups.get("body", []))
            if not args.torso:  # the torso stays where it is (torso motion off): arms only
                home = {j: v for j, v in home.items() if j not in body}
            # rehearsed first in a twin of the robot now (arms only, or the torso back to the crouch too)
            reh = rehearse_recover_now(meas, now, home, torso=args.torso, arms=arms, drop=[args.item])
            log["recover_rehearsal"] = reh
            print(f"[recover] rehearsal: {reh.get('why') or reh}", flush=True)
            if not reh.get("ok"):
                print("[recover] the rehearsal didn't get home cleanly: nothing moves; bring it home by hand",
                      flush=True)
                return 1
            out: dict = {}
            recover(robot, SimSkills(robot, stationary=True, allow_torso=args.torso, arms=arms), home, out)
            out["safety"] = robot.receipt()
            print(f"[recover] {out['recover']}", flush=True)
            print(f"[safety] {_receipt_line(out['safety'])}", flush=True)
            log["recover"] = out
            return 0 if out["recover"].get("home_ok") else 1
        t0 = time.time()
        log["start_joints"] = now
        cap = session_cap_rad_s(robot.profile, robot=robot)  # S9: the rehearsal's gap covers this session's real cap
        reh = rehearse_grips(meas, args.item, now, torso=args.torso, arms=arms, record=True, cap_rad_s=cap,
                             log=lambda m: print(m, flush=True))
        log["rehearsal"] = reh
        print(f"[rehearse] {summary(reh)}  ({time.time() - t0:.1f} s)", flush=True)
        if not (reh["ok"] and args.real):
            return 0 if reh["ok"] else 1
        moving = robot.arm_joints + (list(robot.profile.groups.get("body", [])) if args.torso else [])
        live = dict(zip(moving, robot.joint_positions(moving), strict=True))
        off = max(abs(live[j] - now[j]) for j in moving)
        if off > START_TOL:  # something moved the arm while it rehearsed: rehearse again from where it is
            print(f"[real] the arm moved {off * 1e3:.0f} mrad during the rehearsal: rehearsing again", flush=True)
            now = dict(zip(names, robot.joint_positions(names), strict=True))
            log["start_joints"], log["rehearsal_first"] = now, {k: v for k, v in reh.items() if k != "traj"}
            reh = rehearse_grips(meas, args.item, now, torso=args.torso, arms=arms, record=True, cap_rad_s=cap,
                             log=lambda m: print(m, flush=True))
            log["rehearsal"] = reh
            print(f"[rehearse] {summary(reh)}", flush=True)
            live = dict(zip(moving, robot.joint_positions(moving), strict=True))
            if not reh["ok"] or max(abs(live[j] - now[j]) for j in moving) > START_TOL:
                print("[real] refused: no rehearsal from where the arm is now", flush=True)
                return 1
        grip = ((reh.get("pick") or {}).get("data") or {}).get("grip")
        if not grip:
            print("[real] refused: the rehearsal names no grip to run", flush=True)
            return 1
        if not _fresh(args, log, "after_rehearsal"):
            return 1
        if (st := robot.gate.state()) is not None:
            print(f"[real] the motion gate is closed ({st[0]}: {st[1]}): open it (console START, or "
                  f"motion_gate.py rearm), then run again", flush=True)
            return 1
        print(f"[real] rehearsal passed: running it on the robot (grip {grip})", flush=True)
        sk = SimSkills(robot, stationary=True, allow_torso=args.torso, arms=arms)
        sk.pose_std = pose_stds(meas)  # as in the rehearsal (rehearse() reads the same scene.yaml spreads)
        _camera_labels(sk)
        home = {j: now[j] for j in robot.arm_joints}
        if args.torso:  # a leaning run: --recover --torso can bring the torso back to this crouch too
            home.update({j: now[j] for j in robot.profile.groups.get("body", [])})
        sk.rest = home  # as in the rehearsal: after the drop the empty hand goes back here
        try:
            HOME_FILE.parent.mkdir(parents=True, exist_ok=True)
            HOME_FILE.write_text(json.dumps(home))  # for --recover
        except OSError:
            pass
        t0 = time.time()
        from roplay.sim.trajrec import MeasuredRecorder

        def read_all(gr=robot.robot):  # as the console's feed reads them: every joint + both grippers
            rows, es = gr.get_joint_states()["states"], gr.get_end_state()
            ends = ("left_end_state", "right_end_state")
            return ([r["name"] for r in rows] + [n for e in ends for n in es[e]["names"]],
                    [r["position"] for r in rows] + [x["position"] for e in ends for x in es[e]["end_states"]])

        meas_rec = MeasuredRecorder(robot, read_all, sk)  # logging only: samples in each command's slack
        out: dict = {"item": args.item, "ok": False, "why": "not finished"}
        log["real"] = out
        if args.stop_at == "pregrasp":
            try:
                out = reach_check(args, robot, sk, reh, meas, home, arms, log)
            except (MotionStopped, SafetyViolation) as e:
                out = {"item": args.item, "ok": False, "why": f"{type(e).__name__}: {e}", "held_for_operator": True}
                print("[reach] stopped: the arm holds where it is; --recover brings it home", flush=True)
            finally:
                robot.set_tube(None)
                meas_rec.detach()
                out["traj"] = meas_rec.to_dict()
                out["safety"] = robot.receipt()
                log["real"] = out
            print(f"[reach] {out.get('why') or 'done'}", flush=True)
            print(f"[safety] {_receipt_line(out['safety'])}", flush=True)
            return 0 if out.get("ok") else 1
        try:
            from roplay.motion.grasp_search import RehearsedGrip

            geom = ((reh.get("pick") or {}).get("data") or {}).get("grip_geom")
            geom = RehearsedGrip.from_dict(geom) if isinstance(geom, dict) else None
            # the grip the rehearsal passed with, nothing else (no unrehearsed retry): its geometry when recorded
            sk.only_grip = geom if geom is not None and geom.name == grip else grip
            sk.only_drop = ((reh.get("drop") or {}).get("data") or {}).get("spot")  # and the drop spot that passed
            from roplay.sim.rehearse import rehearsed_segment

            sk.replay_reach = rehearsed_segment(reh.get("traj"), "pick:reach")  # its reach (planning it again took
            sk.replay_carry = rehearsed_segment(reh.get("traj"), "discard:carry")  # another arm shape), its carry
            sk.replay_retreat = rehearsed_segment(reh.get("traj"), "discard:retreat", to_end=True)  # and its way home after the drop
            robot.set_tube(reh.get("traj"), **({"rad": args.tube} if args.tube is not None else {}))
            out = run_pick_place(robot, sk, args.item, home)
        except (MotionStopped, SafetyViolation) as e:  # the operator or a safety check stopped it: hold
            out = {"item": args.item, "ok": False, "why": f"{type(e).__name__}: {e}", "held_for_operator": True}
            if (trip := getattr(e, "trip", None)) is not None:  # the vendor's contact detection (pick_guard): where
                out["trip"] = trip
                print(f"[real] {e}", flush=True)
                print("[real] stopped by the vendor's contact detection: the arm holds (the hand stays as it is); "
                      "take the item out by hand if needed, `vendor_safety clear`, then RESET", flush=True)
            print("[real] stopped: the arm holds where it is; --recover brings it home", flush=True)
        except Exception as e:  # noqa: BLE001 -- a bug: retreat up, then home, if nothing says not to
            out = {"item": args.item, "ok": False, "why": f"{type(e).__name__}: {e}"}
            robot.set_tube(None)
            block = robot.recover_blocker(e) or _holding(sk)
            if block:
                out.update(held_for_operator=True, no_recover=block)
                print(f"[real] error ({type(e).__name__}): not moving on its own ({block}); --recover brings "
                      f"it home", flush=True)
            else:  # rehearsed in a twin of the robot as it is now, first
                jn = dict(zip(names, robot.joint_positions(names), strict=True))
                rr = rehearse_recover_now(meas, jn, home, torso=args.torso, arms=arms, drop=[args.item])
                out["recover_rehearsal"] = rr
                if rr.get("ok"):
                    print(f"[real] error ({type(e).__name__}): retreating up, then home (rehearsed)", flush=True)
                    recover(robot, sk, home, out)
                else:
                    out.update(held_for_operator=True, no_recover=f"the way home didn't rehearse cleanly: {rr.get('why')}")
                    print(f"[real] error ({type(e).__name__}): the way home didn't rehearse cleanly; the arm holds; "
                          f"--recover when it's clear", flush=True)
        finally:
            robot.set_tube(None)
            meas_rec.detach()
            log["real"] = out
            out["traj"] = meas_rec.to_dict()
            out["wall_s"] = round(time.time() - t0, 1)
            out["grip"] = grip
            out["safety"] = robot.receipt()
            out["health_after"] = out["safety"]["health_after"]
            out["checked"] = False  # nothing looked at the result: the robot can't see the bin yet
            out["verdict"] = "done (unchecked)" if out.get("ok") else "failed"
        print(f"[real] {real_summary(out, summary)}  ({out['wall_s']} s; health {out['health_after'] or 'OK'})", flush=True)
        print(f"[safety] {_receipt_line(out['safety'])}", flush=True)
        return 0 if out.get("ok") else 1
    finally:
        robot.release()


def pregrasp_cut(seg):
    """The rehearsed reach (rehearse.rehearsed_segment "pick:reach": one blended motion through the pre-grasp
    into the grasp) cut where the line into the grasp begins: the samples up to and including the first one
    marked "pick:grasp" (the hand at the pre-grasp). The rehearsal's timing is dropped ("_t", "_stage"), so
    _replay times the same waypoints again and the arm comes to rest at the cut instead of stopping mid-motion.
    None if the segment never reaches the grasp stage (nothing to cut at: don't guess)."""
    if not seg:
        return None
    k = next((i for i, w in enumerate(seg) if str(w.get("_stage", "")).startswith("pick:grasp")), None)
    if k is None or k < 1:
        return None
    return [{j: v for j, v in w.items() if not j.startswith("_")} for w in seg[:k + 1]]


def reach_check(args, robot, sk, reh, meas, home, arms, log) -> dict:
    """The reach check (runbook stage 2: the real hand-to-item error): the rehearsed reach as far as the pre-grasp,
    within the rehearsal's tube; the fingers never close. Holds there, takes one shot from every camera (head depth +
    colour, both wrists: capture_view, read-only) with the joints, then goes home the rehearsed way (straight up,
    then home: rehearse_recover_now, with the item still in the twin). selfcal / the wrist image say the error."""
    import subprocess

    from roplay.sim.rehearse import recover, rehearsed_segment

    out: dict = {"item": args.item, "ok": False, "why": "not finished", "check": "reach to pre-grasp"}
    arm = ((reh.get("pick") or {}).get("data") or {}).get("arm") or (arms[0] if len(arms) == 1 else None)
    cut = pregrasp_cut(rehearsed_segment(reh.get("traj"), "pick:reach"))
    if not arm or not cut:
        out["why"] = "refused: no rehearsed reach to cut at the pre-grasp (or no arm named)"
        return out
    robot.set_tube(reh.get("traj"), **({"rad": args.tube} if args.tube is not None else {}))
    last = sk._replay(cut, arm, "reach_check")
    robot.set_tube(None)
    if last is None:
        out["why"] = "refused: the arm isn't where the rehearsed reach starts (nothing moved)"
        return out
    robot.end_servo()
    robot.settle_time()
    names = list(robot.profile.joints)
    at = dict(zip(names, robot.joint_positions(names), strict=True))
    out["at_pregrasp"] = at
    out["cut_end"] = cut[-1]
    errs = [abs(at[j] - cut[-1][j]) for j in cut[-1] if j in at]  # where it rests vs the cut's end
    out["cut_err_mrad"] = round(max(errs) * 1e3, 1) if errs else None
    shot_dir = DATA / "reach_check" / time.strftime("%Y%m%d_%H%M%S")
    shot_dir.mkdir(parents=True, exist_ok=True)
    import shlex

    here = os.path.dirname(os.path.abspath(__file__))
    note = f"reach check {args.item} ({arm} arm at the pre-grasp); scene {args.scene}"
    # as eyes_scene._local_capture: the robot's own env and system python3 (the GDK's), not this venv
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH")}
    env["PATH"] = os.pathsep.join(p for p in env.get("PATH", "").split(os.pathsep) if not p.startswith(sys.prefix))
    py = os.environ.get("ROPLAY_CAPTURE_PY", "python3")
    cmd = (f"source ~/app/env.sh ~/app >/dev/null 2>&1; cd {shlex.quote(here)} && {py} capture_view.py "
           f"{shlex.quote(str(shot_dir))} pregrasp --frames 5 --note {shlex.quote(note)}")
    cap = subprocess.run(["bash", "-c", cmd], env=env, capture_output=True, text=True, timeout=90)
    out["shots"] = str(shot_dir)
    out["capture_rc"] = cap.returncode
    if cap.returncode != 0:
        print(f"[reach] capture failed (rc {cap.returncode}): {cap.stderr[-300:]}", flush=True)
    else:
        print(f"[reach] shots at the pre-grasp: {shot_dir}", flush=True)
    rr = rehearse_recover_now(meas, at, home, torso=args.torso, arms=arms, drop=())
    out["recover_rehearsal"] = rr
    if not rr.get("ok"):
        out.update(why=f"at the pre-grasp; the way home didn't rehearse cleanly ({rr.get('why')}): the arm holds; "
                       f"--recover when it's clear", held_for_operator=True)
        return out
    recover(robot, sk, home, out)
    home_ok = bool((out.get("recover") or {}).get("home_ok"))
    out.update(ok=home_ok and cap.returncode == 0,
               why=None if home_ok and cap.returncode == 0 else
               ("home, but the capture failed" if home_ok else f"the way home stopped: {out.get('recover')}"))
    return out


def rehearse_recover_now(meas, joints_now, home, torso=False, arms=None, drop=()) -> dict:
    """roplay.sim.rehearse.rehearse_recover (the twin agent's), with what this version of it takes:
    arms only unless `torso`, the item being picked left out of the twin. Never raises: a rehearsal
    that crashes is a failed one (nothing moves)."""
    import inspect

    from roplay.sim import rehearse as R

    try:
        fn = R.rehearse_recover
        if "torso" in inspect.signature(fn).parameters:
            return fn(meas, joints_now, home, torso=torso, arms=arms, drop_items=list(drop))
        return fn(meas, joints_now, home)  # older: the torso joints in `home` (if any) go home too
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "why": f"recover rehearsal crashed ({type(e).__name__}: {e})"}


def real_summary(out, summary) -> str:
    """The rehearsal's summary line, for a real run: a finished run is "DONE (unchecked)" -- the
    motions finished; whether the item is in the bin nobody looked (no eyes check after it yet)."""
    s = summary(out)
    return "DONE (unchecked)" + s[len("PASS"):] if s.startswith("PASS") else s


def _holding(sk):
    """Why not to go home on its own: the hand holds the item (swinging it home could fling it)."""
    h = getattr(sk, "held", None)
    return f"the hand holds {h.item}" if h is not None else None


def _camera_labels(sk) -> None:
    """On the robot the objects come from an eyes look (a camera), not the twin's truth: say so."""
    inner = sk.perceive

    def perceive(*a, **kw):
        return [o.model_copy(update={"source": "camera"}) for o in inner(*a, **kw)]

    sk.perceive = perceive


def _receipt_line(r) -> str:
    s = (f"{'OK' if r['ok'] else 'NOT OK'}: {r['commands_checked']} commands checked, "
         f"{len(r['violations'])} refused, requested top speed {r.get('requested_top_speed_rad_s')} / "
         f"{r['speed_cap_rad_s']} rad/s (sent {r['top_speed_rad_s']}, {r.get('clipped_ticks', 0)} ticks shortened), "
         f"off the planned path at most {r.get('plan_gap_max_mrad', 0)} mrad, "
         f"{r['ticks_near_watchdog']} of {r['ticks']} ticks near the watchdog (late p99 {r['tick_late_p99_ms']} ms, "
         f"max {r['tick_late_max_ms']} ms), {len(r['stops'])} stops, health {r['health_after'] or 'OK'}")
    return s + "".join(f"\n  refused: {v}" for v in r["violations"])


def _have_gdk() -> bool:
    try:
        import agibot_gdk  # noqa: F401
        return True
    except ImportError:
        return False


def _save_once(log) -> None:
    if not log.get("log_file"):
        _save(log)


def _models() -> list:
    """The models this run uses (roplay.models.provenance): the rehearsal's grip ranking."""
    try:
        from roplay.models.provenance import grip_rank

        return [grip_rank()]
    except Exception as e:  # noqa: BLE001 -- provenance is a record, never a reason not to run
        return [{"error": f"{type(e).__name__}: {e}"}]


def gate_geometry(log) -> dict | None:
    """What the rehearsal's gate checked the robot against besides the table, bin and items, for the
    console's plan view (taken out of the log; None: neither): the eyes' obstacles (the scene's boxes,
    as the twin has them) and the unseen space it kept out of (KeepOut.to_view, from the rehearsal
    that decided; null for a scene without views). All in the scene's floor frame."""
    ko = None
    for k in ("rehearsal_first", "rehearsal"):  # the last rehearsal's (they're the same scene)
        r = log.get(k)
        if isinstance(r, dict) and "keepout" in r:
            ko = r.pop("keepout")
    obstacles = (log.get("scene") or {}).get("obstacles") or []
    if ko is None and not obstacles:
        return None
    return {"item": log.get("item"), "frame": "floor", "obstacles": obstacles, "keepout": ko}


def _save(log) -> None:
    """The run log, and beside it <same name>.traj.json (compact): the rehearsal's twin trajectory
    and the real run's measured joints (roplay.sim.trajrec), for the console's plan view; and
    <same name>.gate.json: what the rehearsal's gate checked against (gate_geometry)."""
    out = DATA / "a1"
    try:
        out.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime('%Y%m%d_%H%M%S')
        p = out / f"{stamp}_{log['item']}.json"
        k = 2
        while p.exists():  # two runs in one second (a refusal, then the run): keep both
            p, k = out / f"{stamp}_{log['item']}_{k}.json", k + 1
        traj = {k: log[k].pop("traj") for k in ("rehearsal", "real") if isinstance(log.get(k), dict) and "traj" in log[k]}
        if traj:
            tp = p.with_suffix(".traj.json")
            tp.write_text(json.dumps({"item": log["item"], **traj}, separators=(",", ":"), default=str))
            log["traj_file"] = tp.name
        gate = gate_geometry(log)
        if gate is not None:
            gp = p.with_suffix(".gate.json")
            gp.write_text(json.dumps(gate, separators=(",", ":"), default=str))
            log["gate_file"] = gp.name
        log["log_file"] = p.name
        p.write_text(json.dumps(log, indent=1, default=str))
        print(f"[log] {p}", flush=True)
    except OSError as e:
        print(f"[log] not saved: {e}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
