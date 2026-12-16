"""One labelled shot from every camera (read-only, nothing moves) -- prop photos for perception.

    source ~/app/env.sh ~/app
    python3 capture_view.py /data/roplay/props_<date> can_01 --note "can 70 cm ahead, 15 cm left"
    python3 capture_view.py /data/roplay/items_<date> mix --every 5 --count 36   # mix_00 .. mix_35

    # MOVES THE HEAD (operator's permission, nobody by the head): the look ahead, then one shot with the
    # head turned to each yaw (rad, + = left) -- look, look_yaw+0.60, look_yaw-0.60 -- and the head back
    python3 capture_view.py /data/roplay/eyes/raw look --sweep 0.6,-0.6

    # a closer look (the voice session's, roplay/runtime/g2/closer_look.py): 9 depth frames, their per-pixel median
    # saved as the depth image (read-only); with --aim the head MOVES to that turn, pitch (rad) for the shot and back
    python3 capture_view.py /data/roplay/eyes/<stamp>/raw look --frames 9 [--aim=-0.33,0.52]

The side shots feed eyes/sweep.py (`scripts/eyes_scene.py <look> "<phrase>" --side <dir>/look_yaw+0.60 ...`):
their views shrink the space the rehearsal keeps out of as unseen, and what they see becomes obstacles.

Writes <label>_<camera>.jpg (color) / .npy (depth, uint16 mm) and <label>.json: joint positions
at capture, image sizes / timestamps and the note (tape-measured truth, if any). Same g2common
helper as twin_snapshot.py (copy g2common.py + g2math.py alongside).

Exit: once every shot is written (read-only runs; --sweep moved the head and tears down as before), the
process ends at once (os._exit(0), output flushed) without gdk_release() or the Robot / Camera
destructors. Robot day 12-05:
two of the looks died *after* "saved look" -- "Fatal glibc error: pthread_mutex_lock.c:450 assertion
failed: e != ESRCH || !robust" (abort, rc 134) and a segfault (rc 139) -- in that teardown: the GDK
wrappers' destructors ran after gdk_release() had stopped the DDS threads, locking a robust mutex whose
owner thread was gone (g2common.gdk() notes gdk_release aborting the same way). A read-only client has
nothing to undo: the DDS peers drop it on exit, as on a crash. ROPLAY_CAPTURE_RELEASE=1 keeps the old
teardown (to test it); an error still goes through gdk_release as before.
"""

import argparse
import contextlib
import json
import os
import sys
import time

import cv2
import numpy as np
from g2common import HEAD, gdk, health, positions, safe_limits

HEAD_VEL = 0.3  # rad/s: the head's real PEAK (sent as g2math.head_command_vel: the vendor's speed is about a mean)
HEAD_VEL_MAX = 0.3  # the robot-wide 0.3 rad/s rule applies to the head too (its peak, measured 12-10)
HEAD_SETTLE_S = 0.5  # s still after the move before the shot (no motion blur, depth settled)
HEAD_TOL = 0.01  # rad: the head is there


def _joints(robot):
    return {s["name"]: s.get("position") for s in robot.get_joint_states()["states"]}


READY_MAX_S = 1.5  # s at most wait_ready polls (the fixed DDS sleep it replaces: g2common.DISCOVERY_S)
READY_POLL_S = 0.01


def _status_in(robot) -> bool:
    """Has the whole-body status arrived? (its end-effector models are named; a GDK without that field: yes)"""
    try:
        w = robot.get_whole_body_status()
    except Exception:  # noqa: BLE001 -- not discovered yet
        return False
    keys = ("right_end_model", "left_end_model")
    if not hasattr(w, "get") or not any(k in w for k in keys):
        return True
    return any(bool(w.get(k)) for k in keys)


def wait_ready(robot, cam, cam_types, max_s: float = READY_MAX_S, poll_s: float = READY_POLL_S, clock=time.monotonic,
               sleep=time.sleep):
    """Poll until the joint states and the whole-body status (what health() reads before a head move) are in and each
    camera in `cam_types` has a frame (DDS discovery done), at most
    `max_s`: (seconds waited, ready). Replaces the fixed 1.5 s sleep after gdk_init (12-15 Thor: the data is there
    20-40 ms after Robot() / Camera(), which block ~1.06 s themselves). Not ready by then: the caller shoots anyway, as
    it did after the sleep (a "no image" camera is recorded as such)."""
    t0 = clock()
    left = set(range(len(cam_types)))
    joints = status = False
    while True:
        if not joints:
            try:
                joints = bool(robot.get_joint_states().get("states"))
            except Exception:  # noqa: BLE001 -- not discovered yet
                joints = False
        if not status:  # the whole-body status health() reads before a head move: its end models name the hands once
            status = _status_in(robot)  # it has been received (12-15 Thor: at the first read, as the joints)
        for i in sorted(left):
            try:
                if cam.get_latest_image(cam_types[i], 10) is not None:
                    left.discard(i)
            except Exception:  # noqa: BLE001
                pass
        waited = clock() - t0
        if joints and status and not left:
            return waited, True
        if waited >= max_s:
            return waited, False
        sleep(poll_s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("label")
    ap.add_argument("--note", default="")
    ap.add_argument("--every", type=float, default=0.0, help="seconds between shots (series mode)")
    ap.add_argument("--count", type=int, default=1, help="shots in the series (labels <label>_00 ..)")
    ap.add_argument("--sweep", default="", help="MOVES THE HEAD: after the shot ahead, one shot per head yaw "
                                                "(rad, comma-separated, + = left), then the head back")
    ap.add_argument("--sweep-only", action="store_true",
                    help="with --sweep: no shot ahead first (the look ahead was just taken)")
    ap.add_argument("--side-label", default="",
                    help="with --sweep: the side shots' label (<side-label>_yaw+0.60 ...; default: the label)")
    ap.add_argument("--head-vel", type=float, default=HEAD_VEL)
    ap.add_argument("--aim", default="", help="MOVES THE HEAD: head turn,pitch (rad) for the shot, then the head back")
    ap.add_argument("--frames", type=int, default=1, help="depth frames for the shot (their per-pixel median is saved)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import motion_gate

    try:  # (12-11) an eyes look goes on while its sweep brings the head back: the next shot waits for the head
        waited = motion_gate.wait_head(gate=False)
        if waited > 0.05:
            print(f"waited {waited:.1f} s for the head to come back", flush=True)
    except motion_gate.MotionStopped as e:
        print(f"capture: {e}: taking the shot anyway (read-only)", flush=True)

    with gdk(discovery_s=0.0) as g:  # no fixed 1.5 s discovery sleep: wait_ready polls for the data itself
        robot, cam = g.Robot(), g.Camera()
        C = g.CameraType
        cams = {"head_color": C.kHeadColor, "head_depth": C.kHeadDepth,
                "left_wrist_color": C.kHandLeftColor, "right_wrist_color": C.kHandRightColor}
        waited, ready = wait_ready(robot, cam, (C.kHeadColor, C.kHeadDepth))
        if not ready:
            print(f"capture: the joints / head frames not there after {waited:.2f} s: shooting anyway", flush=True)
        if args.aim:
            yaw, pitch = (float(v) for v in args.aim.split(","))
            head_aim_shot(robot, cam, cams, args.out, args.label, yaw, pitch, args.head_vel, args.note, args.frames)
            return  # it moved the head: the full teardown, as before
        if args.frames > 1:
            _shot(robot, cam, cams, args.out, args.label, args.note, depth_frames=args.frames)
            done()
            return
        if args.sweep:
            if not args.sweep_only:  # the look ahead, then the sweep in this same process (one GDK start, 12-11)
                _shot(robot, cam, cams, args.out, args.label, args.note)
                sys.stdout.flush()
            head_sweep(robot, cam, cams, args.out, args.label, [float(y) for y in args.sweep.split(",")],
                       args.head_vel, args.note, side_label=args.side_label or None)
            return  # it moved the head: the full teardown, as before
        for i in range(args.count):
            label = args.label if args.count == 1 else f"{args.label}_{i:02d}"
            t0 = time.time()
            _shot(robot, cam, cams, args.out, label, args.note)
            if i + 1 < args.count:
                time.sleep(max(0.0, args.every - (time.time() - t0)))
        done()  # read-only, every shot written: out now, before the GDK teardown that crashed (module doc)


def done(code: int = 0) -> None:
    """End the process now: output flushed, no gdk_release / destructors (see the module doc), unless
    ROPLAY_CAPTURE_RELEASE=1 (then return: the caller's `with gdk()` releases as before)."""
    if os.environ.get("ROPLAY_CAPTURE_RELEASE") == "1":
        return
    for f in (sys.stdout, sys.stderr):
        try:
            f.flush()
        except Exception:  # noqa: BLE001
            pass
    os._exit(code)


def _head_to(robot, q, vel, settle=True):
    """The vendor's head move (character.py's nod), checked by the motion gate and the dead-man first (a one-shot
    command: once sent it runs to the end), then waited out. `vel`: the real peak (rad/s); the vendor is sent
    g2math.head_command_vel(vel) (12-10: its speed is about a mean, the peak ~2.5x it)."""
    import motion_gate
    from g2math import HEAD_PEAK_RATIO, head_command_vel

    motion_gate.check()
    motion_gate.require_deadman()
    q0 = positions(robot, HEAD)
    robot.move_head_joint(list(q), [head_command_vel(vel)] * 3)
    # (the call blocks until the move ends; this waits out a controller that doesn't: the mean is ~half the peak)
    t_end = time.time() + 2.0 + 1.5 * HEAD_PEAK_RATIO * max(abs(a - b) for a, b in zip(q, q0)) / vel
    while time.time() < t_end:
        if max(abs(a - b) for a, b in zip(positions(robot, HEAD), q)) < HEAD_TOL:
            break
        time.sleep(0.05)
    else:
        raise RuntimeError(f"head not at {q} after the move: at {positions(robot, HEAD)}")
    if settle:  # still before a shot; a move with no shot after it (the way back) doesn't wait (12-11)
        time.sleep(HEAD_SETTLE_S)


def _moves_bound(h0, stops, vel) -> float:
    """s the head moves h0 -> each stop -> h0 can take at most (each move as _head_to bounds it, its settle and a
    shot): how long the head-moving record holds others off if this process dies without clearing it."""
    from g2math import HEAD_PEAK_RATIO

    pts = [list(h0)] + [list(q) for q in stops] + [list(h0)]
    return sum(2.0 + 1.5 * HEAD_PEAK_RATIO * max(abs(a - b) for a, b in zip(p, q)) / vel + HEAD_SETTLE_S + 2.0
               for p, q in zip(pts, pts[1:]))


@contextlib.contextmanager
def _head_busy(who, h0, stops, vel):
    """While the head is away (until it is back): others wait for it (motion_gate.wait_head: a capture, another
    head move, an arm or gripper command), first waiting out another process's head move."""
    import motion_gate

    motion_gate.wait_head(gate=True)
    motion_gate.head_moving(who, time.time() + _moves_bound(h0, stops, vel))
    try:
        yield
    finally:
        motion_gate.head_still()


def head_sweep(robot, cam, cams, out, label, yaws, vel=HEAD_VEL, note="", side_label=None):
    """MOVES THE HEAD. Turn the head yaw (idx11, + = to the robot's left) to each of `yaws` (clamped into
    its safe range), take a shot there (<label>_yaw+0.60 ...), and turn it back where it was. Only the
    head moves; the other head joints stay. Refuses when the robot isn't healthy or the gate says stop.
    Run by the operator, with permission (nothing in the eyes calls this by itself)."""
    bad = health(robot)
    if bad:
        raise RuntimeError(f"not healthy: {bad}")
    if not 0 < vel <= HEAD_VEL_MAX:
        raise ValueError(f"head speed {vel} outside (0, {HEAD_VEL_MAX}] rad/s")
    h0 = positions(robot, HEAD)
    lo, hi = safe_limits(robot)[HEAD[0]]
    stops = []
    for y in yaws:
        q = list(h0)
        q[0] = min(max(float(y), lo), hi)
        stops.append(q)
    with _head_busy(f"capture_view {label} sweep", h0, stops, vel):
        try:
            for q in stops:
                _head_to(robot, q, vel)
                _shot(robot, cam, cams, out, f"{side_label or label}_yaw{q[0]:+.2f}", note)
        finally:
            _head_to(robot, h0, vel, settle=False)  # back (the gate is checked: a stop leaves the head where it is)
    print("head back:", [round(x, 4) for x in positions(robot, HEAD)], "health:", health(robot) or "OK", flush=True)


def head_aim_shot(robot, cam, cams, out, label, yaw, pitch, vel=HEAD_VEL, note="", depth_frames=1):
    """MOVES THE HEAD. Turn (idx11) and pitch (idx13) the head to (yaw, pitch), clamped into their safe ranges, take
    the shot there (label as given: it is the look's frame), and move the head back where it was -- as head_sweep:
    the gate checked before each move, refused when the robot isn't healthy."""
    bad = health(robot)
    if bad:
        raise RuntimeError(f"not healthy: {bad}")
    if not 0 < vel <= HEAD_VEL_MAX:
        raise ValueError(f"head speed {vel} outside (0, {HEAD_VEL_MAX}] rad/s")
    h0 = positions(robot, HEAD)
    lim = safe_limits(robot)
    q = list(h0)
    q[0] = min(max(float(yaw), lim[HEAD[0]][0]), lim[HEAD[0]][1])
    q[2] = min(max(float(pitch), lim[HEAD[2]][0]), lim[HEAD[2]][1])
    with _head_busy(f"capture_view {label} aim", h0, [q], vel):
        try:
            _head_to(robot, q, vel)
            _shot(robot, cam, cams, out, label, note, depth_frames=depth_frames)
        finally:
            _head_to(robot, h0, vel, settle=False)  # back (the gate is checked: a stop leaves the head where it is)
    print("head back:", [round(x, 4) for x in positions(robot, HEAD)], "health:", health(robot) or "OK")


def _depth(im, h, w):
    d = np.frombuffer(bytes(im.data), np.uint16)
    return d.reshape(h, w) if d.size == h * w else cv2.imdecode(np.frombuffer(bytes(im.data), np.uint8),
                                                                cv2.IMREAD_UNCHANGED)


def depth_median(stack):
    """Per-pixel median of depth frames (uint16 mm), missing readings (0) left out -- as eyes/scene.HeadFrames."""
    st = np.stack(stack).astype(float)
    if len(stack) == 1:
        return st[0].astype(np.uint16)
    st[st == 0] = np.nan
    with np.errstate(all="ignore"):
        med = np.nanmedian(st, axis=0)
    return np.nan_to_num(med, nan=0.0).astype(np.uint16)


def _depth_frames(cam, t, first, n, wait_s=2.0):
    """`first` and up to n-1 newer depth frames (distinct stamps, within `wait_s`) -> (their median, stamps used)."""
    frames, stamps = [first], [int(first.timestamp_ns)]
    t_end = time.time() + wait_s
    while len(frames) < n and time.time() < t_end:
        im = cam.get_latest_image(t, 200)
        if im is not None and int(im.timestamp_ns) not in stamps:
            frames.append(im)
            stamps.append(int(im.timestamp_ns))
        else:
            time.sleep(0.01)
    return depth_median([_depth(f, first.height, first.width) for f in frames]), stamps


def _shot(robot, cam, cams, out, label, note, depth_frames=1):
    meta = {"label": label, "note": note, "t": time.time(), "joints": _joints(robot)}
    for key, t in cams.items():
        im = cam.get_latest_image(t, 2000)
        if im is None:
            meta[key] = "no image"
            continue
        h, w = im.height, im.width
        buf = np.frombuffer(bytes(im.data), np.uint8)
        meta[key] = dict(w=w, h=h, ts=int(im.timestamp_ns), enc=str(getattr(im, "encoding", "")))
        path = os.path.join(out, f"{label}_{key}")
        if "depth" in key:
            if depth_frames > 1:
                d, stamps = _depth_frames(cam, t, im, depth_frames)
                meta[key].update(frames=len(stamps), ts_all=stamps)
            else:
                d = _depth(im, h, w)
            np.save(path + ".npy", d)
        elif buf.size == h * w * 3:
            cv2.imwrite(path + ".jpg", cv2.cvtColor(buf.reshape(h, w, 3), cv2.COLOR_RGB2BGR))
        else:
            open(path + ".jpg", "wb").write(buf.tobytes())
    meta["joints_after"] = _joints(robot)
    # the record last, whole or not at all (a reader takes a capture whose <label>.json is there: eyes_scene.py)
    tmp = os.path.join(out, label + ".json.tmp")
    with open(tmp, "w") as f:
        json.dump(meta, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, os.path.join(out, label + ".json"))
    print("saved", label, {k: (v if isinstance(v, str) else f"{v['w']}x{v['h']}")
                               for k, v in meta.items() if k.endswith(("color", "depth"))})


if __name__ == "__main__":
    main()
