"""Ping pong on the robot, stages 0-2 (docs/research/ping_pong_robot_day.md). Runs ON the Thor in the
voice env; every subcommand also rehearses on the Mac against the twin (--twin: rendered stereo, head
depth and LiDAR, SimRobot, no motion gate), which is how it was tested.

    source roplay/runtime/g2/voice/env.sh                       # on the Thor: GDK + our venv
    python scripts/play_rally_robot.py check                    # 0a: every source delivers; stereo calibration saved. No motion.
    python scripts/play_rally_robot.py sensors                  # 0b: guided recording + live pass lines. No motion.
    python scripts/play_rally_robot.py analyse RUN_DIR          # 0c (Mac or Thor): replay; noise numbers for the twin
    python scripts/play_rally_robot.py setup                    # 12-13: calibrate to the table (head looks; says where to roll it)
    python scripts/play_rally_robot.py paddle                   # 1a: paddle on: model vs tape, < 1 cm. No motion.
    python scripts/play_rally_robot.py glide                    # 1b: paddle on, 0.3 rad/s, every stop tested
    python scripts/play_rally_robot.py zone --points 20         # 2: the zone game (rung 0)

Output: $ROPLAY_DATA/ping_pong/<time>_<stage>/summary.json (every pass line). Exit code 0 only if all
passed. Motion (glide, zone) needs a console page open (the dead-man) and the gate opened with START;
PAUSE / STOP / the e-stop work as everywhere. The arm moves at the profile's 0.3 rad/s: nothing here
raises it. A typed `stop` + Enter is the stop word (the voice loop isn't running in these stages).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

DATA = Path(os.environ.get("ROPLAY_DATA", "/data/roplay"))
G2 = ROOT / "roplay" / "runtime" / "g2"
EXTRINSICS_FILE = ROOT / "data" / "robot" / "g2_2026-11-28" / "sensor_extrinsics.json"
STEREO_KEYS = ("kHeadLeftStereoToHeadLink3", "kHeadRightStereoToHeadLink3", "kHeadLeftStereoToHeadRightStereo")
SAFE_ABORTS = ("voice_stop_word", "person_in_reach", "person_near")  # a point called off on purpose, not a fault
WATCH_KEEP_S = 0.5  # a person-watch source silent this long = a stop (0.2 s in the rally at speed; at 0.3 rad/s
#                     the arm moves < 15 cm meanwhile, and the Thor's watch loop time isn't measured yet: 0b does)

# pass lines; docs/research/ping_pong_robot_day.md quotes these
PASS = {
    "pairs_per_s": 25.0,          # stereo pairs per second (the stream is 30 fps)
    "unpaired_frac": 0.05,        # left frames with no right frame within 5 ms
    "track_ms_p90": 25.0,         # tracker per pair on the Thor (the twin assumes 50 ms for the whole pipeline)
    "found_in_flight": 0.85,      # of the frames inside a ball's tracked flight
    "false_person_frac": 0.02,    # frames with a person point < 1.1 m while everyone stays > 2 m away
    "table_drift_m": 0.02,        # table fit: repeat looks / start vs end
    "table_drift_deg": 1.0,
    "watch_ms_p90": 100.0,        # person watch per frame on the Thor (head depth / LiDAR sweep), p90
    "stop_latency_s": 0.30,       # trigger -> arm holding (stop word: typed; person: first point < 1.1 m)
    "min_table_clear_m": 0.12,    # measured paddle over the table, whole run
    "min_table_distance_m": 0.10,     # lowest corner over / within 15 cm of the table (the zones: ~0.19 in the twin)
    "route_table_distance_m": 0.14,   # the glide routes (tuck -> ready -> zones -> ready -> tuck): the runbook's 14 cm
    #                                   (routine.ROUTE_CLEAR_M plans 15; 12-06: 4.6 cm before the route fix)
    "zone_calls_agree": 0.9,      # stage 2: the robot's call (blocked / passed) vs what the person saw
}


def out_dir(stage: str) -> Path:
    base = DATA / "ping_pong" / f"{time.strftime('%Y%m%d_%H%M%S')}_{stage}"
    base.parent.mkdir(parents=True, exist_ok=True)
    d, n = base, 1
    while True:  # two runs started in the same second must not share (overwrite) a run dir
        try:
            d.mkdir()
            return d
        except FileExistsError:
            n += 1
            d = base.with_name(f"{base.name}_{n}")


class Stdin:
    """The one reader of the terminal. While a rally is attached (stages 1-2), a typed `stop` (any stop
    word) goes straight to its reflex -- the arm holds -- and every other line answers the prompts."""

    def __init__(self):
        import queue

        self.q: "queue.Queue[str]" = queue.Queue()
        self.rally = None
        self.stop_t = None
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        for ln in sys.stdin:
            ln = ln.strip()
            if self.rally is not None and self.rally.reflex.heard(ln):
                self.stop_t = self.rally.robot.now()
                print("    (stop word sent: the arm holds)", flush=True)
                continue
            self.q.put(ln)
        self.q.put("q")  # stdin closed: quit at the next prompt

    def input(self, prompt: str) -> str:
        print(prompt, end="", flush=True)
        return self.q.get()


_STDIN = None


def stdin() -> Stdin:
    global _STDIN
    if _STDIN is None:
        _STDIN = Stdin()
    return _STDIN


def ask(msg: str, auto: bool) -> str:
    print(f"\n>>> {msg}", flush=True)
    if auto:
        return ""
    return stdin().input("    Enter to go, q to quit: ").strip().lower()


def line(value, need: str, ok: bool) -> dict:
    return {"value": value, "need": need, "ok": bool(ok)}


def report(d: Path, lines: dict, extra: dict) -> int:
    ok = bool(lines) and all(v["ok"] for v in lines.values())
    (d / "summary.json").write_text(json.dumps({"pass": ok, "lines": lines, **extra}, indent=1, default=str))
    print("\n=== pass lines ===")
    for k, v in lines.items():
        print(f"  {'PASS' if v['ok'] else 'FAIL'}  {k}: {v['value']}  (needs {v['need']})")
    print(f"\n{'ALL PASS' if ok else 'NOT PASSED'} -> {d / 'summary.json'}", flush=True)
    return 0 if ok else 1


# --- the robot or the twin ----------------------------------------------------------------------------
class Rig:
    """Sensors (read-only), clock, stereo, and the arm when the stage moves it."""

    def __init__(self, twin: bool, arm: bool, seed: int = 2, contact: str = "soft"):
        """contact (twin only): the ball scene's contact model ("published": the R1 kit's dry-runs, whose
        fits must recover the published table / rubber)."""
        self.twin_mode, self.arm = twin, None
        self.timers: list = []  # twin: (time, fn) run from the control tick
        if twin:
            from roplay.rally.robot_rig import TwinSensors
            from roplay.rally.twin import RallyTwin

            self.tw = RallyTwin(seed=seed, stand_name="rally_stand", contact=contact)
            self.now = self.tw.robot.now
            self.sensors = TwinSensors(self.tw, seed=seed)
            self.arm = self.tw.robot if arm else None
            self.gate_state = lambda: None
            return
        if str(G2) not in sys.path:
            sys.path.insert(0, str(G2))
        import motion_gate  # noqa: E402
        from g2common import gdk  # noqa: E402 -- the vendor GDK: only on the Thor

        from roplay.rally.robot_rig import GdkSensors

        self._gdk_cm = gdk()  # kept: a dropped context manager is collected and its finally releases the GDK
        self.g = self._gdk_cm.__enter__()  # never released: GDK 4.1.5 can abort in gdk_release
        self.gdk_robot = self.g.Robot()
        t0 = time.monotonic()
        self.now = lambda: time.monotonic() - t0
        self.gate_state = motion_gate.state
        if arm:
            from real_g2 import RealG2  # noqa: E402

            from roplay.sim.scene import generate

            st = motion_gate.state()
            if st is not None:
                raise SystemExit(f"the motion gate is closed ({st[0]}: {st[1]}): open a console page and press START")
            self.arm = RealG2(self.gdk_robot, generate(0))  # refuses if the robot isn't healthy
            self.now = self.arm.now
        self.sensors = GdkSensors(self.g, self.gdk_robot, self.now)

    def wait(self, dt: float) -> None:
        if self.twin_mode:
            t_end = self.now() + dt
            while self.now() < t_end:
                self.tw.robot.wait(0.01)
                self.tick(self.now())
        else:
            time.sleep(dt)

    def tick(self, now: float) -> None:
        """Twin: step the ball scene (and its rendered cameras) and run due timers."""
        if not self.twin_mode:
            return
        self.tw.tick(now)
        due = [x for x in self.timers if x[0] <= now]
        self.timers = [x for x in self.timers if x[0] > now]
        for _, fn in due:
            fn()

    def after(self, secs: float, fn) -> None:
        self.timers.append((self.now() + secs, fn))

    def stereo(self, table, calib, record_dir=None):
        """(tracker, source): source.start() / stop() / pairs / unpaired / clock.domain; tracker.poll."""
        from roplay.rally.robot_rig import head_pose_table
        from roplay.rally.stereo import StereoRig, StereoTracker

        joints = self.sensors.joints()
        if self.twin_mode:
            from roplay.rally.stereo_sim import RenderedStereo

            eyes = RenderedStereo(self.tw, seed=1, record_dir=str(record_dir) if record_dir else None)
            eyes.tracker.set_head(head_pose_table(joints, table))  # the calibrated table, as on the robot
            self.tw.tracker = eyes
            return eyes, _TwinStereoSource(eyes)
        rig = StereoRig.from_robot(calib["intrinsics"], calib["extrinsics"])
        tracker = StereoTracker(rig, head_pose_table(joints, table), transport_s=0.0)
        from roplay.rally.stereo_robot import GdkStereoSource

        return tracker, GdkStereoSource(tracker, now=self.now, gdk=self.g, record_dir=str(record_dir) if record_dir else None)


class _TwinStereoSource:
    unpaired = 0

    class clock:  # noqa: N801
        domain = "twin"

    def __init__(self, eyes):
        self.eyes = eyes

    @property
    def pairs(self) -> int:
        return len(self.eyes.truth)

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


def tracker_of(t):
    return getattr(t, "tracker", t)  # RenderedStereo wraps the real StereoTracker


def read_calib(rig: Rig) -> dict:
    """Stereo lens (GDK) + mounts (live TF, else the repo's factory dump)."""
    if rig.twin_mode:
        from roplay.rally.stereo_sim import SIM_K

        return {"intrinsics": {"left": SIM_K, "right": SIM_K}, "extrinsics": json.loads(EXTRINSICS_FILE.read_text()),
                "source": "twin"}
    from roplay.rally.stereo_robot import read_intrinsics

    g = rig.g
    cam = g.Camera([g.CameraType.kHeadStereoLeft, g.CameraType.kHeadStereoRight])
    for _ in range(50):  # the first frames take a moment
        try:
            if cam.get_latest_image(g.CameraType.kHeadStereoLeft, 0.0) is not None:
                break
        except RuntimeError:
            pass
        time.sleep(0.1)
    intr = read_intrinsics(g, cam)
    ext, src = {}, "tf"
    try:
        tf = g.TF()
        time.sleep(1.2)  # the TF buffer fills a moment after TF() is made
        E = g.SensorExtrinsicType
        for k in STEREO_KEYS:
            t = tf.get_tf_from_sensor(getattr(E, k))
            ext[k] = {"t": [t.translation.x, t.translation.y, t.translation.z],
                      "q_xyzw": [t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w]}
    except Exception as e:  # noqa: BLE001
        print(f"  live TF failed ({e}); using {EXTRINSICS_FILE}")
        ext, src = json.loads(EXTRINSICS_FILE.read_text()), "file"
    return {"intrinsics": intr, "extrinsics": ext, "source": src}


def latest_calib(twin_rig: Rig) -> dict:
    if twin_rig.twin_mode:
        return read_calib(twin_rig)
    runs = sorted((DATA / "ping_pong").glob("*_check/stereo_calib.json"))
    if not runs:
        raise SystemExit("no stereo calibration yet: run `check` first")
    return json.loads(runs[-1].read_text())


def geometry(joints: dict, table):
    """Paddle kinematics + the rally's gate at the robot's pose now (torso, head, left arm frozen)."""
    from roplay.embodiment.profile import load_profile
    from roplay.rally.config import load_rally
    from roplay.rally.paddle import PaddleKin
    from roplay.rally.safety_gate import SafetyGate

    cfg, prof = load_rally(), load_profile("agibot_g2_omnipicker")
    body = prof.groups["body"] + prof.groups["head"]
    other = [n for a, s in prof.arms.items() if a != cfg.arm for n in s.joints]
    kin = PaddleKin(prof, cfg, {n: joints[n] for n in body + other if n in joints})
    return cfg, kin, SafetyGate(cfg, kin, table)


def blade_from(kin, table, joints_fn):
    def f():
        j = joints_fn()
        try:
            p, R = kin.fk({n: j[n] for n in kin.joints})
        except KeyError:
            return None, None
        return table.to_table(p), table.rot_to_table(R)
    return f


def person_watch(rig: Rig, gate, table, kin, joints_fn):
    from roplay.rally.head_depth import PersonWatch
    from roplay.rally.robot_rig import SenseLoop

    from roplay.rally.head_depth import _robot

    _robot().self_filter  # built once (~10 s): before the thread, or the watch reads silent meanwhile (= stop)
    watch = PersonWatch(gate.shoulder_table, table, keep_s=WATCH_KEEP_S, sources=("head_depth", "lidar_front", "lidar_rear"))
    sense = SenseLoop(rig.sensors, watch, blade_from(kin, table, joints_fn))
    if not rig.twin_mode:
        sense.start()
    return watch, sense


def table_lines(fit, fits) -> dict:
    from roplay.rally.config import load_rally
    from roplay.rally.table_cal import check_drift

    if fit is None:
        return {"table_found": line(False, "a table fit from the head depth", False)}
    ok = [f for f in fits if f is not None]
    worst, cfg = (0.0, 0.0), load_rally()
    for f in ok:
        r = check_drift(fit.corners, f.corners, cfg)
        worst = max(worst[0], r.shift_m), max(worst[1], r.tilt_deg, r.yaw_deg)
    return {"table_found": line(f"sides seen {fit.sides_seen}, end line rms {fit.edge_rms_m * 1e3:.1f} mm", "a fit", True),
            "table_repeat": line(f"{len(ok)}/{len(fits)} single looks fit; worst {worst[0] * 100:.1f} cm / {worst[1]:.2f} deg",
                                 f"all fit, <= {PASS['table_drift_m'] * 100:.0f} cm / {PASS['table_drift_deg']} deg",
                                 len(ok) == len(fits) and worst[0] <= PASS["table_drift_m"] and worst[1] <= PASS["table_drift_deg"])}


def save_table(d: Path, fit, joints) -> None:
    (d / "table.json").write_text(json.dumps({"R": fit.table.R.tolist(), "t": fit.table.t.tolist(),
                                              "corners_base": fit.corners.tolist()}))
    (d / "joints.json").write_text(json.dumps(joints))


# --- 0a: check ---------------------------------------------------------------------------------------
def cmd_check(a) -> int:
    from roplay.rally.stereo import StereoRig

    d = out_dir("check")
    rig = Rig(a.twin, arm=False)
    calib = read_calib(rig)
    (d / "stereo_calib.json").write_text(json.dumps(calib, indent=1))
    k = calib["intrinsics"]["left"]
    lines = {"stereo_lens": line(f"fx {k['intrinsic'][0]:.0f}, {k['size']}", "read from the GDK", k["intrinsic"][0] > 0)}
    b = StereoRig.from_robot(calib["intrinsics"], calib["extrinsics"]).baseline
    lines["stereo_baseline"] = line(f"{b * 100:.1f} cm", "5.5-6.5 cm", 0.055 < b < 0.065)
    r = rig.sensors.head_depth()
    valid = float((r[1] > 0).mean()) if r is not None else 0.0
    lines["head_depth"] = line(f"{valid:.0%} valid pixels", ">= 60%", valid >= 0.6)
    for name in ("lidar_front", "lidar_rear"):
        rr = rig.sensors.lidar(name)
        n = len(rr[1]) if rr is not None else 0
        lines[name] = line(f"{n} points", ">= 500 (a room gives ~20k)", n >= 500)
    head = {n: round(v, 3) for n, v in rig.sensors.joints().items() if "_head_" in n}
    lines["joints"] = line(head, "the 3 head joints read", len(head) == 3)
    clock = getattr(getattr(rig.sensors, "clock", None), "domain", "twin")
    return report(d, lines, {"calib_source": calib["source"], "stamp_clock": clock, "gate": rig.gate_state()})


# --- setup: calibrate to the table it was wheeled to (head moves only) ------------------------------------
SETUP_MAX_S = 15.0  # the setup is a one-off: seconds are fine, under this (the brief's budget)
HEAD_NAMES = ("idx11_head_joint1", "idx12_head_joint2", "idx13_head_joint3")


def speak(msg: str) -> None:
    """Said to the people at the table: printed (and logged by the caller). The voice loop doesn't run in these
    stages (as the stop word): the operator reads it out, or a later stage pipes it to the TTS."""
    print(f"\n  SAY: {msg}", flush=True)


def head_mover(rig: "Rig"):
    """head_to(q) for the setup's looks: the twin moves its head joints at the vendor head's speed; the robot uses
    the vendor head move through the motion gate and the dead-man (capture_view._head_to, the robot's 0.3 rad/s head
    rule). Only the head moves."""
    if rig.twin_mode:
        from roplay.rally.head_view import head_limits

        vel, _ = head_limits(rig.tw.robot.profile, rig.tw.robot.profile.control.max_joint_vel_rad_s)

        def head_to(q):
            names = [n for n in HEAD_NAMES if n in q]
            rig.tw.robot.move_joints(names, [q[n] for n in names], vel)
        return head_to
    import capture_view  # noqa: E402 -- roplay/runtime/g2 (on sys.path for the robot rig)

    def head_to(q):
        now = rig.sensors.joints()
        capture_view._head_to(rig.gdk_robot, [q.get(n, now[n]) for n in HEAD_NAMES], capture_view.HEAD_VEL)
    return head_to


def cmd_setup(a) -> int:
    """Calibrate to whatever table the robot was wheeled to (roplay.rally.table_setup): three head looks, the table
    (top, edges, corners, height, net), the robot's pose, the stance for this table, the head pose for play, reach and
    view checks; where to roll it if it's off the spot (spoken + logged); the session file the later stages read
    (`--session`). MOVES THE HEAD ONLY (gate + dead-man on the robot); the torso posture is reported, not commanded."""
    from roplay.embodiment.profile import load_profile
    from roplay.rally import table_setup as ts
    from roplay.rally.head_depth import _robot
    from roplay.rally.robot_rig import head_pose_table
    from roplay.rally.routine import READY_X

    d = out_dir("setup")
    rig = Rig(a.twin, arm=False)
    if a.twin:
        rig.tw.table = ts.TableFrame.behind_end(standoff=a.twin_standoff, y=a.twin_y, base_z=rig.tw.table.t[2],
                                                yaw=np.radians(a.twin_yaw_deg))
        rig.sensors.r = type(rig.sensors.r)(rig.tw.table, rig.sensors.joints())  # the moved robot's scene
    else:
        ask("SETUP: the head turns left, centre, right and to its play pose (no arm motion). Console page open?", a.yes)
    prof = load_profile("agibot_g2_omnipicker")
    if a.twin:
        from roplay.rally.stereo_sim import sim_rig

        stereo = sim_rig()
    else:
        from roplay.rally.stereo import StereoRig

        c = latest_calib(rig)
        stereo = StereoRig.from_robot(c["intrinsics"], c["extrinsics"])
    j0 = rig.sensors.joints()
    head_to = head_mover(rig)

    def reach(table, posture):
        cfg, kin, gate = geometry({**rig.sensors.joints(), **posture}, table)
        return ts.reach_check(kin, gate, table, {n: j0[n] for n in kin.joints})

    def wait(dt):
        rig.wait(dt)

    res = ts.run_setup(rig.sensors, head_to, prof, float(_robot().base_z), stereo,
                       lambda q, table: head_pose_table({**rig.sensors.joints(), **q}, table),
                       float(j0[HEAD_NAMES[2]]), reach=reach, contact_x=READY_X, wait=wait)
    speak(res.say)
    lines = {"table_found": line(res.fit_detail, "a table fit from the head depth looks", res.table is not None)}
    if res.table is not None:
        head_to({HEAD_NAMES[0]: res.head[HEAD_NAMES[0]], HEAD_NAMES[2]: res.head[HEAD_NAMES[2]]})
        ts.write_session(d / "session_cal.json", res, extra={"twin": bool(a.twin)})
        lines["placement"] = line(f"pose {({k: round(v, 3) for k, v in res.pose.items()})}, move {({k: round(v, 3) for k, v in res.move.items()})}",
                                  f"within {ts.PLACE_TOL_M * 100:.0f} cm / {ts.PLACE_TOL_DEG:.0f} deg of the spot", res.placement_ok)
        lines["table_height"] = line(f"{res.table_h:.3f} m (crouch {res.crouch_dz * 100:+.1f} cm), net {res.net_h}",
                                     "0.73-0.79 m", 0.72 <= res.table_h <= 0.80)
        lines["reach"] = line(res.reach, "3 zones along the end line", bool(res.reach.get("ok")))
        blind = [k for k, m in res.view.items() if m < 0 and k.startswith(ts.PLAY_POINTS)]
        lines["view"] = line(f"head {({k: round(v, 3) for k, v in res.head.items()})}; can't see {blind or 'nothing'}",
                             "the person's hit, the net and the contact window in both images", not blind)
    lines["time"] = line(res.timing, f"<= {SETUP_MAX_S:.0f} s", res.timing.get("total_s", 1e9) <= SETUP_MAX_S)
    return report(d, lines, {"say": res.say, "posture": res.posture, "session": str(d / "session_cal.json")})


def session_path(arg) -> "Path | None":
    """--session: a file, or "latest" (the newest *_setup/session_cal.json), or None (each stage fits the table
    itself, as before)."""
    if not arg:
        return None
    if arg == "latest":
        runs = sorted((DATA / "ping_pong").glob("*_setup/session_cal.json"))
        if not runs:
            raise SystemExit("--session latest: no setup run yet (run `setup` first)")
        return runs[-1]
    return Path(arg)


# --- 1a: paddle mount check (no motion) ---------------------------------------------------------------
def cmd_paddle(a) -> int:
    """Where the model puts the blade centre now, in tape-measurable terms; the operator measures and
    types the numbers; each must agree within 1 cm (docs/research/ping_pong_paddle_mount.md)."""
    from roplay.rally.robot_rig import calibrate_table

    d = out_dir("paddle")
    rig = Rig(a.twin, arm=False)
    fit, fits = calibrate_table(rig.sensors, wait=rig.wait)
    lines = table_lines(fit, fits)
    if fit is None:
        return report(d, lines, {})
    j = rig.sensors.joints()
    cfg, kin, _ = geometry(j, fit.table)
    p_b, R_b = kin.fk({n: j[n] for n in kin.joints})
    p = fit.table.to_table(p_b)
    n = fit.table.rot_to_table(R_b)[:, 2]
    model = {"height over the floor (cm)": round(100 * (p[2] + 0.76), 1), "height over the table top (cm)": round(100 * p[2], 1),
             "behind the robot's end line (cm)": round(100 * (-1.37 - p[0]), 1),
             "left of the centre line (cm)": round(100 * p[1], 1)}
    print("\nThe model's blade centre (the middle of the rubber face):")
    for k, v in model.items():
        print(f"  {k}: {v}")
    print(f"  face normal (table frame): {np.round(n, 2).tolist()}  (x = toward the person, z = up)")
    for k, v in model.items():
        if a.twin:
            got = v
        else:
            ans = stdin().input(f"  measured {k} (Enter to skip): ").strip()
            if not ans:
                continue
            got = float(ans)
        lines[f"paddle: {k}"] = line(f"model {v}, tape {got}", "within 1.0 cm", abs(got - v) <= 1.0)
    return report(d, lines, {"model": model, "face_normal_table": n.tolist()})


# --- 0b: sensors ----------------------------------------------------------------------------------
def cmd_sensors(a) -> int:
    from roplay.rally.robot_rig import calibrate_table
    from roplay.rally.table_cal import check_drift

    d = out_dir("sensors")
    rig = Rig(a.twin, arm=False)
    calib = latest_calib(rig)
    print("table: 5 head depth looks ...")
    fit, fits = calibrate_table(rig.sensors, wait=rig.wait)
    lines = table_lines(fit, fits)
    if fit is None:
        return report(d, lines, {})
    joints = rig.sensors.joints()
    save_table(d, fit, joints)
    cfg, kin, gate = geometry(joints, fit.table)
    watch, sense = person_watch(rig, gate, fit.table, kin, rig.sensors.joints)
    tracker, src = rig.stereo(fit.table, calib, record_dir=d / "stereo")
    src.start()
    phases = [("clear", a.secs_clear, "Everyone at least 2 m from the robot. Toss or gently hit balls over the "
                                      "table toward the robot from the far end, all over its half."),
              ("approach", a.secs_walk, "One person: walk to the robot's RIGHT side (~0.8 m from the arm), stand 3 s; "
                                        "then in FRONT of the arm (~0.8 m), 3 s; then back away past 2 m.")]
    res = {}
    try:
        for name, secs, msg in phases:
            if ask(f"phase '{name}' ({secs:.0f} s): {msg}", a.yes) == "q":
                break
            if rig.twin_mode:
                rig.tw.rally_mode = True
                rig.sensors.person_xy = None
                if name == "approach":
                    rig.after(secs * 0.3, lambda: setattr(rig.sensors, "person_xy", (-1.9, -0.9)))
                    rig.after(secs * 0.7, lambda: setattr(rig.sensors, "person_xy", None))
            n0, t_end, near = src.pairs, rig.now() + secs, []
            while rig.now() < t_end:
                if rig.twin_mode:
                    if name == "clear" and rig.tw.scene.ball_pos()[2] < -0.3:
                        rig.tw._hit(None)  # the twin person feeds the next ball
                    rig.wait(0.1)
                    sense.step()
                else:
                    time.sleep(0.1)
                pts = watch.points(rig.now() if not rig.twin_mode else max(s for s, _ in watch.latest.values()))
                near.append(min([float(np.linalg.norm(p.pos_table_m - watch.shoulder)) for p in pts] or [9.9]))
            res[name] = {"pairs": src.pairs - n0, "secs": secs, "near": near}
            print(f"  {name}: {src.pairs - n0} pairs, nearest person point {min(near):.2f} m")
    finally:
        sense.stop()
        src.stop()
    T = tracker_of(tracker)
    secs = sum(r["secs"] for r in res.values()) or 1.0
    pairs = sum(r["pairs"] for r in res.values())
    lines["pairs_per_s"] = line(round(pairs / secs, 1), f">= {PASS['pairs_per_s']}", pairs / secs >= PASS["pairs_per_s"])
    unp = src.unpaired / max(1, src.unpaired + pairs)
    lines["unpaired_frac"] = line(round(unp, 3), f"<= {PASS['unpaired_frac']}", unp <= PASS["unpaired_frac"])
    ms = float(np.percentile(T.proc_ms, 90)) if T.proc_ms else float("inf")
    lines["track_ms_p90"] = line(round(ms, 1), f"<= {PASS['track_ms_p90']}", ms <= PASS["track_ms_p90"])
    fl = flight_coverage(T.seen)
    lines["found_in_flight"] = line(fl, f">= {PASS['found_in_flight']} of the frames in tracked flights",
                                    fl["frac"] >= PASS["found_in_flight"] and fl["flights"] >= 3)
    if "clear" in res:
        fp = float(np.mean(np.array(res["clear"]["near"]) < 1.1))
        lines["false_person_frac"] = line(round(fp, 3), f"<= {PASS['false_person_frac']}", fp <= PASS["false_person_frac"])
    if "approach" in res:
        mn = min(res["approach"]["near"])
        lines["person_seen"] = line(f"nearest {mn:.2f} m", "< 1.1 m while someone stood ~0.8 m away", mn < 1.1)
    fit2, _ = calibrate_table(rig.sensors, wait=rig.wait)
    if fit2 is not None:
        r = check_drift(fit.corners, fit2.corners, cfg)
        lines["table_drift"] = line(f"{r.shift_m * 100:.1f} cm / {max(r.tilt_deg, r.yaw_deg):.2f} deg",
                                    f"<= {PASS['table_drift_m'] * 100:.0f} cm / {PASS['table_drift_deg']} deg", r.ok)
    wm = float(np.percentile(watch.proc_ms, 90)) if watch.proc_ms else float("inf")
    lines["watch_ms_p90"] = line(round(wm, 1), f"<= {PASS['watch_ms_p90']}", wm <= PASS["watch_ms_p90"])
    if getattr(src, "errors", None):
        lines["stereo_errors"] = line(src.errors[:3], "none", False)
    return report(d, lines, {"stamp_clock": src.clock.domain, "sense_errors": sense.errors[:10], "head_joints":
                             {k: v for k, v in joints.items() if "_head_" in k}})


def flight_coverage(seen) -> dict:
    """Of the frames inside each tracked flight (first to last sighting, sightings < 0.3 s apart, >= 5
    of them), the share that had the ball."""
    st = [t for t, o in seen if o is not None]
    if len(st) < 5:
        return {"frac": 0.0, "flights": 0}
    allt = np.array([t for t, _ in seen])
    flights, start, prev = [], st[0], st[0]
    for t in st[1:] + [float("inf")]:
        if t - prev > 0.3:
            flights.append((start, prev))
            start = t
        prev = t
    stt = np.array(st)
    hit = tot = used = 0
    for a, b in flights:
        got = int(((stt >= a) & (stt <= b)).sum())
        if got >= 5:
            hit, tot, used = hit + got, tot + int(((allt >= a) & (allt <= b)).sum()), used + 1
    return {"frac": round(hit / tot, 3) if tot else 0.0, "flights": used}


# --- 0c: analyse ------------------------------------------------------------------------------------
def cmd_analyse(a) -> int:
    from roplay.rally.geometry import TableFrame
    from roplay.rally.robot_rig import head_pose_table
    from roplay.rally.stereo import StereoRig, StereoTracker
    from roplay.rally.stereo_robot import replay

    run = Path(a.run)
    cal = Path(a.calib) if a.calib else sorted(run.parent.glob("*_check/stereo_calib.json"))[-1]
    calib = json.loads(cal.read_text())
    tb = json.loads((run / "table.json").read_text())
    table = TableFrame(np.array(tb["R"]), np.array(tb["t"]))
    joints = json.loads((run / "joints.json").read_text())
    T_head = head_pose_table(joints, table)
    tr = StereoTracker(StereoRig.from_robot(calib["intrinsics"], calib["extrinsics"]), T_head)
    rows = replay(str(run / "stereo"), tr)
    out = {"pairs": len(rows), "found": sum(o is not None for _, o in rows), "flight_coverage": flight_coverage(tr.seen),
           "track_ms_median": float(np.median(tr.proc_ms)) if tr.proc_ms else None,
           "noise_by_range": flight_residuals(tr.seen, T_head[:3, 3]),
           "twin_assumes_mm": {"<1.5 m": "~5", "1.5-2.5 m": "~14", ">2.5 m": "~31"}}
    if (run / "stereo" / "index.jsonl").read_text().find('"truth"') >= 0:
        out["true_error_by_range"] = truth_errors(run, tr.seen, T_head[:3, 3])
    (run / "analysis.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


def flight_residuals(seen, head) -> dict:
    """Per-frame noise by range from the head: each run of 7 consecutive sightings (< 0.1 s apart, no
    bounce inside) gets a quadratic per axis; the middle sighting's residual, scaled for the fit's
    degrees of freedom, is one noise sample (3D). The twin's tracker noise model should match it."""
    pts = [(t, o.pos_table_m) for t, o in seen if o is not None]
    bins = {"<1.5 m": [], "1.5-2.5 m": [], ">2.5 m": []}
    W = 7
    for i in range(len(pts) - W + 1):
        win = pts[i:i + W]
        t = np.array([w[0] for w in win])
        if np.any(np.diff(t) > 0.1):
            continue
        P = np.array([w[1] for w in win])
        z = P[:, 2]
        k = int(np.argmin(z))
        if 0 < k < W - 1 and z[k] < 0.06:  # a bounce inside the window
            continue
        tt = t - t[W // 2]
        A = np.c_[np.ones(W), tt, tt * tt]
        r = P - A @ np.linalg.lstsq(A, P, rcond=None)[0]
        e = float(np.linalg.norm(r[W // 2])) * np.sqrt(W / (W - 3))
        rng = float(np.linalg.norm(P[W // 2] - head))
        bins["<1.5 m" if rng < 1.5 else "1.5-2.5 m" if rng < 2.5 else ">2.5 m"].append(e)
    return {k: {"n": len(v), "median_mm": round(1e3 * float(np.median(v)), 1)} for k, v in bins.items() if v}


def truth_errors(run: Path, seen, head) -> dict:
    """Twin recordings carry the true ball: the tracker's real error by range (checks the estimate above)."""
    idx = [json.loads(x) for x in (run / "stereo" / "index.jsonl").read_text().splitlines()]
    truth = {round(r["stamp"], 6): np.array(r["truth"]) for r in idx if "truth" in r}
    rows = []
    for t, o in seen:
        p = truth.get(round(t, 6))
        if o is not None and p is not None:
            rows.append((float(np.linalg.norm(p - head)), o.pos_table_m - p))
    if not rows:
        return {}
    bias = np.median(np.array([r[1] for r in rows]), 0)  # the calibrated table vs the true one: shifts every point alike
    bins = {"<1.5 m": [], "1.5-2.5 m": [], ">2.5 m": []}
    for rng, e in rows:
        bins["<1.5 m" if rng < 1.5 else "1.5-2.5 m" if rng < 2.5 else ">2.5 m"].append(float(np.linalg.norm(e - bias)))
    out = {k: {"n": len(v), "median_mm": round(1e3 * float(np.median(v)), 1)} for k, v in bins.items() if v}
    out["table_frame_bias_mm"] = np.round(1e3 * bias, 1).tolist()
    return out


# --- motion stages: shared ------------------------------------------------------------------------
def build_motion_rig(a, stage: str, with_ball: bool, contact: str = "soft"):
    """The arm, the table, the rally (tracker or none), the person watch, a measured-clearance tick.
    contact: the twin ball scene's contact model (ignored on the robot)."""
    from roplay.rally.geometry import clearances, table_distance, paddle_corners
    from roplay.rally.robot_rig import build_rally, calibrate_table

    d = out_dir(stage)
    rig = Rig(a.twin, arm=True, contact=contact)
    calib = latest_calib(rig) if with_ball else None
    fit, fits = calibrate_table(rig.sensors, wait=rig.wait)
    lines = table_lines(fit, fits)
    if fit is None:
        return d, rig, None, None, None, lines, None
    table = fit.table
    sp = session_path(getattr(a, "session", None))
    if sp is not None:  # 12-13: the setup's calibration in place of this stage's own fit; this fit checks it held
        from roplay.rally.config import load_rally
        from roplay.rally.table_cal import check_drift
        from roplay.rally.table_setup import session_table

        table = session_table(sp)
        hx, hy = 1.37, 0.7625
        cs = np.array([table.to_base(c) for c in ([-hx, -hy, 0], [-hx, hy, 0], [hx, hy, 0], [hx, -hy, 0])])
        dr = check_drift(cs, fit.corners, load_rally())
        lines["session_held"] = line(f"{sp.name}: moved {dr.shift_m * 100:.1f} cm / {max(dr.tilt_deg, dr.yaw_deg):.2f} deg",
                                     "the table where the setup found it (drift rule)", dr.ok)
        if not dr.ok:
            return d, rig, None, None, None, lines, None
    save_table(d, fit, rig.sensors.joints())

    class NoBall:
        def poll(self, now):
            return []

    tracker, src = rig.stereo(table, calib, record_dir=d / "stereo") if with_ball else (NoBall(), None)
    rally = build_rally(rig.arm, table, tracker, None)
    if rig.twin_mode:
        rig.tw.rally = rally  # the twin's person serves at this rally's called zone
        rig.tw.rally_mode = False
    joints_fn = (lambda: dict(zip(rally.names, rig.arm.joint_positions(rally.names)))) if rig.twin_mode else rig.sensors.joints
    # the watch's thread gets its own kinematics: PaddleKin's FK mutates its solver state (not thread-safe)
    _, kin_watch, _ = geometry(rig.sensors.joints(), table)
    watch, sense = person_watch(rig, rally.gate, table, kin_watch, lambda: {**rig.sensors.joints(), **joints_fn()})
    rally.persons = watch
    clear = {"table": float("inf"), "near": float("inf"), "net": float("inf"), "n": 0}

    def tick(now):
        rig.tick(now)
        q = dict(zip(rally.names, rig.arm.joint_positions(rally.names)))  # measured
        p, R = rally.kin.fk(q)
        corners = np.array([table.to_table(c) for c in paddle_corners(p, R, rally.cfg)])
        tc, nc = clearances(corners)
        clear["table"], clear["net"] = min(clear["table"], tc), min(clear["net"], nc)
        clear["near"] = min(clear["near"], table_distance(corners))
        clear["n"] += 1
        if rig.twin_mode and clear["n"] % 5 == 0:
            sense.step()  # the twin: the person watch in the control loop (on the robot: its own thread)

    rally.on_tick = tick
    rig.arm.reflex = rally.reflex  # stop words hold any glide (play_point sets it for itself too)
    if rig.twin_mode:
        sense.step()
    else:  # every watch source has reported before the first move (else it reads silent = stop)
        t_end = time.time() + 10.0
        while time.time() < t_end and not all(np.isfinite(st) for st, _ in watch.latest.values()):
            time.sleep(0.05)
        missing = [k for k, (st, _) in watch.latest.items() if not np.isfinite(st)]
        lines["watch_ready"] = line(missing or "all sources", "every person-watch source delivering", not missing)
        if missing:
            sense.stop()
            return d, rig, None, None, None, lines, None
    return d, rig, rally, (watch, sense), src, lines, clear


def clearance_lines(clear: dict) -> dict:
    """The measured paddle (measured joints, every control tick): over the table >= 12 cm (the gate's rule;
    "never over the table" is a valid answer -- the zones hold just behind the end line), and its lowest
    corner's distance to the table's body >= 10 cm (always finite).
    Both need samples: a stage that never moved the arm doesn't pass them."""
    n, t, near = clear["n"], clear["table"], clear["near"]
    over = "never over the table" if not np.isfinite(t) else round(t, 3)
    return {"min_table_clear_m": line(f"{over} ({n} ticks sampled)", f">= {PASS['min_table_clear_m']} over the table, > 0 samples",
                                      n > 0 and (not np.isfinite(t) or t >= PASS["min_table_clear_m"])),
            "min_table_distance_m": line(round(near, 3) if np.isfinite(near) else "not sampled",
                                         f">= {PASS['min_table_distance_m']} (closest paddle corner to the table's body)",
                                         n > 0 and near >= PASS["min_table_distance_m"])}


def route_line(near: float, n: int = 1) -> dict:
    """The glide routes' closest paddle corner to the table's body (measured), against the runbook's 14 cm."""
    ok = n > 0 and bool(np.isfinite(near)) and near >= PASS["route_table_distance_m"]
    return line(round(near, 3) if np.isfinite(near) else "not sampled",
                f">= {PASS['route_table_distance_m']} on every glide route (closest paddle corner to the table's body)", ok)


def receipt_line(rig) -> dict:
    if hasattr(rig.arm, "receipt"):
        r = rig.arm.receipt()
        return line({k: r.get(k) for k in ("violations", "top_speed_rad_s", "speed_cap_rad_s", "ticks_near_watchdog",
                                            "health_after")}, "no violations, top speed <= cap, no watchdog-risk ticks, healthy",
                    r.get("ok", False))
    h = rig.arm.health()
    return line({"health_after": h, "top_speed": "twin"}, "healthy", h == [])


# --- 1: glide + stops -------------------------------------------------------------------------------
def cmd_glide(a) -> int:
    import roplay.rally.rally_play as rp
    from roplay.robot.interface import Interrupted

    d, rig, rally, ws, _, lines, clear = build_motion_rig(a, "glide", with_ball=False)
    if rally is None:
        return report(d, lines, {})
    watch, sense = ws
    if not rig.twin_mode:
        stdin().rally = rally  # a typed `stop` holds the arm
    log, stops = [], {}
    zones = list(rally.zones)

    q_tuck = rally._q_cmd()  # where the arm starts: the travel tuck (the way back ends there)

    def go(zone, label):
        if zone == "tuck":
            path, refusal = rally.route_home(q_tuck)
        else:
            q_t = rp.ready_pose(rally) if zone == "ready" else rally.zone_q(zone)
            path, refusal = rally.route(q_t, "middle" if zone == "ready" else zone)
        if refusal is not None:
            log.append((label, "refused", refusal.detail))
            print(f"  {label}: refused by the gate ({refusal.detail})")
            return "refused", None
        t0 = rig.now()
        try:
            rally.glide(path)
        except Interrupted as e:
            t = rig.now()
            log.append((label, "stopped", str(e), round(t - t0, 2)))
            print(f"  {label}: STOPPED ({e}) {t - t0:.2f} s in")
            return "stopped", t
        log.append((label, "done", round(rig.now() - t0, 2)))
        print(f"  {label}: done in {rig.now() - t0:.1f} s")
        return "done", None

    def first_near(after: float):
        ts = [t for t, dd in sense.nearest if t >= after and dd < rally.cfg.person_reach_m]
        return min(ts) if ts else None

    try:
        for z in ("ready", *zones, "ready"):
            if ask(f"GLIDE to {z} at {rally.vel} rad/s (watch the paddle's height over the table)", a.yes) == "q":
                raise KeyboardInterrupt
            go(z, f"glide {z}")
        if ask(f"STOP WORD: the arm glides to {zones[-1]}; type `stop` + Enter while it moves", a.yes) != "q":
            trig = {}
            if rig.twin_mode:
                rig.after(1.0, lambda: (rally.reflex.heard("stop"), trig.update(t=rig.now())))
            r, t_stop = go(zones[-1], "stop word")
            t_trig = trig.get("t") if rig.twin_mode else stdin().stop_t
            stops["stop word"] = (r, None if t_stop is None or t_trig is None else t_stop - t_trig)
            ask("back to ready", a.yes)
            go("ready", "back to ready")
        if ask(f"PERSON: the arm glides to {zones[0]}; step within 1 m of its right side or front while it moves, then back away",
               a.yes) != "q":
            t_start = rig.now()
            if rig.twin_mode:
                rig.after(0.8, lambda: setattr(rig.sensors, "person_xy", (-1.9, -0.9)))
            r, t_stop = go(zones[0], "person")
            t_trig = first_near(t_start)
            stops["person"] = (r, None if t_stop is None or t_trig is None else t_stop - t_trig)
            if rig.twin_mode:
                rig.sensors.person_xy = None
            else:
                ask("everyone back past 2 m", a.yes)
            if not wait_clear(rig, watch, sense, rally.cfg.person_reach_m):
                raise RuntimeError("the person watch didn't clear within 30 s")
            go("ready", "back to ready")
        # the gate refuses a paddle 5 cm under its table clearance: checked, nothing moves
        q0 = rally._q_cmd()
        g = rally.gate.pose(lowered(rally, rally.cfg.table_clearance_m - 0.05))
        moved = max(abs(q0[n] - v) for n, v in rally._q_cmd().items())
        stops["gate refusal"] = ("refused" if not g.ok and moved < 1e-6 else "allowed", 0.0)
        print(f"  gate, paddle 5 cm too low: {'refused' if not g.ok else 'ALLOWED'} ({g.detail})")
        if not rig.twin_mode:
            if ask("CONSOLE PAUSE: press PAUSE while the arm glides to middle, wait 3 s, RESUME", a.yes) != "q":
                n0 = len(rig.arm.stops) + len(getattr(rig.arm._servo, "stops", []) if rig.arm._servo else [])
                r, _ = go("middle", "pause / resume")
                rig.arm.end_servo()
                held = len(rig.arm.stops) - n0
                stops["console pause"] = ("held and resumed" if r == "done" and held >= 1 else f"{r}, {held} holds", None)
                go("ready", "back to ready")
        if ask(f"GLIDE back to the TUCK at {rally.vel} rad/s (the way in, reversed)", a.yes) != "q":
            tucked = go("tuck", "glide tuck")[0]
            stops["back to the tuck"] = (tucked, 0.0)
    except KeyboardInterrupt:
        print("  quit by the operator")
    except Exception as e:  # noqa: BLE001 -- MotionStopped (STOP), SafetyViolation: the arm holds where it is
        print(f"  ended: {type(e).__name__}: {e}")
        log.append(("ended", type(e).__name__, str(e)))
    finally:
        sense.stop()
    checks = [("stop word", "stopped"), ("person", "stopped"), ("gate refusal", "refused")]
    if not rig.twin_mode:
        checks.append(("console pause", "held and resumed"))
    for name, want in checks:
        r, lat = stops.get(name, ("not run", None))
        lat_ok = name in ("gate refusal", "console pause") or (lat is not None and lat <= PASS["stop_latency_s"])
        lines[f"stop: {name}"] = line(f"{r}" + (f", {lat:.2f} s" if lat is not None else ""),
                                      f"{want}" + ("" if name in ("gate refusal", "console pause") else f", <= {PASS['stop_latency_s']} s after the trigger"),
                                      r == want and lat_ok)
    lines.update(clearance_lines(clear))
    lines["route_clearance"] = route_line(clear["near"], clear["n"])  # stage 1b moves only along glide routes
    r = stops.get("back to the tuck", ("not run", None))[0]
    lines["back_to_tuck"] = line(r, "done (route_home: the way in reversed)", r == "done")
    lines["robot_receipt"] = receipt_line(rig)
    return report(d, lines, {"log": log, "min_net_clear_m": clear["net"], "sense_errors": sense.errors[:10]})


def wait_clear(rig, watch, sense, reach: float, timeout: float = 30.0) -> bool:
    """Until no person point is within reach (the arm doesn't move meanwhile)."""
    t_end = rig.now() + timeout
    while rig.now() < t_end:
        rig.wait(0.1)
        if rig.twin_mode:
            sense.step()
        now = max(s for s, _ in watch.latest.values()) if rig.twin_mode else rig.now()
        if all(float(np.linalg.norm(p.pos_table_m - watch.shoulder)) >= reach for p in watch.points(now)):
            return True
    return False


def lowered(rally, z_clear: float):
    """The ready pose with the blade's centre lowered to z_clear over the table (an IK pose)."""
    import roplay.rally.rally_play as rp

    q = rp.ready_pose(rally)
    p, R = rally.kin.fk(q)
    pt = rally.table.to_table(p)
    pt[0], pt[2] = max(pt[0], -1.2), z_clear
    return rally.kin.solve(rally.table.to_base(pt), R[:, 2], q)[1]


# --- 2: zone game -----------------------------------------------------------------------------------
def cmd_zone(a) -> int:
    d, rig, rally, ws, src, lines, clear = build_motion_rig(a, "zone", with_ball=True)
    if rally is None:
        return report(d, lines, {})
    watch, sense = ws
    if not rig.twin_mode:
        stdin().rally = rally  # a typed `stop` holds the arm
    src.start()
    rows, zones = [], list(rally.zones)
    try:
        for k in range(a.points):
            z = zones[k % len(zones)]
            if ask(f"POINT {k + 1}/{a.points}: the robot calls {z.upper()}; once the paddle holds, hit the ball at it", a.yes) == "q":
                break
            r = rally.play_point(z)
            if rig.twin_mode:
                hit = any(g in ("blade", "handle") for _, g in rig.tw.truth.touches) if rig.tw.truths else None
            else:
                hit = {"y": True, "n": False}.get(stdin().input("    did the ball touch the paddle? [y / n / x = no fair shot]: ").strip().lower())
            rows.append({"zone": z, "outcome": r.outcome, "abort": r.abort_reason, "notes": r.notes, "hit": hit})
            print(f"  -> {r.outcome} {r.abort_reason if r.outcome == 'aborted' else ''} {r.notes}")
            if r.outcome == "aborted" and r.abort_reason not in SAFE_ABORTS:
                print("  called off by a safety check: the stage ends here")
                break
    except KeyboardInterrupt:
        print("  quit by the operator")
    except Exception as e:  # noqa: BLE001
        print(f"  ended: {type(e).__name__}: {e}")
        rows.append({"ended": f"{type(e).__name__}: {e}"})
    finally:
        sense.stop()
        src.stop()
    judged = [r for r in rows if r.get("hit") is not None and r.get("outcome") in ("blocked", "passed")]
    agree = sum((r["outcome"] == "blocked") == r["hit"] for r in judged)
    need = max(1, min(10, a.points // 2))
    lines["zone_calls_agree"] = line(f"{agree}/{len(judged)}", f">= {PASS['zone_calls_agree']:.0%} of >= {need} judged points",
                                     len(judged) >= need and agree >= PASS["zone_calls_agree"] * len(judged))
    faults = [r for r in rows if "ended" in r or (r.get("outcome") == "aborted" and r.get("abort") not in SAFE_ABORTS)]
    lines["no_faults"] = line(len(faults), "0", not faults)
    lines.update(clearance_lines(clear))
    lines["robot_receipt"] = receipt_line(rig)
    T = tracker_of(rally.tracker)
    return report(d, lines, {"points": rows, "blocked": sum(r.get("outcome") == "blocked" for r in rows),
                             "tracker_ms_p90": float(np.percentile(T.proc_ms, 90)) if getattr(T, "proc_ms", None) else None,
                             "sense_errors": sense.errors[:10]})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "sensors", "setup", "paddle", "glide", "zone"):
        p = sub.add_parser(name)
        if name in ("glide", "zone"):
            p.add_argument("--session", default=None, help="the setup's session file (or 'latest') in place of this stage's own table fit (that fit then checks it held)")
        if name == "setup":
            p.add_argument("--twin-standoff", type=float, default=0.95, help="--twin: where the twin robot was wheeled (m behind the end line)")
            p.add_argument("--twin-y", type=float, default=0.05, help="--twin: m left of the centre line")
            p.add_argument("--twin-yaw-deg", type=float, default=-8.0, help="--twin: turned (deg, + = left)")
        p.add_argument("--twin", action="store_true", help="rehearse on the twin (Mac): no robot, no GDK")
        p.add_argument("--yes", action="store_true", help="don't wait for Enter between steps")
        if name == "sensors":
            p.add_argument("--secs-clear", type=float, default=60.0)
            p.add_argument("--secs-walk", type=float, default=20.0)
        if name == "zone":
            p.add_argument("--points", type=int, default=20)
    p = sub.add_parser("analyse")
    p.add_argument("run")
    p.add_argument("--calib", default=None, help="stereo_calib.json (default: the newest *_check run next to RUN)")
    a = ap.parse_args(argv)
    if getattr(a, "twin", False):
        a.yes = True
    return {"check": cmd_check, "sensors": cmd_sensors, "setup": cmd_setup, "analyse": cmd_analyse, "paddle": cmd_paddle, "glide": cmd_glide,
            "zone": cmd_zone}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
