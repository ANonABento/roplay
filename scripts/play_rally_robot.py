"""Ping pong on the robot, stages 0-2 (docs/research/ping_pong_robot_day.md). Runs ON the Thor in the
voice env; every subcommand also rehearses on the Mac against the twin (--twin: rendered stereo, head
depth and LiDAR, SimRobot, no motion gate), which is how it was tested.

    source roplay/runtime/g2/voice/env.sh                       # on the Thor: GDK + our venv
    python scripts/play_rally_robot.py check                    # 0a: every source delivers; stereo calibration saved. No motion.
    python scripts/play_rally_robot.py sensors                  # 0b: guided recording + live pass lines. No motion.
    python scripts/play_rally_robot.py analyse RUN_DIR          # 0c (Mac or Thor): replay; noise numbers for the twin
    python scripts/play_rally_robot.py setup                    # 12-13: calibrate to the table (head looks; says where to roll it)
    python scripts/play_rally_robot.py paddle                   # 1a: paddle on: model vs tape, < 1 cm. No motion.
    python scripts/play_rally_robot.py take                     # 12-15: hold the paddle out; it grips + checks itself
    python scripts/play_rally_robot.py take --release           # ... and hands it back (opens on confirm)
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
# 12-16: on the robot the ball tracker and the person watch run in their own processes (roplay.rally.sense_procs: no
# GIL shared with the control loop or each other; small results over a pipe). ROPLAY_SENSE_PROCS=0: the 12-15 threads
SENSE_PROCS = os.environ.get("ROPLAY_SENSE_PROCS", "1") != "0"
# what the sensor processes open, as ("module:function", kwargs) (12-22, pp-robotpath2): the robot's GDK readers. A
# spawned child imports these by name, so a test points them at stand-ins (tests/test_rally_morning_fake_thor.py)
WATCH_SENSORS = ("roplay.rally.sense_procs:gdk_sensors", {})
STEREO_SOURCE = ("roplay.rally.sense_procs:gdk_stereo", {})
STEREO_TRACKER = None  # None: StereoTracker; else ("module:function", kwargs) built as it is (tests)
# 12-18 (pp9-bounce): learn the table bounce's restitution and the residual ball height from the session's own bounces
# (roplay.rally.bounce_learn); ROPLAY_BOUNCE_LEARN=0: off
BOUNCE_LEARN = os.environ.get("ROPLAY_BOUNCE_LEARN", "1") != "0"
# a person-watch source older than its keep_s = a stop. None: each source's own, from its measured timing
# (roplay.rally.watch_timing: latency + period + processing; 12-15 real: head depth 0.16 s, LiDAR 0.35 s), and every
# point pays for its age in distance (v_h x age). Was a flat 0.5 s (0.2 s planned for the rally: the LiDAR can't meet
# it at all -- its newest scan is 0.10-0.23 s old before any processing)
WATCH_KEEP_S = None

# pass lines; docs/research/ping_pong_robot_day.md quotes these
STEREO_GAP_PX = 2.0  # 12-17 (pp8): the still scene's left / right ray gap (median) the ball's ray-gap gate (2 px + blob) needs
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

        from roplay.rally.safe_end import StopPipe, default_pipe

        self.q: "queue.Queue[str]" = queue.Queue()
        self.rally = None
        self.stop_t = None
        self.on_stop = None  # pp-robotpath (12-22): called on a stop word too (an unattended --yes run: the stage ends)
        threading.Thread(target=self._run, daemon=True).start()
        # pp-robotpath: `echo stop > PIPE` is the stop word when stdin is /dev/null (nohup, a service); other lines are
        # ignored there (prompts are the terminal's)
        self.pipe = StopPipe(default_pipe(DATA), lambda ln: self._line(ln, prompts=False))
        if self.pipe.ok:
            print(f"    (stop pipe: echo stop > {self.pipe.path})", flush=True)

    def _line(self, ln: str, prompts: bool = True) -> None:
        from roplay.rally.routine import heard_stop

        ln = ln.strip()
        if self.rally is not None and self.rally.reflex.heard(ln):
            self.stop_t = self.rally.robot.now()
            print("    (stop word sent: the arm holds)", flush=True)
            if self.on_stop is not None:
                self.on_stop(f"stop word: {ln}")
            return
        if self.on_stop is not None and heard_stop(ln):
            self.on_stop(f"stop word: {ln}")
            return
        if prompts:
            self.q.put(ln)

    def _run(self):
        for ln in sys.stdin:
            self._line(ln)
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

    def __init__(self, twin: bool, arm: bool, seed: int = 2, contact: str = "soft", twin_cap: "float | None" = None,
                 torso: bool = False, twin_posture: "dict | None" = None, twin_stand: str = "rally_stand",
                 twin_place: "tuple | None" = None):
        """contact (twin only): the ball scene's contact model ("published": the R1 kit's dry-runs, whose
        fits must recover the published table / rubber). twin_cap (twin only, 12-14): a faster simulated arm at this
        cap with the H2 base's real-lag arm response (the returns / rally stages' dry runs); None: the robot's 0.3.
        twin_place (twin only, 12-17 pp9): (standoff m, y m, yaw rad) where the twin robot was wheeled, over the
        venue stand -- the morning rehearsal puts every stage where `setup --twin-standoff/--twin-y` did."""
        self.twin_mode, self.arm = twin, None
        self.timers: list = []  # twin: (time, fn) run from the control tick
        if twin:
            from roplay.rally.robot_rig import TwinSensors
            from roplay.rally.twin import RallyTwin

            fast = twin_cap is not None and twin_cap > 0.3 + 1e-9
            place = {} if twin_place is None else {"standoff": float(twin_place[0]), "y_off": float(twin_place[1]),
                                                   "table_yaw": float(twin_place[2])}
            self.tw = RallyTwin(seed=seed, stand_name=twin_stand, contact=contact,
                                vel_override=twin_cap if fast else None, posture=twin_posture, **place)
            if fast:
                from roplay.rally.arm_dyn import apply_arm_response

                apply_arm_response(self.tw.robot, "fast")  # H2: the 12-08 lag fit (rally_scorecard_base.sh)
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
            # refuses if the robot isn't healthy; torso mode only for the stance (every other stage: as before)
            self.arm = RealG2(self.gdk_robot, generate(0), **({"torso": True} if torso else {}))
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

    def stereo(self, table, calib, record_dir=None, ball_dz: float = 0.0):
        """(tracker, source): source.start() / stop() / pairs / unpaired / clock.domain; tracker.poll.
        ball_dz (12-18, pp9-bounce): the session's ball height correction (ballcheck: stereo minus truth, m); the
        tracker's table frame is moved by it, so its sightings and the table are one frame."""
        from roplay.rally.ball_check import shifted
        from roplay.rally.robot_rig import head_pose_table as _hpt
        from roplay.rally.stereo import StereoRig, StereoTracker

        head_pose_table = lambda j, tb: shifted(_hpt(j, tb), ball_dz)  # noqa: E731
        joints = self.sensors.joints()
        if self.twin_mode:
            from roplay.rally.stereo_sim import RenderedStereo

            eyes = RenderedStereo(self.tw, seed=1, record_dir=str(record_dir) if record_dir else None)
            eyes.tracker.set_head(head_pose_table(joints, table))  # the calibrated table, as on the robot
            self.tw.tracker = eyes
            return eyes, _TwinStereoSource(eyes)
        if SENSE_PROCS:  # its own process, opening its own GDK camera (roplay.rally.sense_procs)
            from roplay.rally.sense_procs import TrackerProc

            spec = {"calib": calib, "T_head": head_pose_table(joints, table).tolist(), "source": STEREO_SOURCE[0],
                    "source_kw": {**STEREO_SOURCE[1], "record_dir": str(record_dir) if record_dir else None}}
            if STEREO_TRACKER is not None:
                spec.update(tracker=STEREO_TRACKER[0], tracker_kw=dict(STEREO_TRACKER[1]))
            tp = TrackerProc(spec, now=lambda: self.now())  # StereoTracker's defaults: both JPEGs decode at once (pp6)
            return tp, tp  # the tracker (poll, seen, proc_ms) and the source (start, stop, pairs, unpaired, errors)
        rig = StereoRig.from_calib(calib)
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


def ball_history(t):
    """PersonWatch.ball_source for a tracker: its (stamp, observation or None) history (StereoTracker / TrackerProc)."""
    T = tracker_of(t)
    return lambda: getattr(T, "seen", [])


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


def paddle_at(kin, table):
    """joints -> (blade centre, blade rotation) in the table frame, or (None, None) without the arm's joints."""
    from roplay.rally.robot_rig import paddle_at as at

    return at(kin, table)


def blade_from(kin, table, joints_fn):
    from roplay.rally.robot_rig import blade_from as bf

    return bf(kin, table, joints_fn)


CAPTURE_MSG = ("empty-scene capture ({secs:.0f} s): everyone at least 2 m from the robot, nothing moving near it, "
               "the arm still")


def person_watch(rig: Rig, gate, table, kin, joints_fn, lines: "dict | None" = None, capture_s: "float | None" = None):
    """The person watch and its thread, after the empty-scene step (roplay.rally.scene_mask): a short capture with
    nobody near learns the still clutter near the arm (the table's end frame, a cable) so it isn't read as a person.
    lines: gets the `scene_mask` pass line. Refused -> no mask (the clutter then reads as a person: no motion)."""
    from roplay.rally.robot_rig import CAPTURE_S

    sources = ("head_depth", "lidar_front", "lidar_rear")
    secs = (0.0 if rig.twin_mode else CAPTURE_S) if capture_s is None else capture_s  # the twin: the minimum frames
    print("  " + CAPTURE_MSG.format(secs=max(secs, 1.0)), flush=True)
    t0 = time.perf_counter()
    if not rig.twin_mode and SENSE_PROCS:
        # 12-16: its own process with its own GDK senses and paddle kinematics (the same measured joints the threads
        # read on the robot); fails closed if it dies or goes silent (roplay.rally.sense_procs.WatchProc). The child
        # learns the empty-scene mask from its own frames before it reports ready (spec capture_s)
        from roplay.rally.sense_procs import WatchProc

        wp = WatchProc({"sensors": WATCH_SENSORS[0], "sensors_kw": dict(WATCH_SENSORS[1]),
                        "table": (table.R.tolist(), table.t.tolist()),
                        "keep_s": WATCH_KEEP_S, "sources": list(sources), "capture_s": secs},
                       gate.shoulder_table, now=lambda: rig.now())
        wp.start()
        watch = sense = wp  # PersonWatch's interface and SenseLoop's
        ok, why = wp.scene_mask if wp.scene_mask is not None else (False, "the watch process sent no capture verdict")
    else:
        from roplay.rally.head_depth import PersonWatch, _robot
        from roplay.rally.robot_rig import SenseLoop, capture_scene_mask

        _robot().self_filter  # built once (~10 s): before the thread, or the watch reads silent meanwhile (= stop)
        watch = PersonWatch(gate.shoulder_table, table, keep_s=WATCH_KEEP_S, sources=sources)
        ok, why = capture_scene_mask(rig.sensors, watch, paddle_at(kin, table), rig.now, rig.wait, secs=secs)
        sense = SenseLoop(rig.sensors, watch, blade_from(kin, table, joints_fn), paddle_at=paddle_at(kin, table))
    print(f"  scene mask: {'OK' if ok else 'REFUSED'}: {why} ({time.perf_counter() - t0:.1f} s)", flush=True)
    if lines is not None:
        lines["scene_mask"] = line(why, "the still scene learned with nobody near (refused if something moves, or if it "
                                        "would hide > 2 % of the stop sphere)", ok)
    if not rig.twin_mode and sense is not watch:
        sense.start()
    return watch, sense


def watch_age_lines(watch, sense, cap_rad_s: float) -> dict:
    """watch_age: each source's frame age when processed (p99) vs its keep_s (watch_timing rule 1); the joint record's
    worst spacing and what it means for the self-filter at this stage's cap (rule 3)."""
    from roplay.rally.watch_timing import misregistration_m
    from roplay.perception.eyes.self_filter import PAD

    out = {}
    if not sense.age:
        return out
    p99 = {k: round(float(np.percentile(v, 99)), 3) for k, v in sense.age.items() if v}
    ok = all(p99[k] <= watch.keep[k] for k in p99)
    out["watch_age"] = line({"p99_s": p99, "keep_s": {k: round(v, 3) for k, v in watch.keep.items()}},
                            "every source's p99 age <= its keep_s", ok)
    gap = sense.record.gap_s()
    if np.isfinite(gap):
        mis = {k: round(misregistration_m(k, cap_rad_s, gap), 3) for k in p99}
        out["self_filter_registration"] = line({"joint_gap_s": round(gap, 3), "arm_off_model_m": mis},
                                               f"<= the self-filter pad {PAD} m at {cap_rad_s:g} rad/s (else the arm "
                                               f"reads as a person: false stops)", max(mis.values()) <= PAD)
    return out


TABLE_LOOKS_FIT_MIN = 2 / 3  # of the looks must fit on their own (12-15 empty room: 47/60 single looks fit -- a look
# that misses the side edge in the depth noise is dropped from the fusion, not a failure)


def table_lines(fit, fits) -> dict:
    """table_found; table_repeat (12-16): the fused fit of the odd looks vs that of the even ones -- the
    repeatability of what is used (a fusion of half the looks: pessimistic), not of single looks (~1 deg alone)."""
    from roplay.rally.config import load_rally
    from roplay.rally.head_depth import fuse_fits
    from roplay.rally.table_cal import check_drift

    if fit is None:
        return {"table_found": line(False, "a table fit from the head depth", False)}
    ok = [f for f in fits if f is not None]
    a, b = fuse_fits(fits[0::2]), fuse_fits(fits[1::2])
    r = check_drift(a.corners, b.corners, load_rally()) if a is not None and b is not None else None
    share = len(ok) / max(1, len(fits))
    val = (f"{len(ok)}/{len(fits)} looks fit; odd vs even looks {r.shift_m * 100:.1f} cm / "
           f"{max(r.tilt_deg, r.yaw_deg):.2f} deg" if r else f"{len(ok)}/{len(fits)} looks fit; no halves to compare")
    good = r is not None and share >= TABLE_LOOKS_FIT_MIN and r.shift_m <= PASS["table_drift_m"] and \
        max(r.tilt_deg, r.yaw_deg) <= PASS["table_drift_deg"]
    return {"table_found": line(f"sides seen {fit.sides_seen}, end line rms {fit.edge_rms_m * 1e3:.1f} mm", "a fit", True),
            "table_repeat": line(val, f">= {TABLE_LOOKS_FIT_MIN:.0%} of looks fit, halves <= {PASS['table_drift_m'] * 100:.0f}"
                                      f" cm / {PASS['table_drift_deg']} deg", good)}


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
    reg = None
    if not rig.twin_mode:  # 12-17 (pp8): the left / right registration measured on the still scene, mounts refined
        from roplay.rally import stereo_refine as sr

        try:
            g = rig.g
            cam = g.Camera([g.CameraType.kHeadStereoLeft, g.CameraType.kHeadStereoRight])
            ul, ur = sr.matches(sr.grab_pairs(cam, g))
            calib, reg = sr.refine_right_mount(calib, ul, ur)
            # the metric scale (12-17: the TF's baseline made every depth read 0.6x): the robot's stored, measured
            # baseline goes into the calib; this check only verifies it against the head depth camera
            stored = sr.stored_baseline()
            sc = {"stored": stored, "verified": False}
            if stored is not None:  # 12-18 (pp9-bounce): the baseline and, if stored, the right camera's yaw
                calib = sr.apply_stored(calib, stored)
            from roplay.rally.head_depth import _robot, head_depth_points
            from roplay.rally.stereo import StereoRig as _SR

            hd = rig.sensors.head_depth()
            if hd is not None:
                joints = rig.sensors.joints()
                T_left = _robot().geo.link_pose("head_link3", joints) @ _SR.from_robot(calib["intrinsics"], calib["extrinsics"]).left.T_head
                z = sr.metric_depths(calib, ul, T_left, head_depth_points(hd[1], joints))
                _, fit = sr.fit_baseline(calib, ul, ur, z)
                sc["measured"] = {k: fit.get(k) for k in ("points", "held_baseline_cm", "free_fit", "depth_spread", "why")}
                if stored is not None and stored.get("yaw_rad") is not None:
                    # the disparity offset the stored baseline + yaw leave against the head depth's depths
                    res = sr.yaw_residual(calib, ul, ur, z)
                    sc["measured"]["yaw_residual_mrad"] = None if res is None else round(res * 1e3, 2)
                    sc["verified"] = res is not None and abs(res) <= stored["verify_tol_yaw_rad"]
                elif stored is not None and fit.get("held_baseline_cm") is not None:
                    sc["verified"] = abs(fit["held_baseline_cm"] / 100 - stored["baseline_m"]) <= stored["verify_tol_m"]
            reg["scale"] = sc
        except Exception as e:  # noqa: BLE001 -- the TF mounts stay; the line fails and says why
            reg = {"before": {"gap_px_p50": None}, "why": f"{type(e).__name__}: {e}"}
    (d / "stereo_calib.json").write_text(json.dumps(calib, indent=1))
    k = calib["intrinsics"]["left"]
    lines = {"stereo_lens": line(f"fx {k['intrinsic'][0]:.0f}, {k['size']}, {len(k['distortion'])} distortion terms",
                                 "read from the GDK", k["intrinsic"][0] > 0)}
    if reg is not None:
        after = reg.get("after", reg["before"])
        lines["stereo_registration"] = line(
            {"before": reg["before"], "after": reg.get("after"), "right_rot_mrad": reg.get("right_rot_mrad"),
             "why": reg.get("why")}, f"still scene's left / right rays within {STEREO_GAP_PX} px (median)",
            after["gap_px_p50"] is not None and after["gap_px_p50"] <= STEREO_GAP_PX)
        sc = reg.get("scale") or {"stored": None, "verified": False}
        if sc.get("stored") is None:
            sc["why"] = "NO STORED BASELINE for this robot (ROPLAY_ROBOT): the TF's value is in use and depths read short"
        elif "measured" not in sc:
            sc["why"] = "stored baseline in use, NOT VERIFIED (no head depth frame)"
        elif not sc["verified"]:
            sc["why"] = ("THE MEASURED SCALE DISAGREES WITH THE STORED BASELINE / YAW: lens / mount changed? re-measure "
                         "before play")
        lines["stereo_scale"] = line(sc, "the robot's stored baseline + yaw (configs/robots/..._stereo_baseline.yaml) in use "
                                         "and the disparity offset left against the head depth camera within "
                                         "verify_tol_yaw_mrad (no yaw stored: the held baseline within verify_tol_m)", bool(sc.get("verified")))
    b = StereoRig.from_robot(calib["intrinsics"], calib.get("extrinsics_tf", calib["extrinsics"])).baseline
    lines["stereo_baseline"] = line(f"{b * 100:.1f} cm (TF)", "5.5-6.5 cm", 0.055 < b < 0.065)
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
    rig = Rig(a.twin, arm=False, twin_posture=twin_body(a))
    if a.twin:
        place_twin(rig, a)
    else:
        ask("SETUP: the head turns left, centre, right and to its play pose (no arm motion). Console page open?", a.yes)
    prof = load_profile("agibot_g2_omnipicker")
    if a.twin:
        from roplay.rally.stereo_sim import sim_rig

        stereo = sim_rig()
    else:
        from roplay.rally.stereo import StereoRig

        c = latest_calib(rig)
        stereo = StereoRig.from_calib(c)
    j0 = rig.sensors.joints()
    head_to = head_mover(rig)

    def reach(table, posture):
        cfg, kin, gate = geometry({**rig.sensors.joints(), **posture}, table)
        return ts.reach_check(kin, gate, table, {n: j0[n] for n in kin.joints})

    def wait(dt):
        rig.wait(dt)

    # 12-17 (pp8): the view, spot and reach are judged in the body the robot plays in.
    # 12-17 (pp9): that is the stance on the robot too (None): `stance` commands the session's torso posture (and, for a
    # session judged in the stance, its head: stance_target) before shadow / returns / rally, as the twin's stages do.
    # pp8 judged the robot's in its measured (setup) body ({}): there the arm reached 1 zone where the stance reaches 3
    play_body = None
    nudged = None
    if getattr(a, "nudge", False):  # pp6 (12-16, opt-in): drive the last cm into the spot first (roplay.rally.table_nudge)
        nudged = setup_nudge(a, rig, lambda: ts.run_setup(
            rig.sensors, head_to, prof, float(_robot().base_z), stereo,
            lambda q, table: head_pose_table({**rig.sensors.joints(), **q}, table), float(j0[HEAD_NAMES[2]]),
            reach=None, contact_x=READY_X, wait=wait, play_body=play_body))
        speak(nudged.say)
    res = ts.run_setup(rig.sensors, head_to, prof, float(_robot().base_z), stereo,
                       lambda q, table: head_pose_table({**rig.sensors.joints(), **q}, table),
                       float(j0[HEAD_NAMES[2]]), reach=reach, contact_x=READY_X, wait=wait, play_body=play_body)
    speak(res.say)
    lines = {"table_found": line(res.fit_detail, "a table fit from the head depth looks", res.table is not None)}
    if res.table is not None:
        head_to({HEAD_NAMES[0]: res.head[HEAD_NAMES[0]], HEAD_NAMES[2]: res.head[HEAD_NAMES[2]]})
        # 12-17 (pp9): the reference the later stages check the table against -- the same fit they make (calibrate_table)
        # from the head pose they find it at (setup leaves it here). The 3-look table and a play-pose fit disagree by
        # ~2 cm / ~1 deg on a robot that didn't move (the head depth's angle differs by head pose), which failed every
        # stance's drift check; like with like, a stationary robot repeats ~1 cm
        from roplay.rally.robot_rig import calibrate_table

        ref, ref_fits = calibrate_table(rig.sensors, wait=rig.wait)
        held_ref = fit_json(ref, ref_fits, rig.sensors.joints()) if ref is not None else None
        ts.write_session(d / "session_cal.json", res, extra={"twin": bool(a.twin), "held_ref": held_ref})
        if ref is not None:
            from roplay.rally.config import load_rally
            from roplay.rally.table_cal import check_held

            hb = check_held(res.corners_base, ref.corners, load_rally())
            lines["held_ref"] = line(f"play-pose fit vs the 3-look table: near end {hb.end_m * 100:.1f} cm, top "
                                     f"{hb.height_m * 100:.1f} cm, side {hb.side_m * 100:.1f} cm, centre {hb.centre_m * 100:.1f}"
                                     f" cm, {max(hb.tilt_deg, hb.yaw_deg):.2f} deg; sides seen {ref.sides_seen}",
                                     "a fit at the play head pose (the later stages' drift reference)", True)
        else:
            lines["held_ref"] = line("no fit at the play head pose: the later stages compare with the 3-look table",
                                     "a fit at the play head pose (the later stages' drift reference)", False)
        lines["placement"] = line(f"pose {({k: round(v, 3) for k, v in res.pose.items()})}, move {({k: round(v, 3) for k, v in res.move.items()})}",
                                  f"within {ts.PLACE_TOL_M * 100:.0f} cm / {ts.PLACE_TOL_DEG:.0f} deg of the spot", res.placement_ok)
        lines["table_height"] = line(f"{res.table_h:.3f} m (crouch {res.crouch_dz * 100:+.1f} cm), net {res.net_h}",
                                     "0.73-0.79 m", 0.72 <= res.table_h <= 0.80)
        lines["reach"] = line(res.reach, "3 zones along the end line", bool(res.reach.get("ok")))
        sp = res.spot or {}
        lines["spot"] = line({k: sp.get(k) for k in ("standoff", "y", "cost_m", "sees_all_play", "note")},
                             "the spot sees every play point (view as a constraint) within 5 cm of the scorecard's",
                             bool(sp.get("sees_all_play")) and sp.get("cost_m", 1.0) <= 0.05)
        blind = [k for k, m in res.view.items() if m < 0 and k.startswith(ts.PLAY_POINTS)]
        lines["view"] = line(f"head {({k: round(v, 3) for k, v in res.head.items()})}; can't see {blind or 'nothing'}; "
                             f"body {res.view_body}, camera axis {res.view_axis[0]} deg down, {res.view_axis[1]} deg left, "
                             f"flight corridor in view {res.view_corridor}",
                             "the person's hit, the net and the contact window in both images", not blind)
    lines["time"] = line(res.timing, f"<= {SETUP_MAX_S:.0f} s", res.timing.get("total_s", 1e9) <= SETUP_MAX_S)
    extra = {"say": res.say, "posture": res.posture, "session": str(d / "session_cal.json")}
    if nudged is not None:
        lines["nudge"] = line(f"{nudged.say} ({sum('nudge' in r for r in nudged.rounds)} nudges, {len(nudged.rounds)} averaged measurements)", "a good spot by itself", nudged.ok)
        extra["nudge"] = nudged.rounds
    return report(d, lines, extra)


def setup_nudge(a, rig: "Rig", measure):
    """setup --nudge: measure, nudge, re-measure (roplay.rally.table_nudge.settle: the arm's FK + paddle box vs the
    table before each move, plain velocity mode at a tiny speed, our LiDAR watch, the gate and the dead-man). The twin:
    the fake vendor's base in a room with the table, the rally twin's table following what it drove."""
    from roplay.rally import table_nudge as tn

    def kin_fn(table):
        j = rig.sensors.joints()
        cfg, kin, _ = geometry(j, table)
        return kin, cfg, {n: j[n] for n in kin.joints}

    if rig.twin_mode:
        tb = tn.TwinTableBase(rig.tw.table, twist_gain=a.twin_twist_gain)
        driver, done = tb.driver, tb.close
    else:
        ask(f"NUDGE: the base drives itself up to {tn.NUDGE_MAX_CM} cm / {tn.NUDGE_MAX_DEG:.0f} deg near the table "
            "(plain mode, our LiDAR watch, the gate). E-stop in hand, console page open, START pressed?", a.yes)
        driver = tn.robot_driver(rig.g, rig.gdk_robot)
        tb, done = None, driver.close
    go = tn.make_nudge(driver, kin_fn)

    def nudge(move, table):
        out = go(move, table)
        if tb is not None:  # the twin: the table where the base really drove to (head depth renders it there)
            rig.tw.table = tb.table_now()
            rig.sensors.r = type(rig.sensors.r)(rig.tw.table, rig.sensors.joints())
        return out
    try:
        return tn.settle(measure, nudge, rounds=a.nudge_rounds, say=speak)
    finally:
        done()


def table_corners_base(table) -> np.ndarray:
    """The table top's corners in the base frame (near-right, near-left, far-left, far-right: TableFit.corners' order)."""
    from roplay.rally.ballistics import TABLE_X as hx, TABLE_Y as hy

    return np.array([table.to_base(c) for c in ([-hx, -hy, 0], [-hx, hy, 0], [hx, hy, 0], [hx, -hy, 0])])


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


IN_STANCE_RAD = 0.05  # the torso joints this near the stance's = in the stance (`stance` reaches it within 0.01)


def in_stance(joints: dict, session=None) -> bool:
    """The robot stands in the stance (the torso joints `stance` commands, within IN_STANCE_RAD): its head can't see the
    table's near edge there, so no stage may fit the table in it (12-17 pp9)."""
    from roplay.embodiment.profile import load_profile

    target = stance_target(load_profile("agibot_g2_omnipicker"), session)
    torso = [n for n in target if "_body_" in n and n in joints]
    return bool(torso) and all(abs(joints[n] - target[n]) <= IN_STANCE_RAD for n in torso)


def twin_place(a) -> "tuple | None":
    """--twin-standoff / --twin-y / --twin-yaw-deg (12-17 pp9: the morning rehearsal) as Rig's twin_place, or None
    (the stage's venue stand, as before)."""
    if not getattr(a, "twin", False) or getattr(a, "twin_standoff", None) is None:
        return None
    return (float(a.twin_standoff), float(a.twin_y), float(np.radians(a.twin_yaw_deg)))


# 12-17 (pp9): the real robot 1's body as it stands before `stance` (every 12-16 / 12-17 recording: data/robot/pp_1215/
# */meta.json, joints.json) -- crouched, far from the twin's default upright torso (-0.035, 0.055, 0). The rehearsal
# starts setup / stance in it (--twin-body real): the setup's looks, the reach in the measured body and the stance's
# move are judged from where the robot really is
REAL_BODY_1217 = {"idx01_body_joint1": -0.69, "idx02_body_joint2": 1.56, "idx03_body_joint3": -0.86}


def twin_body(a) -> "dict | None":
    """--twin-body: None (the twin's default posture) or the real robot's pre-stance body."""
    return dict(REAL_BODY_1217) if getattr(a, "twin", False) and getattr(a, "twin_body", "twin") == "real" else None


def twin_rehearsal(a) -> bool:
    """The twin placed like the robot (--twin-standoff given): it then reads the setup's session as the robot does and
    starts each motion stage in the session's stance (as after `stance`), instead of its own pre-stance fit."""
    return twin_place(a) is not None


def place_twin(rig: "Rig", a) -> None:
    """--twin: the twin robot where it was wheeled (--twin-standoff / -y / -yaw-deg), the table moved by
    --twin-table-move (m along its length, + = away; stance only: a table bumped after the setup), and the head depth
    rendered --twin-head-bias-deg off the --twin-head-bias-joint read (a head error the model doesn't know)."""
    from roplay.rally.geometry import TableFrame

    move = float(getattr(a, "twin_table_move", 0.0) or 0.0)
    rig.tw.table = TableFrame.behind_end(standoff=a.twin_standoff + move, y=a.twin_y, base_z=rig.tw.table.t[2],
                                         yaw=np.radians(a.twin_yaw_deg))
    rig.sensors.r = type(rig.sensors.r)(rig.tw.table, rig.sensors.joints())  # the moved robot's scene
    bias = float(getattr(a, "twin_head_bias_deg", 0.0) or 0.0)
    if bias:
        j = {"yaw": HEAD_NAMES[0], "roll": HEAD_NAMES[1], "pitch": HEAD_NAMES[2]}[getattr(a, "twin_head_bias_joint", "roll")]
        rig.sensors.head_bias = {j: np.radians(bias)}


def fit_json(fit, fits, joints) -> dict:
    """A table calibration for the run dir / session (12-17, pp9): the fused fit, every look's own fit, the joints."""
    from roplay.rally.table_setup import fit_record

    return {**(fit_record(fit) or {"corners_base": None}), "looks": [fit_record(f) for f in fits],
            "head": {n: round(float(joints[n]), 4) for n in HEAD_NAMES if n in joints},
            "joints": {k: round(float(v), 5) for k, v in joints.items()}}


HELD_HEAD_TOL_RAD = 0.02  # head and torso within this of the setup's reference fit's pose: like with like


def held_reference(sess: dict, joints: dict) -> "tuple[np.ndarray | None, str]":
    """(corners, what they are) to check this stage's fit against: the setup's own fit at the play head pose
    (session held_ref, 12-17 pp9) when the head and the torso are where it was made, else the session's 3-look table."""
    ref = sess.get("held_ref")
    if ref and ref.get("corners_base"):
        rj = ref.get("joints", {})
        pose = {**{k: v for k, v in rj.items() if "_body_" in k}, **ref.get("head", {})}
        if all(abs(joints.get(n, 1e9) - v) <= HELD_HEAD_TOL_RAD for n, v in pose.items()):
            return np.array(ref["corners_base"], float), "the setup's fit at this head pose"
        return None, "the setup's 3-look table (head or torso not where the setup's play-pose fit was made)"
    return None, "the setup's 3-look table" + ("" if ref else " (an older session: no play-pose fit; re-run setup)")


def held_line(sp: Path, fit, joints: dict) -> "tuple[dict, object]":
    """session_held (12-17, pp9): has the table moved where it matters since the setup? This stage's fit against
    held_reference with table_cal.check_held (the near end line and the top's height at the near corners, the slide
    along the end line, the tilt and the turn: the drift limits). The corner mean (the old rule) is printed beside it."""
    from roplay.rally.config import load_rally
    from roplay.rally.table_cal import check_drift, check_held
    from roplay.rally.table_setup import load_session, session_table

    cfg = load_rally()
    ref, what = held_reference(load_session(sp) or {}, joints)
    if ref is None:
        ref = table_corners_base(session_table(sp))
    dr = check_held(ref, fit.corners, cfg)
    old = check_drift(ref, fit.corners, cfg)
    val = (f"{sp.name} vs {what}: near end {dr.end_m * 100:.1f} cm, top {dr.height_m * 100:.1f} cm, tilt "
           f"{dr.tilt_deg:.2f} deg, turn {dr.yaw_deg:.2f} deg, side {dr.side_m * 100:.1f} cm (corner mean "
           f"{old.shift_m * 100:.1f} cm: not limited)")
    return line(val, f"the table where the setup found it: near end and top <= {cfg.drift_check_pos_m * 100:.0f} cm, "
                     f"side <= {cfg.drift_check_side_m * 100:.0f} cm, <= {cfg.drift_check_angle_deg:.0f} deg", dr.ok), dr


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
    watch, sense = person_watch(rig, gate, fit.table, kin, rig.sensors.joints, lines=lines)
    tracker, src = rig.stereo(fit.table, calib, record_dir=d / "stereo")
    watch.ball_source = ball_history(tracker)  # a clump that is all tracked ball is the ball (head_depth.ball_explains)
    src.start()
    rec = None
    if getattr(a, "record_watch", False) and not rig.twin_mode:
        import threading

        from roplay.rally.watch_replay import record_watch

        rec_stop = threading.Event()
        meta = {"table_R": fit.table.R.tolist(), "table_t": fit.table.t.tolist(),
                "corners": np.asarray(fit.corners).tolist(), "joints": joints, "label": "sensors"}
        rec = threading.Thread(target=record_watch, args=(rig.sensors, d / "watchrec", meta, rig.now, rec_stop.is_set),
                               daemon=True)
        rec.start()
        print(f"  recording the watch's inputs -> {d / 'watchrec'}", flush=True)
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
        if rec is not None:
            rec_stop.set()
            rec.join(timeout=5.0)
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
    from roplay.rally.robot_play import MORNING_CAP_RAD_S

    lines.update(watch_age_lines(watch, sense, MORNING_CAP_RAD_S))  # the play stages' default cap
    if getattr(src, "errors", None):
        lines["stereo_errors"] = line(src.errors[:3], "none", False)
    return report(d, lines, {"stamp_clock": src.clock.domain, "sense_errors": sense.errors[:10], "head_joints":
                             {k: v for k, v in joints.items() if "_head_" in k}})


# --- 12-16: the CPU budget (everything at once, no motion) ----------------------------------------------------
def cmd_budget(a) -> int:
    """Tracker + watch processes on the real sensors, the planner pool running recorded plan jobs back to back, and a
    100 Hz control-loop stand-in, all at once; per-process CPU, cores 11-13 and the vendor's processes on them, and the
    timings against roplay.rally.budget.BARS. One window per --plan-procs count. No motion; the gate isn't touched.
    --replay-watch / --replay-stereo (the Mac): the 12-15 recordings in place of the GDK."""
    from roplay.rally import budget as B
    from roplay.rally.geometry import TableFrame
    from roplay.rally.robot_rig import head_pose_table, paddle_geometry
    from roplay.rally.sense_procs import TrackerProc, WatchProc, measure_pipe

    d = out_dir("budget")
    replay = bool(a.replay_watch or a.replay_stereo)
    if replay:
        meta = json.loads((Path(a.replay_watch) / "meta.json").read_text())
        table, joints = TableFrame(np.array(meta["table_R"]), np.array(meta["table_t"])), meta["joints"]
        from roplay.rally.stereo_sim import SIM_K

        calib = {"intrinsics": {"left": SIM_K, "right": SIM_K}, "extrinsics": json.loads(EXTRINSICS_FILE.read_text())}
        t0 = time.monotonic()
        now = lambda: time.monotonic() - t0  # noqa: E731
        watch_src = ("roplay.rally.sense_procs:replay_sensors", {"run": a.replay_watch})
        stereo_src = ("roplay.rally.sense_procs:replay_stereo", {"run": a.replay_stereo})
    else:
        rig = Rig(False, arm=False)
        calib = latest_calib(rig)
        sp = session_path(a.session)
        if sp is not None:
            from roplay.rally.table_setup import session_table

            table = session_table(sp)
        else:
            from roplay.rally.robot_rig import calibrate_table

            fit, _ = calibrate_table(rig.sensors, wait=rig.wait)
            if fit is None:
                return report(d, {"table": line(None, "a table fit (or --session)", False)}, {})
            table = fit.table
        joints, now = rig.sensors.joints(), (lambda: rig.now())
        watch_src = ("roplay.rally.sense_procs:gdk_sensors", {})
        stereo_src = ("roplay.rally.sense_procs:gdk_stereo", {})
    procs = [int(x) for x in str(a.plan_procs).split(",") if x != ""]
    lines: dict = {}
    extra: dict = {"bars": B.BARS, "plan_procs": procs, "secs": a.secs, "replay": replay}
    jobs, rally, lc = [], None, None
    if procs and not a.no_plan:  # the plan jobs, recorded before any window (a twin dry run: ~1 min on the Mac)
        sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
        from plan_async_probe import record

        from roplay.rally.robot_play import _warm_jit

        print(f"plan jobs: recording a twin {a.job_stage} dry run ({a.job_points} points) ...")
        rally, jobs = record(a.job_stage, a.job_points, a.seed)
        lc = rally.planner._obj if hasattr(rally.planner, "_obj") else rally.planner
        _warm_jit()
        extra["jobs_recorded"] = len(jobs)
    extra["pipe"] = measure_pipe()
    print(f"pipe handoff alone: {extra['pipe']}")
    _, _, gate = paddle_geometry(joints, table)
    wp = WatchProc({"sensors": watch_src[0], "sensors_kw": watch_src[1], "table": (table.R.tolist(), table.t.tolist()),
                    "keep_s": a.keep_s, "sources": ["head_depth", "lidar_front", "lidar_rear"], "max_hz": a.watch_hz,
                    "capture_s": a.capture_s},
                   gate.shoulder_table, now)
    tp = TrackerProc({"calib": calib, "T_head": head_pose_table(joints, table).tolist(), "source": stereo_src[0],
                      "source_kw": stereo_src[1]}, now)
    runs = []
    try:
        print("sensor processes: starting (the watch builds its self filter first) ...")
        wp.start()
        extra["scene_mask"] = wp.scene_mask  # (ok, why): the watch measured as the play stages run it (masked)
        print(f"scene mask: {wp.scene_mask}")
        tp.start()
        time.sleep(2.0)  # both streaming before the first window
        if rally is None:  # sensors only: a rally on the twin's model for the loop's per-tick work
            from roplay.rally.twin import RallyTwin
            from roplay.rally.robot_rig import build_rally

            tw = RallyTwin(seed=a.seed)
            rally = build_rally(tw.robot, table, tp, None)
            procs = [0]
        rts = [x.strip() not in ("0", "off") for x in str(a.loop_rt).split(",") if x.strip()]
        for n in procs:
            for rt in rts:
                print(f"window: {a.secs:.0f} s, planner pool {n}{', loop rt' if rt else ''} ...")
                res = B.window(rally, a.secs, wp, tp, lc, jobs if lc is not None else (), n, a.plan_budget, now,
                               loop_rt=rt)
                print(B.table(res))
                runs.append(res)
                lines.update(B.lines(res, a.plan_budget, line))
    finally:
        wp.stop()
        tp.stop()
    extra["windows"] = runs
    if len(runs) > 1:  # the pool size by measured plan p90 (ties: fewer processes)
        best = min(runs, key=lambda r: (r["plan_ms"]["p90"] if r["plan_ms"]["p90"] is not None else 1e9, r["plan_procs"]))
        extra["best_plan_procs"] = best["plan_procs"]
        print(f"planner pool by plan p90: {best['plan_procs']} processes")
    return report(d, lines, extra)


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
    tr = StereoTracker(StereoRig.from_calib(calib), T_head)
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
def build_motion_rig(a, stage: str, with_ball: bool, contact: str = "soft", twin_cap=None, twin_posture=None,
                     table=None):
    """The arm, the table, the rally (tracker or none), the person watch, a measured-clearance tick.
    contact / twin_cap / twin_posture: the twin ball scene's contact model, simulated arm cap and body posture (ignored
    on the robot). table (12-14): the table frame to play with, calibrated before the stance (the setup's session, or
    the twin's pre-stance fit) -- in the stance the head can't see the near edge, so no fit is tried here."""
    from roplay.rally.geometry import clearances, table_distance, paddle_corners
    from roplay.rally.robot_rig import build_rally, calibrate_table

    d = out_dir(stage)
    # pp9: the twin's feeds follow --seed too (the twin was always seed 2: every seed fed the same balls)
    rig = Rig(a.twin, arm=True, seed=getattr(a, "seed", 2), contact=contact, twin_cap=twin_cap, twin_posture=twin_posture,
              twin_stand=PLAY_STAND if twin_cap is not None else "rally_stand", twin_place=twin_place(a))
    calib = latest_calib(rig) if with_ball else None
    # (the twin at its venue stand -- no --twin-standoff -- reads no session: its table is its own)
    sp0 = session_path(getattr(a, "session", None)) if not rig.twin_mode or twin_place(a) is not None else None
    if table is None and in_stance(rig.sensors.joints(), sp0):
        # 12-17 (pp9): in the stance the head can't see the near edge, and a fit there takes the view's cut across the
        # top for the end line (twin, 12-17 spot: 24 cm into the table, both sides "seen", 31 edge points) -- the
        # setup's table then (calibrated before the stance, checked by `stance`), or nothing
        if sp0 is None:
            return d, rig, None, None, None, {"table_found": line(
                "the robot is in the stance: a table fit here is not trusted (the near edge is out of view)",
                "--session latest (the setup's table), or run this stage before `stance`", False)}, None
        from roplay.rally.table_setup import session_table

        table = session_table(sp0)
    if table is not None:
        lines = {"table": line("calibrated before the stance (no fit in the stance: the near edge is out of view)",
                               "a session / pre-stance table", True)}
        (d / "table.json").write_text(json.dumps({"R": table.R.tolist(), "t": table.t.tolist(), "source": "given"}))
        (d / "joints.json").write_text(json.dumps(rig.sensors.joints()))
        fit = None
    else:
        fit, fits = calibrate_table(rig.sensors, wait=rig.wait)
        lines = table_lines(fit, fits)
        if fit is None:
            return d, rig, None, None, None, lines, None
        table = fit.table
    sp = session_path(getattr(a, "session", None)) if fit is not None else None
    if fit is not None:
        (d / "table_fit.json").write_text(json.dumps(fit_json(fit, fits, rig.sensors.joints()), indent=1))
    if sp is not None:  # 12-13: the setup's calibration in place of this stage's own fit; this fit checks it held
        from roplay.rally.table_setup import session_table

        table = session_table(sp)
        lines["session_held"], dr = held_line(sp, fit, rig.sensors.joints())
        if not dr.ok:
            return d, rig, None, None, None, lines, None
    if fit is not None:
        save_table(d, fit, rig.sensors.joints())

    class NoBall:
        def poll(self, now):
            return []

    ball_dz = 0.0
    if with_ball:  # 12-18 (pp9-bounce): the session's ballcheck correction (0 if none / failed)
        from roplay.rally.ball_check import session_dz

        # (the twin at its venue stand reads no session, as for its table above)
        ball_dz = session_dz(session_path(getattr(a, "session", None))) if not rig.twin_mode or twin_place(a) is not None else 0.0
        lines["ball_offset"] = line(f"{ball_dz * 100:+.1f} cm (the session's ballcheck)" if ball_dz else
                                    "none (no passed ballcheck in this session)", "informational", True)
    tracker, src = rig.stereo(table, calib, record_dir=d / "stereo", ball_dz=ball_dz) if with_ball else (NoBall(), None)
    if with_ball and BOUNCE_LEARN:  # 12-18 (pp9-bounce): the session's bounces -> restitution + residual height
        from roplay.rally.bounce_learn import LearnedBall

        tracker = LearnedBall(tracker)
    rally = build_rally(rig.arm, table, tracker, None)
    if rig.twin_mode:
        rig.tw.rally = rally  # the twin's person serves at this rally's called zone
        rig.tw.rally_mode = False
    joints_fn = (lambda: dict(zip(rally.names, rig.arm.joint_positions(rally.names)))) if rig.twin_mode else rig.sensors.joints
    # the watch's thread gets its own kinematics: PaddleKin's FK mutates its solver state (not thread-safe)
    _, kin_watch, _ = geometry(rig.sensors.joints(), table)
    watch, sense = person_watch(rig, rally.gate, table, kin_watch, lambda: {**rig.sensors.joints(), **joints_fn()},
                                lines=lines)
    if not lines["scene_mask"]["ok"]:
        sense.stop()
        return d, rig, None, None, None, lines, None
    rally.persons = watch
    if with_ball:
        watch.ball_source = ball_history(tracker)  # a clump that is all tracked ball is the ball (head_depth.ball_explains)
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


def sense_restarts(watch, src) -> dict:
    """The sensor processes' restarts this stage (roplay.rally.sense_restart): the watch's per child, the tracker's."""
    out = {}
    if hasattr(watch, "restart_summary"):
        out["watch"] = watch.restart_summary()
    r = getattr(src, "restarts", None)
    if hasattr(r, "summary"):
        out["tracker"] = r.summary()
    return out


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


# --- stance (12-14): the body posture the twin base plays in, before R3 ----------------------------------------------
STANCE_SAMPLES = 20  # poses checked along the torso move (paddle corners vs the table's body)
STANCE_TOL_RAD = 0.01  # each moved joint within this of its target afterwards (measured)


def stance_target(prof, session) -> dict:
    """The twin base's stance (roplay.rally.natural.stance_posture: torso crouch, head pitch, left arm), with the
    setup's posture for this table's height (its session file) over it when given."""
    from roplay.rally.natural import stance_posture
    from roplay.rally.table_setup import load_session

    q = dict(stance_posture(prof))
    sess = load_session(session) if session else None
    if sess:
        q.update({k: float(v) for k, v in sess.get("posture", {}).items()})
        if sess.get("view_body") == "stance" and sess.get("head"):  # 12-17 (pp9): the head the setup picked for this
            q.update({k: float(v) for k, v in sess["head"].items()})  # body (else its view judged a camera not used)
    return q


def cmd_stance(a) -> int:
    """Torso, left arm and head to the stance at the NEAR cap (0.3 rad/s) through the motion gate and the dead-man;
    RealG2 with its torso mode on (torso=True). Before the torso moves, the paddle (right arm as it stands) is checked
    against the table along the whole move: every sampled pose's closest corner >= the glide routes' 14 cm.
    12-17 (pp9): with --session, the table check first (session_held: this stage's fit from the setup's play head pose
    vs the setup's own fit there, table_cal.check_held); the fit and its looks are saved as table_fit.json."""
    from roplay.embodiment.profile import load_profile
    from roplay.rally.geometry import paddle_corners, table_distance
    from roplay.rally.robot_rig import calibrate_table

    d = out_dir("stance")
    prof = load_profile("agibot_g2_omnipicker")
    if not a.twin and ask("STANCE: the head goes to the setup's play pose (if it moved) for the table check, then the "
                          "torso crouches, the left arm folds, the head pitches (0.3 rad/s). Console page "
                          "open, nobody within 1.5 m?", a.yes) == "q":
        return 1
    rig = Rig(a.twin, arm=True, torso=True, twin_posture=twin_body(a))
    if a.twin:
        place_twin(rig, a)
    sp = session_path(a.session)
    target = stance_target(prof, sp)
    if sp is not None:  # 12-17 (pp9): the check's fit from the head pose the setup's reference fit was made at
        from roplay.rally.table_setup import load_session

        ref = (load_session(sp) or {}).get("held_ref") or {}
        now = rig.sensors.joints()
        if ref.get("head") and any(abs(now[n] - v) > HELD_HEAD_TOL_RAD for n, v in ref["head"].items()):
            head_mover(rig)(dict(ref["head"]))  # the head only, at the vendor head speed (gate + dead-man on the robot)
            rig.wait(0.3)
    fit, fits = calibrate_table(rig.sensors, wait=rig.wait)
    lines = table_lines(fit, fits)
    (d / "table_fit.json").write_text(json.dumps(fit_json(fit, fits, rig.sensors.joints()), indent=1))
    if fit is None:
        return report(d, lines, {})
    if sp is not None:  # the session's table must still be where the setup found it: the play stages use it as is
        lines["session_held"], dr = held_line(sp, fit, rig.sensors.joints())
        if not dr.ok:
            return report(d, lines, {"target": target})
    j0 = rig.sensors.joints()
    body = [n for n in target if "_body_" in n]
    larm = [n for n in target if "_arm_l_" in n]
    head = [n for n in target if n in HEAD_NAMES]
    worst = float("inf")
    for k in range(STANCE_SAMPLES + 1):
        f = k / STANCE_SAMPLES
        jk = {**j0, **{n: j0[n] + f * (target[n] - j0[n]) for n in body + larm}}
        cfg, kin, _ = geometry(jk, fit.table)
        p, R = kin.fk({n: jk[n] for n in kin.joints})
        c = np.array([fit.table.to_table(x) for x in paddle_corners(p, R, cfg)])
        worst = min(worst, float(table_distance(c)))
    lines["paddle_vs_table"] = line(round(worst, 3), f">= {PASS['route_table_distance_m']} m along the whole move",
                                    worst >= PASS["route_table_distance_m"])
    if not lines["paddle_vs_table"]["ok"]:
        return report(d, lines, {"target": target})
    vel = prof.control.max_joint_vel_rad_s  # the NEAR cap: nothing here raises it
    try:
        if larm:
            rig.arm.move_joints(larm, [target[n] for n in larm], vel)
        if body:
            rig.arm.move_joints(body, [target[n] for n in body], vel)
        if head:
            head_mover(rig)({n: target[n] for n in head})
    except Exception as e:  # noqa: BLE001 -- MotionStopped / SafetyViolation: the arm holds where it is
        lines["moved"] = line(f"{type(e).__name__}: {e}", "done", False)
        return report(d, lines, {"target": target})
    rig.wait(0.5)
    j1 = rig.sensors.joints()
    off = {n: round(abs(j1[n] - target[n]), 4) for n in body + larm + head}
    lines["stance_reached"] = line(max(off.values(), default=0.0), f"every joint within {STANCE_TOL_RAD} rad",
                                   max(off.values(), default=0.0) <= STANCE_TOL_RAD)
    lines["robot_receipt"] = receipt_line(rig)
    return report(d, lines, {"target": target, "off_rad": off})


# --- R3-R5 (12-14): shadow swings, returns, rallies at speed --------------------------------------------------------
# pass lines (docs/ping_pong_session_1214.md quotes these)
PLAY_PASS = {
    "shadow_swings": 3,       # R3: strokes swung at the software ball, of 10. 12-14: twin dry runs with the real
    #                           planning time charged (plan_async, link 1.5): 3 / 4 / 5 of 10 (acc 17.4 / 22, budget
    #                           50 ms); 7/10 was step 2's, with planning free. The rest: feeds outside the reach window
    "returns": 3,             # R4: returns the person saw land on their half, of >= RETURNS_FEEDS gentle feeds
    "rally_hits": 3,          # R5: robot hits in one rally (the user's north star: 3 or more in a row)
}
PLAY_STAND = "setup_stand"  # the twin plays where the setup puts the robot (venue: the scorecard's 0.764 m spot)
RETURNS_FEEDS = 10  # R4's feeds (the twin base: ~57 % at 1.5 rad/s, link limit lifted; see the run's report)
TWIN_FEED_SPEEDS = "4.0,5.5"  # twin hand feeds (pp9): m/s at the bat (the aim finds ~5.3-5.6: a gentle rally pace)
SHADOW_SPEEDS, SHADOW_DX, SHADOW_SPREAD = "5.0,6.5", "-0.05,0.05", 0.10  # shadow feeds around the ready blade (pp9)
SETTLED_RAD_S = 0.05  # every measured arm joint slower than this = the arm holds (the stop's end)
STOP_RETRIES = 3  # 12-17 (pp9): shadow feeds after the 10th until the stop word lands mid-swing
STOP_SAY_RAD_S = 0.5  # twin: its operator says the word once the fastest arm joint passes this (the swing has begun)
STOP_MOVING_RAD_S = 0.2  # 12-17 (pp9): the fastest arm joint over this at the stop word = it came mid-swing
from roplay.rally.safe_end import ENDS_STAGE  # an abort that ends the stage (pp-robotpath: the real names)


def _verdict(mode: str, rec, rig) -> "dict | None":
    """The person's call on a real point (the robot can't see where its return landed yet); None on the twin."""
    if rig.twin_mode or rec.outcome in ("aborted", "timeout"):
        return None
    if mode == "returns":
        a = stdin().input("    did the return land on your half? [y / n / x = no fair feed]: ").strip().lower()
        return {"landed": {"y": True, "n": False}.get(a)}
    if mode == "rally":
        a = stdin().input(f"    robot hits that landed on your half (Enter = the robot's count {rec.rally_hits}): ").strip()
        return {"hits": int(a) if a.isdigit() else int(rec.rally_hits)}
    return None


def _arm_on_ready(rally, vb, rig, trig) -> None:
    """Shadow: launch the VirtualBall's next feed the first time the rally enters READY (then unhook); `trig` (twin,
    the stop-word point): called then too (it arms the watch that says the word once the arm swings)."""
    from roplay.rally.routine import RallyPhase

    set0 = rally._set

    def _set(phase):
        set0(phase)
        if phase == RallyPhase.READY:
            rally._set = set0
            vb.arm(rig.now())
            if trig is not None:  # (twin) the stop-word point: watch for the swing from the feed on
                trig()

    rally._set = _set

    def unhook():
        if rally._set is _set:
            rally._set = set0
    return unhook


def _terminator(a, rig, rally):
    """pp-robotpath (12-22): SIGTERM / SIGINT -> the stop word + the stage ends (roplay.rally.safe_end.Terminator); on
    the robot an unattended run's (--yes) stop word (typed or `echo stop > the stop pipe`) ends the stage too."""
    from roplay.rally.safe_end import Terminator

    term = Terminator().install()
    term.rally = rally
    if not rig.twin_mode and a.yes:
        stdin().on_stop = term.request
    return term


def _safe_tuck(rig, rally, q_tuck, watch, sense) -> dict:
    """The way back to the tuck after a stage ended any way but cleanly, once safe (safe_end.tuck_when_safe)."""
    from roplay.rally.safe_end import MOTION_ERRORS, tuck_when_safe

    def trip():
        t = getattr(getattr(rig.arm, "guard", None), "trip", None)
        return t.get("why", "tripped") if t else None

    def clear(wait_s):
        return wait_clear(rig, watch, sense, rally.cfg.person_reach_m, timeout=wait_s)

    try:
        return tuck_when_safe(rally, q_tuck, trip=trip, wait_clear=clear)
    except (*MOTION_ERRORS, KeyboardInterrupt, SystemExit) as e:  # a second SIGTERM / Ctrl-C on the way back: the arm holds
        return {"result": "held", "why": f"{type(e).__name__} on the way back"}


def _settle_time(plog_npz, t_trig: float) -> "float | None":
    """Seconds from t_trig until every measured arm joint stays under SETTLED_RAD_S (a logged point)."""
    z = np.load(plog_npz)
    t, m = z["t"], z["meas"]
    if len(t) < 3:
        return None
    v = np.abs(np.diff(m, axis=0)) / np.maximum(np.diff(t), 1e-6)[:, None]
    moving = np.flatnonzero((v.max(axis=1) > SETTLED_RAD_S) & (t[1:] >= t_trig))
    return float(t[1:][moving[-1]] - t_trig) if moving.size else 0.0


def stop_ok(stop_row) -> bool:
    """The stop-word point tested something: the word was heard while the arm moved (> STOP_MOVING_RAD_S)."""
    return stop_row is not None and stop_row.get("abort") == "voice_stop_word" and \
        (stop_row.get("arm_rad_s_at_word") or 0.0) > STOP_MOVING_RAD_S


def _speed_at(plog_npz, t_trig: float, win_s: float = 0.05) -> "float | None":
    """The fastest measured arm joint (rad/s) within win_s before t_trig (a logged point); None without samples there.
    12-17 (pp9): the shadow's stop line passed with the arm already still (a feed it didn't swing at: settle 0.0 s) --
    the word must come while the arm moves for the line to say anything."""
    z = np.load(plog_npz)
    t, m = z["t"], z["meas"]
    if len(t) < 3:
        return None
    v = np.abs(np.diff(m, axis=0)) / np.maximum(np.diff(t), 1e-6)[:, None]
    sel = (t[1:] >= t_trig - win_s) & (t[1:] <= t_trig)
    return round(float(v[sel].max()), 3) if sel.any() else None


def twin_hand_feeds(a, tw, rally) -> dict:
    """returns / rally --twin --twin-feed hand (12-17 pp9, the default): the twin's feeder as the morning's -- behind
    the far end line, a gentle hand feed (--twin-feed-speeds at the bat) aimed around the ready blade (the robot's
    forehand window where it stands), as the shadow's feeds. "table": the scorecard twin's (across the centre line,
    5-6.5 m/s)."""
    from roplay.rally.sim_launcher import aim

    p, _ = rally.kin.fk(rally._q_rally_ready)
    b = rally.table.to_table(p)
    lo, hi = (float(v) for v in a.twin_feed_speeds.split(","))
    dx = tuple(float(v) for v in a.shadow_dx.split(","))
    z = float(b[2]) if a.shadow_z is None else a.shadow_z
    rng = tw.rng

    def target():
        return np.array([b[0] + rng.uniform(*dx), b[1] + rng.uniform(-a.shadow_spread, a.shadow_spread), z])

    shot0 = tw.human.shot_at

    def shot_at(t, start=None):  # (a person's re-hit in a rally comes from where they met the return: theirs)
        if start is not None:
            return shot0(t, start=start)
        return aim(t, rng, (lo, hi), prm=tw.human.prm) or shot0(t)

    tw._rally_target = target
    tw.human.shot_at = shot_at
    return {"aim_xy": [round(float(b[0]), 3), round(float(b[1]), 3)], "dx": list(dx), "spread": a.shadow_spread,
            "z": round(z, 3), "speeds": [lo, hi]}


def shadow_feeds(a, rally):
    """The shadow's software feeds (12-17 pp9). "ready" (default): around the ready blade -- the middle of what the arm
    reaches from its ready pose, where the robot stands -- at --shadow-speeds; "table" (the 12-14 feeds): across the
    table's centre line at the gentle 5-6.5 m/s, wherever the robot stands (twin, the 12-17 spot, y 0.30: 1/10 swung
    at cap 1.0, 'no contact point in reach')."""
    from roplay.rally.point_log import VirtualBall

    rng = np.random.default_rng(a.seed)
    if a.shadow_aim == "table":
        return VirtualBall(rng, prm=rally.ball_prm)
    p, _ = rally.kin.fk(rally._q_rally_ready)
    b = rally.table.to_table(p)
    lo, hi = (float(v) for v in a.shadow_speeds.split(","))
    return VirtualBall(rng, spread=a.shadow_spread, prm=rally.ball_prm, aim_xy=(float(b[0]), float(b[1])),
                       aim_dx=tuple(float(v) for v in a.shadow_dx.split(",")), aim_z=float(b[2]) if a.shadow_z is None
                       else a.shadow_z, speeds=(lo, hi))


def twin_prestance_table(seed: int):
    """The twin's table as the setup would have it: a fit from a twin robot at the same spot in the default posture."""
    from roplay.rally.robot_rig import calibrate_table

    rig = Rig(True, arm=False, seed=seed, contact="published", twin_stand=PLAY_STAND)
    fit, _ = calibrate_table(rig.sensors, wait=rig.wait)
    if fit is None:
        raise SystemExit("twin: no pre-stance table fit")
    return fit.table


def cmd_play(a) -> int:
    """R3 shadow / R4 returns / R5 rally on the real arm (or --twin: the same code path on the twin). Refuses before
    anything moves at a cap the stop-test evidence doesn't cover (roplay.rally.robot_play.speed_refusal), without the
    vendor's contact detection on at MEDIUM or more (unless --contact-check watch), or without the trip watch."""
    import contextlib

    from roplay.embodiment.profile import load_profile
    from roplay.rally import robot_play as P
    from roplay.rally.point_log import PointLog
    import roplay.rally.rally_play as rp
    from roplay.robot import speed_policy

    from roplay.rally import fast_mode as FM

    mode = a.cmd
    prof = load_profile("agibot_g2_omnipicker")
    op = True if a.twin else P.operator_only_env()  # the twin stands in for an operator-only session
    # pp-speed (12-18): the twin's what-ifs (ROPLAY_PP_RELAX, twin only) and the rally's fast mode (ROPLAY_RALLY_FAST)
    relax = FM.relax_from_env()
    if relax and not a.twin:
        raise SystemExit(f"{FM.RELAX_ENV} is a twin-only what-if: unset it on the robot")
    whatif = bool(a.twin and relax.get("cap_whatif"))  # twin: a cap above the stop-test evidence, as a what-if
    pre = {"speed": line(f"{a.cap:g} rad/s (evidence {P.evidence_text(prof)})" + (" TWIN WHAT-IF" if whatif else ""),
                         "covered by a passing stop test; ROPLAY_OPERATOR_ONLY=1 above the NEAR cap",
                         whatif or P.speed_refusal(prof, a.cap, op) is None)}
    if not pre["speed"]["ok"]:
        print(f"REFUSED: {P.speed_refusal(prof, a.cap, op)}")
        d = out_dir(mode)
        return report(d, pre, {"refused": P.speed_refusal(prof, a.cap, op)})
    if not a.twin and ask(f"{mode.upper()} at {a.cap:g} rad/s: operator at the e-stop and console (dead-man) page open, "
                          f"feeder behind the far end line, paddle in the sleeve. Start?", a.yes) == "q":
        return 1
    posture, table = None, None
    if a.twin and twin_rehearsal(a) and session_path(a.session) is not None:
        # 12-17 pp9: placed like the robot, the twin reads the setup's session as the robot does, in its stance
        from roplay.rally.table_setup import session_table

        sp = session_path(a.session)
        posture, table = (None if a.twin_no_stance else stance_target(prof, sp)), session_table(sp)
    elif a.twin and not a.twin_no_stance:  # the twin starts in the stance (as after `stance`), its table fitted before it
        posture, table = stance_target(prof, None), twin_prestance_table(a.seed)
    elif not a.twin:  # the robot: the setup's table (calibrated before the stance, checked by `stance`)
        sp = session_path(a.session)
        if sp is None:
            raise SystemExit("--session is needed on the robot (the setup's table: no fit is possible in the stance)")
        from roplay.rally.table_setup import session_table

        table = session_table(sp)
    d, rig, rally, ws, src, lines, clear = build_motion_rig(a, mode, with_ball=(mode != "shadow"), contact="published",
                                                            twin_cap=a.cap, twin_posture=posture, table=table)
    lines = {**pre, **lines}
    if rally is None:
        return report(d, lines, {})
    watch, sense = ws
    # the speed: no two-cap governor (it would hold NEAR: robot_play doc); the operator-only session's cap and link limit
    rig.arm.speed_cap = None
    if not rig.twin_mode and a.cap > speed_policy.session_top(rig.arm.profile) + 1e-9:
        # 12-17 (user: "arm can go higher"): ping pong's own operator-only top, asked for this process only
        # (speed_refusal passed: within speed_caps.rally_top_rad_s and the stop-test evidence); RealG2 refuses otherwise
        try:
            rig.arm.use_rally_top(a.cap)
        except ValueError as e:
            sense.stop()
            lines["rally_top"] = line(str(e), "RealG2 takes ping pong's top (operator-only session)", False)
            return report(d, lines, {})
    lv = P.link_limit(prof, op)
    if rig.twin_mode:
        tl = a.twin_link
        if relax.get("link") is not None:  # pp-speed what-if: another link limit, or none (1e3 m/s: never binds)
            tl = 1e3 if relax["link"] in ("none", "inf", "off") else float(relax["link"])
        P.use_robot_link_limit(rig.arm, tl if tl is not None else lv)
        lv = tl if tl is not None else lv
    else:
        from roplay.runtime.g2 import vendor_safety as VS

        cd = VS.read_contact(rig.gdk_robot)
        why = VS.contact_ok(cd)
        need_on = a.contact_check == "required"
        lines["contact_detection"] = line(cd, "on at MEDIUM or more (python -m roplay.runtime.g2.vendor_safety on)"
                                          + ("" if need_on else " -- waived: --contact-check watch"), why is None or not need_on)
        lines["trip_watch"] = line(rig.arm.pick_trip, "the vendor trip watch on (ROPLAY_PICK_TRIP unset or on)",
                                   bool(rig.arm.pick_trip.get("watch")))
        if not (lines["contact_detection"]["ok"] and lines["trip_watch"]["ok"]):
            sense.stop()
            return report(d, lines, {})
    try:
        t_lib = time.perf_counter()
        cfg = P.configure_returns(rally, Path(a.ready) if a.ready else P.READY_FILE, a.ball_params)
        cfg["configure_s"] = round(time.perf_counter() - t_lib, 1)  # (the swing library's build or load inside)
    except ValueError as e:
        sense.stop()
        lines["ready_pose"] = line(str(e), "a ready pose the gate clears", False)
        return report(d, lines, {})
    lc = cfg.pop("planner")
    # pp-robotpath: the command's smoothness switches (ROPLAY_RALLY_CMDTIME / ROPLAY_RALLY_ACC_CLIP; fast_mode)
    cfg["motion"] = {k: list(v) for k, v in FM.apply_motion(FM.motion_switches()).items()}
    if FM.fast_on():  # pp-speed: the rally's own thresholds at the sweep's values (fast_mode.FAST; never a cap / profile)
        cfg["rally_fast"] = {k: list(v) for k, v in FM.apply(rally, FM.FAST, rig.twin_mode).items()}
        print(f"  RALLY FAST ({FM.FAST_ENV}=1): {cfg['rally_fast']}", flush=True)
    if relax:  # twin only (refused above on the robot)
        cfg["pp_relax"] = {k: list(v) for k, v in FM.apply(rally, relax, True).items()}
        cfg["pp_relax_env"] = os.environ.get(FM.RELAX_ENV)
        print(f"  TWIN WHAT-IF ({FM.RELAX_ENV}): {cfg['pp_relax_env']}", flush=True)
    if hasattr(rally.tracker, "attach"):  # the bounce learner writes the predictor's table_e0 (spin predictor's prm)
        rally.tracker.attach(getattr(rally, "ball_prm", None))
    if getattr(a, "build_only", False):  # 12-17 (pp9): the swing library only (built or loaded above); nothing moves
        sense.stop()
        lib = getattr(rally, "swing_lib", None)
        lines["swing_library"] = line({"configure_s": cfg.get("configure_s"), "poses": int(lib.ok.sum()) if lib is not None else 0},
                                      "a library for this table, ready pose and body (cached for the play stages)",
                                      lib is not None and bool(lib.ok.any()))
        return report(d, lines, cfg)
    # 12-14: without numba the ball flight falls back to numpy and plans run ~3x slower (Mac: p50 55 -> 192 ms), far
    # over any plan budget; fail loudly here, before a single swing, instead of as a run of late plans
    jit_ok = cfg.get("jit_warm_s") is not None
    lines["planner_compiled"] = line("numba flight model warm" if jit_ok else "numba missing: numpy flight (slow plans)",
                                     "numba installed (pip install numba)", jit_ok)
    if not jit_ok:
        sense.stop()
        return report(d, lines, cfg)
    if a.residual:  # 12-14 (learn step, opt-in): the GPU-trained stroke residual (roplay.rally.stroke_residual). It only
        # moves the planner's contact target; every stroke it changes is built by the planner and must pass check_plan,
        # else the planner's own stroke is played. Its planning time is inside the plan jobs (R3's plan_ms measures it)
        from roplay.rally import stroke_residual as SR

        SR.install(lc, SR.ResidualPolicy.load(a.residual), scope=a.residual_scope)
        cfg.update(residual=a.residual, residual_scope=a.residual_scope)
    # 12-14: planning beside the control loop (roplay.rally.plan_async): the loop streams hold / glide / swing every
    # tick; a plan / re-plan / re-aim is applied plan_budget s after it was asked, if it was done by then. The robot: a
    # worker thread. The twin: "wall" (a job slower than the budget on this machine is dropped, as on the robot) or,
    # with --twin-charge-latency, "fixed" (the scorecard twin's deterministic charge)
    from roplay.rally import plan_async

    wmode = "thread" if not rig.twin_mode else ("fixed" if a.twin_charge_latency else "wall")
    pool = None
    if a.plan_procs > 0:  # the screen, the exact solves and the plan's checks on processes (roplay.rally.plan_pool:
        from roplay.rally.plan_pool import PlanPool, PoolError  # the same plans; 48 / 48 recorded jobs, 12-14)

        try:
            pool = PlanPool(lc, a.plan_procs).attach().attach_checks(rally)
        except PoolError as e:  # one process then (slower plans, the same ones)
            print(f"  planner pool off: {e}")
    delay = None
    if a.twin_plan_delay:  # pp-robotpath: the Thor's plan time on the twin (wall mode; refused on the robot / with charge)
        if wmode != "wall":
            raise SystemExit("--twin-plan-delay needs --twin without --twin-charge-latency")
        delay = plan_async.PlanDelay.parse(a.twin_plan_delay, seed=a.seed)
        cfg["twin_plan_delay"] = repr(delay)
    worker = plan_async.install(rally, a.plan_budget, wmode, a.plan_budget_update, delay)
    cfg.update(plan_budget_s=a.plan_budget, plan_budget_update_s=a.plan_budget_update, plan_worker_mode=wmode, plan_procs=pool.procs if pool else 0,
               pool_start_s=round(pool.start_s, 1) if pool else None)
    timer = P.PlanTimer(rally)  # wall time of every plan / re-plan call (in the worker)
    acc = float(relax["acc"]) if relax.get("acc") is not None else a.acc
    if FM.fast_on() and relax.get("acc") is None and abs(a.acc - P.ACC_RAD_S2) < 1e-9 and "acc" in FM.FAST:
        acc = float(FM.FAST["acc"])  # fast mode's plan acceleration (an explicit --acc wins); <= MAX_PLAY_ACC_RAD_S2
    if relax.get("acc") is not None and acc > P.MAX_PLAY_ACC_RAD_S2:  # twin what-if above the robot's plan ceiling
        from roplay.rally.swing import Limits

        lim = Limits(a.cap * P.PLAN_FRAC, acc, P.JERK_RAD_S3)
    else:
        lim = P.limits(a.cap, acc)
    cfg["acc"] = acc
    cfg["plan_vel"] = lim.vel
    vb = None
    if mode == "shadow":
        vb = shadow_feeds(a, rally)
        cfg["shadow_feeds"] = {"aim": a.shadow_aim, "aim_xy": None if vb.aim_xy is None else [round(v, 3) for v in vb.aim_xy],
                               "dx": list(vb.aim_dx), "spread": vb.spread, "z": vb.aim_z, "speeds": vb.speeds}
        rally.tracker = vb
    if rig.twin_mode:
        rig.tw.rally_mode, rig.tw.rally_spread = mode != "shadow", P.TWIN_SPREAD_M
        if mode != "shadow" and a.twin_feed == "hand":
            cfg["twin_feed"] = twin_hand_feeds(a, rig.tw, rally)
    else:
        stdin().rally = rally  # a typed `stop` holds the arm
    term = _terminator(a, rig, rally)  # pp-robotpath: SIGTERM / SIGINT / an unattended stop word end the stage safely
    from roplay.rally.safe_end import SKIP_ENV, StagePolicy

    policy = StagePolicy(skip=os.environ.get(SKIP_ENV, "0") not in ("", "0"))  # pp-robotpath item 4 (default off)
    cfg["skip_aborts"] = policy.skip
    plog = PointLog(rally, rig.arm, rally.tracker, d,
                    effort_fn=rig.arm.joint_efforts if rig.twin_mode else None)  # pp-speed: the twin's torques
    tick0, tick_ms = rally.on_tick, []

    stop_watch: dict = {}  # twin, the stop-word point: say the word once the arm really moves (12-17 pp9)

    def tick(now):
        tick0(now)
        t = time.perf_counter()
        qm = dict(zip(rally.names, rig.arm.joint_positions(rally.names)))
        plog.tick(now, qm)
        if stop_watch.get("armed") and stop_watch.get("prev") is not None and now > stop_watch["prev"][0]:
            t0, q0 = stop_watch["prev"]
            speed = max(abs(qm[j] - q0[j]) for j in qm) / (now - t0)
            if speed > STOP_SAY_RAD_S:
                stop_watch["armed"] = False
                rally.reflex.heard("stop")
                stop_watch["trig"].update(t=now)
        stop_watch["prev"] = (now, qm)
        tick_ms.append((time.perf_counter() - t) * 1e3)

    rally.on_tick = tick
    if src is not None:
        src.start()
    from roplay.rally import loop_rt  # pp7 (ROPLAY_LOOP_RT, default auto; off = none): the control process on the least busy core,
    #                                   the planner pool and sensor processes on the rest; heap frozen (the twin: never)
    cfg["loop_rt"] = loop_rt.isolate() if not rig.twin_mode else None
    q_tuck = rally._q_cmd()
    rows, stop_row, ended = [], None, None
    span = rig.arm.pick_span(f"ping pong {mode}") if hasattr(rig.arm, "pick_span") else contextlib.nullcontext()
    n = a.points if a.points else {"shadow": 10, "returns": RETURNS_FEEDS, "rally": 10}[mode]
    try:
        with span:
            k = 0
            while k < n + (STOP_RETRIES if mode == "shadow" else 0):
                # 12-17 (pp9): the stop-word point is the last one; one with no swing at the word tests nothing, so
                # (shadow) up to STOP_RETRIES more feeds until the word lands on a moving arm
                if term.requested:  # (a stop asked for, not a fault: the way back below)
                    break
                last = k >= n - 1 and mode == "shadow"
                if k >= n and (mode != "shadow" or stop_ok(stop_row)):
                    break
                msg = {"shadow": "the arm swings at a ball that exists only in software (nothing to feed)"
                                 + (" -- STOP WORD: type `stop` + Enter as soon as the arm starts its swing" if last else ""),
                       "returns": "feed one gentle ball to the robot's forehand (it returns it, then holds)",
                       "rally": "start a rally: feed gently, then keep hitting its returns back gently"}[mode]
                k += 1
                if ask(f"{mode.upper()} {k}/{n}{' (stop-word retry)' if k > n else ''}: {msg}", a.yes) == "q":
                    break
                loop_rt.sweep()  # (threads / children started since: off the control core)
                trig, unhook, fed0 = {}, None, len(vb.truth) if vb is not None else 0
                if vb is not None:  # the software feed leaves once the rally holds the ready pose (the READY phase)
                    arm_watch = (lambda: stop_watch.update(armed=True, prev=None, trig=trig)) if (last and rig.twin_mode) else None
                    unhook = _arm_on_ready(rally, vb, rig, arm_watch)  # the twin's operator: the word once the arm swings
                if not rig.twin_mode:
                    stdin().stop_t = None
                st0 = dict(lc.stats)  # pp-speed: this point's planner / re-aim notes (deltas into its point log)
                cs0 = dict(getattr(rally, "correct_stats", {}) or {})
                nt0 = len(rig.tw.truths) if rig.twin_mode else 0
                try:
                    rec = rp.play_rally(rally, lim, max_hits=1 if mode != "rally" else a.max_hits)
                finally:
                    stop_watch["armed"] = False
                    if unhook is not None:
                        unhook()  # 12-17 (pp9): a point that never reached READY leaves no hook for the next one
                verdict = _verdict(mode, rec, rig)
                # 12-17 (pp9): a point ended before READY (a stop word, a person, a refusal) fed nothing: was an IndexError
                # that ended the whole stage (fake-Thor robot branch, shadow point 1)
                fed = vb.truth[-1] if vb is not None and len(vb.truth) > fed0 else None
                diags = [{k: (round(v - d0["first_obs"], 3) if isinstance(v, float) and k in ("plan_gate", "first_ask", "applied")
                              and d0["first_obs"] is not None else v) for k, v in d0.items()}
                         for d0 in getattr(rally, "ball_diags", [])]  # pp10: each ball's planning timeline
                rally.ball_diags = []
                pdiag = {"planner_notes": {k: v - st0.get(k, 0) for k, v in lc.stats.items() if v != st0.get(k, 0)},
                         "correct_notes": {k: v - cs0.get(k, 0) for k, v in (getattr(rally, "correct_stats", {}) or {}).items()
                                           if v != cs0.get(k, 0)}}
                if rig.twin_mode:  # pp-speed: the twin's truth for this point's balls (metrics.ball_rows: the clean rule)
                    from roplay.rally.metrics import ball_rows as _ball_rows

                    pdiag["twin_truth"] = [{k: b.get(k) for k in ("returned", "touched", "kind", "speed", "paddle_peak")}
                                           for b in _ball_rows(rig.tw.truths[nt0:], float(rally.zones["middle"][1]))]
                stem = plog.end(rec, verdict, {"mode": mode, "cap": a.cap, "virtual_ball": fed, "ball_diags": diags,
                                               **pdiag})
                row = {"point": k - 1, "outcome": rec.outcome, "abort": rec.abort_reason, "hits": rec.rally_hits,
                       "notes": rec.notes[:160], "verdict": verdict, "log": stem.name}
                rows.append(row)
                print(f"  -> {rec.outcome} {rec.abort_reason if rec.outcome == 'aborted' else ''} hits {rec.rally_hits} {rec.notes[:100]}")
                if last:
                    t_trig = trig.get("t") if rig.twin_mode else stdin().stop_t
                    st = None if t_trig is None else _settle_time(stem.with_suffix(".npz"), t_trig)
                    sp_w = None if t_trig is None else _speed_at(stem.with_suffix(".npz"), t_trig)
                    stop_row = {"outcome": rec.outcome, "abort": rec.abort_reason, "settle_s": st, "arm_rad_s_at_word": sp_w}
                trip = getattr(getattr(rig.arm, "guard", None), "trip", None)
                if trip is not None:
                    ended = f"vendor contact trip: {trip.get('why')}"
                    break
                if term.requested:
                    break
                if policy.ends(rec):
                    ended = f"{rec.abort_reason}: {rec.notes[:160]}"
                    break
                if rec.outcome == "aborted" and rec.abort_reason in ("person_in_reach", "person_near"):
                    if not wait_clear(rig, watch, sense, rally.cfg.person_reach_m):
                        ended = "the person watch didn't clear within 30 s"
                        break
                rally.reflex(0.0)  # a stop word consumed: the next point may start
            if term.requested:
                cfg["stopped"] = term.reason  # the way back: safe_end.tuck_when_safe (finally)
            elif ended is None and ask(f"back to the TUCK at {a.cap:g} rad/s", a.yes) != "q":
                path, refusal = rally.route_home(q_tuck)
                if refusal is None:
                    rally.glide(path)
                    cfg["end_tuck"] = {"result": "tucked", "why": "clean end"}
                else:
                    cfg["end_tuck"] = {"result": "held", "why": f"{refusal.reason} {refusal.detail}"}
            elif ended is None:
                cfg["end_tuck"] = {"result": "held", "why": "the operator said q at the tuck"}
    except KeyboardInterrupt:
        print("  quit by the operator")
    except Exception as e:  # noqa: BLE001 -- MotionStopped (STOP), SafetyViolation / ContactTrip: the arm holds
        import traceback

        ended = f"{type(e).__name__}: {e}"
        cfg["ended_trace"] = traceback.format_exc(limit=12)  # 12-17 (pp9): where, not only what (the summary keeps it)
        print(f"  ended: {ended}\n{cfg['ended_trace']}")
    finally:
        if term.count >= 2:  # a second SIGTERM / Ctrl-C: leave now, the arm holds where it is
            cfg["end_tuck"] = {"result": "held", "why": f"left at once ({term.reason} twice)"}
        elif "end_tuck" not in cfg:  # pp-robotpath: any other end (an error, SIGTERM, a stage-ending abort) -> the tuck
            cfg["end_tuck"] = _safe_tuck(rig, rally, q_tuck, watch, sense)
            print(f"  end: {cfg['end_tuck']}", flush=True)
        term.uninstall()
        FM.apply_motion({k: v[0] for k, v in cfg["motion"].items()})  # (process-wide: back as they were)
        sense.stop()
        if src is not None:
            src.stop()
        plan_async.uninstall(rally)
        if pool is not None:
            pool.close()
        loop_rt.release()
    faults = [r for r in rows if r["outcome"] == "aborted" and r["abort"] in ENDS_STAGE]  # (skipped ones too)
    cfg["skipped_aborts"] = policy.skipped
    lines["no_faults"] = line(ended or len(faults), "0 (no refusal, trip or safety stop)", not faults and ended is None)
    lines.update(watch_age_lines(watch, sense, a.cap))
    swung = [r for r in rows if r["outcome"] not in ("aborted", "timeout") and "no swing" not in r["notes"]]
    extra = {"points": rows, "config": cfg, "cap": a.cap, "link_limit_m_s": lv, "operator_only": op,
             "planner_stats": dict(lc.stats), "rally_plan_stats": dict(getattr(rally, "plan_stats", {}) or {}),
             "plan_ms": timer.summary(), "plan_jobs": worker.stats.summary(), "plog_tick_ms_p99": round(float(np.percentile(tick_ms, 99)), 3) if tick_ms else None,
             "sense_errors": sense.errors[:10], "sense_restarts": sense_restarts(watch, src), "ended": ended,
             "vendor_trip_watch": getattr(getattr(rig.arm, "guard", None), "summary", lambda: None)()}
    if mode == "shadow":
        lines["shadow_swings"] = line(f"{len(swung)}/{len(rows)}", f">= {PLAY_PASS['shadow_swings']} strokes swung",
                                      len(swung) >= PLAY_PASS["shadow_swings"])
        ok = stop_ok(stop_row) and stop_row["settle_s"] is not None and stop_row["settle_s"] <= prof.speed_caps.stop_pass_s
        lines["stop: word mid-swing"] = line(stop_row, f"the arm moving (> {STOP_MOVING_RAD_S} rad/s) at the word, then "
                                             f"stopped and holding <= {prof.speed_caps.stop_pass_s} s after it (the stop "
                                             "test's bar; a still arm tests nothing: run the stage again)", ok)
    if rig.twin_mode and mode != "shadow":
        from roplay.rally.metrics import ball_rows

        balls = ball_rows(rig.tw.truths, float(rally.zones["middle"][1]))
        got = sum(bool(b["returned"]) for b in balls)
        extra["twin_balls"] = {"balls": len(balls), "returned": got}
    if mode == "returns":
        got = extra["twin_balls"]["returned"] if rig.twin_mode else sum(bool((r["verdict"] or {}).get("landed")) for r in rows)
        fair = len(rows) if rig.twin_mode else sum((r["verdict"] or {}).get("landed") is not None for r in rows)
        lines["returns"] = line(f"{got}/{fair} landed on the person's half", f">= {PLAY_PASS['returns']} of >= "
                                f"{RETURNS_FEEDS} fair feeds", got >= PLAY_PASS["returns"] and fair >= min(RETURNS_FEEDS, n))
    if mode == "rally":
        best = max([(r["verdict"] or {}).get("hits", r["hits"]) if not rig.twin_mode else r["hits"] for r in rows] or [0])
        lines["rally_hits"] = line(f"best rally {best} robot hits", f">= {PLAY_PASS['rally_hits']} in one rally",
                                   best >= PLAY_PASS["rally_hits"])
    pj = worker.stats.summary()  # every job's wall time (plans, re-plans, re-aims), in the worker
    budget_ms = a.plan_budget * 1e3
    if a.plan_budget_update is None:
        ok_ms = pj.get("jobs", 0) > 0 and pj["p90"] <= budget_ms
        need = f"p90 <= {budget_ms:.0f} ms (the plan budget, --plan-budget: a job over it is dropped)"
    else:  # each kind against its own budget
        bk = pj.get("by_kind", {})
        bud = {"plan": budget_ms, "update": a.plan_budget_update * 1e3}
        ok_ms = pj.get("jobs", 0) > 0 and all(bk[k]["p90"] <= bud[k] for k in bk if k in bud)
        need = f"p90 per kind <= its budget (first plan {bud['plan']:.0f} ms, re-plan / re-aim {bud['update']:.0f} ms)"
    lines["plan_ms_p90"] = line({k: pj.get(k) for k in ("jobs", "p50", "p90", "max", "late", "by_kind")}, need, ok_ms)
    lines.update(clearance_lines(clear))
    lines["robot_receipt"] = receipt_line(rig)
    if hasattr(rally.tracker, "learner"):
        lines["bounce_learn"] = line(rally.tracker.learner.report(), "informational (the session's bounces: table_e0 "
                                     "for the predictor, the residual ball height)", True)
    return report(d, lines, extra)


# --- take (12-15): the person hands the paddle over; the robot grips it and checks the grip itself ------------------
TAKE_PASS = {"robot_time_s": 30.0}  # the user's budget for the whole take (robot time; a person's waits not counted)
TAKE_TRIES = 3  # wrong grips the take offers to open and retry before it ends
CONFIRM_WORDS = ("", "ok", "okay", "y", "yes", "go")
DECLINE_WORDS = ("q", "n", "no", "quit")
CLEAR_TIMEOUT_S = 30.0  # the person must step back past the watch distance within this (wait_clear's)


def confirm(msg: str, auto: bool, rig, twin_answer: str = "ok") -> str:
    """'ok' only on an explicit Enter / typed ok; 'no' on q / n; 'stop' on a stop word or a closed motion gate (console
    STOP / PAUSE): the caller then opens nothing and moves nothing. Never times out into a yes."""
    import queue

    from roplay.rally.routine import heard_stop

    print(f"\n>>> {msg}", flush=True)
    if auto:
        print(f"    (twin: {twin_answer!r})")
        return twin_answer
    s = stdin()
    s.stop_t = None
    print("    Enter or `ok` = yes, n = no, `stop` = stop: ", end="", flush=True)
    while True:
        if s.stop_t is not None or rig.gate_state() is not None:
            return "stop"
        try:
            ln = s.q.get(timeout=0.1).strip().lower()
        except queue.Empty:
            continue
        if heard_stop(ln):
            return "stop"
        if ln in CONFIRM_WORDS:
            return "ok"
        if ln in DECLINE_WORDS:
            return "no"
        print("    (Enter / ok, n, or stop): ", end="", flush=True)


class TakeKit:
    """What the take needs besides the rally rig: the rally arm's gripper (ParallelGripper on RealG2; on the twin, on a
    SleeveHand that stalls where the case's sleeve is), the wrist camera (GDK frame; twin render) and the estimator."""

    def __init__(self, rig, rally, a):
        from roplay.embodiment.end_effector import ParallelGripper
        from roplay.rally import handover as H

        self.H, self.rig, self.rally, self.cfg = H, rig, rally, rally.cfg
        prof = rally.kin.profile
        self.tool = prof.arms[self.cfg.arm].end_effector
        spec = prof.end_effectors[self.tool]
        self.case = getattr(a, "twin_case", "seated")
        self.render = None
        body_q = {n: v for n, v in rig.sensors.joints().items() if n not in rally.names}
        try:  # the twin's camera; on the robot only its finger mask (needs GL: without it, no mask)
            self.render = H.WristRender(prof, self.cfg, body_q)
        except Exception as e:  # noqa: BLE001 -- RenderUnavailable on a robot without EGL
            if rig.twin_mode:
                raise
            print(f"  (no twin render for the finger mask: {e})")
        if rig.twin_mode:
            section, delta, seen = H.TWIN_CASES[self.case]
            self.hand_robot = H.SleeveHand(prof, self.tool, None, seed=a.seed, start_width=0.0)
            self.twin_section, self.twin_delta, self.twin_seen = H.section_extra(section), dict(delta), seen
            rng = np.random.default_rng(a.seed)
            if a.twin_mount_err:  # the camera mount's calibration error (the twin study's spread)
                self.render.set_mount_error(rng.normal(0, 0.001, 3), rng.normal(0, 0.5, 3))
            self.rng = rng
        else:
            self.hand_robot = rig.arm
        self.hand = ParallelGripper(self.hand_robot, self.tool, spec)
        self.est = None
        self.blade_hsv = H.BLADE_HSV if not a.blade_hsv else tuple(tuple(int(x) for x in b.split(",")) for b in a.blade_hsv.split(";"))
        self._cam = None

    def hand_time(self) -> float:
        return self.hand_robot.t if self.rig.twin_mode else 0.0  # the robot's gripper time is wall time (in the stage's)

    def person_inserts(self) -> None:
        """Twin: the person pushes the sleeve in (the case's section between the fingers, the paddle at its delta)."""
        if self.rig.twin_mode:
            self.hand_robot.extra = self.twin_section
            self.render.set_paddle(self.twin_delta)
            self.render.show_paddle(self.twin_seen)

    def person_removes(self) -> None:
        if self.rig.twin_mode:
            self.hand_robot.extra = None
            self.render.show_paddle(False)

    def frame(self) -> np.ndarray:
        """One wrist colour frame (RGB) of the rally arm's camera."""
        q = dict(zip(self.rally.names, self.rig.arm.joint_positions(self.rally.names)))
        if self.rig.twin_mode:
            from roplay.sim.sensors import noisy_color

            return noisy_color(self.render.render(q), 1.0, np.ones(3), self.rng)
        import cv2

        g = self.rig.g
        ct = g.CameraType.kHandRightColor if self.cfg.arm == "right" else g.CameraType.kHandLeftColor
        if self._cam is None:
            self._cam = g.Camera([ct])
        for _ in range(30):  # the first frames take a moment
            im = self._cam.get_latest_image(ct, 2000)
            if im is not None:
                break
            time.sleep(0.1)
        if im is None:
            raise RuntimeError("no wrist camera frame")
        buf = np.frombuffer(bytes(im.data), np.uint8)
        if buf.size == im.height * im.width * 3:
            return buf.reshape(im.height, im.width, 3).copy()
        return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    def estimator(self):
        if self.est is None:
            q = dict(zip(self.rally.names, self.rig.arm.joint_positions(self.rally.names)))
            fm = self.render.finger_mask(q) if self.render is not None else None
            self.est = self.H.PoseEstimator(self.rally.kin, finger_mask=fm, blade_hsv=self.blade_hsv)
        return self.est


def cmd_take(a) -> int:
    """The person hands the paddle over (roplay.rally.handover): the rally arm glides to the offer pose at the cap (the
    rally's guarded glide: motion gate, dead-man, the gate's checks, held while anyone is within the watch distance),
    opens to the sleeve's width + a margin; the person pushes the sleeve in; the hand closes ONLY on an explicit
    confirm; the width reading, then the wrist camera, check the grip against the model (in place of the tape); a wrong
    grip is said and the hand opens on confirm; once the person has stepped back, a small slow wiggle checks the hold;
    then the arm glides back to where it started. `--release`: the arm glides to the offer and opens on confirm."""
    import cv2

    from roplay.robot.interface import Interrupted

    posture = None
    if twin_rehearsal(a):  # 12-17 pp9: the twin in the stance, as the robot is after `stance` (the morning's order)
        from roplay.embodiment.profile import load_profile

        posture = stance_target(load_profile("agibot_g2_omnipicker"), session_path(a.session))
    d, rig, rally, ws, _, lines, clear = build_motion_rig(a, "take" if not a.release else "take_release", with_ball=False,
                                                          twin_posture=posture)
    if rally is None:
        return report(d, lines, {})
    watch, sense = ws
    if not rig.twin_mode:
        stdin().rally = rally  # a typed `stop` holds the arm
    kit = TakeKit(rig, rally, a)
    H = kit.H
    log, robot_s, timing = [], {}, {}
    q_start = rally._q_cmd()

    def clock(key, t0, hand0=0.0):
        robot_s[key] = round(robot_s.get(key, 0.0) + rig.now() - t0 + kit.hand_time() - hand0, 2)

    def glide_to(q_t, what) -> str:
        path, refusal = rally.route_to(q_t, what)
        if refusal is not None:
            log.append((what, "refused", refusal.detail))
            print(f"  {what}: refused by the gate ({refusal.detail})")
            return "refused"
        t0 = rig.now()
        try:
            rally.glide(path)
            rig.arm.end_servo()  # the stream ends with the glide: the take then waits (the twin's watchdog counts gaps)
        except Interrupted as e:
            log.append((what, "stopped", str(e)))
            print(f"  {what}: STOPPED ({e}); the arm holds")
            return "stopped"
        finally:
            clock(what, t0)
        print(f"  {what}: done in {rig.now() - t0:.1f} s")
        return "done"

    def open_hand(what) -> bool:
        if rig.gate_state() is not None:  # console STOP / PAUSE: nothing opens
            print(f"  {what}: the motion gate is closed ({rig.gate_state()}): the hand stays as it is")
            return False
        t0, h0 = rig.now(), kit.hand_time()
        kit.hand.open_to(H.open_width())
        kit.hand._settled_width()
        clock(what, t0, h0)
        return True

    def check(label) -> tuple:
        frame = kit.frame()
        t0 = time.perf_counter()
        est = kit.estimator().estimate(frame)
        timing[f"{label}_estimate_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
        robot_s[label] = round(robot_s.get(label, 0.0) + timing[f"{label}_estimate_ms"] / 1e3, 2)
        cv2.imwrite(str(d / f"{label}_wrist.jpg"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))  # (run dir, never the repo)
        cv2.imwrite(str(d / f"{label}_overlay.jpg"), cv2.cvtColor(kit.estimator().overlay(frame, est["delta"]), cv2.COLOR_RGB2BGR))
        return est

    ok, q_offer, problems = H.offer_pose(rally.kin, q_start)
    lines["offer_pose"] = line(problems or "solved", "the IK solves the offer (limits, 1 cm body gap with the paddle)", ok)
    g = rally.gate.pose(q_offer) if ok else None
    if g is not None:
        lines["offer_gate"] = line(g.detail or f"table clearance {g.table_clearance:.2f} m", "the rally gate passes the offer", g.ok)
    ended, result = None, {}
    try:
        if not ok or not g.ok:
            raise RuntimeError("no offer pose")
        if ask(f"OFFER: the {rally.cfg.arm} arm glides to the handover pose at {rally.vel} rad/s. Nobody within "
               f"{rally.cfg.person_reach_m:.1f} m of it.", a.yes) == "q":
            raise KeyboardInterrupt
        if glide_to(q_offer, "glide to the offer") != "done":
            raise RuntimeError("the glide to the offer didn't finish")
        if a.release:
            result["release"] = release(a, rig, kit, open_hand, sense, watch)
        else:
            result = take_loop(a, rig, rally, kit, H, open_hand, check, sense, watch, log, robot_s)
        if result.get("back", True) and ask("BACK: the arm glides back to where it started", a.yes) != "q":
            if not wait_clear(rig, watch, sense, rally.cfg.person_reach_m, CLEAR_TIMEOUT_S):
                raise RuntimeError("the person watch didn't clear: the arm stays")
            path, refusal = rally.route_home(q_start)
            if refusal is None:
                t0 = rig.now()
                rally.glide(path)
                rig.arm.end_servo()
                timing["back_s"] = round(rig.now() - t0, 2)  # reported apart: the next stage may start from the offer
    except KeyboardInterrupt:
        ended = "quit by the operator"
    except Exception as e:  # noqa: BLE001 -- MotionStopped (STOP), SafetyViolation, the stage's own: the arm holds
        ended = f"{type(e).__name__}: {e}"
        print(f"  ended: {ended}")
    finally:
        sense.stop()
    if a.release:
        r = result.get("release", "not run")
        lines["released"] = line(r, "opened on the person's confirm", r == "opened")
    else:
        for k in ("width_gate", "pose_gate", "hold_check"):
            v = result.get(k)
            lines[k] = line(v.say if v else "not run", {"width_gate": f"closed to {H.CLOSE_TARGET_RAD} rad: stopped short of it, "
                            f"effort >= {H.EFFORT_MIN_SHARE * H.HELD_EFFORT:.1f} (robot 12-15); with --held-angle, within "
                            f"{H.ANGLE_TOL_RAD:.3f} rad of it", "pose_gate": f"blade twist <= "
                            f"{H.TWIST_BAR_DEG:.0f} deg, tilt <= {H.TILT_BAR_DEG:.0f} deg of the model (along-handle / flap reported)",
                            "hold_check": f"twist / tilt after the wiggle within {H.HOLD_ANGLE_BAR_DEG} deg of before"}[k],
                            bool(v and v.ok))
    total = round(sum(robot_s.values()), 1)
    lines["robot_time_s"] = line({"total": total, **robot_s}, f"<= {TAKE_PASS['robot_time_s']:.0f} s (a person's waits not "
                                 "counted; the way back apart)", total <= TAKE_PASS["robot_time_s"])
    lines["no_faults"] = line(ended or 0, "the stage ended normally", ended is None)
    lines["robot_receipt"] = receipt_line(rig)
    return report(d, lines, {"log": log, "timing": timing, "twin_case": kit.case if rig.twin_mode else None,
                             "verdicts": {k: (v.__dict__ if hasattr(v, "__dict__") else v) for k, v in result.items()},
                             "sense_errors": sense.errors[:10]})


def take_loop(a, rig, rally, kit, H, open_hand, check, sense, watch, log, robot_s) -> dict:
    """Open, wait for the insert, close on confirm, the two gates, the hold check; up to TAKE_TRIES wrong grips."""
    out: dict = {}
    for k in range(TAKE_TRIES):
        if not open_hand(f"open to {H.open_width() * 1e3:.0f} mm"):
            out["back"] = False
            return out
        speak("Please hand me the paddle: push the sleeve into my hand to its stop, fingers on its flat panels, then "
              "say ok.")
        if rig.twin_mode:
            rig.sensors.person_xy = PERSON_AT_HAND  # the person at the hand: only the gripper may act now
        kit.person_inserts()
        ans = confirm("CLOSE the hand on the sleeve?", rig.twin_mode, rig)
        if ans != "ok":
            log.append(("close", ans))
            print(f"  {'stopped' if ans == 'stop' else 'not confirmed'}: the hand stays open, the arm holds")
            out["back"] = False  # the person may still be at the hand: nothing moves
            return out
        t0, h0 = rig.now(), kit.hand_time()
        angle, effort = H.close_sleeve(kit.hand)
        robot_s["close"] = round(robot_s.get("close", 0.0) + rig.now() - t0 + kit.hand_time() - h0, 2)
        held = a.held_angle if a.held_angle is not None else (H.TWIN_HELD_ANGLE_RAD if rig.twin_mode else None)
        out["width_gate"] = wv = H.width_verdict(angle, effort, held)
        out["pose_gate"] = pv = H.pose_verdict(check(f"try{k + 1}"))
        log.append(("try", k + 1, wv.detail, pv.detail.get("est")))
        bad = [v for v in (wv, pv) if not v.ok]
        if not bad:
            speak(f"Got it. {pv.say} Please step back.")
            break
        speak(" ".join(v.say for v in bad) + " Shall I open my hand?")
        if confirm("OPEN the hand (the grip is wrong)?", rig.twin_mode, rig) != "ok":
            print("  not opened: the hand keeps the paddle; the arm holds")
            out["back"] = False
            return out
        open_hand("open (wrong grip)")
        kit.person_removes()
        if rig.twin_mode:  # the twin's person corrects the grip on the next try
            kit.twin_section, kit.twin_delta, kit.twin_seen = H.section_extra("seated"), {}, True
    else:
        out["back"] = False
        return out
    # the hold check: the person steps back first; the arm stays still until the watch reads clear
    if rig.twin_mode:
        rig.after(PERSON_STEP_BACK_S, lambda: setattr(rig.sensors, "person_xy", None))
    if not wait_clear(rig, watch, sense, rally.cfg.person_reach_m, CLEAR_TIMEOUT_S):
        raise RuntimeError("the person watch didn't clear within 30 s: no wiggle")
    before = out["pose_gate"].detail["est"]
    q = rally._q_cmd()
    path = H.wiggle_path(q, H.wiggle_joints(rally.kin), rally.kin.profile)
    if not path:
        out["hold_check"] = H.Verdict(False, "my wrist is too near its limits here to wiggle the paddle")
        return out
    for p in path:  # the wiggle's poses through the rally gate first
        r = rally.gate.path(q, p)
        if not r.ok:
            out["hold_check"] = H.Verdict(False, f"the wiggle would break the gate: {r.detail}")
            return out
    t0 = rig.now()
    rally.glide(path)
    rig.arm.end_servo()
    robot_s["wiggle"] = round(rig.now() - t0, 2)
    if rig.twin_mode and a.twin_slip_deg:  # the twin study: the paddle turned in the fingers during the wiggle
        kit.render.set_paddle({**kit.twin_delta, "flap_deg": kit.twin_delta.get("flap_deg", 0.0) + a.twin_slip_deg})
    out["hold_check"] = H.hold_verdict(before, check("hold"))
    speak(out["hold_check"].say)
    return out


PERSON_AT_HAND = (-1.9, -0.9)  # twin: a person point at the robot's right side (glide's own person test spot)
PERSON_STEP_BACK_S = 2.0  # twin: the person steps back this long after "step back"


def release(a, rig, kit, open_hand, sense, watch) -> str:
    speak("Here is the paddle: hold it, then say ok and I'll open my hand.")
    if rig.twin_mode:
        rig.sensors.person_xy = PERSON_AT_HAND
    ans = confirm("OPEN the hand (the person holds the paddle)?", rig.twin_mode, rig)
    if ans != "ok":
        print(f"  {'stopped' if ans == 'stop' else 'not confirmed'}: the hand keeps the paddle")
        return ans
    if not open_hand("open (hand back)"):
        return "gate closed"
    kit.person_removes()
    if rig.twin_mode:
        rig.after(PERSON_STEP_BACK_S, lambda: setattr(rig.sensors, "person_xy", None))
    return "opened"


def cmd_ballcheck(a) -> int:
    """12-18 (pp9-bounce), no motion: balls at rest on the robot's half (near-left, near-centre, near-right), seen by
    the head stereo, against the session's table plane (roplay.rally.ball_check). Pass: every spot within 1.5 cm of
    the table after the session's correction (their median, bounded +-5 cm), saved beside the session file
    (ballcheck.json): the play stages move the ball's frame by it. Run it after `stance` (the head where it plays)."""
    from roplay.rally import ball_check as bc
    from roplay.rally.robot_rig import head_pose_table
    from roplay.rally.stereo import StereoRig
    from roplay.rally.table_setup import session_table

    d = out_dir("ballcheck")
    sp = session_path(a.session)
    if sp is None or session_table(sp) is None:
        return report(d, {"session": line("no session table", "--session latest (run `setup` first)", False)}, {})
    rig = Rig(a.twin, arm=False, twin_posture=twin_body(a), twin_place=twin_place(a))
    table = session_table(sp)
    joints = rig.sensors.joints()
    T = head_pose_table(joints, table)
    if rig.twin_mode:
        from roplay.rally.stereo_sim import StereoRenderer, jpeg, sim_rig

        srig = sim_rig()
        ren = StereoRenderer(rig.tw.scene, srig, rig.tw.head_pose_table(), person=False)
        T = bc.shifted(T, -float(a.twin_ball_dz))  # a stereo-vs-table error the twin is told to have (+: reads high)

        def grab(spot_xy):
            rig.tw.scene.launch([spot_xy[0], spot_xy[1], bc.BALL_R + 0.002], [0.0, 0.0, 0.0])
            for _ in range(30):
                rig.tw.scene.step(0.01)
            return [tuple(jpeg(x) for x in ren.render()) for _ in range(a.frames)]
    else:
        from roplay.rally import stereo_refine as sr

        srig = StereoRig.from_calib(latest_calib(rig))
        g = rig.g
        cam = g.Camera([g.CameraType.kHeadStereoLeft, g.CameraType.kHeadStereoRight])

        def grab(spot_xy):
            return sr.grab_pairs(cam, g, n=a.frames, gap_s=0.05)
    T_cam = T @ srig.left.T_head
    spots, lines = {}, {}
    sides = {"near-left": "the robot's LEFT", "near-centre": "the centre line", "near-right": "the robot's RIGHT"}
    for name, xy in bc.SPOTS:
        msg = (f"BALLCHECK {name}: put a ball AT REST on the table ~70 cm in from the robot's end line, on "
               f"{sides[name]} (table y {xy[1]:+.2f} m), the previous ball off the table; hands out of view, then Enter")
        if ask(msg, a.yes) == "q":
            break
        p, n, spread = bc.locate_still(srig, T_cam, grab(xy), near=xy)
        spots[name] = p
        val = None if p is None else {"pos_m": [round(float(v), 3) for v in p], "frames": n,
                                      "dz_cm": round(float(p[2] - bc.BALL_R) * 100, 1), "spread_cm": round(spread * 100, 1)}
        lines[f"spot_{name}"] = line(val, f"the ball found in >= {bc.MIN_FRAMES} of {a.frames} pairs", p is not None)
        print(f"  {name}: " + ("not found" if p is None else
                               f"centre {np.round(p, 3)}, dz {(p[2] - bc.BALL_R) * 100:+.1f} cm"), flush=True)
    for name, _ in bc.SPOTS:
        spots.setdefault(name, None)
    sm = bc.summarize(spots)
    raw = sm.get("raw_m")
    lines["ball_vs_table"] = line({"raw_dz_cm": None if raw is None else round(raw * 100, 2),
                                   "correction_cm": round(sm["correction_m"] * 100, 2),
                                   "residual_cm": {k: None if v is None else round(v * 100, 2)
                                                   for k, v in sm["residual_m"].items()},
                                   "why": sm.get("why")},
                                  f"every spot within {bc.PASS_DZ_M * 100:.1f} cm after the correction "
                                  f"(|correction| <= {bc.MAX_DZ_M * 100:.0f} cm)", sm["ok"])
    out = bc.save(sp, sm, spots)
    used = sm["correction_m"] * 100 if sm["ok"] else 0.0
    print(f"  saved {out}: the play stages use {used:+.1f} cm", flush=True)
    return report(d, lines, {"session": str(sp), "saved": str(out),
                             "head_joints": {k: v for k, v in joints.items() if "_head_" in k}})


def cmd_points(a) -> int:
    """P5 (Mac or Thor): every logged point of a run -> points_analysis.json (arm lag, ball pipeline, outcomes)."""
    from roplay.rally.point_log import analyse

    out = analyse(a.run)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    return 0


def add_twin_place(p) -> None:
    """12-17 pp9: the morning rehearsal's placement for the stages after `setup` (default: each stage's venue stand)."""
    p.add_argument("--twin-standoff", type=float, default=None, help="--twin: where the twin robot was wheeled (m behind "
                   "the end line), as `setup --twin-standoff`; given, the twin reads --session as the robot does")
    p.add_argument("--twin-y", type=float, default=0.30, help="--twin (with --twin-standoff): m left of the centre line")
    p.add_argument("--twin-yaw-deg", type=float, default=0.0, help="--twin (with --twin-standoff): turned (deg, + = left)")
    p.add_argument("--twin-body", choices=["twin", "real"], default="twin", help="--twin: start in the twin's default "
                   "posture or the real robot's pre-stance body (REAL_BODY_1217)")


def _twin_place_args(p) -> None:
    p.add_argument("--twin-standoff", type=float, default=0.95, help="--twin: where the twin robot was wheeled (m behind the end line)")
    p.add_argument("--twin-y", type=float, default=0.05, help="--twin: m left of the centre line")
    p.add_argument("--twin-yaw-deg", type=float, default=-8.0, help="--twin: turned (deg, + = left)")
    p.add_argument("--twin-head-bias-deg", type=float, default=0.0, help="--twin: the head depth rendered this far "
                   "off the head joint read (a head kinematic / mount error the model doesn't know). A 1 deg roll "
                   "gives 12-17 robot 1's signature: near end ~0.5 cm, tilt ~1 deg, corner mean 2-3 cm between head poses")
    p.add_argument("--twin-head-bias-joint", choices=["roll", "pitch", "yaw"], default="roll",
                   help="--twin: the head joint --twin-head-bias-deg is on")
    p.add_argument("--twin-body", choices=["twin", "real"], default="twin", help="--twin: the twin's default "
                   "posture or the real robot's pre-stance body (REAL_BODY_1217)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "sensors", "setup", "paddle", "glide", "zone"):
        p = sub.add_parser(name)
        if name in ("glide", "zone"):
            p.add_argument("--session", default=None, help="the setup's session file (or 'latest') in place of this stage's own table fit (that fit then checks it held)")
        if name == "setup":
            _twin_place_args(p)
            p.add_argument("--nudge", action="store_true", help="(pp6, opt-in) drive the last few cm / deg into the spot "
                           "itself: measure, nudge, re-measure (roplay.rally.table_nudge; refuses past 10 cm / 5 deg)")
            p.add_argument("--nudge-rounds", type=int, default=3, help="--nudge: nudges at most")
            p.add_argument("--twin-twist-gain", type=float, default=1.22, help="--twin --nudge: the base drives this x "
                           "the command (12-15: the vendor move overshot 22 %%)")
        p.add_argument("--twin", action="store_true", help="rehearse on the twin (Mac): no robot, no GDK")
        p.add_argument("--yes", action="store_true", help="don't wait for Enter between steps")
        if name == "sensors":
            p.add_argument("--secs-clear", type=float, default=60.0)
            p.add_argument("--secs-walk", type=float, default=20.0)
            p.add_argument("--record-watch", action="store_true", help="also record the watch's inputs (head depth, "
                           "both LiDARs, joints) during the phases, beside the stereo pairs: <out>/watchrec "
                           "(roplay.rally.watch_replay format; read-only, ~15 MB/s)")
        if name == "zone":
            p.add_argument("--points", type=int, default=20)
    from roplay.rally.plan_async import THOR_PLAN_BUDGET_S
    from roplay.rally.plan_pool import POOL_PROCS
    from roplay.rally.robot_rig import CAPTURE_S
    from roplay.rally.robot_play import ACC_RAD_S2 as P_ACC, MORNING_CAP_RAD_S, MAX_HITS

    p = sub.add_parser("stance")  # 12-14: the twin base's body posture, before R3
    p.add_argument("--session", default=None, help="the setup's session file or 'latest' (its posture for the table height)")
    p.add_argument("--twin", action="store_true", help="rehearse on the twin: no robot, no GDK")
    p.add_argument("--yes", action="store_true", help="don't wait for Enter between steps")
    _twin_place_args(p)
    p.add_argument("--twin-table-move", type=float, default=0.0, help="--twin: the table moved this far since the setup "
                   "(m along its length, + = away from the robot)")

    for name in ("shadow", "returns", "rally"):  # 12-14: R3-R5 at speed (the real path)
        p = sub.add_parser(name)
        p.add_argument("--cap", type=float, default=MORNING_CAP_RAD_S, help="rad/s; refused above the stop-test evidence and speed_caps.rally_top_rad_s (2.0, user 12-17)")
        p.add_argument("--session", default="latest", help="the setup's session file or 'latest' (the robot needs it: the "
                       "table is calibrated before the stance)")
        p.add_argument("--points", type=int, default=0, help="points (0: shadow 10, returns 10, rally 10)")
        p.add_argument("--max-hits", type=int, default=MAX_HITS, help="rally: stop a rally after this many robot hits")
        p.add_argument("--ready", default=None, help="ready pose file (default: run 8's grip B sleeve cap-1.5 pick)")
        p.add_argument("--ball-params", default=None, help="BallParams JSON (rally_calibrate); default: the published defaults")
        p.add_argument("--contact-check", choices=["required", "watch"], default="required",
                       help="required: the vendor's contact detection must read on at MEDIUM+; watch: only the trip watch "
                            "(as picks) -- the user's call after an R3 false trip")
        p.add_argument("--seed", type=int, default=2, help="twin seed / the shadow's software feeds")
        p.add_argument("--twin-feed", choices=["hand", "table"], default="hand", help="--twin returns / rally: the "
                       "feeder as the morning's (gentle hand feeds around the ready blade, from behind the far end line) "
                       "or the scorecard twin's (across the centre line)")
        p.add_argument("--twin-feed-speeds", default=TWIN_FEED_SPEEDS, help="--twin-feed hand: m/s at the bat (lo,hi)")
        p.add_argument("--build-only", action="store_true", help="build (or load) the swing library for this session's "
                       "table and the body it stands in now, then stop: nothing moves (run it right after `stance`)")
        p.add_argument("--shadow-aim", choices=["ready", "table"], default="ready", help="shadow: feeds around the ready "
                       "blade (what the arm reaches where it stands) or across the table's centre line (12-14)")
        p.add_argument("--shadow-speeds", default=SHADOW_SPEEDS, help="shadow --shadow-aim ready: feed speed range m/s")
        p.add_argument("--shadow-dx", default=SHADOW_DX, help="shadow --shadow-aim ready: m along the table from the ready "
                       "blade the feed passes at its height (lo,hi)")
        p.add_argument("--shadow-spread", type=float, default=SHADOW_SPREAD, help="shadow --shadow-aim ready: +- m across")
        p.add_argument("--shadow-z", type=float, default=None, help="shadow --shadow-aim ready: height over the top the "
                       "feed passes at (default: the ready blade's)")
        p.add_argument("--twin-link", type=float, default=None, help="--twin: the link limit (m/s) to emulate "
                       "(default: the profile's operator_link_speed_m_s, as the robot)")
        p.add_argument("--plan-budget", type=float, default=THOR_PLAN_BUDGET_S, help="s: a plan / re-plan / re-aim is "
                       "applied this long after it was asked, if it was done by then (roplay.rally.plan_async; default the "
                       "Thor's 3-process plan p90 81 ms rounded up (12-22: was 0.05, under it); set it to the R3 "
                       "shadow's plan_ms p90 on this machine; the twin's cost per budget is in the runbook)")
        p.add_argument("--twin-plan-delay", default=None, help="--twin (wall mode): charge each plan job another "
                       "machine's time instead of this one's: 'lo,hi' ms uniform (the Thor: 65,80), '+ms' added, 'x<k>' "
                       "scaled (roplay.rally.plan_async.PlanDelay); a job charged over --plan-budget is dropped")
        p.add_argument("--acc", type=float, default=P_ACC, help="rad/s^2: the strokes' plan acceleration (default the "
                       "vendor arm model's 17.4; up to 22, what the vendor's own gestures run: the twin returns more)")
        p.add_argument("--plan-budget-update", type=float, default=None, help="s: the re-plan / re-aim jobs' budget when "
                       "it differs from --plan-budget (the first plan's)")
        p.add_argument("--plan-procs", type=int, default=POOL_PROCS, help="planner processes (roplay.rally.plan_pool; "
                       "the Thor's free cores); 0 = plan in the worker thread alone (the same plans, slower)")
        p.add_argument("--twin-charge-latency", action="store_true", help="--twin diagnostic: charge the plan budget "
                       "in simulated time as the scorecard twin does (no wall-clock drop): what the path returns if "
                       "planning fit its budget")
        p.add_argument("--twin-no-stance", action="store_true", help="--twin: start in the default posture (as if "
                       "`stance` hadn't run) instead of the stance")
        p.add_argument("--residual", default=None, help="(12-14, opt-in) a learned stroke residual .npz "
                       "(docs/research/ping_pong_learned_1214/residual_ppo_1214.npz); default off: the planner alone")
        p.add_argument("--residual-scope", choices=["final", "accepted", "all"], default="final", help="with --residual: once per "
                       "plan on the planner's accepted plan (final, the cheapest), on every stroke it built (accepted) or on "
                       "every build try (all)")
        add_twin_place(p)
        p.add_argument("--twin", action="store_true", help="rehearse on the twin: no robot, no GDK")
        p.add_argument("--yes", action="store_true", help="don't wait for Enter between steps")
    p = sub.add_parser("budget")  # 12-16: the CPU budget, everything at once (no motion)
    p.add_argument("--secs", type=float, default=30.0, help="s per window")
    p.add_argument("--plan-procs", default=str(POOL_PROCS), help="planner pool sizes, one window each (e.g. 1,2,3; 0 = "
                   "the worker thread alone)")
    p.add_argument("--plan-budget", type=float, default=THOR_PLAN_BUDGET_S, help="s: the plan bar (play's --plan-budget)")
    p.add_argument("--no-plan", action="store_true", help="sensors only (no plan jobs)")
    p.add_argument("--loop-rt", default="0,1", help="pp7: the control process on its own core, the children on the "
                   "others (roplay.rally.loop_rt; play with ROPLAY_LOOP_RT=auto): 0 (the 12-16 state), 1, or 0,1 (the A/B: "
                   "a window each)")
    p.add_argument("--job-stage", default="shadow", choices=["shadow", "returns", "rally"], help="the twin dry run the "
                   "plan jobs are recorded from")
    p.add_argument("--job-points", type=int, default=3)
    p.add_argument("--keep-s", type=float, default=WATCH_KEEP_S, help="the watch's keep_s (default: each source's own, "
                   "roplay.rally.watch_timing)")
    p.add_argument("--capture-s", type=float, default=CAPTURE_S, help="s of the empty-scene capture in the watch process "
                   "before the windows (nobody near; the play stages' mask)")
    p.add_argument("--watch-hz", type=float, default=None, help="cap each watch source at this many frames/s "
                   "(sense_procs.Throttled; default: every frame) -- what a cap would free")
    p.add_argument("--session", default=None, help="the setup's session (its table) instead of a head depth fit")
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--replay-watch", default=None, help="the Mac: a watchrec recording dir in place of the GDK")
    p.add_argument("--replay-stereo", default=None, help="the Mac: a stereo recording dir (a sensors run's stereo/)")
    p.add_argument("--yes", action="store_true")
    p = sub.add_parser("take")  # 12-15: the person hands the paddle over; the robot grips it and checks the grip
    p.add_argument("--release", action="store_true", help="hand the paddle back: glide to the offer, open on confirm")
    p.add_argument("--session", default=None, help="the setup's session file (or 'latest') in place of this stage's own table fit")
    p.add_argument("--blade-hsv", default=None, help="the blade's colour on the wrist image, 'h,s,v;h,s,v;h,s,v;h,s,v' "
                   "(two OpenCV HSV bands, lo/hi each); default handover.BLADE_HSV (red rubber)")
    from roplay.rally.handover import TWIN_CASES

    p.add_argument("--held-angle", type=float, default=None, help="the gripper angle (rad) a seated sleeve settles "
                   "at with the take's close (runbook T1 logs it as angle_rad); given, the width gate checks it too")
    p.add_argument("--twin-case", choices=sorted(TWIN_CASES), default="seated", help="--twin: how the person inserts the paddle")
    p.add_argument("--twin-mount-err", action="store_true", help="--twin: the wrist camera off its mount (1 mm / 0.5 deg sigma)")
    p.add_argument("--twin-slip-deg", type=float, default=0.0, help="--twin: the paddle turns this much in the fingers during the wiggle")
    p.add_argument("--seed", type=int, default=2)
    add_twin_place(p)
    p.add_argument("--twin", action="store_true", help="rehearse on the twin: no robot, no GDK")
    p.add_argument("--yes", action="store_true", help="don't wait for Enter between steps (the close and open confirms still ask)")
    p = sub.add_parser("ballcheck")  # 12-18 (pp9-bounce): balls at rest vs the table, no motion
    p.add_argument("--session", default="latest", help="the setup's session file or 'latest' (its table; the correction "
                   "is saved beside it)")
    p.add_argument("--frames", type=int, default=8, help="stereo pairs per spot")
    p.add_argument("--twin", action="store_true", help="rehearse on the twin: no robot, no GDK")
    p.add_argument("--yes", action="store_true", help="don't wait for Enter between spots")
    p.add_argument("--twin-ball-dz", type=float, default=0.0, help="--twin: the stereo reads the ball this much (m) "
                   "high vs the table (a calibration error to rehearse the correction)")
    add_twin_place(p)
    p = sub.add_parser("points")
    p.add_argument("run", help="a shadow / returns / rally run dir: its points/ -> points_analysis.json")
    p = sub.add_parser("analyse")
    p.add_argument("run")
    p.add_argument("--calib", default=None, help="stereo_calib.json (default: the newest *_check run next to RUN)")
    a = ap.parse_args(argv)
    if getattr(a, "twin", False):
        a.yes = True
    from roplay.rally.cpu_budget import _fmt, widen_to_cgroup
    widened = widen_to_cgroup()
    if widened:
        print(f"cpus: {_fmt(widened[0])} -> {_fmt(widened[1])} (all the cores our cgroup allows; children inherit)")
    return {"check": cmd_check, "sensors": cmd_sensors, "setup": cmd_setup, "analyse": cmd_analyse, "paddle": cmd_paddle, "glide": cmd_glide,
            "zone": cmd_zone, "stance": cmd_stance, "budget": cmd_budget, "shadow": cmd_play, "returns": cmd_play, "rally": cmd_play, "points": cmd_points, "take": cmd_take,
            "ballcheck": cmd_ballcheck}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
