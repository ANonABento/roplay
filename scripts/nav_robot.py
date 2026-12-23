"""Navigation on the robot, as stages (docs/nav_robot_session.md is the one-page runbook; plan
docs/research/navigation_plan_1212.md §9 N2-N8, the 12-11 robot-day tests §5). Runs ON the Thor in the voice env;
every stage also rehearses here against the fake vendor GDK (`--fake`), which is how it was tested.

    source roplay/runtime/g2/voice/env.sh                    # on the Thor: GDK + our venv
    python scripts/nav_robot.py status                       # read-only: SLAM, map, task, readiness, budgets (test 0)
    python scripts/nav_robot.py map-start --yes              # start vendor mapping at the taped home (test 1; changes SLAM)
    python scripts/nav_robot.py map-stop  --yes              # stop + save; the new map becomes current
    python scripts/nav_robot.py reloc --tries 5              # relocalise on the home tape, 5/5 (test 2, N2)
    python scripts/nav_robot.py repeat --marks 3 --visits 3  # taped marks: the pose repeats (test 3)
    python scripts/nav_robot.py goto --dist 1.0 --supervised # normal_navi 1 m under the gate (test 4, N3)
    python scripts/nav_robot.py goto --place "drink shelf" --supervised
    python scripts/nav_robot.py places teach NAME | list | tour --supervised   # test 5 (N3: 3 places, reboot, each)
    python scripts/nav_robot.py velmode --speed 0.2          # smart velocity mode: vendor check + kill test (test 7, N7)
    python scripts/nav_robot.py brake --speed 0.3            # box / person, our watch stops it; braking logged (test 6, N4)
    python scripts/nav_robot.py track --secs 120             # person tracker, base still (test 8, N6)
    python scripts/nav_robot.py follow --secs 60             # follow me at <= 0.3 m/s (tests 9-10, N8)
    python scripts/nav_robot.py explore --yes --bound 5      # nav3 E1: frontier exploration while mapping, home, save
    python scripts/nav_robot.py look                         # room-1 T1: the look-around (12 looks, turning on the spot)
                                                             #  -> landmarks.json (suggested places) + objects.json
    python scripts/nav_robot.py look --turns 0 --secs 60     # nav3 L1: step-pad round the room while it looks
    python scripts/nav_robot.py places suggested             # the suggestions on this map (ids, labels, sizes)
    python scripts/nav_robot.py places accept-all            # every suggestion becomes places (or: accept lm2 --as shelf;
                                                             #  reject lm4) -- the console's Places page, typed
    python scripts/nav_robot.py find --item "soda can" --supervised [--forget]  # room-1 T2 / T3: the session's find
    python scripts/nav_robot.py look --fake --room1          # any of these on the room-1 twin (fake vendor + MuJoCo room)
    python scripts/nav_robot.py check                        # nav4: status + watch + tether + localisation, one verdict
    python scripts/nav_robot.py speed --dist 2.0             # nav4 S1: 0.3 m/s for 2 m: map pose vs odometry vs LiDAR
    python scripts/nav_robot.py floor --secs 20              # nav4 D1: the head depth floor watch, base still: near edge, ms
    python scripts/nav_robot.py arrive --place home --supervised  # nav4 A1: stand-off + our final approach near furniture
    ROPLAY_NAV_TIGHT=1 python scripts/nav_robot.py doorway --dist 3 --width 0.80 --supervised  # nav-doorway: the
                                                             # squeeze through a gap / door 1.5 m ahead (+ the foot test)
    python scripts/nav_robot.py person-view --secs 10        # read-only: follow's person at the drive posture (12-16)
    python scripts/nav_robot.py gaze-g0 --cycles 2           # nav-gaze G0: the head's gaze moves, base still (head only)
    python scripts/nav_robot.py gaze-live --secs 60          # nav-gaze live, base still: the real scheduler on the user
    python scripts/nav_robot.py gaze-g1                      # nav-gaze G1: base still, a low box ahead: each floor look sees it
    ROPLAY_NAV_GAZE=1 python scripts/nav_robot.py follow --secs 60   # nav-gaze G2: follow-me with the gaze
    ROPLAY_NAV_GAZE=1 python scripts/nav_robot.py gaze-g3 --dist 1.5 # nav-gaze G3: drive_path with a left turn (looks in)
    python scripts/nav_robot.py pp-spot --supervised         # nav-fix1: take your spot at the ping pong table (find it,
                                                             #  the end away from the person, setup_stand); --end near|far
    python scripts/nav_robot.py pp-spot --fake --pproom 3    #  rehearsal in the bench's ping pong room twin

Output: $ROPLAY_DATA/nav/<time>_<stage>/summary.json (every pass line, the raw GDK answers, the budgets). Exit 0 only
if every line passed. Motion stages need a console page open (the dead-man) and the gate opened with START, or
ROPLAY_NO_DEADMAN=1 with someone at the e-stop; PAUSE / STOP / the e-stop work as everywhere; a typed `stop` + Enter
stops the base. The charger must be out and the arms in the carry pose (checked, refused otherwise).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roplay.runtime.navigation import real_nav, smooth  # noqa: E402
from roplay.runtime.navigation.vendor_nav import LOC_OK  # noqa: E402
from roplay.runtime.navigation.watch import stopping_distance  # noqa: E402
from roplay.runtime.navigation.base_limits import (ARRIVE_POS, ARRIVE_YAW, PED_RESUME, PED_STOP, SMART_TIMEOUT_S,  # noqa: E402
                                                   VENDOR_BRAKE, Limits)

G2 = ROOT / "roplay" / "runtime" / "g2"
DATA = Path(os.environ.get(real_nav.DATA_ENV, real_nav.DATA_DEFAULT))

# pass lines (docs/nav_robot_session.md quotes these)
PASS = {
    "pose_poll_ms_p95": 20.0,      # one get_curr_pose + get_odom_info (a DDS round trip each; 10 Hz -> 20 % of the period)
    "watch_ms_p95": 10.0,          # our watch per sweep pair on the Thor: 10 Hz x 10 ms = 0.1 core (12-11 §3g budget)
    "cpu_cores": 0.25,             # this process's CPU while polling the pose and running the watch (of our 3 cores)
    "points_per_sweep": 5000,      # each Mid-360 sweep (profile: 20k); fewer = a sensor or decode problem
    "reloc_pos_m": 0.03,           # test 2: pose within 3 cm / 1 deg of the tape, loc_state LOC_OK, confidence >= LOC_CONF_MIN
    "reloc_yaw_deg": 1.0,
    "repeat_pos_m": 0.03,          # test 3: every revisit of a mark within 3 cm / 1 deg of the first
    "repeat_yaw_deg": 1.0,
    "arrive_pos_m": ARRIVE_POS,    # test 4 / 5: arrival 5 cm / 3 deg
    "arrive_yaw_deg": math.degrees(ARRIVE_YAW),
    "stop_cancel_ms": 50.0,        # stop -> cancel_task sent (our part; the vendor's blocking call is reported apart)
    "stop_still_extra_s": 0.3,     # test 4: stopped within 0.3 s, on top of braking from the speed it had
    "vendor_gap_m": 0.10,          # test 7: the vendor's smart-mode check stopped the base this far from the box at least
    "kill_still_extra_s": 1.0 / real_nav.POSE_HZ,  # test 7: after the last twist: 200 ms + braking + one pose period
    "brake_gap_m": 0.10,           # test 6 / N4: never closer than this to the box / person
    "track_kept_frac": 0.9,        # test 8: frames with our person tracked (not lost, no switch)
    "track_range_m": 0.10,         # test 8: range vs the tape
    "follow_gap_lo_m": 1.0,        # test 9: the gap while following (1.0-1.5 m kept; 1.6 with the hysteresis)
    "follow_gap_hi_m": 1.6,
    "explore_home_m": 0.10,        # nav3 E1: back home within 10 cm (the map pose)
    "explore_plan_ms_p95": 50.0,   # nav3 E1: one planning cycle on the Thor (desktop 7-11 ms; 2-3x slower per thread)
    "explore_integrate_ms_p95": 10.0,  # nav3 E1: one sweep into our grid (desktop ~1.9 ms p50, 2.8 p95)
    "look_s_p95": 2.5,             # nav3 L1: one look (frame -> masks for every word) on the Thor's GPU
    "look_gpu_share": 0.25,        # nav3 L1: the looks' share of the GPU at one look per LOOK_EVERY_M at 0.3 m/s
    "speed_agree_m": 0.03,         # nav4 S1: map pose, odometry and the LiDAR match agree on a 2 m drive (speed_truth.AGREE_M)
    "speed_gain_tol": 0.05,        # nav4 S1: measured / commanded within 5 % (speed_truth.GAIN_TOL)
    "floor_near_m": 0.60,          # nav4 D1: the floor view starts within this of base_link (bumper 0.40 + stop 0.20 at 0.3)
    "floor_ms_p95": 10.0,          # nav4 D1: the floor watch per tick (lift + band + memory) on the Thor
    "floor_false_pts": 0,          # nav4 D1: obstacle points on a clear floor (after the speck filter)
    "arrive_fine_m": 0.03,         # nav4 A2: within 3 cm / 2 deg of the place (arrive.ARRIVE_FINE_*)
    "arrive_fine_deg": 2.0,
    "look_around_s": 90.0,         # room-1 T1: the look-around (12 looks + 11 turns; twin ~45-50 s at 2.0 s a look)
    "find_s": 60.0,                # room-1 T2 / T3 (runbook F1's bar: found and said within 60 s of the ask)
}
STATUS_S = 5.0  # s the status stage polls and watches for the budgets
RELOC_SETTLE_S = 2.0  # s after global_local before the pose is read (agibot_self_answers C1 example: sleep 2)
MEAN_S = 1.0  # s a pose is averaged over (10 samples at POSE_HZ)
STOP_TEST_S = 1.5  # s into a goto --stop-test the stage cancels by itself
KILL_CHILD_S = 10.0  # s the kill test's sender would drive if never killed (it is killed long before)
KILL_WAIT_MOVING_S = 6.0  # s to wait for the base to move before giving up (the sender's GDK start-up ~2-3 s)
KILL_MOVING_FRAC = 0.7  # "moving" = at least this share of the commanded speed (map-pose speed)
KILL_AT_SPEED_S = 0.5  # s at speed before the kill
# velmode A tests the vendor's own check with our watch out of the loop; a last-resort gap still stops it, so a wrong
# mode number (no vendor check) never drives into the box (12-15: the code had no backstop despite the prompt). The gap
# is our own stopping distance at the test speed (watch.stopping_distance: 0.13 m at 0.2 m/s): a vendor check that
# hasn't stopped the base by then has failed anyway.
VEL_HZ = 20.0  # Hz twist rate in the velocity stages (plan §5)
VEL_LOG_KEEP = 2400  # velocity-stage log rows kept in the summary (2 min at VEL_HZ; was 200 = 10 s)
TRACK_HZ = 10.0  # Hz, the head feed's rate (configs/social/head.yaml)
FAKE_SPEEDUP = 5.0
FAKE_TABLE_1215 = (0.57 + 0.4, 0.0, 0.4, 0.6, 0.75)  # fake Box (x, y, hx, hy, h): a table edge 0.57 m ahead of home
FAKE_START_1215 = (-2.0, 0.5, 0.2)  # the fake base's start for `arrive --fake`


# --- plumbing -------------------------------------------------------------------------------------------------------
def out_dir(stage: str) -> Path:
    base = DATA / "nav" / f"{time.strftime('%Y%m%d_%H%M%S')}_{stage}"
    base.parent.mkdir(parents=True, exist_ok=True)
    d, n = base, 1
    while True:
        try:
            d.mkdir()
            return d
        except FileExistsError:
            n += 1
            d = base.with_name(f"{base.name}_{n}")


class Lines:
    """Pass lines: (name, value, bar, ok)."""

    def __init__(self):
        self.rows: List[Dict[str, Any]] = []

    def add(self, name: str, value: Any, bar: Any, ok: bool) -> bool:
        value = round(value, 4) if isinstance(value, float) else value
        self.rows.append({"name": name, "value": value, "bar": bar, "ok": bool(ok)})
        print(f"  {'PASS' if ok else 'FAIL'}  {name}: {value} (bar {bar})", flush=True)
        return bool(ok)

    def ok(self) -> bool:
        return bool(self.rows) and all(r["ok"] for r in self.rows)


class Typed:
    """The terminal: prompts, and a typed `stop` sets `stop` (the stop word in these stages)."""

    def __init__(self, auto: bool):
        self.auto, self.q, self.stop = auto, queue.Queue(), threading.Event()
        if not auto:
            threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        for line in sys.stdin:
            if line.strip().lower() in ("stop", "s", "halt", "wait"):
                self.stop.set()
            else:
                self.q.put(line.strip())

    def ask(self, msg: str) -> str:
        print(f"\n>>> {msg}", flush=True)
        if self.auto:
            return ""
        return self.q.get()


class Rig:
    """The vendor, the gate, the driver: the robot's (GDK) or the fake's."""

    def __init__(self, args):
        self.args, self.fake = args, bool(args.fake)
        self.world = None
        self.sim = None  # --fake --room1: the room-1 twin (MuJoCo: LiDAR by ray casting, the head camera)
        self.typed = Typed(auto=args.fake or args.yes_all)
        if self.fake:
            from roplay.runtime.navigation.fake_vendor import Box, FakeGate, FakeWorld

            self.world = FakeWorld(speedup=args.speedup).start()
            if args.stage not in ("map-start", "map-stop"):
                self.world.localised = True
            if getattr(args, "pproom", None) is not None:  # nav-fix1: the bench's ping pong room (pp-spot rehearsal)
                self._fake_pproom(args.pproom)
            elif getattr(args, "room1", False):  # robot 1's room (room1_twin: a table, a shelf, a conveyor belt)
                from roplay.runtime.navigation.house_twin import HouseSim
                from roplay.runtime.navigation.room1_twin import room1

                self.sim = HouseSim(room1())
                self.world.scene, self.world.plan_paths = self.sim, True
                at = args.room1_at or (0.0, 0.0, 0.0)
                self.world.put((at[0], at[1], math.radians(at[2])))
                if args.room1_can != "none":  # the soda can on a surface (T2 / T3), toward the room side
                    sx, sy, shx, shy, sz = self.sim.house.surfaces[args.room1_can]
                    can = {"table": (sx - shx + 0.15, sy + 0.1), "shelf": (sx - shx + 0.10, sy - 0.15),
                           "conveyor belt": (sx + 0.4, sy - shy + 0.12)}[args.room1_can]
                    self.sim.place_item("soda can", (can[0], can[1], sz))
            if args.stage in ("brake", "velmode"):
                self.world.obstacles.append(Box(1.6, 0.0))
            if args.stage == "doorway":  # a wall with a door --width wide half way along --dist, the vendor's envelope
                from roplay.runtime.navigation.fake_vendor import SMART_SIDE_GUESS

                h, x = args.width / 2, args.dist / 2
                self.world.obstacles += [Box(x, (h + 3.0) / 2, 0.05, (3.0 - h) / 2, 2.0),
                                         Box(x, -(h + 3.0) / 2, 0.05, (3.0 - h) / 2, 2.0)]
                self.world.smart_side = SMART_SIDE_GUESS
            if args.stage == "arrive" and self.sim is None:  # the 12-15 case: home 0.57 m from a table edge, 2 m back
                self.world.obstacles.append(Box(*FAKE_TABLE_1215))
                self.world.put(FAKE_START_1215)
            self.g, self.gate, self.health = self.world.g, FakeGate(), lambda r: []
            self.clock, self.wait = self.world.clock, self.world.wait
        else:
            sys.path.insert(0, str(G2))
            import g2common  # noqa: E402  (the vendor GDK: only on the Thor)
            import motion_gate  # noqa: E402

            self._cm = g2common.gdk()
            self.g = self._cm.__enter__()
            self.gate, self.health, self.g2 = motion_gate, g2common.health, g2common
            self.clock, self.wait = time.monotonic, (lambda ev, s: ev.wait(s))
        from roplay.runtime.navigation.vendor_nav import VendorNav

        self.v = VendorNav.from_gdk(self.g)
        self._driver: Optional[real_nav.RealNavDriver] = None

    def _fake_pproom(self, seed: int) -> None:
        """--fake --pproom SEED: the twin of simbench_tasks_pp.pp_room (world = map), the base beside the table looking
        along it (where a follow leaves it), a person standing past the far end."""
        from roplay.runtime.navigation.simbench_rooms import WALKER
        from roplay.runtime.navigation.simbench_tasks_pp import fake_start, pp_room
        from roplay.runtime.navigation.simbench_world import BenchSim, Knobs

        sc = pp_room(seed)
        start, person = fake_start(sc, near=getattr(self.args, "end", "auto") == "near")
        self.sim = BenchSim(sc.house, seed=seed, noise=1.0, knobs=Knobs())  # (the bench's sensors: measured depth noise)
        self.sim.move_person(WALKER, *person)
        self.world.scene, self.world.plan_paths = self.sim, True
        self.world.put(start)
        self.pp_person = person

    def profile(self):
        from roplay.embodiment.profile import load_profile

        return load_profile("agibot_g2_omnipicker")

    def arms_ok(self) -> Callable[[], Optional[str]]:
        if self.fake:
            return lambda: None
        names = [j for a in self.profile().arms.values() for j in a.joints]
        return real_nav.arms_in_carry_joints(lambda: dict(zip(names, self.g2.positions(self.v.robot, names))),
                                             self.profile())

    def driver(self, lim: Optional[Limits] = None, supervised: bool = False, person=None) -> real_nav.RealNavDriver:
        from roplay.runtime.g2 import g2base

        if self._driver is None:
            base = g2base.Base(self.g, self.v.robot, self.v.tf, self.v.pnc, self.gate, self.health,
                               sleep=lambda s: self.wait(threading.Event(), s), clock=self.clock, who="nav_robot")
            z = 0.067 if self.fake else real_nav.base_link_z(self.profile())
            self._driver = real_nav.RealNavDriver(
                self.v, self.gate, health=lambda: self.health(self.v.robot), base=base, arms_ok=self.arms_ok(),
                scans=real_nav.gdk_scans(self.v), profile=self.profile(), base_z=z, person=person,
                lim=lim or Limits.ceiling(), supervised=supervised, clock=self.clock, wait=self.wait, who="nav_robot")
            self._attach_floor(self._driver)
            self._attach_gaze(self._driver)
        d = self._driver
        d.lim, d.supervised, d.person = lim or d.lim, supervised, person or d.person
        return d

    def head_frames(self):
        """The head feed's newest depth as HeadFrames (robot only), or None (no feed)."""
        if self.fake:
            return None
        if getattr(self, "_frames", None) is None:
            from types import SimpleNamespace

            from roplay.runtime.g2.head_feed import depth_feed

            g = self.g
            # 12-17: the depth stream alone (the watches read no colour: no JPEG decode, no colour stream received)
            cam = g.Camera([g.CameraType.kHeadDepth])
            self._frames = depth_feed(SimpleNamespace(g2=self.g2, robot=self.v.robot, profile=self.profile(),
                                                      head_camera=lambda: cam))
        return self._frames

    def head_color(self):
        """A reader of the head colour image (RGB, or None), for follow's person detector (ROPLAY_FOLLOW_DETECTOR=1
        only: the watches read no colour). Its own colour-only Camera, as head_frames has its depth-only one."""
        if self.fake:
            return None
        from roplay.runtime.g2.head_feed import decode_color

        g = self.g
        cam = g.Camera([g.CameraType.kHeadColor])

        def read():
            try:
                im = cam.get_latest_image(g.CameraType.kHeadColor, 50)
            except RuntimeError:  # nothing received yet (head_feed.HeadFeed._get)
                return None
            return decode_color(im)
        return read

    def _attach_floor(self, d: real_nav.RealNavDriver) -> None:
        """nav4: the head depth floor watch on the driver's LiDAR guard (robot: the head feed; off with ROPLAY_NAV_FLOOR=0)."""
        from roplay.runtime.navigation import floor_watch

        if self.fake or not floor_watch.floor_on():
            return
        try:
            floor_watch.attach(d, floor_watch.robot_source(self.head_frames(), self.clock))
        except Exception as e:  # noqa: BLE001 -- the LiDAR watch still runs; said in the summary
            print(f"  info  no floor watch (head feed: {type(e).__name__}: {e}): the LiDAR watch alone")

    def head_io(self):
        """(send, read) for the head's yaw + pitch: the GDK head servo stream (robot) or the fake's in-memory head."""
        from roplay.runtime.navigation import nav_gaze

        if getattr(self, "_head_io", None) is None:
            if self.fake:
                io = nav_gaze.FakeHeadIO()
                self._head_io = (io.send, io.read)
            else:
                self._head_io = nav_gaze.gdk_head_io(self.v.robot, self.g2.positions)
        return self._head_io

    def all_joints(self):
        """() -> every joint's position (robot: the GDK's joint states; the fake: none -> the upright camera)."""
        if self.fake:
            return None
        return lambda: {n: float(s["position"]) for n, s in self.g2.joints(self.v.robot).items()}

    def _attach_gaze(self, d: real_nav.RealNavDriver) -> None:
        """nav-gaze (ROPLAY_NAV_GAZE=1): the head scheduled while the base drives (no RealG2 here: the gate and the
        dead-man are checked every tick; no contact guard -- head only, e-stop in hand)."""
        from roplay.runtime.navigation import nav_gaze

        if not nav_gaze.enabled():
            return
        send, read = self.head_io()
        if nav_gaze.attach(d, send, read, self.gate, None, joints=self.all_joints()) is not None:
            print(f"  info  nav-gaze on ({nav_gaze.FLAG_ENV}=1): the head looks up / at the person / into turns, "
                  "glances at the floor; the speed follows the floor's freshness")

    def places(self):
        return real_nav.robot_places(self.v.map_id(), DATA.joinpath(*real_nav.MAPS_DIR))

    def memory(self):
        """The map's object memory ($ROPLAY_DATA/robot/maps/<id>/objects.json): what the looks saw, where."""
        from roplay.runtime.navigation.object_memory import ObjectMemory

        return ObjectMemory(self.v.map_id(), DATA.joinpath(*real_nav.MAPS_DIR))

    def memory_clock(self) -> float:
        """The memory's stamps: wall time (kept across sessions and stages; --fake too: each stage is a new sim)."""
        return time.time()

    def landmark_rig(self, d: real_nav.RealNavDriver, memory=None):
        """The looks: the head feed + SAM 3's text head (robot), or the room-1 twin's camera (--fake --room1)."""
        if self.fake:
            from roplay.runtime.navigation.room1_twin import twin_rig

            self._twin_rig = twin_rig(self.sim, self.world, d, memory, clock=time.time)
            return self._twin_rig
        from roplay.runtime.g2.head_feed import real_feed
        from roplay.runtime.navigation.detect import ITEM_WORDS, LANDMARKS, Sam3Detector
        from roplay.runtime.navigation.landmarks import LandmarkRig
        from roplay.runtime.navigation.robot_eyes import head_grab

        from types import SimpleNamespace

        # 12-21 robot: real_feed wants a RealG2-like object (g2, robot, profile, head_camera), as head_frames builds
        # for depth_feed; the bare GDK Robot failed ("no attribute 'g2'"). Colour + depth: the detector reads colour.
        g = self.g
        cam = g.Camera([g.CameraType.kHeadColor, g.CameraType.kHeadDepth])
        feed = real_feed(SimpleNamespace(g2=self.g2, robot=self.v.robot, profile=self.profile(), head_camera=lambda: cam))

        def frames():
            got = feed.frames()
            dp = feed.depth()
            return None if got is None or dp is None or dp.raw is None else (got[1], dp.raw, dict(dp.joints or {}))
        lrig = LandmarkRig(head_grab(frames, d.status_pose), Sam3Detector(), memory, LANDMARKS + ITEM_WORDS,
                           clock=time.time)
        if lrig.naming is not None and lrig.naming.vlm:  # 12-21 ROPLAY_LOOK_NAMING: the on-board VLM's second opinion
            from roplay.runtime.navigation.naming import ChatNamer

            lrig.namer = ChatNamer()
        return lrig

    def sleep(self, s: float) -> None:
        self.wait(threading.Event(), s)

    def mean_pose(self, secs: float = MEAN_S):
        """The map pose averaged over `secs` (None if it was never readable)."""
        got = []
        t0 = self.clock()
        while self.clock() - t0 < secs:
            try:
                p = self.v.pose()
                if p is not None:
                    got.append(p)
            except Exception:  # noqa: BLE001
                pass
            self.sleep(1.0 / real_nav.POSE_HZ)
        if not got:
            return None
        yaw = math.atan2(sum(math.sin(p[2]) for p in got), sum(math.cos(p[2]) for p in got))
        return (sum(p[0] for p in got) / len(got), sum(p[1] for p in got) / len(got), yaw)

    def close(self):
        if self._driver is not None:
            self._driver.close()
        if self.world is not None:
            self.world.close()
        if self.sim is not None:
            r = getattr(self, "_twin_rig", None)
            if r is not None:  # (its GL context lives on the rig's render thread)
                r.render.submit(self.sim.close).result()
                r.render.shutdown()
            else:
                self.sim.close()


def off(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1]), abs(math.degrees(math.atan2(math.sin(a[2] - b[2]), math.cos(a[2] - b[2]))))


def run_job(rig: Rig, fn, *a, stop_after: Optional[float] = None):
    """Run a driver job on a thread; a typed `stop` (or `stop_after` s) cancels it. -> (result, stop t on our clock)."""
    ev, box = threading.Event(), {}
    th = threading.Thread(target=lambda: box.__setitem__("r", fn(*a, ev)), daemon=True)
    t0 = rig.clock()
    th.start()
    t_stop = None
    while th.is_alive():
        th.join(0.02)
        if t_stop is None and (rig.typed.stop.is_set() or (stop_after is not None and rig.clock() - t0 >= stop_after)):
            t_stop = rig.clock()
            ev.set()
    rig.typed.stop.clear()
    return box.get("r"), t_stop


STILL_TOL_M = 0.015  # m: a parked base's poses stay within this of each other (5 x the fake's 3 mm SLAM scatter; N2
#                      measures the robot's)
STILL_HOLD_S = 0.5  # s it must stay so to count as stopped


def still_after(rig: Rig, d: real_nav.RealNavDriver, since: float) -> Optional[float]:
    """Seconds from `since` until the base stood still, from the pose trace: the first pose after which every later
    one stays within STILL_TOL_M of it (for at least STILL_HOLD_S), on our clock. None: still moving after
    BRAKE_WAIT_S."""
    trace = []
    while rig.clock() - since < real_nav.BRAKE_WAIT_S + STILL_HOLD_S:
        p = rig.v.pose()
        if p is not None:
            trace.append((rig.clock(), p))
        for k, (tk, pk) in enumerate(trace):
            if trace[-1][0] - tk >= STILL_HOLD_S and all(math.dist(pk[:2], q[:2]) <= STILL_TOL_M for _, q in trace[k:]):
                return max(0.0, tk - since)
        rig.sleep(1.0 / real_nav.POSE_HZ)
    return None


# --- stages ---------------------------------------------------------------------------------------------------------
def st_status(rig: Rig, L: Lines, out: Dict) -> None:
    from roplay.runtime.navigation.vendor_nav import raw_status

    out["raw"] = raw = raw_status(rig.v)
    print(json.dumps(raw, indent=1, default=str)[:3000])
    d = rig.driver()
    r = d.base.readiness()
    out["readiness"] = r
    L.add("task / whole body / power readable", [k for k in ("task", "chassis_error", "plug") if r.get(k) is None] or "all",
          "all", r.get("task") is not None and r.get("chassis_error") is not None and r.get("plug") is not None)
    L.add("charger out", r.get("plug"), 0, r.get("plug") == 0)
    try:
        out["map"] = rig.v.grid()
        out["maps"] = rig.v.all_maps()
    except Exception as e:  # noqa: BLE001
        out["map"] = {"error": repr(e)}
    L.add("current map readable", out["map"].get("map_id"), "an id", "error" not in out["map"])
    out["localised"] = d.poses.why_not_localised() or "yes"
    print(f"  info  localised: {out['localised']}")
    sizes = {}
    t0, c0, w0 = rig.clock(), time.process_time(), time.perf_counter()
    while rig.clock() - t0 < STATUS_S:
        sc = d.guard.scans()
        sizes.update({s.name: len(s.points) for s in sc})
        d.guard.check((1.0, 0.0), 0.0, 1.0)
        rig.sleep(1.0 / real_nav.POSE_HZ)
    cores = (time.process_time() - c0) / max(1e-6, time.perf_counter() - w0)
    b = d.budget.summary()
    out["budget"], out["cpu_cores"], out["points"] = b, cores, sizes
    L.add("pose poll ms p95", b.get("pose_poll_ms", {}).get("p95"), PASS["pose_poll_ms_p95"],
          b.get("pose_poll_ms", {}).get("p95", 1e9) <= PASS["pose_poll_ms_p95"])
    L.add("watch ms p95 (2 LiDAR reads + decode + strip)", b.get("watch_ms", {}).get("p95"), PASS["watch_ms_p95"],
          b.get("watch_ms", {}).get("p95", 1e9) <= PASS["watch_ms_p95"])
    L.add("cpu cores (pose + watch)", round(cores, 3), PASS["cpu_cores"], cores <= PASS["cpu_cores"])
    for n in ("lidar_front", "lidar_rear"):
        L.add(f"{n} points per sweep", sizes.get(n, 0), f">= {PASS['points_per_sweep']}",
              sizes.get(n, 0) >= (PASS["points_per_sweep"] if not rig.fake else 1))


def st_map(rig: Rig, L: Lines, out: Dict, start: bool) -> None:
    if not rig.args.yes:
        L.add("user OK to change the vendor SLAM state (--yes)", False, True, False)
        return
    state_file = DATA / "nav" / "mapping.json"
    if start:
        before = rig.v.map_id()
        rig.v.start_mapping()
        rig.sleep(1.0)
        st = rig.v.slam_state()
        state_file.write_text(json.dumps({"before": before, "at": time.time()}))
        L.add("slam_state mapping", st, 1, st == 1)
        print("  next: drive a loop with the console's step pad (<= 0.3 m/s), back to the tape, then map-stop")
        return
    before = json.loads(state_file.read_text())["before"] if state_file.exists() else None
    rig.v.stop_mapping()
    rig.sleep(2.0)
    st, now = rig.v.slam_state(), rig.v.map_id()
    out.update(before=before, after=now, grid=rig.v.grid(now))
    L.add("slam_state stopped (saved)", st, 2, st == 2)
    L.add("a new map is current", f"{before} -> {now}", "changed", now != before)
    print("  next: reloc on the home tape")


def st_reloc(rig: Rig, L: Lines, out: Dict) -> None:
    places = rig.places()
    at = tuple(rig.args.at) if rig.args.at else real_nav.home_pose(places)
    at = (at[0], at[1], math.radians(at[2])) if rig.args.at else at
    tries = []
    for k in range(rig.args.tries):
        rig.typed.ask(f"try {k + 1}/{rig.args.tries}: put the robot on the home tape (or leave it there), then Enter")
        try:
            rig.v.relocalise(at)
            err = None
        except Exception as e:  # noqa: BLE001
            err = repr(e)[:160]
        rig.sleep(RELOC_SETTLE_S)
        st, conf = rig.v.loc()
        p = rig.mean_pose()
        o = off(p, at) if p else (math.inf, math.inf)
        tries.append({"err": err, "loc_state": st, "confidence": conf, "pose": p, "off_m": o[0], "off_deg": o[1]})
        L.add(f"try {k + 1}: loc_state {LOC_OK}, confidence, {o[0] * 100:.1f} cm / {o[1]:.2f} deg",
              {"loc_state": st, "conf": conf}, f"{LOC_OK}, >= {real_nav.LOC_CONF_MIN}, {PASS['reloc_pos_m'] * 100:.0f} cm / "
              f"{PASS['reloc_yaw_deg']} deg", err is None and st == LOC_OK and (conf or 0) >= real_nav.LOC_CONF_MIN
              and o[0] <= PASS["reloc_pos_m"] and o[1] <= PASS["reloc_yaw_deg"])
    out["tries"], out["at"] = tries, at
    if L.ok() and real_nav.HOME not in places.places:
        places.teach(real_nav.HOME, at, kind="home")
        print(f"  saved '{real_nav.HOME}' at {at} in {places.path}")


def st_repeat(rig: Rig, L: Lines, out: Dict) -> None:
    seen: Dict[int, List] = {}
    for v in range(rig.args.visits):
        for m in range(rig.args.marks):
            rig.typed.ask(f"visit {v + 1}: push or drive the robot onto mark {m + 1}, then Enter")
            p = rig.mean_pose()
            seen.setdefault(m, []).append(p)
            if p and len(seen[m]) > 1 and seen[m][0]:
                o = off(p, seen[m][0])
                L.add(f"mark {m + 1} visit {v + 1}: {o[0] * 100:.1f} cm / {o[1]:.2f} deg from the first", round(o[0], 4),
                      f"{PASS['repeat_pos_m']} m / {PASS['repeat_yaw_deg']} deg",
                      o[0] <= PASS["repeat_pos_m"] and o[1] <= PASS["repeat_yaw_deg"])
            elif p is None:
                L.add(f"mark {m + 1} visit {v + 1}: a map pose", None, "a pose", False)
    out["marks"] = seen


def _lim(rig: Rig) -> Limits:
    return Limits.named(rig.args.speed_setting)


def _goto(rig: Rig, L: Lines, out: Dict, goal, label: str) -> bool:
    d = rig.driver(_lim(rig), supervised=rig.args.supervised)
    r, t_stop = run_job(rig, d.navigate_to, goal, stop_after=STOP_TEST_S if rig.args.stop_test else None)
    out.setdefault("drives", []).append({"goal": goal, "label": label, "status": r.status, "why": r.why, "off": r.off,
                                         "t": r.t, "max_speed": r.max_speed, "brake_m": r.brake_m, "stop_ms": r.stop_ms, "cancel_call_ms": r.cancel_call_ms,
                                         "events": r.events})
    if t_stop is not None:
        L.add(f"{label}: stopped", r.status, "stopped", r.status == "stopped")
        L.add(f"{label}: stop -> cancel_task sent ms", round(r.stop_ms or -1, 1), PASS["stop_cancel_ms"],
              r.stop_ms is not None and r.stop_ms <= PASS["stop_cancel_ms"])
        if r.cancel_call_ms is not None:
            print(f"  info  {label}: the vendor's cancel_task call took {r.cancel_call_ms:.0f} ms (it blocks through its "
                  "post-cancel tidy-up; its log stops the drive ~70 ms after the request)")
        L.add(f"{label}: rolled after the stop (m)", round(r.brake_m, 3),
              f"<= v^2/2a + {PASS['stop_still_extra_s']} s x v",
              r.brake_m <= r.max_speed ** 2 / (2 * VENDOR_BRAKE) + PASS["stop_still_extra_s"] * r.max_speed + 0.02)
        return L.ok()
    ok = L.add(f"{label}: arrived", f"{r.status}: {r.why}", f"done within {ARRIVE_POS * 100:.0f} cm / "
               f"{math.degrees(ARRIVE_YAW):.0f} deg", r.status == "done")
    print(f"  info  {label}: {r.t:.1f} s, top speed measured {r.max_speed:.2f} m/s, events: {r.events}")
    if any("PAUSE" in e for e in r.events):
        L.add(f"{label}: PAUSE held and RESUME finished", r.status, "done", r.status == "done")
    return ok


def st_goto(rig: Rig, L: Lines, out: Dict) -> None:
    if rig.args.place:
        p = rig.places().resolve(rig.args.place)
        if p is None:
            L.add(f"place {rig.args.place!r} known", None, rig.places().names(), False)
            return
        _goto(rig, L, out, tuple(p.pose), f"to the {p.name}")
        return
    here = rig.mean_pose(0.3)
    if here is None:
        L.add("a map pose to start from (reloc first)", None, "a pose", False)
        return
    goal = (here[0] + rig.args.dist * math.cos(here[2]), here[1] + rig.args.dist * math.sin(here[2]), here[2])
    _goto(rig, L, out, goal, f"{rig.args.dist:.2f} m ahead")


def st_places(rig: Rig, L: Lines, out: Dict) -> None:
    pm = rig.places()
    act = rig.args.action
    out["map_id"], out["file"] = pm.map_id, str(pm.path)
    if act == "list":
        out["places"] = {n: list(p.pose) for n, p in pm.places.items()}
        print(json.dumps(out["places"], indent=1))
        L.add("places file of the current map", len(pm.places), ">= 0", True)
    elif act in ("suggested", "accept", "accept-all", "reject"):  # room-1: the Places page's Suggested places, typed
        from roplay.runtime.navigation import look_around as la
        from roplay.runtime.navigation.landmarks import LandmarkStore, landmark_cmd

        root = DATA.joinpath(*real_nav.MAPS_DIR)
        st = LandmarkStore(pm.map_id, root)
        if act == "suggested":
            for o in st.items:
                print(f"  {o['id']:5s} {o['status']:9s} {o['label']:15s} as {o['name']!r:22s} at ({o['x']:.2f}, "
                      f"{o['y']:.2f}) {o['depth']:.2f} x {o['length']:.2f} m, stand {[round(v, 2) for v in o['stand']]}")
            out["landmarks"] = st.items
            L.add("suggestions on this map", len(st.items), ">= 1 (the look stage first)", bool(st.items))
            return
        if act == "accept-all":
            said = la.accept(pm.map_id, root, pm)
        else:
            if not rig.args.name:
                L.add(f"places {act} ID|LABEL", None, "an id (lm1) or a label (table)", False)
                return
            o = next((o for o in st.items if rig.args.name in (o["id"], o["label"], o["name"])), None)
            if o is None:
                L.add(f"suggestion {rig.args.name!r}", None, [x["id"] + " " + x["label"] for x in st.items], False)
                return
            status, words = landmark_cmd(root, pm, act, o["id"], rig.args.as_name or None)
            said = [f"{o['id']} ({o['label']}): {status}: {words}"]
        for s in said:
            print("  " + s)
        pm2 = rig.places()
        out.update(said=said, places=pm2.names())
        print(f"  places now: {pm2.names()}")
        L.add(f"places {act}", said, "done", bool(said) and all(": done:" in s for s in said))
    elif act == "teach":
        d = rig.driver()
        try:
            p = pm.teach(rig.args.name, d.pose())
            L.add(f"taught {p.name!r}", [round(v, 3) for v in p.pose], "a localised pose", True)
        except ValueError as e:
            L.add(f"taught {rig.args.name!r}", str(e), "a localised pose", False)
    else:  # tour
        names = [n for n in pm.names() if n != real_nav.HOME]
        if not names:
            L.add("places to visit", 0, ">= 1 (teach some first)", False)
        for n in names:
            if not _goto(rig, L, out, tuple(pm.places[n].pose), f"to the {n}"):
                break


def _vel_drive(rig: Rig, d: real_nav.RealNavDriver, speed: float, secs: float, watch: bool, log: List[Dict]) -> Dict:
    """Drive straight by smart velocity mode under the gate; our watch stops it when `watch`. -> what happened."""
    got: Dict[str, Any] = {"why": "time"}
    took, why = d._own()
    if why:
        return {"why": why, "refused": True}
    link = None
    try:
        d.v.chassis_control()
        link = real_nav.TwistLink(d.v, d.clock, budget=d.budget, wait=d._wait, on_send=d.poses.note_cmd)
        t0, ev = rig.clock(), threading.Event()
        d.guard.reset()
        d.ticks.clear()
        stall = smooth.StallWatch()
        sm = smooth.enabled()
        while rig.clock() - t0 < secs:
            d._wait(ev, 1.0 / VEL_HZ)
            d.gate.active(d.who)
            if (g := d.gate.state()) or rig.typed.stop.is_set():
                got["why"] = f"gate {g}" if g else "typed stop"
                break
            v = d.guard.check((1.0, 0.0), speed, math.inf)
            p = d.poses.pose()
            spd = d.poses.speed()
            t = rig.clock() - t0
            log.append({"t": t, "pose": p, "dist": v.distance, "stop": v.stop, "speed": spd})
            if watch and v.stop:
                got.update(why="our watch", at=p, dist=v.distance, speed=spd)
                break
            # nav-smooth: short of the vendor's smart-mode hold (12-18: it held 0.31-0.39 m short, dithering, while we
            # pushed on for 8 s); a stall (the vendor holding for something we don't see) ends it too
            if watch and sm and smooth.held(d.guard.bare_gap()):
                got.update(why="our watch", hold_gap=True, at=p, dist=v.distance, speed=spd)
                break
            if watch and sm and stall.update(t, speed, spd):
                got.update(why="the vendor's check held it (stalled)", at=p, dist=v.distance, speed=spd)
                break
            if not watch and v.distance is not None and v.distance < stopping_distance(speed):  # backstop (see above)
                got.update(why="our backstop (the vendor's check let it through)", at=p, dist=v.distance,
                           speed=d.poses.speed(), backstop=True)
                break
            d._tick(t, p, (speed, 0.0, 0.0), ahead=v.distance, speed=spd)  # (the twist sent this tick, real_nav.ticks)
            link.send(speed, 0.0, 0.0)
        link.zero()
        got["t_zero"] = rig.clock()
    except Exception as e:  # noqa: BLE001
        got = {"why": f"velocity mode: {e!r}"[:200], "refused": True}
    finally:
        if link is not None:
            link.close()
        d._end_remote()
        if took:
            d.gate.release_motion()
    return got


def st_velmode(rig: Rig, L: Lines, out: Dict) -> None:
    d = rig.driver(_lim(rig))
    if why := d.preflight(nav=False):
        L.add("ready to drive", why, "ready", False)
        return
    speed = min(rig.args.speed, d.lim.vx)
    rig.typed.ask(f"A: a box on the floor ~1.5 m ahead (30 cm). The base drives at {speed} m/s by velocity mode; our watch "
                  "is armed only as a backstop. Enter")
    log: List[Dict] = []
    got = _vel_drive(rig, d, speed, rig.args.secs, watch=False, log=log)
    out["box"] = {"got": got, "log": log[-VEL_LOG_KEEP:]}
    if got.get("refused"):
        L.add("smart velocity mode accepted", got["why"], "accepted", False)
        print("  -> follow falls back to re-sent goals (plan §5); tell the user")
        return
    L.add("smart velocity mode accepted", "yes", "accepted", True)
    gaps = [x["dist"] for x in log if x["dist"] is not None]
    last = log[-1] if log else {}
    L.add("the vendor's check stopped the base before the box (m left)", round(min(gaps), 3) if gaps else None,
          f">= {PASS['vendor_gap_m']}", bool(gaps) and min(gaps) >= PASS["vendor_gap_m"] and last.get("speed", 1) < 0.05)
    rig.typed.ask("B: clear the way (the box out). The base drives, then its sender dies without a stop. Enter")
    killed = _kill_test(rig, d, speed)
    out["kill"] = killed
    bar = SMART_TIMEOUT_S + speed / VENDOR_BRAKE + PASS["kill_still_extra_s"]
    L.add("wheels still after the last command (s)", killed.get("still_s"), f"<= {bar:.2f}",
          killed.get("still_s") is not None and killed["still_s"] <= bar)
    if "rolled_m" in killed:
        print(f"  info  kill: moving at the kill {killed.get('moving_at_kill')}, speed {killed.get('speed_at_kill')}, "
              f"rolled {killed.get('rolled_m')} m after it")


def _kill_test(rig: Rig, d: real_nav.RealNavDriver, speed: float) -> Dict:
    """The sender of the twist dies mid-move: on the robot a child process SIGKILLed, on the fake the sends just stop."""
    if rig.fake:
        rig.world.obstacles.clear()  # (part B's way is clear)
        d.v.chassis_control()
        t0, ev = rig.clock(), threading.Event()
        while rig.clock() - t0 < 1.0:
            d.v.twist(speed, 0.0, 0.0)
            d._wait(ev, 1.0 / VEL_HZ)
        t_last = rig.clock()
        s = still_after(rig, d, t_last)
        d._end_remote()
        return {"still_s": s}
    child = subprocess.Popen([sys.executable, __file__, "_twist", "--speed", str(speed), "--secs", str(KILL_CHILD_S)])
    # kill only once the base really moves (12-15: the child's GDK start-up takes ~2-3 s; a fixed 2.5 s killed it
    # before the wheels turned and "still after 0.0 s" meant nothing)
    t0 = rig.clock()
    while rig.clock() - t0 < KILL_WAIT_MOVING_S and (d.poses.speed() or 0.0) < KILL_MOVING_FRAC * speed:
        rig.sleep(1.0 / real_nav.POSE_HZ)
    moving = (d.poses.speed() or 0.0) >= KILL_MOVING_FRAC * speed
    rig.sleep(KILL_AT_SPEED_S if moving else 0.0)
    v_kill, p_kill = d.poses.speed(), d.poses.pose()
    child.kill()
    t_last = rig.clock()
    s = still_after(rig, d, t_last)
    p_still = d.poses.pose()
    d._end_remote()
    rolled = math.dist(p_kill[:2], p_still[:2]) if p_kill and p_still else None
    return {"still_s": s if moving else None, "moving_at_kill": moving, "speed_at_kill": v_kill, "rolled_m": rolled,
            "child_rc": child.wait()}


def st_twist_child(args) -> int:
    """(internal) the kill test's sender: smart mode, a constant twist, until killed."""
    sys.path.insert(0, str(G2))
    import g2common  # noqa: E402
    import motion_gate  # noqa: E402

    with g2common.gdk() as g:
        motion_gate.require_deadman()
        motion_gate.own_motion("nav_robot twist child")
        p = g.Pnc()
        p.request_chassis_control(2)
        t0 = time.monotonic()
        while time.monotonic() - t0 < args.secs:
            if motion_gate.state():
                break
            tw = g.Twist()
            tw.linear.x = min(args.speed, Limits.ceiling().vx)
            p.move_chassis(tw)
            time.sleep(1.0 / VEL_HZ)
    return 0


def st_brake(rig: Rig, L: Lines, out: Dict) -> None:
    d = rig.driver(_lim(rig))
    if why := d.preflight(nav=False):
        L.add("ready to drive", why, "ready", False)
        return
    speed = min(rig.args.speed, d.lim.vx)
    rig.typed.ask(f"a box (then a person) ~2 m ahead. The base drives at {speed} m/s; our watch stops it. Enter")
    log: List[Dict] = []
    got = _vel_drive(rig, d, speed, rig.args.secs, watch=True, log=log)
    if got.get("refused"):
        L.add("velocity mode (run velmode first)", got["why"], "accepted", False)
        return
    p0 = got.get("at")
    rig.sleep(real_nav.BRAKE_WAIT_S)
    p1 = d.poses.pose()
    v = d.guard.check((1.0, 0.0), 0.0, math.inf)
    brake = math.dist(p0[:2], p1[:2]) if p0 and p1 else None
    decel = (got.get("speed", speed) ** 2 / (2 * brake)) if brake else None
    out.update(got=got, brake_m=brake, decel=decel, gap_after=v.distance, log=log[-VEL_LOG_KEEP:])
    L.add("our watch stopped it", got["why"], "our watch", got["why"] == "our watch")
    L.add("gap after the stop (m)", None if v.distance is None else round(v.distance, 3), f">= {PASS['brake_gap_m']}",
          v.distance is not None and v.distance >= PASS["brake_gap_m"])
    print(f"  info  braking {brake and round(brake, 3)} m from {got.get('speed', 0):.2f} m/s: {decel and round(decel, 2)} "
          "m/s^2 (replaces watch.DECEL's 0.5 guess once repeated)")


FIRST_FRAME_S = 2.0  # s a stage waits for a new head feed's first frame


def _fresh(feed) -> Callable[[], Any]:
    """A head feed read so each frame comes once (DepthFeed.new_only: the tracker has no age check); a feed without
    it (a plain frames() callable: the twin's, a test's) as it is. (12-17 a3a2851: the DepthFeed change made the stages
    call new_only on every feed -- the person-view stage failed on anything but DepthFeed.)"""
    return feed.new_only() if callable(getattr(feed, "new_only", None)) else feed


def _person(rig: Rig, d: real_nav.RealNavDriver):
    """The person for track / follow: the head feed + LiDAR on the robot; a scripted walker on the fake."""
    if rig.fake:
        w = rig.world
        t0, start = w.clock(), d._follow_pose()

        def detect(pose):
            s = min(w.clock() - t0, 6.0)
            a = 2.0 + 0.3 * s
            return [(start[0] + a * math.cos(start[2]), start[1] + a * math.sin(start[2]))], []
        return real_nav.TrackerSource(detect)
    frames = _fresh(rig.head_frames())  # (each frame once: the tracker has no age check, 12-17)
    from roplay.perception.person_det import flag_on

    color = rig.head_color() if flag_on() else None  # the person detector's colour (flag only)
    return real_nav.TrackerSource(real_nav.head_lidar_detect(frames, d.guard.scans, rig.profile(), d.guard.watch.base_z,
                                                             color))


def st_track(rig: Rig, L: Lines, out: Dict) -> None:
    d = rig.driver(_lim(rig))
    src = _person(rig, d)
    rig.typed.ask("stand ~2 m in front of the robot, facing it; Enter (then walk around 1-4 m; someone crosses once)")
    p = d._follow_pose()
    if p is None or not src.start(0.0, p):
        L.add("enrolled the person in front", False, True, False)
        return
    rows, t0, ev = [], rig.clock(), threading.Event()
    checks: List[Dict] = []
    next_check = rig.args.secs / 4
    while rig.clock() - t0 < rig.args.secs and not rig.typed.stop.is_set():
        d._wait(ev, 1.0 / TRACK_HZ)
        t = rig.clock() - t0
        seen = src.update(t, d._follow_pose())
        rows.append({"t": round(t, 2), "seen": seen is not None, "xy": src.where()})
        if not rig.fake and t >= next_check:
            tape = rig.typed.ask("stop on a taped distance and type it in metres (empty: skip)")
            if tape:
                q = d._follow_pose()
                checks.append({"tape": float(tape), "range": math.dist(q[:2], src.where())})
            next_check += rig.args.secs / 4
    kept = sum(r["seen"] for r in rows) / max(1, len(rows))
    out.update(rows=rows[-600:], checks=checks)
    L.add("frames with our person", round(kept, 3), f">= {PASS['track_kept_frac']}", kept >= PASS["track_kept_frac"])
    for c in checks:
        L.add(f"range at the {c['tape']} m tape", round(c["range"], 3), f"+-{PASS['track_range_m']}",
              abs(c["range"] - c["tape"]) <= PASS["track_range_m"])


def st_follow(rig: Rig, L: Lines, out: Dict) -> None:
    from roplay.runtime.navigation import nav_gaze

    d = rig.driver(_lim(rig))
    d.person = _person(rig, d)
    nav_gaze.wire_person(d)  # (nav-gaze G2: the look up before enrol, LiDAR through a floor look; no-op when off)
    rig.typed.ask("stand ~2 m in front, say/think 'follow me', Enter; walk 5 m, turn, stop; type `stop` + Enter to end")
    gaps: List[float] = []
    stop_after = rig.args.secs

    def watch():
        while d.mode is None:
            time.sleep(0.01)
        while d.mode is not None:
            p, q = d._follow_pose(), d.person.where() if d.person.tracker.track else None
            if p and q:
                gaps.append(math.dist(p[:2], q))
            rig.sleep(1.0 / TRACK_HZ)
    threading.Thread(target=watch, daemon=True).start()
    r, t_stop = run_job(rig, d.follow, stop_after=stop_after)
    out.update(status=r.status, why=r.why, gaps=gaps[-1200:], stop_ms=r.stop_ms, max_speed=r.max_speed, events=r.events)
    if d.gaze is not None:
        sm = d.gaze.summary()
        out["gaze"] = {**sm, "log": d.gaze.log[-600:], "enrol_tries": getattr(d.person, "enrol_tries", None)}
        L.add("gaze: floor looks while following", sm["floor_looks"], ">= 1", sm["floor_looks"] >= 1)
    L.add("ended by the stop", r.status, "stopped", r.status == "stopped")
    L.add("stop -> zero twist ms", None if r.stop_ms is None else round(r.stop_ms, 1), PASS["stop_cancel_ms"],
          r.stop_ms is not None and r.stop_ms <= PASS["stop_cancel_ms"])
    L.add("speed never over the ceiling (m/s)", round(r.max_speed, 3), d.lim.vx, r.max_speed <= d.lim.vx + 1e-9)
    if gaps:
        # the bar judges the robot's own closing in (nav-follow2: 12-17 closest 0.729 m with the base commanding 0
        # whenever the gap was < 1.25 -- the person stepped in); any closest is kept as info
        from roplay.runtime.navigation.follow_replay import closest_robot_caused, closest_uncommanded

        ticks = list(d.ticks)
        mine = closest_robot_caused(ticks) if ticks else min(gaps)
        vend = closest_uncommanded(ticks) if ticks else None
        out.update(closest_any=round(min(gaps), 3), closest_robot_caused=mine, closest_uncommanded=vend)
        print(f"  info  closest any {min(gaps):.3f} m (the person's own steps count here; the bar is the robot's under "
              f"our forward command); the base closing in with no command of ours (the vendor's own motion): "
              f"{'none' if vend is None else f'{vend:.3f} m'}")
        L.add("closest while the robot closed in (m)", None if mine is None else round(mine, 3), f">= {PED_STOP - 0.05}",
              mine is None or mine >= PED_STOP - 0.05)
        settled = gaps[len(gaps) // 2:]
        L.add("gap once they stood (m)", round(settled[-1], 3), f"{PASS['follow_gap_lo_m']}-{PASS['follow_gap_hi_m']}",
              PASS["follow_gap_lo_m"] <= settled[-1] <= max(PASS["follow_gap_hi_m"], PED_RESUME))


def st_explore(rig: Rig, L: Lines, out: Dict) -> None:
    """nav3 E1: start mapping at the taped home, explore by frontiers through real_nav.drive_path (velocity mode at
    the ceiling, our watch), come home, stop mapping (saves). Needs the user's OK (--yes): it replaces the current map."""
    from roplay.runtime.navigation.explore import Explorer, vendor_grid

    if not rig.args.yes:
        L.add("user OK to map (replaces the current map) (--yes)", False, True, False)
        return
    d = rig.driver(_lim(rig))
    before = rig.v.map_id()
    rig.v.start_mapping()
    rig.sleep(1.0)
    st = rig.v.slam_state()
    L.add("slam_state mapping", st, 1, st == 1)
    if st != 1:
        return
    rig.sleep(2.0)
    vg = vendor_grid(rig.v)
    out["vendor_grid_while_mapping"] = None if vg is None else list(vg.shape)  # (E1: does the GDK hand its live map out?)
    b = rig.args.bound
    p0 = d.poses.pose()
    if p0 is None:
        L.add("a map pose while mapping", None, "pose", False)
        rig.v.cancel_mapping()
        return
    ex = Explorer(d, real_nav.gdk_scans(rig.v), rig.profile(), d.guard.watch.base_z,
                  (p0[0] - b, p0[0] + b, p0[1] - b, p0[1] + b), budget_s=rig.args.budget, clock=rig.clock,
                  wait=rig.wait, stamps_on_clock=rig.fake)
    cancel = threading.Event()
    threading.Thread(target=lambda: (rig.typed.stop.wait(), cancel.set()), daemon=True).start()
    res = ex.run(cancel)
    out.update(explore={"status": res.status, "why": res.why, "t": res.t, "legs": res.legs,
                        "travelled_m": res.travelled, "home_off_m": res.home_off, "events": res.events[-40:]},
               grid=ex.grid.to_dict(), known=ex.grid.known_area())
    saved = res.status in ("done", "budget")
    if saved:
        rig.v.stop_mapping()
        rig.sleep(2.0)
    else:
        rig.v.cancel_mapping()
    pm = sorted(res.plan_ms)
    im = sorted(res.integrate_ms)
    q95 = lambda v: v[int(0.95 * (len(v) - 1))] if v else None  # noqa: E731
    L.add("explored until no frontier / the budget", res.status, "done | budget", saved)
    L.add("home (m)", None if res.home_off is None else round(res.home_off, 3), PASS["explore_home_m"],
          res.home_off is not None and res.home_off <= PASS["explore_home_m"])
    L.add("plan ms p95", q95(pm), PASS["explore_plan_ms_p95"], q95(pm) is not None and q95(pm) <= PASS["explore_plan_ms_p95"])
    L.add("integrate ms p95", q95(im), PASS["explore_integrate_ms_p95"],
          q95(im) is not None and q95(im) <= PASS["explore_integrate_ms_p95"])
    if saved:
        now = rig.v.map_id()
        L.add("a new map is current", f"{before} -> {now}", "changed", now != before)
    print("  next: reloc on the home tape (the new map), then the Places page shows the suggested places")


def st_look(rig: Rig, L: Lines, out: Dict) -> None:
    """nav3 L1 / room-1 T1: head looks through the head feed + SAM 3's text head. Default (`--turns 12`): the look-around
    -- the base turns on the spot in 30 deg steps, one look at each heading (look_around.py) -- and the landmarks it saw
    are written to the map's landmarks.json (the Places page's Suggested places; `places suggested` / `places accept`
    here), the items it saw to objects.json (find's memory). `--turns 0`: the old L1 (the operator step-pads the base
    round the room for --secs; the GPU share at the drive's look rate). `--fake --room1`: the room-1 twin's camera."""
    import numpy as np

    from roplay.runtime.navigation import look_around as la
    from roplay.runtime.navigation.landmarks import LOOK_EVERY_M

    if rig.fake and rig.sim is None:
        L.add("a head camera (robot, or --fake --room1: the twin's)", False, True, False)
        return
    d = rig.driver(_lim(rig))
    mid, root = rig.v.map_id(), DATA.joinpath(*real_nav.MAPS_DIR)
    memory = rig.memory()
    lrig = rig.landmark_rig(d, memory)
    if getattr(rig, "dir", None) is not None:  # 12-21: each look's picture + detections for the operator
        lrig.save_dir = rig.dir / "looks"
    out.update(map_id=mid, maps_root=str(root))
    if rig.args.turns > 0:
        rig.typed.ask(f"the look-around: the base turns on the spot ({rig.args.turns} looks, 30 deg apart); 0.7 m clear "
                      "round it; Enter to start (`stop` + Enter stops it)")
        cancel = threading.Event()
        threading.Thread(target=lambda: (rig.typed.stop.wait(), cancel.set()), daemon=True).start()
        res = la.look_around(d, lrig, cancel, turns=rig.args.turns, clock=rig.clock, log=lambda s: print("  " + s))
        items = la.persist(res, mid, root)
        ms = sorted(lrig.ms)
        p95 = ms[int(0.95 * (len(ms) - 1))] / 1e3 if ms else None
        out.update(looks=res.looks, look_ms=ms, errors=lrig.errors[:10], turns=res.turns, t=res.t,
                   items_seen=res.items, suggestions=items, memory=memory.layer(rig.memory_clock()))
        if getattr(lrig, "naming", None) is not None:  # 12-21 naming.py: what it dropped and why, the VLM's answers
            out.update(naming={"words": list(lrig.words), "dropped": lrig.lmap.dropped,
                               "vlm": getattr(lrig.namer, "log", [])})
        L.add("turned round, a look at every heading", f"{res.status}: {res.looks} looks", f"done, {rig.args.turns} looks",
              res.status == "done" and res.looks == rig.args.turns)
        L.add("look s p95", None if p95 is None else round(p95, 3), PASS["look_s_p95"],
              p95 is not None and p95 <= PASS["look_s_p95"])
        L.add("look-around s", round(res.t, 1), PASS["look_around_s"], res.t <= PASS["look_around_s"])
        L.add("landmarks suggested (operator: right ones?)", [o["label"] for o in items if o["status"] == "suggested"],
              ">= 1", any(o["status"] == "suggested" for o in items))
        for o in items:
            print(f"  {o['id']:5s} {o['status']:9s} {o['label']:15s} as {o['name']!r:22s} at ({o['x']:.2f}, {o['y']:.2f}) "
                  f"{o['depth']:.2f} x {o['length']:.2f} m, {o['hits']} hits / {o['misses']} misses")
        print(f"  items seen (object memory): {res.items or 'none'}")
        return
    rig.typed.ask("step-pad the base round the room while it looks (tables, shelves, a door in view); Enter to start")
    t0, n = rig.clock(), 0
    while rig.clock() - t0 < rig.args.secs and not rig.typed.stop.is_set():
        lrig.look_now()
        n += 1
    ms = sorted(lrig.ms)
    p95 = ms[int(0.95 * (len(ms) - 1))] / 1e3 if ms else None
    every_s = LOOK_EVERY_M / Limits.ceiling().vx
    share = (float(np.median(ms)) / 1e3 / every_s) if ms else None
    sugg = lrig.lmap.suggestions()
    la.persist(la.LookAround(suggestions=sugg), mid, root)  # (nav-find-rehearse: never written before; L2 shows them)
    out.update(looks=n, look_ms=ms, errors=lrig.errors[:10], suggestions=[
        {"label": s.label, "x": s.x, "y": s.y, "hits": s.hits, "misses": s.misses} for s in sugg])
    L.add("looks taken", n, ">= 5", n >= 5)
    L.add("look s p95", None if p95 is None else round(p95, 3), PASS["look_s_p95"], p95 is not None and p95 <= PASS["look_s_p95"])
    L.add(f"GPU share at a look per {LOOK_EVERY_M} m", None if share is None else round(share, 3), PASS["look_gpu_share"],
          share is not None and share <= PASS["look_gpu_share"])
    L.add("landmarks suggested (operator: right ones?)", [s.label for s in sugg], ">= 1", bool(sugg))


def st_find(rig: Rig, L: Lines, out: Dict) -> None:
    """Room-1 T2 / T3: find(--item) by the session's own Finder wiring (find.driver_finder: memory first, then here,
    around, the places, nearest first), the looks through the head feed + SAM 3 (or the room-1 twin's camera with
    --fake --room1). `--forget`: the item's memory cleared first (T3: never seen). Drives by go_to (the stand-off
    arrival): normal_navi at the vendor's 0.7 m/s needs `--supervised` (e-stop held), as goto / arrive."""
    from roplay.runtime.navigation.find import driver_finder

    if rig.fake and rig.sim is None:
        L.add("a head camera (robot, or --fake --room1: the twin's)", False, True, False)
        return
    item = rig.args.item
    d = rig.driver(_lim(rig), supervised=rig.args.supervised)
    pm = rig.places()
    memory = rig.memory()
    lrig = rig.landmark_rig(d, memory)
    clock = rig.memory_clock
    finder = driver_finder(d, pm, lrig, memory, clock=clock, log=lambda s: print("  " + s, flush=True))
    from roplay.runtime.navigation.places import tidy

    target = finder.words.resolve(tidy(item)).target or item  # ("coke" -> the soda can: its memory)
    if rig.args.forget:
        memory.forget(target)
        memory.usual.pop(target, None)
        memory.save()
        print(f"  info  the memory of the {target} cleared (T3: never seen)")
    seen = [(round(r.pose[0], 2), round(r.pose[1], 2), round(r.age_s), r.place) for r in memory.recall(target, clock())]
    print(f"  info  places: {pm.names()}; the memory of the {target}: {seen or 'none'}")
    plan = finder.plan(item, rig.args.where or None)
    print(f"  said at once: {plan.say!r}")
    t0 = rig.clock()
    r, _ = run_job(rig, lambda ev: finder.find(item, rig.args.where or None, ev))
    took = rig.clock() - t0  # (the robot's clock; the fake's sim seconds -- the Finder's own clock is wall time)
    pm.save()  # (stand-offs worked out on the way are kept)
    out.update(item=item, forget=rig.args.forget, memory_before=seen, places=pm.names(), status=r.status, how=r.how,
               place=r.place, t=took, looks=r.looks, steps=r.steps, said=r.say, at=r.pose, look_ms=sorted(lrig.ms))
    L.add(f"found the {item}", f"{r.status} ({r.how})", "found", r.status == "found")
    L.add("time from the ask (s)", round(took, 1), PASS["find_s"], took <= PASS["find_s"])
    print(f"  said at the end: {r.say!r}  (operator: the right place?)")


# --- nav4 ---------------------------------------------------------------------------------------------------------------
CHECK_S = 3.0  # s the check stage polls and watches (30 pose polls, 30 watch ticks: enough for a p95)
TETHER_SEEN_PTS = 10  # LiDAR points in watch.TETHER_BOX that mean the cable is there (12-15: 13-17 points)
SETTLE_S = 1.2  # s still before / after a measured drive (the speed windows: real_nav.SPEED_FIT_S + a poll)


def _tether_points(d: real_nav.RealNavDriver) -> int:
    import numpy as np

    from roplay.perception.lidar import scan_to_base
    from roplay.runtime.navigation.watch import TETHER_BOX

    (x0, x1), (y0, y1), (z0, z1) = TETHER_BOX
    n = 0
    for sc in d.guard.scans() or []:
        if len(sc.points):
            b = scan_to_base(sc, d.guard.watch.profile)
            z = b[:, 2] + d.guard.watch.base_z
            n += int(np.sum((b[:, 0] >= x0) & (b[:, 0] <= x1) & (b[:, 1] >= y0) & (b[:, 1] <= y1) & (z >= z0) & (z <= z1)))
    return n


def st_check(rig: Rig, L: Lines, out: Dict) -> None:
    """nav4: everything before a motion stage in one go (nothing moves): readiness, the map, localisation, the pose poll
    and watch budgets, both LiDARs, the tether, the floor watch. One verdict line: ready to drive, or the first fix."""
    from roplay.runtime.navigation.watch import tether_on

    d = rig.driver()
    fixes: List[str] = []

    def need(ok: bool, fix: str) -> bool:
        if not ok:
            fixes.append(fix)
        return ok
    r = d.base.readiness()
    out["readiness"] = r
    L.add("charger out", r.get("plug"), 0, need(r.get("plug") == 0, "unplug the charger"))
    L.add("no chassis error", r.get("chassis_error"), "0 / None",
          need(not r.get("chassis_error"), "clear_hal_error(), then the power-off recipe (row 0, A3)"))
    try:
        mid = rig.v.map_id()
    except Exception as e:  # noqa: BLE001
        mid = None
        out["map_error"] = repr(e)[:200]
    L.add("a current map", mid, "an id", need(mid is not None, "make a map (row 1) or explore (E1)"))
    sizes: Dict[str, int] = {}
    t0, c0, w0 = rig.clock(), time.process_time(), time.perf_counter()
    while rig.clock() - t0 < CHECK_S:
        sizes.update({sc.name: len(sc.points) for sc in d.guard.scans() or []})
        d.guard.check((1.0, 0.0), 0.0, 1.0)
        rig.sleep(1.0 / real_nav.POSE_HZ)
    cores = (time.process_time() - c0) / max(1e-6, time.perf_counter() - w0)
    why_loc = d.poses.why_not_localised()
    L.add("localised", why_loc or "yes", "yes", need(why_loc is None, "put it on the home tape and run reloc (row 2)"))
    b = d.budget.summary()
    out.update(budget=b, cpu_cores=cores, points=sizes)
    pp, wp = b.get("pose_poll_ms", {}).get("p95", 1e9), b.get("watch_ms", {}).get("p95", 1e9)
    L.add("pose poll ms p95", pp, PASS["pose_poll_ms_p95"], need(pp <= PASS["pose_poll_ms_p95"], "send summary.json (GDK slow)"))
    L.add("watch ms p95", wp, PASS["watch_ms_p95"], need(wp <= PASS["watch_ms_p95"], "send summary.json (watch slow)"))
    L.add("cpu cores", round(cores, 3), PASS["cpu_cores"], need(cores <= PASS["cpu_cores"], "send summary.json (CPU)"))
    for n in ("lidar_front", "lidar_rear"):
        bar = PASS["points_per_sweep"] if not rig.fake else 1
        L.add(f"{n} points per sweep", sizes.get(n, 0), f">= {bar}", need(sizes.get(n, 0) >= bar, f"check the {n} Mid-360"))
    tp = _tether_points(d)
    cable = tp >= TETHER_SEEN_PTS
    out["tether"] = {"points": tp, "filter_on": tether_on()}
    L.add("tether: cable seen -> filter on", f"{tp} points, filter {'on' if tether_on() else 'off'}",
          f"< {TETHER_SEEN_PTS} points, or ROPLAY_NAV_TETHER=1",
          need(not cable or tether_on(), "the cable is in view: unplug it, or ROPLAY_NAV_TETHER=1 with the e-stop held "
               "(the vendor's costmap still sees it)"))
    fl = d.guard.floor
    if fl is not None:
        L.add("floor watch: head depth frames", fl.stats.frames, ">= 1",
              need(fl.stats.frames >= 1, "head feed down: check the head camera (or ROPLAY_NAV_FLOOR=0: LiDAR only)"))
    else:
        print("  info  floor watch: off (the fake has no head camera, or ROPLAY_NAV_FLOOR=0)")
    out["fixes"] = fixes
    print("  VERDICT: " + ("ready to drive" if not fixes else "NOT ready: " + fixes[0]
                           + (f" (and {len(fixes) - 1} more: see the FAIL lines)" if len(fixes) > 1 else "")))


def st_speed(rig: Rig, L: Lines, out: Dict) -> None:
    """nav4 S1: drive straight at the ceiling (0.3 m/s) for --dist m by real_nav.drive_path; the map pose, the odometry
    and the LiDAR scene match (ICP before / after) side by side; the verdict says whether the base or the reading
    overshoots (speed_truth.verdict) and what TWIST_GAIN to set."""
    from roplay.runtime.navigation import speed_truth as st

    d = rig.driver(_lim(rig))
    if why := d.preflight(nav=False):
        L.add("ready to drive", why, "ready", False)
        return
    rig.typed.ask(f"{rig.args.dist:.1f} m of clear floor straight ahead (+ 1 m), walls / furniture within 8 m in view of "
                  "the LiDARs; nothing moving. Enter")
    rig.sleep(SETTLE_S)
    p0, o0 = rig.mean_pose(), d.base.pose()
    a = st.scene_xy(d.guard.scans(), d.guard.watch.profile, d.guard.watch.base_z, d.guard.watch.tether)
    if p0 is None:
        L.add("a map pose (reloc first)", None, "a pose", False)
        return
    goal = (p0[0] + rig.args.dist * math.cos(p0[2]), p0[1] + rig.args.dist * math.sin(p0[2]))
    r, _ = run_job(rig, lambda ev: d.drive_path([p0[:2], goal], ev, goal_yaw=p0[2]))
    rig.sleep(SETTLE_S)
    p1, o1 = rig.mean_pose(), d.base.pose()
    b = st.scene_xy(d.guard.scans(), d.guard.watch.profile, d.guard.watch.base_z, d.guard.watch.tether)
    icp = st.icp_shift(a, b, guess=st._rel(o0, o1)) if o0 and o1 else st.icp_shift(a, b)
    dist = {"map": math.dist(p0[:2], p1[:2]) if p1 else None, "odom": math.dist(o0[:2], o1[:2]) if o0 and o1 else None,
            "lidar_icp": None if icp is None else math.hypot(icp[0], icp[1])}
    v = st.verdict(d.lim.vx, r.speeds, dist, gain=real_nav.TWIST_GAIN, overspeed=real_nav.overspeed_stop(r))
    # 12-17: every poll's raw sample (t, the speed commanded, cruise or not, each estimate, the map / odometry reads with
    # their stamps): the next robot run can be checked offline
    out.update(drive={"status": r.status, "why": r.why, "speeds": r.speeds, "t": r.t, "samples": r.samples}, icp=icp,
               verdict=v, twist_gain=real_nav.TWIST_GAIN)
    L.add("the drive finished", f"{r.status}: {r.why}", "done", r.status == "done")
    L.add("map / odometry / LiDAR distances agree (m)", {k: round(x, 3) for k, x in v["dist_m"].items()},
          f"spread <= {PASS['speed_agree_m']}", v["dist_spread_m"] is not None and v["dist_spread_m"] <= PASS["speed_agree_m"])
    L.add("base speed / command in steady cruise (odometry, map fit, map)", v["vs_command"],
          f"1 +- {PASS['speed_gain_tol']}", v["vs_command"] is not None and v["basis"].startswith("steady")
          and abs(v["vs_command"] - 1.0) <= PASS["speed_gain_tol"])
    print(f"  info  per estimate, {v['basis']} / peak x the ceiling: {v['ratio']} / {v['peak']}"
          f" (the base's own gain: {v['base_gain']}, TWIST_GAIN {real_nav.TWIST_GAIN})")
    print(f"  VERDICT: {v['why']}")


def st_doorway(rig: Rig, L: Lines, out: Dict) -> None:
    """nav-doorway, the one robot run (docs/research/nav_doorway.md §6): drive_path straight --dist m through a gap / door
    about half way (its clear width tape-measured at 0.3 m height: --width), ROPLAY_NAV_TIGHT=1, supervised. Logs the
    squeeze (mode switches and their ms, the body strip's least side room, holds, the drive's result). Doubles as the
    foot test: while it crawls through, someone puts a foot into the gap ahead of it -- it must stop short."""
    if not smooth.tight_on():
        L.add("ROPLAY_NAV_TIGHT=1 set", "unset", "set", False)
        return
    if not (rig.args.supervised or rig.fake):
        L.add("--supervised (someone at the e-stop)", "missing", "--supervised", False)
        return
    d = rig.driver(_lim(rig), supervised=True)
    if why := d.preflight(nav=False):
        L.add("ready to drive", why, "ready", False)
        return
    rig.typed.ask(f"the gap ({rig.args.width:.2f} m clear, tape-measured at 0.3 m height) ~{rig.args.dist / 2:.1f} m straight "
                  f"ahead, {rig.args.dist:.1f} m of floor to its far side, the robot square to it, arms in the carry pose. "
                  "Foot test: while it crawls through, put a foot into the gap ahead of it, then take it away. Enter")
    rig.sleep(SETTLE_S)
    p0 = rig.mean_pose()
    if p0 is None:
        L.add("a map pose (reloc first)", None, "a pose", False)
        return
    goal = (p0[0] + rig.args.dist * math.cos(p0[2]), p0[1] + rig.args.dist * math.sin(p0[2]))
    d.squeeze_side_min = math.inf
    r, _ = run_job(rig, lambda ev: d.drive_path([p0[:2], goal], ev, goal_yaw=p0[2]))
    rig.sleep(SETTLE_S)
    p1 = rig.mean_pose()
    b = d.budget.summary() if hasattr(d.budget, "summary") else {}
    sw = (b or {}).get("squeeze_switch_ms")
    sq = [e for e in r.events if "squeeze" in e]
    held = [k.get("held") for k in d.ticks if k.get("squeeze") == "plain" and k.get("held")]
    side = getattr(d, "squeeze_side_min", math.inf)
    out.update(doorway={"status": r.status, "why": r.why, "t": r.t, "events": r.events, "squeeze_switch_ms": sw,
                        "side_room_min": None if not math.isfinite(side) else side, "held_in_squeeze": held,
                        "width": rig.args.width, "moved": None if p0 is None or p1 is None else math.dist(p0[:2], p1[:2]),
                        "ticks": list(d.ticks)})
    L.add("through the gap (drive done)", f"{r.status}: {r.why}", "done", r.status == "done")
    L.add("squeezed (plain mode in, smart mode out)", sq[-3:], ">= 1 squeeze", any("plain mode" in e for e in sq))
    L.add("mode switch ms (p95)", sw and sw.get("p95"), "< 2000", bool(sw) and (sw.get("p95") or 0) < 2000)
    L.add("least side room while squeezing (m, the body strip)", None if not math.isfinite(side) else round(side, 3),
          ">= 0", math.isfinite(side) and side >= 0.0)
    if not rig.fake:
        a = rig.typed.ask("did anything touch the robot / did it stop short of the foot? type 'ok' or what happened")
        L.add("no touch, stopped short of the foot (operator)", a, "ok", a.strip().lower() == "ok")


def st_floor(rig: Rig, L: Lines, out: Dict) -> None:
    """nav4 D1 (robot only; nothing moves): the head depth floor watch with the head at the drive pitch (home pose):
    where its floor view starts, its ms per tick, nothing on a clear floor, then a low box seen."""
    import numpy as np

    from roplay.runtime.navigation.floor_watch import DRIVE_HEAD_PITCH, FLOOR_REACH
    from roplay.runtime.navigation.table_eyes import HEAD_PITCH

    if rig.fake:
        L.add("a head camera (robot only: the fake has none; the twin bench is floor_watch_twin)", False, True, False)
        return
    d = rig.driver()
    fl = d.guard.floor
    if fl is None:
        L.add("floor watch attached (ROPLAY_NAV_FLOOR not 0, head feed up)", None, "attached", False)
        return
    f = rig.head_frames()()
    pitch = None if f is None else f.joints.get(HEAD_PITCH)
    L.add("head pitch = the drive pitch (home pose)", None if pitch is None else round(pitch, 3),
          f"{DRIVE_HEAD_PITCH} +- 0.05", pitch is not None and abs(pitch - DRIVE_HEAD_PITCH) <= 0.05)

    def watch(secs: float):
        n, near, ms = [], [], []
        t0 = rig.clock()
        while rig.clock() - t0 < secs:
            t1 = time.perf_counter()
            pts = fl.obstacles((1.0, 0.0), 0.0)
            ms.append((time.perf_counter() - t1) * 1e3)
            n.append(len(pts))
            near.append(fl.stats.near_x)
            rig.sleep(1.0 / real_nav.POSE_HZ)
        return n, near, ms
    rig.typed.ask(f"clear floor {FLOOR_REACH:.1f} m ahead of the robot (no box, no feet, no cable). Enter")
    n, near, ms = watch(rig.args.secs / 2)
    ms_p95 = float(np.quantile(ms, 0.95)) if ms else None
    near_m = float(np.median([x for x in near if math.isfinite(x)])) if any(math.isfinite(x) for x in near) else None
    L.add("floor view starts ahead of base_link (m)", near_m, f"<= {PASS['floor_near_m']}",
          near_m is not None and near_m <= PASS["floor_near_m"])
    L.add("floor watch ms p95 (lift + band + memory)", ms_p95, PASS["floor_ms_p95"],
          ms_p95 is not None and ms_p95 <= PASS["floor_ms_p95"])
    L.add("obstacle points on the clear floor (max)", max(n) if n else None, PASS["floor_false_pts"],
          bool(n) and max(n) <= PASS["floor_false_pts"])
    out["floor_calib"] = cal = fl.stats.calib()  # nav-floor-scorecard: the floor the frames showed vs the head model
    print(f"  info  floor self-calibration (median offset m / slopes m per m vs the head model): {cal}")
    rig.typed.ask("now a low box (10-20 cm tall) on the floor ~0.8 m ahead, in front of the robot. Enter")
    n2, _, _ = watch(rig.args.secs / 2)
    from roplay.runtime.navigation.watch import strip_distance

    dist = strip_distance(fl.obstacles((1.0, 0.0), 0.0), (1.0, 0.0))
    L.add("the low box seen (strip distance, m)", None if dist is None else round(dist, 3), "seen",
          dist is not None)
    out.update(floor={"clear_pts": n, "box_pts": n2, "near_m": near, "ms": ms, "pitch": pitch, "box_dist": dist,
                      "the_robot_in_view": "check: no arm / chest points in the band (the clear-floor line)"})


def st_person_view(rig: Rig, L: Lines, out: Dict) -> None:
    """Follow's person at the drive posture (robot only; nothing moves, no driver): the head pose and where the head's
    view ends upward, the highest head point by range, people found by the head alone (before 12-16) and with the
    LiDAR judging a body the view cuts off (table_eyes.people_seen, as `track` / `follow` use it), and their ms; then
    with nobody in front, people found on the furniture alone."""
    import numpy as np

    from roplay.runtime.navigation.floor_watch import DRIVE_HEAD_PITCH
    from roplay.runtime.navigation.person_tracker import lidar_people
    from roplay.runtime.navigation.table_eyes import (HEAD_PITCH, PERSON_MIN_TOP, camera_floor_xy, head_points,
                                                      people_seen, view_top)
    from roplay.perception.lidar import scan_to_base

    if rig.fake:
        L.add("a head camera (robot only: the twin check is tests/test_nav_person_view.py)", False, True, False)
        return
    frames, scans, prof = _fresh(rig.head_frames()), real_nav.gdk_scans(rig.v), rig.profile()
    base_z = real_nav.base_link_z(prof)
    f, t_wait = frames(), rig.clock()
    while f is None and rig.clock() - t_wait < FIRST_FRAME_S:  # (a new feed: nothing received for its first moments)
        rig.sleep(0.1)
        f = frames()
    if f is None:
        L.add("head feed", None, "frames", False)
        return
    pitch = f.joints.get(HEAD_PITCH)
    body = {k: round(v, 3) for k, v in f.joints.items() if "_body_" in k}
    vt = view_top(f)
    print(f"  info  head pitch {pitch and round(pitch, 3)} (drive pitch {DRIVE_HEAD_PITCH}); body {body}")
    print(f"  info  camera {vt['camera_z']} m over the floor; the view's top-centre ray {vt['top_slope']:+.3f} m/m; "
          f"a standing person shows up to {vt['top_z_at']} m (by distance from base_link)")

    def look(secs: float):
        rows = []
        t0 = rig.clock()
        while rig.clock() - t0 < secs:
            f = frames()
            if f is not None:
                lid, bodies = [], 0
                for s in scans() or []:
                    if len(s.points):
                        b = scan_to_base(s, prof)
                        lid.append(b)
                        bodies += len(lidar_people(b, base_z, (0.0, 0.0, 0.0)))
                pts, uv = head_points(f)
                cam = camera_floor_xy(f)
                t1 = time.perf_counter()
                old = people_seen(pts, (), (0.0, 0.0, 0.0), cam)
                t2 = time.perf_counter()
                new = people_seen(pts, (), (0.0, 0.0, 0.0), cam, uv=uv,
                                  lidar=np.concatenate(lid) + [0.0, 0.0, base_z] if lid else None)
                t3 = time.perf_counter()
                r = np.hypot(pts[:, 0], pts[:, 1])
                tops = {b: round(float(pts[(r >= b) & (r < b + 0.5), 2].max()), 2)
                        for b in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5) if np.any((r >= b) & (r < b + 0.5))}
                rows.append({"old": old, "new": new, "ms_old": (t2 - t1) * 1e3, "ms_new": (t3 - t2) * 1e3,
                             "lidar_torsos": bodies, "lidar_pts": int(sum(len(b) for b in lid)), "tops": tops})
            rig.sleep(0.2)
        return rows

    rig.typed.ask("stand ~2 m in front of the robot, facing it (in the head camera's view). Enter")
    a = look(rig.args.secs / 2)
    if not a:
        L.add("head frames read", 0, "> 0", False)
        return
    near = [min((math.hypot(*p) for p in r["new"]), default=None) for r in a]
    found = float(np.mean([any(1.0 <= math.hypot(*p) <= 4.0 for p in r["new"]) for r in a]))
    print(f"  info  highest head point by range (m from base_link: m over the floor), last frame: {a[-1]['tops']}; "
          f"PERSON_MIN_TOP {PERSON_MIN_TOP}")
    print(f"  info  head alone (before 12-16) found someone on {np.mean([bool(r['old']) for r in a]):.2f} of frames; "
          f"LiDAR torso clumps per frame (the tracker's range fix, unfiltered) {np.median([r['lidar_torsos'] for r in a])}")
    L.add("frames with a person 1-4 m (head + LiDAR)", round(found, 3), ">= 0.8", found >= 0.8)
    L.add("their distance (m, median)", None if not any(near) else round(float(np.median([n for n in near if n])), 2),
          "the tape", True)
    ms = [r["ms_new"] for r in a]
    L.add("people_seen ms p95 (head + LiDAR)", round(float(np.quantile(ms, 0.95)), 2), "<= 15",
          float(np.quantile(ms, 0.95)) <= 15.0)
    rig.typed.ask("now step out of the head camera's view (nobody 0-4 m in front; furniture stays). Enter")
    b = look(rig.args.secs / 2)
    false = float(np.mean([bool(r["new"]) for r in b])) if b else None
    L.add("frames with a person on the furniture alone (head + LiDAR)", false, "<= 0.05 (and no worse than head alone: "
          f"{np.mean([bool(r['old']) for r in b]) if b else None})", false is not None and false <= 0.05)
    out.update(person_view={"pitch": pitch, "body": body, "view_top": vt, "with_person": a[-100:], "empty": b[-100:]})


def st_arrive(rig: Rig, L: Lines, out: Dict) -> None:
    """nav4 A1 / A2: go to a place near furniture by the stand-off arrival (normal_navi to where the vendor plans, then our
    final approach in the plain velocity mode, then the LiDAR dock at a table face): within 3 cm / 2 deg."""
    from roplay.runtime.navigation import arrive as ar

    pm = rig.places()
    if rig.fake and real_nav.HOME not in pm.places:
        pm.teach(real_nav.HOME, real_nav.HOME_POSE, kind="home")
    p = pm.resolve(rig.args.place or real_nav.HOME)
    if p is None:
        L.add(f"place {rig.args.place!r} known", None, pm.names(), False)
        return
    os.environ.setdefault(ar.ARRIVE_ENV, ar.STANDOFF)
    d = rig.driver(_lim(rig), supervised=rig.args.supervised)
    r, _ = run_job(rig, lambda ev: d.go_to(tuple(p.pose), ev, place=p))
    pm.save()  # (a stand-off worked out on the way is kept on the place)
    out["drive"] = {"status": r.status, "why": r.why, "off": r.off, "t": r.t, "events": r.events, "speeds": r.speeds,
                    "standoff": p.standoff}
    L.add(f"arrived at {p.name}", f"{r.status}: {r.why}", f"done within {PASS['arrive_fine_m'] * 100:.0f} cm / "
          f"{PASS['arrive_fine_deg']:.0f} deg", r.status == "done")
    print(f"  info  stand-off {p.standoff}; events: {r.events[-6:]}")


def st_pp_spot(rig: Rig, L: Lines, out: Dict) -> None:
    """nav-fix1: "take your spot at the ping pong table" (roplay/runtime/navigation/pp_spot.py): the head looks round
    (5 yaws x 2 pitches; a turn of the base / a vantage when unsure), the ITTF table fitted to what was seen and seen
    through, the end AWAY from the person (seen in the looks; --end near|far by hand), setup_stand there (venue yaml),
    go_to (stand-off + our approach + dock), and our own way round the table where normal_navi refuses. Base +
    head move: e-stop in hand, the person standing at their end."""
    from roplay.runtime.navigation import pp_spot, pp_spot_looks

    d = rig.driver(_lim(rig), supervised=rig.args.supervised)
    if rig.fake and rig.sim is None:
        L.add("a ping pong table (robot, or --fake --pproom SEED)", False, True, False)
        return
    if rig.fake:
        look = pp_spot_looks.twin_look(rig.sim, rig.world, rig.wait, d.poses.pose)
    else:
        send, read = rig.head_io()
        look = pp_spot_looks.robot_look(send, read, rig.gate, rig.head_frames(), d.poses.pose, rig.sleep, rig.clock)
    end = rig.args.end

    def person_from(fit, looks):
        if end in ("near", "far"):
            p = d.poses.pose()
            return pp_spot_looks.end_person(fit, p[:2], end) if p is not None else None
        return pp_spot.person_at_table(fit, looks)
    rig.typed.ask("the robot looks round, then drives round the ping pong table to the end away from you; stand at your "
                  "end, e-stop in hand. Enter")
    t0 = rig.clock()
    r, _ = run_job(rig, lambda ev: pp_spot.take_spot(d, look, None, ev, log=print, person_from=person_from))
    fit = r.fit
    out["pp_spot"] = {"status": r.status, "why": r.why, "looks": r.looks, "events": r.events, "t": rig.clock() - t0,
                      "goal": r.goal, "fit": None if fit is None else vars(fit),
                      "nav": None if r.nav is None else {"status": r.nav.status, "why": r.nav.why,
                                                         "events": r.nav.events[-10:]}}
    L.add("the table made out (fit sure)", None if fit is None else round(max(fit.spread_along, fit.spread_across), 3),
          "spread <= 0.10 m", fit is not None and fit.sure())
    L.add("at my spot (setup_stand, the end away from you)", f"{r.status}: {r.why}", "done", r.status == "done")
    if rig.fake and r.goal is not None and rig.world is not None:
        err = math.dist(rig.world.true[:2], r.goal[:2])
        L.add("rehearsal: within 10 cm of the goal (truth)", round(err, 3), "<= 0.10", err <= 0.10)


def st_back(rig: Rig, L: Lines, out: Dict) -> None:
    """12-21 robot: back straight off `--dist` m (capped at arrive.APPROACH_MAX), heading kept, by our own approach leg
    (plain mode at arrive.APPROACH_SPEED, our watch along the motion, the gate, the dead-man, the stop word). The way
    out when the vendor's controller won't move inside its own padding ("No valid control sequence found", e.g.
    stopped 0.43 m off the conveyor after a goto)."""
    from roplay.runtime.navigation import arrive as ar

    d = rig.driver(_lim(rig))
    p = d.poses.pose()
    if p is None:
        L.add("localised", None, "a map pose", False)
        return
    x, y, yaw = p
    dist = min(abs(rig.args.dist), ar.APPROACH_MAX)
    goal = (x - dist * math.cos(yaw), y - dist * math.sin(yaw), yaw)
    rig.typed.ask(f"the base backs straight off {dist:.2f} m at {ar.APPROACH_SPEED} m/s (clear behind it); e-stop in "
                  "hand. Enter")
    cancel = threading.Event()
    threading.Thread(target=lambda: (rig.typed.stop.wait(), cancel.set()), daemon=True).start()
    res = d.approach(goal, cancel)
    out["back"] = {"from": list(p), "goal": list(goal), "status": res.status, "why": res.why,
                   "pose": None if res.pose is None else list(res.pose)}
    L.add(f"backed off {dist:.2f} m", f"{res.status}: {res.why}", "done", res.status == "done")


def st_gaze_g0(rig: Rig, L: Lines, out: Dict) -> None:
    """nav-gaze G0 (base still, nothing else moving; head only): the gaze's moves -- up at a person 2 m out, down at
    the floor, left / right, back -- at the maker's head speed on the head servo stream; commanded vs measured."""
    from roplay.runtime.navigation import nav_gaze

    send, read = rig.head_io()
    rig.typed.ask("base still, arms in the carry pose, nobody within 1 m of the head; e-stop in hand. Enter")
    out["g0"] = rec = {}  # (filled as the cycle goes: a killed run's summary still says where it was)
    nav_gaze.head_cycle(send, read, rig.gate, cycles=rig.args.cycles, sleep=rig.sleep, rec=rec, clock=rig.clock)
    L.add("the gaze cycle ran (gate, dead-man, head free)", rec.get("why", "ok"), "ok", rec["ok"])
    print(f"  info  vendor head call ms {rec.get('send_ms')}, joint read ms {rec.get('read_ms')}, "
          f"tick ms {rec.get('tick_ms')}, {rec.get('wall_s')} s")
    if rec.get("ticks"):
        L.add("commanded speed peak (rad/s)", rec["peak_vel"], f"<= {nav_gaze.HEAD_VEL + 0.01}",
              rec["peak_vel"] <= nav_gaze.HEAD_VEL + 0.01)
        L.add("commanded acceleration peak (rad/s^2)", rec["peak_acc"], f"<= {nav_gaze.HEAD_ACC * 1.05:.2f}",
              rec["peak_acc"] <= nav_gaze.HEAD_ACC * 1.05)
        L.add("measured vs commanded, worst (rad)", rec["trail_max_rad"], f"<= {GAZE_TRAIL_RAD}",
              rig.fake or rec["trail_max_rad"] <= GAZE_TRAIL_RAD)


def st_gaze_g1(rig: Rig, L: Lines, out: Dict) -> None:
    """nav-gaze G1 (robot; base still, head only): a low box ~0.9 m ahead; the gaze cycle, and at every hold the floor
    watch's strip distance: each floor look straight ahead sees the box; the looks up / to the side keep it (memory,
    the "seen" replace rule) -- what the floor watch has is what the drive would stop for."""
    from roplay.runtime.navigation import nav_gaze
    from roplay.runtime.navigation.watch import strip_distance

    if rig.fake:
        L.add("a head camera (robot only: the twin bench is nav_gaze_twin)", False, True, False)
        return
    d = rig.driver()
    fl = d.guard.floor if d.guard is not None else None
    if fl is None:
        L.add("floor watch attached (ROPLAY_NAV_FLOOR not 0, head feed up)", None, "attached", False)
        return
    fl.replace_seen = True
    send, read = rig.head_io()
    rig.typed.ask("a low box (10-20 cm tall) on the floor ~0.9 m straight ahead; base still; e-stop in hand. Enter")
    holds: List[Dict] = []
    out["g1"] = rec = {"floor_reads": holds}

    def on_hold(name: str, yaw: float, pitch: float) -> None:
        got = []
        for _ in range(6):  # ~0.3 s of watch ticks at the hold
            got.append(strip_distance(fl.obstacles((1.0, 0.0), 0.0), (1.0, 0.0)))
            rig.sleep(0.05)
        dist = next((x for x in reversed(got) if x is not None), None)
        holds.append({"name": name, "yaw": round(yaw, 3), "pitch": round(pitch, 3),
                      "dist": None if dist is None else round(dist, 3), "near_x": fl.stats.near_x})
    nav_gaze.head_cycle(send, read, rig.gate, cycles=rig.args.cycles, sleep=rig.sleep, on_hold=on_hold, rec=rec,
                        clock=rig.clock)
    L.add("the gaze cycle ran", rec.get("why", "ok"), "ok", rec["ok"])
    floor = [h for h in holds if h["name"] == "floor"]
    L.add("the box seen at every straight-ahead floor look", f"{sum(h['dist'] is not None for h in floor)}/{len(floor)}",
          "all", bool(floor) and all(h["dist"] is not None for h in floor))
    other = [h for h in holds if h["name"] != "floor"]
    L.add("kept while looking up / aside (memory)", f"{sum(h['dist'] is not None for h in other)}/{len(other)}", "all",
          bool(other) and all(h["dist"] is not None for h in other))


def st_gaze_g3(rig: Rig, L: Lines, out: Dict) -> None:
    """nav-gaze G3 (ROPLAY_NAV_GAZE=1, supervised): drive_path from here --dist m ahead, then 1 m to the left (our
    velocity drive at the ceiling, the watch): the head looks into the turn before the base turns, floor looks on the
    way, the speed capped by the floor's freshness. Needs ~--dist + 0.8 m clear ahead and 1.4 m to the left."""
    from roplay.runtime.navigation import nav_gaze

    d = rig.driver(_lim(rig))
    if d.gaze is None:
        L.add(f"nav-gaze on ({nav_gaze.FLAG_ENV}=1)", False, True, False)
        return
    p = d.poses.pose()
    if p is None:
        L.add("localised (map pose)", None, "a pose", False)
        return
    c, s_ = math.cos(p[2]), math.sin(p[2])
    a = (p[0] + rig.args.dist * c, p[1] + rig.args.dist * s_)
    b = (a[0] - 1.0 * s_, a[1] + 1.0 * c)
    rig.typed.ask(f"clear floor {rig.args.dist + 0.8:.1f} m ahead and 1.4 m to the left after it; e-stop in hand. Enter")
    sent: List[float] = []
    done = threading.Event()

    def watch():  # the commanded speed (the twist sent), as follow's line reads it
        while not done.is_set():
            sent.append(d.v_now)
            time.sleep(0.02)
    threading.Thread(target=watch, daemon=True).start()
    r, _ = run_job(rig, lambda ev: d.drive_path([p[:2], a, b], ev, goal_yaw=p[2] + math.pi / 2))
    done.set()
    sm = d.gaze.summary()
    out.update(status=r.status, why=r.why, measured_max_speed=r.max_speed, gaze={**sm, "log": d.gaze.log[-1200:]})
    L.add("drove the path", r.status, "done", r.status == "done")
    top = max(sent) if sent else 0.0
    L.add("commanded speed never over the ceiling (m/s)", round(top, 3), d.lim.vx, top <= d.lim.vx + 1e-9)
    L.add("floor looks on the way", sm["floor_looks"], ">= 2", sm["floor_looks"] >= 2)
    turned = [x for x in d.gaze.log if x["yaw"] > 0.3]
    L.add("the head looked left into the turn", len(turned) > 0, True, len(turned) > 0)


class _Cruise:
    """gaze-live's driver for the gaze: the real driver's poses, person, LiDAR / floor watch, but reporting a velocity
    job cruising at --speed (mode smart, v_now) -- the base itself is never commanded (no twist, no chassis mode)."""

    def __init__(self, d: real_nav.RealNavDriver, v: float, t0: float):
        self.d, self.v_now, self.mode, self.job_kind, self.job_t0, self.path_now = d, v, "smart", "follow", t0, None
        self.lim, self.person, self.guard, self.poses, self.clock = d.lim, d.person, d.guard, d.poses, d.clock
        self.v_want = 0.0
        self.on_close: List[Callable[[], None]] = []
        self.speed_cap = None
        self.gaze = None

    def _follow_pose(self):
        return self.d._follow_pose()


GAZE_LIVE_SPEED = 0.3  # m/s the base pretends to cruise at in gaze-live (the ceiling: the floor looks' worst case)


def st_gaze_live(rig: Rig, L: Lines, out: Dict) -> None:
    """nav-gaze, live and base-still (user 12-18: "dynamic head moving instead of a hardcoded sequence"; then "glance,
    find the person, figure out what needs to be done, glance there, check, move, look back up"): the gaze exactly as
    while following, with a SHADOW follow controller deciding on the real (still) base when it would move and how fast
    (through the gaze's start gate and speed cap, as real_nav does) -- the floor's clock runs only while it would. The
    base never moves: no chassis mode, no twist. `--policy periodic` (ROPLAY_NAV_GAZE_POLICY) runs the 12-17 schedule
    with the old pretended 0.3 m/s cruise, for comparison. Every tick is logged (head command / target, mode, why,
    urgencies, the shadow's want / speed, the person seen and by what, the bearing to them)."""
    import numpy as np

    from roplay.runtime.navigation import nav_gaze
    from roplay.runtime.navigation.follow import FollowController

    pol = nav_gaze.policy()
    d = rig.driver(_lim(rig))
    d.person = src = _person(rig, d)
    send, read = rig.head_io()
    t0 = rig.clock()
    cr = _Cruise(d, 0.0, t0)
    gh = nav_gaze.GazeHead(cr, send, read, rig.gate, None, clock=rig.clock)
    gh.joints = rig.all_joints()  # (the camera as the robot stands: crouch vs upright)
    gh.twin_floor = d.guard is None or d.guard.floor is None  # (the fake: no head camera)
    if d.guard is not None and d.guard.floor is not None:
        d.guard.floor.replace_seen = True
    cr.gaze = gh
    nav_gaze.wire_person(cr)
    if hasattr(src.tracker, "lidar_alone_s"):
        from roplay.runtime.navigation.person_tracker import LIDAR_ALONE_S

        src.tracker.lidar_alone_s = LIDAR_ALONE_S
    row: Dict[str, Any] = {}
    gh.extra = lambda: dict(row)
    out["live"] = {"policy": pol}
    rig.typed.ask("base still (it won't move: no twist is sent); stand ~2 m in front, then walk round the room 1-4 m "
                  "from the robot -- stand, walk away, come back; put a low box near its front once. e-stop in hand. "
                  "Enter")
    p = d._follow_pose()
    if p is None or not src.start(0.0, p):
        out["live"].update(summary=gh.summary(), enrol_tries=getattr(src, "enrol_tries", None))
        L.add("enrolled the person in front (the look up, then up to 8 s)", False, True, False)
        print(f"  info  the look up sent {gh.look_sent} head steps; {getattr(src, 'enrol_tries', None)} enrol tries")
        gh.close()
        return
    out["live"]["enrol"] = {"look_sent": gh.look_sent, "tries": getattr(src, "enrol_tries", None),
                            "cam": gh.summary()["cam"]}
    ctl = FollowController(d.lim)
    ctl.start(0.0, src.where())
    ev = threading.Event()
    v_exec, last, held, would = 0.0, None, 0.0, 0.0
    try:
        while rig.clock() - t0 < rig.args.secs and not rig.typed.stop.is_set():
            d._wait(ev, gh.dt)
            now = rig.clock()
            t = now - t0
            dt = gh.dt if last is None else max(1e-3, now - last)
            last = now
            pose = d._follow_pose()
            if pose is None:
                continue
            seen = src.update(t, pose)
            cmd = ctl.step(t, dt, pose, seen)  # the shadow: what follow would command now
            if pol == nav_gaze.PERIODIC:
                want = v_exec = GAZE_LIVE_SPEED
            else:
                want = cmd.v
                fpose = gh.floor_pose or pose
                cap = gh.sched.speed_cap(now, fpose, d.lim.vx, v_now=v_exec) if gh.sched is not None else 0.0
                v_exec = min(want, cap) if want > 0 else 0.0
                ctl.v = v_exec  # (the controller ramps from what would really have been sent)
                held += dt if want > nav_gaze.MOVING_V and v_exec < 1e-6 else 0.0
            would += dt if want > nav_gaze.MOVING_V else 0.0
            cr.v_now, cr.v_want = v_exec, want
            gh.pretend_v = v_exec
            tr = src.tracker.track
            bear = None if tr is None else math.atan2(tr.y - pose[1], tr.x - pose[0]) - pose[2]
            row.update(seen=seen is not None, src=getattr(src.last, "source", None), want=round(want, 3),
                       v=round(v_exec, 3), state=cmd.state,
                       bearing=None if bear is None else round(math.atan2(math.sin(bear), math.cos(bear)), 3))
            if d.guard is not None and int(t / gh.dt) % 2 == 0:  # the watch's flags at 10 Hz
                d.guard.check((1.0, 0.0), max(v_exec, 0.1), math.inf)
            gh.tick()
    finally:
        gh.close()
    log = gh.log
    sm = gh.summary()
    out["live"].update(summary=sm, log=log[-2400:], would_move_s=round(would, 1), start_held_s=round(held, 1))
    n = max(1, len(log))
    reach = [x for x in log if x.get("bearing") is not None and abs(x["bearing"]) <= nav_gaze.HEAD_YAW_MAX + 0.6]
    head = sum(1 for x in reach if x.get("src") in ("head", "head+lidar")) / max(1, len(reach))
    tracked = sum(1 for x in log if x.get("seen")) / n
    down = sum(1 for x in log if x["mode"] == "floor") / n
    idle_looks = sum(1 for x in log if x["mode"] == "floor" and x.get("want", 1) <= nav_gaze.MOVING_V
                     and x.get("v", 1) <= nav_gaze.MOVING_V and x.get("why") in ("must", "period", "flag", "turn"))
    antic = sum(1 for x in log if x.get("why") == "antic")
    holds, cur = [], None
    for x in log:
        h = x.get("want", 0) > nav_gaze.MOVING_V and x.get("v", 0) < 1e-6
        if h and cur is None:
            cur = x["t"]
        if not h and cur is not None:
            holds.append(x["t"] - cur)
            cur = None
    out["live"]["start_holds_s"] = [round(h, 2) for h in holds]
    L.add("person tracked (head or LiDAR), share of ticks", round(tracked, 3), f">= {GAZE_TRACKED_BAR}",
          tracked >= GAZE_TRACKED_BAR)
    L.add("person seen by the head while within its reach, share", round(head, 3), f">= {GAZE_HEAD_BAR}",
          head >= GAZE_HEAD_BAR)
    print(f"  info  head down {down:.3f} of the time; floor looks {sm['floor_looks']} (deepened {sm['deepened']}); "
          f"the shadow follow would have moved {would:.1f} s, its starts held for a look {held:.1f} s")
    if pol == nav_gaze.INTENT:
        L.add("floor looks started while the base would stand (intent: none)", idle_looks, "0", idle_looks == 0)
        if holds:
            p90 = sorted(holds)[int(0.9 * (len(holds) - 1))]
            L.add("a start held for its look, p90 (s)", round(p90, 2), f"<= {GAZE_START_P90_S}", p90 <= GAZE_START_P90_S)
        print(f"  info  start looks ahead of the controller (the person walking away): {antic} ticks")
    if len(log) > 3:
        ts = np.array([x["t"] for x in log])
        dtv = np.maximum(np.diff(ts), 1e-3)
        peaks = []
        for k in ("yaw", "pitch"):
            q = np.array([x[k] for x in log])
            v = np.diff(q) / dtv  # (the head's path advances by the wall time each tick took)
            a = np.diff(v) / dtv[1:]
            peaks.append((float(np.abs(v).max()), float(np.abs(a).max()) if len(a) else 0.0))
        vmax, amax = max(x[0] for x in peaks), max(x[1] for x in peaks)
        L.add("head commanded speed peak (rad/s)", round(vmax, 3), f"<= {nav_gaze.HEAD_VEL + 0.01}",
              vmax <= nav_gaze.HEAD_VEL + 0.01)
        L.add("head commanded acceleration peak (rad/s^2)", round(amax, 2), f"<= {nav_gaze.HEAD_ACC * 1.05:.2f}",
              amax <= nav_gaze.HEAD_ACC * 1.05)
        print(f"  info  tick period ms p50 {float(np.median(dtv)) * 1e3:.1f}, max {float(dtv.max()) * 1e3:.1f}")


# the honest bars (12-18, docs/research/nav_gaze_intent.md): the head can't see behind its yaw reach, and the head
# detector itself finds a framed person ~75 % of frames at robot 1's crouch (the 12-17 log: aimed -> 75.5 %, not -> 2 %)
GAZE_TRACKED_BAR = 0.95  # share of ticks the person is tracked by the head or the LiDAR torso
GAZE_HEAD_BAR = 0.70  # share of ticks within the head's reach that the head camera itself sees them
GAZE_START_P90_S = 2.0  # s a start waits for its look, p90 (a person glances in ~0.5-1 s; 12-18 robot: p50 0.6, p90 1.8)


GAZE_TRAIL_RAD = 0.1  # rad: G0's measured-vs-commanded bar (0.66 rad/s x a ~0.1 s servo lag + a margin; H0 measures it)


# what to do after each stage: (on pass, on fail); printed as the stage's last line
NEXT = {
    "status": ("next: check (one verdict), then reloc", "fix the FAIL lines (their row in the runbook), then status again"),
    "check": ("next: the motion rows in order (goto, velmode, brake; nav4: speed, floor, arrive)",
              "do the VERDICT's fix, then check again"),
    "map-start": ("next: drive the loop with the step pad, back to the tape, then map-stop --yes", "see row 1"),
    "map-stop": ("next: reloc --tries 5 on the home tape", "map-stop again; check get_all_map in status"),
    "reloc": ("next: repeat (or goto --dist 1.0 --supervised)", "see row 2: write down loc_state / confidence"),
    "repeat": ("next: goto --dist 1.0 --supervised", "write down the scatter, tell us before goto"),
    "goto": ("next: places teach x3, then places tour --supervised", "see row 4 (refusal reason, collision wait)"),
    "places": ("next: velmode --speed 0.2 (row 6); room-1: arrive --place <name> --supervised (T1)",
               "see row 5: places file and map id"),
    "velmode": ("next: brake --speed 0.3", "see row 6: mode numbers / vendor check"),
    "brake": ("next: speed --dist 2.0 (S1), then track", "stop here: send summary.json (row 7)"),
    "track": ("next: follow --secs 60", "send summary.json (row 8)"),
    "follow": ("next: the voice session (test 11)", "send summary.json (row 9)"),
    "explore": ("next: reloc --tries 3 on the new map (E2)", "see row E1"),
    "look": ("next: places suggested, then places accept-all (or accept ID --as NAME / reject ID), or the Places page (L2)",
             "send summary.json (look_ms, suggestions): see row L1 / docs/nav_room1_runbook.md"),
    "find": ("next: the next T row (docs/nav_room1_runbook.md)", "send summary.json (steps, events): see the T rows"),
    "speed": ("next: floor (D1)", "read the VERDICT (a TWIST_GAIN only if it says the base overshoots), then speed again; send summary.json"),
    "floor": ("next: brake --speed 0.3 with a 15 cm box (D2: the floor watch must stop it)", "see row D1"),
    "arrive": ("next: arrive --place <a table spot> --supervised (A2), then the voice session", "see rows A1 / A2"),
    "doorway": ("next: the same at 0.76 m (--width 0.76), then a real door", "send summary.json (doorway: events, ticks)"),
    "person-view": ("next: track --secs 120 (N6), then follow", "send summary.json (person_view: view_top, tops)"),
    "gaze-g0": ("next: gaze-g1 (a low box ahead)", "send summary.json (g0: trail, peaks)"),
    "gaze-g1": ("next: ROPLAY_NAV_GAZE=1 follow --secs 60 (G2)", "send summary.json (g1: holds)"),
    "gaze-g3": ("next: the voice session with ROPLAY_NAV_GAZE=1", "send summary.json (gaze log)"),
    "gaze-live": ("next: ROPLAY_NAV_GAZE=1 follow --secs 60 (G2)", "send summary.json (live.log)"),
}


STAGES = {"status": st_status, "map-start": lambda r, L, o: st_map(r, L, o, True),
          "map-stop": lambda r, L, o: st_map(r, L, o, False), "reloc": st_reloc, "repeat": st_repeat, "goto": st_goto,
          "places": st_places, "velmode": st_velmode, "brake": st_brake, "track": st_track, "follow": st_follow,
          "explore": st_explore, "look": st_look, "find": st_find, "check": st_check, "speed": st_speed, "floor": st_floor,
          "arrive": st_arrive, "back": st_back, "person-view": st_person_view, "gaze-g0": st_gaze_g0, "gaze-g1": st_gaze_g1,
          "gaze-g3": st_gaze_g3, "gaze-live": st_gaze_live, "doorway": st_doorway, "pp-spot": st_pp_spot}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=list(STAGES) + ["_twist"])
    ap.add_argument("action", nargs="?", default="list",
                    help="places: list | teach | tour | suggested | accept | accept-all | reject")
    ap.add_argument("name", nargs="?", default="", help="places teach: the name")
    ap.add_argument("--fake", action="store_true", help="the fake vendor GDK (rehearsal; no robot)")
    ap.add_argument("--speedup", type=float, default=FAKE_SPEEDUP)
    ap.add_argument("--yes", action="store_true", help="map-start / map-stop: the user OKed changing the SLAM state")
    ap.add_argument("--yes-all", action="store_true", help="no prompts (unattended rehearsal)")
    ap.add_argument("--tries", type=int, default=5)
    ap.add_argument("--at", type=float, nargs=3, metavar=("X", "Y", "YAW_DEG"), help="reloc pose (default: home)")
    ap.add_argument("--marks", type=int, default=3)
    ap.add_argument("--visits", type=int, default=3)
    ap.add_argument("--dist", type=float, default=1.0)
    ap.add_argument("--width", type=float, default=0.80, help="doorway: the gap's clear width, tape-measured (m)")
    ap.add_argument("--place", default="", help="goto / arrive: a place name (arrive: home by default)")
    ap.add_argument("--supervised", action="store_true",
                    help="someone at the e-stop: normal_navi (the vendor's 0.7 m/s) allowed under our 0.3 ceiling")
    ap.add_argument("--stop-test", action="store_true", help="goto: cancel by itself after STOP_TEST_S")
    ap.add_argument("--speed-setting", default="ceiling", help="base_limits.SPEEDS: ceiling (0.3) / vendor (0.7, after N4)")
    ap.add_argument("--speed", type=float, default=0.2)
    ap.add_argument("--secs", type=float, default=8.0)
    ap.add_argument("--bound", type=float, default=5.0, help="explore: the room bound, +-m round home")
    ap.add_argument("--budget", type=float, default=600.0, help="explore: the time budget, s")
    ap.add_argument("--cycles", type=int, default=2, help="gaze-g0 / g1: times through the gaze moves")
    ap.add_argument("--turns", type=int, default=12, help="look: headings of the look-around (0: step-pad for --secs)")
    ap.add_argument("--as", dest="as_name", default="", help="places accept: the name to give the place")
    ap.add_argument("--item", default="soda can", help="find: what to look for")
    ap.add_argument("--where", default="", help="find: a place to look at first")
    ap.add_argument("--forget", action="store_true", help="find: clear the item's memory first (T3: never seen)")
    ap.add_argument("--room1", action="store_true", help="--fake: robot 1's room (room1_twin) with its head camera")
    ap.add_argument("--room1-at", type=float, nargs=3, metavar=("X", "Y", "YAW_DEG"), default=None,
                    help="--fake --room1: where the base starts (world = map; default home)")
    ap.add_argument("--pproom", type=int, default=None, help="--fake: the bench's ping pong room (seed), for pp-spot")
    ap.add_argument("--end", default="auto", choices=["auto", "near", "far"],
                    help="pp-spot: the person's end (auto: seen in the looks; near: the end nearer the robot)")
    ap.add_argument("--room1-can", default="table", choices=["table", "shelf", "conveyor belt", "none"],
                    help="--fake --room1: where the soda can stands")
    args = ap.parse_args(argv)
    from roplay.rally.cpu_budget import _fmt, widen_to_cgroup
    widened = widen_to_cgroup()  # 12-16: the vendor's 11-13 affinity pin outlives a widened user.slice; children inherit
    if widened:
        print(f"cpus: {_fmt(widened[0])} -> {_fmt(widened[1])} (all the cores our cgroup allows)", flush=True)
    if args.stage == "_twist":
        return st_twist_child(args)
    rig = Rig(args)
    L, out = Lines(), {"stage": args.stage, "fake": args.fake, "args": vars(args), "started": time.time()}
    d = out_dir(args.stage + ("_fake" if args.fake else ""))
    print(f"[nav_robot] {args.stage} -> {d}", flush=True)
    rig.dir = d
    import signal

    def _term(signum, _frame):  # `timeout` / kill: end the stage through the finally below, which writes the summary
        raise SystemExit(f"signal {signum}")
    signal.signal(signal.SIGTERM, _term)
    (d / "summary.json").write_text(json.dumps({**out, "lines": [], "passed": False, "running": True}, default=str))
    try:
        STAGES[args.stage](rig, L, out)
    except BaseException as e:  # noqa: BLE001 -- the summary is written whatever happened (12-18: a SIGTERM left none)
        L.add("stage ran", f"{type(e).__name__}: {e}", "no exception", False)
    finally:
        try:
            if rig._driver is not None:
                out["budget"] = rig._driver.budget.summary()
                out["events"] = rig._driver.events
                if rig._driver.ticks:  # nav-smooth: the last velocity drive, tick by tick (real_nav.RealNavDriver._tick)
                    out["ticks"] = list(rig._driver.ticks)
            if getattr(rig._driver, "gaze", None) is not None:
                out.setdefault("gaze", {**rig._driver.gaze.summary(), "log": rig._driver.gaze.log[-1200:]})
        finally:
            # the summary before rig.close (a close that hangs on the vendor's threads must not cost it)
            out.update(lines=L.rows, passed=L.ok(), ended=time.time())
            (d / "summary.json").write_text(json.dumps(out, indent=1, default=str))
            rig.close()
    print(f"[nav_robot] {'ALL PASSED' if L.ok() else 'NOT PASSED'}: {sum(r['ok'] for r in L.rows)}/{len(L.rows)} "
          f"-> {d / 'summary.json'}", flush=True)
    nxt = NEXT.get(args.stage)
    if nxt:
        print(f"[nav_robot] {nxt[0] if L.ok() else nxt[1]}", flush=True)
    return 0 if L.ok() else 1


if __name__ == "__main__":
    # 12-17 robot: the vendor GDK's threads abort at interpreter teardown ("terminate called without an active
    # exception", core dump) after the summary is written, which turned every exit code into 134. Leave without
    # the teardown: the summary and the stage's result code are already final.
    _code = main()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(int(_code or 0))
