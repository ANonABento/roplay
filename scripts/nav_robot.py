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
    python scripts/nav_robot.py look --secs 60               # nav3 L1: head looks + SAM 3 text head: ms, GPU share, words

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

from roplay.runtime.navigation import real_nav  # noqa: E402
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
TRACK_HZ = 10.0  # Hz, the head feed's rate (configs/social/head.yaml)
FAKE_SPEEDUP = 5.0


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
        self.typed = Typed(auto=args.fake or args.yes_all)
        if self.fake:
            from roplay.runtime.navigation.fake_vendor import Box, FakeGate, FakeWorld

            self.world = FakeWorld(speedup=args.speedup).start()
            if args.stage not in ("map-start", "map-stop"):
                self.world.localised = True
            if args.stage in ("brake", "velmode"):
                self.world.obstacles.append(Box(1.6, 0.0))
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
        d = self._driver
        d.lim, d.supervised, d.person = lim or d.lim, supervised, person or d.person
        return d

    def places(self):
        return real_nav.robot_places(self.v.map_id(), DATA.joinpath(*real_nav.MAPS_DIR))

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
        link = real_nav.TwistLink(d.v, d.clock, budget=d.budget, wait=d._wait)
        t0, ev = rig.clock(), threading.Event()
        d.guard.reset()
        while rig.clock() - t0 < secs:
            d._wait(ev, 1.0 / VEL_HZ)
            d.gate.active(d.who)
            if (g := d.gate.state()) or rig.typed.stop.is_set():
                got["why"] = f"gate {g}" if g else "typed stop"
                break
            v = d.guard.check((1.0, 0.0), speed, math.inf)
            p = d.poses.pose()
            log.append({"t": rig.clock() - t0, "pose": p, "dist": v.distance, "stop": v.stop, "speed": d.poses.speed()})
            if watch and v.stop:
                got.update(why="our watch", at=p, dist=v.distance, speed=d.poses.speed())
                break
            if not watch and v.distance is not None and v.distance < stopping_distance(speed):  # backstop (see above)
                got.update(why="our backstop (the vendor's check let it through)", at=p, dist=v.distance,
                           speed=d.poses.speed(), backstop=True)
                break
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
    out["box"] = {"got": got, "log": log[-200:]}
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
    out.update(got=got, brake_m=brake, decel=decel, gap_after=v.distance, log=log[-200:])
    L.add("our watch stopped it", got["why"], "our watch", got["why"] == "our watch")
    L.add("gap after the stop (m)", None if v.distance is None else round(v.distance, 3), f">= {PASS['brake_gap_m']}",
          v.distance is not None and v.distance >= PASS["brake_gap_m"])
    print(f"  info  braking {brake and round(brake, 3)} m from {got.get('speed', 0):.2f} m/s: {decel and round(decel, 2)} "
          "m/s^2 (replaces watch.DECEL's 0.5 guess once repeated)")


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
    from types import SimpleNamespace

    from roplay.perception.eyes.scene import HeadFrames
    from roplay.runtime.g2.head_feed import real_feed

    g = rig.g
    cam = g.Camera([g.CameraType.kHeadColor, g.CameraType.kHeadDepth])
    feed = real_feed(SimpleNamespace(g2=rig.g2, robot=rig.v.robot, profile=rig.profile(), head_camera=lambda: cam))

    def frames():
        if feed.frames() is None or (dp := feed.depth()) is None or dp.raw is None:
            return None
        return HeadFrames(None, [dp.raw], dict(dp.joints or {}))
    return real_nav.TrackerSource(real_nav.head_lidar_detect(frames, d.guard.scans, rig.profile(), d.guard.watch.base_z))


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
    d = rig.driver(_lim(rig))
    d.person = _person(rig, d)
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
    L.add("ended by the stop", r.status, "stopped", r.status == "stopped")
    L.add("stop -> zero twist ms", None if r.stop_ms is None else round(r.stop_ms, 1), PASS["stop_cancel_ms"],
          r.stop_ms is not None and r.stop_ms <= PASS["stop_cancel_ms"])
    L.add("speed never over the ceiling (m/s)", round(r.max_speed, 3), d.lim.vx, r.max_speed <= d.lim.vx + 1e-9)
    if gaps:
        L.add("closest (m)", round(min(gaps), 3), f">= {PED_STOP - 0.05}", min(gaps) >= PED_STOP - 0.05)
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
    """nav3 L1 (robot only): head looks through the head feed + SAM 3's text head every few seconds while the operator
    step-pads the base round the room: ms per look, the GPU share at the drive's look rate, what was suggested."""
    import numpy as np

    from roplay.runtime.navigation.detect import ITEM_WORDS, LANDMARKS, Sam3Detector
    from roplay.runtime.navigation.landmarks import LOOK_EVERY_M, LandmarkRig
    from roplay.runtime.navigation.robot_eyes import head_grab

    if rig.fake:
        L.add("a head camera (robot only: the fake has none)", False, True, False)
        return
    from roplay.runtime.g2.head_feed import real_feed

    d = rig.driver()
    feed = real_feed(rig.v.robot)

    def frames():
        got = feed.frames()
        dp = feed.depth()
        return None if got is None or dp is None or dp.raw is None else (got[1], dp.raw, dict(dp.joints or {}))
    lrig = LandmarkRig(head_grab(frames, d.status_pose), Sam3Detector(), None, LANDMARKS + ITEM_WORDS, clock=time.time)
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
    out.update(looks=n, look_ms=ms, errors=lrig.errors[:10], suggestions=[
        {"label": s.label, "x": s.x, "y": s.y, "hits": s.hits, "misses": s.misses} for s in sugg])
    L.add("looks taken", n, ">= 5", n >= 5)
    L.add("look s p95", None if p95 is None else round(p95, 3), PASS["look_s_p95"], p95 is not None and p95 <= PASS["look_s_p95"])
    L.add(f"GPU share at a look per {LOOK_EVERY_M} m", None if share is None else round(share, 3), PASS["look_gpu_share"],
          share is not None and share <= PASS["look_gpu_share"])
    L.add("landmarks suggested (operator: right ones?)", [s.label for s in sugg], ">= 1", bool(sugg))


STAGES = {"status": st_status, "map-start": lambda r, L, o: st_map(r, L, o, True),
          "map-stop": lambda r, L, o: st_map(r, L, o, False), "reloc": st_reloc, "repeat": st_repeat, "goto": st_goto,
          "places": st_places, "velmode": st_velmode, "brake": st_brake, "track": st_track, "follow": st_follow,
          "explore": st_explore, "look": st_look}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=list(STAGES) + ["_twist"])
    ap.add_argument("action", nargs="?", default="list", help="places: list | teach | tour")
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
    ap.add_argument("--place", default="")
    ap.add_argument("--supervised", action="store_true",
                    help="someone at the e-stop: normal_navi (the vendor's 0.7 m/s) allowed under our 0.3 ceiling")
    ap.add_argument("--stop-test", action="store_true", help="goto: cancel by itself after STOP_TEST_S")
    ap.add_argument("--speed-setting", default="ceiling", help="base_limits.SPEEDS: ceiling (0.3) / vendor (0.7, after N4)")
    ap.add_argument("--speed", type=float, default=0.2)
    ap.add_argument("--secs", type=float, default=8.0)
    ap.add_argument("--bound", type=float, default=5.0, help="explore: the room bound, +-m round home")
    ap.add_argument("--budget", type=float, default=600.0, help="explore: the time budget, s")
    args = ap.parse_args(argv)
    if args.stage == "_twist":
        return st_twist_child(args)
    rig = Rig(args)
    L, out = Lines(), {"stage": args.stage, "fake": args.fake, "args": vars(args), "started": time.time()}
    d = out_dir(args.stage + ("_fake" if args.fake else ""))
    print(f"[nav_robot] {args.stage} -> {d}", flush=True)
    try:
        STAGES[args.stage](rig, L, out)
    except Exception as e:  # noqa: BLE001 -- the summary is written whatever happened
        L.add("stage ran", f"{type(e).__name__}: {e}", "no exception", False)
    finally:
        if rig._driver is not None:
            out["budget"] = rig._driver.budget.summary()
            out["events"] = rig._driver.events
        rig.close()
    out.update(lines=L.rows, passed=L.ok(), ended=time.time())
    (d / "summary.json").write_text(json.dumps(out, indent=1, default=str))
    print(f"[nav_robot] {'ALL PASSED' if L.ok() else 'NOT PASSED'}: {sum(r['ok'] for r in L.rows)}/{len(L.rows)} "
          f"-> {d / 'summary.json'}", flush=True)
    return 0 if L.ok() else 1


if __name__ == "__main__":
    sys.exit(main())
