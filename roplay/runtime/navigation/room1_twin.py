"""Robot 1's room in the twin (user 12-17: "a conveyor belt, a table and a shelf, plus walls") and the T1-T3
rehearsal on today's code: the fake vendor GDK sensing the MuJoCo room (ray-cast LiDAR, the planner's goal margin),
`real_nav` on top, the landmark rig looking through the head camera model, the same wiring as the robot's.

    python -m roplay.runtime.navigation.room1_twin --out results/nav_twin/room1.json            # default margins
    ROPLAY_NAV_TIGHT=1 python -m roplay.runtime.navigation.room1_twin --out results/nav_twin/room1_tight.json

**The room is map 4's now** (nav-goto2, 12-18: `room1()` = `room1_map4()`, built by simbench_room1 from
data/robot/nav_1217/map4: the walls from the occupancy grid the point cloud backs, the one flat top as the table --
UNCONFIRMED: its 0.87 m top may be the conveyor --, the conveyor belt and the shelf placed by the generator's rules
since the map shows neither). The old assumed room below stays behind ROPLAY_ROOM1_OLD=1 / `room1(old=True)`.

**The old room (assumed; robot data below).** A 7 x 7 m box (the orchestrator's size for map 4's room), home (the taped
mark, the map origin) 2 m from the west wall facing +x (east). A **table** 0.8 m deep x 1.2 m long on legs (top 0.75 m)
1.8 m ahead of home, a little to the right; a **conveyor belt** 3.0 m long x 0.6 m wide, belt top 0.85 m, on legs,
5 cm off the north wall; a **wire shelf** 1.0 m wide x 0.45 m deep, decks at 0.30 / 0.75 / 1.20 m, 5 cm off the east
wall. What the robot's recordings say (data/robot/nav_1217: the 12-18 watch recordings' LiDAR at the first map pose
of each follow run): an enclosure of posts and rails ~5.5 m x ~4 m round the follow area (x -2.8..2.9, y -2.2..2.0
on the map), more returns up to ~6 m beyond it, the robot's poses within 1.4 m of home; the 12-15 runbook: home 0.57 m
from a table edge (then), the map leg refused by a table 0.97 m ahead. Not enough to place the conveyor or the shelf:
replace ROOM / TABLE / CONVEYOR / SHELF from map 4's grid (`nav_robot.py status` raw) when it is read.

**The robot-faithful look** (`grab`): the session's find has no head mover (nav_lane.robot_finder; robot_eyes.head_grab
skips a look at another yaw and never sets the pitch), so the twin camera stays at the head's drive pitch
(ROBOT_HEAD_PITCH, the home pose's 0.3535 rad: 44 deg down) and looks at other yaws are skipped, as on the robot.

**The run** (one sequence, as the robot session would do it):
1. L: the look-around at home (look_around.py: 12 headings), the can on the table -> landmarks.json + objects.json.
2. accept: every suggestion (look_around.accept, the script path).
3. T1: go_to "table", "shelf", "conveyor" (places.resolve on the word, real_nav.go_to with the place: the stand-off
   arrival + final approach + dock). Graded on the truth: base_link -> the furniture's near face (the pick stance
   wants 0.46 m: places.STANDOFF, the demo booths' and every twin pick's), the front gap, the side offset, contacts.
4. T2: "find the soda can" from the conveyor: the memory of the look (seen once, > 30 s ago) -> drives there, looks.
5. T3: the can moved to the shelf (or conveyor) and the memory cleared: the search over the places.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

# --- the room before nav-goto2 (assumed, 7 x 7 m): kept behind ROPLAY_ROOM1_OLD=1 / room1(old=True) -------------------
OLD_ROOM = (-2.0, 5.0, -3.5, 3.5)  # m, interior x0, x1, y0, y1 (home at the origin facing +x)
OLD_TABLE = dict(x=2.2, y=-0.6, depth=0.8, length=1.2, top=0.75)  # depth along x
OLD_CONVEYOR = dict(x=1.5, y=3.5 - 0.05 - 0.30, length=3.0, width=0.6, top=0.85, frame=0.15)  # along x, by the north wall
OLD_SHELF = dict(x=5.0 - 0.05 - 0.225, y=-1.5, depth=0.45, width=1.0, decks=(0.30, 0.75, 1.20))  # by the east wall
OLD_ENV = "ROPLAY_ROOM1_OLD"  # "1": the assumed 7 x 7 m room (old benches, tests written against it)
# --- the room from map 4 (nav-goto2, 12-18: simbench_room1, data/robot/nav_1217/map4; 20 cells/m, the grid shifted
# (-0.20, -0.175) m onto map.pcd). The walls are the map's occupied cells the point cloud backs; the one flat top in the
# map is THE TABLE here, but its 0.87 m top is the conveyor's height, not a table's: UNCONFIRMED (check on the robot).
# Neither a conveyor belt nor a shelf can be told apart in the map: both are placed by the bench generator's rules
# against the enclosure's free walls (simbench_room1.room1_real seed MAP4_SEED) -- an assumption, not a measurement.
MAP4_SEED = 0
ROOM = (-2.78, 1.72, -1.93, 1.28)  # m: the largest box inside every wall line (simbench_room1.INNER)
TABLE = dict(x=1.0335, y=-0.1975, depth=0.649, length=1.227, top=0.865, confirmed=False)  # from map.pcd (depth along x)
CONVEYOR = dict(x=-2.38, y=-0.370, length=2.41, width=0.6, top=0.85, frame=0.15, along="y", placed=True)
SHELF = dict(x=-1.427, y=-1.605, depth=0.45, width=1.0, decks=(0.30, 0.75, 1.20), along="x", placed=True)


def old_on(env=None) -> bool:
    import os

    return (os.environ if env is None else env).get(OLD_ENV, "") == "1"
ROBOT_HEAD_PITCH = 0.3535  # rad: the home pose's head pitch (the drive pitch; every 12-18 recording's head joint 3)
SPEEDUP = 4.0
PUT_SETTLE_S = 1.2  # s (arrive_twin.PUT_SETTLE_S)
CONTACT_DT = 0.05
PICK_STANCE = 0.46  # m base_link -> the face the pick works at (places.STANDOFF; demo_booth_shelf.yaml standoff)
FRONT = 0.40  # m base_link -> the base's front (watch.FOOTPRINT)
TRUST_WAIT_S = 35.0  # s: T2 asked this long after the last sighting (find.TRUST_S 30: else it answers from memory alone)


def room1(old: Optional[bool] = None):
    """The room as a house_twin.House: map 4's (the walls, the table; the conveyor and the shelf placed) unless `old`
    / ROPLAY_ROOM1_OLD=1 (the assumed 7 x 7 m room, module doc). Without map 4's files (data/ is never committed): the
    old room, said in the log."""
    if old is None:
        old = old_on()
    if not old:
        try:
            return room1_map4()
        except (FileNotFoundError, OSError) as e:
            import logging

            logging.getLogger(__name__).warning("room1: map 4 not found (%s): the old assumed room", e)
    return room1_old()


def room1_map4(seed: int = MAP4_SEED):
    """Robot 1's room from map 4 (simbench_room1.room1_real: the map's walls and table, the conveyor and the shelf placed
    by the generator), without the bench's clutter and people: walls, the table, the conveyor belt, the shelf."""
    from roplay.runtime.navigation.house_twin import House
    from roplay.runtime.navigation.simbench_room1 import room1_real

    sc = room1_real(seed)
    h = sc.house
    keep = [s for s in h.solids if s.kind in ("mapcell", "wall", "furniture") and s.group != "walker"]
    return House(list(h.rooms), keep, list(h.landmarks), h.home, dict(h.surfaces))


def room1_old():
    """The assumed 7 x 7 m room (before nav-goto2)."""
    from roplay.runtime.navigation.house_twin import WALL_H, WALL_RGBA, WALL_T, House, Landmark, Solid, _legs

    ROOM, TABLE, CONVEYOR, SHELF = OLD_ROOM, OLD_TABLE, OLD_CONVEYOR, OLD_SHELF
    x0, x1, y0, y1 = ROOM
    t = WALL_T
    S: List = [Solid("wall_s", (x0 + x1) / 2, y0 - t / 2, (x1 - x0) / 2 + t, t / 2, 0.0, WALL_H, kind="wall", rgba=WALL_RGBA),
               Solid("wall_n", (x0 + x1) / 2, y1 + t / 2, (x1 - x0) / 2 + t, t / 2, 0.0, WALL_H, kind="wall", rgba=WALL_RGBA),
               Solid("wall_w", x0 - t / 2, (y0 + y1) / 2, t / 2, (y1 - y0) / 2, 0.0, WALL_H, kind="wall", rgba=WALL_RGBA),
               Solid("wall_e", x1 + t / 2, (y0 + y1) / 2, t / 2, (y1 - y0) / 2, 0.0, WALL_H, kind="wall", rgba=WALL_RGBA)]
    tb = (TABLE["x"], TABLE["y"], TABLE["depth"] / 2, TABLE["length"] / 2)
    S.append(Solid("table_top", *tb, TABLE["top"] - 0.03, TABLE["top"], label="table", rgba=(0.60, 0.42, 0.25, 1.0),
                   group="table"))
    _legs(S, "table", tb, TABLE["top"] - 0.03, "table", (0.40, 0.28, 0.18, 1.0))
    cv = (CONVEYOR["x"], CONVEYOR["y"], CONVEYOR["length"] / 2, CONVEYOR["width"] / 2)
    S.append(Solid("conveyor_belt", *cv, CONVEYOR["top"] - CONVEYOR["frame"], CONVEYOR["top"], label="conveyor belt",
                   rgba=(0.15, 0.15, 0.17, 1.0), group="conveyor belt"))
    _legs(S, "conveyor", cv, CONVEYOR["top"] - CONVEYOR["frame"], "conveyor belt", (0.55, 0.55, 0.58, 1.0), r=0.025)
    sh = (SHELF["x"], SHELF["y"], SHELF["depth"] / 2, SHELF["width"] / 2)
    for i, z in enumerate(SHELF["decks"]):
        S.append(Solid(f"shelf_deck{i}", *sh, z - 0.02, z, label="shelf", rgba=(0.70, 0.70, 0.72, 1.0), group="shelf"))
    _legs(S, "shelf", sh, SHELF["decks"][-1], "shelf", (0.55, 0.55, 0.58, 1.0), r=0.015)
    lms = [Landmark("table", tb[0], tb[1], 0.0, TABLE["depth"], TABLE["length"]),
           Landmark("conveyor belt", cv[0], cv[1], math.pi / 2, CONVEYOR["width"], CONVEYOR["length"]),
           Landmark("shelf", sh[0], sh[1], 0.0, SHELF["depth"], SHELF["width"])]
    surfaces = {"table": (tb[0], tb[1], tb[2], tb[3], TABLE["top"]),
                "conveyor belt": (cv[0], cv[1], cv[2], cv[3], CONVEYOR["top"]),
                "shelf": (sh[0], sh[1], sh[2], sh[3], SHELF["decks"][1])}
    return House([ROOM], S, lms, (0.0, 0.0, 0.0), surfaces)


def _rect_of(house, label: str):
    """(x, y, hx, hy) of a furniture's footprint (its top / deck solid: axis-aligned here)."""
    s = next(s for s in house.solids if s.label == label and s.hx > 0.1)
    return s.x, s.y, s.hx, s.hy


def grade_stance(house, label: str, pose) -> Dict:
    """Where the base stands against a furniture's face, on the truth: base_link -> the face it faces (along its
    heading), the front gap, how far off the face's middle sideways it is, the heading off square, and the nearest
    distance from the footprint to anything (contact <= 0)."""
    x, y, hx, hy = _rect_of(house, label)
    px, py, th = pose
    c, s = math.cos(th), math.sin(th)
    best = None
    for nx, ny, cx, cy, half in ((1, 0, x - hx, y, hy), (-1, 0, x + hx, y, hy), (0, 1, x, y - hy, hx), (0, -1, x, y + hy, hx)):
        # the face whose outward normal points at the robot (n: the direction into the furniture)
        d = (cx - px) * nx + (cy - py) * ny  # base_link -> the face along its normal
        if d <= 0:
            continue
        along = c * nx + s * ny  # cos of the heading vs the normal
        side = abs((px - cx) * (-ny) + (py - cy) * nx)
        cand = dict(face_m=round(d, 3), front_gap_m=round(d - FRONT, 3), side_off_m=round(side, 3),
                    off_middle_m=round(max(0.0, side - half), 3),
                    square_deg=round(math.degrees(math.acos(max(-1.0, min(1.0, along)))), 1))
        if best is None or along > best[0]:
            best = (along, cand)
    out = best[1] if best else {}
    out["clearance_m"] = round(float(house.footprint_clearance(tuple(pose))), 3)
    out["pick_ready"] = bool(out and abs(out["face_m"] - PICK_STANCE) <= 0.05 and out["square_deg"] <= 5.0
                             and out["side_off_m"] <= half_of(house, label) - 0.1)
    return out


def half_of(house, label: str) -> float:
    x, y, hx, hy = _rect_of(house, label)
    return max(hx, hy)


class _Contacts:
    def __init__(self, w, house, speedup):
        self.w, self.house, self.speedup = w, house, speedup
        self.min, self.n, self.stop = math.inf, 0, threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        last = -1.0
        while not self.stop.is_set():
            t = self.w.clock()
            if t - last >= CONTACT_DT:
                last = t
                c = self.house.footprint_clearance(self.w.true)
                self.min = min(self.min, c)
                self.n += c <= 0
            time.sleep(CONTACT_DT / self.speedup / 2)

    def close(self):
        self.stop.set()
        self.th.join(1.0)


def twin_rig(sim, w, d, memory, seed: int = 0, clock=None):
    """The robot-faithful landmark rig on the twin's head camera (module doc): yaw 0 only, the drive pitch, the
    detector's Thor time waited in sim time. `.render` (its GL thread: close the sim on it), `.skipped_yaw` ([n])."""
    from roplay.runtime.navigation.detect import ITEM_WORDS, LANDMARKS, TwinDetector
    from roplay.runtime.navigation.landmarks import ON_REQUEST, LandmarkRig, look_gpu_s

    words = LANDMARKS + ITEM_WORDS
    busy_s = look_gpu_s(len(words))
    render = ThreadPoolExecutor(1, thread_name_prefix="room1-render")  # (one GL thread: landmarks_twin's note)
    skipped = [0]

    from roplay.runtime.navigation.nav_gaze import LOOK_SETTLE_S, HeadMotion, find_head_on

    moves = find_head_on()  # nav-overnight (ROPLAY_FIND_HEAD=1): the gaze owner turns the head for find's looks
    head = HeadMotion(0.0, ROBOT_HEAD_PITCH)

    def grab(yaw: float = 0.0, pitch: Optional[float] = None):
        """The robot's look: the head stays where it is (yaw 0, the drive pitch); another yaw is skipped -- unless the
        head moves (ROPLAY_FIND_HEAD=1): then it travels there at the maker's envelope (sim time) and settles."""
        if abs(yaw) > 0.05 and not moves:
            skipped[0] += 1
            return None
        pose = d.poses.pose()
        if pose is None:
            return None
        yw, pt = (yaw, ROBOT_HEAD_PITCH if pitch is None else pitch) if moves else (0.0, ROBOT_HEAD_PITCH)
        if moves:
            w.wait(threading.Event(), head.time_to(yw, pt) + LOOK_SETTLE_S)
            head.reset(yw, pt)
        view = render.submit(sim.look, w.true, yw, pt).result()
        w.wait(threading.Event(), busy_s)  # the detector's time on the Thor (sim time)
        return view, pose
    det = TwinDetector(sim.labels, seed=seed)
    looks: List[Dict] = []
    detect = det.detect

    def logged(view, ws):  # (each look: where the base truly stood, what the detector said: the bench's own log)
        got = detect(view, ws)
        k = sim.labels.index("item:soda can") if "item:soda can" in sim.labels else None
        looks.append({"t": round(w.clock(), 1), "true": [round(v, 3) for v in w.true],
                      "can_px": int((view.seg == k).sum()) if k is not None else 0,
                      "said": sorted({d.label for d in got})})
        return got
    det.detect = logged
    rig = LandmarkRig(grab, det, memory, words, clock=clock or w.clock, mode=ON_REQUEST)
    rig.render, rig.skipped_yaw, rig.look_log = render, skipped, looks
    return rig


def run(seed: int = 0, speedup: float = SPEEDUP, t3_surface: str = "shelf", log=print) -> Dict:
    from roplay.runtime.navigation import look_around as la
    from roplay.runtime.navigation.fake_vendor import FakeWorld, fake_driver
    from roplay.runtime.navigation.find import driver_finder
    from roplay.runtime.navigation.house_twin import HouseSim
    from roplay.runtime.navigation.landmarks import grade
    from roplay.runtime.navigation.object_memory import ObjectMemory
    from roplay.runtime.navigation.places import PlaceMap
    from roplay.runtime.navigation.smooth import tight_on

    house = room1()
    sim = HouseSim(house, seed=seed)
    w = FakeWorld(speedup=speedup, seed=seed)
    w.scene = sim
    w.plan_paths = True  # normal_navi round the furniture, as the vendor's planner (fake_vendor._plan)
    w.start()
    drv_log: List[str] = []
    d, _, _gate = fake_driver(w, supervised=True, log=lambda s: drv_log.append(f"{w.clock():8.1f} {s}"))
    root = Path(tempfile.mkdtemp(prefix="room1_"))
    map_id = "4"
    places = PlaceMap(map_id, root)
    memory = ObjectMemory(map_id, root)
    rig = twin_rig(sim, w, d, memory, seed)
    render, looks_skipped = rig.render, rig.skipped_yaw
    out: Dict = {"seed": seed, "tight": tight_on(), "room": {"interior": ROOM, "table": TABLE, "conveyor": CONVEYOR,
                                                             "shelf": SHELF}, "head_pitch": ROBOT_HEAD_PITCH}
    contacts = _Contacts(w, house, speedup)
    lines: List[str] = []

    def say(s: str) -> None:
        lines.append(s)
        log(s)
    try:
        w.put(house.home)
        w.wait(threading.Event(), PUT_SETTLE_S)
        # the can on the table for the look-around (T2's "seen once")
        tx, ty, thx, thy, tz = house.surfaces["table"]
        can_at = (tx - thx + 0.15, ty + 0.1, tz)  # near the edge the robot faces from home
        sim.place_item("soda can", can_at)
        # --- L: look around once ---------------------------------------------------------------------------------
        t0 = w.clock()
        res = la.look_around(d, rig, turns=la.TURNS, clock=w.clock, log=say)
        items = la.persist(res, map_id, root)
        g = grade(res.suggestions, house.landmarks)
        out["look"] = {"status": res.status, "why": res.why, "looks": res.looks, "sim_s": round(w.clock() - t0, 1),
                       "turns": res.turns, "items_seen": res.items, "found": g["found"], "false": g["false"],
                       "centre_err_m": g["centre_err_m"],
                       "suggestions": [{k: o[k] for k in ("id", "label", "name", "x", "y", "depth", "length", "stand",
                                                          "hits", "misses")} for o in items],
                       "memory": memory.layer(w.clock())}
        say(f"[L] look-around {res.status} in {out['look']['sim_s']} s: found {g['found']}, false {g['false']}, "
            f"items {res.items}")
        # --- accept every suggestion (the script path) ------------------------------------------------------------
        out["accepted"] = la.accept(map_id, root, places)
        say(f"[accept] {out['accepted']}")
        out["places"] = places.names()
        # --- T1 -----------------------------------------------------------------------------------------------------
        t1 = []
        for word, label in (("table", "table"), ("shelf", "shelf"), ("conveyor", "conveyor belt")):
            p = places.resolve(word)
            row: Dict = {"said": word, "place": p.name if p else None}
            if p is None:
                row["status"] = "unknown place"
                t1.append(row)
                say(f"[T1] {word}: no such place ({places.names()})")
                continue
            ts = w.clock()
            r = d.go_to(tuple(p.pose), threading.Event(), place=p)
            row.update(status=r.status, why=r.why, sim_s=round(w.clock() - ts, 1),
                       standoff=None if p.standoff is None else [round(v, 3) for v in p.standoff],
                       events=list(r.events)[:14], pose=[round(v, 3) for v in w.true],
                       truth=grade_stance(house, label, w.true))
            t1.append(row)
            say(f"[T1] go to the {word}: {r.status} in {row['sim_s']} s ({r.why}); truth {row['truth']}")
        out["t1"] = t1
        # --- T2: find, seen once ------------------------------------------------------------------------------------
        w.wait(threading.Event(), TRUST_WAIT_S)
        finder = driver_finder(d, places, rig, memory, clock=w.clock, log=say)
        out["t2"] = _find(finder, "soda can", w, house, can_at, d, say)
        # --- T3: moved, never seen ----------------------------------------------------------------------------------
        sx, sy, shx, shy, sz = house.surfaces[t3_surface]
        if t3_surface == "shelf":  # on the middle deck, toward the room
            at3 = (sx - shx + 0.10, sy - 0.15, sz)
        else:
            at3 = (sx + 0.4, sy - shy + 0.12, sz)
        sim.place_item("soda can", at3)
        memory.forget("soda can")
        memory.usual.pop("soda can", None)
        out["t3"] = _find(finder, "soda can", w, house, at3, d, say, surface=t3_surface)
        out["contacts"] = contacts.n
        out["min_clearance_m"] = round(contacts.min, 3)
        out["looks_skipped_other_yaw"] = looks_skipped[0]
        out["look_errors"] = rig.errors[:10]
        out["look_log"] = rig.look_log[-40:]
        out["memory_end"] = memory.layer(w.clock())
        out["log"] = lines[-200:]
        out["driver_log"] = drv_log[-400:]
        return out
    finally:
        contacts.close()
        d.close()
        w.close()
        render.submit(sim.close).result()
        render.shutdown()


def _find(finder, word, w, house, at, d, say, surface: str = "table") -> Dict:
    ts = w.clock()
    r = finder.find(word)
    err = math.dist(r.pose[:2], at[:2]) if r.pose is not None else None
    lab = surface
    row = {"status": r.status, "how": r.how, "place": r.place, "sim_s": round(w.clock() - ts, 1), "looks": r.looks,
           "steps": r.steps, "say": r.say, "err_m": None if err is None else round(err, 3),
           "found": bool(r.status == "found" and err is not None and err <= 0.30),
           "stance": grade_stance(house, lab, w.true)}
    say(f"[find] {word} on the {surface}: {r.status} {r.how} in {row['sim_s']} s, err {row['err_m']}; {r.say}; "
        f"stance {row['stance']}")
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speedup", type=float, default=SPEEDUP)
    ap.add_argument("--t3", default="shelf", help="T3's surface: shelf / conveyor belt")
    ap.add_argument("--out", default="")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    t = time.perf_counter()
    res = run(a.seed, a.speedup, a.t3, log=(lambda s: None) if a.quiet else (lambda s: print(s, flush=True)))
    res["wall_s"] = round(time.perf_counter() - t, 1)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("tight", "contacts", "min_clearance_m", "wall_s")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
