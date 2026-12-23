"""The nav sim bench's ping pong tasks (sim2-realism, 12-22): a ping pong room, and `follow_to_table` -- the user's
goal for tomorrow: "follow me to the ping pong table, then rally with me".

    sc = pp_room(seed)                      # two rooms: the robot's, and the ping pong room through a door
    rows = t_follow_to_table(rig, rng, log) # (scripts/nav_simbench.py: --tasks follow_to_table, source "pproom")

**The room** (`pp_room`): room A (4-6 x 4-6 m, the robot's home) beside the ping pong room B (7-9 m along the table x
4.5-6.5 m), joined by a 0.80-0.95 m door. The table (ITTF, PUBLISHED: 2.74 x 1.525 m, top 0.76 m, net 15.25 cm high
overhanging 15.25 cm each side) stands in B's middle, its long axis along the room, shifted up to 0.3 m and turned up to
8 deg (a room is never square to it); its legs (a folding table's two frames, GUESS) are set in LEG_IN_END from each end
and LEG_IN_SIDE from the sides -- so the top overhangs 0.30-0.40 m beyond the legs at the ends, where the robot stands.
Some rooms add a second table beside it, chairs on legs along the walls, or a low barrier (a divider, 0.70 m) across a
corner. A standing person may watch; the walker leads.

**follow_to_table** (`t_follow_to_table`): the walker starts 1.6 m in front of the robot in room A, leads it (the
robot's own follow) through the door to stand PERSON_OUT past one end of the table, waits STOP_AFTER_S and says
"stop" (the follow is cancelled). Then the robot's own steps: a head look (eyes: table_eyes.pingpong_table on a
rendered head frame at the eyes' look pitch, from yaw 0 then the sides) finds the table; the end OPPOSITE the person is
the robot's (the person plays from theirs); the spot is configs/venues/ping_pong_table.yaml's setup_stand (standoff
0.764 m behind the end line, 0.30 m to the robot's left, facing the table) in the table frame of what the eyes saw;
`go_to` drives there with the table as the place's anchor (arrive + dock, as for any table place).
Graded on the TRUE table: |position error| <= POS_TOL, |yaw error| <= YAW_TOL, the base's footprint never under the
top (min clearance to the top's footprint > 0 over the approach), no contact anywhere (base and whole body), the time.
Where the robot knows where the person stands, the bench uses the truth + PERSON_SIGMA (the follow tracker's own
error, nav-follow3: ~0.1 m) -- the person's end is all it decides.
"""

from __future__ import annotations

import math
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np

from roplay.runtime.navigation.house_twin import House, Landmark, Solid, _legs
from roplay.runtime.navigation.places import Pose, wrap

PP_L, PP_W, PP_TOP = 2.74, 1.525, 0.76  # m (ITTF, PUBLISHED)
TOP_T = 0.025  # m, the top's thickness (ITTF: >= 25 mm in practice; GUESS)
NET_H, NET_OVER = 0.1525, 0.1525  # m (ITTF)
LEG_IN_END = (0.30, 0.40)  # m: the legs' frames set in from each end (GUESS: folding tables 0.3-0.45)
LEG_IN_SIDE = 0.10  # m from the sides (GUESS)
SETUP_STANDOFF, SETUP_Y = 0.764, 0.30  # configs/venues/ping_pong_table.yaml setup_stand
PERSON_OUT = (0.6, 0.9)  # m past the end line the person stands
PERSON_ALONG = (-0.4, 0.4)  # m off the table's centre line
STOP_AFTER_S = 2.0  # s the person stands before saying stop
FOLLOW_MAX_S = 120.0  # s
PERSON_SIGMA = 0.10  # m: the robot's idea of where the person stands (the tracker's error; GUESS-ish, nav-follow3)
STAGE2_BEHIND = 1.2  # m: where stage 2 starts when the follow failed (behind the person along their last leg)
POS_TOL, YAW_TOL = 0.10, math.radians(5.0)  # the grade
LOOK_YAWS = (0.0, 0.6, -0.6, 1.2, -1.2)  # rad: the head looks for the table ahead, then to the sides
LOOK_PITCHES = (0.45, 0.20)  # rad (+ down): the eyes' look pitch (eyes/twin.LOOK_HEAD_PITCH), then a farther look
AGREE_M, AGREE_DEG, AGREE_N = 0.25, 10.0, 2  # looks that agree on the table (centre, long axis), and how many it takes
TABLE_NAME = "ping pong table"
TOP_NAME = "pp_top"
WALL_T = 0.10


def _pp_table(S: List[Solid], x: float, y: float, yaw: float, name: str, rng) -> None:
    """An ITTF table: top, two leg frames set in from the ends, the net (world x, y, yaw of the long axis)."""
    c, s = math.cos(yaw), math.sin(yaw)
    green = (0.10, 0.30, 0.45, 1.0)
    S.append(Solid(f"{name}_top" if name != "pp" else TOP_NAME, x, y, PP_L / 2, PP_W / 2, PP_TOP - TOP_T, PP_TOP, yaw,
                   label=TABLE_NAME if name == "pp" else None, rgba=green, group=name))
    inset = float(rng.uniform(*LEG_IN_END))
    for i, (u, v) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        lu, lv = u * (PP_L / 2 - inset), v * (PP_W / 2 - LEG_IN_SIDE)
        S.append(Solid(f"{name}_leg{i}", x + c * lu - s * lv, y + s * lu + c * lv, 0.025, 0.025, 0.0, PP_TOP - TOP_T, yaw,
                       label=TABLE_NAME if name == "pp" else None, rgba=(0.15, 0.15, 0.15, 1.0), group=name))
    S.append(Solid(f"{name}_net", x, y, 0.005, PP_W / 2 + NET_OVER, PP_TOP, PP_TOP + NET_H, yaw,
                   label=TABLE_NAME if name == "pp" else None, rgba=(0.9, 0.9, 0.9, 1.0), group=name))


DOOR_W = (0.80, 0.95)  # m, a plain interior door
WIDE_W = (1.40, 1.80)  # m, an opening (double door / open plan): the variant that separates the door from the rest


def pp_room(seed: int, door: Tuple[float, float] = DOOR_W, source: str = "pproom"):
    """The ping pong room scenario (module doc). Deterministic by seed."""
    from roplay.runtime.navigation.simbench_rooms import (WALKER, Door, PersonSpec, Scenario, _wall_with_doors,
                                                          person_solids)

    rng = np.random.default_rng([seed, 2742])
    Wa, Ha = float(rng.uniform(4.0, 6.0)), float(rng.uniform(4.0, 6.0))
    Wb, Hb = float(rng.uniform(7.0, 9.0)), float(rng.uniform(4.5, 6.5))
    H = max(Ha, Hb)
    A = (0.0, Wa, 0.0, Ha)
    B = (Wa + WALL_T, Wa + WALL_T + Wb, 0.0, Hb)
    S: List[Solid] = []
    x_end = B[1]
    _outer_walls(S, Wa, Ha, Hb, x_end, H)
    dw = float(rng.uniform(*door))
    top = min(Ha, Hb)
    dc = float(rng.uniform(dw / 2 + 0.6, top - dw / 2 - 0.6))
    xm = Wa + WALL_T / 2
    _wall_with_doors(S, "wall_mid", xm, 0.0, xm, top, [(dc, dw)])
    doors = [Door(xm, dc, dw, "y", (0, 1))]
    # the table: long axis along x (the room's long way), in B's middle, shifted and turned a little
    tx = (B[0] + B[1]) / 2 + float(rng.uniform(-0.3, 0.3))
    ty = (B[2] + B[3]) / 2 + float(rng.uniform(-0.3, 0.3))
    tyaw = math.radians(float(rng.uniform(-8, 8)))
    _pp_table(S, tx, ty, tyaw, "pp", rng)
    notes = _furnish(S, rng, B, tx, ty, tyaw)
    # home in A, facing the door roughly
    hx = float(rng.uniform(0.9, max(1.0, Wa - 2.2)))
    hy = float(np.clip(dc + rng.uniform(-1.2, 1.2), 0.9, Ha - 0.9))
    hth = math.atan2(dc - hy, xm - hx) + math.radians(float(rng.uniform(-25, 25)))
    home = (hx, hy, hth)
    people = []
    if rng.random() < 0.5:  # someone watching, by B's far wall
        px, py = B[1] - 0.6, float(rng.uniform(B[2] + 0.8, B[3] - 0.8))
        if _clear_of(S, px, py, 0.6):
            S.extend(person_solids("person0", px, py))
            people.append(PersonSpec("person0", px, py))
    S.extend(person_solids(WALKER, x_end + 1.0, H + 1.0))  # (the tasks' walker, parked outside)
    lms = [Landmark(TABLE_NAME, tx, ty, tyaw, PP_L, PP_W)]
    house = House([A, B], S, lms, home, {TABLE_NAME: (tx, ty, PP_L / 2, PP_W / 2, PP_TOP)})
    return Scenario(source, seed, house, {}, doors, people, [], [], [A, B], None, notes)


def _outer_walls(S: List[Solid], Wa: float, Ha: float, Hb: float, x_end: float, H: float) -> None:
    from roplay.runtime.navigation.simbench_rooms import _wall

    _wall(S, "wall_s", -WALL_T / 2, -WALL_T / 2, x_end + WALL_T / 2, -WALL_T / 2)
    _wall(S, "wall_na", -WALL_T / 2, Ha + WALL_T / 2, Wa + WALL_T, Ha + WALL_T / 2)
    _wall(S, "wall_nb", Wa, Hb + WALL_T / 2, x_end + WALL_T / 2, Hb + WALL_T / 2)
    if abs(Ha - Hb) > 1e-6:  # (the step between the two rooms' north walls)
        xm = Wa + WALL_T / 2
        _wall(S, "wall_step", xm, min(Ha, Hb), xm, H)
    _wall(S, "wall_w", -WALL_T / 2, 0.0, -WALL_T / 2, Ha)
    _wall(S, "wall_e", x_end + WALL_T / 2, 0.0, x_end + WALL_T / 2, Hb)


def _furnish(S: List[Solid], rng, B, tx: float, ty: float, tyaw: float) -> List[str]:
    """Maybe a second table beside the first, chairs on legs along B's walls, a divider across a far corner."""
    notes: List[str] = []
    if B[3] - B[2] >= 5.6 and rng.random() < 0.5:  # a second table beside it
        side = 1.0 if ty < (B[2] + B[3]) / 2 else -1.0
        oy = ty + side * (PP_W + float(rng.uniform(1.0, 1.4)))
        if B[2] + PP_W / 2 + 0.6 < oy < B[3] - PP_W / 2 - 0.6:
            _pp_table(S, tx + float(rng.uniform(-0.3, 0.3)), oy, tyaw + math.radians(float(rng.uniform(-4, 4))), "pp2",
                      rng)
            notes.append("second table")
    for k in range(int(rng.integers(0, 4))):  # chairs along B's walls (a top on legs; the LiDAR sees the legs)
        wall = int(rng.integers(2))
        cx = float(rng.uniform(B[0] + 0.6, B[1] - 0.6))
        cy = B[2] + 0.35 if wall == 0 else B[3] - 0.35
        if _clear_of(S, cx, cy, 0.5):
            S.append(Solid(f"chair{k}_seat", cx, cy, 0.22, 0.22, 0.43, 0.46, label=None, rgba=(0.3, 0.2, 0.15, 1.0),
                           group=f"chair{k}"))
            _legs(S, f"chair{k}", (cx, cy, 0.22, 0.22), 0.43, None, (0.3, 0.3, 0.3, 1.0), r=0.015)
            S.append(Solid(f"chair{k}_back", cx, cy + (0.20 if wall else -0.20), 0.22, 0.02, 0.46, 0.90,
                           rgba=(0.3, 0.2, 0.15, 1.0), group=f"chair{k}"))
            notes.append("chair")
    if rng.random() < 0.4:  # a divider across a far corner of B
        bx, by = B[1] - 0.9, (B[2] + 0.9) if rng.random() < 0.5 else (B[3] - 0.9)
        if _clear_of(S, bx, by, 0.9):
            S.append(Solid("barrier", bx, by, 0.6, 0.02, 0.0, 0.70, math.radians(45), rgba=(0.2, 0.3, 0.6, 1.0)))
            notes.append("barrier")
    return notes


def _clear_of(S, x, y, r) -> bool:
    from roplay.runtime.navigation.house_twin import _rect_dist

    return all(float(_rect_dist(np.array([x]), np.array([y]), s)[0]) > r for s in S if s.kind != "person")


def table_truth(house: House) -> Tuple[float, float, float]:
    top = next(s for s in house.solids if s.name == TOP_NAME)
    return top.x, top.y, top.yaw


def setup_stand(cx: float, cy: float, axis_yaw: float, person_xy: Tuple[float, float]) -> Pose:
    """setup_stand at the end OPPOSITE the person, for a table centred (cx, cy) whose long axis points along
    `axis_yaw` (either way): base_link SETUP_STANDOFF behind that end line, SETUP_Y to its left, facing the person."""
    ux, uy = math.cos(axis_yaw), math.sin(axis_yaw)
    sgn = 1.0 if (person_xy[0] - cx) * ux + (person_xy[1] - cy) * uy >= 0 else -1.0
    fx, fy = sgn * ux, sgn * uy  # facing: from the robot's end toward the person's
    back = PP_L / 2 + SETUP_STANDOFF
    lx, ly = -fy, fx
    return (cx - fx * back + lx * SETUP_Y, cy - fy * back + ly * SETUP_Y, math.atan2(fy, fx))


def _route(sc, rng) -> Optional[Tuple[List[Tuple[float, float]], Tuple[float, float], Tuple[float, float]]]:
    """The walker's start, its waypoints (through the door, round the table's side to past one end), its end spot."""
    from roplay.runtime.navigation.simbench_rooms import WALKER, Occ

    house = sc.house
    occ = Occ(house, skip=lambda s: s.group == WALKER)
    hx, hy, hth = house.home
    dr = sc.doors[0]
    tx, ty, tyaw = table_truth(house)
    ux, uy = math.cos(tyaw), math.sin(tyaw)
    for _ in range(40):
        lead = 1.6
        start = (hx + lead * math.cos(hth), hy + lead * math.sin(hth))
        if occ.at(*start) < 0.4:
            hth = math.atan2(dr.y - hy, dr.x - hx)
            continue
        end_sgn = 1.0 if rng.random() < 0.5 else -1.0
        out = float(rng.uniform(*PERSON_OUT))
        along = float(rng.uniform(*PERSON_ALONG))
        ex = tx + end_sgn * ux * (PP_L / 2 + out) - uy * along
        ey = ty + end_sgn * uy * (PP_L / 2 + out) + ux * along
        if occ.at(ex, ey) < 0.35:
            continue
        pre, post = (dr.x - 0.9, dr.y), (dr.x + 0.9, dr.y)
        # beside the table on the door's side of its long axis, then round to the end
        side = 1.0 if (dr.y - ty) * ux - (dr.x - tx) * uy >= 0 else -1.0  # (+: the door to the axis's left)
        off = PP_W / 2 + 0.75
        mid = (tx - uy * side * off, ty + ux * side * off)
        corner = (tx + end_sgn * ux * (PP_L / 2 + out) - uy * side * off,
                  ty + end_sgn * uy * (PP_L / 2 + out) + ux * side * off)
        walk = [pre, (dr.x, dr.y), post, mid, corner, (ex, ey)]
        if math.dist(post, corner) < math.dist(post, mid):  # (nav-fix1: the near end is theirs -- no walk past it to the
            walk.remove(mid)  # table's middle and back: a person goes straight round the corner)
        walk = _round_corners(walk, house, (tx, ty, tyaw), off)
        if all(occ.at(*p) >= 0.3 for p in walk[:3] + walk[3:]):
            return walk, start, (ex, ey)
    return None


WALK_CLEAR = 0.6  # m: a person's path keeps this from the table top (their body ~0.25 m + a step)


def _round_corners(walk, house, table, off: float):
    """nav-fix1: a leg of the walk that cuts across the table's corner (a person walked through it: pproom 9, 9 cm
    from the top) goes round by the lane's corner nearest it (PP_L / 2 + WALK_CLEAR past the end, `off` beside)."""
    from roplay.runtime.navigation.house_twin import _rect_dist

    top = next(s for s in house.solids if s.name == TOP_NAME)
    tx, ty, tyaw = table
    ux, uy = math.cos(tyaw), math.sin(tyaw)
    corners = [(tx + a * ux * (PP_L / 2 + WALK_CLEAR) - uy * b * off, ty + a * uy * (PP_L / 2 + WALK_CLEAR) + ux * b * off)
               for a in (-1, 1) for b in (-1, 1)]
    out = list(walk)
    for _ in range(4):
        for k in range(len(out) - 1):
            a_, b_ = out[k], out[k + 1]
            xs, ys = np.linspace(a_[0], b_[0], 40), np.linspace(a_[1], b_[1], 40)
            if float(_rect_dist(xs, ys, top).min()) < WALK_CLEAR:
                mid_ = ((a_[0] + b_[0]) / 2, (a_[1] + b_[1]) / 2)
                c = min((q for q in corners if q not in out), key=lambda q: math.dist(q, mid_), default=None)
                if c is not None:
                    out.insert(k + 1, c)
                break
        else:
            break
    return out


def t_follow_to_table(rig, rng, log) -> List[Dict]:
    """The task (module doc): stage 1 the follow, stage 2 the table, its end and the drive (graded even when the
    follow failed: from where the person would have led it)."""
    got = _route(rig.sc, rng)
    if got is None:
        return [{"task": "follow_to_table", "status": "skipped", "why": "no walk to the table", "success": None}]
    walk, start, _end = got
    t0 = rig.w.clock()
    row, wk = _stage1(rig, rng, walk, start)
    if not row["follow_ok"]:
        _as_if_led(rig, wk, walk)
    row = _stage2(rig, rng, wk, row, log)
    row["t"] = round(rig.w.clock() - t0, 1)
    row["success"] = int(bool(row.get("stage2_ok")) and bool(row["follow_ok"]))
    return [row]


def _stage1(rig, rng, walk, start):
    """The robot's own follow behind a walker leading it to the table; "stop" STOP_AFTER_S after they got there."""
    from roplay.runtime.navigation.simbench_rooms import WALKER, PersonSpec
    from roplay.runtime.navigation.simbench_world import Walker

    sc, d, w = rig.sc, rig.d, rig.w
    hx, hy, _ = sc.house.home
    rig.put((hx, hy, math.atan2(start[1] - hy, start[0] - hx)))
    behave = str(rng.choice(["plain", "stop", "turn", "hesitate"]))
    wk = Walker(PersonSpec(WALKER, start[0], start[1], walk=walk, speed=float(rng.uniform(0.5, 0.8))), "lead", behave,
                seed=rig.seed)
    rig.sim.move_person(WALKER, *start)
    rig.mon.add_walker(wk)
    rig.feed.walker = wk
    rig.mon.segment()
    t0 = w.clock()
    cancel = threading.Event()
    said: Dict[str, float] = {}

    def timer():
        ev = threading.Event()
        while not cancel.is_set() and w.clock() - t0 < FOLLOW_MAX_S:
            w.wait(ev, 0.1)
            if wk.k >= len(walk):
                said.setdefault("at", w.clock())
                if w.clock() - said["at"] >= STOP_AFTER_S:
                    break  # "stop"
        cancel.set()
    tt = threading.Thread(target=timer, daemon=True)
    tt.start()
    fr = d.follow(cancel)
    cancel.set()
    tt.join(2.0)
    seg_f = rig.mon.segment()
    rig.feed.walker = None
    reached = wk.k >= len(walk)
    gap = math.dist(w.true[:2], wk.xy)
    row: Dict = {"task": "follow_to_table", "behave": behave, "notes": list(sc.notes), "follow_status": fr.status,
                 "follow_why": fr.why[:120], "walker_arrived": int(reached), "t_follow": round(w.clock() - t0, 1),
                 "follow_contacts": seg_f.contacts_robot, "follow_body_contacts": seg_f.body_contacts,
                 "follow_contact_with": seg_f.contact_with[:4], "follow_body_parts": seg_f.body_parts[:4],
                 "follow_min_clear": round(seg_f.min_clear, 3), "follow_min_person_gap": round(seg_f.min_person_gap, 3),
                 "end_gap": round(gap, 2), "robot_end": [round(v, 2) for v in w.true],
                 "walker_end": [round(v, 2) for v in wk.xy], "walker_k": wk.k, "door_w": round(sc.doors[0].width, 3),
                 "door_dist": round(math.dist(w.true[:2], (sc.doors[0].x, sc.doors[0].y)), 2),
                 "follow_events": list(fr.events)[-6:], "follow_ok": int(reached and gap <= 3.5), **_follow_share(d)}
    return row, wk


def _as_if_led(rig, wk, walk) -> None:
    """Stage 2 from where the follow should have ended: the person at their spot, the robot STAGE2_BEHIND m behind
    them along their last leg, facing them."""
    from roplay.runtime.navigation.simbench_rooms import WALKER

    from roplay.runtime.navigation.simbench_rooms import Occ

    wk.active = False
    ex, ey = walk[-1]
    px, py = walk[-2]
    L = max(math.dist((ex, ey), (px, py)), 1e-6)
    bx, by = ex + (px - ex) / L * STAGE2_BEHIND, ey + (py - ey) / L * STAGE2_BEHIND
    occ = Occ(rig.sc.house, skip=lambda s: s.group == WALKER)
    if occ.at(bx, by) < 0.5:  # (nav-fix1: not against a wall -- the nearest clear spot STAGE2_BEHIND +- from them)
        cands = [(ex + r * math.cos(a), ey + r * math.sin(a)) for r in (STAGE2_BEHIND, 1.5, 1.0)
                 for a in np.linspace(-math.pi, math.pi, 24, endpoint=False)]
        cands = [c for c in cands if occ.at(*c) >= 0.5]
        if cands:
            bx, by = min(cands, key=lambda c: math.dist(c, (bx, by)))
    rig.sim.move_person(WALKER, ex, ey)
    wk.xy = (ex, ey)
    rig.put((bx, by, math.atan2(ey - by, ex - bx)))
    rig.mon.segment()


def _stage2(rig, rng, wk, row: Dict, log) -> Dict:
    """The look for the table, the end opposite the person, setup_stand on what the eyes saw, go_to; graded on the
    truth (module doc)."""
    if _spot_on():
        return _stage2_spot(rig, rng, wk, row, log)
    sc, d, w = rig.sc, rig.d, rig.w
    t1 = w.clock()
    seen, looks = _find_table(rig)
    row.update(looks=looks, t_look=round(w.clock() - t1, 1))
    if seen is None:
        return dict(row, status="no table", why="the eyes saw no ping pong table", stage2_ok=0)
    tx, ty, tyaw = table_truth(sc.house)
    row["table_err_m"] = round(math.dist(rig.to_map((tx, ty)), (seen.x, seen.y)), 3)
    p_true = wk.xy
    noise = rng.normal(0.0, PERSON_SIGMA, 2)
    p_map = rig.to_map((p_true[0] + noise[0], p_true[1] + noise[1]))
    axis = _axis(seen)
    goal = setup_stand(seen.x, seen.y, axis, p_map)
    want = setup_stand(tx, ty, tyaw, p_true)  # world truth
    top_watch = _TopWatch(rig)
    rig.mon.target = TABLE_NAME
    rig.mon.segment()
    t2 = w.clock()
    nr = d.go_to(goal, threading.Event(), place=_place(seen, goal))
    top_min = top_watch.close()
    seg = rig.mon.segment()
    rig.mon.target = None
    p = w.true
    err, yerr = math.dist(p[:2], want[:2]), abs(wrap(p[2] - want[2]))
    fx, fy = math.cos(want[2]), math.sin(want[2])
    along = (p[0] - want[0]) * fx + (p[1] - want[1]) * fy  # (+: nearer the table than the spot)
    ok = (nr.status == "done" and err <= POS_TOL and yerr <= YAW_TOL and top_min > 0.0 and seg.contacts == 0
          and seg.body_contacts == 0)
    wk.active = False
    row.update(status=nr.status, why=nr.why[:160], stage2_ok=int(ok), pos_err_m=round(err, 3),
               along_err_m=round(along, 3), yaw_err_deg=round(math.degrees(yerr), 1), top_clear_min=round(top_min, 3),
               contacts=seg.contacts, contact_with=seg.contact_with[:4], body_contacts=seg.body_contacts,
               body_parts=seg.body_parts[:4], min_body_clear=round(seg.min_body_clear, 3),
               min_clear=round(seg.min_clear, 3), t_drive=round(w.clock() - t2, 1), events=list(nr.events)[-8:])
    log(f"[follow_to_table] {nr.status} ok={ok} err={err:.3f} yaw={math.degrees(yerr):.1f} top={top_min:.3f}")
    return row


def _spot_on() -> bool:
    """nav-fix1: stage 2 by the robot's own step (pp_spot.take_spot: the table fit, the far end, go_to with the way round
    the table); ROPLAY_PP_SPOT=0: the eyes' single looks + go_to as before (A/B)."""
    import os

    return os.environ.get("ROPLAY_PP_SPOT", "1") != "0"


def _bench_look(rig):
    """pp_spot's look on the bench: the head turned (settle 0.8 s of sim time, the maker's ~0.66 rad/s), a head depth
    frame rendered where the robot truly is, the map pose the robot believes."""
    from roplay.runtime.navigation.simbench_people import RobotEyesFeed

    eyes = RobotEyesFeed(rig)
    ev = threading.Event()

    def look(yaw: float, pitch: float):
        rig.w.wait(ev, 0.8)
        pose = rig.d.poses.pose()
        if pose is None:
            return None
        return eyes.frames(rig.w.true, yaw, pitch), pose
    return look


def _stage2_spot(rig, rng, wk, row: Dict, log) -> Dict:
    """Stage 2 by pp_spot.take_spot (the robot's step), graded on the truth as _stage2."""
    from roplay.runtime.navigation.pp_spot import take_spot

    sc, d, w = rig.sc, rig.d, rig.w
    tx, ty, tyaw = table_truth(sc.house)
    p_true = wk.xy
    noise = rng.normal(0.0, PERSON_SIGMA, 2)
    p_map = rig.to_map((p_true[0] + noise[0], p_true[1] + noise[1]))
    want = setup_stand(tx, ty, tyaw, p_true)  # world truth
    top_watch = _TopWatch(rig)
    rig.mon.target = TABLE_NAME
    rig.mon.segment()
    t2 = w.clock()
    sp = take_spot(d, _bench_look(rig), p_map, threading.Event(), log=lambda s_: None)
    top_min = top_watch.close()
    seg = rig.mon.segment()
    rig.mon.target = None
    wk.active = False
    row.update(looks=sp.looks, spot_events=sp.events[-8:])
    if sp.fit is not None:
        row["table_err_m"] = round(math.dist(rig.to_map((tx, ty)), (sp.fit.x, sp.fit.y)), 3)
        row["table_axis_err_deg"] = round(math.degrees(abs(wrap(2 * (sp.fit.axis - (tyaw + _map_yaw(rig))))) / 2), 1)
    p = w.true
    err, yerr = math.dist(p[:2], want[:2]), abs(wrap(p[2] - want[2]))
    fx, fy = math.cos(want[2]), math.sin(want[2])
    along = (p[0] - want[0]) * fx + (p[1] - want[1]) * fy
    nr = sp.nav
    ok = (sp.status == "done" and err <= POS_TOL and yerr <= YAW_TOL and top_min > 0.0 and seg.contacts == 0
          and seg.body_contacts == 0)
    row.update(status=sp.status, why=sp.why[:160], stage2_ok=int(ok), pos_err_m=round(err, 3),
               along_err_m=round(along, 3), yaw_err_deg=round(math.degrees(yerr), 1), top_clear_min=round(top_min, 3),
               contacts=seg.contacts, contact_with=seg.contact_with[:4], body_contacts=seg.body_contacts,
               body_parts=seg.body_parts[:4], min_body_clear=round(seg.min_body_clear, 3),
               min_clear=round(seg.min_clear, 3), t_drive=round(w.clock() - t2, 1),
               events=list(nr.events)[-8:] if nr is not None else [])
    log(f"[follow_to_table] spot {sp.status} ok={ok} err={err:.3f} yaw={math.degrees(yerr):.1f} top={top_min:.3f}")
    return row


def _map_yaw(rig) -> float:
    """The map frame's heading in the world (rig.to_map's rotation)."""
    a, b = rig.to_map((0.0, 0.0)), rig.to_map((1.0, 0.0))
    return math.atan2(b[1] - a[1], b[0] - a[0])


class _TopWatch:
    """The base footprint's least clearance to the table top's footprint while it drives (<= 0: under the top)."""

    def __init__(self, rig):
        self.w = rig.w
        self.top = [s for s in rig.sc.house.solids if s.name == TOP_NAME]
        self.min = math.inf
        self.stop = threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self) -> None:
        from roplay.runtime.navigation.simbench_world import fp_clear

        ev = threading.Event()
        while not self.stop.is_set():
            self.w.wait(ev, 0.05)
            self.min = min(self.min, fp_clear(self.w.true, self.top))

    def close(self) -> float:
        self.stop.set()
        self.th.join(1.0)
        return self.min


def _follow_share(d) -> Dict:
    from roplay.runtime.navigation.follow_replay import state_share

    sh = state_share([tk.get("state", "?") for tk in list(getattr(d, "ticks", []))])
    held: Dict[str, int] = {}
    for tk in list(getattr(d, "ticks", [])):
        if tk.get("held"):
            held[tk["held"]] = held.get(tk["held"], 0) + 1
    return {"following": round(sh.get("following", 0.0), 3),
            "searching": round(sh.get("searching", 0.0) + sh.get("lost", 0.0), 3), "held_ticks": held}


def _find_table(rig) -> Tuple[Optional[object], int]:
    """The eyes' ping pong table (map frame) from head looks (LOOK_YAWS x LOOK_PITCHES): every look's table, then the
    largest group that agree (centre within AGREE_M, long axis within AGREE_DEG), averaged. One partial look (a corner
    from beside the table) gives a confident wrong table (sim2-realism 12-22: 0.6-1.6 m off): no single look is trusted."""
    from roplay.perception.eyes.scene import build_scene
    from roplay.runtime.navigation.simbench_people import RobotEyesFeed
    from roplay.runtime.navigation.table_eyes import pingpong_table

    eyes = RobotEyesFeed(rig)
    ev = threading.Event()
    got = []
    n = 0
    for pitch in LOOK_PITCHES:
        for yaw in LOOK_YAWS:
            rig.w.wait(ev, 0.8)  # (the head turns and settles: the maker's ~0.66 rad/s)
            pose = rig.d.poses.pose()
            if pose is None:
                continue
            n += 1
            f = eyes.frames(rig.w.true, yaw, pitch, rgb=True)
            seen = pingpong_table(build_scene(f), f, pose)
            if seen is not None:
                got.append(seen)
    return _agree(got), n


def _axis(t) -> float:
    return (t.yaw + (math.pi / 2 if t.length > t.depth else 0.0)) % math.pi


def _agree(tables: List) -> Optional[object]:
    """The largest group of looks that agree, averaged (None: no look saw a table, or no two agree)."""
    from roplay.runtime.navigation.places import TableBox

    best: List = []
    for t in tables:
        grp = [u for u in tables if math.dist((u.x, u.y), (t.x, t.y)) <= AGREE_M
               and abs(wrap(2 * (_axis(u) - _axis(t)))) / 2 <= math.radians(AGREE_DEG)]
        if len(grp) > len(best):
            best = grp
    if len(best) < AGREE_N:
        return None
    a0 = _axis(best[0])
    ax = a0 + float(np.mean([wrap(2 * (_axis(u) - a0)) / 2 for u in best]))
    return TableBox(float(np.mean([u.x for u in best])), float(np.mean([u.y for u in best])), ax, PP_L, PP_W)


def _place(seen, goal: Pose):
    """A table place at `goal` anchored on the seen table (the dock's re-anchoring and the vendor's stand-off)."""
    from dataclasses import asdict

    from roplay.runtime.navigation.arrive import box_outline, standoff_pose
    from roplay.runtime.navigation.places import Place, table_spots

    spots = table_spots(seen, SETUP_STANDOFF)  # (the face the goal is at: an end of the table, whichever name it has)
    spot = min(spots, key=lambda e: math.dist(spots[e][:2], goal[:2]))
    return Place(f"{TABLE_NAME} {spot}", goal, "table", [], dict(asdict(seen), spot=spot),
                 standoff=standoff_pose(goal, box_outline(seen)))


def fake_start(sc, near: bool = False) -> Tuple[Pose, Tuple[float, float]]:
    """scripts/nav_robot.py pp-spot --fake --pproom: the base beside the table near one end looking along it (a follow's
    end), a person 0.8 m past the other end (`near`: past the robot's end -- it must go round the table)."""
    tx, ty, tyaw = table_truth(sc.house)
    ux, uy = math.cos(tyaw), math.sin(tyaw)
    a, b = -(PP_L / 2 + 0.2), PP_W / 2 + 0.9
    x, y = tx + ux * a - uy * b, ty + uy * a + ux * b
    pa = -(PP_L / 2 + 0.8) if near else PP_L / 2 + 0.8
    return (x, y, tyaw), (tx + ux * pa, ty + uy * pa)


TASKS = {"follow_to_table": t_follow_to_table}
SOURCES = {"pproom": pp_room, "pproom_wide": lambda seed: pp_room(seed, WIDE_W, "pproom_wide")}


def jobs(n: int, seed0: int = 0) -> List[Dict]:
    return [{"task": "follow_to_table", "source": src, "seed": seed0 + k} for src in SOURCES for k in range(n)]


__all__ = ["SOURCES", "TASKS", "jobs", "pp_room", "setup_stand", "t_follow_to_table"]
