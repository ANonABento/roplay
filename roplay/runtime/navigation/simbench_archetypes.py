"""Room kinds ProcTHOR (homes only) lacks, for the nav sim bench (sim2-world, 12-22): an office with desk rows, a cafe,
a corridor with rooms off it, a lobby with glass, a small warehouse aisle. Each is a small grammar over simbench_rooms'
building blocks; the three stations (conveyor belt, shelf, table) go in first so the bench's tasks run unchanged, then
the room's own furniture round them, then simbench_rooms._finish (home, clutter, people, the reachability checks).
simbench_worlds.perturb then makes it imperfect.

    sc = build("office", 3)

Sizes are typical published / catalogue values where noted, else guesses within the ranges real rooms show:
desks 1.2-1.6 x 0.6-0.8 m at 0.72-0.76 m (EN 527 / BIFMA desk heights ~0.72-0.76: published); office aisles
0.9-1.5 m (guess; ADA's 0.915 m minimum route: published); cafe tables 0.6-0.8 m square on one post (catalogue); bar /
counter tops 0.9-1.07 m with a 0.15-0.30 m overhang (catalogue); warehouse aisles 0.9-1.6 m between shelving 0.45-1.0 m
deep (small stockroom: guess); corridors 1.1-1.8 m (guess; building codes ask ~1.1-1.8 m: published, by use).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.runtime.navigation.house_twin import WALL_T, Solid
from roplay.runtime.navigation.simbench_rooms import (DOOR_W, STATIONS, Door, Scenario, Station, _boxes_overlap,
                                                      _finish, _front_strip, _place_station, _wall,
                                                      _wall_with_doors, door_keepouts, shelf_solids, table_solids)

Rect = Tuple[float, float, float, float]  # x0, x1, y0, y1


def _shell(S: List[Solid], x0: float, x1: float, y0: float, y1: float) -> None:
    """The outer walls round [x0, x1] x [y0, y1]."""
    t = WALL_T / 2
    _wall(S, "wall_s", x0 - t, y0 - t, x1 + t, y0 - t)
    _wall(S, "wall_n", x0 - t, y1 + t, x1 + t, y1 + t)
    _wall(S, "wall_w", x0 - t, y0, x0 - t, y1)
    _wall(S, "wall_e", x1 + t, y0, x1 + t, y1)


def _stations(rng, S: List[Solid], rooms: Sequence[Rect]) -> Optional[Dict[str, Station]]:
    out = {}
    for lab in STATIONS:
        st = _place_station(rng, S, rooms, lab)
        if st is None:
            return None
        out[lab] = st
    return out


def _station_keepouts(stations: Dict[str, Station]) -> List[Solid]:
    """Placement-only boxes over each station's front strip (kind keepout: _finish drops them)."""
    return [Solid(f"keep_{k}", *_front_strip(st.rect, st.normal, 1.4, 0.3), 0.0, 1.0, kind="keepout")
            for k, st in stations.items()]


def _try_put(S: List[Solid], parts: Sequence[Solid], pad: float) -> bool:
    """Add the parts if none overlaps anything (keepouts and walls included) grown by pad."""
    for p in parts:
        probe = Solid("p", p.x, p.y, p.hx + pad, p.hy + pad, 0.0, 1.0, yaw=p.yaw)
        for s in S:
            if s.z0 >= 1.9:
                continue
            if _boxes_overlap(probe, s):
                return False
    S.extend(parts)
    return True


def _office_chair(name: str, x: float, y: float) -> List[Solid]:
    """A 5-star office chair: a low base (a 0.30 m square 0.0-0.08 m: the star's legs and castors), a post, a seat at
    0.45-0.50 m, a back."""
    return [Solid(f"{name}_base", x, y, 0.30, 0.30, 0.0, 0.08, group=name, rgba=(0.1, 0.1, 0.1, 1.0), material="dark"),
            Solid(f"{name}_post", x, y, 0.03, 0.03, 0.08, 0.45, group=name, rgba=(0.3, 0.3, 0.3, 1.0), material="metal"),
            Solid(f"{name}_seat", x, y, 0.24, 0.24, 0.42, 0.48, group=name, rgba=(0.1, 0.1, 0.12, 1.0),
                  material="dark"),
            Solid(f"{name}_back", x - 0.22, y, 0.03, 0.22, 0.48, 1.0, group=name, rgba=(0.1, 0.1, 0.12, 1.0),
                  material="dark")]


def office(seed: int, attempt: int) -> Optional[Scenario]:
    """One open-plan room 7-10 x 6-9 m (maybe a meeting room off it through a door): rows of desks (a top on legs,
    an office chair at each, pulled out 0-0.4 m), carpet by default."""
    rng = np.random.default_rng([seed, 501, attempt])
    W, H = rng.uniform(7.0, 10.0), rng.uniform(6.0, 9.0)
    rooms: List[Rect] = [(0.0, W, 0.0, H)]
    S: List[Solid] = []
    doors: List[Door] = []
    meet = rng.random() < 0.5
    if meet:
        W2 = rng.uniform(3.0, 4.5)
        rooms.append((W + WALL_T, W + WALL_T + W2, 0.0, H))
    _shell(S, 0.0, rooms[-1][1], 0.0, H)
    if meet:
        dw = float(rng.uniform(*DOOR_W))
        dc = float(rng.uniform(dw / 2 + 0.5, H - dw / 2 - 0.5))
        xm = W + WALL_T / 2
        _wall_with_doors(S, "wall_mid", xm, 0.0, xm, H, [(dc, dw)])
        doors.append(Door(xm, dc, dw, "y", (0, 1)))
    S.extend(door_keepouts(doors))
    stations = _stations(rng, S, rooms)
    if stations is None:
        return None
    S.extend(_station_keepouts(stations))
    aisle = float(rng.uniform(0.9, 1.5))
    dl, dd = float(rng.uniform(1.2, 1.6)), float(rng.uniform(0.6, 0.8))
    top = float(rng.uniform(0.72, 0.76))
    k = 0
    y = 1.0 + dd / 2
    while y + dd / 2 < H - 0.8:
        x = 1.0 + dl / 2
        while x + dl / 2 < W - 0.6:
            if rng.random() < 0.8:
                name = f"desk{k}"
                trial: List[Solid] = []
                table_solids(trial, x, y, dl / 2, dd / 2, top=top, label=None, name=name, rgba=(0.8, 0.78, 0.72, 1.0))
                pull = float(rng.uniform(0.0, 0.4))
                trial += _office_chair(f"chair{k}", x + float(rng.uniform(-0.3, 0.3)), y - dd / 2 - 0.1 - pull)
                if _try_put(S, trial, 0.02):
                    k += 1
            x += dl + 0.05
        y += dd + 0.6 + aisle
    if k == 0:
        return None
    return _finish("office", seed, rooms, rooms, S, stations, doors, rng)


def cafe(seed: int, attempt: int) -> Optional[Scenario]:
    """A cafe 6-9 x 5-8 m: a counter along a wall (a base and a top overhanging it 0.15-0.30 m at 0.90-1.07 m), small
    pedestal tables (a top on one post and a base plate), stools on thin legs, black chairs; tile by default."""
    rng = np.random.default_rng([seed, 502, attempt])
    W, H = rng.uniform(6.0, 9.0), rng.uniform(5.0, 8.0)
    rooms: List[Rect] = [(0.0, W, 0.0, H)]
    S: List[Solid] = []
    _shell(S, 0.0, W, 0.0, H)
    # the counter along the north wall
    cl = float(rng.uniform(2.0, min(4.0, W - 2.0)))
    cx = float(rng.uniform(cl / 2 + 0.3, W - cl / 2 - 0.3))
    base_d, over = float(rng.uniform(0.45, 0.6)), float(rng.uniform(0.15, 0.30))
    ctop = float(rng.uniform(0.90, 1.07))
    S.append(Solid("counter_base", cx, H - base_d / 2 - 0.02, cl / 2, base_d / 2, 0.0, ctop - 0.04, label="counter",
                   kind="furniture", group="counter", rgba=(0.3, 0.3, 0.32, 1.0), material="metal"))
    S.append(Solid("counter_top", cx, H - (base_d + over) / 2 - 0.02, cl / 2, (base_d + over) / 2, ctop - 0.04, ctop,
                   label="counter", kind="furniture", group="counter", rgba=(0.85, 0.85, 0.85, 1.0)))
    stations = _stations(rng, S, rooms)
    if stations is None:
        return None
    S.extend(_station_keepouts(stations))
    k = 0
    for _ in range(60):
        if k >= int(rng.integers(3, 8)):
            break
        x, y = float(rng.uniform(0.8, W - 0.8)), float(rng.uniform(0.8, H - 1.5))
        h = float(rng.uniform(0.30, 0.40))
        name = f"ctable{k}"
        ttop = float(rng.uniform(0.72, 0.76)) if rng.random() < 0.7 else float(rng.uniform(1.0, 1.08))  # (bar height)
        parts = [Solid(f"{name}_top", x, y, h, h, ttop - 0.03, ttop, group=name, rgba=(0.6, 0.45, 0.3, 1.0)),
                 Solid(f"{name}_post", x, y, 0.035, 0.035, 0.03, ttop - 0.03, group=name, rgba=(0.1, 0.1, 0.1, 1.0),
                       material="dark"),
                 Solid(f"{name}_plate", x, y, 0.22, 0.22, 0.0, 0.03, group=name, rgba=(0.1, 0.1, 0.1, 1.0),
                       material="dark")]
        for j in range(int(rng.integers(0, 3))):  # chairs / stools round it
            a = float(rng.uniform(-math.pi, math.pi))
            sx, sy = x + math.cos(a) * (h + 0.3), y + math.sin(a) * (h + 0.3)
            seat = 0.17
            st_top = 0.45 if ttop < 0.9 else 0.75
            for q, (ux, uy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
                parts.append(Solid(f"{name}_s{j}_leg{q}", sx + ux * (seat - 0.01), sy + uy * (seat - 0.01), 0.009,
                                   0.009, 0.0, st_top, group=f"{name}_s{j}", rgba=(0.1, 0.1, 0.1, 1.0), material="dark"))
            parts.append(Solid(f"{name}_s{j}_seat", sx, sy, seat, seat, st_top - 0.03, st_top, group=f"{name}_s{j}",
                               rgba=(0.1, 0.1, 0.1, 1.0), material="dark"))
        if _try_put(S, parts, 0.35):
            k += 1
    return _finish("cafe", seed, rooms, rooms, S, stations, [], rng)


def corridor(seed: int, attempt: int) -> Optional[Scenario]:
    """A corridor 1.1-1.8 m wide, 8-14 m long, 2-3 rooms 3-4.5 m deep off its north side through doors (rooms on both
    sides: one wall more). The stations in the rooms or along the corridor."""
    rng = np.random.default_rng([seed, 503, attempt])
    L, cw = float(rng.uniform(8.0, 14.0)), float(rng.uniform(1.1, 1.8))
    n = int(rng.integers(2, 4))
    depth = float(rng.uniform(3.0, 4.5))
    corr: Rect = (0.0, L, 0.0, cw)
    rooms: List[Rect] = [corr]
    S: List[Solid] = []
    doors: List[Door] = []
    yw = cw + WALL_T / 2
    widths = rng.uniform(L / n * 0.7, L / n, size=n)
    widths = widths / widths.sum() * (L - (n - 1) * WALL_T)
    x = 0.0
    holes = []
    for k in range(n):
        r = (x, x + widths[k], cw + WALL_T, cw + WALL_T + depth)
        rooms.append(r)
        dw = float(rng.uniform(*DOOR_W))
        dc = float(rng.uniform(r[0] + dw / 2 + 0.3, r[1] - dw / 2 - 0.3))
        holes.append((dc, dw))
        doors.append(Door(dc, yw, dw, "x", (0, k + 1)))
        if k < n - 1:
            xm = r[1] + WALL_T / 2
            _wall(S, f"wall_div{k}", xm, cw + WALL_T, xm, r[3])
        x = r[1] + WALL_T
    top = cw + WALL_T + depth
    _shell(S, 0.0, L, 0.0, top)
    _wall_with_doors(S, "wall_corr", 0.0, yw, L, yw, holes)
    S.extend(door_keepouts(doors))
    stations = _stations(rng, S, rooms[1:] if rng.random() < 0.7 else rooms)
    if stations is None:
        return None
    S.extend(_station_keepouts(stations))
    # a bench / a water fountain against the corridor's south wall (below / above the band)
    for k in range(int(rng.integers(0, 3))):
        bl = float(rng.uniform(0.4, 1.2))
        bx = float(rng.uniform(bl / 2 + 0.2, L - bl / 2 - 0.2))
        out = float(rng.uniform(0.25, 0.40))
        z0 = 0.0 if rng.random() < 0.5 else float(rng.uniform(0.6, 0.8))
        if cw - out < 0.80:
            continue
        _try_put(S, [Solid(f"corr_fix{k}", bx, out / 2, bl / 2, out / 2, z0, z0 + 0.45 if z0 == 0 else z0 + 0.35,
                           kind="furniture", rgba=(0.6, 0.6, 0.62, 1.0), material="metal")], 0.0)
    return _finish("corridor", seed, rooms, rooms, S, stations, doors, rng)


def lobby(seed: int, attempt: int) -> Optional[Scenario]:
    """A lobby 8-12 x 7-10 m: a glass partition (panels on a line, a 0.9-1.2 m gap) splitting off a waiting area, a
    reception desk with an overhanging top, sofas, plants (a pot and a wider canopy above it); glossy floor."""
    rng = np.random.default_rng([seed, 504, attempt])
    W, H = rng.uniform(8.0, 12.0), rng.uniform(7.0, 10.0)
    rooms: List[Rect] = [(0.0, W, 0.0, H)]
    S: List[Solid] = []
    _shell(S, 0.0, W, 0.0, H)
    gx = float(rng.uniform(W * 0.55, W * 0.75))  # the partition at x = gx, along y
    gap_w = float(rng.uniform(0.9, 1.2))
    gap_c = float(rng.uniform(gap_w / 2 + 0.8, H - gap_w / 2 - 0.8))
    y = 0.0
    k = 0
    for a, b in ((0.0, gap_c - gap_w / 2), (gap_c + gap_w / 2, H)):
        y = a
        while y < b - 0.05:
            seg = min(1.2, b - y)
            S.append(Solid(f"glasswall{k}", gx, y + seg / 2, 0.006, seg / 2 - 0.005, 0.0, 2.2, kind="wall",
                           rgba=(0.7, 0.85, 0.9, 0.25), material="glass"))
            y += seg
            k += 1
    doors = [Door(gx, gap_c, gap_w, "y", (0, 0))]
    S.extend(door_keepouts(doors))
    stations = _stations(rng, S, [(0.0, gx - 0.1, 0.0, H)])
    if stations is None:
        return None
    S.extend(_station_keepouts(stations))
    # reception desk: a base and a top overhanging toward the room
    rl = float(rng.uniform(1.6, 2.6))
    rx, ry = float(rng.uniform(rl / 2 + 0.5, gx - rl / 2 - 0.5)), float(rng.uniform(1.5, H - 1.5))
    over = float(rng.uniform(0.15, 0.30))
    _try_put(S, [Solid("rec_base", rx, ry, rl / 2, 0.30, 0.0, 1.0, group="reception", rgba=(0.85, 0.85, 0.85, 1.0)),
                 Solid("rec_top", rx, ry - over / 2, rl / 2, 0.30 + over / 2, 1.0, 1.06, group="reception",
                       rgba=(0.3, 0.3, 0.3, 1.0), material="glossy")], 0.3)
    for k in range(int(rng.integers(1, 4))):  # sofas (fabric: dark half the time) on both sides
        sx, sy = float(rng.uniform(1.0, W - 1.0)), float(rng.uniform(1.0, H - 1.0))
        _try_put(S, [Solid(f"sofa{k}" if k else "sofa", sx, sy, 0.9, 0.42, 0.0, 0.8, kind="distractor",
                           rgba=(0.2, 0.2, 0.25, 1.0), material="dark" if rng.random() < 0.5 else "matte")], 0.3)
    for k in range(int(rng.integers(1, 4))):  # plants: a pot 0.15-0.25 half, a canopy 0.3-0.5 half at 0.5-1.6 m
        px, py = float(rng.uniform(0.6, W - 0.6)), float(rng.uniform(0.6, H - 0.6))
        pot, can = float(rng.uniform(0.15, 0.25)), float(rng.uniform(0.3, 0.5))
        _try_put(S, [Solid(f"plant{k}_pot", px, py, pot, pot, 0.0, 0.45, group=f"plant{k}", rgba=(0.4, 0.3, 0.2, 1.0)),
                     Solid(f"plant{k}_leaves", px, py, can, can, 0.55, 1.6, group=f"plant{k}",
                           rgba=(0.2, 0.5, 0.2, 1.0))], 0.2)
    return _finish("lobby", seed, rooms, rooms, S, stations, doors, rng)


def warehouse(seed: int, attempt: int) -> Optional[Scenario]:
    """A stockroom 8-12 x 6-10 m: rows of shelving (decks on posts, the lowest 0.10-0.15 m, 0.45-1.0 m deep, 2-4 m
    long) with 0.9-1.6 m aisles, boxes poking out of the decks (overhangs at deck height), pallets (0.12-0.15 m)."""
    rng = np.random.default_rng([seed, 505, attempt])
    W, H = rng.uniform(8.0, 12.0), rng.uniform(6.0, 10.0)
    rooms: List[Rect] = [(0.0, W, 0.0, H)]
    S: List[Solid] = []
    _shell(S, 0.0, W, 0.0, H)
    stations = _stations(rng, S, rooms)
    if stations is None:
        return None
    S.extend(_station_keepouts(stations))
    aisle, depth = float(rng.uniform(0.9, 1.6)), float(rng.uniform(0.45, 1.0))
    rl = float(rng.uniform(2.0, 4.0))
    decks = tuple(sorted({round(float(rng.uniform(0.10, 0.15)), 3), round(float(rng.uniform(0.8, 1.0)), 3),
                          round(float(rng.uniform(1.5, 1.8)), 3)}))
    k = 0
    x = 1.2 + depth / 2
    while x + depth / 2 < W - 1.0:
        y = 1.2 + rl / 2
        while y + rl / 2 < H - 1.0:
            trial: List[Solid] = []
            shelf_solids(trial, x, y, depth / 2, rl / 2, decks=decks, label=None, name=f"rack{k}")
            for s in trial:
                s.group, s.kind, s.material = f"rack{k}", "furniture", "metal"
            for j in range(int(rng.integers(0, 3))):  # a box poking out of a deck into the aisle
                z = decks[int(rng.integers(1, len(decks)))]
                bh = float(rng.uniform(0.1, 0.25))
                side = 1.0 if rng.random() < 0.5 else -1.0
                poke = float(rng.uniform(0.05, 0.25))
                trial.append(Solid(f"rack{k}_box{j}", x + side * (depth / 2 + poke / 2 - 0.1), y +
                                   float(rng.uniform(-rl / 2 + 0.3, rl / 2 - 0.3)), 0.1 + poke / 2, 0.15, z, z + bh,
                                   kind="clutter", group=f"rack{k}", rgba=(0.62, 0.48, 0.30, 1.0)))
            if _try_put(S, trial, 0.05):
                k += 1
            y += rl + 1.2
        x += depth + aisle
    for j in range(int(rng.integers(0, 3))):  # pallets
        px, py = float(rng.uniform(1.0, W - 1.0)), float(rng.uniform(1.0, H - 1.0))
        _try_put(S, [Solid(f"pallet{j}", px, py, 0.6, 0.5, 0.0, float(rng.uniform(0.12, 0.15)), kind="clutter_low",
                           yaw=float(rng.uniform(-0.4, 0.4)), rgba=(0.7, 0.55, 0.35, 1.0))], 0.3)
    if k == 0:
        return None
    sc = _finish("warehouse", seed, rooms, rooms, S, stations, [], rng)
    if sc is not None:
        sc.low_boxes += [s.name for s in sc.house.solids if s.name.startswith("pallet")]
    return sc


BUILDERS = {"office": office, "cafe": cafe, "corridor": corridor, "lobby": lobby, "warehouse": warehouse}


def build(kind: str, seed: int) -> Scenario:
    for attempt in range(40):
        sc = BUILDERS[kind](seed, attempt)
        if sc is not None:
            return sc
    raise RuntimeError(f"{kind}({seed}): no valid layout in 40 attempts")


__all__ = ["BUILDERS", "build", "cafe", "corridor", "lobby", "office", "warehouse"]
