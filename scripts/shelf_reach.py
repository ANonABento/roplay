"""Shelf drink reach study: per wire-shelf deck, how many cans the G2 picks, pulls out and puts on
the counter tray, and why the rest fail.

    .venv/bin/python scripts/shelf_reach.py --seeds 0-19 --levels 0.44,0.79,1.15,1.50 --jobs 3
    .venv/bin/python scripts/shelf_reach.py --seeds 0-9 --gaps 0.02,0.04,0.06 --levels 0.79 --label gaps

One trial = one can: the demo booth (`configs/venues/demo_booth_shelf.yaml`, its shelf stocked on one deck
only), the robot drives home -> shelf (navigation + LiDAR dock), picks the target can (GrabPlanner,
torso free, base shift allowed), carries it to the counter and puts it on the tray -- the real demo-2
skills, nothing shelf-specific. The target is a random front-row can (the seed picks which).

Truth from the twin, every physics step:
- the robot or the held can touching the shelf's bars (`bar_hits`, beyond the can's own deck before
  the grasp closes), the level above included;
- neighbours knocked: another can moved > 2 cm or tipped > 30 deg;
- where the can ended (on the tray, upright).

Perception is the twin's truth for the target (its pose and size, as `look` would report). Writes
out/shelf/<label>.json, prints pass rates per deck and the failure causes.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's roplay, not the venv's install

def _seeds(text: str):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def _perceived(r, it, station):
    from roplay.sim.scene import item_extents
    from roplay.storage.schemas import PerceivedObject

    p = r.d.body(it.name).xpos
    R = r.d.body(it.name).xmat.reshape(3, 3)
    return PerceivedObject(object_id=it.name, label=it.kind.replace("_", " "), station=station,
                           pose=(float(p[0]), float(p[1]), float(p[2]), math.atan2(R[1, 0], R[0, 0])),
                           extents=tuple(item_extents(it)), shape="cylinder", stamp=r.now(), source="sim_truth")


class Watch:
    """Contacts with the shelf's bars, sampled every physics step (wraps SimRobot._step)."""

    def __init__(self, r, shelf_body: str, target: str):
        import mujoco

        self.r, self.target = r, target
        m = r.m
        self.shelf = {g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == shelf_body}
        self.robot = r._robot_body
        self.tgt = m.body(target).id
        self.stage = "start"
        self.picked = False
        self.hits = Counter()  # "stage:part" -> steps in contact
        self.worst = {}  # "stage:part" -> deepest penetration (m)
        self._orig = r._step
        self._mj = mujoco

        def step(n):
            for _ in range(n):
                self._orig(1)
                self._look()
        r._step = step

    def _look(self):
        d, m = self.r.d, self.r.m
        for c in d.contact[: d.ncon]:
            g1, g2 = c.geom1, c.geom2
            if g1 in self.shelf:
                other = g2
            elif g2 in self.shelf:
                other = g1
            else:
                continue
            b = m.geom_bodyid[other]
            if self.robot[b]:
                part = m.body(b).name.split("_link")[0]
            elif b == self.tgt and self.picked:  # the can on its own deck is fine until it's picked
                part = "held can"
            else:
                continue
            key = f"{self.stage}:{part}"
            self.hits[key] += 1
            self.worst[key] = max(self.worst.get(key, 0.0), -float(c.dist))


def trial(seed: int, level: float, gap=None, per_level=(3, 4), torso: bool = True, venue: str = "demo_booth_shelf",
          place: bool = True, lidar_dock: bool = True, ready_arms: bool = False):
    import mujoco  # noqa: F401

    from roplay.sim.robot import SimRobot
    from roplay.sim.scene import generate
    from roplay.sim.shelf_drink import ShelfSkills

    t0 = time.time()
    shelf = {"levels": [level], "per_level": list(per_level), "back_row": 0.0}
    if gap is not None:
        shelf["gap"] = [gap, gap]
    scene = generate(seed, venue, shelf=shelf)
    st_name = next(n for n, s in scene.venue.stations.items() if s.role == "shelf")
    table = scene.venue.tables[scene.venue.stations[st_name].table]
    deck = min(table.surfaces(), key=lambda h: abs(h - level))
    cans = [i for i in scene.items if i.station == st_name]
    rng = np.random.default_rng([seed, 77])
    target = cans[int(rng.integers(len(cans)))]
    r = SimRobot(seed, scene=scene)
    from roplay.sim.shelf_drink import dock_tucked, stand_dock

    if not lidar_dock:
        stand_dock(r, st_name)
    if not ready_arms:
        dock_tucked(r, st_name)
    sk = ShelfSkills(r, allow_torso=torso)
    w = Watch(r, f"table_{table.name}", target.name)
    orig_doing = sk._doing

    def doing(what):
        w.stage = what.split(":")[1] if what.startswith("pick:") else what.split(":")[0]
        orig_doing(what)
    sk._doing = doing
    start = {i.name: r.d.body(i.name).xpos.copy() for i in cans if i.name != target.name}
    res = {"seed": seed, "level": level, "deck": round(deck, 3), "gap": gap, "target": target.name,
           "kind": target.kind, "n_cans": len(cans), "torso": torso, "lidar_dock": lidar_dock, "ready_arms": ready_arms,
           "target_v": None, "stage": "", "ok": False, "why": ""}
    # where the target sits along the shelf (0 = middle), and its neighbours' gaps
    c, s_ = math.cos(table.pose.yaw), math.sin(table.pose.yaw)
    dx, dy = target.pos[0] - table.pose.x, target.pos[1] - table.pose.y
    res["target_v"] = round(-s_ * dx + c * dy, 3)
    res["target_u"] = round(c * dx + s_ * dy + table.size[0] / 2, 3)
    try:
        w.stage = "drive"
        g = sk.go_to(st_name)
        res["dock"] = g.data.get("dock", {}).get("ok")
        if not g.ok:
            res.update(stage="drive", why=g.say)
            return _finish(res, r, w, start, t0, target)
        bad = _knocked(r, start)
        if bad:  # the docking itself (arms unfolding into the shelf)
            res.update(stage="dock", why=f"knocked {bad} while docking")
            return _finish(res, r, w, start, t0, target)
        obj = _perceived(r, target, st_name)
        p = sk.pick(obj)
        res["pick"] = {"status": p.status, "stage": p.stage, "say": p.say[:240],
                       "torso_moved": p.data.get("torso_moved"), "grip": p.data.get("grip"),
                       "arm": p.data.get("arm"), "notes": [str(n)[:160] for n in p.data.get("plan_notes", [])][-3:]}
        if not p.ok:
            res.update(stage="pick", why=p.say)
            return _finish(res, r, w, start, t0, target)
        w.picked = True
        res["knocked_picking"] = _knocked(r, start)  # reach, grasp, lift (before the pull-out / carry)
        w.stage = "carry"
        if not place:
            sk._carry()
            res.update(ok=True, stage="carried")
            return _finish(res, r, w, start, t0, target)
        g = sk.go_to("counter")
        res["knocked_leaving"] = _knocked(r, start)  # + the carry move and backing away from the shelf
        if not g.ok:
            res.update(stage="carry", why=g.say)
            return _finish(res, r, w, start, t0, target)
        w.stage = "place"
        pl = sk.place(obj, "tray", "quick_place")
        if not pl.ok:
            res.update(stage="place", why=pl.say)
            return _finish(res, r, w, start, t0, target)
        res.update(ok=True, stage="placed")
    except Exception as e:  # a crash is a failed trial, not a crashed sweep
        res.update(stage=res["stage"] or w.stage, why=f"{type(e).__name__}: {e}"[:300])
    return _finish(res, r, w, start, t0, target)


def _knocked(r, start):
    out = []
    for n, p0 in start.items():
        p = r.d.body(n).xpos
        up = float(r.d.body(n).xmat.reshape(3, 3)[2, 2])
        if np.linalg.norm(p - p0) > 0.02 or up < math.cos(math.radians(30)):
            out.append(n)
    return out


def _finish(res, r, w, start, t0, target):
    res["knocked"] = _knocked(r, start)
    res["bar_hits"] = dict(w.hits)
    res["bar_depth_mm"] = {k: round(v * 1e3, 1) for k, v in w.worst.items()}
    res["health"] = r.health()[:3]
    p = r.d.body(target.name).xpos
    res["target_final"] = [round(float(v), 3) for v in p]
    res["sim_s"], res["wall_s"] = round(r.now(), 1), round(time.time() - t0, 1)
    res["cause"] = cause(res)
    if res["ok"] and res["cause"] != "pass":
        res["ok"] = False  # placed, but it hit the shelf or knocked a neighbour on the way: not clean
    return res


def cause(res) -> str:
    """One bucket per trial: the first thing that went wrong."""
    hard = {k: v for k, v in res.get("bar_hits", {}).items() if res.get("bar_depth_mm", {}).get(k, 0) > 2.0}
    if res.get("ok") and not hard and not res.get("knocked"):
        return "pass"
    st, why = res.get("stage", ""), res.get("why", "")
    if st == "dock":
        return "dock: arms knocked cans"
    if st == "drive":
        return "drive: " + why[:50]
    if st == "pick":
        pk = res.get("pick") or {}
        if pk.get("stage") == "plan":
            return "pick plan: no reachable grip"
        return f"pick {pk.get('stage') or ''}: " + why[:40]
    if res.get("knocked"):
        return f"knocked a neighbour ({st})"
    if hard:
        first = sorted(hard, key=lambda k: -res["bar_depth_mm"][k])[0]
        return f"hit the shelf at {first.split(':')[0]} ({first.split(':')[1]})"
    if st == "carry":
        return "carry: " + why[:50]
    if st == "place":
        return "place: " + why[:50]
    return (st + ": " + why)[:60]


def _job(a):
    seed, level, gap, torso, place, lidar, ready = a
    return trial(seed, level, gap, torso=torso, place=place, lidar_dock=lidar, ready_arms=ready)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--levels", default="0.44,0.79,1.15,1.50")
    ap.add_argument("--gaps", default=None, help="fixed can gaps to compare, e.g. 0.02,0.04,0.06 (default: roles.yaml range)")
    ap.add_argument("--no-torso", action="store_true", help="torso fixed (A3 compares)")
    ap.add_argument("--no-place", action="store_true", help="stop after the carry pose (faster)")
    ap.add_argument("--stand-dock", action="store_true", help="dock at the shelf on navigation's stand spot (default: LiDAR)")
    ap.add_argument("--ready-arms", action="store_true", help="dock at the shelf with the arms at the ready pose (default: tucked)")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--label", default="shelf_reach")
    a = ap.parse_args()
    levels = [float(x) for x in a.levels.split(",")]
    gaps = [float(x) for x in a.gaps.split(",")] if a.gaps else [None]
    jobs = [(s, lv, g, not a.no_torso, not a.no_place, not a.stand_dock, a.ready_arms) for lv in levels for g in gaps for s in _seeds(a.seeds)]
    if a.jobs > 1:
        ex = ProcessPoolExecutor(a.jobs)
        results = ex.map(_job, jobs)
    else:
        results = map(_job, jobs)
    out = []
    for r in results:
        out.append(r)
        print(f"deck {r['deck']:.2f} gap {r['gap']} seed {r['seed']:3d} {r['target']:18s} "
              f"{'PASS' if r['ok'] else 'FAIL'} [{r['cause']}] {r['sim_s']} s sim {r['wall_s']} s wall", flush=True)
    by = defaultdict(list)
    for r in out:
        by[(r["level"], r["gap"])].append(r)
    print()
    for (lv, g), rs in sorted(by.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0)):
        n = sum(r["ok"] for r in rs)
        print(f"deck {lv:.2f} m, gap {g if g is not None else 'roles'}: {n}/{len(rs)} = {n / len(rs):.0%}")
        for c, k in Counter(r["cause"] for r in rs if not r["ok"]).most_common():
            print(f"    {k:3d}  {c}")
    Path("out/shelf").mkdir(parents=True, exist_ok=True)
    Path(f"out/shelf/{a.label}.json").write_text(json.dumps({"runs": out}, indent=1, default=str))
    print(f"out/shelf/{a.label}.json")


if __name__ == "__main__":
    main()
