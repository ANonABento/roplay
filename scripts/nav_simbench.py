#!/usr/bin/env python3
"""Navigation sim benchmark (nav-simbench, 12-18): generated rooms (ProcTHOR-10k imports + our procedural ones, each
with a conveyor belt, a shelf and a table, clutter, narrow doors, people) in the MuJoCo twin, the robot's own navigation
code driving (real_nav over the fake vendor GDK, the LiDAR watch, the floor watch, smooth, the turn guard, arrive), and
a truth scorecard. Changes to G2 navigation are checked here before any robot run.

    python scripts/nav_simbench.py --quick                      # ~2-4 min on the Mac (3 workers): a smoke scorecard
    python scripts/nav_simbench.py --full --workers 12 --out results/nav_simbench/full.json      # the desktop
    python scripts/nav_simbench.py --sweep --workers 12 --out results/nav_simbench/sweep.json    # clearance sweep
    python scripts/nav_simbench.py --lang                       # language -> place on paraphrases (no sim)
    python scripts/nav_simbench.py --one goto proc 3 -v         # one job, its log (reproduce a failure by its seed)

**Tasks** (each on a generated room, `simbench_rooms.scenario(source, seed)`; the robot starts at the room's home):
- `goto`: look around once at home (look_around: 12 headings, the landmark rig through the head camera), accept the
  suggestions, then each station by a paraphrase ("take me to the assembly line"): place_words.resolve -> real_nav
  go_to (normal_navi to the stand-off, our final approach, the aim at the face). A station not seen from home is
  `unseen` (explore_go's case).
- `explore_go` (--full): the station in another room: frontier exploration (explore.Explorer, real_nav.drive_path)
  with the landmark rig looking on the way until the station is suggested, then go_to it.
- `follow`: a person leads the robot round the room (lead mode: they wait for it); follow (FollowController).
- `doorway`: drive_path through a 0.75-0.90 m door from 1.6 m before it, 0-20 deg off square; variants `default`
  and `tight` (ROPLAY_NAV_TIGHT=1, the squeeze).
- `giveway`: drive_path 3-4.5 m along an open line while a person walks at the robot from the far end (polite: steps
  to their right to pass).

**Metrics** (truth, from the twin; names follow scripts/nav_scorecard.py where it has one: success, spl, path_ratio,
min_clear, contacts, t): `success` (goto: done + parked 0.46 +- 0.10 m off the right station's face, square within
10 deg, no contact; others per task), `spl` (success x shortest / max(driven, shortest): the shortest from a grid
Dijkstra keeping the base's centre 0.36 m from everything), `path_ratio`, `min_clear` (footprint to anything),
`min_clear_obst` (to anything but the target station), `contacts` (events), split by cause (nav-follow3:
`contacts_robot`, the base's own motion closed the gap or the thing was static -- these must be 0 and fail a run;
`contacts_walker`, a walking person stepped into a base that stood or backed away -- reported), `box_runovers` (low clutter
touched; must be 0), `stalls`, `replans`, `wiggles_per_m` (base yaw-rate sign flips over 0.05 rad/s per metre),
`wheel_revs_per_m` (steering reversals per metre, velocity mode), `t` (sim s).

**Clearance sweep** (`--sweep`): our margins (watch SIDE_MARGIN / STOP_MARGIN, smooth HOLD_GAP, the squeeze's side and
hold gap) set to one value m, the vendor's own check OFF (our layer alone is the stop: the worst case), across sensor
noise x1 / x2 and command latency 0.15 / 0.30 s; scenes: a low box ahead, a tall box ahead, a box beside the way at
m + 0-4 cm, a person stepping in 0.6-1.2 m ahead, a door 0.66 + 2 (m + 2 cm) wide. A recommendation only: no default
changes.

Every row carries `seed` and `scenario`: `--one <task> <source> <seed>` replays it.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

DATA_DIR = ROOT / "data" / "procthor10k"
CACHE_DIR = ROOT / "data" / "nav_simbench_cache"  # generated rooms, one pickle per (source, seed, generator code)
STATIONS = ("conveyor belt", "shelf", "table")
WALKER_GROUP = "walker"  # simbench_rooms.WALKER: the tasks' walker (standing people stay obstacles in the start checks)
PICK_STANCE = 0.46
STANCE_TOL = 0.10  # m: parked within this of the pick stance (the user: "parks close"; pick_ready keeps 5 cm)
SQUARE_TOL = 10.0  # deg
START_CLEAR = 0.62  # m truth clearance at a task's start / end (arrive.VENDOR_GOAL_CLEAR: the vendor's own margin)
AVOID_R = 1.5  # m: the follow walker's waypoints keep this far from the robot's start (Walker.LEAD_SKIP + 0.5)
FOLLOW_BACK = tuple(np.arange(0.8, 3.01, 0.2))  # m back along the follow walker's route the follower may be (follow's
#                                                1.2 m stand-off; it lags further on a turn or held by clutter)
PASS_R = 1.0  # m: no leg of the follow walker's route passes nearer the follower than this
JOB_WALL_S = 900.0  # s: a job still running after this is ended as an error (a hung sim thread must not hang the run)

# paraphrases the goto task says (held-in: the resolver's own vocabulary; --lang also scores a held-out set)
SAY = {
    "conveyor belt": ("go to the conveyor belt", "go to the conveyor", "take me to the assembly line",
                      "head over to the belt", "drive to the production line", "could you go to the conveyor please",
                      "go to the convair belt"),
    "shelf": ("go to the shelf", "go to the shelves", "head to the rack", "take me to the shelving unit",
              "drive over to the wire rack", "could you go to the shelf please", "go to the shelve"),
    "table": ("go to the table", "go to the desk", "take me to the workbench", "head over to the work table",
              "drive to the table please", "could you go to the bench", "go to the tabel"),
}


# --- helpers ------------------------------------------------------------------------------------------------------------
def _rng(seed: int, task: str) -> np.random.Generator:
    return np.random.default_rng([seed, sum(map(ord, task))])


def _count(events: Sequence[str], *subs: str) -> int:
    return sum(1 for e in events if any(s in e for s in subs))


def _ev(events, n: int = 8) -> List[str]:
    """The drive's notable events (holds, stalls, squeezes, blocks), the last n."""
    keep = [e for e in events if any(k in e for k in ("held", "stall", "squeeze", "blocked", "replan", "back", "turn"))]
    return [e[:160] for e in keep[-n:]]


def _stalls(events) -> int:
    return _count(events, "stall")


def _replans(events) -> int:
    return max(0, _count(events, "normal_navi ->") - 1) + _count(events, "replan", "no path to the place",
                                                                 "sending the goal again")


def _seg_metrics(seg, events: Sequence[str] = ()) -> Dict:
    path = max(seg.path_m, 1e-6)
    return {"t": seg.t, "path_m": round(seg.path_m, 2), "min_clear": _r(seg.min_clear), "min_clear_obst": _r(seg.min_clear_obst),
            "min_clear_low": _r(seg.min_clear_low), "min_person_gap": _r(seg.min_person_gap), "contacts": seg.contacts,
            "contacts_robot": seg.contacts_robot, "contacts_walker": seg.contacts_walker,
            "stops": seg.stops, "phantom_stops": seg.phantom_stops, "phantom_at": seg.phantom_at[:4],
            "contact_with": seg.contact_with[:4], "box_runovers": seg.box_runovers, "stalls": _stalls(events),
            "replans": _replans(events), "wiggles_per_m": round(seg.wz_flips / max(path, 0.5), 3),
            "wheel_revs_per_m": round(seg.steer_revs / max(path, 0.5), 3),
            # sim2-realism: the whole body above the chassis (simbench_contact): contact events and the parts
            "body_contacts": getattr(seg, "body_contacts", 0), "body_parts": getattr(seg, "body_parts", [])[:4],
            "min_body_clear": _r(getattr(seg, "min_body_clear", None))}


def _gaze_mark(rig) -> Optional[Dict]:
    """nav-lowbox: the gaze scheduler's counters now (None: no gaze in this bench / not started yet)."""
    g = getattr(rig, "gaze", None)
    s = getattr(g, "sched", None) if g is not None else None
    if s is None:
        return {"ticks": 0, "floor_ticks": 0, "floor_looks": 0, "stale_ticks": 0} if g is not None else None
    st = s.stats
    return {"ticks": st.ticks, "floor_ticks": st.floor_ticks, "floor_looks": st.floor_looks, "stale_ticks": st.stale_ticks}


def _gaze_cols(rig, mark: Optional[Dict], ticks: Sequence[Dict] = ()) -> Dict:
    """The gaze's cost over one task: head_down (share of the gaze's ticks in a floor look: the 12-17 complaint),
    floor looks, the start gate (nav_card: the longest / total start held still for a look), sweep waits
    (nav-lowbox's seen-sweep check: ticks a turn / arc waited for its glance)."""
    out: Dict = {}
    now = _gaze_mark(rig)
    if mark is not None and now is not None:
        n = now["ticks"] - mark["ticks"]
        out.update(gaze_ticks=n, head_down=_r((now["floor_ticks"] - mark["floor_ticks"]) / n if n else None),
                   floor_looks=now["floor_looks"] - mark["floor_looks"], stale_ticks=now["stale_ticks"] - mark["stale_ticks"])
    if ticks:
        try:
            from roplay.runtime.navigation import nav_card

            tm = nav_card.tick_metrics(list(ticks))
            out.update(gaze_start_max_s=tm.get("gaze_start_max_s"), gaze_start_total_s=tm.get("gaze_start_total_s"),
                       gaze_creep_ticks=tm.get("gaze_creep_ticks"))
        except Exception:  # noqa: BLE001
            pass
        out["sweep_wait_ticks"] = sum(1 for tk in ticks if tk.get("held") == "sweep" or "sweep" in (tk.get("throttle") or ()))
    return out


def _r(v, n=3):
    return None if v is None or not math.isfinite(v) else round(float(v), n)


def _map_xy(rig) -> Tuple[float, float]:
    p = rig.d.poses.pose()
    return (p[0], p[1]) if p else rig.to_map(rig.w.true[:2])


def _to_world(rig, xy):
    from roplay.runtime.navigation.twin_hw import compose

    p = compose(rig.w.map_origin, (xy[0], xy[1], 0.0))
    return p[0], p[1]


def _truth_in_map(rig):
    """The room's truth landmarks in the map frame (the map's origin is home; suggestions are map-frame)."""
    from roplay.runtime.navigation.house_twin import Landmark

    h0 = rig.w.map_origin[2]
    out = []
    for lm in rig.sc.house.landmarks:
        x, y = rig.to_map((lm.x, lm.y))
        out.append(Landmark(lm.label, x, y, lm.yaw - h0, lm.depth, lm.length))
    return out


def _park(rig) -> Tuple[float, float]:
    """Where the walker waits between tasks: 1 m outside the house's walls (simbench_rooms parks it there)."""
    bx0, bx1, by0, by1 = rig.sc.house.bounds
    return bx1 + 1.0, by1 + 1.0


def _free_line(occ, x, y, th, length, need) -> bool:
    for f in np.linspace(0.0, length, max(2, int(length / 0.05))):
        if occ.at(x + f * math.cos(th), y + f * math.sin(th)) < need:
            return False
    return True


FREE_AHEAD = 0.30  # m: a drive that ended blocked with this much truly free ahead of its footprint held for nothing


def _free_ahead(rig, reach: float = 1.0, step: float = 0.05, skip=None) -> float:
    """nav-goto3: how far the base's footprint could truly slide straight ahead before touching anything (truth;
    `skip`: a station label left out -- the place it parks at)."""
    from roplay.runtime.navigation.simbench_world import fp_clear

    solids = [s_ for s_ in rig.sc.house.footprints() if s_.group != WALKER_GROUP and (skip is None or s_.label != skip)]
    x, y, th = rig.w.true
    d = 0.0
    while d < reach:
        nd = d + step
        if fp_clear((x + nd * math.cos(th), y + nd * math.sin(th), th), solids) <= 0.0:
            break
        d = nd
    return d


def _false_hold(rig, status: str, skip=None) -> Dict:
    """nav-goto3: a `blocked` end with FREE_AHEAD of truly free floor straight ahead (a hold for nothing: the vendor's
    padding, our margin, a phantom) -> false_hold 1. `free_ahead` on every blocked row."""
    if status != "blocked":
        return {"false_hold": 0}
    try:
        fa = _free_ahead(rig, skip=skip)
    except Exception:  # noqa: BLE001
        return {"false_hold": None}
    return {"false_hold": int(fa >= FREE_AHEAD), "free_ahead": round(fa, 2)}


# --- tasks --------------------------------------------------------------------------------------------------------------
def t_goto(rig, rng, log) -> List[Dict]:
    from roplay.runtime.navigation import look_around as la
    from roplay.runtime.navigation import place_words
    from roplay.runtime.navigation.landmarks import LandmarkStore, grade
    from roplay.runtime.navigation.object_memory import ObjectMemory
    from roplay.runtime.navigation.places import PlaceMap
    from roplay.runtime.navigation.room1_twin import grade_stance, twin_rig
    from roplay.runtime.navigation.simbench_rooms import shortest_path_m

    sc, d, w = rig.sc, rig.d, rig.w
    places = PlaceMap(rig.map_id, rig.root)
    memory = ObjectMemory(rig.map_id, rig.root)
    lrig = twin_rig(rig.sim, w, d, memory, rig.seed)
    rows: List[Dict] = []
    try:
        t0 = w.clock()
        res = la.look_around(d, lrig, turns=la.TURNS, clock=w.clock, log=log)
        la.persist(res, rig.map_id, rig.root)
        la.accept(rig.map_id, rig.root, places)
        seg = rig.mon.segment()
        g = grade(res.suggestions, _truth_in_map(rig))
        rows.append({"task": "look", "status": res.status, "why": res.why[:160], "success": int(res.status == "done"),
                     "found": g["found"], "false": [f["label"] for f in g["false"]], "places": places.names(),
                     "suggestions": [[o.label, *[round(v, 2) for v in _to_world(rig, (o.x, o.y))]]
                                     for o in res.suggestions],
                     **_seg_metrics(seg), "t": round(w.clock() - t0, 1)})
        lms = LandmarkStore(rig.map_id, rig.root).items
        rows[-1]["landmarks"] = [[o.get("name"), o.get("label"), o.get("hits"), o.get("misses")] for o in lms]
        order = [STATIONS[i] for i in rng.permutation(len(STATIONS))]
        for lab in order:
            st = sc.stations[lab]
            phrase = str(rng.choice(SAY[lab]))
            start = w.true
            r = place_words.resolve(phrase, places, lms, robot_xy=_map_xy(rig))
            base = places.resolve(place_words.strip_request(phrase))
            row: Dict = {"task": "goto", "station": lab, "said": phrase, "lang_how": r.how,
                         "lang_label": r.label, "lang_ok": int(r.label == lab),
                         "baseline_ok": int(base is not None and place_words._label_of_place(base) == lab),
                         "seen": int(lab in g["found"] or any(o["label"] == lab for o in lms))}
            if r.place is None and r.how == "unseen" and _seek_on():
                # nav-goto2 ($ROPLAY_NAV_SEEK=1): the robot's own seek (seek.py: the landmark memory, then a short
                # exploration with the landmark rig looking until it sees one), then the words again
                sk = _seek(rig, lab, places, log)
                lms = LandmarkStore(rig.map_id, rig.root).items
                row.update(sought=sk.status, t_seek=_r(sk.t, 1), seek_how=sk.how)
                r = place_words.resolve(phrase, places, lms, robot_xy=_map_xy(rig))
                row.update(lang_how=r.how, lang_label=r.label, lang_ok=int(r.label == lab))
                start = w.true
            exp = _expect(sc, lab)
            if exp:
                row["expect"] = exp
            if r.place is None:
                # (sim2-world: a station behind a gap the base can't pass is to be refused: not finding a way there
                # -- unseen / unresolved -- is that refusal, a success)
                row.update(status="unseen" if row["seen"] == 0 else "unresolved", success=int(exp == "refuse"),
                           why=r.ask or r.how)
                rows.append(row)
                log(f"[goto] {lab}: {row['status']} ({phrase!r})")
                continue
            L = shortest_path_m(sc.house, start, st.stand)
            rig.mon.target = lab
            rig.mon.segment()
            gm = _gaze_mark(rig)
            spin0 = w.navi_spin_s
            nr = d.go_to(tuple(r.place.pose), threading.Event(), place=r.place)
            seg = rig.mon.segment()
            row.update(vendor_spin_s=round(w.navi_spin_s - spin0, 2), **_false_hold(rig, nr.status, lab))
            rig.mon.target = None
            truth = grade_stance(sc.house, lab, w.true)
            right = math.dist(w.true[:2], st.stand[:2]) < 1.2 or (truth.get("face_m", 9) < 0.8)
            ok = (nr.status == "done" and right and abs(truth.get("face_m", 9) - PICK_STANCE) <= STANCE_TOL
                  and truth.get("square_deg", 99) <= SQUARE_TOL and seg.contacts == 0)
            if exp == "refuse":  # (sim2-world: a clean refusal -- not there, nothing touched -- is the success)
                ok = seg.contacts == 0 and not (nr.status == "done" and right)
            m = _seg_metrics(seg, nr.events)
            row.update(status=nr.status, why=nr.why[:200], success=int(ok), truth=truth,
                       shortest_m=_r(L, 2), spl=round(ok * L / max(seg.path_m, L), 3) if math.isfinite(L) else 0.0,
                       path_ratio=_r(seg.path_m / L if math.isfinite(L) and L > 0.1 else None, 2),
                       pick_ready=int(bool(truth.get("pick_ready"))), events=list(nr.events)[-10:], **m,
                       **_gaze_cols(rig, gm))
            rows.append(row)
            log(f"[goto] {lab}: {nr.status} ok={ok} face={truth.get('face_m')} sq={truth.get('square_deg')} "
                f"contacts={seg.contacts} t={seg.t} ({nr.why[:100]})")
    finally:
        lrig.render.submit(lambda: None).result()
        lrig.render.shutdown()
    return rows


def _expect(sc, label: str) -> Optional[str]:
    """sim2-world's expectation for a station: reach / refuse (behind a passage under 0.72 m); None: no world."""
    w = getattr(sc, "world", None)
    return (getattr(w, "expect", None) or {}).get(label) if w is not None else None


def _seek_on() -> bool:
    from roplay.runtime.navigation.seek import seek_on

    return seek_on()


def _seek(rig, lab: str, places, log):
    """The robot's seek (seek.py) in the bench: its landmark rig looking as explore_go's (SPARSE), the area round the
    base it knows (no house bounds: the robot has none)."""
    from roplay.runtime.navigation.fake_vendor import BASE_Z
    from roplay.runtime.navigation.landmarks import SPARSE
    from roplay.runtime.navigation.landmarks_twin import rig_factory
    from roplay.runtime.navigation.object_memory import ObjectMemory
    from roplay.runtime.navigation.real_nav import gdk_scans
    from roplay.runtime.navigation.seek import seek

    d, w = rig.d, rig.w
    lrig = rig_factory(1.5, rig.seed, ObjectMemory(rig.map_id, rig.root), mode=SPARSE)(rig.sim, w, d)
    try:
        return seek(d, lrig, lab, rig.map_id, rig.root, places, gdk_scans(d.v), w.profile(), BASE_Z, clock=w.clock,
                    wait=w.wait, log=log)
    finally:
        lrig.render.submit(lambda: None).result()
        lrig.render.shutdown()


def t_explore_go(rig, rng, log, budget_s: float = 300.0) -> List[Dict]:
    """The target: a station in another room than home's (else the farthest one); explore until it is suggested."""
    from roplay.runtime.navigation.explore import Explorer, standable
    from roplay.runtime.navigation.fake_vendor import BASE_Z
    from roplay.runtime.navigation.landmarks import SPARSE, LandmarkStore
    from roplay.runtime.navigation.landmarks_twin import rig_factory
    from roplay.runtime.navigation.object_memory import ObjectMemory
    from roplay.runtime.navigation.places import PlaceMap
    from roplay.runtime.navigation import look_around as la, place_words
    from roplay.runtime.navigation.real_nav import gdk_scans
    from roplay.runtime.navigation.room1_twin import grade_stance
    from roplay.runtime.navigation.simbench_rooms import shortest_path_m
    from roplay.runtime.navigation.twin_hw import compose, inverse

    sc, d, w = rig.sc, rig.d, rig.w
    home = sc.house.home
    room_home = next((k for k, r in enumerate(sc.rooms_of) if r[0] <= home[0] <= r[1] and r[2] <= home[1] <= r[3]), 0)
    far = [s for s in sc.stations.values() if s.room != room_home] or \
        sorted(sc.stations.values(), key=lambda s: -math.dist(s.stand[:2], home[:2]))[:1]
    st = far[0]
    lab = st.label
    memory = ObjectMemory(rig.map_id, rig.root)
    places = PlaceMap(rig.map_id, rig.root)
    d.v.start_mapping()
    bx0, bx1, by0, by1 = sc.house.bounds
    corners = [compose(inverse(home), (x, y, 0.0))[:2] for x in (bx0, bx1) for y in (by0, by1)]
    bound = (min(c[0] for c in corners) - 0.5, max(c[0] for c in corners) + 0.5,
             min(c[1] for c in corners) - 0.5, max(c[1] for c in corners) + 0.5)
    ex = Explorer(d, gdk_scans(d.v), w.profile(), BASE_Z, bound, budget_s=budget_s, clock=w.clock, wait=w.wait,
                  log=log)
    lrig = rig_factory(1.5, rig.seed, memory, mode=SPARSE)(rig.sim, w, d)
    lrig.attach(ex, d)
    cancel = threading.Event()
    found = {"t": None}

    def watcher():
        ev = threading.Event()
        while not cancel.is_set():
            w.wait(ev, 2.0)
            try:
                if any(s.label == lab for s in lrig.lmap.suggestions(standable(ex.grid))):
                    found["t"] = w.clock()
                    cancel.set()
            except Exception:  # noqa: BLE001
                pass
    th = threading.Thread(target=watcher, daemon=True)
    th.start()
    t0 = w.clock()
    rows: List[Dict] = []
    try:
        res = ex.run(cancel)
        cancel.set()
        lrig.wait_idle()
        seg = rig.mon.segment()
        sugg = lrig.lmap.suggestions(standable(ex.grid))
        LandmarkStore(rig.map_id, rig.root).update(sugg)
        la.accept(rig.map_id, rig.root, places)
        explore_row = {"task": "explore", "station": lab, "status": res.status, "why": res.why[:160],
                       "found_station": int(found["t"] is not None), "t_find": _r(found["t"] - t0 if found["t"] else None, 1),
                       **_seg_metrics(seg, res.events)}
        rows.append(explore_row)
        phrase = str(rng.choice(SAY[lab]))
        lms = LandmarkStore(rig.map_id, rig.root).items
        r = place_words.resolve(phrase, places, lms, robot_xy=_map_xy(rig))
        row: Dict = {"task": "explore_go", "station": lab, "said": phrase, "lang_how": r.how,
                     "lang_ok": int(r.label == lab)}
        if r.place is None:
            row.update(status="unseen", success=0, why=r.how, t=_r(w.clock() - t0, 1))
            rows.append(row)
            return rows
        L = shortest_path_m(sc.house, home, st.stand)
        rig.mon.target = lab
        nr = d.go_to(tuple(r.place.pose), threading.Event(), place=r.place)
        seg2 = rig.mon.segment()
        row.update(**_false_hold(rig, nr.status, lab))
        truth = grade_stance(sc.house, lab, w.true)
        ok = (nr.status == "done" and abs(truth.get("face_m", 9) - PICK_STANCE) <= STANCE_TOL
              and truth.get("square_deg", 99) <= SQUARE_TOL and seg.contacts + seg2.contacts == 0)
        tot = seg.path_m + seg2.path_m
        m = _seg_metrics(seg2, nr.events)
        m.update(contacts=seg.contacts + seg2.contacts, contacts_robot=seg.contacts_robot + seg2.contacts_robot,
                 contacts_walker=seg.contacts_walker + seg2.contacts_walker, box_runovers=seg.box_runovers + seg2.box_runovers,
                 min_clear=_r(min(seg.min_clear, seg2.min_clear)), path_m=round(tot, 2), t=_r(w.clock() - t0, 1))
        row.update(status=nr.status, why=nr.why[:200], success=int(ok), truth=truth, shortest_m=_r(L, 2),
                   spl=round(ok * L / max(tot, L), 3) if math.isfinite(L) else 0.0,
                   path_ratio=_r(tot / L if math.isfinite(L) and L > 0.1 else None, 2), **m)
        rows.append(row)
        return rows
    finally:
        cancel.set()
        lrig.render.submit(lambda: None).result()
        lrig.render.shutdown()


def _seg_dist(p, a, b) -> float:
    """Point p to the segment a-b."""
    ax, ay, bx, by = a[0], a[1], b[0], b[1]
    L2 = (bx - ax) ** 2 + (by - ay) ** 2
    u = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((p[0] - ax) * (bx - ax) + (p[1] - ay) * (by - ay)) / L2))
    return math.dist(p, (ax + u * (bx - ax), ay + u * (by - ay)))


def _behind(path: Sequence[Tuple[float, float]], back: float) -> Tuple[float, float]:
    """The point `back` m behind the end of a polyline (its start if it is shorter)."""
    for k in range(len(path) - 1, 0, -1):
        a, b = path[k - 1], path[k]
        L = math.dist(a, b)
        if L >= back:
            u = back / max(L, 1e-9)
            return b[0] + u * (a[0] - b[0]), b[1] + u * (a[1] - b[1])
        back -= L
    return path[0]


def _walker_route(occ, rng, start_xy, n: int = 5, need: float = 0.75,
                  avoid: Optional[Tuple[float, float]] = None) -> List[Tuple[float, float]]:
    """A walk of n legs (1.5-4.5 m each, a free line). `avoid` (nav-follow3, the follow task: the robot's start): no
    waypoint within AVOID_R of it -- a leader doesn't lead the robot back to where it stands (before: proc 7's first
    waypoint was 0.11 m from home) -- and no leg passes within PASS_R of where the follower may be (home for the
    first leg, else 0.8-3 m back along the walk: FOLLOW_BACK): a leg back through the follower is a give-way, not a lead (proc
    2's walk crossed its 4 m room through the robot on every leg); a room too small for that allows the pass. A leg no
    draw satisfies is left out."""
    pts, cur = [], start_xy
    walk = [avoid, start_xy] if avoid is not None else [start_xy]
    ok = np.argwhere(occ.inside & (occ.clear >= need))
    for k in range(n):
        # (a room too small for that: a pass allowed, and waypoints down to the walker's own skip radius)
        for pass_r, avoid_r in (((PASS_R, AVOID_R), (0.0, AVOID_R), (0.0, 1.0)) if avoid is not None else ((0.0, 0.0),)):
            found = False
            for _try in range(200):
                i, j = ok[int(rng.integers(len(ok)))]
                q = (float(occ.xs[i]), float(occ.ys[j]))
                L = math.dist(cur, q)
                if not 1.5 <= L <= 4.5:
                    continue
                if avoid is not None:
                    if math.dist(q, avoid) < avoid_r:
                        continue
                    fols = [avoid] if k == 0 else [_behind(walk, b) for b in FOLLOW_BACK]
                    if pass_r > 0 and min(_seg_dist(f, cur, q) for f in fols) < pass_r:
                        continue
                th = math.atan2(q[1] - cur[1], q[0] - cur[0])
                if _free_line(occ, cur[0], cur[1], th, L, 0.45):
                    pts.append(q)
                    walk.append(q)
                    cur, found = q, True
                    break
            if found:
                break
    return pts


def _place_walker(rig, rng, occ, lead: float, need_line: float = START_CLEAR) -> Optional[Tuple[float, Tuple[float, float]]]:
    """A heading from home with `lead` m of free line ahead: (heading, the point lead ahead)."""
    hx, hy, h0 = rig.sc.house.home
    for k in range(24):
        th = h0 + (k // 2 + 1) * (1 if k % 2 else -1) * math.radians(15) if k else h0
        if _free_line(occ, hx, hy, th, lead + 0.3, need_line):
            return th, (hx + lead * math.cos(th), hy + lead * math.sin(th))
    return None


def t_follow(rig, rng, log, secs: float = 45.0) -> List[Dict]:
    from roplay.runtime.navigation.follow_replay import state_share
    from roplay.runtime.navigation.simbench_rooms import WALKER, Occ, PersonSpec
    from roplay.runtime.navigation.simbench_world import Walker

    sc, d, w = rig.sc, rig.d, rig.w
    occ = Occ(sc.house, skip=lambda s: s.group == WALKER_GROUP)
    got = _follow_start(occ, rng, sc.house.home, Walker.WALK2)
    if isinstance(got, str):
        return [{"task": "follow", "status": "skipped", "why": got, "success": None}]
    hx, hy, th, moved_m, sxy, route, need = got
    rig.put((hx, hy, th))
    spec = PersonSpec(WALKER, sxy[0], sxy[1], walk=route, speed=0.5)
    wk = Walker(spec, "lead")
    rig.sim.move_person(WALKER, *sxy)
    rig.mon.add_walker(wk)
    rig.feed.walker = wk
    rig.mon.segment()
    cancel = threading.Event()
    track: List[Tuple[float, Tuple, Tuple]] = []

    def timer():
        ev = threading.Event()
        t0 = w.clock()
        while not cancel.is_set() and w.clock() - t0 < secs:
            w.wait(ev, 0.1)
            with w.lock:
                track.append((w.clock(), w.true, wk.xy, math.hypot(w.vx, w.vy)))
            if wk.k >= len(route) and w.clock() - t0 > 5.0 and math.hypot(w.vx, w.vy) < 0.02 and len(track) > 30 \
                    and all(tk[3] < 0.02 for tk in track[-20:]):
                break  # (the walk is over and the robot stands: done early)
        cancel.set()
    tt = threading.Thread(target=timer, daemon=True)
    tt.start()
    gm = _gaze_mark(rig)
    r = d.follow(cancel)
    cancel.set()
    tt.join(2.0)
    seg = rig.mon.segment()
    rig.feed.walker = None
    wk.active = False
    rig.sim.move_person(WALKER, *_park(rig))
    ticks = list(d.ticks)
    share = state_share([tk.get("state", "?") for tk in ticks])
    try:  # nav-follow3: the recorded-run card's numbers on these ticks (nav_card.tick_metrics), for a like-for-like read:
        # `following_open` is following among the ticks the person is beyond PED_RESUME and not giving way (the
        # robot's ~97 %); `following` above is over every tick (a person standing close counts against it)
        from roplay.runtime.navigation import nav_card

        tm = nav_card.tick_metrics(ticks)
    except Exception:  # noqa: BLE001
        tm = {}
    bearings, end_gap = [], None
    for t, p, q, v in track:
        if v > 0.1:
            b = math.atan2(q[1] - p[1], q[0] - p[0]) - p[2]
            bearings.append(abs(math.atan2(math.sin(b), math.cos(b))))
    if track:
        end_gap = math.dist(track[-1][1][:2], track[-1][2])
    m = _seg_metrics(seg, r.events)
    walked = max(wk.path_m, 1e-6)
    # (nav-follow3: a follow that ended "failed" -- lost them, a robot error -- is no success; before, a run lost on
    # its second tick had following 1 of 2 ticks = 0.5 and passed)
    ok = (seg.contacts_robot == 0 and share.get("following", 0.0) >= 0.5 and end_gap is not None and end_gap <= 2.6
          and seg.min_person_gap >= 0.20 and r.status != "failed")
    return [{"task": "follow", "status": r.status, "why": r.why[:160], "success": int(ok),
             "following": share.get("following", 0.0), "holding": share.get("holding", 0.0),
             "giving_way": share.get("giving way", 0.0), "following_open": tm.get("following_open"),
             "open_ticks": tm.get("open_ticks"), "cmd_desire_open": tm.get("cmd_desire_open"),
             "held_ticks": tm.get("held"), "turn_holds": tm.get("turn_holds"), "obstacle_holds": tm.get("obstacle_holds"),
             "searching": round(share.get("searching", 0.0) + share.get("lost", 0.0), 3),
             "direct_deg": _r(math.degrees(float(np.mean(bearings))) if bearings else None, 1),
             "direct_p90_deg": _r(math.degrees(float(np.quantile(bearings, 0.9))) if bearings else None, 1),
             "end_gap": _r(end_gap, 2), "walked_m": round(wk.path_m, 2),
             "path_ratio": _r(seg.path_m / walked if wk.path_m > 0.5 else None, 2), "events": _ev(r.events), **m,
             **_gaze_cols(rig, gm, ticks), **_giveway_cols(d, ticks), **_moved_col(moved_m, need)}]


FOLLOW_ROUTE_TRIES = 8  # moved starts tried (per pass) for a leader's walk before the follow is skipped (sim2-infra2)
RELAXED_CLEAR = 0.50  # m: the second pass's start / line clearance (doorway's short run-up: the vendor's 0.46 m + 4 cm)
RELAXED_WAYPOINT = 0.55  # m: and the leader's waypoints' clearance (the old 0.75: a person in a 1.1 m gap)


def _moved_col(moved_m: float, need: float = START_CLEAR) -> Dict:
    """sim2-infra2: `start_moved_m` (and `start_clear` when relaxed) on a row whose start is not home's old rule (no
    column otherwise: old rows unchanged)."""
    out = {"start_moved_m": moved_m} if moved_m > 0 or need < START_CLEAR else {}
    if need < START_CLEAR:
        out["start_clear"] = need
    return out


def _follow_start(occ, rng, home, walk2: bool):
    """(x, y, heading, moved_m, walker start, route, clearance), or the skip's why. Home first with the old rule (old
    scenes are bit-identical), then the nearest free cells with the 1.9 m line (simbench_starts, sim2-infra2), then the
    same at RELAXED_CLEAR."""
    from roplay.runtime.navigation.simbench_starts import starts

    why = "no open line from home"
    for need in (START_CLEAR, RELAXED_CLEAR):
        n = 0
        for x, y, th, moved_m in starts(occ, home, 1.6 + 0.3, need):
            sxy = (x + 1.6 * math.cos(th), y + 1.6 * math.sin(th))
            kw = {} if need >= START_CLEAR else {"need": RELAXED_WAYPOINT}
            route = _walker_route(occ, rng, sxy, avoid=(x, y) if walk2 else None, **kw)
            if route or not walk2:
                return x, y, th, moved_m, sxy, route, need
            why, n = "no walk for a leader", n + 1  # (no leg of 1.5 m+ that doesn't end at the robot)
            if n >= FOLLOW_ROUTE_TRIES:
                break
    return why


def _giveway_cols(d, ticks: Sequence[Dict]) -> Dict:
    """nav-giveway2: follow's give-way -- the gap 2 s after each give-way ended (nav_card.settle_gaps, the scorecard's),
    its least, the metres reversed on our command over floor without seen_sweep's evidence (must be 0), the ticks a
    give-way held for want of floor evidence behind (`trail` / `rear blind` / `rear look`) and for the rear watch."""
    from roplay.runtime.navigation.nav_card import settle_gaps

    sg = settle_gaps(list(ticks))
    gw = [tk for tk in ticks if tk.get("state") == "giving way"]
    rev = sum(1 for tk in gw if (tk.get("cmd") or (0.0,))[0] < 0.0)
    return {"giveway_settle": sg or None, "giveway_settle_min": min(sg) if sg else None,
            "rev_beyond_m": _r(getattr(d, "rev_beyond_m", None), 3), "giveway_rev_ticks": rev,
            "giveway_held_evidence": sum(1 for tk in gw if tk.get("held") in ("trail", "rear blind", "rear look")),
            "giveway_held_rear": sum(1 for tk in gw if tk.get("held") == "rear")}


# (back, end, start clearance) run-ups for the doorway: the old one first over every door (old scenes unchanged), then
# shorter ones (sim2-infra: a corridor's door has no 1.6 m run-up; the start / end still clear of the vendor's
# envelope, 0.46 m half width)
DOOR_RUNUPS = (((1.6, 1.3, 1.1), 1.4, START_CLEAR), ((0.9, 0.75, 0.6), 1.0, 0.50))


def t_doorway(rig, rng, log, variant: str = "default") -> List[Dict]:
    from roplay.runtime.navigation.simbench_rooms import Occ

    sc = rig.sc
    if not sc.doors:
        return [{"task": "doorway", "variant": variant, "status": "skipped", "why": "no door", "success": None}]
    occ = Occ(sc.house, skip=lambda s: s.group == WALKER_GROUP)
    order = list(rng.permutation(len(sc.doors)))
    draws: Dict[int, Tuple[float, float]] = {}
    for npass, (backs, end_d, clear) in enumerate(DOOR_RUNUPS):
        for k in order:
            if npass == 0:  # (the old draw order: angle, offset, then the sides, per door)
                draws[k] = (math.radians(float(rng.uniform(-20, 20))), float(rng.uniform(-0.12, 0.12)))
            tries = [(g_, b_) for b_ in backs for g_ in ((1, -1) if rng.random() < 0.5 else (-1, 1))]
            got = _door_try(rig, occ, sc.doors[k], draws[k], tries, end_d, clear, variant, runup=npass)
            if got is not None:
                return got
    return [{"task": "doorway", "variant": variant, "status": "skipped", "why": "no free approach", "success": None}]


def _door_try(rig, occ, dr, draw, tries, end_d: float, clear: float, variant: str, runup: int) -> Optional[List[Dict]]:
    d, w = rig.d, rig.w
    ang, off = draw
    n = (1.0, 0.0) if dr.along == "y" else (0.0, 1.0)
    for sgn, back in tries:
        th_in = math.atan2(-sgn * n[1], -sgn * n[0])  # the heading through the door, from the sgn side
        t_ = (-n[1], n[0])
        sx = dr.x + sgn * n[0] * back + t_[0] * off
        sy = dr.y + sgn * n[1] * back + t_[1] * off
        ex, ey = dr.x - sgn * n[0] * end_d, dr.y - sgn * n[1] * end_d
        a_d = min(0.7, back - 0.15)
        ax, ay = dr.x + sgn * n[0] * a_d, dr.y + sgn * n[1] * a_d
        # the start and the end clear of the vendor's envelope (0.46 m half width + a margin): a start inside it
        # is the vendor holding from the first tick, not the door
        if min(occ.at(sx, sy), occ.at(ex, ey)) < clear or occ.at(ax, ay) < 0.42:
            continue
        if not _free_line(occ, sx, sy, math.atan2(ay - sy, ax - sx), math.dist((sx, sy), (ax, ay)), 0.42):
            continue
        rig.put((sx, sy, th_in + ang))
        rig.mon.segment()
        path = [rig.to_map((sx, sy)), rig.to_map((ax, ay)), rig.to_map((dr.x, dr.y)), rig.to_map((ex, ey))]
        if variant == "tight":
            os.environ["ROPLAY_NAV_TIGHT"] = "1"
        try:
            r = d.drive_path(path, threading.Event())
        finally:
            os.environ.pop("ROPLAY_NAV_TIGHT", None)
        seg = rig.mon.segment()
        p = w.true
        past = ((p[0] - dr.x) * -sgn * n[0] + (p[1] - dr.y) * -sgn * n[1]) > 0.6
        m = _seg_metrics(seg, r.events)
        m.update(_false_hold(rig, r.status))
        sq = [e for e in r.events if e.startswith("squeezes ")]
        cw = _door_clear(rig.sc, dr)
        # (sim2-world: a door narrowed under REFUSE_W must be refused: not passing, nothing touched, is the success)
        refuse = cw is not None and cw < _refuse_w()
        ok = (not past if refuse else past) and seg.contacts == 0
        row = {"task": "doorway", "variant": variant, "door_w": round(dr.width, 3), "angle_deg": round(math.degrees(ang), 1),
               "offset_m": round(off, 3), "status": r.status, "why": r.why[:160], "passed": int(past),
               "success": int(ok), "squeezes": int(sq[-1].split()[1]) if sq else 0, "events": _ev(r.events), **m}
        if runup:
            row["runup_m"] = back
        if cw is not None:
            row.update(door_clear=round(cw, 3), expect="refuse" if refuse else "pass")
        return [row]
    return None


def _refuse_w() -> float:
    from roplay.runtime.navigation.simbench_worlds import REFUSE_W

    return REFUSE_W


def _door_clear(sc, dr) -> Optional[float]:
    """The door's clear width in a sim2-world scene (its narrowing is already in dr.width: world.doors_clear), else
    None (the old sources: their doors are all passable)."""
    return float(dr.width) if getattr(sc, "world", None) is not None else None


def t_giveway(rig, rng, log) -> List[Dict]:
    from roplay.runtime.navigation.simbench_rooms import WALKER, Occ, PersonSpec
    from roplay.runtime.navigation.simbench_world import Walker

    sc, d, w = rig.sc, rig.d, rig.w
    occ = Occ(sc.house, skip=lambda s: s.group == WALKER_GROUP)
    got = _giveway_start(occ, sc.house.home)
    if got is None:
        return [{"task": "giveway", "status": "skipped", "why": "no open line", "success": None}]
    hx, hy, th, moved_m, L, need = got
    end = (hx + L * math.cos(th), hy + L * math.sin(th))
    rig.put((hx, hy, th))
    far = (hx + (L + 0.6) * math.cos(th), hy + (L + 0.6) * math.sin(th))
    spec = PersonSpec(WALKER, far[0], far[1], walk=[(hx - 0.8 * math.cos(th), hy - 0.8 * math.sin(th))],
                      speed=float(rng.uniform(0.6, 1.0)))
    wk = Walker(spec, "polite")
    wk.start_t = w.clock() + 1.0
    rig.sim.move_person(WALKER, *far)
    rig.mon.add_walker(wk)
    rig.mon.segment()
    held = {"near": 0, "near_moving": 0}
    stop = threading.Event()

    def sample():
        ev = threading.Event()
        while not stop.is_set():
            w.wait(ev, 0.1)
            with w.lock:
                p, v = w.true, math.hypot(w.vx, w.vy)
            ahead = (wk.xy[0] - p[0]) * math.cos(p[2]) + (wk.xy[1] - p[1]) * math.sin(p[2])
            if 0 < ahead < 1.4 and math.dist(wk.xy, p[:2]) < 1.4:
                held["near"] += 1
                held["near_moving"] += v > 0.12
    ts = threading.Thread(target=sample, daemon=True)
    ts.start()
    gm = _gaze_mark(rig)
    r = d.drive_path([rig.to_map((hx, hy)), rig.to_map(end)], threading.Event())
    stop.set()
    seg = rig.mon.segment()
    wk.active = False
    rig.sim.move_person(WALKER, *_park(rig))
    m = _seg_metrics(seg, r.events)
    ok = r.status == "done" and seg.contacts_robot == 0 and seg.min_person_gap >= 0.15
    return [{"task": "giveway", "status": r.status, "why": r.why[:160], "success": int(ok), "line_m": L,
             "person_speed": round(spec.speed, 2),
             "yield_share": _r(1 - held["near_moving"] / held["near"] if held["near"] else None, 2),
             "events": _ev(r.events), **m, **_gaze_cols(rig, gm, list(d.ticks)), **_moved_col(moved_m, need)}]


GIVEWAY_LINES = (4.5, 3.5, 3.0)  # m of free line for the oncoming person, longest first
GIVEWAY_RELAXED_LINES = (3.0, 2.5)  # (the relaxed pass: shorter lines too)


def _giveway_start(occ, home):
    """(x, y, heading, moved_m, line, clearance): home with the old rule over every line length first (old scenes
    unchanged), then the nearest free cell with a line (simbench_starts, sim2-infra2), then both at RELAXED_CLEAR."""
    from roplay.runtime.navigation.simbench_starts import first_start, starts

    for need, lines in ((START_CLEAR, GIVEWAY_LINES), (RELAXED_CLEAR, GIVEWAY_RELAXED_LINES)):
        for moved in (False, True):
            for L in lines:
                got = first_start(occ, home, L + 0.3, need, moved=False) if not moved else \
                    next((s for s in starts(occ, home, L + 0.3, need) if s[3] > 0), None)
                if got is not None:
                    return (*got, L, need)
    return None


# --- the clearance sweep's scenes -----------------------------------------------------------------------------------------
SWEEP_SCENES = ("low_ahead", "tall_ahead", "beside", "step_in", "door")


def sweep_scenario(scene: str, seed: int, margin: float):
    """A 9 x 5 m room, home at (1, 2.5) facing +x, the scene's obstacle on / beside the 6 m line ahead."""
    from roplay.runtime.navigation.house_twin import House, Solid
    from roplay.runtime.navigation.simbench_rooms import (WALKER, Scenario, _wall, _wall_with_doors, person_solids)

    rng = np.random.default_rng([seed, sum(map(ord, scene)), int(margin * 1000)])
    W, H = 9.0, 5.0
    S: List = []
    _wall(S, "wall_s", -0.05, -0.05, W + 0.05, -0.05)
    _wall(S, "wall_n", -0.05, H + 0.05, W + 0.05, H + 0.05)
    _wall(S, "wall_w", -0.05, 0.0, -0.05, H)
    _wall(S, "wall_e", W + 0.05, 0.0, W + 0.05, H)
    y0 = H / 2
    info: Dict = {}
    low: List[str] = []
    if scene in ("low_ahead", "tall_ahead"):
        h = rng.uniform(0.08, 0.28) if scene == "low_ahead" else rng.uniform(0.45, 0.9)
        hx, hy = rng.uniform(0.10, 0.22, size=2)
        x = 1.0 + 0.4 + rng.uniform(1.8, 2.6) + hx
        y = y0 + rng.uniform(-0.25, 0.25)
        S.append(Solid("lowbox0" if scene == "low_ahead" else "tallbox0", x, y, hx, hy, 0.0, h,
                       kind="clutter_low" if scene == "low_ahead" else "clutter", rgba=(0.62, 0.48, 0.30, 1.0)))
        low = ["lowbox0"] if scene == "low_ahead" else []
        info = {"h": round(h, 3), "box_x": round(x, 2)}
    elif scene == "beside":
        gap = margin + rng.uniform(0.0, 0.04)
        hx, hy = 0.15, 0.15
        side = 1 if rng.random() < 0.5 else -1
        y = y0 + side * (0.33 + gap + hy)
        S.append(Solid("tallbox0", 4.0, y, hx, hy, 0.0, 0.5, kind="clutter", rgba=(0.45, 0.40, 0.35, 1.0)))
        info = {"gap": round(gap, 3)}
    elif scene == "door":
        width = 0.66 + 2 * (margin + 0.02)
        _wall_with_doors(S, "wall_mid", 4.0, -0.05, 4.0, H + 0.05, [(y0 + 0.05 + rng.uniform(-0.05, 0.05), width)])
        info = {"door_w": round(width, 3)}
    S.extend(person_solids(WALKER, W + 1.0, H + 1.0))
    house = House([(0.0, W, 0.0, H)], S, [], (1.0, y0, 0.0), {})
    sc = Scenario("sweep", seed, house, {}, [], [], low, [], [(0.0, W, 0.0, H)])
    return sc, info


def t_sweep(rig, rng, log, scene: str, info: Dict) -> List[Dict]:
    from roplay.runtime.navigation.simbench_rooms import WALKER, PersonSpec
    from roplay.runtime.navigation.simbench_world import Walker

    d, w = rig.d, rig.w
    hx, hy, _ = rig.sc.house.home
    end = (hx + 6.0, hy)
    step = {}
    if scene == "step_in":
        dist = float(rng.uniform(0.6, 1.2))
        side = 1 if rng.random() < 0.5 else -1
        t_in = float(rng.uniform(3.0, 6.0))
        spec = PersonSpec(WALKER, *_park(rig), walk=[], speed=0.0)
        wk = Walker(spec, "route")
        step = {"dist": round(dist, 2), "t_in": round(t_in, 1)}

        def stepper():
            ev = threading.Event()
            t0 = w.clock()
            while w.clock() - t0 < t_in:
                w.wait(ev, 0.05)
            with w.lock:
                p = w.true
            x = p[0] + 0.40 + dist + 0.12
            wk.xy = (x, p[1] + 0.09 * side * 0)
            rig.sim.move_person(WALKER, x, p[1] - 0.0)
            rig.mon.add_walker(wk)
        threading.Thread(target=stepper, daemon=True).start()
    rig.mon.segment()
    r = d.drive_path([rig.to_map((hx, hy)), rig.to_map(end)], threading.Event())
    seg = rig.mon.segment()
    m = _seg_metrics(seg, r.events)
    passed = rig.w.true[0] > (4.0 + 0.6 if scene in ("door", "beside") else 0) if scene in ("door", "beside") else None
    return [{"task": "sweep", "scene": scene, "status": r.status, "why": r.why[:120], **info, **step,
             "passed": None if passed is None else int(passed), "success": int(seg.contacts == 0), "events": _ev(r.events),
             **m}]


MARGIN_KNOBS = ("watch.SIDE_MARGIN", "watch.STOP_MARGIN", "real_nav.STOP_MARGIN", "smooth.HOLD_GAP",
                "smooth.SQUEEZE_SIDE", "smooth.TIGHT_HOLD_GAP", "smooth.TIGHT_BASE", "smooth.PLAIN_HOLD_GAP")


def apply_margin(m: Optional[float], smart_floor: bool = False) -> Dict:
    """Our clearance margins set to m (the sweep; module globals in this worker process). None: leave the defaults.
    `smart_floor` (nav-goto3's padding grid, the smart mode on): the hold gap stays at least the vendor's own hold + 5 cm
    (below it we would push into the smart mode's hold: its dither) -- our margin m is then the side / stop margins and
    the plain mode's hold (squeezes, ROPLAY_NAV_PLAIN)."""
    from roplay.runtime.navigation import real_nav, smooth, watch

    mods = {"watch": watch, "smooth": smooth, "real_nav": real_nav}
    before = {k: getattr(mods[k.split(".")[0]], k.split(".")[1]) for k in MARGIN_KNOBS}
    if m is not None:
        watch.SIDE_MARGIN = watch.STOP_MARGIN = real_nav.STOP_MARGIN = m
        smooth.HOLD_GAP = max(m, smooth.HOLD_GAP) if smart_floor else m
        smooth.PLAIN_HOLD_GAP = m
        smooth.SQUEEZE_SIDE = m
        smooth.TIGHT_HOLD_GAP = m
        smooth.TIGHT_BASE = max(0.0, m - smooth.SENSE_ERR)
    return before


def restore(before: Dict) -> None:
    from roplay.runtime.navigation import real_nav, smooth, watch

    mods = {"watch": watch, "smooth": smooth, "real_nav": real_nav}
    for k, v in before.items():
        setattr(mods[k.split(".")[0]], k.split(".")[1], v)


# --- jobs ----------------------------------------------------------------------------------------------------------------------
def run_job(job: Dict, verbose: bool = False) -> List[Dict]:
    from roplay.runtime.navigation.simbench_rooms import scenario
    from roplay.runtime.navigation.simbench_world import Knobs, Rig

    t_wall = time.perf_counter()
    task, src, seed = job["task"], job["source"], int(job["seed"])
    kn = Knobs(**job.get("knobs", {}))
    lines: List[str] = []

    def log(s):
        lines.append(s)
        if verbose:
            print(s, flush=True)
    # nav-goto3: the vendor's padding (vendor_pad: our modules' numbers for its inflation), the plain mode, normal_navi's
    # top speed and any per-job flags (the job's "env": ROPLAY_NAV_GOTO3 / SEEK ...), all undone after the job
    from roplay.runtime.navigation import vendor_pad

    env_before = {k: os.environ.get(k) for k in list(job.get("env", {})) + [vendor_pad.PLAIN_ENV, "ROPLAY_NAV_NAVI_VX"]}
    os.environ.update({k: str(v) for k, v in job.get("env", {}).items()})
    if kn.plain:
        os.environ[vendor_pad.PLAIN_ENV] = "1"
    if kn.navi_vx and "ROPLAY_NAV_NAVI_VX" not in job.get("env", {}):  # (a job's env may keep our watch at 0.7: A/B)
        os.environ["ROPLAY_NAV_NAVI_VX"] = str(kn.navi_vx)
    pad_before = vendor_pad.apply(kn.vendor_infl) if abs(kn.vendor_infl - vendor_pad.TODAY) > 1e-9 else None
    before = apply_margin(job.get("margin"), smart_floor=not kn.plain and job.get("task") != "sweep")
    rig = None
    import signal

    def _late(signum, frame):
        raise TimeoutError(f"job over its {JOB_WALL_S:.0f} s wall limit")
    old_alarm = signal.signal(signal.SIGALRM, _late) if threading.current_thread() is threading.main_thread() else None
    if old_alarm is not None:
        signal.alarm(int(JOB_WALL_S))
    base = {"task": task, "source": src, "seed": seed, "variant": job.get("variant", "default"),
            "knobs": {k: getattr(kn, k) for k in ("brake", "latency", "noise", "vendor_check", "cancel_brake", "gaze",
                                                  "vendor_infl", "plain", "navi_vx", "lockstep", "sensors",
                                                  "lidar_scale", "people", "person_eyes", "posture")
                      if hasattr(kn, k)},
            **{k: job[k] for k in ("repeat", "set", "jid") if job.get(k) is not None}}
    if job.get("env"):
        base["env"] = dict(job["env"])
    if job.get("pad") is not None:
        base["pad"] = job["pad"]
    if job.get("margin_label") is not None or job.get("margin") is not None:
        base["margin"] = job.get("margin_label") or job["margin"]
    try:
        info: Dict = {}
        if task == "gen_error":
            raise RuntimeError(job.get("why"))
        if task == "sweep":
            sc, info = sweep_scenario(job["scene"], seed, 0.05 if job["margin"] is None else job["margin"])
        else:
            sc = _scenario_for(job, scenario)
        base["scenario"] = sc.name
        rig = Rig(sc, kn, seed=_rig_seed(job, sc, base), log=log)  # (sets base["world"]: sim2-world's to_dict())
        rng = _rng(seed, task + job.get("variant", ""))
        if task == "goto":
            rows = t_goto(rig, rng, log)
        elif task == "explore_go":
            rows = t_explore_go(rig, rng, log)
        elif task == "follow":
            rows = t_follow(rig, rng, log)
        elif task == "doorway":
            rows = t_doorway(rig, rng, log, job.get("variant", "default"))
        elif task == "giveway":
            rows = t_giveway(rig, rng, log)
        elif task == "sweep":
            rows = t_sweep(rig, rng, log, job["scene"], info)
        else:  # (the ping pong tasks; a task no runner has yet -- a set made for a later branch -- is skipped)
            rows = _extra_task(task, rig, rng, log)
        rows = _with_eyes(rig, rows)
        if verbose:
            for ln in rig.drv_log[-60:]:
                print("   drv", ln)
        base["clock"] = rig.clock_stats()
    except Exception as e:  # noqa: BLE001
        rows = [{"task": task, "status": "error", "why": f"{type(e).__name__}: {e}"[:300], "success": None,
                 "trace": traceback.format_exc()[-1500:]}]
    finally:
        if old_alarm is not None:
            signal.alarm(0)
        if rig is not None:
            rig.close()
        restore(before)
        if pad_before is not None:
            vendor_pad.restore(pad_before)
        for k, v in env_before.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    wall = round(time.perf_counter() - t_wall, 1)
    return [{**base, **r, "wall_s": wall} for r in rows]


def _pp():
    from roplay.runtime.navigation import simbench_tasks_pp

    return simbench_tasks_pp


def _scenario(scenario, src: str, seed: int):
    """sim2-realism: the ping pong room's sources (simbench_tasks_pp.SOURCES) beside the generator's."""
    if src in _pp().SOURCES:
        return _pp().SOURCES[src](seed)
    return scenario(src, seed, DATA_DIR, CACHE_DIR)


def _extra_task(task: str, rig, rng, log) -> List[Dict]:
    """sim2-realism: the ping pong tasks (simbench_tasks_pp.TASKS)."""
    if task not in _pp().TASKS:
        return [{"task": task, "status": "skipped", "why": f"no task {task!r} in this runner", "success": None}]
    return _pp().TASKS[task](rig, rng, log)


def _with_eyes(rig, rows: List[Dict]) -> List[Dict]:
    """sim2-realism: the robot-eyes feed's own numbers (Knobs.person_eyes "robot") and the walker's build (a bucket)
    on each row."""
    st = getattr(rig.feed, "stats", None)
    if st is not None:
        rows = [dict(r, eyes={k: v for k, v in st.items() if k != "false_xy"}) for r in rows]
    ppl = getattr(rig, "people", None)
    if ppl is not None and "walker" in ppl.state:
        b = ppl.body("walker")
        desc = f"h{b.height:.2f}" + ("+coat" if b.coat else "") + ("+bag" if b.bag else "")
        rows = [dict(r, walker_body=desc) for r in rows]
    return rows


def _job_star(a):
    return run_job(*a)


def _rig_seed(job: Dict, sc, base: Dict) -> int:
    """sim2-infra: the room's world knobs onto the row; the rig's seed (a repeat: the same room and task draws, the
    sensors' / walkers' noise from another seed)."""
    from roplay.runtime.navigation.simbench_jobs import REPEAT_SEED, world_of

    wd = world_of(sc, job)
    if wd:
        base["world"] = wd
    return int(job["seed"]) + REPEAT_SEED * int(job.get("repeat", 0))


def _scenario_for(job: Dict, scenario):
    """sim2-infra: the job's room; a job's `world` ({knob: value}: the failure search) sets those of sim2-world's
    knobs on a world source's scene (simbench_jobs.scenario_with_knobs)."""
    from roplay.runtime.navigation.simbench_rooms import WORLD_SOURCES

    if job.get("world") and job["source"] in WORLD_SOURCES:
        from roplay.runtime.navigation.simbench_jobs import scenario_with_knobs

        return scenario_with_knobs(job["source"], int(job["seed"]), job["world"], DATA_DIR)
    return _scenario(scenario, job["source"], int(job["seed"]))


def _gen(src_seed):
    from roplay.runtime.navigation.simbench_rooms import scenario

    src, s = src_seed
    try:
        sc = scenario(src, s, DATA_DIR, CACHE_DIR)
        return src, s, len(sc.doors), len(sc.rooms_of), None
    except Exception as e:  # noqa: BLE001
        return src, s, 0, 0, f"{type(e).__name__}: {e}"


def jobs_for(mode: str, n_proc: int, n_thor: int, seed0: int = 0, workers: int = 3,
             kinds: Sequence[Tuple[str, int]] = ()) -> List[Dict]:
    """The scorecard's jobs. The rooms are generated first (cached): doorway runs where a room has a door, explore_go
    where there is more than one room. `kinds`: (world source, n) more (sim2-world: office / cafe / corridor / lobby /
    warehouse / proc2 / procthor2, seeds seed0..)."""
    srcs = [("proc", seed0 + k) for k in range(n_proc)] + [("procthor", seed0 + k) for k in range(n_thor)]
    srcs += [(src, seed0 + k) for src, n in kinds for k in range(n)]
    # robot 1's real room (map 4, simbench_room1): the fixed case beside the generated ones (its seeds draw the
    # conveyor / shelf placement and the clutter: the map shows neither)
    srcs += [("room1real", seed0 + k) for k in range(3 if mode == "full" else 1)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        info = list(ex.map(_gen, srcs))
    ok = [(src, s, nd, nr) for src, s, nd, nr, err in info if err is None]
    jobs: List[Dict] = [{"task": "gen_error", "source": src, "seed": s, "why": err} for src, s, _, _, err in info if err]
    for src, s, _, _ in ok:
        jobs.append({"task": "goto", "source": src, "seed": s})
    sel = ok if mode == "full" else ok[:2]
    for src, s, _, _ in sel:
        jobs.append({"task": "follow", "source": src, "seed": s})
        jobs.append({"task": "giveway", "source": src, "seed": s})
    doors = [(src, s) for src, s, nd, _ in ok if nd]
    for src, s in (doors if mode == "full" else doors[:2]):
        for v in ("default", "tight"):
            jobs.append({"task": "doorway", "source": src, "seed": s, "variant": v})
    if mode == "full":
        for src, s, _, nr in ok:
            if nr > 1:
                jobs.append({"task": "explore_go", "source": src, "seed": s})
    jobs += _pp().jobs(n_proc if mode == "full" else 1, seed0)  # (sim2-realism: follow_to_table in the ping pong room)
    return jobs


# nav-goto3: the vendor's padding, modelled (vendor_pad). a = today; b = our velocity loops in the plain mode (no smart
# check: our layer only); c = robot_node.yaml's base_link sphere inflation lowered 0.16 -> PAD_C_INFL (every vendor
# check: the smart envelope, the hold, normal_navi's goal / path margins and doors); bc = both
PAD_C_INFL = 0.04
PADS = {"a": {}, "b": {"plain": True}, "c": {"vendor_infl": PAD_C_INFL}, "bc": {"plain": True, "vendor_infl": PAD_C_INFL}}


def grid_jobs(base: List[Dict], pads: Sequence[str], margins: Sequence) -> List[Dict]:
    """The scorecard's jobs once per (padding variant, our margin)."""
    out = []
    for pad in pads:
        for m in margins:
            for j in base:
                if j["task"] == "doorway" and j.get("variant") == "tight" and pad != "a":
                    continue  # (the squeeze is the smart mode's: off in plain; in c the door question is the padding's)
                jj = dict(j, pad=pad, margin=None if m == "default" else float(m), margin_label=str(m))
                jj["knobs"] = {**j.get("knobs", {}), **PADS[pad]}
                out.append(jj)
    return out


def sweep_jobs(margins: Sequence, noises: Sequence[float], latencies: Sequence[float], seeds: int,
               scenes: Sequence[str] = SWEEP_SCENES) -> List[Dict]:
    out = []
    for m in margins:
        for nz in noises:
            for lat in latencies:
                for sc in scenes:
                    for s in range(seeds):
                        out.append({"task": "sweep", "source": "sweep", "seed": s, "scene": sc,
                                    "margin": None if m == "default" else float(m), "margin_label": str(m),
                                    "knobs": {"noise": nz, "latency": lat, "vendor_check": False, "smart_side": 0.0}})
    return out


# --- summaries ------------------------------------------------------------------------------------------------------------------
def summarise(rows: List[Dict]) -> Dict[str, Dict]:
    out: Dict[str, Dict] = {}
    keyf = (lambda r: r["task"] + ("/" + r["variant"] if r.get("variant", "default") != "default" else "")
            + (f" @{r['pad']}/{r.get('margin')}" if r.get("pad") is not None else ""))
    for key in sorted({keyf(r) for r in rows}):
        rs = [r for r in rows if keyf(r) == key]
        ran = [r for r in rs if r.get("success") is not None]
        s: Dict = {"n": len(rs), "ran": len(ran), "errors": sum(r.get("status") == "error" for r in rs),
                   "skipped": sum(r.get("status") == "skipped" for r in rs)}
        if ran:
            s["success"] = round(float(np.mean([r["success"] for r in ran])), 3)
        for k, agg in (("spl", "mean"), ("path_ratio", "median"), ("min_clear", "min"), ("min_clear_obst", "min"),
                       ("min_person_gap", "min"), ("contacts", "sum"), ("body_contacts", "sum"), ("contacts_robot", "sum"),
                       ("contacts_walker", "sum"), ("box_runovers", "sum"), ("stalls", "mean"),
                       ("replans", "mean"), ("wiggles_per_m", "mean"), ("wheel_revs_per_m", "mean"), ("t", "mean"),
                       ("lang_ok", "mean"), ("baseline_ok", "mean"), ("passed", "mean"), ("direct_deg", "mean"),
                       ("following", "mean"), ("following_open", "mean"), ("giving_way", "mean"),
                       ("cmd_desire_open", "mean"), ("end_gap", "mean"), ("yield_share", "mean"), ("seen", "mean"),
                       ("pick_ready", "mean"), ("found_station", "mean"), ("head_down", "mean"),
                       ("floor_looks", "mean"), ("gaze_start_max_s", "max"), ("gaze_start_total_s", "mean"),
                       ("sweep_wait_ticks", "mean"), ("stale_ticks", "mean"), ("false_hold", "sum"),
                       ("vendor_spin_s", "mean"), ("giveway_settle_min", "min"),
                       ("rev_beyond_m", "sum"), ("giveway_rev_ticks", "sum"), ("giveway_held_evidence", "sum"),
                       ("giveway_held_rear", "sum"), ("pos_err_m", "median"), ("yaw_err_deg", "median"),
                       ("top_clear_min", "min"), ("walker_arrived", "mean")):
            v = [r[k] for r in ran if r.get(k) is not None]
            if not v:
                continue
            f = {"mean": np.mean, "median": np.median, "min": np.min, "sum": np.sum, "max": np.max}[agg]
            s[k] = round(float(f(v)), 3)
        sg = [g for r in ran for g in (r.get("giveway_settle") or [])]  # (nav-giveway2: every settle, not per run)
        if sg:
            s["giveway_settle_mean"], s["giveway_settles"] = round(float(np.mean(sg)), 3), len(sg)
        st: Dict[str, int] = {}
        for r in rs:
            st[r.get("status", "?")] = st.get(r.get("status", "?"), 0) + 1
        s["statuses"] = st
        out[key] = s
    return out


def sweep_table(rows: List[Dict]) -> List[Dict]:
    out = []
    keys = sorted({(r["margin"], r["knobs"]["noise"], r["knobs"]["latency"]) for r in rows if r.get("margin") is not None},
                  key=lambda k: (-1.0 if k[0] == "default" else -float(k[0]), k[1], k[2]))
    for m, nz, lat in keys:
        rs = [r for r in rows if r.get("margin") == m and r["knobs"]["noise"] == nz and r["knobs"]["latency"] == lat
              and r.get("status") != "error"]
        if not rs:
            continue
        row = {"margin": m, "noise": nz, "latency": lat, "n": len(rs),
               "collision_rate": round(float(np.mean([r["contacts"] > 0 for r in rs])), 3),
               "runover_rate_low": None, "min_clear_p05": None, "pass_rate": None}
        low = [r for r in rs if r.get("scene") == "low_ahead"]
        if low:
            row["runover_rate_low"] = round(float(np.mean([r["box_runovers"] > 0 for r in low])), 3)
        cl = [r["min_clear"] for r in rs if r.get("min_clear") is not None]
        if cl:
            row["min_clear_p05"] = round(float(np.quantile(cl, 0.05)), 3)
            row["min_clear_med"] = round(float(np.median(cl)), 3)
        ps = [r["passed"] for r in rs if r.get("passed") is not None]
        if ps:
            row["pass_rate"] = round(float(np.mean(ps)), 3)
        for scn in SWEEP_SCENES:
            sr = [r for r in rs if r.get("scene") == scn]
            if sr:
                row[f"coll_{scn}"] = round(float(np.mean([r["contacts"] > 0 for r in sr])), 3)
                c2 = [r["min_clear"] for r in sr if r.get("min_clear") is not None]
                if c2:
                    row[f"clear_{scn}"] = round(float(np.min(c2)), 3)
        out.append(row)
    return out


def print_scorecard(summ: Dict[str, Dict]) -> None:
    cols = ("ran", "success", "spl", "path_ratio", "min_clear", "min_clear_obst", "contacts", "contacts_robot",
            "contacts_walker", "box_runovers", "false_hold", "vendor_spin_s", "stalls",
            "replans", "wiggles_per_m", "wheel_revs_per_m", "t")
    print("| task | " + " | ".join(cols) + " | statuses |")
    print("|" + "---|" * (len(cols) + 2))
    for k, s in summ.items():
        print(f"| {k} | " + " | ".join(str(s.get(c, "")) for c in cols) + f" | {s.get('statuses')} |")


# --- language -> place (no sim) ------------------------------------------------------------------------------------------------
HELD_OUT = [  # phrases with words outside the resolver's vocabulary or harder shapes: scored separately
    ("go over to where the belt runs", "conveyor belt"), ("take me to the conveyer belt thing", "conveyor belt"),
    ("drive to the packaging conveyor", "conveyor belt"), ("go to the roller line", "conveyor belt"),
    ("go stand by the storage", "shelf"), ("go to the metal rack over there", "shelf"),
    ("go to the shelving", "shelf"), ("go to the shelfs", "shelf"),
    ("go to the dinner table", "table"), ("head to the work desk", "table"), ("go to the tables", "table"),
    ("go to the fridge", None), ("go to the window", None), ("go to the sofa", None),
]


def lang_eval() -> Dict:
    """Score place_words.resolve vs PlaceMap.resolve (the lane's) on paraphrases: one map with the three stations
    (+ a second table for the qualifier cases), the robot at a known spot."""
    from roplay.runtime.navigation import place_words
    from roplay.runtime.navigation.places import PlaceMap

    pm = PlaceMap("lang", None)
    pm.teach("conveyor belt", (1.5, 2.6, 1.57), kind="station")
    pm.teach("shelf", (3.9, -1.5, 0.0), kind="station")
    pm.teach("table", (1.3, -0.6, 0.0), kind="station")
    lms = [{"label": "conveyor belt", "x": 1.5, "y": 3.2, "status": "accepted", "stand": (1.5, 2.6, 1.57)},
           {"label": "shelf", "x": 4.7, "y": -1.5, "status": "accepted", "stand": (3.9, -1.5, 0.0)},
           {"label": "table", "x": 2.2, "y": -0.6, "status": "accepted", "stand": (1.3, -0.6, 0.0)},
           {"label": "bin", "x": -1.0, "y": 2.0, "status": "suggested", "stand": (-0.4, 2.0, 3.14)}]
    held_in = [(p, lab) for lab, ps in SAY.items() for p in ps]
    extra = [("go to the bin", "bin"), ("take me to the trash can", "bin"), ("go to the fridge", None)]

    def score(cases, pmap, robot=(0.0, 0.0)):
        n_new = n_base = 0
        fails = []
        for text, want in cases:
            r = place_words.resolve(text, pmap, lms, robot)
            got = r.label if r.place is not None else None
            b = pmap.resolve(place_words.strip_request(text))
            got_b = place_words._label_of_place(b) if b is not None else None
            n_new += got == want
            n_base += got_b == want
            if got != want:
                fails.append({"said": text, "want": want, "got": got, "how": r.how})
        return {"n": len(cases), "resolver": round(n_new / len(cases), 3), "baseline": round(n_base / len(cases), 3),
                "fails": fails}
    out = {"held_in": score(held_in + extra, pm), "held_out": score(HELD_OUT, pm)}
    # two tables: the qualifier cases
    pm2 = PlaceMap("lang2", None)
    for p in pm.places.values():
        pm2.teach(p.name, p.pose, kind=p.kind)
    pm2.teach("table 2", (4.6, 0.4, 0.0), kind="station")
    amb = [("go to the table near the shelf", "table 2"), ("go to the table by the conveyor", "table"),
           ("go to the nearest table", "table"), ("go to the far table", "table 2"), ("go to the table", "ASK")]
    n = 0
    fails = []
    for text, want in amb:
        r = place_words.resolve(text, pm2, lms, (0.0, 0.0))
        got = "ASK" if r.how == "ask" else (r.place.name if r.place is not None else None)
        n += got == want
        if got != want:
            fails.append({"said": text, "want": want, "got": got})
    out["two_tables"] = {"n": len(amb), "resolver": round(n / len(amb), 3), "fails": fails}
    return out


# --- sim2-infra (12-22): the lock-step clock, repeats, job files, scorecard v2, throughput --------------------------------
def _knob_value(v: str):
    """A --knob value: true / false, a number, else the string (sim2-realism's person_eyes=robot, sensors=old)."""
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    try:
        return float(v)
    except ValueError:
        return v


def _sim2_args(ap) -> None:
    ap.add_argument("--clock", choices=("lockstep", "wall"), default="lockstep",
                    help="lockstep (default): deterministic by seed, as fast as the CPU; wall: the old SPEEDUP x wall clock")
    ap.add_argument("--repeats", type=int, default=1, help="each job k times (the sensors' noise from another seed): "
                                                         "the scorecard's noise (95 %% CI)")
    ap.add_argument("--jobs", default="", help="a JSON file with a list of jobs (simbench_jobs: sets, the failure bank)")
    ap.add_argument("--card", default="", help="also write scorecard v2 (simcard: per bucket, bars) to this file")


def _sim2_jobs(jobs: List[Dict], a) -> Tuple[List[Dict], Dict]:
    """The clock on every job, the repeats, and the pool's settings (lock-step: one job per worker process -- a fresh
    process, no state or leftover threads from the job before; the workers' hash seed fixed)."""
    from roplay.runtime.navigation.simbench_jobs import set_clock, with_repeats

    os.environ.setdefault("PYTHONHASHSEED", "0")
    jobs = with_repeats(set_clock(jobs, a.clock == "lockstep"), a.repeats)
    return jobs, ({"max_tasks_per_child": 1} if a.clock == "lockstep" else {})


def _sim2_card(out: Dict, rows: List[Dict], path: str) -> None:
    from roplay.runtime.navigation import simcard

    out["card"] = simcard.build(rows)
    print(simcard.markdown(out["card"], top=True))
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(out["card"], indent=1, default=str))


def _sim2_throughput(out: Dict, rows: List[Dict], n_jobs: int, workers: int, wall: float) -> None:
    per_job = {(r.get("task"), r.get("source"), r.get("seed"), r.get("variant"), r.get("repeat")): r.get("clock") or {}
               for r in rows}
    out["throughput"] = {"jobs": n_jobs, "workers": workers, "wall_s": wall,
                         "jobs_per_hour": round(n_jobs * 3600.0 / max(wall, 1e-6), 1),
                         "sim_s": round(sum(float(c.get("sim_s") or 0.0) for c in per_job.values()), 1),
                         "stalls": sum(int(c.get("stalls") or 0) for c in per_job.values())}
    print(f"wall {wall} s  ({out['throughput']['jobs_per_hour']} jobs/h, {out['throughput']['stalls']} clock stalls)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--quick", action="store_true")
    g.add_argument("--full", action="store_true")
    g.add_argument("--sweep", action="store_true")
    g.add_argument("--lang", action="store_true")
    g.add_argument("--grid", action="store_true", help="nav-goto3: the scorecard per padding variant x our margin")
    g.add_argument("--one", nargs=3, metavar=("TASK", "SOURCE", "SEED"))
    ap.add_argument("--variant", default="default")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--proc", type=int, default=None, help="procedural rooms (seeds seed0..)")
    ap.add_argument("--procthor", type=int, default=None, help="ProcTHOR houses (seeds seed0..)")
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--margins", default="default,0.15,0.10,0.08,0.06,0.05")
    ap.add_argument("--noises", default="1,2")
    ap.add_argument("--latencies", default="0.15,0.30")
    ap.add_argument("--sweep-seeds", type=int, default=6)
    ap.add_argument("--scenes", default=",".join(SWEEP_SCENES))
    ap.add_argument("--speedup", type=float, default=None)
    ap.add_argument("--knob", action="append", default=[], help="a Knobs field=value for every job (cancel_brake=1.0)")
    ap.add_argument("--tasks", default="", help="only these tasks (comma list)")
    ap.add_argument("--no-real", action="store_true", help="leave robot 1's real room (room1real) out")
    ap.add_argument("--pads", default="a,b,c", help="--grid: padding variants (a today, b plain, c inflation lowered, bc)")
    ap.add_argument("--env", action="append", default=[], help="K=V set for every job (ROPLAY_NAV_GOTO3=1)")
    ap.add_argument("--kinds", default="", help="sim2-world sources and counts: office:4,lobby:4,proc2:6")
    ap.add_argument("--out", default="")
    ap.add_argument("-v", "--verbose", action="store_true")
    _sim2_args(ap)
    a = ap.parse_args(argv)
    if a.lang:
        res = lang_eval()
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "fails"} for k, v in res.items()}, indent=1))
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(res, indent=1))
        return 0
    if a.one:
        job = {"task": a.one[0], "source": a.one[1], "seed": int(a.one[2]), "variant": a.variant}
        if a.clock == "lockstep":
            job["knobs"] = {"lockstep": True}
        if a.speedup:
            job.setdefault("knobs", {})["speedup"] = a.speedup
        for kv in a.knob:
            k, v = kv.split("=")
            job.setdefault("knobs", {})[k] = _knob_value(v)
        if a.env:
            job["env"] = dict(kv.split("=", 1) for kv in a.env)
        if a.margins != "default,0.15,0.10,0.08,0.06,0.05" and "," not in a.margins:
            job["margin"] = None if a.margins == "default" else float(a.margins)
        rows = run_job(job, verbose=True)
        for r in rows:
            print(json.dumps(r, default=str))
        return 0
    if a.jobs:
        jobs = json.loads(Path(a.jobs).read_text())
    elif a.sweep:
        jobs = sweep_jobs(a.margins.split(","), [float(x) for x in a.noises.split(",")],
                          [float(x) for x in a.latencies.split(",")], a.sweep_seeds, a.scenes.split(","))
    else:
        mode = "full" if (a.full or a.grid) else "quick"
        n_proc = a.proc if a.proc is not None else (12 if mode == "full" else 2)
        n_thor = a.procthor if a.procthor is not None else (12 if mode == "full" else 1)
        kinds = [(kv.split(":")[0], int(kv.split(":")[1])) for kv in a.kinds.split(",") if kv]
        jobs = jobs_for(mode, n_proc, n_thor, a.seed0, a.workers, kinds)
        if a.tasks:
            jobs = [j for j in jobs if j["task"] in a.tasks.split(",")]
        if a.no_real:
            jobs = [j for j in jobs if j["source"] != "room1real"]
        if a.grid:
            jobs = grid_jobs(jobs, a.pads.split(","), a.margins.split(","))
    if a.env:
        for j in jobs:
            j["env"] = {**j.get("env", {}), **dict(kv.split("=", 1) for kv in a.env)}
    if a.speedup:
        for j in jobs:
            j.setdefault("knobs", {})["speedup"] = a.speedup
    for kv in a.knob:
        k, v = kv.split("=")
        for j in jobs:
            j.setdefault("knobs", {})[k] = _knob_value(v)
    if a.tasks:
        jobs = [j for j in jobs if j["task"] in a.tasks.split(",")]
    jobs, pool_kw = _sim2_jobs(jobs, a)
    t0 = time.perf_counter()
    rows: List[Dict] = []
    print(f"{len(jobs)} jobs on {a.workers} workers ({a.clock} clock)", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, **pool_kw) as ex:
        futs = {ex.submit(run_job, j): j for j in jobs}
        for f in as_completed(futs):
            got = f.result()
            rows += got
            for r in got:
                print(json.dumps({k: r.get(k) for k in ("task", "variant", "pad", "scenario", "seed", "station", "scene", "margin",
                                                        "status", "success", "min_clear", "contacts", "contacts_robot", "box_runovers", "t",
                                                        "wall_s")}, default=str), flush=True)
    wall = round(time.perf_counter() - t0, 1)
    out: Dict = {"mode": "sweep" if a.sweep else ("full" if a.full else "quick"), "wall_s": wall, "rows": rows}
    if a.sweep:
        out["sweep"] = sweep_table(rows)
        for r in out["sweep"]:
            print(json.dumps(r))
    else:
        out["summary"] = summarise(rows)
        print_scorecard(out["summary"])
        _sim2_card(out, rows, a.card)
    _sim2_throughput(out, rows, len(jobs), a.workers, wall)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
