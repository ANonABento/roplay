"""The navigation scorecard (nav-overnight 12-18; scripts/nav_scorecard.py is its command, docs/research/nav_scorecard.md
the write-up): one card that scores the whole nav stack on

(a) **every recorded robot follow run** (data/robot/nav_1217: nav/*_follow + the watch recording made alongside it)
    through follow_shadow -- today's whole `_follow_smart` on the recorded sensors at the logged poses -- plus the
    as-run numbers of the logged ticks themselves (what the robot really did, with that day's code);
(b) **the twins**: smooth_twin (every scene; the doorway / box-pass / overhang scenes with ROPLAY_NAV_TIGHT=1),
    room1_twin T1-T3 (default + tight margins), replan_twin (follow by the controller and the planner).

The user's principle (12-17): benchmark first, verified in the twin and on recorded real data before any robot run;
the merge gate: no metric worse beyond noise vs the baseline card (`compare`).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.runtime.navigation.base_limits import PED_RESUME, PED_STOP

DAY = "nav_1217"
OBST_HOLDS = ("watch", "hold gap", "stall")  # holds for something in the way (forward)
OBST_THROTTLES = ("room", "taper")  # slowed for something in the way
JUMP_M = 0.35  # m past a brisk walk's reach since the last sighting: the track took someone / something else
NOT_PERSON_M = 0.35  # m nearer than the person's front for an obstacle hold to be something else (the person's legs
#                      stand ~0.2 m before their middle; the watch's quantile reads a body a few cm short)
TRACK_OFF_M = 0.8  # m between the shadow's track and the logged one (both seeing) that counts as "elsewhere"
SETTLE_S = 1.0  # s after a give-way ends at which its gap is read


@dataclass(frozen=True)
class Run:
    name: str  # the watch recording's label
    nav: str  # nav/<stamp>_follow
    rec: str  # ping_pong/<stamp>_watchrec_<name>
    scene: str  # what was round the robot (from the day's notes)
    clear: bool  # nothing in the follow area but the person (and the robot's own cable): phantom / turn holds judged
    day: str = DAY  # data/robot/<day>


RUNS: Tuple[Run, ...] = (
    Run("follow1217", "20261218_093919_follow", "20261218_093915_watchrec_follow1217", "enrol failed (no ticks)", False),
    Run("follow1217b", "20261218_094357_follow", "20261218_094353_watchrec_follow1217b", "fixed head, the room", False),
    Run("follow1217c", "20261218_104758_follow", "20261218_104755_watchrec_follow1217c", "a box 0.4 m ahead", False),
    Run("follow1217gaze", "20261218_111542_follow", "20261218_111539_watchrec_follow1217gaze", "gaze run, crossing back",
        False),
    Run("follow1217d", "20261218_114611_follow", "20261218_114608_watchrec_follow1217d", "boxed in: wall + box", False),
    Run("giveway_r1", "20261218_122323_follow", "20261218_122322_watchrec_giveway_r1", "give way; strap on the left",
        False),
    Run("giveway_r1b", "20261218_122914_follow", "20261218_122912_watchrec_giveway_r1b", "give way", False),
    Run("selfmask_r1c", "20261218_125611_follow", "20261218_125608_watchrec_selfmask_r1c", "a box in the playing field",
        False),
    Run("clear_r1b", "20261218_130102_follow", "20261218_130057_watchrec_clear_r1b", "clear; walked round behind", True),
    Run("behind_r1b", "20261218_140957_follow", "20261218_140952_watchrec_behind_r1b", "completely empty (run 140957)",
        True),
)


def discover(root: str, day: str) -> Tuple[Run, ...]:
    """Another day's follow runs (a robot morning): each nav/<stamp>_follow paired with the watch recording that started
    last before it (within 90 s, any folder under robot/<day>); named by the recording's label; clear when the label
    says clear / empty."""
    import calendar
    import glob
    import re
    import time as _t

    def stamp(path):
        m = re.search(r"(\d{8}_\d{6})", os.path.basename(path))
        return calendar.timegm(_t.strptime(m.group(1), "%Y%m%d_%H%M%S")) if m else None

    base = os.path.join(root, "robot", day)
    recs = [(stamp(d), d) for d in glob.glob(os.path.join(base, "*", "*_watchrec_*")) if stamp(d) is not None]
    out = []
    for nav in sorted(glob.glob(os.path.join(base, "nav", "*_follow"))):
        t = stamp(nav)
        cand = [(t - ts, d) for ts, d in recs if 0 <= t - ts <= 90]
        if not cand:
            continue
        rec = min(cand)[1]
        label = os.path.basename(rec).split("_watchrec_", 1)[1]
        out.append(Run(label, os.path.basename(nav), os.path.relpath(rec, base), "", any(k in label for k in
                                                                                         ("clear", "empty")), day))
    return tuple(out)


def data_root(explicit: Optional[str] = None, day: str = DAY) -> str:
    """The data/ folder holding robot/<DAY>: `explicit`, $ROPLAY_DATA_ROOT, this checkout's, or the main checkout's (a
    worktree has no recordings)."""
    from pathlib import Path

    here = Path(__file__).resolve().parents[3]
    cands = [explicit, os.environ.get("ROPLAY_DATA_ROOT"), str(here / "data")]
    if ".claude/worktrees" in str(here):
        cands.append(str(Path(str(here).split("/.claude/worktrees")[0]) / "data"))
    for c in cands:
        if c and (Path(c) / "robot" / day / "nav").is_dir():
            return c
    raise FileNotFoundError(f"no robot/{day} under {cands}")


# --- per-tick metrics (the robot's tick format: real logs, follow_shadow rows, the twins' d.ticks) -----------------------
def _throttles(tk) -> List[str]:
    th = tk.get("throttle") or []
    return list(th) if isinstance(th, (list, tuple)) else [th]


def open_mask(ticks, reach: Optional[Sequence[bool]] = None) -> List[bool]:
    """The ticks where the person is beyond the follow's resume gap (PED_RESUME) and reachable: the straight line to
    them clear (`reach_ok`, or `reach` given; missing: clear) -- following there is the open-space share's base."""
    out = []
    for i, tk in enumerate(ticks):
        g = tk.get("gap")
        r = tk.get("reach_ok", True) if reach is None else reach[i]
        out.append(g is not None and g > PED_RESUME and bool(r) and tk.get("state") not in ("giving way",))
    return out


def episodes(ticks, mask: Sequence[bool]) -> List[Tuple[float, float]]:
    """(start t, duration s) of each run of consecutive masked ticks."""
    out, t0, tl = [], None, None
    for tk, m in zip(ticks, mask):
        if m and t0 is None:
            t0 = tk["t"]
        if m:
            tl = tk["t"]
        elif t0 is not None:
            out.append((t0, round(tk["t"] - t0, 3)))
            t0 = None
    if t0 is not None:
        out.append((t0, round(tl - t0 + 0.05, 3)))
    return out


def tick_metrics(ticks, clear: bool = False) -> Dict[str, Any]:
    """The follow numbers of one run's ticks (module doc of nav_scorecard.md for each)."""
    from roplay.runtime.navigation.real_nav import THROTTLE_TOL

    n = len(ticks)
    if not n:
        return {"ticks": 0}
    op = open_mask(ticks)
    E = [tk for tk, m in zip(ticks, op) if m]
    fol = [tk.get("state") == "following" for tk in E]
    D = [tk for tk in E if tk.get("desire", 0.0) > 0.05]
    sum_d = sum(tk["desire"] for tk in D)
    sum_v = sum(min(tk["cmd"][0], tk["desire"]) for tk in D)
    near = [(tk["cmd"][0] >= tk["desire"] - 0.05) or tk.get("held") == "ramp" for tk in D]
    # (the tick log rounds to 4 decimals: the loop names a throttle over THROTTLE_TOL on the unrounded numbers)
    unnamed = [tk for tk in ticks if tk.get("desire", 0.0) - tk["cmd"][0] > THROTTLE_TOL + 2e-4 and not tk.get("held")]
    srch = sum(tk.get("state") in ("searching", "lost") for tk in ticks)
    held = {}
    for tk in ticks:
        if tk.get("held"):
            held[tk["held"]] = held.get(tk["held"], 0) + 1

    def not_person(tk) -> bool:
        a, g = tk.get("ahead"), tk.get("gap")
        return a is not None and (g is None or a < g - 0.40 - NOT_PERSON_M)

    obst = [tk for tk in ticks if (tk.get("held") in OBST_HOLDS or (tk.get("held") in OBST_THROTTLES))
            and tk.get("desire", 0.0) > 0.05 and not_person(tk)]
    turn = [tk for tk in ticks if tk.get("held") == "turn"]
    cable = [tk for tk in turn if tk.get("cable")]
    # the person track jumping to something else (someone else, a counter's edge taken for them): a detection folded
    # in further from the last one than a brisk walk covers since (WALK_MAX x the time) + JUMP_M. (The filter's own
    # steps -- catching up after a miss, the coast's hold -- are no jump: the twin's / the robot's person walks)
    from roplay.runtime.navigation.follow import WALK_MAX

    jumps, last = 0, None
    for tk in ticks:
        if tk.get("det") and tk.get("person"):
            if last is not None and math.dist(tk["person"], last[1]) > WALK_MAX * (tk["t"] - last[0]) + JUMP_M:
                jumps += 1
            last = (tk["t"], tk["person"])
    # the gaze's start gate: held still (sent 0 while the controller wanted to go) for the floor look
    gz = [("gaze" in _throttles(tk) or tk.get("held") == "gaze") and tk["cmd"][0] < 0.01 and tk.get("desire", 0) > 0.05
          for tk in ticks]
    gz_ep = episodes(ticks, gz)
    creep = [("gaze" in _throttles(tk) or tk.get("held") == "gaze") and tk["cmd"][0] >= 0.01 for tk in ticks]
    # turn-in-place while it wants to drive: w commanded, vx 0, desire > 0 (the 'dance': turn, then drive)
    spin = [abs(tk["cmd"][2]) > 0.1 and tk["cmd"][0] < 0.01 and tk.get("desire", 0) > 0.05 for tk in E]
    # the steerable wheels' swivels: a turn on the spot followed within 0.5 s by a forward drive (the wheels re-steer)
    swivels, last_spin = 0, None
    for tk in ticks:
        if abs(tk["cmd"][2]) > 0.1 and abs(tk["cmd"][0]) < 0.01:
            last_spin = tk["t"]
        elif tk["cmd"][0] > 0.02 and last_spin is not None and tk["t"] - last_spin <= 0.5:
            swivels += 1
            last_spin = None
    out = {
        "ticks": n, "secs": round(ticks[-1]["t"] - ticks[0]["t"], 1),
        "open_ticks": len(E),
        "following_open": round(float(np.mean(fol)), 3) if fol else None,
        "cmd_desire_open": round(sum_v / sum_d, 3) if sum_d > 0 else None,
        "cmd_near_desire_open": round(float(np.mean(near)), 3) if near else None,
        "spin_open": round(float(np.mean(spin)), 3) if spin else None,
        "swivels": swivels,
        "searching": round(srch / n, 3),
        "unnamed": len(unnamed),
        "held": held,
        "obstacle_holds": len(obst),
        "turn_holds": len(turn) - len(cable), "turn_holds_cable": len(cable),
        "track_jumps": jumps,
        "gaze_start_holds": len(gz_ep), "gaze_start_max_s": max((d for _, d in gz_ep), default=0.0),
        "gaze_start_total_s": round(sum(d for _, d in gz_ep), 2), "gaze_creep_ticks": int(sum(creep)),
    }
    if clear:  # (hold events: a run of consecutive held ticks is one -- the 12 Hz tick jitter isn't a new phantom)
        ob = set(id(tk) for tk in obst)
        out["phantom_holds"] = len(episodes(ticks, [id(tk) in ob for tk in ticks]))
        out["phantom_ticks"] = len(obst)
        out["phantom_floor_only"] = sum(1 for tk in obst if (tk.get("lidar_ahead") or math.inf) > (tk.get("ahead") or 0) + 0.3)
    return out


def settle_gaps(ticks, after: float = SETTLE_S) -> List[float]:
    """The gap SETTLE_S after each give-way ended (as run: the robot really backed)."""
    out = []
    for i in range(1, len(ticks)):
        if ticks[i - 1].get("state") == "giving way" and ticks[i].get("state") != "giving way":
            t_end = ticks[i]["t"] + after
            for tk in ticks[i:]:
                if tk["t"] >= t_end:
                    if tk.get("gap") is not None and tk.get("state") != "giving way":
                        out.append(round(tk["gap"], 3))
                    break
    return out


def track_off_logged(logged, rows, far: float = None) -> Optional[float]:
    """Share of the ticks where the robot's own track that day had a detection folded in that the shadow's track sits
    further than TRACK_OFF_M from it: a tracker change that takes something else for the person (a rail, a counter)
    shows here. The logged track isn't truth, but in these runs it was on the person; a move away from it is a
    regression to look at."""
    far = TRACK_OFF_M if far is None else far
    by_t = {round(tk["t"], 3): tk for tk in logged}
    n = k = 0
    for r in rows:
        tk = by_t.get(round(r["t"], 3))
        if tk is None or not tk.get("det") or not tk.get("person") or not r.get("person"):
            continue
        n += 1
        k += math.dist(tk["person"], r["person"]) > far
    return round(k / n, 3) if n else None


def logged_metrics(ticks, reach_by_t: Optional[Dict[float, bool]] = None) -> Dict[str, Any]:
    """What the robot really did that day (its own code): the follow numbers of its ticks (reachability from the shadow's
    LiDAR check at the same t), the robot-caused closest (follow_replay's rule), the give-way settles."""
    from roplay.runtime.navigation.follow_replay import closest_robot_caused, closest_uncommanded

    tk2 = []
    for tk in ticks:
        tk = dict(tk)
        if reach_by_t is not None:
            tk["reach_ok"] = reach_by_t.get(round(tk["t"], 3), True)
        tk2.append(tk)
    m = tick_metrics(tk2)
    m.pop("held", None)
    held = {}
    for tk in ticks:
        if tk.get("held"):
            held[tk["held"]] = held.get(tk["held"], 0) + 1
    m["held"] = held
    m["closest_robot_caused"] = closest_robot_caused(ticks)
    m["closest_uncommanded"] = closest_uncommanded(ticks)
    m["giveway_settle"] = settle_gaps(ticks)
    return m


def run_real(run: Run, root: str, env: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """One recording: the shadow (today's code) and the as-run numbers."""
    import json

    from roplay.runtime.navigation.follow_replay import Recording, load_ticks
    from roplay.runtime.navigation.follow_shadow import shadow

    for k, v in (env or {}).items():
        os.environ[k] = v
    nav = os.path.join(root, "robot", run.day, "nav", run.nav)
    recd = os.path.join(root, "robot", run.day, run.rec if "/" in run.rec else os.path.join("ping_pong", run.rec))
    ticks = load_ticks(nav)
    out: Dict[str, Any] = {"run": run.name, "scene": run.scene, "clear": run.clear}
    if not ticks:
        s = json.load(open(os.path.join(nav, "summary.json")))
        out.update(status=s.get("status"), why=s.get("why"), skipped="no ticks")
        return out
    rec = Recording(recd)
    sh = shadow(nav, recd, ticks=ticks, rec=rec)
    rows = sh["ticks"]
    out["shadow"] = tick_metrics(rows, clear=run.clear)
    out["shadow"]["status"] = sh["status"]
    out["shadow"]["gaze"] = {k: sh["gaze"][k] for k in ("floor_looks", "forced", "stale_ticks")} if sh["gaze"] else None
    out["offset"] = sh["offset"]
    reach = {round(r["t"], 3): r.get("reach_ok", True) for r in rows}
    out["logged"] = logged_metrics(ticks, reach)
    agree = [a.get("state") == b.get("state") for a, b in zip(ticks, rows)]
    out["state_agreement"] = round(float(np.mean(agree)), 3) if agree else None
    out["shadow"]["track_off_logged"] = track_off_logged(ticks, rows)
    out["_rows"] = rows
    return out


# --- twins ----------------------------------------------------------------------------------------------------------
def smooth_jobs(seeds: int = 2, scenes: Optional[Sequence[str]] = None) -> List[Tuple[str, int, Dict[str, str]]]:
    """smooth_twin jobs: (scene, seed, env) -- the doorway / box-pass / overhang / corridor scenes with
    ROPLAY_NAV_TIGHT=1 (the user's 12-17 setting for those), the rest as shipped."""
    from roplay.runtime.navigation.smooth_twin import doorway_scenes
    from roplay.runtime.navigation.smooth_twin import scenes as all_scenes

    door = set(doorway_scenes())
    names = list(scenes) if scenes else list(all_scenes())
    return [(n, s, {"ROPLAY_NAV_TIGHT": "1"} if n in door else {}) for n in names for s in range(seeds)]


def run_smooth(job) -> Dict[str, Any]:
    name, seed, env = job
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        from roplay.runtime.navigation.smooth_twin import run

        m = run(name, seed)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    m["env"] = env
    return m


def run_room1(job) -> Dict[str, Any]:
    seed, tight = job
    if tight:
        os.environ["ROPLAY_NAV_TIGHT"] = "1"
    else:
        os.environ.pop("ROPLAY_NAV_TIGHT", None)
    from roplay.runtime.navigation.room1_twin import run

    r = run(seed, log=lambda s: None)
    return {"seed": seed, "tight": tight,
            "t1": [{"to": x.get("said"), "status": x.get("status"), "s": x.get("sim_s"),
                    "face_m": (x.get("truth") or {}).get("face_m"), "pick_ready": (x.get("truth") or {}).get("pick_ready")}
                   for x in r["t1"]],
            "t2": {k: r["t2"].get(k) for k in ("status", "found", "sim_s", "looks", "err_m")},
            "t3": {k: r["t3"].get(k) for k in ("status", "found", "sim_s", "looks", "err_m", "say")},
            "contacts": r["contacts"], "min_clearance_m": r["min_clearance_m"]}


def run_replan(job) -> Dict[str, Any]:
    from roplay.runtime.navigation.replan_twin import run

    return run(*job)


FOLLOW_OPEN_SCENES = ("follow_empty", "follow_room", "follow_stop", "follow_walk_in", "follow_guided_back",
                      "person_behind_close", "follow_cross_in", "follow_strap", "follow_room_dropout",
                      "follow_stop_dropout")  # the follow scenes without a box on the way to the person


def summarise_twins(smooth_rows, room_rows, replan_rows) -> Dict[str, Any]:
    from roplay.runtime.navigation.smooth_twin import doorway_scenes, summarise

    out: Dict[str, Any] = {}
    if smooth_rows:
        per = summarise(smooth_rows)
        out["smooth_scenes"] = per
        fol = [r for r in smooth_rows if str(r.get("scene", "")).startswith(("follow", "person_"))]
        opn = [r for r in fol if r["scene"] in FOLLOW_OPEN_SCENES]
        out["smooth"] = {
            "contacts": int(sum(r.get("contact", 0) for r in smooth_rows)),
            "min_clear": round(min(r["min_clear"] for r in smooth_rows if r.get("min_clear") is not None), 3),
            "closest_robot": min((r["closest_robot"] for r in fol if r.get("closest_robot") is not None), default=None),
            # (_follow_smart's throttles: the planner's loop logs no controller desire -- its "unnamed" is info)
            "unnamed": int(sum(r.get("unnamed", 0) for r in fol if "planned" not in r["scene"])),
            "unnamed_planned": int(sum(r.get("unnamed", 0) for r in fol if "planned" in r["scene"])),
            "following_open": _mean([r.get("following_open") for r in opn]),
            "cmd_desire_open": _mean([r.get("cmd_desire_open") for r in opn]),
            "spin_open": _mean([r.get("spin_open") for r in opn]),
            "swivels": int(sum(r.get("swivels") or 0 for r in fol)),
            "steer_revs_s": _mean([r.get("steer_revs_s") for r in fol]),
            "searching": _mean([r.get("searching") for r in opn]),
            "giveway_settle": [r.get("end_gap_person") for r in smooth_rows if r["scene"] == "follow_walk_in"],
            "giveway_settle_mid": [r.get("settle_gap") for r in smooth_rows if r["scene"] == "follow_walk_in"],
        }
        door = [r for r in smooth_rows if r["scene"].startswith("door80") and not r["scene"].endswith("around")]
        out["smooth"]["door80_passed"] = f"{sum(int(r.get('passed', 0)) for r in door)}/{len(door)}"
        # (go_around through the door: the replanning core's ladder on a 90 s limit -- under the shared Mac's load
        # (watchdog stalls in the hundreds) it fails on the baseline code too: reported, not gated)
        da = [r for r in smooth_rows if r["scene"] == "door80_around"]
        out["smooth"]["door80_around_passed"] = f"{sum(int(r.get('passed', 0)) for r in da)}/{len(da)}"
        door76 = [r for r in smooth_rows if r["scene"].startswith("door76")]
        out["smooth"]["door76_passed"] = f"{sum(int(r.get('passed', 0)) for r in door76)}/{len(door76)}"
        fd = [r for r in smooth_rows if r["scene"].startswith("follow_door80")]
        out["smooth"]["follow_door80_passed"] = f"{sum(int(r.get('passed', 0)) for r in fd)}/{len(fd)}"
        tight = [r for r in smooth_rows if r["scene"] in doorway_scenes()]
        out["smooth"]["tight_contacts"] = int(sum(r.get("contact", 0) for r in tight))
    if room_rows:
        t1 = [x for r in room_rows for x in r["t1"]]
        out["room1"] = {
            "t1_done": f"{sum(x['status'] == 'done' for x in t1)}/{len(t1)}",
            "t2_found": f"{sum(bool(r['t2'].get('found')) for r in room_rows)}/{len(room_rows)}",
            "t3_found": f"{sum(bool(r['t3'].get('found')) for r in room_rows)}/{len(room_rows)}",
            "t3_s": [r["t3"].get("sim_s") for r in room_rows],
            "contacts": int(sum(r["contacts"] for r in room_rows)),
            "min_clearance_m": min(r["min_clearance_m"] for r in room_rows),
        }
    if replan_rows:
        from roplay.runtime.navigation.replan_twin import summarise as rs

        tab = rs(replan_rows)
        out["replan_scenes"] = tab
        out["replan"] = {
            "success": f"{sum(r['success'] for r in replan_rows)}/{len(replan_rows)}",
            "success_base": _frac([r["success"] for r in replan_rows if r["ctl"] == "base"]),
            "success_planner": _frac([r["success"] for r in replan_rows if r["ctl"] == "planner"]),
            "contacts": int(sum(r["contacts"] for r in replan_rows)),
            "min_clear": round(min(r["min_clear"] for r in replan_rows), 3),
        }
    return out


def _mean(v):
    v = [x for x in v if x is not None]
    return round(float(np.mean(v)), 3) if v else None


def _frac(v):
    return f"{sum(bool(x) for x in v)}/{len(v)}"


def summarise_real(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The real-data totals: shares over all runs' open ticks (tick-weighted), counts summed."""
    rs = [r for r in runs if "shadow" in r]
    sh = [r["shadow"] for r in rs]

    def wmean(key, wkey="open_ticks", src=sh):
        num = sum((m.get(key) or 0.0) * m.get(wkey, 0) for m in src if m.get(key) is not None)
        den = sum(m.get(wkey, 0) for m in src if m.get(key) is not None)
        return round(num / den, 3) if den else None

    clear = [r["shadow"] for r in rs if r["clear"]]
    lg = [r["logged"] for r in rs]
    cl = [m["closest_robot_caused"] for m in lg if m.get("closest_robot_caused") is not None]
    return {
        "runs": len(rs),
        "following_open": wmean("following_open"),
        "cmd_desire_open": wmean("cmd_desire_open"),
        "spin_open": wmean("spin_open"),
        "swivels": int(sum(m.get("swivels", 0) for m in sh)),
        "searching": wmean("searching", "ticks"),
        "unnamed": int(sum(m["unnamed"] for m in sh)),
        "phantom_holds_clear": int(sum(m.get("phantom_holds", 0) for m in clear)),
        "turn_holds_clear": int(sum(m["turn_holds"] for m in clear)),
        "turn_holds_clear_cable": int(sum(m["turn_holds_cable"] for m in clear)),
        "turn_holds_all": int(sum(m["turn_holds"] for m in sh)),
        "track_jumps": int(sum(m["track_jumps"] for m in sh)),
        "track_off_logged": wmean("track_off_logged", "ticks"),
        "gaze_start_max_s": max((m["gaze_start_max_s"] for m in sh), default=0.0),
        "gaze_start_total_s": round(sum(m["gaze_start_total_s"] for m in sh), 2),
        "logged_following_open": wmean("following_open", src=lg),
        "logged_cmd_desire_open": wmean("cmd_desire_open", src=lg),
        "logged_closest_robot_caused": min(cl) if cl else None,
        "logged_giveway_settle": [g for m in lg for g in m.get("giveway_settle", [])],
    }


# --- the bars and the gate --------------------------------------------------------------------------------------------
# key (section.metric), bar (callable -> bool, its words), better ("hi" / "lo" / "eq0" / "band"), noise (abs)
def _ratio(s) -> Optional[float]:
    if not isinstance(s, str) or "/" not in s:
        return None
    a, b = s.split("/")
    return int(a) / int(b) if int(b) else None


BARS: List[Tuple[str, str, Any, str, float]] = [
    ("real.following_open", ">= 0.90", lambda v: v is not None and v >= 0.90, "hi", 0.02),
    ("real.cmd_desire_open", ">= 0.90", lambda v: v is not None and v >= 0.90, "hi", 0.02),
    ("real.spin_open", "info (turn on the spot while it wants to drive)", None, "lo", 0.02),
    ("real.swivels", "fewer (turn on the spot -> drive)", None, "lo", 3),
    ("real.searching", "<= 0.03", lambda v: v is not None and v <= 0.03, "lo", 0.005),
    ("real.unnamed", "= 0", lambda v: v == 0, "lo", 0),
    ("real.phantom_holds_clear", "= 0", lambda v: v == 0, "lo", 0),
    ("real.turn_holds_clear", "~ 0 (<= 5 ticks; cable apart)", lambda v: v is not None and v <= 5, "lo", 2),
    ("real.turn_holds_clear_cable", "info (the trailing cable)", None, "lo", 1e9),
    ("real.track_jumps", "= 0", lambda v: v == 0, "lo", 0),
    ("real.track_off_logged", "~ 0 (share off the day's own track)", lambda v: v is None or v <= 0.02, "lo", 0.01),
    ("real.gaze_start_max_s", "info (quick start: <= 0.8 s)", None, "lo", 0.1),
    ("real.logged_closest_robot_caused", ">= 1.15 (as run)", lambda v: v is None or v >= 1.15, "hi", 1e9),
    ("twin.smooth.following_open", ">= 0.90", lambda v: v is not None and v >= 0.90, "hi", 0.03),
    ("twin.smooth.cmd_desire_open", ">= 0.90", lambda v: v is not None and v >= 0.90, "hi", 0.03),
    ("twin.smooth.swivels", "fewer", None, "lo", 3),
    ("twin.smooth.steer_revs_s", "fewer", None, "lo", 0.05),
    ("twin.smooth.searching", "<= 0.03", lambda v: v is not None and v <= 0.03, "lo", 0.01),
    ("twin.smooth.unnamed", "= 0", lambda v: v == 0, "lo", 0),
    ("twin.smooth.closest_robot", ">= 1.15", lambda v: v is None or v >= 1.15, "hi", 0.02),
    ("twin.smooth.contacts", "= 0", lambda v: v == 0, "lo", 0),
    ("twin.smooth.giveway_settle", "1.1-1.3 m", lambda v: bool(v) and all(x is not None and 1.1 <= x <= 1.3 for x in v),
     "band", 0.03),
    ("twin.smooth.door80_passed", "all (drive_path straight + 30 deg)", lambda v: _ratio(v) == 1.0, "hi", 0),
    ("twin.smooth.follow_door80_passed", "all (follow-me through a 0.80 m door, tight)", lambda v: _ratio(v) == 1.0,
     "hi", 0),
    ("twin.smooth.door80_around_passed", "info (load-sensitive)", None, "hi", 1.0),
    ("twin.smooth.tight_contacts", "= 0", lambda v: v == 0, "lo", 0),
    ("twin.room1.t1_done", "24/24", lambda v: _ratio(v) == 1.0, "hi", 0),
    ("twin.room1.t2_found", "100 %", lambda v: _ratio(v) == 1.0, "hi", 0),
    ("twin.room1.t3_found", ">= 90 %", lambda v: (_ratio(v) or 0) >= 0.9, "hi", 0.13),
    ("twin.room1.contacts", "= 0", lambda v: v == 0, "lo", 0),
    ("twin.replan.contacts", "= 0", lambda v: v == 0, "lo", 0),
    ("twin.replan.success", "no worse", None, "hi", 0.07),
]


def get(card: Dict[str, Any], key: str):
    cur: Any = card
    for k in key.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def _num(v):
    if isinstance(v, str):
        return _ratio(v)
    if isinstance(v, list):
        v = [x for x in v if x is not None]
        return float(np.mean([abs(x - 1.2) for x in v])) if v else None  # (band: off 1.2 m)
    return v


def compare(base: Optional[Dict[str, Any]], new: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Each bar: the baseline value, the new one, pass / fail on the bar, and worse beyond noise vs the baseline."""
    rows = []
    for key, words, ok, better, noise in BARS:
        b, n = (get(base, key) if base else None), get(new, key)
        bn, nn = _num(b), _num(n)
        worse = False
        if bn is not None and nn is not None:
            if better == "hi":
                worse = nn < bn - noise - 1e-9
            elif better in ("lo", "band"):
                worse = nn > bn + noise + 1e-9
        rows.append({"key": key, "bar": words, "base": b, "new": n,
                     "pass": None if ok is None else bool(ok(n)), "worse": worse})
    return rows


def gate(rows: List[Dict[str, Any]]) -> Tuple[bool, List[str]]:
    """The merge gate: no metric worse beyond noise vs the baseline."""
    bad = [r["key"] for r in rows if r["worse"]]
    return not bad, bad


__all__ = ["BARS", "RUNS", "Run", "compare", "data_root", "discover", "gate", "logged_metrics", "run_real", "run_room1",
           "run_replan", "run_smooth", "smooth_jobs", "summarise_real", "summarise_twins", "tick_metrics"]
