"""Ready plans: a rehearsed pick + drop waiting for each item on the table while the session is idle (Plan 12-10, step 2).

Today a pick waits for its own fresh look (12-15 s warm on the Thor) and its own rehearsal (15-25 s) after the words.
While nobody asks for anything the robot has time: a background loop (`ReadyPlanner`, one thread) keeps a look of the
table fresh and rehearses a pick + drop of every item on it, one at a time. When the words name an item that has a
ready plan the look step uses that look and the pick uses that rehearsal -- if, and only if, a fresh rehearsal now would
be the same one. Otherwise the session does what it did before (a new look, a new rehearsal).

**Validity** (`mismatch`, checked by the pick itself right before it would rehearse; the claim checks the scene first):

- the look: an eyes look of the table within the profile's age limit (`scene_checks.max_look_age_s`, freshlook) and
  after the robot's last motion; no tool that may move anything ran since it (`TableLive._moves`) and no system PAUSE;
  the item the words name on it is the plan's item. Then, right before the arm moves, the session checks the look
  again as it always does (`TableLive._before_real`).
- the scene: the look the pick would use now (the newest ready look, named for the person's words, with what this
  session dropped in the bin) against the one the plan was rehearsed on (`scene_diff`): the same table, bin and camera
  views, and every item and obstacle near the rehearsed path (or between a camera and it: it could hide space near
  the path) where it was, the same size, the same physics (mass, friction, spreads: what the words' naming gives) --
  within MOVED_TOL_M (the eyes' measured repeat, below).
- the robot: every joint the rehearsal started from (arms, torso, head) within rehearsed.START_TOL (0.01 rad: the rule
  today's path applies between a rehearsal and the real run).
- what the rehearsal ran with: the same arms / grip families / torso runs, grip families to avoid, session speed
  cap, start pose to end at (a plan ending at the start pose may serve an order with more to come: the arm goes home
  between items instead of waiting at a ready pose -- that way is rehearsed too); the same code, robot profile,
  ROPLAY_* settings, grip contact and grip memory (`fingerprint`).

Nothing the real pick does after that changes: the same motion gate, the before-the-move look check, the tube around
the rehearsed path, the drop check. A ready plan is used once; any tool that may move the robot or the table makes
the look stale (and every plan on it), and the loop looks again and re-plans when the session is idle again.

**Yielding** (the Thor: 3 cores for our jobs, a 26B LLM beside them): one thread, at lower OS priority (Linux: nice
+10 for the thread; macOS: utility QoS); its rehearsals fork no workers (rehearse_par.no_fork_in_this_thread); no new
work while a turn runs, a tool runs, the arm moves, the person speaks (`hold`, QUIET_S after), the system is paused,
or the hand holds something. The rehearsal in flight is called off (`ReadyCancelled`, raised in the thread) the moment
the session needs the CPU: its own look or rehearsal, any tool that may move the arm, a claim for another item. A claim
for the item being rehearsed waits for it instead (it finishes sooner than a new one would). Looks are never called
off half-way (the eyes' own process / renderer).

**Eyes:** needs eyes that can name a phrase on a frame they already took (`capture` / `find_kept` / `look_kept`):
TwinEyes today. The robot's eyes (eyes_scene.py, one phrase per look) can't yet: on the robot the loop stays off and
says why, until the warm worker can answer a phrase on its last frame.

Setting: $ROPLAY_READY_PLANS=1 (console Setup `ready_plans`: on / off; run.py --ready-plans). Default off; the twin
bench (roplay.orchestrator.three_twin --ready) turns it on.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from roplay.runtime.g2.swallowed import swallowed

log = logging.getLogger("roplay.voice")

ENV = "ROPLAY_READY_PLANS"


def enabled(value: Optional[str] = None) -> bool:
    """The background loop is on ($ROPLAY_READY_PLANS = 1 / on; default off)."""
    v = (os.environ.get(ENV, "0") if value is None else value).strip().lower()
    return v in ("1", "on", "true", "yes")


# -- the validity rules' numbers, and where each comes from ----------------------------------------------------------
# A thing in a newer look is the same thing in the same place when it is within this of where the plan's look had it:
# the eyes' measured repeat -- the same unmoved item fitted again on another frame moves 0.7 mm median, 4.0 mm p90
# (n 48: scripts/stage_sweep.py `repeatability` on the 11-30 looks; docs/roadmap.md "Results 12-09", fit:
# repeatability). That p90 is one look's scatter about the mean; the difference of two looks scatters ~1.4x wider, so
# holding it to 4 mm is strict: some unmoved items read as moved and are rehearsed again (time, never safety). The same
# number holds sizes, the table's edges and height and the bin.
MOVED_TOL_M = 0.004
# a box's turn: the same 4 mm at its farthest corner (the yaw tolerance = MOVED_TOL_M / half its diagonal)
# a camera view (the unseen-space rule's): its position by MOVED_TOL_M, its turn by the angle that moves a seen point at
# the far end of the reach by MOVED_TOL_M (about 1.5 m from the head: a look sees the table to ~1.7 m)
VIEW_LEVER_M = 1.5
# a thing counts as near the rehearsed path -- and must not have changed -- when it comes within (the rehearsal's own
# world gap, gate.rehearsal_gap at this session's cap + half the held item's diagonal + MOVED_TOL_M + half the largest
# step between the path samples used) of any robot geom's bounding sphere along the path: closer than that it could
# have changed the gate's verdict; farther, in both looks, it could not (nothing within the gap of the robot or the
# held item). Or when it stands between a camera of the look and that path (it could hide space near the path: the
# unseen-space rule keeps out of what the camera didn't see).
PATH_ROWS = 1000  # path samples at most (evenly spread over the rehearsed trajectory)
JOINT_TOL_RAD = 0.01  # = rehearsed.START_TOL (a test pins them): the robot still where the plan started
QUIET_S = 2.0  # s: no new background work until this long after the last sign of the person (speech, a turn, a tool)
POLL_S = 0.25
RELOOK_LEAD_X = 2.0  # look again this many x the session's p95 look time before the ready look ages out ...
RELOOK_LEAD_MIN_S = 20.0  # ... and at least this long before
WAIT_INFLIGHT_S = 120.0  # a claim waits at most this long for the background rehearsal of the item asked for


class ReadyCancelled(BaseException):
    """The background rehearsal was called off (the session needs the robot or the CPU). A BaseException: no
    `except Exception` on the way may turn it into a rehearsal's answer."""


# -- the thread: lower priority, called off from outside ------------------------------------------------------------
def lower_this_thread() -> str:
    """The calling thread to a lower OS priority (Linux: nice +10 for this thread only, and the workers it forks inherit
    it). macOS has no per-thread nice and its QoS classes also move work onto the efficiency cores (throttled: a
    rehearsal 4x slower on an idle Mac), so there the thread stays as is: its rehearsals run in niced workers. Returns
    what was done (for the log)."""
    try:
        if sys.platform.startswith("linux"):
            tid = threading.get_native_id()
            now = os.getpriority(os.PRIO_PROCESS, tid)
            os.setpriority(os.PRIO_PROCESS, tid, min(19, now + 10))
            return f"nice {now} -> {min(19, now + 10)}"
    except (OSError, AttributeError) as e:
        return f"priority not lowered ({e})"
    return "priority as is (the rehearsals run in niced workers)"


def run_cancellable(fn: Callable[[], Any], flag: List[bool]) -> Any:
    """fn() in this thread, raising ReadyCancelled at the entry of the next Python function it calls once flag[0] is
    set (a trace on 'call' events, this thread only). A function's entry is a safe place to stop: never between a lock
    taken and the `try` that lets it go (an exception from another thread, PyThreadState_SetAsyncExc, can land there)."""
    def tracer(frame, event, arg):
        if flag[0]:
            raise ReadyCancelled()
        return None

    sys.settrace(tracer)
    try:
        return fn()
    finally:
        sys.settrace(None)


CHILD_NICE = 10  # the background worker's nice increment: it runs when the cores are free, yields when they aren't


def _nice_child(fn: Callable[[], Any]) -> Callable[[Callable], Any]:
    """A forked worker's piece that first lowers its own priority (nice +CHILD_NICE, Linux and macOS: not macOS's
    background QoS, which also throttles it onto the efficiency cores -- 40 s for a 10 s rehearsal on an idle Mac)."""
    def piece(send):
        try:
            os.nice(CHILD_NICE)
        except OSError:
            pass
        return fn()

    return piece


# -- what a plan was rehearsed on: the code, the profile, the settings ------------------------------------------------
_CODE: List[str] = []
CODE_PREFIXES = ("roplay.sim", "roplay.motion", "roplay.robot", "roplay.embodiment", "roplay.learn", "roplay.storage",
                 "roplay.runtime.g2.rehearsed", "roplay.runtime.g2.ready_plans")


def code_hash() -> str:
    """The rehearsal's code as this process loaded it (the source of every loaded module under CODE_PREFIXES, the robot
    profiles and the motion timing config), hashed once."""
    if not _CODE:
        root = Path(__file__).resolve().parents[3]
        files = {Path(m.__file__) for name, m in list(sys.modules.items())
                 if name.startswith(CODE_PREFIXES) and getattr(m, "__file__", None)}
        files |= set((root / "configs" / "robots").glob("*.yaml")) | {root / "configs" / "motion_timing.yaml"}
        h = hashlib.sha1()
        for f in sorted(files):
            try:
                h.update(str(f).encode())
                h.update(f.read_bytes())
            except OSError:
                h.update(b"?")
        _CODE.append(h.hexdigest()[:12])
    return _CODE[0]


def _stat(p) -> str:
    try:
        s = os.stat(p)
        return f"{p}:{s.st_size}:{s.st_mtime_ns}"
    except (OSError, TypeError):
        return f"{p}:-"


def fingerprint(skills) -> str:
    """What a rehearsal depends on besides its inputs: the code, the robot profile as loaded (a twin-only cap patch
    shows), every ROPLAY_* setting, the grip contact model, the grip memory (the robot's grip log and item memory files,
    this session's grip records). Two rehearsals with equal fingerprints and equal inputs are the same rehearsal."""
    h = hashlib.sha1(code_hash().encode())
    try:
        h.update(json.dumps(skills.P.model_dump(), sort_keys=True, default=str).encode())
    except Exception:  # noqa: BLE001 -- a profile that can't be dumped: never equal to anything
        h.update(str(time.time()).encode())
    h.update(json.dumps(sorted((k, v) for k, v in os.environ.items() if k.startswith("ROPLAY_"))).encode())
    try:
        from roplay.sim import g2_model

        h.update(repr(getattr(g2_model, "_grip", None)).encode())
    except Exception as swx:  # noqa: BLE001
        swallowed("ready plans: grip model in the plan key", swx)
    try:
        from roplay.motion import grip_log
        from roplay.storage.item_memory import memory_path

        h.update(_stat(grip_log.robot_log_path()).encode())
        h.update(_stat(memory_path()).encode())
    except Exception as swx:  # noqa: BLE001
        swallowed("ready plans: grip log / item memory in the plan key", swx)
    h.update(str(len(getattr(getattr(skills, "grip_log", None), "records", None) or [])).encode())
    return h.hexdigest()[:16]


# -- the scene: did anything the plan depends on change? -------------------------------------------------------------
def _item_sig(it) -> str:
    """Everything about an item the rehearsal reads besides where it stands and its size: shape, kind, mass, friction,
    their spreads, the position spread, mesh / roundness, its memory. Not its name, its words (aka), the note on where
    the physics came from, or its colour (the memory id covers what colour matters for)."""
    d = it.model_dump()
    for k in ("name", "x", "y", "yaw", "dims", "aka", "physics_note", "rgba"):
        d.pop(k, None)
    return json.dumps(d, sort_keys=True, default=str)


# -- bookkeeping tolerances (cycle-time cut P3, 12-21; docs/research/cycle_time_1221.md "Cuts, 12-21") -----------------
# $ROPLAY_NEXT_AHEAD=1 (default off): the next item of an order is rehearsed on the last look while its own fresh look
# runs (roplay.voice.table_live `_next_ahead_start`), and the validity rule tells bookkeeping from the world:
# - derived physics: mass and its spread within PHYS_REL_TOL of each other and at most PHYS_ABS_KG apart (both: the
#   stricter), friction and its spread within PHYS_REL_TOL. Two looks of one untouched item re-derive its mass from
#   its fitted volume: 0.0766 vs 0.0767 kg on the 12-21 probe (0.13 %). The source tier, kind, shape, memory id and
#   position spread stay exact (the rehearsed item is named with the person's word first, as the eyes name it);
# - identity: the plan's item and the fresh look's are the same thing when they stand within MOVED_TOL_M (the eyes'
#   repeat; positions repeat to 0.06 mm) -- the eyes renumber the things in every look;
# - the table's `tilt_fit` (the eyes' report of how they fitted the tilt: points used, the fitted degrees) is not
#   compared; the tilt the twin gets (pitch, roll) is, as before.
# Every other check is as before. Off: exact equality and the same id, byte for byte.
NEXT_AHEAD_ENV = "ROPLAY_NEXT_AHEAD"
PHYS_REL_TOL = 0.01
PHYS_ABS_KG = 0.001
_PHYS = ("mass", "mass_std", "friction", "friction_std")


def next_ahead_on() -> bool:
    return os.environ.get(NEXT_AHEAD_ENV, "0").strip().lower() in ("1", "on", "true", "yes")


def _phys_close(k: str, a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    a, b = float(a), float(b)
    tol = PHYS_REL_TOL * max(abs(a), abs(b))
    if k.startswith("mass"):
        tol = min(tol, PHYS_ABS_KG)
    return abs(a - b) <= tol + 1e-12


def _same_sig(a, b, tolerant: Optional[bool] = None) -> bool:
    """Two items' physics signatures (`_item_sig`) are the same: exactly, or ($ROPLAY_NEXT_AHEAD) with the derived
    mass / friction within the bookkeeping tolerances above."""
    if not (next_ahead_on() if tolerant is None else tolerant):
        return _item_sig(a) == _item_sig(b)
    da, db = json.loads(_item_sig(a)), json.loads(_item_sig(b))
    pa, pb = {k: da.pop(k, None) for k in _PHYS}, {k: db.pop(k, None) for k in _PHYS}
    return da == db and all(_phys_close(k, pa[k], pb[k]) for k in _PHYS)


def _item_xyz(it, table_h: float) -> np.ndarray:
    h = it.dims[1] if it.shape == "cylinder" else it.dims[2]
    return np.array([it.x, it.y, table_h + h / 2.0], float)


def _item_half(it) -> float:
    """Half the item's 3D diagonal (m)."""
    if it.shape == "cylinder":
        return float(math.hypot(it.dims[0], it.dims[1] / 2.0))
    return 0.5 * float(np.linalg.norm(np.asarray(it.dims[:3], float)))


def _item_moved(a, b, tol: float) -> Optional[str]:
    d = math.hypot(a.x - b.x, a.y - b.y)
    if d > tol:
        return f"moved {d * 1e3:.1f} mm"
    if len(a.dims) != len(b.dims):
        return "its size changed"
    dd = max(abs(x - y) for x, y in zip(a.dims, b.dims)) if a.dims else 0.0
    if dd > tol:
        return f"its size changed by {dd * 1e3:.1f} mm"
    if a.shape != "cylinder":
        dy = (a.yaw - b.yaw + math.pi / 2) % math.pi - math.pi / 2  # (a box turned half a turn is the same box)
        half = 0.5 * math.hypot(a.dims[0], a.dims[1])
        if abs(dy) * half > tol:
            return f"turned {math.degrees(abs(dy)):.1f} deg"
    return None


def _close(a, b, tol: float, lever: Optional[Dict[str, float]] = None, skip: Sequence[str] = (), path: str = "") -> Optional[str]:
    """The first field of two dumps that differs: numbers by `tol` (times lever[name] when given: an angle), the rest
    exactly; None when equal."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in skip:
                continue
            w = _close(a.get(k), b.get(k), tol / (lever or {}).get(k, 1.0), None, (), f"{path}{k}.")
            if w:
                return w
        return None
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return f"{path.rstrip('.')} changed"
        for x, y in zip(a, b):
            w = _close(x, y, tol, None, (), path)
            if w:
                return w
        return None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return None if abs(float(a) - float(b)) <= tol else f"{path.rstrip('.')} changed by {abs(float(a) - float(b)):.4g}"
    return None if a == b else f"{path.rstrip('.')} changed"


def _near_mask(centres: np.ndarray, halves: np.ndarray, path: Optional[np.ndarray], near_m: float,
               cams: Sequence[np.ndarray]) -> np.ndarray:
    """Which things (centres (k, 3), half-diagonals (k,)) are near the path ((n, 4): geom centre, bounding radius):
    within near_m of a geom's bounding sphere, or between a camera and a path point (they could hide space near it)."""
    k = len(centres)
    if path is None or not len(path) or k == 0:
        return np.ones(k, bool)
    P, R = path[:, :3], path[:, 3]
    out = np.zeros(k, bool)
    for i in range(k):
        c, h = centres[i], halves[i]
        if (np.linalg.norm(P - c, axis=1) - R - h).min() < near_m:
            out[i] = True
            continue
        for o in cams:  # the segment camera -> each path point: does the thing come within reach of it?
            v = P - o
            L2 = np.maximum((v * v).sum(axis=1), 1e-12)
            s = np.clip(((c - o) * v).sum(axis=1) / L2, 0.0, 1.0)
            d = np.linalg.norm(o + s[:, None] * v - c, axis=1) - R - h
            if d.min() < near_m:
                out[i] = True
                break
    return out


def _cams(meas) -> List[np.ndarray]:
    out = []
    for v in getattr(meas, "views", None) or []:
        try:
            out.append(np.asarray(v.T, float)[:3, 3])
        except Exception:  # noqa: BLE001
            continue
    return out


def scene_diff(a, b, path: Optional[np.ndarray] = None, near_m: float = 0.0, item: Optional[str] = None,
               tol: float = MOVED_TOL_M, item_b: Optional[str] = None) -> Optional[str]:
    """Why the table in `b` (TabletopMeas) is not the one in `a` for a plan rehearsed on `a` (None: the same, within
    `tol`). The table, the bin and the camera views always; items and obstacles near `path` (`_near_mask`; no path:
    all of them); `item` (the plan's own) always, by name -- `item_b`: its name in `b` when the eyes named it otherwise
    there ($ROPLAY_NEXT_AHEAD: identity by position, `_item_moved` holds it within `tol`). Items match by their physics
    signature (`_same_sig`) and nearest centre."""
    item_b = item if item_b is None else item_b
    w = _close(a.table.model_dump(), b.table.model_dump(), tol, lever={"yaw": 0.5 * max(a.table.length, 0.1)},
               skip=("tilt_fit",) if next_ahead_on() else ())  # ($ROPLAY_NEXT_AHEAD: tilt_fit is the eyes' report)
    if w:
        return f"the table: {w}"
    ab, bb = a.bin.model_dump(), b.bin.model_dump()
    if bool((ab.get("fit") or {}).get("absent")) != bool((bb.get("fit") or {}).get("absent")):
        return "the bin: seen in one look, not in the other"
    w = _close(ab, bb, tol, lever={"yaw": 0.5 * max(math.hypot(a.bin.size[0], a.bin.size[1]), 0.1)}, skip=("fit",))
    if w:
        return f"the bin: {w}"
    if len(a.views) != len(b.views):
        return f"the camera views: {len(a.views)} then, {len(b.views)} now"
    for va, vb in zip(a.views, b.views):
        Ta, Tb = np.asarray(va.T, float), np.asarray(vb.T, float)
        if np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]) > tol:
            return "a camera view moved"
        c = float(np.clip((np.trace(Ta[:3, :3].T @ Tb[:3, :3]) - 1.0) / 2.0, -1.0, 1.0))
        if math.acos(c) * VIEW_LEVER_M > tol:
            return "a camera view turned"
        if _close(list(va.intrinsics), list(vb.intrinsics), 1e-6) or tuple(va.size) != tuple(vb.size) or va.source != vb.source:
            return "a camera view changed"
        if set(va.joints) != set(vb.joints) or any(abs(va.joints[j] - vb.joints[j]) > JOINT_TOL_RAD for j in va.joints):
            return "the robot stood differently for a camera view"
    h = float(a.table.height)
    cams = _cams(a) + _cams(b)
    # items: the plan's own by name, then the rest by signature and nearest centre
    if item is not None:
        ia = next((i for i in a.items if i.name == item), None)
        ib = next((i for i in b.items if i.name == item_b), None)
        if ia is None or ib is None:
            return f"{item if ia is None else item_b} isn't in {'the plan' if ia is None else 'this look'}"
        if not _same_sig(ia, ib):
            return f"{item} is named / weighed differently now"
        w = _item_moved(ia, ib, tol)
        if w:
            return f"{item} {w}"
    rest_a = [i for i in a.items if i.name != item]
    rest_b = [i for i in b.items if i.name != item_b]
    near_a = _near_mask(np.array([_item_xyz(i, h) for i in rest_a]).reshape(-1, 3), np.array([_item_half(i) for i in rest_a]),
                        path, near_m, cams)
    near_b = _near_mask(np.array([_item_xyz(i, h) for i in rest_b]).reshape(-1, 3), np.array([_item_half(i) for i in rest_b]),
                        path, near_m, cams)
    used_b: set = set()
    for k, ia in enumerate(rest_a):
        cands = [(math.hypot(ia.x - ib.x, ia.y - ib.y), j) for j, ib in enumerate(rest_b)
                 if j not in used_b and _same_sig(ib, ia)]
        j = min(cands)[1] if cands else None
        w = None if j is not None else "is gone"
        if j is not None:
            w = _item_moved(ia, rest_b[j], tol)
            if w is None or near_a[k] or near_b[j]:
                used_b.add(j)
        if w and (near_a[k] or (j is not None and near_b[j])):
            return f"{ia.kind} ({ia.name}) near the path {w}"
    for j, ib in enumerate(rest_b):
        if j not in used_b and near_b[j]:
            return f"something new near the path ({ib.kind}, {ib.name})"
    # obstacles: nearest centre and size
    oa, ob = list(a.obstacles), list(b.obstacles)
    ca = np.array([[o.x, o.y, o.z] for o in oa], float).reshape(-1, 3)
    cb = np.array([[o.x, o.y, o.z] for o in ob], float).reshape(-1, 3)
    na = _near_mask(ca, np.array([0.5 * float(np.linalg.norm(o.size)) for o in oa]), path, near_m, cams)
    nb = _near_mask(cb, np.array([0.5 * float(np.linalg.norm(o.size)) for o in ob]), path, near_m, cams)
    used_b = set()
    for k, o in enumerate(oa):
        d = [(float(np.linalg.norm(cb[j] - ca[k])), j) for j in range(len(ob)) if j not in used_b]
        j = min(d)[1] if d else None
        same = j is not None and min(d)[0] <= tol and max(abs(x - y) for x, y in zip(o.size, ob[j].size)) <= tol
        if same:
            used_b.add(j)
        elif na[k] or (j is not None and nb[j]):
            return f"an obstacle near the path ({o.name}) moved or changed"
    for j in range(len(ob)):
        if j not in used_b and nb[j]:
            return f"a new obstacle near the path ({ob[j].name})"
    return None


def path_geoms(traj: Optional[Dict], model, rows: int = PATH_ROWS) -> Tuple[Optional[np.ndarray], float]:
    """The rehearsed path as robot geoms: (n, 4) rows of (x, y, z, bounding radius) for every geom the moving joints
    carry, at up to `rows` samples of the rehearsal's trajectory (trajrec: names / q / const), by forward kinematics on a
    private MjData of `model` (the robot's model: joint names = the profile's). Also half the largest move of any geom
    between two samples (m: what the sampling could miss). (None, 0) without a trajectory or a model."""
    if not traj or model is None or not traj.get("q"):
        return None, 0.0
    import mujoco

    names = list(traj.get("names") or [])
    Q = np.asarray(traj["q"], float)
    const = dict(traj.get("const") or {})
    d = mujoco.MjData(model)

    def adr(n):
        try:
            return int(model.jnt_qposadr[model.joint(n).id]), int(model.joint(n).id)
        except (KeyError, ValueError):
            return None

    for n, v in const.items():
        a = adr(n)
        if a is not None:
            d.qpos[a[0]] = float(v)
    cols = [(k, adr(n)) for k, n in enumerate(names)]
    cols = [(k, a) for k, a in cols if a is not None]
    if not cols:
        return None, 0.0
    roots = {int(model.jnt_bodyid[a[1]]) for _, a in cols}

    def moved(b: int) -> bool:
        while True:
            if b in roots:
                return True
            if b == 0:
                return False
            b = int(model.body_parentid[b])

    bodies = {b for b in range(model.nbody) if moved(b)}
    geoms = np.array([g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in bodies], int)
    if not len(geoms):
        return None, 0.0
    sel = np.unique(np.linspace(0, len(Q) - 1, min(int(rows), len(Q))).astype(int))
    ks, adrs = [k for k, _ in cols], [a[0] for _, a in cols]
    pts, step = [], 0.0
    prev = None
    for i in sel:
        d.qpos[adrs] = Q[i, ks]
        mujoco.mj_kinematics(model, d)
        p = d.geom_xpos[geoms].copy()
        if prev is not None:
            step = max(step, float(np.linalg.norm(p - prev, axis=1).max()))
        prev = p
        pts.append(np.c_[p, model.geom_rbound[geoms]])
    return np.vstack(pts), 0.5 * step


# -- one plan ---------------------------------------------------------------------------------------------------------
@dataclass
class ReadyPlan:
    """A pick + drop of `oid` rehearsed ahead on a look named for `phrase`."""
    word: str
    phrase: str
    oid: str
    look_id: str  # the frame it was named on
    look_t: float  # that frame's capture time
    scene_path: str  # the named look it was rehearsed on
    meas: Any  # that look (TabletopMeas, without the bin's contents)
    inputs: Dict  # rehearsed.rehearsal_inputs (the scene with the bin's contents, joints, runs, cap, end pose)
    result: Tuple  # rehearsed.run_rehearsal's (out, plans, notes)
    fp: str  # fingerprint() when it was rehearsed
    rehearse_s: float
    made_at: float = field(default_factory=time.time)
    path: Optional[np.ndarray] = None
    near_m: float = 0.0
    confirmed: List[str] = field(default_factory=list)  # later frames that found its things where they were

    @property
    def ok(self) -> bool:
        return bool((self.result[0] or {}).get("ok"))

    def receipt(self) -> Dict[str, Any]:
        out = self.result[0] or {}
        return {"word": self.word, "item": self.oid, "look": os.path.basename(os.path.dirname(self.scene_path)),
                "look_age_s": round(time.time() - self.look_t, 1), "rehearsed_s_ago": round(time.time() - self.made_at, 1),
                "rehearse_s": round(self.rehearse_s, 2), "confirmed_by": len(self.confirmed), "ok": self.ok,
                "grip": ((out.get("pick") or {}).get("data") or {}).get("grip"), "near_m": round(self.near_m, 3)}


def mismatch(plan: ReadyPlan, inp: Dict, skills) -> Optional[str]:
    """Why `plan` is not the rehearsal `inp` (rehearsed.rehearsal_inputs, now) would run (None: it is -- use it)."""
    if not plan.ok:
        return "its rehearsal didn't pass"
    fp = fingerprint(skills)
    if fp != plan.fp:
        return "the code, the robot profile, the settings or the grip memory changed since it was rehearsed"
    pi = plan.inputs
    if inp["item"] != pi["item"] and not next_ahead_on():  # (on: the same thing by position, scene_diff below)
        return f"it was rehearsed for {pi['item']}"
    miss = [j for j in pi["joints"] if j not in inp["joints"]]
    if miss:
        return f"no reading for {miss[0]}"
    off = max((abs(inp["joints"][j] - v) for j, v in pi["joints"].items()), default=0.0)
    if off > JOINT_TOL_RAD:
        return f"the robot moved {off * 1e3:.0f} mrad since it was rehearsed"
    if list(inp["avoid"]) != list(pi["avoid"]):
        return "the grips to avoid changed"
    norm = lambda runs: [(tuple(a), tuple(b), bool(t)) for a, b, t in runs]  # noqa: E731
    if norm(inp["runs"]) != norm(pi["runs"]):
        return "the arms / grips to try changed (a retry)"
    if abs(float(inp["cap_rad_s"]) - float(pi["cap_rad_s"])) > 1e-9:
        return "the session's speed cap changed"
    ra, rb = pi["rest"] or {}, inp["rest"] or {}
    if set(ra) != set(rb) or any(abs(ra[j] - rb[j]) > 1e-9 for j in ra):
        return "the start pose to end at changed"
    if pi["ready"] and not inp["ready"]:
        return "it ends at a ready pose and this pick should end at the start pose"
    sa, sb = (pi["pose_std"] or {}).get(pi["item"]), (inp["pose_std"] or {}).get(inp["item"])
    if _close(sa, sb, 1e-9):
        return "the item's position spread changed"
    w = scene_diff(pi["scene"], inp["scene"], path=plan.path, near_m=plan.near_m, item=pi["item"], item_b=inp["item"])
    if w:
        return f"the table changed: {w}"
    return None


# -- the background loop ----------------------------------------------------------------------------------------------
class ReadyPlanner:
    """The background loop for one live session (roplay.voice.table_live.TableLive: `session`). `start()`, `stop()`;
    the session calls `enter` / `exit` around turns and tools, `hold` on speech, `cancel` before work of its own,
    `paused` on a system PAUSE, and `claim(word)` in its look step."""

    def __init__(self, session, relook_s: Optional[float] = None):
        self.t = session
        self.relook_s = relook_s if relook_s is not None else (float(os.environ["ROPLAY_READY_RELOOK_S"])
                                                               if os.environ.get("ROPLAY_READY_RELOOK_S") else None)
        self.look: Optional[Dict[str, Any]] = None  # the ready look: kept frame, time, the objects and their phrases
        self.plans: Dict[str, ReadyPlan] = {}  # oid on the ready look -> its plan (passed or not)
        self.skipped: Dict[str, str] = {}  # oid -> why no plan (its phrase didn't name it alone, ...)
        self.state = "starting"
        self.events: List[Dict[str, Any]] = []  # what it did (the session record keeps the last ones)
        self.stats = {"looks": 0, "look_s": 0.0, "rehearsals": 0, "rehearse_s": 0.0, "cancelled": 0, "claimed": 0,
                      "not_claimed": 0, "confirmed": 0, "dropped": 0}
        self._busy = 0
        self._busy_why = ""
        self._quiet_until = 0.0
        self._lock = threading.RLock()
        self._cancel_lock = threading.Lock()
        self._phase = "idle"  # "rehearsing" while a rehearsal runs (only then may it be called off)
        self._target: Optional[str] = None
        self._worker = None  # the forked worker rehearsing (process mode)
        self._flag = [False]  # set: the in-thread rehearsal stops at its next function call (thread mode)
        self._done = threading.Event()  # (the in-flight rehearsal ended)
        self._done.set()
        self.mode = ""  # "process" (a forked worker per rehearsal) or "thread" (when no worker may be forked)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.ready_evt = threading.Event()  # every object seen has a plan (passed or not) on a fresh look
        self._memo: Dict[str, Dict] = {}
        self.priority = ""

    # -- life ---------------------------------------------------------------------------------------------------------
    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="ready-plans", daemon=True)
            self._thread.start()

    def stop(self, join_s: float = 10.0) -> None:
        self._stop.set()
        self.cancel("the session is ending")
        th = self._thread
        if th is not None and th is not threading.current_thread():
            th.join(join_s)

    def _event(self, what: str, **kw) -> None:
        rec = {"t": round(time.time(), 2), "what": what, **kw}
        self.events = (self.events + [rec])[-200:]
        log.info("[voice] ready   %s%s", what, "".join(f" {k}={v}" for k, v in kw.items()))

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            lk = self.look
            return {"state": self.state, "priority": self.priority, "stats": dict(self.stats),
                    "look_age_s": round(time.time() - lk["t"], 1) if lk else None,
                    "plans": {f"{k[0]}{'/ready' if k[1] else ''}": p.receipt() for k, p in self.plans.items()},
                    "skipped": dict(self.skipped),
                    "events": self.events[-60:]}

    # -- the session's signals ----------------------------------------------------------------------------------------
    def enter(self, why: str) -> None:
        """A turn or a tool starts: no new background work until it ends (and QUIET_S after)."""
        with self._lock:
            self._busy += 1
            self._busy_why = why
            self.ready_evt.clear()  # (ready again only once the loop has looked at what this turn / tool changed)

    def exit(self) -> None:
        with self._lock:
            self._busy = max(0, self._busy - 1)
            self._quiet_until = max(self._quiet_until, time.monotonic() + QUIET_S)

    def hold(self, why: str = "the person is speaking", secs: float = QUIET_S) -> None:
        """A sign of the person (speech, an early look for their words): no new work for `secs`."""
        with self._lock:
            self._quiet_until = max(self._quiet_until, time.monotonic() + secs)
            self._busy_why = why

    def busy(self) -> Optional[str]:
        with self._lock:
            if self._busy:
                return f"busy ({self._busy_why})"
            if time.monotonic() < self._quiet_until:
                return f"quiet after {self._busy_why}"
        return None

    def paused(self) -> None:
        """A system PAUSE: the table may be touched while paused -- the ready look and its plans are suspect."""
        with self._lock:
            if self.look is not None:
                self.look["paused"] = True

    def cancel(self, why: str, keep: Optional[str] = None) -> bool:
        """Call off the rehearsal in flight (unless it is for `keep`, an oid): its worker killed (process mode) or the
        thread stopped at its next function call (thread mode). Returns at once; True if one was called off."""
        with self._cancel_lock:
            if self._phase != "rehearsing" or (keep is not None and self._target == keep):
                return False
            wk = self._worker
            if wk is not None:
                try:
                    import signal

                    os.kill(wk.pid, signal.SIGKILL)  # (only the signal: the loop's thread reads the pipe and reaps it)
                except OSError:
                    pass
            self._flag[0] = True
            self._event("called off", item=self._target, why=why)
            return True

    # -- the loop -----------------------------------------------------------------------------------------------------
    def _run(self) -> None:
        self.priority = lower_this_thread()
        self._event("started", priority=self.priority)
        while not self._stop.is_set():
            try:
                why = self.busy() or self.t.ready_idle()
                if why:
                    self.state = f"waiting: {why}"
                    self._stop.wait(POLL_S)
                    continue
                if not self._step():
                    self._stop.wait(POLL_S)
            except ReadyCancelled:
                self.stats["cancelled"] += 1
            except Exception as e:  # noqa: BLE001 -- the background never takes the session down
                log.exception("[voice] ready   background step failed")
                self._event("error", why=f"{type(e).__name__}: {e}"[:200])
                self._stop.wait(2.0)
        self.state = "stopped"

    def _relook_after(self) -> float:
        """The ready look's age (s) past which the loop looks again: the profile's look-age limit less a lead of
        RELOOK_LEAD_X x this session's p95 look time (at least RELOOK_LEAD_MIN_S), so a fresh look is there before the
        old one ages out ($ROPLAY_READY_RELOOK_S: given)."""
        if self.relook_s is not None:
            return float(self.relook_s)
        from roplay.runtime.g2.freshlook import LOOK_MAX_AGE_S

        lead = RELOOK_LEAD_MIN_S
        p = None
        secs = list(getattr(self.t, "look_secs", []) or [])
        if secs:
            from roplay.voice.table_live import p95

            p = p95(secs)
        if p:
            lead = max(lead, RELOOK_LEAD_X * float(p))
        return max(5.0, LOOK_MAX_AGE_S - lead)

    def stale(self, lk: Optional[Dict[str, Any]], max_age: Optional[float] = None) -> Optional[str]:
        """Why the ready look `lk` may not be used (None: it may): none yet, something moved or a PAUSE since, older
        than `max_age` (default: the relook age), or (real) not fresh by freshlook."""
        if lk is None:
            return "no ready look"
        if lk["moves"] != self.t._moves:
            return "something moved since the ready look"
        if lk.get("paused"):
            return "the system was paused since the ready look"
        age = time.time() - lk["t"]
        lim = self._relook_after() if max_age is None else max_age
        if age > lim:
            return f"the ready look is {age:.0f} s old (> {lim:.0f} s)"
        if self.t.real and lk.get("scene"):
            from roplay.runtime.g2.freshlook import check_look

            v = check_look(lk["scene"])
            if not v["ok"]:
                return f"not fresh: {v['why']}"
        return None

    def _step(self) -> bool:
        """One piece of background work (a look, or one rehearsal). False: nothing to do."""
        why = self.stale(self.look)
        if why:
            if self.look is not None and not self._only_old(self.look):
                self._drop_look(why)  # (only aged: its plans stay, for the new look to confirm or drop)
            return self._take_look()
        job = self._next_job()
        if job is None:
            if self.state != "ready":
                self._event("ready", plans=sum(p.ok for p in self.plans.values()), failed=sum(not p.ok for p in self.plans.values()),
                            skipped=len(self.skipped))
            self.state = "ready"
            self.ready_evt.set()
            return False
        self.state = f"rehearsing {job[0]} ({job[1]!r}{', ending at a ready pose' if job[2] else ''})"
        self._plan(*job)
        return True

    def _only_old(self, lk: Dict[str, Any]) -> bool:
        """The ready look is stale only by its age (nothing moved, no PAUSE, after the last motion): its plans may still
        be confirmed on a new look."""
        if lk["moves"] != self.t._moves or lk.get("paused"):
            return False
        if self.t.real and lk.get("scene"):
            from roplay.runtime.g2.freshlook import check_look

            return bool(check_look(lk["scene"], max_age_s=float("inf"))["ok"])
        return True

    def _drop_look(self, why: str) -> None:
        with self._lock:
            n = len(self.plans)
            self.look, self.plans, self.skipped = None, {}, {}
            self.ready_evt.clear()
            self._memo.clear()
        self.stats["dropped"] += n
        self._event("look dropped", why=why, plans=n)

    def _take_look(self) -> bool:
        """A new ready look: one frame, the candidate words named on it, the plans of the last look confirmed on it."""
        t = self.t
        moves0 = t._moves
        if not t._eyes_lock.acquire(blocking=False):  # a look is running (the person's, an early one): not now
            return False
        t0 = time.time()
        try:
            self.state = "looking"
            if t.real:
                t._settle()
            kept = t.eyes.capture()
        finally:
            t._eyes_lock.release()
        secs = time.time() - t0
        self.stats["looks"] += 1
        self.stats["look_s"] += secs
        if t._moves != moves0 or self.busy() or t.ready_idle():
            self._event("look discarded", why="the session got busy while it was taken")
            return True
        words = list(t.ready_words())
        phrases = list(dict.fromkeys(t._phrase(w) for w in words))
        hits = t.eyes.find_kept(phrases, kept)
        objects: Dict[str, List[str]] = {}
        bins = {o.oid for o in kept["ov"].objects if o.label == "bin"} if "ov" in kept else set()
        for ph in phrases:
            oids = hits.get(ph) or []
            if len(oids) == 1 and oids[0] not in bins:
                objects.setdefault(oids[0], []).append(ph)
        pose = {o.oid: (float(o.pose[0]), float(o.pose[1])) for o in kept["ov"].objects} if "ov" in kept else {}
        order = sorted(objects, key=lambda o: math.hypot(*pose.get(o, (9.0, 9.0))))  # nearest first: the cheapest
        new = {"kept": kept, "id": kept.get("id"), "t": float(kept["t0"]), "moves": moves0, "objects": objects,
               "order": order, "named": {}, "paused": False, "scene": None}
        # the last look's plans, confirmed on this one (their phrase named on it, their things where they were)
        old = dict(self.plans) if self.look is not None else {}
        kept_plans: Dict[Tuple[str, bool], ReadyPlan] = {}
        for key, p in old.items():
            res = t.eyes.look_kept(p.phrase, kept)
            new["named"][p.phrase] = res
            if res.kind != "chosen" or not res.scene:
                self._event("plan dropped", item=p.oid, why=f"{p.phrase!r} is {res.kind} on the new look")
                continue
            from roplay.sim.tabletop import load

            w = None if res.chosen == p.oid else f"{p.phrase!r} names {res.chosen} now"
            w = w or scene_diff(p.meas, load(res.scene), path=p.path, near_m=p.near_m, item=p.oid)
            if w:
                self._event("plan dropped", item=p.oid, why=w)
                continue
            p.confirmed.append(str(new["id"]))
            kept_plans[key] = p
            self.stats["confirmed"] += 1
        if any(r.scene for r in new["named"].values()):
            new["scene"] = next(r.scene for r in new["named"].values() if r.scene)
        with self._lock:
            self.look, self.plans, self.skipped = new, kept_plans, {}
            self.ready_evt.clear()
        self._event("look", secs=round(secs, 2), objects=len(objects), words=len(phrases), kept_plans=len(kept_plans))
        return True

    def endings(self) -> Tuple[bool, ...]:
        """The plans each item gets: ending at the start pose (a request of one item: rehearsed first for every item),
        then -- when the session waits at a ready pose between an order's items -- ending at a ready pose (the first
        item of an order with more to come: the next item's rehearsal starts where today's would)."""
        sk = self.t.skills
        return (False, True) if getattr(sk, "use_ready", False) and getattr(sk, "home_pose", None) else (False,)

    def _next_job(self) -> Optional[Tuple[str, str, bool]]:
        lk = self.look
        if lk is None:
            return None
        for ready in self.endings():
            for oid in lk["order"]:
                if (oid, ready) not in self.plans and oid not in self.skipped:
                    return oid, lk["objects"][oid][0], ready
        return None

    def _named(self, lk: Dict[str, Any], phrase: str):
        res = lk["named"].get(phrase)
        if res is None:
            res = self.t.eyes.look_kept(phrase, lk["kept"])
            lk["named"][phrase] = res
            if lk.get("scene") is None and res.scene:
                lk["scene"] = res.scene
        return res

    def _plan(self, oid: str, phrase: str, ready: bool = False) -> None:
        """Rehearse a pick of `oid` (named by `phrase`) on the ready look, from the robot's joints now, ending at the
        start pose or (`ready`) at a ready pose by the table."""
        t, sk = self.t, self.t.skills
        lk = self.look
        res = self._named(lk, phrase)
        if res.kind != "chosen" or res.chosen != oid or not res.scene:
            self.skipped[oid] = f"{phrase!r} is {res.kind} ({res.chosen}) on the ready look"
            return
        rec: Dict[str, Any] = {}
        t._closer_look(res, phrase, rec)  # (the real arm, as the look step does: a closer look when the spread needs it)
        from roplay.sim.tabletop import load

        meas = load(res.scene)
        if not any(i.name == oid for i in meas.items):
            self.skipped[oid] = f"{oid} isn't an item of the look (set aside by the eyes)"
            return
        names = list(sk.P.joints)
        joints = dict(zip(names, t.robot.joint_positions(names), strict=True))
        if self.stale(lk) or self.busy() or t.ready_idle():
            return
        fp = fingerprint(sk)
        memo = self._memo.setdefault(str(lk["id"]), {})
        t0 = time.perf_counter()
        word = phrase
        got = self._rehearse(lambda: sk.plan_ahead(meas, oid, joints, memo=memo, ready=ready), oid)
        secs = time.perf_counter() - t0
        self.stats["rehearsals"] += 1
        self.stats["rehearse_s"] += secs
        if got is None:  # called off (or its worker died): nothing kept
            self.stats["cancelled"] += 1
            return
        inp, result = got
        if self.look is not lk or self.stale(lk, max_age=float("inf")) is not None:
            self._event("plan discarded", item=oid, why="the look went stale while it rehearsed")
            return
        out = result[0] or {}
        path, step = path_geoms(out.get("traj"), getattr(t.robot, "m", None)) if out.get("ok") else (None, 0.0)
        it = next(i for i in meas.items if i.name == oid)
        gap = float((out.get("gap") or {}).get("gap_m") or 0.0)
        near = gap + _item_half(it) + MOVED_TOL_M + step
        p = ReadyPlan(word=word, phrase=phrase, oid=oid, look_id=str(lk["id"]), look_t=float(lk["t"]),
                      scene_path=res.scene, meas=meas, inputs=inp, result=result, fp=fp, rehearse_s=secs, path=path,
                      near_m=near)
        with self._lock:
            self.plans[(oid, bool(ready))] = p
        self._event("planned", item=oid, phrase=phrase, ends="ready pose" if ready else "start", ok=p.ok,
                    secs=round(secs, 2),
                    why=None if p.ok else str(out.get("why"))[:160])

    def _rehearse(self, fn: Callable[[], Any], oid: str) -> Optional[Any]:
        """fn() (a plan_ahead) where it can be called off: in a forked worker at background priority (process mode:
        rehearse_par.Worker, killed on a call-off; one at a time, and the worker forks none of its own), else in this
        thread (thread mode: stopped at its next function call; this thread forks no workers). None: called off."""
        from roplay.sim import rehearse_par as rp

        with self._cancel_lock:
            self._phase, self._target = "rehearsing", oid
            self._flag[0] = False
            self._done.clear()
        try:
            wk = rp.Worker.fork(_nice_child(fn), tag=("ready", oid))
            if wk is not None:
                self.mode = "process"
                with self._cancel_lock:
                    self._worker = wk
                    if self._flag[0]:  # (called off while it forked)
                        wk.kill()
                got = wk.result(timeout=rp.WAIT_MAX_S)
                if got is rp._MISSING:
                    if not self._flag[0]:  # (not called off: the worker failed -- say so, don't try it again here)
                        self.skipped[oid] = f"the background worker failed: {(rp.ERRORS or ['?'])[-1]}"[:200]
                        self._event("worker failed", item=oid, why=self.skipped[oid])
                    return None
                return got
            self.mode = "thread"
            rp.no_fork_in_this_thread(True)
            try:
                return run_cancellable(fn, self._flag)
            except ReadyCancelled:
                return None
            finally:
                rp.no_fork_in_this_thread(False)
        finally:
            with self._cancel_lock:
                self._phase, self._target, self._worker = "idle", None, None
                self._flag[0] = False
            self._done.set()

    # -- the session's look step -----------------------------------------------------------------------------------------
    def _usable(self, oid: str, res) -> Tuple[List[ReadyPlan], Optional[str]]:
        """The passed plans of `oid` (each ending) whose table is unchanged on the look `res`, and why there are none."""
        from roplay.sim.tabletop import load

        with self._lock:
            have = [p for e in (False, True) if (p := self.plans.get((oid, e))) is not None]
        if not have:
            return [], f"{oid} has no ready plan yet" + (f" ({self.skipped[oid]})" if oid in self.skipped else "")
        ok = [p for p in have if p.ok]
        if not ok:
            return [], "its ready rehearsal didn't pass: rehearsing it again"
        now = load(res.scene)
        out, why = [], None
        for p in ok:
            w = scene_diff(p.meas, now, path=p.path, near_m=p.near_m, item=oid)
            if w is None:
                out.append(p)
            else:
                why = f"the table changed: {w}"
        return out, (None if out else why)

    def claim(self, word: str) -> Tuple[Optional[Any], Optional[List[ReadyPlan]], Dict[str, Any]]:
        """(the look named for `word`, its ready plans -- each ending that passed, for the pick to choose from --, a
        record) when the item the words name has a ready plan that may be used now (the look fresh by the profile's
        limit, nothing moved, the scene as rehearsed); else (None, None, record with `why_not`): the look step takes
        its own look, as before."""
        t = self.t
        rec: Dict[str, Any] = {"word": word}
        from roplay.runtime.g2.freshlook import LOOK_MAX_AGE_S

        lk = self.look
        why = self.stale(lk, max_age=LOOK_MAX_AGE_S)
        res = None
        if why is None:
            phrase = t._phrase(word)
            with t._eyes_lock:
                res = self._named(lk, phrase)
            if res.kind != "chosen" or not res.chosen or not res.scene:
                why = f"on the ready look {phrase!r} is {res.kind}"
        plans: List[ReadyPlan] = []
        if why is None:
            oid = res.chosen
            rec["item"] = oid
            plans, why = self._usable(oid, res)
            if not plans and self._target == oid:  # being rehearsed now: sooner than a new rehearsal would be
                t_w = time.time()
                self._done.wait(WAIT_INFLIGHT_S)
                rec["waited_s"] = round(time.time() - t_w, 2)
                plans, why = self._usable(oid, res)
            self.cancel("the person asked for an item")  # (whatever else it was doing: the arm moves next)
        if why is not None:
            rec["why_not"] = why
            self.stats["not_claimed"] += 1
            self._event("not claimed", word=word, why=why)
            return None, None, rec
        with self._lock:
            for e in (False, True):
                self.plans.pop((plans[0].oid, e), None)  # used once: the arm moves next
        self.stats["claimed"] += 1
        rec.update(used=True, endings=["ready pose" if p.inputs.get("ready") else "start" for p in plans],
                   **plans[0].receipt())
        self._event("claimed", word=word, item=plans[0].oid, look_age_s=rec["look_age_s"], plans=len(plans))
        return res, plans, rec

    def words_clear(self, words: Sequence[str]) -> Optional[str]:
        """D8 (the read-back said as the arm starts): why not (None: go) -- every word names exactly one thing on the
        fresh ready look (none / several: the read-back asks first), and the first one's pick has a ready plan that
        passed on a table unchanged since. Nothing is claimed here (the look step claims it)."""
        from roplay.runtime.g2.freshlook import LOOK_MAX_AGE_S

        lk = self.look
        why = self.stale(lk, max_age=LOOK_MAX_AGE_S)
        if why or not words:
            return why or "nothing ordered"
        first = None
        for w in words:
            phrase = self.t._phrase(w)
            with self.t._eyes_lock:
                res = self._named(lk, phrase)
            if res.kind != "chosen" or not res.chosen:
                return f"{phrase!r} is {res.kind} on the table"
            first = first or res
        plans, why = self._usable(first.chosen, first)
        return None if plans else f"the first item's pick isn't ready ({why})"

    def wait_ready(self, timeout: float, endings: Optional[Sequence[bool]] = None) -> bool:
        """Until every object on a fresh ready look has a plan (or `timeout` s): the bench's idle wait. `endings`: only
        these (e.g. (False,): ending at the start pose, all a request of one item can use); None: every one."""
        if endings is None:
            return self.ready_evt.wait(timeout)
        t_end = time.time() + timeout
        while time.time() < t_end:
            lk = self.look
            if lk is not None and self.busy() is None and self.stale(lk) is None and not any(
                    (oid, e) not in self.plans and oid not in self.skipped for e in endings for oid in lk["order"]):
                return True
            if self.ready_evt.is_set():
                return True
            time.sleep(0.2)
        return False
