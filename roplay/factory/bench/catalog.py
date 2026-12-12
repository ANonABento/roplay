"""What the bench offers: the registered skills (every registry folder), the scenes and start poses, the speed classes.

**Skills.** Each registry folder is a source: the repo's own (`configs/skill_manifests`, id `repo/<name>`), the gesture
registries under the gesture data folder (`registry`, `registry_transit`, ...: one per speed class a gesture job was
timed under; ids `gestures/<name>`, `gestures_transit/<name>`), and any folder named in $ROPLAY_BENCH_REGISTRIES
(`label=path` pairs separated by the path separator; tests and fixtures). A manifest that does not load is listed with
its error; it does not hide the others.

The bench runs two kinds: a **gesture** (roplay.factory.gesture.skill) and a planned **action**
(roplay.factory.planner.skill). Any other skill (a learned policy) is listed and marked not runnable here.

**Scenes** are data from where they live: a gesture plays in a gesture world (roplay.factory.gesture.worlds.WORLDS,
from a start pose in STARTS; `open` is the empty space); an action runs on a factory table kind
(roplay.factory.tables.TABLE_KINDS, a seed). Either may run in the **detected** space instead: an eyes look from the
console's data folder (<data>/eyes/<stamp>/scene.yaml, the scene the console's world view shows and a session's
rehearsal is built from), from the joints the robot had when it looked.

**Speed** (gestures): a tape is timed under one speed class (roplay.factory.gesture.speeds) and plays at one time
scale (x slower than the person's clip). Replayed `f` times slower, every joint speed drops by f, every
acceleration by f^2, every link-point speed by f: `speed_info` gives the tape's peaks at its own timing and every
class's caps for its joints, so the page can show what binds at any time scale without a run.
"""

from __future__ import annotations

import functools
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import yaml

from roplay.factory.bench.spec import declared_params

GESTURE, ACTION, OTHER = "gesture", "action", "other"
ENV_REGISTRIES = "ROPLAY_BENCH_REGISTRIES"
REPO_SOURCE = "repo"
GESTURE_SOURCE = "gestures"  # + "_<class>" for registry_<class>
GESTURE_REGISTRY = "registry"  # the gesture data folder's registry folders: registry, registry_<class>
RATE_SCOPE_CHARS = 400  # a gate rate's scope line, as listed
LOOKS_LISTED = 12  # the newest eyes looks offered as the detected scene
EYES = "eyes"  # the looks' folder in the console's data folder (the console's own looks_dir)


@dataclass(frozen=True)
class Source:
    label: str
    path: Path


def gesture_data() -> Path:
    from roplay.factory.gesture.video import DATA

    return Path(DATA)


def sources() -> List[Source]:
    """Every registry folder the bench reads, in the order listed (module doc)."""
    from roplay.skills.registry import MANIFEST_DIR

    out = [Source(REPO_SOURCE, Path(MANIFEST_DIR))]
    g = gesture_data()
    for d in sorted(g.glob(GESTURE_REGISTRY + "*")) if g.is_dir() else []:
        if d.is_dir():
            out.append(Source(GESTURE_SOURCE + d.name[len(GESTURE_REGISTRY):], d))
    for pair in filter(None, os.environ.get(ENV_REGISTRIES, "").split(os.pathsep)):
        label, _, path = pair.partition("=")
        if label and path:
            out.append(Source(label.strip(), Path(path).expanduser()))
    return out


def group_of(kind: str, manifest_kind: str) -> str:
    """The list's groups: gestures, planned actions, learned actions (a policy), other code skills."""
    return {GESTURE: "gestures", ACTION: "planned actions"}.get(kind) or (
        "learned actions" if manifest_kind == "policy" else "other skills")


def kind_of(entry: str) -> str:
    from roplay.factory.gesture.skill import ENTRY as GESTURE_ENTRY
    from roplay.factory.planner.skill import ENTRY as PLANNER_ENTRY

    return GESTURE if entry == GESTURE_ENTRY else ACTION if entry == PLANNER_ENTRY else OTHER


def _row(src: Source, path: Path) -> Dict[str, Any]:
    """One manifest file as the bench lists it."""
    from roplay.factory.planner.skill import PROFILE
    from roplay.skills.manifest import ManifestError, parse_manifest

    sid = f"{src.label}/{path.stem}"
    base = {"id": sid, "name": path.stem, "source": src.label, "file": str(path)}
    try:
        raw = path.read_bytes()
        data = yaml.safe_load(raw)
        m = parse_manifest(data, str(path))
    except (OSError, yaml.YAMLError, ManifestError) as e:
        return {**base, "kind": OTHER, "runnable": False, "error": str(e)[:400]}
    kind = kind_of(m.entry)
    ver = m.verified_on(PROFILE)
    declared, problems = declared_params(data)
    p = m.params
    # what the gate measured in the twin (the register stage writes its rates; a registered skill passed it)
    rates = [{"successes": r.successes, "n": r.n, "scope": (r.scope or "")[:RATE_SCOPE_CHARS],
              "by_category": dict(r.by_category)} for r in (ver.twin_eval if ver else [])]
    row = {**base, "name": m.name, "kind": kind, "group": group_of(kind, m.kind), "summary": m.summary,
           "manifest_kind": m.kind, "action": m.action, "made": m.provenance.made,
           "registered_at": path.stat().st_mtime, "guards": list(m.safety.guards),
           "version": m.version, "rates": rates, "verified_note": ver.note if ver else None,
           "runnable": kind in (GESTURE, ACTION), "why_not": None if kind != OTHER else
           f"a {m.kind} skill ({m.entry}): the bench runs gestures and planned actions only",
           "real_ok": bool(ver and ver.real_ok), "safety_mode": m.safety.mode, "job": m.provenance.job,
           "args": [{"name": a.name, "kind": a.kind} for a in m.args], "needs_hand": m.needs.hand,
           "params": {k: v.model_dump() for k, v in declared.items()}, "param_problems": problems,
           "digest": hashlib.sha256(raw).hexdigest()[:16], "error": None}
    if kind == GESTURE:
        row.update(parts=list(p.get("parts") or []), duration_s=p.get("duration_s"), time_scale=p.get("time_scale"),
                   binding=p.get("binding"), speed=dict(p.get("speed") or {}), min_scale=p.get("min_scale"),
                   saved_speed_rad_s=saved_speed(dict(p.get("speed") or {})))
    elif kind == ACTION:
        row.update(task=p.get("task"))
    return row


def skills() -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for src in sources():
        for path in sorted(src.path.glob("*.yaml")) if src.path.is_dir() else []:
            if not path.name.startswith("_"):
                out.append(_row(src, path))
    return out


class UnknownSkill(KeyError):
    pass


def find(skill_id: str) -> Tuple[Dict[str, Any], Any, bytes]:
    """(the catalog row, the parsed manifest, the file's bytes) of a skill id; UnknownSkill when there is none."""
    from roplay.skills.manifest import parse_manifest

    label, _, name = skill_id.partition("/")
    src = next((s for s in sources() if s.label == label), None)
    path = src.path / f"{name}.yaml" if src is not None and name and "/" not in name and not name.startswith(".") else None
    if path is None or not path.is_file():
        raise UnknownSkill(f"no skill {skill_id!r} in the bench's registries")
    raw = path.read_bytes()
    row = _row(src, path)
    if row.get("error"):
        raise UnknownSkill(f"{skill_id}: {row['error']}")
    return row, parse_manifest(yaml.safe_load(raw), str(path)), raw


# --- scenes ---------------------------------------------------------------------------------------------------
def scenes(data: Optional[str] = None) -> Dict[str, Any]:
    """The scenes per kind of skill (made as data), the eyes looks (the detected scene), the start poses a gesture may
    start from, and which scene is the empty one."""
    from roplay.factory.gesture import worlds as W
    from roplay.factory.tables import TABLE_KINDS

    return {
        "empty": W.GENERATION_WORLDS[0], "looks": looks(data),
        GESTURE: [{"id": w.name, "summary": w.summary, "starts": list(w.starts), "constrained": w.constrained}
                  for w in W.WORLDS.values()],
        ACTION: [{"id": k.name, "summary": k.summary, "required": k.required} for k in TABLE_KINDS.values()],
        "starts": [{"id": s.name, "summary": s.summary} for s in W.STARTS.values()],
        "default_start": W.REFERENCE,
    }


# --- the detected scene: the eyes' looks --------------------------------------------------------------------------
def look_file(data: Optional[str], stamp: str) -> Path:
    """<data>/eyes/<stamp>/scene.yaml: what the eyes fitted (table, bin, items, obstacles), in the robot's floor frame,
    the file the console's world view shows as the twin (v3.py look_meta) and a session's rehearsal is built from."""
    import re

    if not data or not re.match(r"^\d{8}_\d{6}$", stamp or ""):
        raise UnknownSkill(f"no eyes look {stamp!r} (no console data folder)" if not data else f"bad look stamp {stamp!r}")
    p = Path(data).expanduser() / EYES / stamp / "scene.yaml"
    if not p.is_file():
        raise UnknownSkill(f"no eyes look {stamp} under {Path(data) / EYES}")
    return p


def load_look(data: Optional[str], stamp: str):
    """(the look's TabletopMeas, the robot's joints when it looked, or None when the look did not record them)."""
    from roplay.sim.tabletop import load

    meas = load(look_file(data, stamp))
    joints = next((dict(v.joints) for v in meas.views if v.joints), None)
    return meas, joints


def looks(data: Optional[str]) -> List[Dict[str, Any]]:
    """The newest eyes looks in the console's data folder (newest first): what each holds, in brief."""
    if not data:
        return []
    d = Path(data).expanduser() / EYES
    out = []
    for p in sorted(d.glob("*/scene.yaml"), reverse=True)[:LOOKS_LISTED] if d.is_dir() else []:
        try:
            s = yaml.safe_load(p.read_text()) or {}
            head = p.read_text().split("\n", 1)[0].lstrip("# ").strip()
        except (OSError, yaml.YAMLError) as e:
            out.append({"stamp": p.parent.name, "error": str(e)[:200]})
            continue
        out.append({"stamp": p.parent.name, "items": [i.get("name") for i in s.get("items") or []],
                    "obstacles": len(s.get("obstacles") or []), "table": bool(s.get("table")),
                    "joints": any(v.get("joints") for v in s.get("views") or []), "said": head[:160]})
    return out


# --- speed ----------------------------------------------------------------------------------------------------
def class_caps(profile, joints: List[str]) -> List[Dict[str, Any]]:
    """Every speed class's caps for a tape of `joints`: per-joint planned speed (rad/s), acceleration (rad/s^2, None:
    not limited), link-point speed (m/s, None: not limited), the speed the robot refuses above, where each comes from."""
    import numpy as np

    from roplay.factory.gesture import speeds
    from roplay.factory.gesture.timing import acc_of

    out = []
    for name in speeds.names(profile):
        try:
            c, where = speeds.caps(profile, name, joints)
        except ValueError as e:
            out.append({"name": name, "error": str(e)})
            continue
        vel = np.broadcast_to(np.asarray(c.vel, float), (len(joints),))
        a = acc_of(c)
        acc = None if a is None else float(a) if a.ndim == 0 else [round(float(x), 4) for x in a]
        out.append({"name": name, "vel": [round(float(v), 4) for v in vel], "acc": acc, "link": c.link,
                    "refused_above": round(float(c.cap), 4), "where": where, "robot": name == speeds.NEAR})
    return out


def played_knots(params: Mapping[str, Any]):
    """The knots of a gesture's stored tape that its skill may play (roplay.factory.gesture.skill, `span` and the
    forms), as it plays them (from rest to rest: timing.ease_part): the main phase when it leaves part of the
    person's clip out (`cuts_clip`), else the whole tape (its "from its reference pose" form plays the two holds
    too)."""
    from roplay.factory.gesture.skill import GestureParams, cuts_clip, played_span
    from roplay.factory.gesture.timing import decode, ease_part

    knots = decode(params["knots"])
    p = GestureParams.model_validate(params)
    if not cuts_clip(p):
        return knots
    return ease_part(knots, p.tape_hz, *played_span(p, len(knots)))[0]


@functools.lru_cache(maxsize=1)
def _link_measure():
    """(the robot's link-point measure, roplay.robot.speed_cap.LinkSpeed with the profile's arms; the twin's qpos at
    the tape's reference pose): what the robot's checks measure a tape's link-point speed with."""
    import numpy as np

    from roplay.factory.gesture import worlds as W
    from roplay.robot.speed_cap import LinkSpeed

    twin = W.build(W.RETARGET_WORLD, W.REFERENCE)
    return LinkSpeed.for_profile(twin.m, _profile()), np.array(twin.d.qpos)


def link_peak(params: Mapping[str, Any], Q, dt: float, start: Optional[Mapping[str, float]] = None) -> Optional[float]:
    """The top link-point speed (m/s) of servo targets Q (rows of the tape's joints, the first the pose they start
    from, one per `dt`) by the one measure the robot checks with (`_link_measure`): as the tape was made (from its
    reference pose) and, given the robot's joints `start`, as the skill plays it "from here" (the torso's and the head's columns
    shifted by where they are: roplay.factory.gesture.skill.GestureSkill.clips). None when the twin has no such
    joints (a test's made-up tape)."""
    import numpy as np

    from roplay.factory.gesture.timing import decode

    names = list(params["joints"])
    try:
        ls, qpos = _link_measure()
        top = float(np.max(ls.path_steps(names, Q, qpos), initial=0.0))
        if start:
            P = _profile()
            rel = [k for k, j in enumerate(names) if any(j in g for g in P.groups.values()) and j in start]
            if rel:
                ref = decode(params["knots"])[0]
                Qh = np.array(Q, float)
                Qh[:, rel] += np.array([float(start[names[k]]) for k in rel]) - ref[rel]
                top = max(top, float(np.max(ls.path_steps(names, Qh, qpos), initial=0.0)))
    except (KeyError, ValueError):
        return None
    return top / dt


def tape_peaks(params: Mapping[str, Any], dt: float, start: Optional[Mapping[str, float]] = None) -> Dict[str, Any]:
    """The peaks of what a gesture's skill plays of its tape (`played_knots`) at the tape's own timing: per joint
    speed (rad/s), the top acceleration (rad/s^2) and per joint (`acc_joint`), the top link-point speed (m/s): the
    larger of the manifest's `speed` (measured on the twin over the whole tape when it was made) and the tape measured
    now by the one measure the robot's checks use (`link_peak`; `start`: the robot's joints, for the "from here"
    form). Robot 12-12: `thinking`'s stored 0.92 m/s was measured in the world only; relative to its moving torso a
    hand reached 1.153 m/s and the player refused it. None if neither is known."""
    import numpy as np

    from roplay.factory.gesture.timing import servo_samples

    knots = played_knots(params)
    Q = servo_samples(knots, float(params["tape_hz"]), dt)
    full = np.vstack([knots[:1], Q])
    V = np.diff(full, axis=0) / dt
    A = np.diff(np.vstack([np.zeros((1, V.shape[1])), V, np.zeros((1, V.shape[1]))]), axis=0) / dt
    stored = (params.get("speed") or {}).get("link_speed_m_s")
    measured = link_peak(params, full, dt, start)
    links = [float(x) for x in (stored, measured) if x is not None]
    return {"vel": [round(float(v), 5) for v in np.abs(V).max(axis=0)], "acc": round(float(np.abs(A).max()), 4),
            "acc_joint": [round(float(a), 4) for a in np.abs(A).max(axis=0)], "link": max(links) if links else None}


def person_floor(params: Mapping[str, Any]) -> float:
    """The smallest factor a gesture's stored tape may be played faster by (f < 1 is faster) and still show no moment
    of the person's clip faster than the person did it: the fastest pace, relative to the person, of the part the
    skill plays (`played_span`), from the tape's clock (the person's time per knot; without one, its time scale).
    (A clip span that leaves cycles out has a jump of the clock inside it: its floor comes out high, so such an old
    tape is played slower than it might be, never faster than the person.)"""
    import numpy as np

    from roplay.factory.gesture.skill import GestureParams, clock_of, played_span

    p = GestureParams.model_validate(params)
    clock = clock_of(p)
    if clock is None or len(clock) < 2:
        return 1.0 / float(p.time_scale)
    a, b = played_span(p, len(clock))
    rate = np.diff(clock[a:b + 1]) * float(p.tape_hz)  # the person's seconds per robot second, per knot step
    fastest = float(rate.max()) if len(rate) else 0.0
    return fastest if fastest > 0 else 1.0 / float(p.time_scale)


def acc_ratio(peaks: Mapping[str, Any], acc) -> float:
    """The tape's acceleration over a class's limit (its peaks at the tape's own timing, `tape_peaks`): the limit is
    one number for every joint, or one per joint (against the tape's `acc_joint`); 0 for no limit."""
    if isinstance(acc, (list, tuple)):
        return max((a / c for a, c in zip(peaks["acc_joint"], acc)), default=0.0)
    return peaks["acc"] / acc if acc else 0.0


def min_factor(peaks: Mapping[str, Any], cls: Mapping[str, Any]) -> Tuple[float, Dict[str, float]]:
    """(the smallest slow-down factor f of the tape that holds class `cls`'s caps, the factor each limit asks for).
    The class's acceleration is one number for every joint, or one per joint (against the tape's `acc_joint`)."""
    asks = {"speed": max(v / c for v, c in zip(peaks["vel"], cls["vel"])) if peaks["vel"] else 0.0,
            "acc": acc_ratio(peaks, cls.get("acc")) ** 0.5,
            "link": peaks["link"] / cls["link"] if cls.get("link") and peaks.get("link") is not None else 0.0}
    return max(asks.values()), asks


@functools.lru_cache(maxsize=1)
def _profile():
    from roplay.embodiment.profile import load_profile
    from roplay.factory.planner.skill import PROFILE

    return load_profile(PROFILE)


def saved_speed(speed: Mapping[str, Any], profile=None) -> Optional[float]:
    """The one joint speed (rad/s) a stored tape was timed at: its own (`speeds.SPEED_KEY`), else its class's cap
    (near: the NEAR cap; a profile class: its speed). None for a class with no one speed (vendor: per joint)."""
    from roplay.embodiment.profile import SPEED_CLASSES
    from roplay.factory.gesture import speeds
    from roplay.robot.speed_policy import near_cap

    if speed.get(speeds.SPEED_KEY):
        return float(speed[speeds.SPEED_KEY])
    P = profile or _profile()
    klass = speed.get("class", speeds.NEAR)
    if klass == speeds.NEAR:
        return float(near_cap(P))
    if klass in SPEED_CLASSES and P.speed_classes is not None:
        return float(P.speed_classes.get(klass).vel_rad_s)
    if klass == speeds.ENVELOPE and P.gesture_envelope is not None:
        return float(speeds.envelope_top(P))
    if klass == speeds.VENDOR_LIMITS and P.gesture_envelope is not None:
        return float(speeds.vendor_limits_top(P))
    return None


def speed_scale(profile=None) -> Dict[str, Any]:
    """What the console's one speed slider offers, all from the profile and the code: from the slowest speed class
    to the code's hard ceiling, the NEAR cap marked (the speed measured safe on the robot today), the rule's points
    (acceleration and link-point limit at each, speeds.rule_points), the planners' share of a joint cap and of a link
    limit, and the stop tests the profile records."""
    from roplay.embodiment.profile import HARD_CEILING_RAD_S, SPEED_CLASSES
    from roplay.factory.gesture import speeds
    from roplay.motion.ik import _vel_margin
    from roplay.robot.speed_cap import LINK_SHARE
    from roplay.robot.speed_policy import near_cap

    P = profile or _profile()
    robot = float(near_cap(P))
    classes = [float(P.speed_classes.get(c).vel_rad_s) for c in SPEED_CLASSES] if P.speed_classes is not None else []
    return {"min": min([robot, *classes]), "max": float(HARD_CEILING_RAD_S), "robot": robot,
            "points": speeds.rule_points(P), "margin": float(_vel_margin()), "link_share": float(LINK_SHARE),
            "measured_stops": [list(x) for x in P.speed_caps.measured_stops]}


def speed_info(row: Mapping[str, Any], manifest) -> Dict[str, Any]:
    """For a gesture: its tape's peaks and timing, the speed it was saved at, the twin's own per-joint ceilings it
    was timed under, and per class the time scale it would play at as fast as the class allows and which limit
    binds there (module doc). The page works out any other speed with `speed_scale`'s rule. `duration_s` is what the
    skill plays of the tape (`played_knots`) at its saved timing; the ways in and out are planned per run."""
    from roplay.factory.gesture.skill import GestureParams, played_span
    from roplay.factory.gesture.timing import decode, ease_part

    P = _profile()
    p = manifest.params
    dt = 1.0 / float(P.control.joint_servo_rate_hz)
    peaks = tape_peaks(p, dt)
    classes = class_caps(P, list(p["joints"]))
    for c in classes:
        if "error" not in c:
            f, asks = min_factor(peaks, c)
            c["fastest_time_scale"] = round(float(p["time_scale"]) * f, 3)
            c["binds"] = max(asks, key=asks.get) if f > 0 else "none"
            c["asks"] = {k: round(v, 4) for k, v in asks.items()}
    sp = dict(p.get("speed") or {})
    gp = GestureParams.model_validate(p)
    knots = decode(p["knots"])
    played_s = round((len(ease_part(knots, gp.tape_hz, *played_span(gp, len(knots)))[0]) - 1) / gp.tape_hz, 2)
    return {"joints": list(p["joints"]), "peaks": peaks, "time_scale": float(p["time_scale"]),
            "duration_s": played_s, "tape_duration_s": float(p["duration_s"]),
            "span": gp.span, "tape_class": sp.get("class", "near"),
            "saved_speed_rad_s": saved_speed(sp, P), "track_limit_rad_s": dict(sp.get("track_limit_rad_s") or {}),
            "classes": classes, "robot_class": next((c["name"] for c in classes if c.get("robot")), None)}


def skill_detail(skill_id: str) -> Dict[str, Any]:
    row, m, _ = find(skill_id)
    out = dict(row)
    if row["kind"] == GESTURE:
        out["speed_info"] = speed_info(row, m)
    return out


# --- a saved tape, as it was stored (no twin) -----------------------------------------------------------------------
TAPE_FPS = 20.0  # frames per second of the tape's own clock (as a twin run's, roplay.factory.bench.run.FPS)
TAPE_DIGITS = 4


def tape(skill_id: str) -> Dict[str, Any]:
    """A gesture's saved tape as frames for the page, as its skill commands it from its reference pose in the empty
    space at the speed it was saved at: the way in, the span it plays (`played_knots`), the way out back to that
    pose (roplay.factory.gesture.skill.GestureSkill.fit, kinematic: the servo targets, sampled at TAPE_FPS; no
    physics), every other joint at the tape's neutral pose (the demo stance). `times` mark the three like a run's.
    A receipt's numbers (fit, clearance, the guard) come only from a twin run."""
    import numpy as np

    from roplay.factory.bench.run import retimed
    from roplay.factory.gesture import speeds
    from roplay.factory.gesture import worlds as W
    from roplay.factory.gesture.skill import GestureSkill

    row, m, _ = find(skill_id)
    if row["kind"] != GESTURE:
        raise UnknownSkill(f"no skill {skill_id!r} with a stored tape (it is a {row['kind']})")
    p = m.params
    sp = dict(p.get("speed") or {})
    at = sp.get(speeds.SPEED_KEY)
    m2, _, profile = retimed(m, str(sp.get("class", speeds.NEAR)), float(p["time_scale"]), float(at) if at else None)
    r = W.build(W.GENERATION_WORLDS[0], W.REFERENCE, 0, profile)
    sk = GestureSkill(m2)
    cur = np.array(r.commanded_positions(sk.names), float)
    run, _ = sk.fit(r, cur, cur.copy())
    dt = 1.0 / float(r.profile.control.joint_servo_rate_hz)
    if run is None:  # (not clear even in the empty space: the span alone, as stored)
        from roplay.factory.gesture.timing import servo_samples

        parts = [np.zeros((0, len(sk.names))), servo_samples(played_knots(p), float(p["tape_hz"]), dt), np.zeros((0, len(sk.names)))]
    else:
        parts = [run["lead"], run["Q"], run["out"]]
    T = np.vstack([cur[None], *parts])
    Q = T[np.minimum(np.round(np.arange(0.0, (len(T) - 1) * dt + 1e-9, 1.0 / TAPE_FPS) / dt).astype(int), len(T) - 1)]
    rest = {**W.neutral_pose(), **{k: float(v) for k, v in (p.get("neutral") or {}).items()}}
    names = list(dict.fromkeys([*rest, *sk.names]))
    col = {j: k for k, j in enumerate(sk.names)}
    q0 = [float(rest.get(j, 0.0)) for j in names]
    rows = [[round(float(q[col[j]]) if j in col else q0[i], TAPE_DIGITS) for i, j in enumerate(names)] for q in Q]
    lead_s, clip_s, out_s = (round(len(x) * dt, 2) for x in parts)
    return {"skill": skill_id, "file": row["file"], "digest": row["digest"], "names": names, "q0": rows[0],
            "duration_s": round((len(T) - 1) * dt, 2), "rates": row["rates"],
            "saved_speed_rad_s": row.get("saved_speed_rad_s"), "planned": run is not None,
            "times": {"lead_in_s": lead_s, "clip_s": clip_s, "lead_out_s": out_s, "played_s": round(lead_s + clip_s + out_s, 2)},
            "frames": {"time": [round(k / TAPE_FPS, 3) for k in range(len(rows))], "q": rows,
                       "base": [], "b": [[] for _ in rows]}}
