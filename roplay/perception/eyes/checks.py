"""The eyes' self-checks: cheap consistency checks, on data a look already has, that fire only when an
assumption breaks (docs/research/magic_numbers_audit_1208.md: S1-S3, and the head-calibration monitor).

    ov.checks                          # [{"id": "S1", "level": "warn", "what": ..., <details>, ["say": ...]}]
    say(ov.checks)                     # what the robot should tell the person ("I can't see the table"), or None

Each one is logged loudly once per look (WARNING / ERROR, "EYES CHECK S1 warn: ..."), and kept with the look:
ObjectView.checks -> look.json `checks` (record.describe), the scene file's obstacle_note.checks (to_tabletop),
result.json `checks` and the printed "CHECK ..." lines (scripts/eyes_scene.py). tidy() runs them when it is done,
to_tabletop again with what it handed over.

S1  on the plane but off the table (the 12-08 failure): an object whose base rests on the work plane and whose
    centre lies inside the plane's seen outline was set aside as "past the work table" (tidy) or left out of
    the twin as "outside the twin table" (to_tabletop) -- the table rectangle is wrong, not the object. ERROR
    when that left no item at all.
S2  the table rectangle: it keeps < COVERAGE_MIN of the seen plane; the robot isn't square to the table (|yaw|
    > YAW_WARN_DEG); the floor rule ran without a usable camera; most floor evidence fell in the image rim mask;
    a coplanar patch was left out (> PATCH_WARN of the inliers, or holding a candidate region); a column over a
    candidate region cut the table; the near edge wasn't seen and the table was stretched > EXTEND_WARN_M to the
    chassis; the near edge from the |y| < 0.3 m band and the edge line differ > EDGE_DIFF_M (standing at a
    corner); the yawed table went to the twin square (TableMeas takes no yaw yet).
S3  surface choice and presence: no work surface -> ERROR "I can't see the table"; no bin -> "I can't see the
    bin"; the chosen surface isn't the biggest, or another reachable surface holds candidates too; no surface
    within reach; candidate items on the table out of reach (how far); the bin of the last look not found again
    within BIN_MOVED_M.
CAL the head calibration at this look: head / torso joints outside the range it was fitted on (its `valid`
    block); the floor off by more than its limit, read on a large central floor patch only (scene.floor_check:
    >= 20k points away from the image edges; else skipped, info, with why); the plane's noise at 1 m above
    NOISE_WARN_MM. Camera drift itself is the arm misfit's to say (selfcal.check_look, when the arms are seen).
TABLE the work plane's tilt (info): the table's own, not calibration drift (12-15) -- the twin builds the top tilted
    as measured (objects.table_tilt), or level with the reason in TableMeas.tilt_fit.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Dict, List, Optional

import numpy as np

log = logging.getLogger("roplay.eyes.checks")

COVERAGE_MIN = 0.5  # the table rectangle keeps less than this share of the seen plane (12-08: a 0.4 m patch of 1.3 m)
YAW_WARN_DEG = 5.0  # deg: the robot stands this far from square to the table (a 5 deg yaw moves a 1.2 m table's
#                     ends 5 cm: more than the arms' margins)
BORDER_MASK_MAX = 0.5  # more than this share of the floor evidence fell in the image rim mask (obstacles.BORDER_PX)
PATCH_WARN = 0.10  # a coplanar patch left out holds more than this share of the plane's points
EXTEND_WARN_M = 0.10  # m: the twin's table stretched this far to the chassis over an unseen near edge
OUTLINE_IN_M = 0.05  # m: S1 counts a thing on the plane when it lies this far inside the plane's outline (one table
#                      cell: at the outline's edge the rectangle's cells may rightly stop short of it)
EDGE_DIFF_M = 0.03  # m: the near edge from the |y| < 0.3 m band and from the edge line disagree by this much
BIN_MOVED_M = 0.05  # m: the last look's bin not found again within this ...
BIN_MEMORY_S = 600.0  # s: ... when that look was this recent (one sitting at the table; a robot moved since: says so)
TABLE_TILT_INFO_DEG = 0.5  # deg: a table top tilted past this is said (info: scene, not calibration), unless the
#                           head calibration's `valid.table_tilt_deg` says otherwise
NOISE_WARN_MM = 6.0  # mm: the work plane's depth noise at 1 m above this (the A0 sensor check: ~5 mm at 1 m worst)

_LAST_BIN: Dict[str, Any] = {}  # the bin of the last look in this process (the warm worker's looks), for S3


def _c(id_: str, level: str, what: str, **detail) -> Dict[str, Any]:
    return dict(id=id_, level=level, what=what, **detail)


def _r(v, n=3):
    return [round(float(x), n) for x in v]


def look_checks(ov, meas=None) -> List[Dict[str, Any]]:
    """The self-checks on a look (an ObjectView after tidy; `meas`: the TabletopMeas to_tabletop made from it).
    Logs each new one loudly; returns the list (also what ov.checks should hold)."""
    view = getattr(ov, "scene", None)
    out: List[Dict[str, Any]] = []
    s = view.work_surface if view is not None else None
    rect = None
    if s is not None:
        from roplay.perception.eyes.obstacles import table_rect

        rect = table_rect(view)
    out += s1(ov, s, rect, meas)
    out += s2(view, s, rect)
    out += s3(ov, view, s)
    out += cal(view)
    _log(ov, out)
    return out


def s1(ov, s, rect, meas) -> List[Dict[str, Any]]:
    """On the work plane, inside its outline, but dropped as off the table."""
    if s is None:
        return []
    from roplay.perception.eyes.obstacles import ITEM_COLUMN_M, handed_rect
    from roplay.perception.eyes.tidy import on_work_plane, within_reach

    hand = handed_rect(ov.scene, rect) if rect is not None else None
    walls = np.asarray((hand or {}).get("_structure_xy", np.zeros((0, 2))), float).reshape(-1, 2)

    def against_wall(o) -> bool:  # a thing standing against a wall / pillar the table stops at: left out with it
        return bool(len(walls)) and float(np.min(np.hypot(*(walls - np.asarray(o.pose[:2], float)).T))) <= ITEM_COLUMN_M

    offenders, by_wall = [], []
    cands = [(o, "tidy: past the work table") for o, why in getattr(ov, "scenery", None) or []
             if why == "past the work table"]
    note = getattr(meas, "obstacle_note", None) or {}
    byid = {o.oid: o for o in getattr(ov, "objects", [])}
    cands += [(byid[d["oid"]], "to_tabletop: outside the twin table") for d in note.get("dropped", [])
              if d.get("why") == "outside the twin table" and d.get("oid") in byid]
    far = []
    for o, by in cands:
        if not (on_work_plane(ov, o) and bool(s.over(np.asarray([o.pose[:2]]), -OUTLINE_IN_M)[0])):
            continue
        rec = dict(oid=o.oid, at=_r(o.pose[:2]), dropped_by=by)
        if against_wall(o):
            by_wall.append(rec)
        elif not within_reach(np.asarray(o.pose[:3]), ov.scene.frames.joints):
            far.append(rec)  # out of the arms' reach anyway: the twin's table needn't hold it
        else:
            offenders.append(rec)
    out = []
    if by_wall or far:
        out.append(_c("S1", "info", f"{len(by_wall) + len(far)} thing(s) on the table plane left off the twin's table "
                                    f"against a wall or out of reach "
                                    f"({', '.join(o['oid'] for o in by_wall + far)})", against_wall=by_wall,
                      out_of_reach=far))
    if not offenders:
        return out
    items = [o for o in getattr(ov, "objects", []) if o.label != "bin"]
    handed = len(meas.items) if meas is not None else len(items)
    r = {k: round(float(rect[k]), 3) for k in ("near_x", "far_x", "y0", "y1", "yaw")} if rect else None
    level = "error" if handed == 0 else "warn"  # (within reach: the twin table should have held them)
    what = (f"{len(offenders)} object(s) within reach rest on the table plane inside its outline but were dropped as off the table "
            f"({', '.join(o['oid'] for o in offenders)}); {handed} item(s) left: the twin table rectangle leaves them out "
            f"(clipped: {rect.get('clipped') if rect else '?'})")
    return out + [_c("S1", level, what, offenders=offenders, rect=r, items_left=handed,
                     **({"say": "I can see things on the table, but my table outline leaves them out: I'd better look "
                                "again"} if handed == 0 else {}))]


def s2(view, s, rect) -> List[Dict[str, Any]]:
    """The table rectangle: coverage, squareness, the rules it ran."""
    if s is None or rect is None:
        return []
    out = []
    cov = rect.get("coverage")
    if cov is not None and cov < COVERAGE_MIN:
        out.append(_c("S2", "warn", f"the table rectangle keeps {cov:.0%} of the seen table (< {COVERAGE_MIN:.0%}): "
                                    f"clipped {rect.get('clipped') or '-'}", coverage=cov, clipped=rect.get("clipped")))
    yaw = math.degrees(float(rect.get("yaw", 0.0) or 0.0))
    est = (getattr(s, "edge", None) or {}).get("yaw_est_deg")
    if abs(yaw) > YAW_WARN_DEG:
        out.append(_c("S2", "warn", f"the robot is {yaw:+.1f} deg from square to the table (table rect turned to match)",
                      yaw_deg=round(yaw, 2)))
    if rect.get("rule") and rect["rule"] != "ray crossing":
        out.append(_c("S2", "error", f"table rect: {rect['rule']} (floor past the edge can't clip the table)",
                      rule=rect["rule"]))
    if float(rect.get("border_masked") or 0.0) > BORDER_MASK_MAX:
        out.append(_c("S2", "warn", f"{rect['border_masked']:.0%} of the floor evidence fell in the image rim mask",
                      border_masked=float(rect["border_masked"])))
    p = getattr(s, "patches", None) or {}
    main = max(1, int(p.get("main_points") or s.n_points))
    regions = _candidates(view, s) if view is not None else []
    for lo in p.get("left_out", []):
        held = [r.rid for r in regions if np.hypot(*(r.centre[:2] - np.asarray(lo["centre"]))) < 0.15]
        if lo["points"] > PATCH_WARN * main or held:
            out.append(_c("S2", "warn", f"a coplanar patch of the table at {lo['centre']} ({lo['points']} points) "
                                        f"was left out (floor in the gap: {lo.get('gap_floor_share', '?')})",
                          patch=lo))
    for col in rect.get("columns", []):
        if col.get("cut") and col.get("over_candidate"):
            out.append(_c("S2", "warn", f"the table was clipped by an item-like column at {col['at']}", column=col))
    if float(rect.get("extended_m") or 0.0) > EXTEND_WARN_M:
        out.append(_c("S2", "warn", f"near edge unseen: the twin's table stretched {rect['extended_m']:.2f} m to the chassis",
                      extended_m=rect["extended_m"]))
    e = getattr(s, "edge", None) or {}
    band, line = e.get("near_x_band"), e.get("near_x_line")
    if s.near_edge_seen and band is not None and line is not None and abs(band - line) > EDGE_DIFF_M \
            and abs(yaw) <= YAW_WARN_DEG:  # (a yawed table: the yaw warning above says why)
        out.append(_c("S2", "warn", f"near edge {band:.3f} m in front (|y| < 0.3 m) vs {line:.3f} m on the edge line: "
                                    "not centred / square on the table?", near_x_band=band, near_x_line=line,
                      yaw_est_deg=est))
    from roplay.perception.eyes.obstacles import handed_rect

    h = handed_rect(view, rect)
    if h is not None and "yaw_dropped" in h:
        out.append(_c("S2", "warn", f"the table is turned {h['yaw_dropped']:+.1f} deg but the twin's table takes no yaw "
                                    "yet (B2): it gets the table square to the robot", handed=_r([h["near_x"], h["far_x"],
                                                                                       h["y0"], h["y1"]])))
    return out


def _candidates(view, s) -> List:
    from roplay.perception.eyes.obstacles import _surface_regions

    return _surface_regions(view, s)


def s3(ov, view, s) -> List[Dict[str, Any]]:
    """The surface chosen, and whether the table and the bin are there at all."""
    out = []
    if view is None:
        return out
    if s is None:
        out.append(_c("S3", "error", "no work surface in this look", say="I can't see the table",
                      surfaces=[dict(label=x.label, height=round(float(x.height), 3), n_points=int(x.n_points))
                                for x in getattr(view, "surfaces", [])]))
        return out
    ch = getattr(view, "surface_choice", None) or {}
    rows = {r["i"]: r for r in ch.get("surfaces", [])}
    if ch.get("chosen") is not None and ch.get("biggest") is not None and ch["chosen"] != ch["biggest"]:
        out.append(_c("S3", "warn", "the work surface is not the biggest plane in view (it holds more items within "
                                    "reach)", chosen=rows.get(ch["chosen"]), biggest=rows.get(ch["biggest"])))
    ru = rows.get(ch.get("runner_up"))
    if ru is not None and ru.get("reachable") and ru.get("candidates"):
        out.append(_c("S3", "warn", f"another surface within reach (height {ru['height']:.2f} m) holds "
                                    f"{ru['candidates']} candidate(s) too", runner_up=ru))
    me = rows.get(ch.get("chosen"))
    if me is not None and not me.get("reachable"):
        out.append(_c("S3", "warn", f"the table is out of the arms' reach ({me['reach_gap_m']:.2f} m past it)",
                      say="the table is too far for me: move me closer", chosen=me))
    # candidates on the table out of reach: said, with how far (EYE-55)
    far = []
    from roplay.perception.eyes.tidy import reach_gap

    for o, why in getattr(ov, "scenery", None) or []:
        if why == "out of reach":
            far.append(dict(oid=o.oid, at=_r(o.pose[:2]), past_m=round(reach_gap(o.pose[:3], view.frames.joints), 3)))
    if far:
        out.append(_c("S3", "info", f"{len(far)} thing(s) on the table out of reach: " +
                      ", ".join(f"{f['oid']} {f['past_m'] * 100:.0f} cm past" for f in far), out_of_reach=far))
    b = getattr(ov, "bin", None)
    if b is None:
        out.append(_c("S3", "warn", "no bin seen", say="I can't see the bin"))
        _LAST_BIN.pop("xy", None)
    else:
        xy = np.asarray(b.pose[:2], float)
        last = _LAST_BIN.get("xy") if time.time() - _LAST_BIN.get("t", 0.0) < BIN_MEMORY_S else None
        if last is not None and np.hypot(*(xy - last)) > BIN_MOVED_M:
            out.append(_c("S3", "warn", f"the bin is {np.hypot(*(xy - last)) * 100:.0f} cm from where the last look "
                                        "saw it (moved, or another thing taken for it)", was=_r(last), now=_r(xy)))
        _LAST_BIN.update(xy=xy, t=time.time())
    return out


def cal(view) -> List[Dict[str, Any]]:
    """The head calibration at this look (scene.look_health)."""
    h = getattr(view, "health", None) or {}
    out = []
    for o in h.get("calib_outside", []):
        out.append(_c("CAL", "warn", f"head calib unvalidated at this pose: {o['joint']} {o['value']:+.3f} rad, "
                                     f"fitted {o['fitted'][0]:+.3f}..{o['fitted'][1]:+.3f}", **o))
    lim = h.get("calib_limits") or {}
    if "table_tilt_deg" in h and h["table_tilt_deg"] > float(lim.get("table_tilt_deg", TABLE_TILT_INFO_DEG)):
        # the table's own tilt (12-15: 1.4-2.1 deg on 204 looks since the 12-10 table, the camera unmoved by the arm
        # misfit): scene, not calibration -- the twin builds the top tilted as measured (objects.table_tilt)
        out.append(_c("TABLE", "info", f"the table top is tilted {h['table_tilt_deg']:.2f} deg (pitch "
                                       f"{h.get('table_pitch_deg', 0.0):+.2f}, roll {h.get('table_roll_deg', 0.0):+.2f}): "
                                       "the twin builds it so (camera drift is the arm misfit's to say)",
                      table_tilt_deg=h["table_tilt_deg"], pitch_deg=h.get("table_pitch_deg"),
                      roll_deg=h.get("table_roll_deg")))
    if "floor_height_mm" in h and "floor_abs_mm" in lim and abs(h["floor_height_mm"]) > lim["floor_abs_mm"]:
        out.append(_c("CAL", "warn", f"the floor reads {h['floor_height_mm']:+.0f} mm over "
                                     f"{h.get('floor_central_n', 0)} central points (limit {lim['floor_abs_mm']:.0f}): "
                                     "calibration drift?", floor_height_mm=h["floor_height_mm"],
                      floor_central_n=h.get("floor_central_n")))
    elif h.get("floor_check_skipped") and "floor_abs_mm" in lim:
        out.append(_c("CAL", "info", f"floor check skipped: {h['floor_check_skipped']}",
                      floor_check_skipped=h["floor_check_skipped"]))
    if h.get("table_sigma_1m_mm") is not None and h["table_sigma_1m_mm"] > NOISE_WARN_MM:
        out.append(_c("CAL", "warn", f"the table's depth noise is {h['table_sigma_1m_mm']:.1f} mm at 1 m "
                                     f"(> {NOISE_WARN_MM} mm)", table_sigma_1m_mm=h["table_sigma_1m_mm"]))
    return out


def _log(ov, checks: List[Dict[str, Any]]) -> None:
    seen = getattr(ov, "_checks_logged", None)
    if seen is None:
        seen = set()
        try:
            ov._checks_logged = seen
        except AttributeError:
            pass
    for c in checks:
        key = (c["id"], c["what"])
        if key in seen:
            continue
        seen.add(key)
        lvl = {"error": logging.ERROR, "warn": logging.WARNING}.get(c["level"], logging.INFO)
        log.log(lvl, "EYES CHECK %s %s: %s", c["id"], c["level"], c["what"])


def say(checks: Optional[List[Dict[str, Any]]]) -> Optional[str]:
    """What the robot should tell the person, from the worst check that says something (errors first)."""
    for lvl in ("error", "warn"):
        for c in checks or []:
            if c.get("level") == lvl and c.get("say"):
                return c["say"]
    return None


def lines(checks: Optional[List[Dict[str, Any]]]) -> List[str]:
    """One printable line per check: "CHECK S1 WARN: ..."."""
    return [f"CHECK {c['id']} {c['level'].upper()}: {c['what']}" for c in checks or []]


__all__ = ["look_checks", "say", "lines", "COVERAGE_MIN", "YAW_WARN_DEG"]
