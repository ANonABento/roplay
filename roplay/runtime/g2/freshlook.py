"""A real run needs a fresh look: the scene it moves in must be an eyes look of the table as it is now.

The arm may only reach into a table the eyes saw recently, and after the last time anything moved
(the arm may have bumped, dropped or pushed an item since). So a real pick refuses unless its scene:

- is an eyes look: its folder (the scene.yaml's) holds look.json or result.json (scripts/eyes_scene.py
  writes <stamp>/scene.yaml + <stamp>/<look>/look.json + result.json); a hand-measured scene
  (data/robot/a4/demo_table.yaml) is not;
- was captured less than LOOK_MAX_AGE_S ago ($ROPLAY_LOOK_MAX_AGE_S, default 300 s);
- was captured after the last real motion (motion_gate.last_motion_time(): every motion loop's
  MOVING record, the gripper's included), and after the last operator pause. ($ROPLAY_EARLY_LOOK=1, default
  off: motion after the capture that a view-clear window covers -- the arm out of the head camera's view the
  whole time, roplay.runtime.g2.early_look -- doesn't count: motion_gate.moved_since.)

The capture time is the raw frame's (raw/<label>.json "t", written by capture_view.py when
eyes_scene.py grabs a frame). A scene made from a saved frame (eyes_scene.py <saved look> ...) has
no capture record beside it: look.json's "t" is when it was *processed*, so it is never fresh.
(`look_time` still falls back to look.json / result.json / the file time, for display.)

    from roplay.runtime.g2.freshlook import check_look
    v = check_look("/data/roplay/eyes/20261204_124121/scene.yaml")
    if not v["ok"]: refuse(v["why"])

Pure file reads (no GDK): the console uses it to pick a scene for Go live (`newest_fresh_look`).
"""

from __future__ import annotations

import glob
import json
import os
import time
from typing import Any, Callable, Dict, Optional

def _profile_look_age(embodiment_id: str = "agibot_g2_omnipicker") -> float:
    """The robot profile's `scene_checks.max_look_age_s`: RealG2's scene check refuses an older look anyway, so one
    number holds both (12-10 review D9: this was 300 s, the scene check 120 s, and the stricter one silently won)."""
    from roplay.runtime.g2.profile_extra import DEFAULTS, _raw

    v = ((_raw(embodiment_id) or {}).get("scene_checks") or {}).get("max_look_age_s")
    return float(v if v is not None else DEFAULTS["scene_checks"]["max_look_age_s"])


LOOK_MAX_AGE_S = float(os.environ.get("ROPLAY_LOOK_MAX_AGE_S") or _profile_look_age())
FUTURE_TOL_S = 2.0  # a capture time this far ahead of now is not a fresh look (the wall clock stepped back)


def _parse_t(v: Any) -> Optional[float]:
    if isinstance(v, (int, float)) and v > 0:
        return float(v)
    if isinstance(v, str):
        try:
            return time.mktime(time.strptime(v, "%Y-%m-%d %H:%M:%S"))
        except ValueError:
            return None
    return None


def _json(p: str) -> Dict[str, Any]:
    try:
        with open(p) as f:
            x = json.load(f)
        return x if isinstance(x, dict) else {}
    except (OSError, ValueError):
        return {}


def look_files(scene_path: str) -> Dict[str, list]:
    """The eyes' files beside a scene.yaml: look.json / result.json in its folder or one level down,
    and the raw capture records (raw/*.json)."""
    d = os.path.dirname(os.path.abspath(scene_path))
    pick = lambda name: sorted(glob.glob(os.path.join(d, name)) + glob.glob(os.path.join(d, "*", name)))  # noqa: E731
    raw = [p for p in sorted(glob.glob(os.path.join(d, "raw", "*.json")))]
    return {"look": pick("look.json"), "result": pick("result.json"), "raw": raw}


def look_time(scene_path: str) -> Optional[float]:
    """When the look behind this scene was captured (time.time()), or None if it isn't an eyes look."""
    f = look_files(scene_path)
    if not f["look"] and not f["result"]:
        return None
    for p in f["raw"]:
        if (t := _parse_t(_json(p).get("t"))) is not None:
            return t
    for p in f["look"]:
        if (t := _parse_t(_json(p).get("t"))) is not None:
            return t
    for p in f["result"]:
        if (t := _parse_t(_json(p).get("t"))) is not None:
            return t
    try:
        return os.path.getmtime((f["look"] or f["result"])[0])
    except OSError:
        return None


def capture_time(scene_path: str) -> Optional[float]:
    """When the frame behind this scene was grabbed (raw/*.json "t"), or None (no capture record)."""
    for p in look_files(scene_path)["raw"]:
        if (t := _parse_t(_json(p).get("t"))) is not None:
            return t
    return None


def _last_motion() -> Optional[float]:
    from roplay.runtime.g2 import motion_gate

    return motion_gate.last_motion_time()


def check_look(scene_path: str, max_age_s: Optional[float] = None, now: Optional[float] = None,
               last_motion: Optional[Callable[[], Optional[float]]] = None) -> Dict[str, Any]:
    """{ok, why, eyes, look_t, age_s, last_motion_t, max_age_s}: may a real run use this scene now?"""
    max_age = LOOK_MAX_AGE_S if max_age_s is None else float(max_age_s)
    now = time.time() if now is None else now
    out: Dict[str, Any] = {"scene": scene_path, "max_age_s": max_age, "eyes": False, "look_t": None,
                           "age_s": None, "last_motion_t": None}
    if not os.path.isfile(scene_path):
        return {**out, "ok": False, "why": f"no scene file {scene_path}"}
    t = look_time(scene_path)
    if t is None:
        return {**out, "ok": False, "why": f"{scene_path} is not an eyes look (no look.json / result.json beside "
                                           f"it): a real run needs a fresh look of the table (eyes_scene.py)"}
    t = capture_time(scene_path)
    if t is None:
        return {**out, "eyes": True, "ok": False,
                "why": f"{scene_path} was made from a saved frame (no capture record raw/*.json beside it): "
                       f"a real run needs a fresh look of the table"}
    lm = (last_motion or _last_motion)()
    out.update(eyes=True, look_t=round(t, 3), age_s=round(now - t, 1), last_motion_t=None if lm is None else round(lm, 3))
    if now - t > max_age:
        return {**out, "ok": False, "why": f"the look is {now - t:.0f} s old (> {max_age:.0f} s): look again"}
    if now - t < -FUTURE_TOL_S:  # the wall clock stepped back since: its age can't be told, so it isn't fresh
        return {**out, "ok": False, "why": f"the look is stamped {t - now:.0f} s in the future (the clock "
                                           f"changed since): look again"}
    from roplay.runtime.g2 import motion_gate

    # (motion_gate.moved_since: lm >= t, unless $ROPLAY_EARLY_LOOK's view-clear window covers it -- early_look.py)
    if lm is not None and motion_gate.moved_since(t, lm):
        return {**out, "ok": False, "why": f"the robot moved {lm - t:.0f} s after this look: look again"}

    try:
        paused = motion_gate.last_pause_time()
    except (OSError, ValueError):
        return {**out, "ok": False, "why": "could not read the workspace's last pause: look again"}
    if paused is not None and paused >= t:
        return {**out, "ok": False, "why": "the workspace was paused after this look: look again"}
    return {**out, "ok": True, "why": f"fresh eyes look ({now - t:.0f} s old, after the last motion and pause)"}


def newest_fresh_look(looks_dir: str, **kw) -> Dict[str, Any]:
    """The newest <looks_dir>/<stamp>/scene.yaml, checked (check_look); ok False when none is fresh."""
    scenes = sorted(glob.glob(os.path.join(looks_dir, "*", "scene.yaml")), reverse=True)
    if not scenes:
        return {"ok": False, "why": f"no eyes look in {looks_dir}: take one (eyes_scene.py --local ...)", "scene": None}
    return check_look(scenes[0], **kw)
