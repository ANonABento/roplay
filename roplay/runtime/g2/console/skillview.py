"""The console's side of skill sets (roplay/skillsets.py; plan console_redesign_1213 f8, M6b).

    GET /skillsets?persona=<id>&scenario=<id>   both sides (allow, source, the diff from the config, watched), the
                                                effective set with every other skill's state and why, and the catalog
                                                (what can run now) -- for the Session drawer and the Running-with count
    GET /skillsets/index                        per skill id, which personas and scenarios have it (Skills' reverse link)
    command skillset_edit {side, id, add?, remove?, reset?, watched?}   change one side ($ROPLAY_DATA/skill_sets.json);
                                                moves nothing, applies at the next Start session; every page is told

At Start session (`session_file`) the effective set is written to $ROPLAY_DATA/skill_set_session.json and handed to the
voice process (run.py --skill-set): the set shown is the set the brain gets. The voice process logs what it offered and
every call it refused (`[voice] skillset {...}`); `on_voice` turns those into the session's `skills_offered` and a
refusal event every page sees, with the fix "add it to the persona's / scenario's skill set".

The catalog: gestures = the session's gesture registry ($ROPLAY_GESTURE_REGISTRY, else configs/social/session.yaml
gestures.registry; one manifest per file) plus `rest` when a start pose is saved; tools = the session's own
(session.yaml tools) and the nav lane's when it is on; places = unknown until the session reads its map (not
filtered). Cost: a directory listing and two small YAML reads, in an executor, only when a page asks.
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Dict, List, Optional

from aiohttp import web

from roplay import skillsets as S
from roplay.runtime.g2.swallowed import swallowed

REST = "rest"


# why `rest` is not offered: the session never drives to a guessed pose (real_gestures.rest_on, as RESET)
REST_WHY = "no start pose saved: rest goes back to the start pose (save it: Robot → Settings → Start pose)"


NAV_OFF_WHY = "Navigation is off (Robot → Settings → Navigation)"


def left_out(cat: Dict[str, Optional[List[str]]], start_pose_saved: bool, nav: Optional[bool] = None) -> Dict[str, str]:
    """The catalog's own reason for what it leaves out (the cards show it), over the kind's generic one."""
    out: Dict[str, str] = {}
    if not start_pose_saved and cat.get("gesture") is not None:
        out[f"gesture:{REST}"] = REST_WHY
    if nav is False:
        try:
            from roplay.runtime.navigation.nav_tools import NAV_TOOLS
        except Exception:  # noqa: BLE001 -- no nav package: no nav tools to explain
            NAV_TOOLS = ()
        out.update({f"tool:{t}": NAV_OFF_WHY for t in NAV_TOOLS})
    return out


def console_nav(console: Any) -> Optional[bool]:
    """The console's Navigation setting (what the session gets as $ROPLAY_NAV, server.session_env); None: not known."""
    st = getattr(console, "settings", None)
    return st.get("nav") == "on" if isinstance(st, dict) and st.get("nav") in ("on", "off") else None


def catalog(start_pose_saved: bool, nav: Optional[bool] = None) -> Dict[str, Optional[List[str]]]:
    """What can run now. `nav`: the console's Navigation setting (the session's $ROPLAY_NAV comes from it); None: the
    session config's own default / this process's env."""
    from roplay.social.speech_sight import load_session_config

    cfg = load_session_config()
    g = cfg.get("gestures") or {}
    gestures = S.registry_gestures(os.environ.get("ROPLAY_GESTURE_REGISTRY") or g.get("registry"))
    if gestures is not None and start_pose_saved and REST not in gestures:
        gestures = gestures + [REST]
    tools = list(cfg.get("tools") or [])
    try:
        from roplay.runtime.navigation.nav_tools import NAV_TOOLS
        from roplay.social.nav_lane import nav_on

        if nav if nav is not None else nav_on(cfg):
            tools += [t for t in NAV_TOOLS if t not in tools]
    except Exception as swx:  # noqa: BLE001 -- no nav package: its tools are simply not there
        swallowed("skill catalog: nav tools", swx, logger="roplay.console")
    return {"gesture": gestures, "tool": tools, "place": None}


def persona_base(console: Any, pid: str) -> Optional[str]:
    return next((p.get("base") for p in getattr(console, "personas", []) if p.get("id") == pid), None)


def view(console: Any, persona: str, scenario: str) -> Dict[str, Any]:
    """Both sides, the effective set and the catalog (module doc). Off the event loop (file reads)."""
    data = console.data
    edits = S.read_edits(data)
    p = S.persona_side(persona, data, persona_base(console, persona), edits=edits)
    s = S.scenario_side(scenario, data, edits=edits)
    saved = bool((console.poses() or {}).get(console.start_pose)) if hasattr(console, "poses") else False
    nav = console_nav(console)
    cat = catalog(saved, nav)
    eff = S.effective(s["allow"], p["allow"], cat, left_out(cat, saved, nav))
    return {"persona": {"id": persona, **p, "diff": S.diff(p["allow"], p["config"])},
            "scenario": {"id": scenario, **s, "diff": S.diff(s["allow"], s["config"])},
            "effective": eff, "catalog": cat, "safe_default": list(S.SAFE_DEFAULT)}


def index(console: Any) -> Dict[str, Dict[str, List[str]]]:
    """Per explicit skill id (wildcards as written), which personas and scenarios allow it."""
    data = console.data
    edits = S.read_edits(data)
    out: Dict[str, Dict[str, List[str]]] = {}
    for pid in [p["id"] for p in getattr(console, "personas", [])]:
        for sid in S.persona_side(pid, data, persona_base(console, pid), edits=edits)["allow"]:
            out.setdefault(sid, {"persona": [], "scenario": []})["persona"].append(pid)
    for scid in console.scenario_ids():
        for sid in S.scenario_side(scid, data, edits=edits)["allow"]:
            out.setdefault(sid, {"persona": [], "scenario": []})["scenario"].append(scid)
    return out


def session_file(console: Any, persona: str, scenario: str) -> str:
    """The effective set for this Start session, written for the voice process (run.py --skill-set). -> its path."""
    data = console.data
    ss = S.SessionSet(S.scenario_side(scenario, data)["allow"],
                      S.persona_side(persona, data, persona_base(console, persona))["allow"], persona, scenario)
    path = os.path.join(data, S.SESSION_FILE)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(ss.as_dict(), f)
    os.replace(tmp, path)
    return path


async def get_h(request: web.Request) -> web.StreamResponse:
    c = request.app["console"]
    persona, scenario = request.query.get("persona", ""), request.query.get("scenario", "")
    if persona not in {p["id"] for p in c.personas} or scenario not in c.scenario_ids():
        return web.json_response({"error": f"no persona {persona!r} / scenario {scenario!r}"}, status=404)
    return web.json_response(await asyncio.get_running_loop().run_in_executor(None, view, c, persona, scenario),
                             headers={"Cache-Control": "no-store"})


async def index_h(request: web.Request) -> web.StreamResponse:
    c = request.app["console"]
    return web.json_response(await asyncio.get_running_loop().run_in_executor(None, index, c),
                             headers={"Cache-Control": "no-store"})


def install(app: web.Application) -> None:
    app.router.add_get("/skillsets", get_h)
    app.router.add_get("/skillsets/index", index_h)


async def edit_cmd(console: Any, ws, m: Dict[str, Any]) -> None:
    """skillset_edit {side, id, add, remove, reset, watched}: one side changed (moves nothing; next Start session)."""
    side, sid = str(m.get("side") or ""), str(m.get("id") or "")
    if side == "persona" and sid not in {p["id"] for p in console.personas}:
        return await console.refuse(ws, "skillset_edit", f"unknown persona {sid!r}")
    if side == "scenario" and sid not in console.scenario_ids():
        return await console.refuse(ws, "skillset_edit", f"unknown scenario {sid!r}")
    loop = asyncio.get_running_loop()
    data = console.data

    def change() -> Dict[str, Any]:
        cur = (S.persona_side(sid, data, persona_base(console, sid)) if side == "persona" else S.scenario_side(sid, data))["allow"]
        return S.edit(data, side, sid, add=list(m.get("add") or []), remove=list(m.get("remove") or []),
                      reset=bool(m.get("reset")), watched=m.get("watched") if isinstance(m.get("watched"), dict) else None,
                      current=cur)

    try:
        await loop.run_in_executor(None, change)
    except (ValueError, OSError) as e:
        return await console.refuse(ws, "skillset_edit", str(e)[:300])
    what = "reset to the config" if m.get("reset") else ", ".join(
        [f"+{x}" for x in m.get("add") or []] + [f"-{x}" for x in m.get("remove") or []]) or "watched"
    await console.emit("state", what="skill_set", now=f"{side} {sid}: {what}", was=None,
                       why="from the next Start session", by_page=console.page_of(ws))
    await console.send_all({"t": "skillsets", "side": side, "id": sid})
    await console.send_all(console.note(f"skill set {side} {sid}: {what} (from the next Start session)"))


def fix_for(side: str, sid: str) -> Dict[str, str]:
    """The fix of a brain refusal: add the skill on the side that left it out (the Session page's drawer)."""
    return {"label": f"Add {S.name_of(sid)} to the {side}'s skill set (Session → Skills)", "page": "setup/skills"}


async def on_voice(console: Any, ev: Dict[str, Any]) -> None:
    """A `[voice] skillset` line: what the session offered (the session's `skills_offered`), or a call it refused (a
    refusal event every page sees, source brain)."""
    if ev.get("offered") is not None and console.session is not None:
        console.session["skills_offered"] = ev["offered"]
        await console.send_all(console.session_msg())
    if ev.get("refused"):
        sid, side = str(ev["refused"]), str(ev.get("side") or "persona")
        await console.emit("refusal", cmd=str(ev.get("tool") or "act"), why=str(ev.get("why") or f"{sid} is outside the skill set"),
                           fix=fix_for(side, sid), source="brain", by_page=None)
