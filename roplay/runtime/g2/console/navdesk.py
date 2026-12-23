"""The console's navigation desk: Places (plan docs/research/console_redesign_1213.md f4) and the nav task on Live (M10).

    GET /nav/map                  the map the places are drawn on: the twin's venue (tables, bin, stations, home)
    {"t": "nav", ...}             to every page: the lane's status (where the base is, the job, the places) + its age
    nav_go {place}                hold-to-go (leased, a motion command): the session's nav lane drives there
    nav_follow                    follow the person (leased)
    nav_stop                      stop the base job (any page: it only makes things safer)
    place_teach {name, x?, y?, yaw?}   teach a place: where the base stands (no pose), or a clicked map point
    place_forget {name}
    landmark_accept {id, name?} / landmark_rename {id, name} / landmark_reject {id}   (navigation 3) the operator's
                                  answer to a suggested place the robot saw; accepting makes it places (never before)

The base's tools run in the voice process (roplay.social.nav_lane); the two talk through nav_link's status file and
command inbox. The page only offers; this desk decides, then the lane checks again what it owns:
- a motion command (go, follow) needs: this page's control (the lease, checked before it gets here), a live session
  with the nav lane running (its status fresh), the gate OPEN (a session after GO, not paused), no console job
  (RESET, a skill play), and a place the lane knows. Otherwise a refusal every page sees, with its fix.
- the lane's own answer ("I don't know a place called ...") comes back in its status (acks): a refused one is a
  refusal event too (source `nav`), and so is a drive that ended blocked or failed (not the operator's own stop).
- a place taught or forgotten goes through the lane while it runs (the one writer of the places file), else this desk
  writes the file itself (nav_link.places_file under $ROPLAY_DATA/places), so places can be taught before a session.

Map source (user Q34): the twin's venue, or -- while a lane runs the robot's driver (real_nav, $ROPLAY_NAV_REAL=1;
its status says driver "robot") -- the vendor SLAM map it drives on (bounds from the vendor grid, its places, the
pose). go / follow / stop then drive the real base through the lane, under the same checks plus the driver's own
(gate, dead-man, charger, carry pose, localised, our LiDAR watch). Without that lane the real arm's go / follow are
refused with the reason; the step pad (rules.ts, drive.py) is the real base's manual path. (The page fetches /nav/map
once: reload it after a robot session starts to see the robot's map.)

Update budget: the status is stat'ed inline (one tmpfs stat) NAV_POLL_S while a page is open and read only when it
changed; a page gets it at most 1/NAV_POLL_S a second while a job runs, NAV_IDLE_SEND_S otherwise. Nothing is read with
no page open. The map is built once (an executor) and cached.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from aiohttp import web

from roplay.runtime.g2 import motion_gate
from roplay.runtime.g2.console import events
from roplay.runtime.navigation import nav_link

log = logging.getLogger("roplay.console")

SOURCE = "nav"
NAV_POLL_S = 0.2  # s between two status stats while a page is open (5 Hz: the lane's own write rate while moving)
NAV_IDLE_SEND_S = 1.0  # s: with nothing new, the status is sent again this often (its age: NoData on the page)
NAV_SLEEP_NO_PAGE_S = 1.0  # s: the loop's sleep with no page open (nothing read)
PLACES_DIR = "places"  # $ROPLAY_DATA/places/<map_id>/places.json (nav_link.places_file)
SESSION_YAML = Path(__file__).resolve().parents[4] / "configs" / "social" / "session.yaml"
NAV_SCENARIOS = ("social",)  # the scenarios whose session runs the nav lane (session.yaml `nav`)
NEWS = ("blocked", "failed")
LANDMARK_CMDS = ("landmark_accept", "landmark_rename", "landmark_reject")  # navigation 3: answers to suggested places
SEM_AGE_S = 5.0  # s: the items' confidence (it decays) is recomputed at least this often while a page is open  # a drive's end that is news (done / stopped / replaced are not)
MAP_SOURCE = "twin venue {0} (the robot's SLAM map comes once relocalisation is checked on robot day, Q34)"
REAL_NO_DRIVER = ("the real robot has no base driver in the session yet (robot-day N3 / N7): use the step pad "
                  "(Places → Step pad)")
NAV_SETTINGS = {"label": "Robot → Settings: Navigation on, then start a social session", "page": "robot/settings/nav"}
FIXES = {
    "no_lane": NAV_SETTINGS,
    "gate": {"label": "Hold Space: GO / resume first", "key": "Space"},
    "place": {"label": "Places: teach it (click the map, or say \"remember this as …\")", "page": "places"},
    "follow": {"label": "Nothing to do here: follow needs a person tracker (not in this session)"},
    "real": {"label": "Places → Step pad: the manual base steps", "page": "places"},
    "drive": {"label": "Places: the map shows where it stopped; try again or teach a nearer place", "page": "places"},
}
LANE_FIXES = [  # the lane's own words -> the fix
    ("don't know a place", "place"), ("no place called", "place"), ("venue station", "place"), ("can't follow", "follow"), ("still moving", "gate"),
]


def lane_fix(say: str) -> Dict[str, Any]:
    for words, k in LANE_FIXES:
        if words in (say or ""):
            return dict(FIXES[k])
    return events.fix_for(say, SOURCE)


def nav_cfg(path: Path = SESSION_YAML) -> Dict[str, Any]:
    try:
        return (yaml.safe_load(path.read_text()) or {}).get("nav") or {}
    except (OSError, yaml.YAMLError):
        return {}


def venue_map(venue_name: str) -> Dict[str, Any]:
    """The venue as the page draws it: metres, the map frame (x, y; yaw in rad)."""
    from roplay.sim.venue import load_venue

    v = load_venue(venue_name)
    p2 = lambda p: [round(p.x, 3), round(p.y, 3), round(p.yaw, 4)]  # noqa: E731
    sx, sy = v.size  # the venue frame: origin at the booth's centre, +x toward the customer, +y left (venue yaml)
    return {"map_id": v.venue_id, "source": MAP_SOURCE.format(v.venue_id), "size": list(v.size),
            "bounds": [-sx / 2, -sy / 2, sx / 2, sy / 2], "home": p2(v.home),
            "standoff": v.standoff,
            "tables": [{"name": t.name, "pose": p2(t.pose), "depth": t.size[0], "length": t.size[1], "shelf": t.is_shelf}
                       for t in v.tables.values()],
            "bin": {"pose": p2(v.bin.pose), "size": list(v.bin.size[:2])},
            "stations": [{"name": s.name, "pose": p2(s.stand), "kind": "station", "aliases": []} for s in v.stations.values()]}


ROBOT_MAP_SOURCE = "the robot's SLAM map {0} (vendor grid; places taught on it)"
ROBOT_VIEW_HALF = 5.0  # m around the map origin drawn when the grid's size can't be read (the 12-08 grid: 20 x 25 m)


def robot_map(grid: Dict[str, Any], map_id: str) -> Dict[str, Any]:
    """The robot's map as the page draws it (the same keys as venue_map): bounds from the vendor grid (origin, cells x
    resolution), no tables or bin (the vendor map has none we read), home at the map origin (the taped mark)."""
    from roplay.runtime.navigation.places import STANDOFF

    o = grid.get("origin") or [-ROBOT_VIEW_HALF, -ROBOT_VIEW_HALF]
    res = float(grid.get("resolution") or 0.05)
    w, h = float(grid.get("width") or 0) * res, float(grid.get("height") or 0) * res
    if w <= 0 or h <= 0:
        o, w, h = [-ROBOT_VIEW_HALF, -ROBOT_VIEW_HALF], 2 * ROBOT_VIEW_HALF, 2 * ROBOT_VIEW_HALF
    return {"map_id": map_id, "source": ROBOT_MAP_SOURCE.format(map_id), "size": [w, h],
            "bounds": [o[0], o[1], o[0] + w, o[1] + h], "home": [0.0, 0.0, 0.0], "standoff": STANDOFF, "tables": [],
            "bin": {"pose": [0.0, 0.0, 0.0], "size": [0.0, 0.0]}, "stations": [], "robot": True}


def merged_places(m: Dict[str, Any], taught_file: Optional[Dict[str, Any]], aliases: Dict[str, List[str]]) -> List[Dict[str, Any]]:
    """With no lane running: the venue's stations (their aliases from session.yaml) + the taught places on disk."""
    out = {s["name"]: dict(s, aliases=list(aliases.get(s["name"], []))) for s in m.get("stations", [])}
    for p in (taught_file or {}).get("places", []):
        if isinstance(p, dict) and p.get("kind") != "station" and p.get("name") and p["name"] not in out:
            out[p["name"]] = {"name": p["name"], "pose": list(p.get("pose") or [0, 0, 0]), "kind": p.get("kind", "taught"),
                              "aliases": list(p.get("aliases") or []),
                              **{k: p[k] for k in nav_link.PLACE_SPOT_KEYS if p.get(k) is not None}}  # (nav4, tolerant)
    return [out[k] for k in sorted(out)]


def check_name(name: Any) -> Optional[str]:
    """Why a place name is no good (None: fine)."""
    from roplay.runtime.navigation.places import tidy

    if not isinstance(name, str) or not tidy(name):
        return "a place needs a name (letters or digits)"
    if len(name) > nav_link.NAME_MAX:
        return f"a place name is at most {nav_link.NAME_MAX} characters"
    return None


def go_block(*, lane_live: bool, offered: bool, real: bool, scenario: Optional[str], gate: Any, homing: Optional[str],
             places: List[str], place: Optional[str], robot_lane: bool = False) -> Optional[tuple]:
    """(why, fix key) a go / follow is refused, or None. Pure: the server's checks in one place (tested). `robot_lane`:
    the running lane drives the real base (real_nav, $ROPLAY_NAV_REAL=1): the real arm is no reason then."""
    if real and not (robot_lane and lane_live):
        return REAL_NO_DRIVER, "real"
    if not lane_live or not offered:
        return ("no nav lane is running: navigation is on only in a social session started with Robot → Settings → "
                "Navigation on" + (f" (this session is {scenario})" if scenario and scenario not in NAV_SCENARIOS else "")), "no_lane"
    if homing:
        return f"busy: {homing}", "gate"
    if gate is not None:
        kind = gate[0] if gate else "stop"
        return {"pause": "PAUSED: resume first (hold Space)", "start": "the session is at START: GO first (hold Space)",
                }.get(kind, f"the gate is {str(kind).upper()}: RESET, then GO"), "gate"
    if place is not None and place not in places:
        return f"no place called {place!r} on this map", "place"
    return None


class NavDesk:
    def __init__(self, console: Any, env=None):
        self.c = console
        e = os.environ if env is None else env
        self.status_p, self.inbox_p = nav_link.status_path(e), nav_link.inbox_path(e)
        self.places_root = os.path.join(console.data, PLACES_DIR)
        self.cfg = nav_cfg()
        self._map: Optional[Dict[str, Any]] = None
        self.status: Optional[Dict[str, Any]] = None
        self._mtime: Optional[float] = None
        self._acks_seen: set = set()
        self._last_seen: Optional[tuple] = None
        self._primed = False
        self.sent_at = 0.0
        self._sem: Dict[str, Any] = {"key": None, "layer": {"landmarks": [], "items": []}}

    # ---- the map and the places --------------------------------------------------------------------------------
    def robot_lane(self) -> bool:
        """The running lane drives the real base (its status says driver "robot")."""
        return self.lane_live() and (self.status or {}).get("driver") == "robot"

    def map(self) -> Dict[str, Any]:
        if self.robot_lane():  # the vendor SLAM's map the lane drives on (12-14), not the twin's venue
            return robot_map((self.status or {}).get("map") or {}, str(self.status.get("map_id")))
        if self._map is None:
            try:
                self._map = venue_map(self.cfg.get("venue") or "demo_booth_shelf")
            except Exception as e:  # noqa: BLE001 -- a bad venue file is shown, never a crash
                self._map = {"error": f"{type(e).__name__}: {e}", "stations": [], "tables": [], "size": [0, 0]}
        return self._map

    def lane_live(self, now: Optional[float] = None) -> bool:
        return nav_link.fresh(self.status, now)

    def places(self) -> List[Dict[str, Any]]:
        if self.lane_live():
            return list(self.status.get("places") or [])
        m = self.map()
        taught = nav_link.read_json(nav_link.places_file(self.places_root, m.get("map_id", "map")))
        return merged_places(m, taught, self.cfg.get("place_aliases") or {})

    def job(self) -> Optional[str]:
        """The base job running now (the owner chip): "go_to:shelf" / "follow"."""
        return self.status.get("job") if self.lane_live() and self.status else None

    def view(self) -> Dict[str, Any]:
        """The {"t": "nav"} message: the status with its age, or the places on disk when no lane runs."""
        now = time.time()
        live = self.lane_live(now)
        s = dict(self.status or {}) if live else {}
        s.pop("acks", None)
        sess = self.c.session or {}
        return {"t": "nav", **s, "live": live, "age_s": round(now - self.status["at"], 2) if self.status else None,
                "places": s.get("places") if live else self.places(), "map_id": self.map().get("map_id"),
                "setting": self.c.settings.get("nav", "off"), "session_scenario": sess.get("scenario"),
                "session_arm": sess.get("arm"), **self.semantic(now)}

    # ---- navigation 3: the suggested places and the last-seen items ---------------------------------------------
    def sem_root(self) -> str:
        """The folder of this map's places.json (landmarks.json and objects.json sit beside it): the lane's places file
        while a lane runs (the robot's maps folder on the robot), else this desk's own places folder."""
        pf = (self.status or {}).get("places_file") if self.lane_live() else None
        return str(Path(pf).parent.parent) if pf else self.places_root

    def semantic(self, now: float) -> Dict[str, Any]:
        """{"landmarks": [...], "items": [...]} for the map shown, re-read only when either file changed."""
        from roplay.runtime.navigation.landmarks import semantic_layer

        root, mid = self.sem_root(), str(self.map().get("map_id", "map"))
        paths = [Path(root) / mid / n for n in ("landmarks.json", "objects.json")]
        key = (root, mid, tuple(p.stat().st_mtime if p.exists() else None for p in paths), int(now // SEM_AGE_S))
        if key != self._sem["key"]:
            try:
                self._sem = {"key": key, "layer": semantic_layer(root, mid, now)}
            except Exception as e:  # noqa: BLE001 -- a bad file is shown as empty, never a crash
                log.warning("nav desk: suggestions / items: %r", e)
                self._sem = {"key": key, "layer": {"landmarks": [], "items": []}}
        return self._sem["layer"]

    # ---- the loop ---------------------------------------------------------------------------------------------
    def read(self) -> bool:
        """Stat the status file; read it when it changed. True: new."""
        try:
            mt = os.stat(self.status_p).st_mtime
        except OSError:
            mt = None
        if mt is None or mt == self._mtime:
            return False
        self._mtime = mt
        d = nav_link.read_json(self.status_p)
        if d is None:
            return False
        self.status = d
        return True

    async def tick(self) -> None:
        new = self.read()
        if new:
            await self.news()
        now = time.time()
        if new or now - self.sent_at >= NAV_IDLE_SEND_S:
            self.sent_at = now
            await self.c.send_all(self.view())

    async def loop(self) -> None:
        while True:
            if self.c.clients:
                try:
                    await self.tick()
                except Exception as e:  # noqa: BLE001 -- a status read is never a reason to stop the loop
                    log.warning("nav desk: %r", e)
                await asyncio.sleep(NAV_POLL_S)
            else:
                await asyncio.sleep(NAV_SLEEP_NO_PAGE_S)

    async def news(self) -> None:
        """The lane's answers and a drive's end, as events every page sees. What the first read finds is history (the
        console started after it): no event for it."""
        s = self.status or {}
        if not self._primed:
            self._primed = True
            self._acks_seen |= {(s.get("map_id"), a.get("seq"), a.get("at")) for a in s.get("acks") or []}
            last = s.get("last") or {}
            self._last_seen = (last.get("job"), last.get("at")) if last else None
            return
        for a in s.get("acks") or []:
            key = (s.get("map_id"), a.get("seq"), a.get("at"))
            if key in self._acks_seen:
                continue
            self._acks_seen.add(key)
            if a.get("status") in ("refused", "stale"):
                await self.c.emit("refusal", cmd=f"nav_{a.get('cmd')}" if a.get("cmd") in ("go_to", "follow") else
                                  "place_" + str(a.get("cmd")), why=f"the base said no: {a.get('say')}",
                                  fix=lane_fix(str(a.get("say"))), source=SOURCE, by_page=None)
            else:
                await self.c.send_all(self.c.note(f"NAV {a.get('cmd')}: {a.get('say')}"))
        last = s.get("last")
        if last and (key := (last.get("job"), last.get("at"))) != self._last_seen:
            self._last_seen = key
            if last.get("status") in NEWS:
                await self.c.emit("refusal", cmd="nav_go", why=f"{last.get('job')} {last.get('status')}: {last.get('why')}",
                                  fix=dict(FIXES["drive"]), source=SOURCE, by_page=None)
            else:
                await self.c.send_all(self.c.note(f"NAV {last.get('job')} {last.get('status')}" +
                                                  (f": {last.get('why')}" if last.get("why") else "")))

    # ---- the commands -----------------------------------------------------------------------------------------
    def place_names(self) -> List[str]:
        return [p["name"] for p in self.places()]

    async def command(self, ws, m: Dict[str, Any]) -> None:
        cmd = m.get("cmd")
        if self.read():  # (the newest status, not the last tick's; its news is not lost to the tick)
            await self.news()
        if cmd == "nav_stop":  # any page, any time: it only makes things safer
            if not self.lane_live():
                return await self.c.refuse(ws, cmd, "no nav lane is running: nothing to stop", fix=dict(events.NOTHING),
                                           source=SOURCE)
            nav_link.post(self.inbox_p, "stop", why=f"STOP BASE from page {self.c.page_of(ws)}")
            return await self.c.send_all(self.c.note("NAV stop sent"))
        if cmd in ("nav_go", "nav_follow"):
            sess = self.c.session or {}
            place = str(m.get("place", "")) if cmd == "nav_go" else None
            why = go_block(lane_live=self.lane_live(), offered=bool(self.status), real=sess.get("arm") == "real",
                           scenario=sess.get("scenario"), gate=motion_gate.state(), homing=self.c.homing,
                           places=self.place_names(), place=place, robot_lane=self.robot_lane())
            if why is None and cmd == "nav_follow" and not (self.status or {}).get("can_follow"):
                why = ("follow needs a person tracker, and this session's base has none", "follow")
            if why is not None:
                return await self.c.refuse(ws, cmd, why[0], fix=dict(FIXES[why[1]]), source=SOURCE)
            if cmd == "nav_go":
                nav_link.post(self.inbox_p, "go_to", place=place)
            else:
                nav_link.post(self.inbox_p, "follow")
            return await self.c.send_all(self.c.note(f"NAV {'go to ' + str(place) if place else 'follow'} sent"))
        if cmd in ("place_teach", "place_forget"):
            return await self.place_cmd(ws, m)
        if cmd in LANDMARK_CMDS:
            return await self.landmark_cmd(ws, m)

    async def landmark_cmd(self, ws, m: Dict[str, Any]) -> None:
        """Accept / rename / reject a suggested place: through the lane while it runs (the one writer of the places),
        else written here."""
        cmd, lid, name = m.get("cmd"), str(m.get("id") or ""), m.get("name")
        op = cmd[len("landmark_"):]
        if not lid:
            return await self.c.refuse(ws, cmd, "which suggestion? (no id)", fix=dict(FIXES["place"]), source=SOURCE)
        if (op == "rename" or name) and (bad := check_name(name)) is not None:
            return await self.c.refuse(ws, cmd, bad, fix=dict(FIXES["place"]), source=SOURCE)
        if self.lane_live():
            nav_link.post(self.inbox_p, "landmark", op=op, id=lid, name=name)
            return await self.c.send_all(self.c.note(f"NAV {cmd} {lid} sent to the session"))
        from roplay.runtime.navigation.landmarks import landmark_cmd
        from roplay.runtime.navigation.places import PlaceMap

        def run():
            pm = PlaceMap(self.map().get("map_id", "map"), self.places_root)
            return landmark_cmd(self.places_root, pm, op, lid, name)
        st, said = await asyncio.get_running_loop().run_in_executor(None, run)
        if st != "done":
            return await self.c.refuse(ws, cmd, said, fix=dict(FIXES["place"]), source=SOURCE)
        self._sem["key"] = None
        await self.c.send_all(self.c.note(f"PLACES: {said}"))
        await self.c.send_all(self.view())

    async def place_cmd(self, ws, m: Dict[str, Any]) -> None:
        cmd, name = m.get("cmd"), m.get("name")
        if (bad := check_name(name)) is not None:
            return await self.c.refuse(ws, cmd, bad, fix=dict(FIXES["place"]), source=SOURCE)
        from roplay.runtime.navigation.places import normalise

        stations = {normalise(s["name"]) for s in self.map().get("stations", [])}
        pose = None
        if cmd == "place_teach":
            if normalise(name) in stations:
                return await self.c.refuse(ws, cmd, f"'{name}' is a venue station (it comes from the venue file): pick "
                                           "another name", fix=dict(FIXES["place"]), source=SOURCE)
            if m.get("x") is not None:
                try:
                    pose = [float(m["x"]), float(m["y"]), float(m.get("yaw") or 0.0)]
                except (TypeError, ValueError, KeyError):
                    pose = [math.nan]
                b = self.map().get("bounds") or [0, 0, 0, 0]
                if not all(math.isfinite(v) for v in pose) or not (b[0] <= pose[0] <= b[2] and b[1] <= pose[1] <= b[3]):
                    return await self.c.refuse(ws, cmd, "that point is off the map", fix=dict(FIXES["place"]), source=SOURCE)
            elif not self.lane_live():
                return await self.c.refuse(ws, cmd, "where the base stands is known only while a nav session runs: click "
                                           "the map to place it instead", fix=dict(FIXES["place"]), source=SOURCE)
        if self.lane_live():  # the lane is the one writer while it runs
            if cmd == "place_teach":
                nav_link.post(self.inbox_p, "teach", name=name, pose=pose)
            else:
                nav_link.post(self.inbox_p, "forget", name=name)
            return await self.c.send_all(self.c.note(f"NAV {cmd} {name!r} sent to the session"))
        loop = asyncio.get_running_loop()
        try:
            said = await loop.run_in_executor(None, self.write_place, cmd, name, pose)
        except ValueError as e:
            return await self.c.refuse(ws, cmd, str(e), fix=dict(FIXES["place"]), source=SOURCE)
        await self.c.send_all(self.c.note(f"PLACES: {said}"))
        await self.c.send_all(self.view())

    def write_place(self, cmd: str, name: str, pose: Optional[List[float]]) -> str:
        """No lane: this desk writes the places file itself (an executor: a file write)."""
        from roplay.runtime.navigation.places import PlaceMap

        pm = PlaceMap(self.map().get("map_id", "map"), self.places_root)
        if cmd == "place_teach":
            p = pm.teach(name, tuple(pose))  # type: ignore[arg-type]
            return f"taught '{p.name}' at x {p.pose[0]:.2f} y {p.pose[1]:.2f} m, facing {math.degrees(p.pose[2]):.0f} deg"
        p = pm.resolve(name)
        if p is None:
            raise ValueError(f"no taught place called {name!r} (venue stations can't be forgotten)")
        pm.forget(p.name)
        return f"forgot '{p.name}'"

    # ---- HTTP -------------------------------------------------------------------------------------------------
    async def map_h(self, request: web.Request) -> web.StreamResponse:
        m = await asyncio.get_running_loop().run_in_executor(None, self.map)
        return web.json_response(m, headers={"Cache-Control": "no-store"})

    def install(self, app: web.Application) -> None:
        app.router.add_get("/nav/map", self.map_h)


def install(app: web.Application, console: Any) -> NavDesk:
    d = NavDesk(console)
    console.navdesk = d
    d.install(app)
    return d
