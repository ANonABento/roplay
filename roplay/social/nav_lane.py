"""The base in the social session: go_to / follow / remember_place beside `act` (checkpoint 2, milestone N1;
docs/research/navigation_plan_1212.md §6).

    attach(session, cfg)   (SocialLive.open calls it last; nothing changes when session.yaml `nav` is off)

What it does, all additive to the session:
- **The tools.** `NavTools` (roplay.runtime.navigation.nav_tools) on a driver for this arm: the twin's kinematic base
  on the session's venue (`TwinDriver`), or -- `$ROPLAY_NAV_DRIVER=fake` -- the robot's driver
  (`real_nav.RealNavDriver`) on the fake vendor GDK, so the twin lane runs the robot's code path. On the real arm the
  robot's driver is offered only with `$ROPLAY_NAV_REAL=1` (12-14; the runbook's N2/N3 first): the vendor SLAM's map,
  its places (`$ROPLAY_DATA/robot/maps/<map id>/places.json`), normal_navi under the gate and our watch. Without it
  nothing is offered and the log says why (honest, like gestures with no player). Follow on the robot needs a person
  tracker (`$ROPLAY_NAV_FOLLOW=1`, the head feed + LiDAR; runbook N6/N8): refused without it.
- **The toolbox.** The nav specs join the session's (`SocialToolBox.nav`): the model picks go_to's place from the known
  names (an enum); a call goes to NavTools, which matches loosely and never guesses.
- **Off the turn.** A drive runs on its own thread; its end ("I'm at the shelf.") is said off the turn
  (`SocialBrain.say_aside`), like a gesture's apology.
- **Barge-in.** `NavTools.job()` is the brain's job while the base moves (`SocialBrain.gesture_job` reads it after the
  gesture runner), so the barge-in judge treats a drive like a gesture: a stop word, a "no" or a correction stops the
  base (`stop_gesture` -> NavTools.stop -> the drive loop's next 50 ms tick brakes); other speech is answered while it
  drives. A word that holds while a reply is spoken trips the reflex (run.py's "hold" hook): that stops the base too.
- **The console.** PAUSE stops the base (the real robot's gate does it below us too: g2base).
"""

from __future__ import annotations

import logging
import os
from typing import Dict, Optional

from roplay.runtime.navigation import nav_link
from roplay.runtime.navigation.base_limits import Limits
from roplay.runtime.navigation.nav_tools import NavTools, TwinDriver, nav_specs
from roplay.runtime.navigation.places import PlaceMap

log = logging.getLogger("roplay.voice")
ON = ("1", "true", "on", "yes")
OFF = ("0", "false", "off", "no")


def nav_on(cfg: Dict) -> bool:
    """session.yaml `nav`: $ROPLAY_NAV (1 / 0) over its `default`."""
    n = cfg.get("nav") or {}
    v = os.environ.get(n.get("env", "ROPLAY_NAV"), "").strip().lower()
    return True if v in ON else False if v in OFF else bool(n.get("default", False))


def nav_limits(cfg: Dict) -> Limits:
    """The base speed setting: $ROPLAY_NAV_SPEED over session.yaml nav.speed (base_limits.SPEEDS)."""
    n = cfg.get("nav") or {}
    return Limits.named(os.environ.get(n.get("speed_env", "ROPLAY_NAV_SPEED"), "").strip() or n.get("speed", ""))


def venue_places(venue, aliases: Optional[Dict] = None) -> PlaceMap:
    """The venue's stations as places (plan §1 "from the venue"), with the names people use for them."""
    pm = PlaceMap(venue.venue_id)
    for name, st in venue.stations.items():
        pm.teach(name, (st.stand.x, st.stand.y, st.stand.yaw), kind="station", aliases=(aliases or {}).get(name, ()))
    return pm


def twin_driver(cfg: Dict, venue=None, pose=None):
    """The twin's driver: the kinematic base at the venue's home (or `pose`), at the configured speed."""
    from roplay.runtime.navigation.twin_drive import KinematicBase
    from roplay.sim.venue import load_venue

    n = cfg.get("nav") or {}
    venue = venue or load_venue(n["venue"])
    home = pose or (venue.home.x, venue.home.y, venue.home.yaw)
    return TwinDriver(KinematicBase(pose=home, lim=nav_limits(cfg)), venue, speedup=float(n.get("speedup", 1.0))), venue


REAL_ENV = "ROPLAY_NAV_REAL"  # "1": the real arm's session offers the robot's base driver (real_nav)
DRIVER_ENV = "ROPLAY_NAV_DRIVER"  # "fake": the twin lane drives real_nav on the fake vendor GDK (twin proof)
FOLLOW_ENV = "ROPLAY_NAV_FOLLOW"  # "1": follow on the robot (head feed + LiDAR person tracker; runbook N6 / N8)


def _env_on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ON


def robot_driver(session, cfg: Dict):
    """(driver, places, map info) on the real arm: real_nav on the session's GDK, the vendor map's places."""
    from roplay.runtime.navigation import real_nav

    r = session.robot
    g2 = r.g2  # g2common (its `gdk` module and `health`)
    person = None
    if _env_on(FOLLOW_ENV):
        try:
            from roplay.runtime.g2.head_feed import real_feed
            from roplay.perception.eyes.scene import HeadFrames

            feed = real_feed(r)

            def frames():
                if feed.frames() is None or (dp := feed.depth()) is None or dp.raw is None:
                    return None
                return HeadFrames(None, [dp.raw], dict(dp.joints or {}))
            person = "pending"  # built below on the driver's own LiDAR reader
        except Exception as e:  # noqa: BLE001 -- follow refused, go_to still offered
            log.warning("[voice] social  nav: no person tracker for follow: %s: %s", type(e).__name__, e)
    d = real_nav.robot_driver(g2.g, r, r.gate, g2.health, nav_limits(cfg),
                              log=lambda s: log.info("[voice] base    %s", s))
    if person == "pending":
        d.person = real_nav.TrackerSource(real_nav.head_lidar_detect(frames, d.guard.scans, r.profile, d.guard.watch.base_z))
    map_id = d.v.map_id()
    try:
        grid = d.v.grid(map_id)
    except Exception as e:  # noqa: BLE001 -- the console draws no grid, the places still work
        grid = {"map_id": map_id, "error": f"{type(e).__name__}: {e}"}
    return d, real_nav.robot_places(map_id), grid


def fake_robot_driver(cfg: Dict, venue):
    """The twin lane's real_nav on the fake vendor, localised at the venue's home (its map frame = the venue's)."""
    from roplay.runtime.navigation.fake_vendor import FakeWorld, fake_driver

    n = cfg.get("nav") or {}
    home = (venue.home.x, venue.home.y, venue.home.yaw)
    w = FakeWorld(speedup=float(n.get("speedup", 1.0)), start=(0.0, 0.0, 0.0)).start()
    w.map_origin = (0.0, 0.0, 0.0)
    w.true = home
    d, _, _ = fake_driver(w, lim=nav_limits(cfg), supervised=True, log=lambda s: log.info("[voice] base    %s", s))
    d.on_close.append(w.close)
    d.world = w  # (the twin benches read the fake's truth: its speed, its calls)
    return d


def attach(session, cfg: Dict, driver=None, places: Optional[PlaceMap] = None) -> Optional[NavTools]:
    """Offer the nav tools in this session (None: off, or no driver for this arm). `driver` / `places`: given
    (tests), else the robot's (real arm, $ROPLAY_NAV_REAL=1) or the twin's on the configured venue."""
    if not nav_on(cfg):
        return None
    n = cfg["nav"]
    map_info = None
    link = os.environ.get(nav_link.LINK_ENV, "").strip().lower() in ON  # the console runs this session (M10)
    if driver is None:
        if session.real:
            if not _env_on(REAL_ENV):
                log.info("[voice] social  nav: the robot's base driver is off (%s=1 after the runbook's N2/N3): "
                         "not offered", REAL_ENV)
                session.out["nav"] = {"offered": False, "why": f"robot driver off ({REAL_ENV})"}
                return None
            try:
                driver, places, map_info = robot_driver(session, cfg)
            except Exception as e:  # noqa: BLE001 -- the session goes on without the base
                log.warning("[voice] social  nav: the robot's base driver could not start: %s: %s", type(e).__name__, e)
                session.out["nav"] = {"offered": False, "why": f"robot driver: {type(e).__name__}: {e}"}
                return None
        else:
            driver_v, venue = twin_driver(cfg)
            places = places or venue_places(venue, n.get("place_aliases"))
            driver = fake_robot_driver(cfg, venue) if os.environ.get(DRIVER_ENV, "").strip() == "fake" else driver_v
    places = places or PlaceMap("session")
    if link and getattr(driver, "kind", "twin") != "robot":  # taught places persist under the console's data
        nav_link.load_taught(places, os.environ.get(nav_link.PLACES_ENV))
    brain = session.brain
    tools = NavTools(places, driver, on_done=brain.say_aside)
    wire(brain, tools, cfg)
    if link:
        session.nav_link = nav_link.start_for(tools, places.map_id, on_places=lambda: refresh_specs(brain, tools),
                                              map_info=map_info)
    reflex = session.reflex
    moving, on_trip = reflex.moving, reflex.on_trip
    reflex.moving = lambda: tools.job() is not None or moving()
    reflex.on_trip = lambda: (tools.stop(f"hold: {reflex.last_why}"), on_trip() if on_trip else None)
    on_system = session.on_system

    def system(what: str) -> None:
        if what == "pause":
            tools.stop("console: paused")
        on_system(what)
    session.on_system = system
    if session.real:
        brain.on_system = system
    session.nav = tools
    lim = getattr(getattr(driver, "base", None), "lim", None) or getattr(driver, "lim", None)
    session.out["nav"] = {"offered": True, "driver": getattr(driver, "kind", "twin"),
                          "speed": {"vx": lim.vx, "wz": lim.wz} if lim is not None else None, "places": places.names()}
    if getattr(driver, "kind", "") == "robot" and session.real:  # arms and wheels take turns (RealG2._need_motion)
        session.robot.base_busy = tools.job
    log.info("[voice] social  nav: go_to / follow / remember_place offered; places: %s", ", ".join(places.names()))
    return tools


def refresh_specs(brain, tools: NavTools) -> None:
    """A place taught or forgotten from the console: go_to's description lists the known places again (the enum
    itself is read live: SocialToolBox.choices)."""
    tb = brain.tb
    new = nav_specs(tools.places)
    tb.specs.update({k: v for k, v in new.items() if k in tb.specs})
    tb.offered.update({k: v for k, v in new.items() if k in tb.offered})


def wire(brain, tools: NavTools, cfg: Dict) -> None:
    """The brain side alone (no session): the specs, the dispatch, the barge-in's job and stop, the prompt line."""
    tb = brain.tb
    tb.nav = tools
    specs = nav_specs(tools.places)
    tb.offered.update(specs)
    tb.specs.update(specs)
    brain.nav = tools
    stop = getattr(brain, "stop_gesture", None)

    def stop_all(why: str) -> None:  # a stop word stops whatever moves: the base and the gesture
        tools.stop(why)
        if callable(stop):
            stop(why)
    brain.stop_gesture = stop_all
    line = ((cfg.get("nav") or {}).get("prompt_line") or "").strip()
    if line and line not in brain.system:
        brain.system = f"{brain.system}\n\n{line}"
