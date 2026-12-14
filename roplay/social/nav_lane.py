"""The base in the social session: go_to / follow / remember_place beside `act` (checkpoint 2, milestone N1;
docs/research/navigation_plan_1212.md §6).

    attach(session, cfg)   (SocialLive.open calls it last; nothing changes when session.yaml `nav` is off)

What it does, all additive to the session:
- **The tools.** `NavTools` (roplay.runtime.navigation.nav_tools) on a driver for this arm: the twin's kinematic base
  on the session's venue (`TwinDriver`). The real arm has no driver yet (g2base.navigate_to / velocity mode wait for
  robot-day N3 / N7): nothing is offered there and the log says why (honest, like gestures with no player).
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


def attach(session, cfg: Dict, driver=None, places: Optional[PlaceMap] = None) -> Optional[NavTools]:
    """Offer the nav tools in this session (None: off, or no driver for this arm). `driver` / `places`: given
    (tests, the robot later), else the twin's on the configured venue."""
    if not nav_on(cfg):
        return None
    n = cfg["nav"]
    if driver is None:
        if session.real:
            log.info("[voice] social  nav: no base driver on the real arm yet (robot-day N3/N7): not offered")
            session.out["nav"] = {"offered": False, "why": "no driver on the real arm"}
            return None
        driver, venue = twin_driver(cfg)
        places = places or venue_places(venue, n.get("place_aliases"))
    places = places or PlaceMap("session")
    link = os.environ.get(nav_link.LINK_ENV, "").strip().lower() in ON  # the console runs this session (M10)
    if link:  # taught places persist under the console's data (voice or console taught)
        nav_link.load_taught(places, os.environ.get(nav_link.PLACES_ENV))
    brain = session.brain
    tools = NavTools(places, driver, on_done=brain.say_aside)
    wire(brain, tools, cfg)
    if link:
        session.nav_link = nav_link.start_for(tools, places.map_id, on_places=lambda: refresh_specs(brain, tools))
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
    session.out["nav"] = {"offered": True, "speed": {"vx": driver.base.lim.vx, "wz": driver.base.lim.wz}
                          if hasattr(driver, "base") else None, "places": places.names()}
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
