"""Find a place that isn't seen from here, then go (nav-goto2 step 3, `ROPLAY_NAV_SEEK=1`, off by default).

"Go to the conveyor belt" when the look-around at home never saw one (nav-simbench: 9 of 48 stations stood in another
room): today the lane says it doesn't know the place. With the flag the robot looks for it, cheapest first, and stops
the moment it is seen:
1. **the landmark memory**: a sighting of that kind kept in landmarks.json (a suggestion not accepted yet, or rejected:
   skipped) -> its stand spot, nothing driven to find it;
2. **short exploration**: frontier exploration (explore.Explorer: our velocity drives, every watch) with the landmark
   rig looking on the way (SPARSE looks), checked every CHECK_S; seen (a suggestion of that kind, its stand spot on
   free floor) -> the exploration ends there, at once. At most `budget_s` (SEEK_BUDGET_S).
3. what it saw is kept (landmarks.json) and accepted as places (look_around.accept), so the go_to that follows uses
   the place's own anchor (stand-off, aim, final approach).

`seek(...)` -> SeekResult (found / not_found / stopped, the label, how, seconds, the exploration's result). The caller
resolves the words again (place_words) and drives.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple
from roplay.runtime.g2.swallowed import swallowed

SEEK_ENV = "ROPLAY_NAV_SEEK"
SEEK_BUDGET_S = 180.0  # s of exploration at most (the bench's explore_go gave 300; 5 of 9 found within 27-79 s)
CHECK_S = 2.0  # s between checks of the landmark map for the kind
BOUND_M = 8.0  # m round where the seek starts: the explored area's half side when the caller gives no bound


def seek_on(env=None) -> bool:
    return (os.environ if env is None else env).get(SEEK_ENV, "") == "1"


@dataclass
class SeekResult:
    status: str  # found / not_found / stopped
    label: str
    how: str = ""  # memory / explore
    t: float = 0.0
    explore: object = None
    events: List[str] = field(default_factory=list)


def in_memory(label: str, landmarks) -> bool:
    return any(o.get("label") == label and o.get("status") != "rejected" and o.get("stand") for o in landmarks)


def seek(driver, rig, label: str, map_id: str, root, places, scans: Callable, profile, base_z: float,
         bound: Optional[Tuple[float, float, float, float]] = None, budget_s: float = SEEK_BUDGET_S,
         clock: Callable[[], float] = time.monotonic, wait=None, cancel: Optional[threading.Event] = None,
         log: Callable[[str], None] = print) -> SeekResult:
    """Look for a `label` landmark (module doc). `rig`: a landmarks.LandmarkRig (attach / lmap / wait_idle);
    `scans`: the LiDAR sweeps; `bound`: the area to explore (map frame), else BOUND_M round the base."""
    from roplay.runtime.navigation import look_around as la
    from roplay.runtime.navigation.explore import Explorer, standable
    from roplay.runtime.navigation.landmarks import LandmarkStore

    t0 = clock()
    wait = wait or (lambda ev, s: ev.wait(s))
    cancel = cancel or threading.Event()
    store = LandmarkStore(map_id, root)
    if in_memory(label, store.items):
        la.accept(map_id, root, places)
        return SeekResult("found", label, "memory", clock() - t0)
    p = driver.pose()
    if bound is None:
        bound = (p[0] - BOUND_M, p[0] + BOUND_M, p[1] - BOUND_M, p[1] + BOUND_M)
    ex = Explorer(driver, scans, profile, base_z, bound, budget_s=budget_s, clock=clock, wait=wait, log=log)
    rig.attach(ex, driver)
    stop = threading.Event()
    found = {"t": None}

    def watcher():
        ev = threading.Event()
        while not stop.is_set():
            wait(ev, CHECK_S)
            if cancel.is_set():
                stop.set()
                break
            try:
                if any(s.label == label for s in rig.lmap.suggestions(standable(ex.grid))):
                    found["t"] = clock()
                    stop.set()
            except Exception as swx:  # noqa: BLE001 -- the next check
                swallowed("seek: landmark check", swx, logger="roplay.nav")
    th = threading.Thread(target=watcher, daemon=True)
    th.start()
    tight0 = getattr(driver, "tight_now", None)
    if tight0 is not None:
        driver.tight_now = True  # (the squeeze on while exploring: the doors to the other rooms are narrower than the
        #                          smart mode's envelope -- without it the exploration never left the room it began in)
    try:
        res = ex.run(stop)
    finally:
        stop.set()
        th.join(CHECK_S + 1.0)
        if tight0 is not None:
            driver.tight_now = tight0
    try:
        rig.wait_idle()
    except Exception as swx:  # noqa: BLE001
        swallowed("seek: wait for the look rig", swx, logger="roplay.nav")
    sugg = rig.lmap.suggestions(standable(ex.grid))
    store.update(sugg)
    la.accept(map_id, root, places)
    events = [f"seek {label}: exploration {res.status} ({res.why}), {len(sugg)} landmarks"]
    if cancel.is_set():
        return SeekResult("stopped", label, "explore", clock() - t0, res, events)
    ok = any(s.label == label for s in sugg)
    log(f"[seek] {label}: {'found' if ok else 'not found'} in {clock() - t0:.0f} s ({res.status})")
    return SeekResult("found" if ok else "not_found", label, "explore", clock() - t0, res, events)


__all__ = ["SEEK_BUDGET_S", "SeekResult", "in_memory", "seek", "seek_on"]
