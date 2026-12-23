"""Bounded restarts of the rally's sensor processes (pp-robotpath2, 12-22), for roplay.rally.sense_procs.

Before: a dead watch or tracker child was never restarted. A dead watch child reads as a point at the shoulder (fail
closed, right), so the point stopped smoothly, `wait_clear` then waited its 30 s and the stage ended. A dead tracker
child only lost balls, for the rest of the stage.

Now each child has a restart budget: up to RESTARTS per process per stage (the WatchProc / TrackerProc lives one
stage), after a backoff (BACKOFF_S: the first restart 0.5 s after the death, then 2 s, then 5 s). Nothing about the
stop changes:
- a watch child that died, is restarting or has not yet sent a fresh frame of each of its sources (a sensor stamp
  after the restart) still reads as a point at the shoulder: no motion until the new child delivers fresh data;
- a restarted watch child does not learn a new empty-scene mask (somebody is likely near the table now): it reloads
  the mask its predecessor learned with nobody near at the stage's start (`save_mask` / `load_mask`; base_link cells,
  the robot's base has not moved). No mask before -> none after: the still clutter then reads as a person, as before;
- a watch child alive but silent past HUNG_KILL_S (already a stop after its keep_s) is killed, then restarted the same
  way; one that never gets ready within its start timeout is too;
- the budget spent: the child stays dead and the watch reads as a stop for the rest of the stage (as before).

Every death, restart and recovery is printed (stderr) and kept (`events`, in the summaries)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

RESTARTS = int(os.environ.get("ROPLAY_SENSE_RESTARTS", "3"))  # per process per stage; 0: never (the 12-16 behaviour)
BACKOFF_S = (0.5, 2.0, 5.0)  # the wait before restart k (the last repeats)
HUNG_KILL_S = 2.0  # a watch child silent this long (a stop since its keep_s, 0.16-0.35 s) is killed and restarted
SUPERVISE_S = 0.05  # the watch's supervisor thread wakes this often


class Restarts:
    """One child's restart budget and log. `died(now, why)` schedules a restart (once per death); `due(now)` says when
    to spawn; `spawned(now)` / `recovered(now)` log the rest."""

    def __init__(self, name: str, max_n: Optional[int] = None, backoff: Optional[Tuple[float, ...]] = None):
        self.name = name
        self.max_n = RESTARTS if max_n is None else int(max_n)
        self.backoff = tuple(BACKOFF_S if backoff is None else backoff) or (0.0,)
        self.n = 0
        self.at: Optional[float] = None  # a restart is scheduled for this robot time
        self.down_since: Optional[float] = None
        self.gave_up = False
        self.events: List[Dict[str, Any]] = []

    def _log(self, now: float, what: str, **kw) -> None:
        ev = {"t": round(float(now), 3), "proc": self.name, "event": what, **kw}
        self.events.append(ev)
        if len(self.events) > 200:
            del self.events[:100]
        print(f"[rally-sense] {self.name}: {what} {kw if kw else ''}".rstrip(), file=sys.stderr, flush=True)

    def died(self, now: float, why: str) -> None:
        if self.at is not None or self.gave_up:
            return
        self.down_since = now if self.down_since is None else self.down_since
        if self.n >= self.max_n:
            self.gave_up = True
            self._log(now, "dead, no restarts left (reads as a stop for the rest of the stage)", why=why,
                      restarts=self.n)
            return
        wait = self.backoff[min(self.n, len(self.backoff) - 1)]
        self.at = now + wait
        self._log(now, "dead", why=why, restart=f"{self.n + 1}/{self.max_n}", in_s=wait)

    def due(self, now: float) -> bool:
        return self.at is not None and now >= self.at

    def spawned(self, now: float) -> None:
        self.n += 1
        self.at = None
        self._log(now, "restarted", restart=f"{self.n}/{self.max_n}")

    def recovered(self, now: float) -> None:
        down = None if self.down_since is None else round(float(now - self.down_since), 2)
        self.down_since = None
        self._log(now, "fresh data again", down_s=down)

    def summary(self) -> Dict[str, Any]:
        return {"restarts": self.n, "max": self.max_n, "gave_up": self.gave_up, "events": self.events[-20:]}


def save_mask(path: str, mask) -> None:
    """The empty-scene mask (scene_mask.SceneMask) a watch child learned, for a restarted one (atomic write)."""
    keys = {f"k_{k}": np.asarray(v, np.int64) for k, v in mask.keys.items()}
    tmp = f"{path}.tmp.npz"
    np.savez(tmp, voxel=np.float64(mask.voxel), **keys)
    os.replace(tmp, path)


def load_mask(path: str):
    """-> the SceneMask saved by save_mask, or None if there is none (the first child's capture was refused)."""
    from roplay.rally.scene_mask import SceneMask

    if not Path(path).exists():
        return None
    with np.load(path) as z:
        keys = {k[2:]: np.asarray(z[k], np.int64) for k in z.files if k.startswith("k_")}
        return SceneMask(keys, voxel=float(z["voxel"]), info={"reloaded": path})
