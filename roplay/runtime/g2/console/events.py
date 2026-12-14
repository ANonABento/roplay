"""The console's event spine (docs/research/console_redesign_1213.md g1, milestone M0).

One typed stream of what happened, sent to EVERY open page and kept on disk per day, so a refusal is never a log line
only the asking page could see (12-12: "Clear kept refusing with no visible reason").

    {"t": "event", "kind": <KIND>, "seq": n, "boot": <server start>, "at": <robot time>, ...}

kinds and their own fields:
    refusal   cmd, why, fix {label, key? | cmd? | page?}, source, by_page   (source: console / bench / player / brain:
              a call the voice session refused because it is outside the persona x scenario skill set, M6b)
    command   cmd, args, by_page                         (every command a page sent, but the heartbeat)
    state     what ("gate" | "session"), was, now, why
    owner     owner {kind, label}, was                   (who moves the robot: owner_of)
    lease     holder, was, by_page, forced               (which page may command: Lease)
    fault     what, id, text, code, state, by_page        (the robot's own faults: faults.FaultWatch, M3)
              what: raised / cleared (the robot stopped reporting it) / ack / shelve / unshelve / expired / logged /
                    clear_run (the guided Clear fault, M4: ok, why, left)

A fix never moves the robot by itself: `key` names the safety key to hold, `page` a place to open, `cmd` only a
non-motion command (lease_take). The page draws the button; the server still decides.

Cost: an event is a dict and one json.dumps per page (outbox.py); the day file is appended on one worker thread, in
order, never on the event loop (g5: every file touch off the loop).
"""

from __future__ import annotations

import collections
import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional

log = logging.getLogger("roplay.console")

KINDS = ("refusal", "command", "state", "owner", "lease", "fault")
RECENT_N = 200  # events a page is handed when it connects (its Activity drawer's first screen)
DAY_DIR = "events"  # $ROPLAY_DATA/events/YYYYMMDD.jsonl
ARG_KEYS = ("key", "value", "persona", "scenario", "arm", "name", "station", "id", "run", "force", "place", "job", "stage")  # command args kept
ARG_MAX = 80  # characters of one kept argument


def day_file(data: str, at: float) -> str:
    return os.path.join(data, DAY_DIR, time.strftime("%Y%m%d", time.localtime(at)) + ".jsonl")


def command_args(m: Dict[str, Any]) -> Dict[str, Any]:
    """The small, readable part of a command (what Activity shows): never a whole spec or a text blob."""
    out = {}
    for k in ARG_KEYS:
        v = m.get(k)
        if isinstance(v, (bool, int, float)) or v is None:
            if v is not None:
                out[k] = v
        else:
            out[k] = str(v)[:ARG_MAX]
    return out


# ---- the fix for a refusal: what the operator does about it (g1). First match wins; refuse(fix=...) overrides.
KEY_RESET = {"label": "Hold R: reset to the start pose", "key": "R"}
KEY_PAUSE = {"label": "Press Space: pause first", "key": "Space"}
KEY_END = {"label": "Hold E: end the session first", "key": "E"}
TAKE = {"label": "Take control on this page", "cmd": "lease_take"}
WAIT = {"label": "Wait for it to finish (the state line shows it)"}
SETTINGS = {"label": "Open Robot → Settings", "page": "robot/settings"}
SESSION = {"label": "Open Session", "page": "setup"}
SKILLS = {"label": "Open the skill's checks", "page": "factory"}
NOTHING = {"label": "Nothing to do: the robot is not moving"}
STOP_FIRST = {"label": "Press STOP (Esc) first", "key": "Esc"}  # STOP only ever makes things safer
FIXES = [
    (re.compile(r"held by|has control|take control", re.I), TAKE),
    (re.compile(r"not at STOP", re.I), STOP_FIRST),
    (re.compile(r"e-stop pressed", re.I), {"label": "Release the e-stop on the robot (a person, not software)"}),
    (re.compile(r"holds the motion lock", re.I), {"label": "Let it finish, or hold E: END SESSION", "key": "E"}),
    (re.compile(r"no fresh robot report", re.I), {"label": "Open a page that shows robot data (Live), then retry"}),
    (re.compile(r"RESET first|RESET instead|stopped: RESET", re.I), KEY_RESET),
    (re.compile(r"PAUSE first", re.I), KEY_PAUSE),
    (re.compile(r"END SESSION first|already live", re.I), KEY_END),
    (re.compile(r"wait for Ready|^RESET is |^busy|is still running|already \w+ing|while checking", re.I), WAIT),
    (re.compile(r"nothing running|not paused|gate is open", re.I), NOTHING),
    (re.compile(r"speed is|ready_plans|nav_speed|unknown setting|volume is|end of turn|no model|unknown brain", re.I),
     SETTINGS),
    (re.compile(r"persona|scenario|voice model|the arm is", re.I), SESSION),
    (re.compile(r"charger", re.I), {"label": "Unplug the charger"}),
    (re.compile(r"odometry", re.I), {"label": "Turn Odometry on (Live → Layers)"}),
    (re.compile(r"start pose", re.I), {"label": "Robot → Settings: save or pick the start pose", "page": "robot/settings"}),
]
GENERIC = {"label": "See Activity: what happened just before"}


def fix_for(why: str, source: str = "console") -> Dict[str, Any]:
    for rx, fix in FIXES:
        if rx.search(why or ""):
            return dict(fix)
    return dict(SKILLS if source == "bench" else GENERIC)


# ---- who moves the robot now (g6; M1 derives it from `homing`, the gate's activity and the session)
OWNER_HOMING = [  # Console.homing text -> (kind, label)
    (re.compile(r"^playing (.+) on the robot"), "skill", "skill: {0}"),
    (re.compile(r"^driving the base"), "drive", "drive"),
    (re.compile(r"start pose|way home"), "reset", "RESET"),
    (re.compile(r"checking the pose"), "check", "checking the pose"),
    (re.compile(r"saving a pose"), "pose", "saving a pose"),
    (re.compile(r"^clearing a fault"), "clear", "Clear fault (nothing moves)"),
    (re.compile(r"^contact detection"), "contact", "contact detection on / off"),
]
SCRIPT_RX = re.compile(r"\.py$")


def owner_of(homing: Optional[str], active: Optional[str], session_live: bool, gate_open: bool,
             looking: Optional[str] = None, lock_owner: Optional[str] = None,
             nav_job: Optional[str] = None) -> Dict[str, str]:
    """{kind, label}: what moves (or is about to move) the robot. kind: none / session / skill / drive / reset /
    check / pose / look / script. The console's own jobs first (it knows them), then a motion loop reporting itself
    (motion_gate.activity: the voice session's arm, a script run over ssh), then whoever holds the one-mover lock."""
    if homing:
        for rx, kind, label in OWNER_HOMING:
            mt = rx.search(homing)
            if mt:
                return {"kind": kind, "label": label.format(*mt.groups())}
        return {"kind": "console", "label": homing}
    if looking:
        return {"kind": "look", "label": "LOOK NOW"}
    if nav_job:  # the session's base (navdesk.py: "go_to:shelf" / "follow")
        return {"kind": "nav", "label": "nav: " + nav_job.replace("go_to:", "go to ")}
    if active:
        if session_live:
            return {"kind": "session", "label": f"session ({SCRIPT_RX.sub('', active)})"}
        return {"kind": "script", "label": f"script: {SCRIPT_RX.sub('', active)}"}
    if lock_owner:
        return {"kind": "script", "label": f"holds the arm: {lock_owner}"}
    if session_live and gate_open:
        return {"kind": "session", "label": "session (voice)"}
    return {"kind": "none", "label": "none"}


# ---- which page may command (Q4: a lease with force-take; STOP and PAUSE from every page)
# any page, any time (acknowledging or shelving a fault only changes what the pages show, never the robot)
FREE_CMDS = frozenset({"hb", "stop", "pause", "end", "lease_take", "lease_release", "fault_ack", "fault_shelve",
                       "fault_unshelve", "nav_stop"})
# move or start, or change the robot's own safety layer (the guided clear, contact detection on / off: M4)
LEASED_CMDS = frozenset({"start", "go", "resume", "reset", "golive", "drive", "skill_play", "look_now", "fault_clear",
                         "contact_set", "nav_go", "nav_follow"})


class Lease:
    """One page holds control. The first page to command takes a free lease; it is let go when that page closes
    (Spot's lease: released on disconnect). Another page is refused, with "take control" as the fix; taking it
    from a live holder is a force-take and logged. STOP, PAUSE and END SESSION never need it (they only make
    things safer). The dead-man is untouched: every page's heartbeat counts, as before."""

    def __init__(self):
        self.holder: Optional[str] = None

    def check(self, page: str, cmd: str) -> Optional[str]:
        """Why `page` may not send `cmd` now (None: it may; a free lease is then taken by it)."""
        if cmd not in LEASED_CMDS or self.holder in (None, page):
            return None
        return f"page {self.holder} has control: take control on this page first"

    def take(self, page: str) -> Optional[str]:
        """Give the lease to `page`; the page it was taken from (None if it was free or already its)."""
        was = self.holder
        self.holder = page
        return was if was not in (None, page) else None

    def drop(self, page: str) -> bool:
        if self.holder == page:
            self.holder = None
            return True
        return False


class Spine:
    """Makes events (seq, time), keeps the last RECENT_N for pages that connect, appends each to the day file."""

    def __init__(self, data: str, clock: Callable[[], float] = time.time):
        self.data, self.clock = data, clock
        self.boot = round(clock(), 3)  # a page tells a restarted console's seq 1 from the old one
        self.seq = 0
        self.ring: collections.deque = collections.deque(maxlen=RECENT_N)
        self._disk = ThreadPoolExecutor(max_workers=1, thread_name_prefix="events")  # one thread: lines in order
        self._warned = threading.Event()

    def make(self, kind: str, **fields: Any) -> Dict[str, Any]:
        assert kind in KINDS, kind
        self.seq += 1
        ev = {"t": "event", "kind": kind, "seq": self.seq, "boot": self.boot, "at": round(self.clock(), 3), **fields}
        self.ring.append(ev)
        self._disk.submit(self._append, ev)
        return ev

    def recent(self) -> List[Dict[str, Any]]:
        return list(self.ring)

    def _append(self, ev: Dict[str, Any]) -> None:
        path = day_file(self.data, ev["at"])
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "a") as f:
                f.write(json.dumps(ev, default=str) + "\n")
        except OSError as e:
            if not self._warned.is_set():  # once: a full disk must not flood the log
                self._warned.set()
                log.warning("event day file not written (%s): %r", path, e)

    def flush(self) -> None:
        """Wait for the day file to have every event made so far (tests; shutdown)."""
        self._disk.submit(lambda: None).result()

    def close(self) -> None:
        self._disk.shutdown(wait=True)
