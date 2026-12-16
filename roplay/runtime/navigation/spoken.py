"""A base job's reason in plain spoken words (nav5, dogfood 12-15: an unsupervised go_to said the whole engineering
reason aloud: "go_to drives through the vendor's normal_navi at its own 0.7 m/s (it has no speed input), and our
ceiling is 0.3 m/s until the N4 braking test: run it supervised (ROPLAY_NAV_SUPERVISED=1 ...").

    plain(r)        # NavResult-like (status, why) -> "I'm only allowed to drive there with someone at the stop button"

The drivers keep their technical `why` (the log, the console, the receipts' data); what is said is a short reason a
person in the room can act on. Each reason the drivers give (real_nav, its preflight's g2base / drive_posture parts, the
twin's twin_drive, follow) is recognised by its own marker, most of them the drivers' own constants; anything else is
said by its status alone (FALLBACK), never read out.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

from roplay.runtime.navigation.arrive import NO_PATH
from roplay.runtime.navigation.follow import LOST_LINE
from roplay.runtime.navigation.real_nav import NAVI_SPEED_WHY, NOT_LOCALISED

# (marker in the technical why, lower case; the plain reason). First match wins: the specific ones first (a "not sent
# again: <why>" or "not resumed: <why>" is said by the inner why, which comes later in the same string)
REASONS: Sequence[Tuple[str, str]] = (
    (NAVI_SPEED_WHY.lower(), "I may only drive there with someone at the stop button"),
    (NOT_LOCALISED.lower(), "I'm not sure where I am"),
    ("lost localisation", "I lost track of where I am"),
    ("lost the map pose", "I lost track of where I am"),
    ("no map pose", "I lost track of where I am"),
    ("no pose", "I'm not sure where I am"),
    ("robot not healthy", "I have a fault to clear first"),
    ("robot error", "I have a fault to clear first"),
    ("lost odometry", "I lost track of my wheels"),
    ("no odometry", "I can't read my wheels"),
    ("base not ready", "my wheels aren't ready"),
    ("no obstacle watch", "I can't watch for obstacles right now"),
    ("no lidar", "I can't watch for obstacles right now"),
    ("arms not in the carry pose", "my arms aren't tucked in for driving"),
    ("drive posture", "I couldn't get my body ready to drive"),
    (NO_PATH.lower(), "I couldn't find a way there"),
    ("no route", "I couldn't find a way there"),
    ("dock at the", "I got there, but couldn't line up with it"),
    ("final approach", "I got close, but couldn't line up"),
    ("stayed in the way", "something stayed in the way"),
    ("its own obstacle check", "something was in my way"),
    ("something behind", "something was behind me"),
    ("paus", "I was paused"),
    ("stop:", "someone pressed stop"),
    ("vendor cancelled", "the drive was cancelled from the remote"),
    ("cancelled", ""),  # the person's own stop: nothing to explain
    ("base refused", "my wheels wouldn't take the drive"),
    ("vendor took no", "my wheels wouldn't take the drive"),
    ("cancel call failed", "I'm not sure the wheels stopped"),
    ("cm off", "I didn't get close enough"),
    ("not there after", "it took too long"),
    ("no arrival in", "it took too long"),
    ("not at the path's end", "it took too long"),
    ("too slow", "it took too long"),
    ("a fault", "something went wrong"),
)
# the drivers' lines already said in plain words (follow's): said as they are
PLAIN = (LOST_LINE,)
FALLBACK = {"refused": "I can't drive right now", "blocked": "something was in my way", "stopped": "",
            "failed": "something went wrong", "replan": "I had to change my route"}
FALLBACK_ANY = "something went wrong"


def plain(r) -> str:
    """The reason to say for a base job's end (a NavResult / GoResult / NavTools _Failed: status, why); "" when there
    is nothing to explain (a stop the person asked for)."""
    got = known_reason(str(getattr(r, "why", "") or ""))
    if got is not None:
        return got
    return FALLBACK.get(str(getattr(r, "status", "")), FALLBACK_ANY)


def known_reason(why: str) -> Optional[str]:
    """The plain reason for a driver's why it recognises (REASONS / PLAIN), else None (a line that is already ours)."""
    if why in PLAIN:
        return why
    low = (why or "").lower()
    return next((said for marker, said in REASONS if marker and marker in low), None)


def reason(why: str, status: str = "refused") -> str:
    """`plain` for a bare why (a refusal that has no result object)."""
    return plain(_R(status, why))


class _R:
    def __init__(self, status: str, why: Optional[str]):
        self.status, self.why = status, why or ""


__all__ = ["FALLBACK", "PLAIN", "REASONS", "known_reason", "plain", "reason"]
