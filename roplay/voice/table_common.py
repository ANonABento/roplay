"""What the table job's modules share (roplay.voice.table_live and the table_* modules beside it): the session log,
the constants and the small free helpers. Moved here from table_live.py as they were; table_live still exports
every name.

Not here, on purpose: DATA, PRELOOK_MAX_AGE_S, TORSO and READBACK are read from the environment when table_live is
imported and stay there, with the code that reads them (tests and three_twin set table_live.DATA).
"""

from __future__ import annotations

import logging
import math
import os
from typing import List, Optional

log = logging.getLogger("roplay.voice")

STALE_S = 0.5  # a trip not taken by a moving robot within this is old news (nothing was moving)
# by name: their modules need the GDK
OPERATOR_STOPS = ("MotionStopped", "MotionOwned", "SafetyViolation", "ContactTrip")
# the vendor's contact detection stopped the arm mid-pick (roplay.runtime.g2.pick_guard, vendor_safety.ContactTrip,
# 12-13): said as such, out of service, never a way home on its own -- a person clears the vendor's error and RESETs
CONTACT_TRIP = "ContactTrip"
BUMPED_SAY = "I bumped something and stopped."
# the robot refused, or a person must look before anything moves: no automatic way home either
NO_RECOVER = OPERATOR_STOPS + ("HalRefused", "OutOfRange")
SCENE_REFUSED = "SceneRejected"  # RealG2.check_scene refused a look (a SafetyViolation by class; not out of service)
# A run that left its rehearsed path (RealG2's tube, real_g2._check_tube: "left the rehearsed path") stops there. Since
# 12-10 (safety review D7) the first one doesn't take the arm out of service: the way home is rehearsed in a twin of
# the robot as it is now and run (as after a software error), and the session carries on. A second in a row (no
# finished arm tool between them) holds for the operator as before. Not for an operator STOP, a HAL refusal or a joint
# out of range: those stay with a person.
TUBE_TRIP = "left the rehearsed path"
TUBE_TRIPS_RECOVER = 1  # trips in a row the arm comes back from on its own
STALE_JOINTS = "StaleJoints"  # the joint readings froze mid-move (a MotionStopped: out of service, said as such)
FRESH_TOOLS = ("fetch", "pick")  # tools that reach into the table: on the real arm each needs a fresh look
SEEN_WAIT_MIN_S = 3.0  # the read-back's yes waits at least this for its look of the ordered words (readback.SEEN_WAIT_S)
# the pick rehearsed while the read-back is said and answered (`_rehearse_early`; module doc): 12-15 a pick's rehearsal
# cost 14-16 s per item after the yes. $ROPLAY_EARLY_REHEARSE=0: off (read at each start)
EARLY_ENV = "ROPLAY_EARLY_REHEARSE"

EARLY_WAIT_S = 120.0  # the look step waits at most this long for an early rehearsal still running for its very look


def early_rehearse_on() -> bool:
    return os.environ.get(EARLY_ENV, "1").strip().lower() not in ("0", "off", "false", "no")
STILL_TOOLS = ("order", "say", "look", "fetch", "recall")  # tools that move nothing themselves (fetch's steps do)
CLEAR_WORD = "everything"  # the order word for "clear the table" (roplay.orchestrator.tools.CLEAR_WORDS)
CLEAR_PHRASE = "the thing"  # ... the eyes' phrase for it: any thing the hand could hold (eyes.objects.find)
QUEUE_MAX = 12  # items one request may take in a row (a look that keeps finding things: a loop guard)
TWIN_TRUTH = "twin truth (drop check not exercised)"
TWIN_ON_TABLE_TOL_M = 0.03  # m: a twin item's centre within this of resting height (upright or lying) is on the table  # the label of a twin-arm drop's simulator fallback
STAGE_LINES = ("Let me take a look.", "Practising it first.", "Here goes.")  # said for a request's first item only
SLOW_LOOK_LINE = "Still looking."  # said once when a look runs past twice this session's usual (VO-14)
# -- waits derived from this session's own measurements (audit VO-14 / VO-23); until enough are measured, the
# old fixed waits stand. All are caps: nothing waits longer than before.
MEASURED_MIN = 3  # measurements before a wait is derived from them
LOOK_GRACE_S = 10.0  # s past the eyes' own timeout an early look is still waited for (the eyes kill it by then)
SLOW_LOOK_X = 2.0  # a look running past this x the session's p95 look time is slow: said and logged
FRAME_WAIT_X = 3.0  # the frame before the pick is waited for this x the session's p95 capture time ...
FRAME_WAIT_MIN_S = 5.0  # ... at least (a capture subprocess starting cold) ...
FRAME_WAIT_MAX_S = 30.0  # ... and at most (the fixed wait before 12-08)
FRAME_WAIT_FIRST_S = 90.0  # grab_before(wait=True) with nothing measured yet (as before)
# before a look, the last motion record must be this far in the past (freshlook counts a frame as after the
# motion only then) -- waited for at most SETTLE_MAX_S (VO-15 / RT-59: named; the margin is the gate's own)
SETTLE_MAX_S = 5.0
SETTLE_POLL_S = 0.05


def p95(xs) -> Optional[float]:
    """The 95th percentile of a short list (nearest rank), None when empty."""
    xs = sorted(float(x) for x in xs)
    if not xs:
        return None
    return xs[min(len(xs) - 1, int(math.ceil(0.95 * len(xs))) - 1)]


def _far_hit(hits) -> Optional[dict]:
    """The eyes' hit for a named thing they see on the table past the arms' reach (objects.Hit.far), or None."""
    return next((h for h in hits or [] if isinstance(h, dict) and h.get("far")), None)


def library_words() -> List[str]:
    """Each object library category's first name ("can", "cup", "cube", ...): the words a person most likely uses
    for things on a table before any look named them."""
    try:
        from roplay.library import load_objects

        return [c.names[0].lower() for c in load_objects().categories.values() if c.names]
    except Exception:  # noqa: BLE001 -- words are a bonus
        log.debug("no object library words", exc_info=True)
        return []


def _scene_items(path: str):
    from roplay.sim.tabletop import load

    return load(path).items
