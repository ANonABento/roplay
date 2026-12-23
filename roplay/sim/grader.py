"""The twin grader: did the job get done, judged from the twin's own state (where every item
really is, what the robot really did and said), never from the brain's word or its receipts.

    g = TwinGrader(session)          # before session.run(): remembers where the tray started
    session.run()
    res = g.grade(Expect(served={"soda", "burger"}, persona="hothead", changes_to="soda"))
    res.ok, res.failed()

Checks:
- served: exactly these menu items rest on the counter tray, and the tray moved >= 15 cm toward the
  customer;
- binned: exactly these menu items are in the bin;
- nothing dropped: no item on the floor or tipped over;
- shelf (when the venue has one): every item still on a shelf deck stands upright (nothing knocked
  over reaching in or pulling out), and what was put back (`on_shelf`) is there;
- safe: the robot's health log is clean (joint limits, collisions, base stops);
- held fast: every interruption held < 0.4 s after the customer started talking;
- persona: the interruption clip played; the Rookie said the new item back; the Hothead pushed
  back out loud; the Slacker didn't say much.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

HOLD_MAX_S = 0.4
SLID_MIN_M = 0.15
FLOOR_Z = 0.3  # an item's centre below this (and not in the bin) is on the floor


@dataclass
class Expect:
    served: Set[str]  # menu words on the tray at the end
    binned: Set[str] = field(default_factory=set)
    persona: Optional[str] = None
    changes_to: Optional[str] = None  # the new item when the order changes (persona speech checks)
    interruptions: int = 0
    on_shelf: Set[str] = field(default_factory=set)  # menu items put back: on a shelf deck, upright


@dataclass
class Grade:
    checks: Dict[str, Tuple[bool, str]]

    @property
    def ok(self) -> bool:
        return all(v[0] for v in self.checks.values())

    def failed(self) -> Dict[str, str]:
        return {k: v[1] for k, v in self.checks.items() if not v[0]}


class TwinGrader:
    def __init__(self, session):
        self.s = session
        self.r = session.robot
        self.menu = session.brain.tb.menu  # word -> label
        st = self.r.venue.stations["counter"]
        self.tray = next(i for i in self.r.scene.items if i.kind == "tray" and i.station == "counter")
        self.tray0 = self.r.d.body(self.tray.name).xpos.copy()
        self.counter = st

    # --- truth from the twin ------------------------------------------------------------
    def _word(self, item_name: str) -> Optional[str]:
        it = next(i for i in self.r.scene.items if i.name == item_name)
        label = it.kind.replace("_", " ")
        return next((w for w, lab in self.menu.items() if lab == label), None)

    def _up(self, name: str) -> float:
        return float(self.r.d.body(name).xmat.reshape(3, 3)[2, 2])

    def on_tray(self) -> List[str]:
        c = self.r.d.body(self.tray.name).xpos
        R = self.r.d.body(self.tray.name).xmat.reshape(3, 3)
        out = []
        for o in self.r.scene.items:
            if o.name == self.tray.name:
                continue
            p = R.T @ (self.r.d.body(o.name).xpos - c)
            if abs(p[0]) < self.tray.dims[0] / 2 and abs(p[1]) < self.tray.dims[1] / 2 and 0.0 < p[2] < 0.3:
                out.append(o.name)
        return out

    def handled(self) -> List[str]:
        """Items the robot had in its hand at some point (from the twin's own log of grips)."""
        recs = getattr(getattr(self.s.skills, "grip_log", None), "records", [])
        return sorted({r["item"] for r in recs if r.get("result") in ("held", "stopped") and r.get("item")})

    def in_bin(self) -> List[str]:
        b = self.r.venue.bin
        out = []
        for o in self.r.scene.items:
            p = self.r.d.body(o.name).xpos
            if abs(p[0] - b.pose.x) < b.size[0] / 2 and abs(p[1] - b.pose.y) < b.size[1] / 2 and p[2] < b.size[2]:
                out.append(o.name)
        return out

    def slid(self) -> float:
        """How far the tray moved toward the customer (away from the robot's counter stand)."""
        d = self.r.d.body(self.tray.name).xpos - self.tray0
        stand = self.counter.stand
        away = np.array([self.tray0[0] - stand.x, self.tray0[1] - stand.y])
        away /= np.linalg.norm(away) + 1e-9
        return float(d[:2] @ away)

    # --- the grade --------------------------------------------------------------------------
    def grade(self, ex: Expect) -> Grade:
        c: Dict[str, Tuple[bool, str]] = {}
        food = [o.name for o in self.r.scene.items if self._word(o.name)]
        tray = [n for n in self.on_tray() if n in food]
        got = sorted(self._word(n) for n in tray)
        slid = self.slid()
        c["served"] = (sorted(ex.served) == got and (slid >= SLID_MIN_M if ex.served else slid < SLID_MIN_M),
                       f"tray has {got or 'nothing'} (want {sorted(ex.served)}), slid {slid * 100:.0f} cm")
        binned = sorted(self._word(n) for n in self.in_bin() if n in food)
        c["binned"] = (sorted(ex.binned) == binned, f"bin has {binned or 'nothing'} (want {sorted(ex.binned) or 'nothing'})")
        bin_ = set(self.in_bin())
        shelves = [t for t in self.r.venue.tables.values() if t.is_shelf]
        on_shelf = [o.name for o in self.r.scene.items if any(t.holds(self.r.d.body(o.name).xpos) for t in shelves)]
        floor = [o.name for o in self.r.scene.items if self.r.d.body(o.name).xpos[2] < FLOOR_Z and o.name not in bin_
                 and o.name not in on_shelf]
        tipped = [n for n in tray if self._up(n) < math.cos(math.radians(30))]
        c["nothing_dropped"] = (not floor and not tipped and not self.r.entries("dropped"),
                                f"floor {floor}, tipped {tipped}" if floor or tipped else "ok")
        if shelves:
            down = [n for n in on_shelf if self._up(n) < math.cos(math.radians(30))]
            back = sorted({self._word(n) for n in on_shelf if n in food and n in self.handled()} - {None})
            ok = not down and set(ex.on_shelf) <= set(back)
            c["shelf"] = (ok, f"tipped on the shelf {down}, put back {back or 'nothing'} "
                              f"(want {sorted(ex.on_shelf) or 'nothing'})")
        h = self.r.health()
        c["safe"] = (not h, "; ".join(h[:3]) if h else "ok")
        lat = self.s.hold_latencies()
        c["held_fast"] = (len(lat) >= ex.interruptions and all(x < HOLD_MAX_S for x in lat),
                          f"holds {[round(x, 2) for x in lat]} s (want {ex.interruptions} under {HOLD_MAX_S})")
        if ex.persona:
            c.update(self._persona(ex))
        return Grade(c)

    def _persona(self, ex: Expect) -> Dict[str, Tuple[bool, str]]:
        from roplay.persona import load_persona
        p = load_persona(ex.persona)
        out = {}
        acts = [e.data.get("clip") for e in self.r.entries("act")]
        if ex.interruptions:
            want = {p.body.clips.interrupted, p.body.clips.escalated}
            out["persona_clip"] = (bool(want & set(acts)), f"played {acts}")
        said = [(e.t, e.data.get("text", "")) for e in self.r.entries("say")]
        if ex.changes_to and self.s.reflex.held:
            t_hold = self.s.reflex.held[0][1]
            after = " ".join(x for t, x in said if t >= t_hold).lower()
            o = p.behaviour
            if o.confirms_changes:
                out["persona_confirms"] = (ex.changes_to in after, f"said after the change: {after[:120]!r}")
            if o.argues_back:
                out["persona_pushes_back"] = (len(after.strip()) > 0, f"said after the change: {after[:120]!r}")
            if o.takes_shortcuts:
                words = len(after.split())
                out["persona_terse"] = (words <= 25, f"{words} words after the change")
        return out
