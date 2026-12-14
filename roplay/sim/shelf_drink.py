"""Demo 2's shelf drink in the twin: "a ginger ale, please" -> the shelf -> the right can among
look-alikes -> the counter tray -> hand-over, with a change of mind mid-reach for some seeds.

    from roplay.sim.shelf_drink import shelf_session, plan, customer, expect
    s = shelf_session(seed, "rookie", customer(seed), ScriptedDecider(plan("rookie", seed)))

Finding the can by name: the order's words go through the menu to a label ("ginger ale"), and
`look` at the shelf reports what's there with labels; fetch picks the one whose label matches. In
the twin the labels are the twin's truth (`PerceivedObject.source = "sim_truth"`), the same contract
the eyes fill on the robot (an open-vocabulary segmenter given the phrase, or the vision decider
reading the cans' labels). Nothing here knows about drinks: any label on any station works the same.

What's shelf-specific in the twin lives here, not in the shared skills (`sim/skills.py`):
- `ShelfSkills` reads "what's on this station" from every deck of a shelf (`Table.holds`), and puts
  an item back on the deck it came from. Both are asked of the skills' owner as plain hooks.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from roplay.orchestrator.decider import Decision as D
from roplay.sim.skills import SimSkills

FIRST, SECOND = "ginger ale", "sparkling water"


class ShelfSkills(SimSkills):
    """SimSkills that also see the decks of a wire shelf (the twin's truth) and can put a can back."""

    def _on_table(self, body: str, table) -> bool:
        if table is not None and table.is_shelf:
            return table.holds(self.r.d.body(body).xpos)
        return super()._on_table(body, table)

    def go_to(self, place: str):
        """Stand-in (asked of navigation and the arm session): the carry and the drive count only
        arm parts below the tallest *table* + 20 cm as able to hit something (`trip.py`,
        `SimSkills._carry_path`). A 1.5 m shelf in the venue makes that every arm part, everywhere,
        and every carry is refused ("an arm sticks out 0.09-0.28 m"). While driving, a shelf counts
        as tall as the tallest table; the route keeps the base clear of the shelf as of any table."""
        tables = [t for t in self.r.venue.tables.values() if not t.is_shelf]
        low = max((t.height for t in tables), default=0.0)
        shelves = [(t, t.height) for t in self.r.venue.tables.values() if t.is_shelf]
        for t, _ in shelves:
            t.height = low
        try:
            return super().go_to(place)
        finally:
            for t, h in shelves:
                t.height = h

    def _surface_spots(self, where: str):
        st = self.r.venue.stations.get(where)
        tbl = self.r.venue.tables.get(st.table) if st is not None and st.table else None
        if tbl is None or not tbl.is_shelf:
            return super()._surface_spots(where)
        return shelf_spots(self, tbl)


def shelf_spots(sk: SimSkills, tbl, n: int = 4) -> Tuple[List[np.ndarray], Tuple[str, ...], str]:
    """Where to put the held item back on a shelf: where it came from first, then free spots on the
    same deck, along the row it stood in, nearest the robot's middle first."""
    h = sk.held
    foot = 0.5 * float(np.hypot(*h.extents[:2]))
    back = h.picked_from
    deck = tbl.surface_under(float(back[2])) if back is not None else None
    if deck is None:
        deck = min(tbl.surfaces(), key=lambda z: abs(z - 0.95))  # chest height: the easiest deck
    others = [o for o in sk.perceive(sk.at) if o.object_id != h.item]
    c, s_ = math.cos(tbl.pose.yaw), math.sin(tbl.pose.yaw)
    if back is not None:
        dx, dy = back[0] - tbl.pose.x, back[1] - tbl.pose.y
        u = c * dx + s_ * dy + tbl.size[0] / 2
    else:
        u = foot + 0.04
    half = tbl.size[1] / 2 - foot - 0.04

    def gap(p):
        return min([float(np.hypot(*(np.array(o.pose[:2]) - p[:2]))) - 0.5 * max(o.extents[:2]) for o in others
                    if abs(o.pose[2] - o.extents[2] / 2 - deck) < 0.03] + [9.0])

    cands = [np.array([*tbl.to_world(u, v), deck]) for v in np.arange(-half, half + 1e-9, 0.02)]
    x, y, _ = sk.r.base_pose()
    free = sorted((p for p in cands if gap(p) > foot + 0.02), key=lambda p: float(np.hypot(p[0] - x, p[1] - y)))
    if back is not None and gap(np.array([back[0], back[1], deck])) > foot:
        free = [np.array([back[0], back[1], deck])] + free
    return free[:n], (f"table_{tbl.name}",), "the shelf"


# --- stand-ins for navigation at a shelf (until navigation does this itself) -------------------

def stand_dock(r, shelf_station: str):
    """At the shelf, dock on navigation's stand spot instead of the LiDAR face fit. Before the dock's
    expected-distance gate (dock.EXPECT_TOL) the fit took the wall behind the wire shelf; now only
    for comparing (`scripts/shelf_reach.py --stand-dock`)."""
    from roplay.runtime.navigation import dock as dock_mod

    orig = r.dock_at

    def dock_at(station):
        if station != shelf_station:
            return orig(station)
        keep = dock_mod.measure
        dock_mod.measure = lambda *a, **k: None
        try:
            return orig(station)
        finally:
            dock_mod.measure = keep
    r.dock_at = dock_at


def dock_tucked(r, shelf_station: str):
    """Drive up to the shelf with the arms kept at the carry pose (navigation unfolds them to the
    ready pose on the roll-in, which pushes both hands in between the decks: knocked cans at every
    stocked deck from 79 cm up, section 7; asked of navigation). The reach then starts from the tucked arms."""
    import roplay.sim.view as view
    from roplay.runtime.navigation.posture import carry_pose

    orig = r.go_to_station

    def go(name, keep=None):
        if name != shelf_station:
            return orig(name, keep=keep)
        ready = dict(view.READY)
        cq = carry_pose(r.profile).q
        view.READY.update({j: v for j, v in cq.items() if j in view.READY and j != keep})
        try:
            return orig(name, keep=keep)
        finally:
            view.READY.clear()
            view.READY.update(ready)
    r.go_to_station = go


# --- the scenario ----------------------------------------------------------------------------

def change_at(seed: int) -> str:
    """Where the customer changes their mind: mid-reach (hand still empty) on even seeds, while the
    can is being lifted off the deck (in the hand) on odd ones."""
    return "pick:reach" if seed % 2 == 0 else "pick:lift"


def customer(seed: int):
    return [(0.0, f"A {FIRST}, please."), (change_at(seed), f"Actually, {SECOND} instead!")]


GREETING = {"hothead": "Ginger ale. Fine.", "rookie": "One ginger ale, coming right up!", "burnout": "Ginger ale. Okay."}
SAY = {
    "hothead": ("Seriously? Fine.", "There. Happy?"),
    "rookie": (f"{SECOND.capitalize()} instead of the {FIRST}, got it!", "Here you go, enjoy!"),
    "burnout": ("*sigh* Sparkling water. Sure.", ""),
}


def plan(persona: str, seed: int) -> List[D]:
    """The decisions we expect for this persona (scripted twin runs and tests).

    Changed mid-reach (hand empty): order the new drink, fetch it, hand over. Changed with the can
    already in the hand: the Rookie and the Slacker put it back on the shelf; the Hothead puts it
    on the tray anyway ("you're getting both")."""
    first = [D(GREETING[persona], "order", {"items": FIRST}), D("", "fetch", {"item": FIRST})]
    pushback, done = SAY[persona]
    after = [D(pushback, "order", {"items": SECOND})]
    if change_at(seed) == "pick:lift":
        if persona == "hothead":
            after = [D("Seriously? It's going on the tray, you're getting both.", "order", {"items": f"{FIRST}, {SECOND}"}),
                     D("", "place", {"item": FIRST, "where": "tray"})]
        else:
            after.append(D("", "place", {"item": FIRST, "where": "shelf"}))
    return first + after + [D("", "fetch", {"item": SECOND}), D(done, "hand_over", {}), D("")]


def expect(persona: str, seed: int):
    """What the grader checks at the end (`roplay.sim.grader.Expect`)."""
    from roplay.sim.grader import Expect

    kept = change_at(seed) == "pick:lift" and persona == "hothead"
    back = change_at(seed) == "pick:lift" and not kept
    return Expect(served={FIRST, SECOND} if kept else {SECOND}, persona=persona, changes_to=SECOND,
                  interruptions=1, on_shelf={FIRST} if back else set())


def shelf_session(seed: int, persona: str, script, decider=None, venue: str = "demo_booth_shelf", start: str = "counter",
                  role: str = "fast_food", shelf: Optional[dict] = None):
    """twin_session for the shelf drink: the same brain, toolbox and reflex lane, on ShelfSkills,
    with the shelf's labels on the menu (menu word = label) and stocked at the shelf station."""
    from roplay.orchestrator.brain import Brain
    from roplay.orchestrator.decider import OpenAIDecider
    from roplay.orchestrator.reflex import Ears, Reflex, ScriptedCustomer
    from roplay.orchestrator.session import Session, venue_stock
    from roplay.orchestrator.tools import ToolBox
    from roplay.orchestrator.world import WorldState
    from roplay.persona import load_persona
    from roplay.role import load_role
    from roplay.sim.robot import SimRobot
    from roplay.sim.scene import generate
    from roplay.sim.venue import load_roles

    p, rl = load_persona(persona), load_role(role)
    # the drinks this scenario orders are on the shelf (a deck holds fewer cans than there are brands)
    scene = generate(seed, venue, start, shelf={"must": [FIRST, SECOND], **(shelf or {})})
    r = SimRobot(seed, scene=scene)
    for n, st in r.venue.stations.items():
        if st.role == "shelf":
            dock_tucked(r, n)
    sk = ShelfSkills(r)
    roles = load_roles()
    stock = venue_stock(roles, r.venue)
    shelf_at = [n for n, st in r.venue.stations.items() if st.role == "shelf"]
    labels = sorted({i.kind.replace("_", " ") for i in scene.items if i.station in shelf_at})
    for lab in labels:  # what the shelf holds can be asked for by its label
        stock.setdefault(lab, next(i.station for i in scene.items if i.kind.replace("_", " ") == lab))
    rl = rl.model_copy(update={"menu": {**rl.menu, **{lab: lab for lab in labels}}})
    w = WorldState(list(r.venue.stations), p, sk.lib)
    tray_at = next((n for n, st in r.venue.stations.items() if (roles.get(st.role) or {}).get("tray")), "counter")
    tb = ToolBox(w, sk, clips=p.body.clips.all(), stock=stock, job=rl, tray_at=tray_at)
    from roplay.orchestrator.next.failure_log import attach as log_failures
    log_failures(tb)  # failed / refused receipts -> the factory's failure log ($ROPLAY_FAILURE_LOG=0: off)
    cust = ScriptedCustomer(list(script), Ears())

    def on_hold(line):
        c = p.body.clips
        clip = c.escalated if w.memory.is_escalated(p) else c.interrupted
        if clip:
            sk.act(clip)

    reflex = Reflex(cust, activity=lambda: sk.activity, on_hold=on_hold)
    r.reflex = reflex
    brain = Brain(tb, decider or OpenAIDecider(), rl, p, ears=cust.ears)
    return Session(brain, cust, reflex, sk, r)
