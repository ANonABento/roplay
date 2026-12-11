"""Run a customer script against the brain on a backend, with the reflex lane wired in.

    from roplay.orchestrator.session import twin_session
    s = twin_session(seed=0, persona="hothead", script=[(0.0, "A burger on a tray, please."),
                                                       ("pick:lift", "Actually, a soda instead!")])
    s.run()
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

from roplay.orchestrator.brain import Brain, Turn
from roplay.orchestrator.decider import Decider
from roplay.orchestrator.reflex import Ears, Reflex, ScriptedCustomer, Trigger
from roplay.orchestrator.tools import ToolBox
from roplay.orchestrator.world import WorldState
from roplay.persona import load_persona
from roplay.role import load_role

IDLE_STEP_S = 0.1  # s: the idle loop's step while idle hooks run (the pose gate's 10 Hz)


@dataclass
class Session:
    brain: Brain
    customer: ScriptedCustomer
    reflex: Reflex
    skills: object
    robot: object = None
    turns: List[Turn] = field(default_factory=list)
    # called with the time while idle, at least every IDLE_STEP_S (the sight lane, deferred gestures:
    # roplay.orchestrator.sight.attach_twin); none: the loop is exactly as before
    idle_hooks: List[Callable[[float], None]] = field(default_factory=list)

    def run(self, timeout: float = 900.0) -> List[Turn]:
        sk, ears = self.skills, self.customer.ears
        while sk.now() < timeout:
            self.customer.poll(sk.now(), getattr(sk, "activity", ""))
            for h in self.idle_hooks:
                h(sk.now())
            lines = ears.take(sk.now())
            if lines:
                self.reflex.mark_heard_while_idle()
                self.turns.append(self.brain.hear(" ".join(lines)))
                continue
            if self.customer.done() and not ears.pending():
                break
            nxt = [t for t in (ears.next_ready(), self.customer.next_time()) if t is not None]
            if not nxt:
                break  # the rest of the script waits for something the robot isn't doing
            step = max(0.05, min(nxt) - sk.now())
            sk.wait(min(step, IDLE_STEP_S) if self.idle_hooks else step)
        return self.turns

    def hold_latencies(self) -> List[float]:
        """Speech onset -> robot held and settled, per interruption (s)."""
        out = []
        for ln, fired in self.reflex.held:
            stop = next((r for t in self.turns for s in t.steps for r in ([s.receipt] if s.receipt else [])
                         if r.status == "stopped" and abs(r.data.get("held_at", -1) - fired) < 1e-6), None)
            if stop is None:  # inside a routine: find it in the toolbox log
                stop = next((r for r in self.brain.tb.log if r.status == "stopped"
                             and abs(r.data.get("held_at", -1) - fired) < 1e-6), None)
            settle = stop.data.get("settled_s", 0.0) if stop else 0.0
            out.append(fired - ln.onset + settle)
        return out


def venue_stock(venue_roles: dict, venue) -> dict:
    """item label -> station that keeps it (from configs/venues/roles.yaml)."""
    out = {}
    for name, st in venue.stations.items():
        for kind in (venue_roles.get(st.role) or {}).get("items", {}) or {}:
            out.setdefault(kind.replace("_", " "), name)
    return out


def twin_session(seed: int, persona: str, script: Sequence[Tuple[Trigger, str]], decider: Optional[Decider] = None,
                 venue: str = "demo_booth", start: str = "counter", role: str = "fast_food") -> Session:
    from roplay.orchestrator.decider import OpenAIDecider
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.venue import load_roles

    p, rl = load_persona(persona), load_role(role)
    r = SimRobot(seed, venue, start=start)
    sk = SimSkills(r)
    w = WorldState(list(r.venue.stations), p, sk.lib)
    clips = p.body.clips.all()
    roles = load_roles()
    tray_at = next((n for n, st in r.venue.stations.items() if (roles.get(st.role) or {}).get("tray")), "counter")
    tb = ToolBox(w, sk, clips=clips, stock=venue_stock(roles, r.venue), job=rl, tray_at=tray_at)
    from roplay.orchestrator.next.failure_log import attach as log_failures
    log_failures(tb)  # failed / refused receipts -> the factory's failure log ($ROPLAY_FAILURE_LOG=0: off)
    customer = ScriptedCustomer(list(script), Ears())

    def on_hold(line):  # the reflex lane's body language: no LLM, right away
        c = p.body.clips
        clip = c.escalated if w.memory.is_escalated(p) else c.interrupted
        if clip:
            sk.act(clip)

    reflex = Reflex(customer, activity=lambda: sk.activity, on_hold=on_hold)
    r.reflex = reflex
    brain = Brain(tb, decider or OpenAIDecider(), rl, p, ears=customer.ears)
    s = Session(brain, customer, reflex, sk, r)
    from roplay.orchestrator.sight import attach_twin
    attach_twin(s, r, r.scene, persona=persona)  # gestures through act; sight if a person is in the scene (sight.yaml)
    return s
