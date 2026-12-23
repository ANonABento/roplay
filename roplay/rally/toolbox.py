"""The ping-pong job on the shared Brain: the smallest hook, the way the table job did it (a ToolBox
subclass + a role YAML; the Brain itself is unchanged).

The decider gets `play_point(zone)` -- call a zone, set the paddle there, hold through the person's
hit, get the outcome back as a receipt -- plus `rest` (paddle back to the tuck) and the usual `say` /
`act`. Between points it talks in character (Hothead / Rookie / Burnout); during a point nothing
it says can move the arm (the rally's reflex listens for stop words only).

    brain = rally_brain(twin_or_robot_rally, "hothead", decider)
    brain.hear("Ready! Forehand?")
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from roplay.orchestrator.brain import Brain
from roplay.orchestrator.tools import Arg, ToolBox, ToolSpec
from roplay.orchestrator.world import WorldState
from roplay.persona import load_persona
from roplay.rally.routine import Rally
from roplay.rally.schemas import RallyReceipt
from roplay.role import load_role
from roplay.robot.interface import Interrupted
from roplay.storage.schemas import Receipt

STATION = "table"
SAY = {
    "blocked": "Blocked it: the ball hit the paddle in the {zone} zone{off}.",
    "passed": "Missed: the ball got past the paddle in the {zone} zone.",
    "human_missed": "Their shot missed ({notes}): your point.",
    "timeout": "No shot came.",
    "aborted": "Point called off ({reason}): {notes}. The arm holds where it is.",
}


class RallySkills:
    """What the toolbox needs from a backend, for the rally (twin or robot)."""

    def __init__(self, rally: Rally, swing_limits=None):
        self.rally = rally
        self.swing_limits = swing_limits  # twin-only arm limits for rallies (None: rallies refused)
        self.said: List[str] = []
        self.acted: List[str] = []
        self.lib: Dict = {}

    def now(self) -> float:
        return self.rally.robot.now()

    def wait(self, dt: float) -> None:
        self.rally.robot.wait(dt)

    def say(self, text: str) -> Receipt:
        self.said.append(text)
        self.rally.robot.say(text)
        return Receipt(tool="say", status="done", say="Said.")

    def act(self, clip: str) -> Receipt:
        self.acted.append(clip)
        return Receipt(tool="act", status="done", say=f"Played {clip}.")

    def play_point(self, zone: str) -> Tuple[Receipt, RallyReceipt]:
        r = self.rally.play_point(zone)
        off = f", {r.contact_offset_m * 100:.0f} cm from its centre" if r.contact_offset_m is not None else ""
        line = SAY[r.outcome].format(zone=zone, off=off, notes=r.notes or "out", reason=r.abort_reason.replace("_", " "))
        score = f" Score: you {r.score_robot}, them {r.score_human}."
        status = {"aborted": "stopped" if r.abort_reason in ("voice_stop_word", "person_in_reach", "person_near") else "refused",
                  "timeout": "failed"}.get(r.outcome, "done")
        data = {k: v for k, v in r.__dict__.items()}
        return Receipt(tool="play_point", args={"zone": zone}, status=status, say=line + score, data=data), r

    def play_rally(self) -> Receipt:
        """Rung 2: return balls until someone misses. Refused unless the robot's cap covers a swing."""
        from roplay.rally.rally_play import play_rally
        from roplay.rally.swing import Limits

        lim = self.swing_limits or Limits(2.5, 25.0, 600.0)
        r = play_rally(self.rally, lim)
        if r.abort_reason == "robot_refused":
            return Receipt(tool="play_rally", status="refused", say=f"Can't rally: {r.notes}.", data=dict(r.__dict__))
        end = {"robot_missed": "you missed one", "return_out": "your return went out",
               "human_missed": "they missed", "returned": "you stopped at the rally cap",
               "timeout": "no ball came", "aborted": f"called off ({r.abort_reason.replace('_', ' ')})"}[r.outcome]
        say = f"Rally over: {r.rally_hits} return(s), then {end}. Score: you {r.score_robot}, them {r.score_human}."
        status = "stopped" if r.outcome == "aborted" else "done"
        return Receipt(tool="play_rally", status=status, say=say, data=dict(r.__dict__))

    def rest(self) -> Receipt:
        """Paddle back to the travel tuck, slowly, the same gated way in reverse."""
        from roplay.sim.view import TRAVEL

        q = {n: TRAVEL[n] for n in self.rally.names if n in TRAVEL}
        try:
            self.rally.robot.reflex = self.rally.reflex
            # the way in, reversed (gate + 14 cm from the table's body on every leg; 12-06: the straight
            # joint line ready -> tuck passed 5 cm from the table's end)
            legs, why = self.rally.route_home(q)
            if legs is None:
                return Receipt(tool="rest", status="refused", say=f"Can't tuck from here: {why.detail}.")
            self.rally.glide(legs)
        except Interrupted as e:
            return Receipt(tool="rest", status="stopped", say=f"Held: {e.reason}.")
        finally:
            self.rally.robot.end_servo()
            self.rally.robot.reflex = None
        return Receipt(tool="rest", status="done", say="Paddle tucked away.")


class RallyWorld(WorldState):
    """The decider's state block for the rally: score, the zones, the last point."""

    def __init__(self, persona, rally: Rally):
        super().__init__([STATION], persona, {})
        self.rally = rally
        self.last: Optional[RallyReceipt] = None
        self.at = STATION

    def render(self, now: float) -> str:
        s = self.rally.score
        last = "none yet" if self.last is None else f"{self.last.outcome} in the {self.last.zone} zone"
        return (f"Score: you {s['robot']}, them {s['human']}   Last point: {last}\n"
                f"Zones you can hold: {', '.join(self.rally.zones)}")


class RallyToolBox(ToolBox):
    def __init__(self, world: RallyWorld, skills: RallySkills, clips=(), job=None):
        super().__init__(world, skills, clips=clips, job=job, tray_at=STATION)
        keep = {k: v for k, v in self.specs.items() if k in ("say", "act")}
        keep["play_point"] = ToolSpec("play_point", "Call a zone, set your paddle there and hold it through their "
                                                    "next shot; returns what happened and the score.",
                                      (Arg("zone", "zone", "where you'll hold the paddle"),))
        keep["play_rally"] = ToolSpec("play_rally", "Play a real rally: hit the ball back until someone misses; "
                                                    "returns how many you returned and the score.")
        keep["rest"] = ToolSpec("rest", "Put the paddle away (tuck the arm) -- when the game is over.")
        self.specs = keep
        self.actions = {}

    def choices(self, kind: str):
        if kind == "zone":
            return list(self.world.rally.zones)
        return super().choices(kind)

    def _menu_word(self, w: str):  # no menu: a zone named in conversation isn't an unfinished order
        return None

    def todo(self) -> str:
        return "when they're ready, call a zone with play_point; after each point react to it in character"

    def _call(self, name: str, args: Dict[str, str]) -> Receipt:
        if name == "play_point":
            zone = args.get("zone", "")
            if zone not in self.world.rally.zones:
                return self._refuse(name, args, f"No zone {zone!r}. Choose: {', '.join(self.world.rally.zones)}.")
            r, rr = self.skills.play_point(zone)
            self.world.last = rr
            return r
        if name == "rest":
            return self.skills.rest()
        if name == "play_rally":
            return self.skills.play_rally()
        return super()._call(name, args)


def rally_brain(rally: Rally, persona: str, decider, ears=None, role: str = "ping_pong", swing_limits=None) -> Brain:
    p = persona if hasattr(persona, "behaviour") else load_persona(persona)
    rl = load_role(role)
    sk = RallySkills(rally, swing_limits)
    w = RallyWorld(p, rally)
    tb = RallyToolBox(w, sk, clips=p.body.clips.all(), job=rl)
    return Brain(tb, decider, rl, p, ears=ears)
