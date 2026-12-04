"""Demo 1 live: a person talks, the robot clears the table -- the voice loop drives the table job.

The brain, toolbox and arm code are the table job's (`roplay.orchestrator.table_job`, and on the
robot `RealG2` + `RehearsedSkills`, as `talk_table --real` runs them); this module only joins them
to a live voice session:

- **Hold on speech.** The voice loop's barge-in "hold" (a real word over the robot, while it talks
  *or* moves) trips `LiveReflex`; the arm holds on its next control tick, the tool's receipt says
  "stopped", and the brain stops deciding -- the person's words come next, as the next turn.
- **Safety first.** An operator stop (PAUSE/STOP) or a safety violation leaves the arm where it is
  for the human and refuses every further tool; a software error retreats up, then home, then the
  same. The brain is told, so it can tell the person.
- **Home at the end.** `close()` (session over, SIGTERM from the console) holds any move in flight,
  waits for the brain, takes the arm home, and logs the session to $ROPLAY_DATA/a4/<time>_live_*.json.

    table = TableLive.open("data/robot/a4/demo_table.yaml", persona, decider, arm="twin")
    respond = BrainVoice(table.brain)
    interrupt.on("hold", table.reflex.trip)
    ...
    table.close(respond)
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

log = logging.getLogger("roplay.voice")

DATA = Path(os.environ.get("ROPLAY_DATA", "/data/roplay"))
STALE_S = 0.5  # a trip not taken by a moving robot within this is old news (nothing was moving)
OPERATOR_STOPS = ("MotionStopped", "SafetyViolation")  # by name: their modules need the GDK


class LiveReflex:
    """The robot's reflex hook for a live session. `trip()` comes from the voice loop's thread; the
    robot calls the hook every control tick while it moves (the brain's thread) and holds when it
    returns a reason. A trip while nothing moves is dropped after `STALE_S` -- the next move must
    not stop for words said before it began."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self.clock = clock
        self._lock = threading.Lock()
        self._trip: Optional[tuple] = None  # (why, when)
        self.held: List[Dict[str, Any]] = []  # each hold: why, robot time
        self.moving: Callable[[], bool] = lambda: False
        self.on_trip: Optional[Callable[[], None]] = None  # while moving: stop the brain deciding
        # the brain's turn was cut (the person barged in, maybe while the move was still being
        # planned, when a trip is dropped as old news): the move in flight holds too -- their words
        # come next, and the next turn must not wait out a whole fetch (12-04 robot day)
        self.cancelled: Callable[[], bool] = lambda: False

    def trip(self, why: str = "the person started talking") -> None:
        with self._lock:
            self._trip = (why, self.clock())
        if self.moving():
            log.info("[voice] arm     hold: %s", why)
            if self.on_trip is not None:
                self.on_trip()

    def __call__(self, now: float) -> Optional[str]:
        with self._lock:
            t, self._trip = self._trip, None
        if t is None or self.clock() - t[1] > STALE_S:
            if not self.cancelled():
                return None
            t = ("the person cut in",)
        self.held.append({"why": t[0], "t": round(now, 3)})
        return t[0]


class TableLive:
    """The table job behind a live voice session: `brain`, `reflex`, `close()`."""

    def __init__(self, brain, skills, robot, reflex: LiveReflex, meas, real: bool, home: Optional[dict],
                 scene_path: str):
        self.brain, self.skills, self.robot, self.reflex = brain, skills, robot, reflex
        self.meas, self.real, self.home, self.scene_path = meas, real, home, scene_path
        self.down: Optional[str] = None  # why the arm is out of service (operator stop, error)
        self.out: Dict[str, Any] = {}
        self.t0 = time.time()
        self._closed = False
        self._log_path: Optional[Path] = None
        reflex.moving = lambda: bool(getattr(skills, "activity", ""))
        reflex.on_trip = brain.cancel.set  # the person is talking: their words come next, no new decision
        reflex.cancelled = brain.cancel.is_set
        tb = brain.tb
        self._call = tb.call
        tb.call = self.call  # every tool goes through the guard

    # -- building --------------------------------------------------------------------------------
    @classmethod
    def open(cls, scene_path: str, persona, decider, arm: str = "twin", arms=("right",)) -> "TableLive":
        """`arm`: "twin" (a simulated robot on the measured table; anywhere) or "real" (the Thor:
        the GDK, the motion gate open -- console START -- and every pick rehearsed in a twin first)."""
        from roplay.orchestrator.reflex import Ears
        from roplay.orchestrator.table_job import table_brain
        from roplay.sim.skills import SimSkills
        from roplay.sim.tabletop import load, to_scene

        meas = load(scene_path)
        reflex = LiveReflex()
        if arm == "real":
            robot = _real_robot(to_scene(meas))
            from roplay.runtime.g2.rehearsed import RehearsedSkills

            sk = RehearsedSkills(robot, stationary=True, allow_torso=False, arms=list(arms))
        elif arm == "twin":
            from roplay.runtime.g2.pick_place import SNAPSHOT, _snapshot_joints
            from roplay.sim.robot import SimRobot

            robot = SimRobot(seed=0, scene=to_scene(meas, 0), sensor_noise=False,
                             start_joints=_snapshot_joints(SNAPSHOT))
            sk = SimSkills(robot, stationary=True, allow_torso=False, arms=list(arms))
        else:
            raise ValueError(f"arm is twin or real, not {arm!r}")
        names = [j for a in robot.profile.arms.values() for j in a.joints] if arm == "twin" else robot.arm_joints
        home = dict(zip(names, robot.joint_positions(names), strict=True))
        if arm == "real":
            _save_home(home)
        brain = table_brain(meas, persona, sk, decider, Ears())
        robot.reflex = reflex
        log.info("[voice] arm     %s, table %s: %s", arm, scene_path,
                 ", ".join(it.kind.replace("_", " ") for it in meas.items) or "nothing on it")
        return cls(brain, sk, robot, reflex, meas, arm == "real", home, scene_path)

    # -- the guard -------------------------------------------------------------------------------
    def call(self, name: str, args=None):
        from roplay.storage.schemas import Receipt

        if self.down and name != "say":
            r = Receipt(tool=name, args=dict(args or {}), status="refused",
                        say=f"The arm is out of service ({self.down}). Don't try again: tell the "
                            f"{self.brain.role.words.get('who', 'person')} a staff member has to reset you.")
            self.brain.tb.log.append(r)
            return r
        try:
            return self._call(name, args)
        except Exception as e:  # noqa: BLE001 -- the arm's errors become a receipt; the loop keeps talking
            why = f"{type(e).__name__}: {e}"
            if type(e).__name__ in OPERATOR_STOPS:
                self.down = "stopped by the operator or a safety check"
                self.out.update(why=why, held_for_operator=True)
                log.warning("[voice] arm     stopped (%s): holding for the operator; "
                            "pick_place ... --recover brings it home", why)
            elif self.real:
                self.down = "a software error"
                self.out["why"] = why
                log.exception("[voice] arm     error: retreating up, then home")
                from roplay.sim.rehearse import recover

                recover(self.robot, self.skills, self.home, self.out)
            else:  # the twin: say it failed, keep going
                log.exception("[voice] arm     twin error in %s", name)
            r = Receipt(tool=name, args=dict(args or {}), status="failed",
                        say=f"{name} failed ({type(e).__name__}). " + (f"The arm is out of service ({self.down})."
                                                                    if self.down else ""))
            self.brain.tb.log.append(r)
            return r

    # -- the end ---------------------------------------------------------------------------------
    def close(self, respond=None, join_s: float = 20.0) -> Dict[str, Any]:
        """Hold any move in flight, wait for the brain's turn, take the arm home (unless it is held
        for the operator), log the session. Safe to call twice."""
        if self._closed:
            return self.out
        self._closed = True
        self.reflex.trip("the session is over")
        self.brain.cancel.set()
        worker = getattr(respond, "_worker", None)
        if worker is not None and worker.is_alive():
            worker.join(join_s)
            if worker.is_alive():
                self.out["brain_still_running"] = True
        self._save()  # first, so a session that dies on the way home (SIGKILL, a hang) still has its log
        if self.out.get("brain_still_running"):  # a tool still has the arm: two movers at once is worse than none
            log.warning("[voice] arm     the brain's tool is still running after %.0f s: not taking the arm home", join_s)
        elif not self.out.get("held_for_operator") and not (self.real and self.down):
            self.reflex.moving = lambda: False
            self.robot.reflex = None  # nothing holds the trip home
            try:
                from roplay.sim.rehearse import _home

                _home(self.robot, self.skills, self.home, self.out)
            except Exception as e:  # noqa: BLE001
                self.out["home_error"] = f"{type(e).__name__}: {e}"
                log.exception("[voice] arm     home failed")
        if self.real:
            try:
                self.out["safety"] = self.robot.receipt()
            except Exception:  # noqa: BLE001
                pass
        log.info("[voice] arm     session over: home %s, %d holds%s", self.out.get("home_ok"), len(self.reflex.held),
                 f", {self.down}" if self.down else "")
        self._save()  # again, with how the way home went
        return self.out

    def _save(self) -> None:
        try:  # (the brain may still be finishing a turn on its thread: never a reason to lose the log)
            turns = [{"heard": t.heard, "steps": [{"say": s.decision.say, "tool": s.decision.tool, "args": s.decision.args,
                                                    **({"status": s.receipt.status, "result": s.receipt.say}
                                                       if s.receipt else {})} for s in list(t.steps)]}
                     for t in list(self.brain.turns)]
        except Exception as e:  # noqa: BLE001
            turns = [{"error": f"{type(e).__name__}: {e}"}]
        rec = {"t": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.t0)), "live": True, "real": self.real,
               "scene": self.scene_path, "persona": self.brain.persona.persona_id, "turns": turns,
               "holds": self.reflex.held, "out": self.out, "wall_s": round(time.time() - self.t0, 1),
               "rehearsals": getattr(self.skills, "rehearsals", None)}
        try:
            d = DATA / "a4"
            d.mkdir(parents=True, exist_ok=True)
            if self._log_path is None:  # one file per session, however many times it is written
                self._log_path = d / f"{time.strftime('%Y%m%d_%H%M%S')}_live_{'real' if self.real else 'twin'}.json"
            p = self._log_path
            tmp = p.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(rec, indent=1, default=str))
            tmp.replace(p)
            log.info("[voice] arm     log %s", p)
        except OSError as e:
            log.warning("[voice] arm     log not saved: %s", e)


def _real_robot(scene):
    """RealG2 on the Thor, in this process. The voice loop itself uses the HAL, not the GDK, so this
    is the process's one GDK init (never released: GDK 4.1.5 can abort in gdk_release)."""
    here = str(Path(__file__).resolve().parents[1] / "runtime" / "g2")
    if here not in sys.path:
        sys.path.insert(0, here)
    from g2common import gdk  # noqa: E402  (the vendor GDK: only on the Thor)
    from real_g2 import RealG2  # noqa: E402

    g = gdk().__enter__()
    robot = RealG2(g.Robot(), scene)
    if (st := robot.gate.state()) is not None:
        raise RuntimeError(f"the motion gate is closed ({st[0]}: {st[1]}): open it (console START) first")
    return robot


def _save_home(home: dict) -> None:
    """The start pose, for `pick_place ... --recover` after an operator stop."""
    try:
        from roplay.runtime.g2.pick_place import HOME_FILE

        HOME_FILE.parent.mkdir(parents=True, exist_ok=True)
        HOME_FILE.write_text(json.dumps(home))
    except OSError:
        pass
