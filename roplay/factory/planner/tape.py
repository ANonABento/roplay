"""The command tape: every command a twin run gave its robot, in order and on its clock, and how to give them again.

The planner (roplay.sim.rehearse) plans and runs a pick-and-place in a private twin. A `CommandTape` passed as that
rehearsal's `viewer` writes down what the planner commanded: every servo tick, every gripper command, every end of
a stream, each with its time since the tape started and the activity the skills were in. `play` gives those
commands again through the `Robot` interface a registry skill is handed (roplay.skills.registry.GuardedRobot):
`servo`, `command_end_effector`, `end_servo` and `wait`, nothing else. A blocking `move_joints` (the guard does not
allow it in a skill) is written down as the servo ticks it was: the same straight line in joint space, one target
per tick, then the end of the stream.

Recording only reads: instance attributes over ONE SimRobot's four command methods call the method they wrap with
the arguments they were given (the SimRobot class is untouched, as roplay.factory.episodes.recorder does).

    tape = CommandTape()
    out = rehearse(meas, "can_0", viewer=tape, ...)      # the planner, in its own twin
    play(tape.events, guarded_robot, doing=ctx.doing)    # the same commands, checked tick by tick by the guard
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

SERVO, END_EFFECTOR, END_SERVO = "servo", "end_effector", "end_servo"
# s: two tape times closer than this are the same instant (a tenth of the twin's 2 ms physics step: a wait is only
# asked for when at least a step of time really passed between two commands)
SAME_INSTANT_S = 2e-4


@dataclass(frozen=True)
class TapeEvent:
    t: float                    # s since the tape started, when the command was given
    kind: str                   # SERVO | END_EFFECTOR | END_SERVO
    stage: str                  # the skills' activity then ("pick:reach:can_0"; "" between tools)
    names: Tuple[str, ...] = ()     # servo: the joints; end effector: (its name,)
    values: Tuple[float, ...] = ()  # servo: their targets; end effector: its command

    @property
    def tool(self) -> str:
        """The tool the skills were running ("pick" of "pick:reach:can_0"; "" between tools)."""
        return self.stage.split(":", 1)[0]

    @property
    def step(self) -> str:
        """That tool's step ("reach" of "pick:reach:can_0"; "" when the activity names none)."""
        parts = self.stage.split(":")
        return parts[1] if len(parts) > 1 else ""


class CommandTape:
    """A rehearsal `viewer` (attach(robot, skills) / sync()) that writes the run's commands down (module doc)."""

    def __init__(self) -> None:
        self.events: List[TapeEvent] = []
        self.r = self.sk = None
        self._t0 = 0.0
        self._wrapped: dict = {}

    # --- the viewer interface (roplay.sim.trajrec.TrajRecorder's `then`) ----------------------------------------
    def attach(self, robot, skills=None) -> "CommandTape":
        # (a rehearsal that tries another grip attaches again, to a new twin: the tape is then that try's alone)
        self.events, self._wrapped = [], {}
        self.r, self.sk, self._t0 = robot, skills, robot.now()
        self._dt = 1.0 / robot.profile.control.joint_servo_rate_hz
        for name in ("servo", "end_servo", "move_joints", "command_end_effector"):
            self._wrapped[name] = getattr(robot, name)
            setattr(robot, name, getattr(self, f"_{name}"))
        return self

    def sync(self) -> None:  # (a viewer is synced after every physics chunk: nothing to draw)
        pass

    def detach(self) -> None:
        for name in self._wrapped:
            self.r.__dict__.pop(name, None)  # the instance attribute goes; the class's method shows again
        self._wrapped = {}

    # --- the wrapped commands -----------------------------------------------------------------------------------
    def _add(self, kind: str, names: Sequence[str] = (), values: Sequence[float] = (), t: Optional[float] = None) -> None:
        self.events.append(TapeEvent(round((self.r.now() if t is None else t) - self._t0, 6), kind,
                                     getattr(self.sk, "activity", "") or "", tuple(names),
                                     tuple(float(v) for v in values)))

    def _servo(self, names, positions, *a, **kw):
        self._add(SERVO, names, positions)
        return self._wrapped["servo"](names, positions, *a, **kw)

    def _end_servo(self):
        self._add(END_SERVO)
        return self._wrapped["end_servo"]()

    def _command_end_effector(self, name, command):
        self._add(END_EFFECTOR, (name,), command)
        return self._wrapped["command_end_effector"](name, command)

    def _move_joints(self, names, positions, vel):
        """A blocking move, written as the servo ticks the twin ran for it (SimRobot.move_joints: a straight line in
        joint space over a whole number of ticks), then the end of that stream."""
        names = list(names)
        t0, start = self.r.now(), self.r.commanded_positions(names)
        out = self._wrapped["move_joints"](names, positions, vel)
        ticks = max(1, round((self.r.now() - t0) / self._dt))
        for k in range(1, ticks + 1):
            a = k / ticks
            self._add(SERVO, names, [s + a * (float(p) - s) for s, p in zip(start, positions, strict=True)],
                      t=t0 + (k - 1) * self._dt)
        self._add(END_SERVO)
        return out


def last_run_start(events: Sequence[TapeEvent], tool: str) -> Optional[int]:
    """Where the last run of `tool`'s events begins (an index into `events`), or None when the tape has none. A
    tool the planner ran twice (the lift probe saw a slip: the item put back, then picked again) gives its last
    run, the one the rehearsal ended with (as roplay.sim.rehearse.rehearsed_segment). Events between tools (no
    activity: the way home) belong to the tool before them."""
    start, inside = None, False
    for k, e in enumerate(events):
        if not e.tool:
            continue
        if e.tool == tool and not inside:
            start = k
        inside = e.tool == tool
    return start


def cut(events: Sequence[TapeEvent], from_tool: Optional[str] = None, until_tool: Optional[str] = None) -> Tuple[int, int]:
    """The part of a tape from the last run of `from_tool` (None: the tape's start) up to the last run of
    `until_tool` (None: the tape's end), as (first index, end index). Raises LookupError when a named tool is not
    on the tape, or the part would be empty."""
    a = 0 if from_tool is None else last_run_start(events, from_tool)
    b = len(events) if until_tool is None else last_run_start(events, until_tool)
    if a is None or b is None:
        missing = from_tool if a is None else until_tool
        raise LookupError(f"the rehearsal never ran {missing!r} (it ran: "
                          f"{', '.join(dict.fromkeys(e.tool for e in events if e.tool)) or 'nothing'})")
    if b <= a:
        raise LookupError(f"nothing between {from_tool or 'the start'} and {until_tool or 'the end'} on the tape")
    return a, b


def pose_before(events: Sequence[TapeEvent], index: int) -> dict:
    """The last target each joint was given by the servo events before `index`: where the tape expects the arm to
    be commanded when the part from `index` starts (joints never commanded before it are left out)."""
    pose: dict = {}
    for e in events[:index]:
        if e.kind == SERVO:
            pose.update(zip(e.names, e.values))
    return pose


def duration_s(events: Sequence[TapeEvent], servo_dt: float) -> float:
    """How long playing `events` takes: from the first command to the end of the last one."""
    if not events:
        return 0.0
    last = events[-1]
    return last.t - events[0].t + (servo_dt if last.kind == SERVO else 0.0)


def play(events: Sequence[TapeEvent], robot, doing: Optional[Callable[[str], None]] = None) -> int:
    """Give `events` to `robot` again on the tape's own clock: a wait where the tape had time pass between two
    commands, a servo tick per servo event. `robot`: anything with servo / command_end_effector / end_servo / wait
    (a GuardedRobot). `doing`: told each step as it starts ("reach", "close", ...). Returns the servo ticks sent.
    The stream is ended when the events run out. Nothing is caught here: a guard refusal, a reflex hold or a safety
    stop goes up to the registry, which reports it."""
    if not events:
        return 0
    dt = 1.0 / robot.profile.control.joint_servo_rate_hz
    clock, step, ticks = events[0].t, None, 0
    for e in events:
        if e.t - clock > SAME_INSTANT_S:
            robot.wait(e.t - clock)
            clock = e.t
        if doing is not None and e.step != step:
            step = e.step
            doing(step)
        if e.kind == SERVO:
            robot.servo(list(e.names), list(e.values))
            clock += dt
            ticks += 1
        elif e.kind == END_EFFECTOR:
            robot.command_end_effector(e.names[0], list(e.values))
        elif e.kind == END_SERVO:
            robot.end_servo()
        else:
            raise ValueError(f"unknown tape event {e.kind!r}")
    robot.end_servo()
    return ticks
