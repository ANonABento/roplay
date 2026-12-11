"""Record what a run did, compactly: joint angles (arms, torso, head, grippers), the stage the skills
were in, and where the item went -- for the console's plan view and scripts/render_rehearsal.py.

Logging only: a recorder reads the robot, never commands it. Two kinds:
- TrajRecorder: a SimRobot `viewer` (sync() after every physics chunk; samples on sim time).
- MeasuredRecorder: the real run's measured joints (wall clock), read in the slack after each servo
  command (RealG2.on_slack) so a read never delays the next command.

Format (`to_dict`): {"hz", "names": [...], "t": [s], "q": [[rad x len(names)] per sample],
"const": {name: rad} (joints that didn't move), "stages": [[t, "pick:reach:obj_3"], ...] (only changes),
"item": {"name", "pose": [[x,y,z,qw,qx,qy,qz]]}}. Angles rounded to 1e-3 rad, times to 1 ms: a one-arm
pick is ~8 moving joints x 25 Hz x 90 s, ~20k numbers.

A TrajRecorder on a SimRobot also keeps what was COMMANDED, every servo tick (100 Hz), as "cmd":
{"names", "t", "q", "const", "marks": [[sample index, activity], ...]} (angles to 1e-6 rad): the real run
replays the rehearsal's own reach / carry / way home from it sample for sample (same path, same timing;
`roplay.sim.rehearse.rehearsed_segment`). A tick there was checked against the 0.3 rad/s rule already.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

TRAJ_HZ = 25.0


def _compact(names, q) -> Dict:
    """Joints that never move (within 2 mrad) in the run go to "const" ({name: value}); "names"/"q" keep the rest."""
    if not q:
        return {"names": list(names), "q": [], "const": {}}
    keep, const = [], {}
    for k, n in enumerate(names):
        col = [row[k] for row in q if row[k] is not None]
        if col and max(col) - min(col) < 2e-3:  # 2 mrad: nothing anyone would see
            const[n] = col[0]
        else:
            keep.append(k)
    return {"names": [names[k] for k in keep], "q": [[row[k] for k in keep] for row in q], "const": const}


def traj_joint_names(profile) -> List[str]:
    """Every robot joint the console's 3D robot draws: torso, head, both arms, both grippers' driver joints."""
    names = list(profile.joints)
    names += [s.joint for s in profile.end_effectors.values() if s.joint not in names]
    return names


class TrajRecorder:
    """sync() samples the twin at `hz` of sim time. attach() it to a SimRobot (and its skills, for the
    stage) before the run; any other `viewer` given is still synced (`then`)."""

    def __init__(self, hz: float = TRAJ_HZ, item: Optional[str] = None, then: Any = None):
        self.hz, self.item, self.then = hz, item, then
        self.r = self.sk = None
        self.t: List[float] = []
        self.q: List[List[float]] = []
        self.pose: List[List[float]] = []
        self.stages: List[list] = []
        self._next = 0.0

    def attach(self, robot, skills=None) -> "TrajRecorder":
        import mujoco

        self.r, self.sk = robot, skills
        m = robot.m
        self.names = traj_joint_names(robot.profile)
        self._adr = [int(m.jnt_qposadr[m.joint(n).id]) for n in self.names]
        self._body = None
        if self.item:
            try:
                self._body = m.body(self.item).id
            except KeyError:
                self._body = None
        if self.then is not None and hasattr(self.then, "attach"):
            self.then.attach(robot, skills)
        # the commands: read back from the robot's own log (every servo call, every activity) at to_dict()
        self._log0 = len(getattr(robot, "log", []) or [])
        tgt = getattr(robot, "_target", None)
        self._cmd0 = dict(tgt) if isinstance(tgt, dict) else None
        robot.viewer = self
        self.sample(force=True)
        return self

    def stage(self) -> str:
        return getattr(self.sk, "activity", "") or ""

    def sample(self, force: bool = False) -> None:
        r = self.r
        t = r.now()
        if not force and t + 1e-9 < self._next:
            return
        self._next = t + 1.0 / self.hz
        qp = r.d.qpos
        self.t.append(round(t, 3))
        self.q.append([round(float(qp[a]), 3) for a in self._adr])
        if self._body is not None:
            p, q = r.d.xpos[self._body], r.d.xquat[self._body]
            self.pose.append([round(float(v), 3) for v in (*p, *q)])
        st = self.stage()
        if not self.stages or self.stages[-1][1] != st:
            self.stages.append([round(t, 3), st])

    def sync(self) -> None:
        self.sample()
        if self.then is not None:
            self.then.sync()

    def to_dict(self) -> Dict:
        if self.r is not None and (not self.t or self.t[-1] < self.r.now() - 1e-6):
            self.sample(force=True)
        out: Dict = {"hz": self.hz, "t": self.t, **_compact(self.names, self.q), "stages": self.stages}
        if self._body is not None:
            out["item"] = {"name": self.item, "pose": self.pose}
        cmd = self.commands()
        if cmd is not None:
            out["cmd"] = cmd
        return out

    def commands(self) -> Optional[Dict]:
        """Every servo command since attach() (the full commanded pose of every joint that was ever
        commanded, per tick) and where each activity began, or None (no command log)."""
        log = getattr(self.r, "log", None)
        if log is None or self._cmd0 is None:
            return None
        names = list(self._cmd0)
        cur = dict(self._cmd0)
        t: List[float] = []
        q: List[List[float]] = []
        marks: List[list] = []
        for e in log[self._log0:]:
            if e.kind in ("servo", "move_joints"):
                cur.update({k: float(v) for k, v in e.data.get("q", {}).items() if k in cur})
                t.append(round(float(e.t), 4))
                q.append([cur[n] for n in names])
            elif e.kind == "activity":
                marks.append([len(q), e.data.get("what", "")])
        keep = [k for k in range(len(names)) if q and max(r[k] for r in q) - min(r[k] for r in q) > 1e-9]
        const = {names[k]: round(self._cmd0[names[k]] if not q else q[0][k], 6) for k in range(len(names)) if k not in keep}
        return {"names": [names[k] for k in keep], "t": t, "q": [[round(r[k], 6) for k in keep] for r in q],
                "const": const, "marks": marks}


class MeasuredRecorder:
    """The real run's measured joints at ~`hz` of wall time, read on the motion thread itself (no second
    thread on the vendor SDK). Logging only: it never changes or delays a command.

    On a robot with an `on_slack` hook (RealG2: called right after each servo command went out, with the
    time left before the next tick is due) it reads in that slack, and only when the slack is at least
    SLACK_MARGIN x the reads so far took (and >= MIN_SLACK_S): a tick with no room is skipped, never
    late. While the robot waits (a gripper closing) it reads in slices. Without the hook it reads after
    each servo call (the old way; the twin), and backs off when a read turns out slow
    (interval >= 10 x the read time).

    read() -> (names, positions): every joint the robot reports, grippers included."""

    SLACK_MARGIN, MIN_SLACK_S = 2.0, 0.002

    def __init__(self, robot, read, skills=None, hz: float = 20.0):
        self.r, self.read, self.sk = robot, read, skills
        self.dt = 1.0 / hz
        self.names: Optional[List[str]] = None
        self.t: List[float] = []
        self.q: List[List[float]] = []
        self.stages: List[list] = []
        self.read_ms: List[float] = []
        self.errors = 0
        self.skipped = 0  # samples due but skipped: not enough slack before the next servo tick
        self._next = 0.0
        self._t0 = None
        self._servo, self._wait = robot.servo, robot.wait
        self._slack_hook = hasattr(robot, "on_slack")
        self._old_slack = getattr(robot, "on_slack", None)

        def wait(dt):  # the same total wait, in slices of <= one sample period
            import math

            n = max(1, math.ceil(max(0.0, dt) / self.dt))
            for _ in range(n):
                self._wait(dt / n)
                self.sample()

        if self._slack_hook:
            robot.on_slack = self.on_slack
        else:
            def servo(names, positions):
                self._servo(names, positions)
                self.sample()

            robot.servo = servo
        robot.wait = wait

    def on_slack(self, slack_s: float) -> None:
        """Right after a servo command went out: sample if one is due and there is room before the next."""
        import time

        if time.monotonic() < self._next:
            return
        took = (sorted(self.read_ms)[len(self.read_ms) // 2] / 1e3) if self.read_ms else 0.0
        if slack_s < max(self.MIN_SLACK_S, self.SLACK_MARGIN * took):
            self.skipped += 1
            return
        self.sample()

    def detach(self) -> None:
        for k, f in (("servo", self._servo), ("wait", self._wait)):
            if getattr(type(self.r), k, None) is getattr(f, "__func__", None):
                self.r.__dict__.pop(k, None)  # the class's own method again
            else:
                setattr(self.r, k, f)
        if self._slack_hook:
            self.r.on_slack = self._old_slack

    def sample(self, force: bool = False) -> None:
        import time

        now = time.monotonic()
        if self._t0 is None:
            self._t0 = now
        if not force and now < self._next:
            return
        try:
            names, q = self.read()
        except Exception:  # noqa: BLE001 -- a failed read is a gap in the log, never a stop
            self.errors += 1
            self._next = now + self.dt
            return
        took = time.monotonic() - now
        self.read_ms.append(took * 1e3)
        self._next = now + max(self.dt, 10 * took)
        if self.names is None:
            self.names = list(names)
        elif list(names) != self.names:
            d = dict(zip(names, q))
            q = [d.get(n) for n in self.names]
        self.t.append(round(now - self._t0, 3))
        self.q.append([None if v is None else round(float(v), 3) for v in q])
        st = getattr(self.sk, "activity", "") or ""
        if not self.stages or self.stages[-1][1] != st:
            self.stages.append([round(now - self._t0, 3), st])

    def to_dict(self) -> Dict:
        self.sample(force=True)
        rm = sorted(self.read_ms)
        return {"hz": round(1.0 / self.dt, 1), "measured": True, "t": self.t, **_compact(self.names or [], self.q),
                "stages": self.stages, "read_ms_p50": round(rm[len(rm) // 2], 2) if rm else None,
                "read_ms_max": round(rm[-1], 2) if rm else None, "read_errors": self.errors,
                "skipped_no_slack": self.skipped}
