"""Record what a run did, compactly: joint angles (arms, torso, head, grippers), the stage the skills
were in, and where the item went -- for the console's plan view and scripts/render_rehearsal.py.

Logging only: a recorder reads the robot, never commands it. Two kinds:
- TrajRecorder: a SimRobot `viewer` (sync() after every physics chunk; samples on sim time).
- the real run's sampler lives in roplay.runtime.g2.pick_place (wall clock, measured joints).

Format (`to_dict`): {"hz", "names": [...], "t": [s], "q": [[rad x len(names)] per sample],
"stages": [[t, "pick:reach:obj_3"], ...] (only changes), "item": {"name", "pose": [[x,y,z,qw,qx,qy,qz]]}}.
Angles rounded to 1e-4 rad, times to 1 ms: ~20 joints x 25 Hz x 60 s = ~30k numbers.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

TRAJ_HZ = 25.0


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
        self.q.append([round(float(qp[a]), 4) for a in self._adr])
        if self._body is not None:
            p, q = r.d.xpos[self._body], r.d.xquat[self._body]
            self.pose.append([round(float(v), 4) for v in (*p, *q)])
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
        out: Dict = {"hz": self.hz, "names": self.names, "t": self.t, "q": self.q, "stages": self.stages}
        if self._body is not None:
            out["item"] = {"name": self.item, "pose": self.pose}
        return out
