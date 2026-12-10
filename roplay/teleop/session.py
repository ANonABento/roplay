"""A teleop session: the tick loop that joins a PoseSource, the controller, a Rig and the recorder, and the episode
state machine the operator drives with signals.

    idle --start--> recording --stop--> verdict --ok / not_ok--> (episode written, the rig reset) --> idle
    (ok / not_ok while recording stop it and give the verdict at once; next_layout while idle bumps the layout)

One tick = one servo period of the robot: read the source, handle signals, let the controller send its command
(or let the period pass), sample the recorder. Outside an episode the arm can still be driven (practice, getting
into place); only `recording` is written. Every episode is kept, as the operator marked it: the intake decides
(docs/teleop_collection_day.md).

Clocks: `clock` is what sample times are compared with (the watchdog). None: the robot's own time, made to run on
across rig resets (a scripted or replayed source in the twin). A live device: `time.monotonic`, with
`realtime=True` so a tick takes a servo period of wall time (the twin then runs at the operator's pace, or as
close to it as the Mac manages: `stats()["realtime_factor"]`).

    ses = TeleopSession(rig, source, out=folder, layout=0)
    ses.run(until=lambda s: s.source_done)        # or max_s= / max_ticks=
    ses.stats()
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from roplay.teleop import pose as P
from roplay.teleop.controller import ArmOptions, TeleopController
from roplay.teleop.recorder import RawRecorder

IDLE, RECORDING, VERDICT = "idle", "recording", "verdict"
JPEG_QUALITY = 70  # the operator's view (a small picture many times a second)


class TeleopSession:
    def __init__(self, rig, source: P.PoseSource, *, out: str | Path, arms: Sequence[ArmOptions] = (ArmOptions(),),
                 layout: int = 0, clock: Optional[Callable[[], float]] = None, realtime: bool = False,
                 stale_s: Optional[float] = None, settle_s: float = 0.5, view_hz: float = 10.0,
                 pose_log: Optional[P.PoseLog] = None, log: Callable[[str], None] = print):
        """settle_s: how long the scene is left to settle after an episode before the rig's own check reads it.
        view_hz: how often the operator's display gets a picture and the status (0: never)."""
        self.rig, self.source, self.out, self.arms = rig, source, Path(out), tuple(arms)
        self.layout, self.realtime, self.settle_s, self.view_hz = int(layout), bool(realtime), settle_s, view_hz
        self.pose_log, self.log = pose_log, log
        self._ctl_kw = {} if stale_s is None else {"stale_s": float(stale_s)}
        self._own_clock = clock is None
        self._offset = 0.0
        self._clock = clock
        self.state = IDLE
        self.episodes: List[Dict[str, Any]] = []
        self.ticks = 0
        self._wall0: Optional[float] = None
        self._robot_s = 0.0
        self._next_view = 0.0
        self.last: Optional[Any] = None  # the last TickReport
        self.measures: Dict[str, List[float]] = {k: [] for k in ("read_s", "tick_s", "send_s", "age_s", "joint_speed", "link_speed")}
        self.refusals: List[str] = []
        self.counts = {"sent": 0, "stale": 0, "refused": 0, "clipped": 0, "engaged": 0}
        self._bind(latch=False)

    # --- the rig ---------------------------------------------------------------------------------------------------
    def _bind(self, latch: bool) -> None:
        r = self.rig.robot
        self.dt = 1.0 / r.profile.control.joint_servo_rate_hz
        self.controller = TeleopController(r, self.arms, touch=self.rig.touch, **self._ctl_kw)
        if latch:  # a clutch still held across a reset must be released first
            self.controller.latched = "the scene was reset"
        self.recorder = RawRecorder(r, self.rig.cameras(), clock=self.rig.clock)

    def now(self) -> float:
        return self._clock() if not self._own_clock else self._offset + self.rig.robot.now()

    def _reset(self) -> None:
        before = self.now()
        self.controller.stop()
        self.rig.reset(self.layout)
        if self._own_clock:
            self._offset = before - self.rig.robot.now()  # (a fresh twin starts its clock again)
        self._bind(latch=True)

    # --- episodes --------------------------------------------------------------------------------------------------
    def _signal(self, sig: str) -> None:
        if sig == P.START and self.state == IDLE:
            self.recorder.start()
            self.state = RECORDING
            self.log(f"[teleop] recording, layout {self.layout}")
        elif sig == P.STOP and self.state == RECORDING:
            self.recorder.stop()
            self.state = VERDICT
            self.log(f"[teleop] stopped after {self.recorder.seconds:.1f} s: ok or not ok?")
        elif sig in (P.OK, P.NOT_OK) and self.state in (RECORDING, VERDICT):
            self.recorder.stop()
            self._finish(sig == P.OK)
        elif sig == P.NEXT_LAYOUT and self.state == IDLE:
            self.layout += 1
            self.log(f"[teleop] layout {self.layout}")
            self._reset()

    def _finish(self, ok: bool) -> None:
        self.controller.stop()
        self.rig.robot.wait(self.settle_s)
        check = self.rig.verdict()
        name = f"{self.rig.meta().get('learned_task', 'teleop')}_{self.layout:04d}_{len(self.episodes):03d}"
        extra = dict(self.rig.meta())
        if check is not None:
            extra["check"] = check
        folder = self.recorder.write(self.out / name, task=self.rig.words, layout=self.layout, operator_ok=ok,
                                     device=self.source.device, **extra)
        row = {"folder": str(folder), "layout": self.layout, "operator_ok": ok, "seconds": round(self.recorder.seconds, 2),
               "check": check}
        self.episodes.append(row)
        agree = "" if check is None else f" (the twin's check: {'ok' if check['ok'] else 'NOT ok'}, {check.get('why', '')})"
        self.log(f"[teleop] episode {len(self.episodes)} written: {'ok' if ok else 'not ok'}, {row['seconds']} s{agree}")
        self.state = IDLE
        self._reset()

    # --- the loop --------------------------------------------------------------------------------------------------
    def step(self) -> Any:
        if self._wall0 is None:
            self._wall0 = time.perf_counter()
        t0 = time.perf_counter()
        now = self.now()
        sample = self.source.read(now)
        t1 = time.perf_counter()
        if self.pose_log is not None:
            self.pose_log.write(sample)
        for sig in (sample.signals if sample is not None else ()):
            self._signal(sig)
        robot = self.rig.robot
        rep = self.controller.tick(sample, now)
        if not rep.sent:
            robot.wait(self.dt)
        self.recorder.tick(self.controller.gripper_command)
        self.last, self.ticks, self._robot_s = rep, self.ticks + 1, self._robot_s + self.dt
        m, c = self.measures, self.counts
        m["read_s"].append(t1 - t0)
        m["tick_s"].append(rep.compute_s)
        if sample is not None and rep.sent:
            m["age_s"].append(now - sample.t)
        if rep.sent:
            m["send_s"].append(rep.send_s)
            m["joint_speed"].append(rep.joint_speed)
            m["link_speed"].append(rep.link_speed)
        c["sent"] += rep.sent
        c["stale"] += rep.stale
        c["refused"] += rep.refused is not None
        c["clipped"] += rep.clipped
        c["engaged"] += any(rep.engaged.values())
        if rep.refused:
            self.refusals.append(rep.refused)
            self.log(f"[teleop] the guard refused a command: {rep.refused} (release the clutch to go on)")
        if self.view_hz > 0 and now >= self._next_view:
            self._next_view = now + 1.0 / self.view_hz
            self._feedback()
        if self.realtime:
            spare = self._wall0 + self.ticks * self.dt - time.perf_counter()
            if spare > 0:
                time.sleep(spare)
        return rep

    def status(self) -> Dict[str, Any]:
        rep, ctl = self.last, self.controller
        return {"state": self.state, "layout": self.layout, "episodes": len(self.episodes),
                "ok": sum(e["operator_ok"] for e in self.episodes),
                "recorded_s": round(self.recorder.seconds, 1) if self.state != IDLE else 0.0,
                "engaged": bool(rep and any(rep.engaged.values())), "stale": bool(rep and rep.stale),
                "held": ctl.latched, "speed_rad_s": round(rep.joint_speed, 3) if rep else 0.0,
                "cap_rad_s": self.rig.robot.profile.control.max_joint_vel_rad_s}

    def _feedback(self) -> None:
        view = None
        if getattr(self.source, "wants_view", False):
            img = self.rig.view()
            if img is not None:
                import cv2

                ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                view = buf.tobytes() if ok else None
        self.source.feedback(self.status(), view)

    @property
    def source_done(self) -> bool:
        return bool(getattr(self.source, "done", False))

    def run(self, until: Optional[Callable[["TeleopSession"], bool]] = None, max_s: Optional[float] = None,
            max_ticks: Optional[int] = None) -> None:
        """Tick until `until(self)` is true, `max_s` of robot time has passed, or `max_ticks` ticks were run."""
        n0, t0 = self.ticks, self._robot_s
        while not ((until is not None and until(self)) or (max_s is not None and self._robot_s - t0 >= max_s)
                   or (max_ticks is not None and self.ticks - n0 >= max_ticks)):
            self.step()

    def close(self) -> None:
        self.controller.stop()
        if self.pose_log is not None:
            self.pose_log.close()
        self.rig.close()

    def stats(self) -> Dict[str, Any]:
        """Latency through the chain, top speeds against the caps in force, and the counts."""
        def pct(xs: List[float], scale: float = 1e3) -> Dict[str, float]:
            if not xs:
                return {}
            a = np.asarray(xs) * scale
            return {"p50": round(float(np.percentile(a, 50)), 3), "p99": round(float(np.percentile(a, 99)), 3),
                    "max": round(float(a.max()), 3)}

        from roplay.robot.speed_cap import current_cap, current_link_limit

        r, m = self.rig.robot, self.measures
        wall = (time.perf_counter() - self._wall0) if self._wall0 is not None else 0.0
        return {"ticks": self.ticks, **self.counts, "episodes": len(self.episodes),
                "source_read_ms": pct(m["read_s"]), "pose_to_command_ms": pct(m["tick_s"]),
                "guard_and_backend_ms": pct(m["send_s"]), "sample_age_ms": pct(m["age_s"]),
                "top_joint_speed_rad_s": round(max(m["joint_speed"], default=0.0), 4),
                "joint_cap_rad_s": current_cap(r),
                "top_link_speed_m_s": round(max(m["link_speed"], default=0.0), 4),
                "link_limit_m_s": current_link_limit(r),
                "refusals": list(self.refusals),
                "realtime_factor": round(self._robot_s / wall, 3) if wall > 0 else None}
