"""Follow-me's head: keep the person in view by turning the head while the base follows (nav4, behind a flag).

Today on the robot the head stays straight while following: the arm guard (`RealG2.base_busy`: arms and wheels take
turns) refuses every RealG2 motion while the base has a job, and the follow loop's head hook (`TrackerSource.head`,
real_nav) is None. Only the base turns toward the person, so a person stepping sideways near the robot leaves the
head camera's 92 deg until the base catches up.

    ROPLAY_FOLLOW_HEAD=1        # off by default: the head stays where it is while following (today)
    attach(driver, robot, tools)  # the nav lane: driver.person.head = RobotHead(robot); recentre after the job

**The exemption, and only it.** `RobotHead` sends the head yaw alone (`idx11_head_joint1`; roll and pitch held where
they were read at the start) through the vendor's head servo stream (`move_head_joint_servo`, as the gesture player
streams the head since 12-12). It never goes through `RealG2.servo` (so `base_busy` does not refuse it) and it can't
move anything else: it has no arm, torso or gripper path. Every tick it still passes what every RealG2 motion
passes: a latched contact trip (`guard.before_command`), the motion gate (STOP / PAUSE: no head command), the
dead-man, and another process's head move (`gate.head_busy`: it yields). The head's speed is the slew below.

**The slew** (`HeadSlew`, pure): toward the follow controller's head yaw at most HEAD_YAW_VEL / HEAD_YAW_ACC (the
maker's own factory gestures' p95 head-yaw peaks: natural, docs/research/vendor_envelope_1212.md §1) and never above
FOLLOW_HEAD_VEL (user 12-15: the maker's own head speed, not our 0.3 rad/s joint cap; head yaw only), inside the
vendor's yaw limit (follow.HEAD_YAW_MAX).

**The twin difference** (`twin_eval`): the follow controller against scripted walkers (turns, side-steps, a loop
round the robot, a pillar, a stop-and-go, someone crossing), with the head fixed (today) / slewed at the cap now / at
the maker's natural speed / ideal. Reported: the share of time the person is in the head camera's view, the time to
have them in view again after they left it, LOST count, the closest gap.

    python -m roplay.runtime.navigation.follow_head --out results/nav_twin/follow_head.json
    python -m roplay.runtime.navigation.follow_head head-test --real     # runbook H0 on the Thor (base still)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from roplay.runtime.navigation.follow import HEAD_YAW_MAX

FLAG_ENV = "ROPLAY_FOLLOW_HEAD"
HEAD_YAW_JOINT = "idx11_head_joint1"  # robot_eyes.HEAD_YAW_JOINT (+ left)
HEAD_JOINTS = ("idx11_head_joint1", "idx12_head_joint2", "idx13_head_joint3")  # yaw, roll, pitch: the servo's order
HEAD_YAW_VEL = 0.66  # rad/s: the maker's factory gestures' p95 head-yaw peak (vendor_envelope_1212 §1; their top 0.85,
#                      the planning limit 2.5)
HEAD_YAW_ACC = 3.4  # rad/s^2: the same gestures' p95 head-yaw acceleration (vendor_envelope_1212 §1)
# rad/s: the follow head's speed. User decision 12-15: the vendor's own head speed (HEAD_YAW_VEL, the maker's gestures,
# vendor_envelope_1212 §1) instead of our 0.3 rad/s joint cap -- head yaw only, never the arms, behind ROPLAY_FOLLOW_HEAD
# (twin: back in view in a 0.1 s median vs 0.45 s at the cap)
FOLLOW_HEAD_VEL = HEAD_YAW_VEL
HOME_TOL = 0.01  # rad: recentred
RECENTRE_MAX_S = 6.0  # s: a recentre gives up after this (HEAD_YAW_MAX at the 0.3 rad/s cap takes ~4.4 s)
DRIVING_V = 0.05  # m/s: the twin base counts as driving forward above this (twin_eval's min_gap_driving)
HEAD_HOLD_S = 1.0  # s the gate's head record says the head is ours past the last tick (others wait: gate.wait_head)


def enabled(env=None) -> bool:
    e = os.environ if env is None else env
    return e.get(FLAG_ENV, "").strip().lower() in ("1", "true", "on", "yes")


@dataclass
class HeadSlew:
    """Head yaw (rad, relative to the base) slewed toward a target at most `vel` / `acc`, landing on it (the landing
    tick's last speed step may reach 2 x acc x dt: the brake speed is the continuous one, ticks are whole)."""
    vel: float = HEAD_YAW_VEL
    acc: float = HEAD_YAW_ACC
    yaw: float = 0.0
    v: float = 0.0

    def step(self, target: float, dt: float) -> float:
        target = max(-HEAD_YAW_MAX, min(HEAD_YAW_MAX, target))
        err = target - self.yaw
        a_dt = self.acc * dt  # the fastest speed from which it still brakes onto the target in whole ticks of a_dt
        brake = a_dt * (math.sqrt(0.25 + 2.0 * abs(err) / (a_dt * dt)) - 0.5) if a_dt > 0 else self.vel
        want = math.copysign(min(self.vel, brake), err)
        self.v += max(-self.acc * dt, min(self.acc * dt, want - self.v))
        step = self.v * dt
        if abs(step) >= abs(err):  # arrived: no overshoot
            self.yaw, self.v = target, 0.0
        else:
            self.yaw += step
        return self.yaw


# --- on the robot -------------------------------------------------------------------------------------------------------
class RobotHead:
    """The follow loop's `person.head(yaw)` on a RealG2: the head yaw only, slewed, every RealG2 check but the arm
    guard's base_busy (module doc). Called from the follow loop's thread at its tick (real_nav.TWIST_DT)."""

    def __init__(self, robot, dt: Optional[float] = None, say_log: Callable[[str], None] = print):
        from roplay.runtime.navigation.real_nav import TWIST_DT

        self.r, self.dt, self.say_log = robot, float(dt or TWIST_DT), say_log
        self.slew = HeadSlew(vel=FOLLOW_HEAD_VEL)  # (not the joint cap: user 12-15, FOLLOW_HEAD_VEL)
        self._read()
        self._fresh = False  # read again at a follow's first tick (review nav4: see _read)
        self.sent = 0
        self.skipped: Dict[str, int] = {}
        self.call_ms: List[float] = []

    def _read(self) -> None:
        """The head as it is now: roll and pitch to hold, the yaw to start from and come back to. Read at every follow's
        first tick, not once when the lane attached (review nav4: the session's head pitch moves between follows -- the
        home pose's 0.3535 rad, a look -- and every tick would have snapped it back to the pitch read at session start,
        unslewed)."""
        q = [float(x) for x in self.r.joint_positions(list(HEAD_JOINTS))]
        self.hold = q[1:]  # roll, pitch as read: never moved here
        self.home = q[0]
        self.slew.yaw, self.slew.v = q[0], 0.0
        self._fresh = True

    def _skip(self, why: str) -> None:
        if why not in self.skipped:
            self.say_log(f"[follow] head not turned: {why}")
        self.skipped[why] = self.skipped.get(why, 0) + 1

    def __call__(self, yaw: float) -> None:
        g = self.r.gate
        try:
            self.r.guard.before_command()  # a latched contact trip: nothing moves
            g.check()  # STOP / PAUSE: the head stays
            g.require_deadman()
        except Exception as e:  # noqa: BLE001 -- never raised into the follow loop: its own stops handle the base
            self._skip(f"{type(e).__name__}: {e}")
            return
        if (other := g.head_busy()) is not None:  # another process's head move: it goes first
            self._skip(f"the head is busy ({other})")
            return
        if not self._fresh:  # a new follow: start from the head as it is now
            self._read()
        q = self.slew.step(yaw, self.dt)
        g.head_moving("follow head", time.time() + HEAD_HOLD_S)
        t0 = time.perf_counter()
        rc = self.r.robot.move_head_joint_servo([q, *self.hold], self.dt)  # the vendor GDK's head stream (yaw, roll, pitch)
        self.call_ms.append((time.perf_counter() - t0) * 1e3)
        if rc not in (0, None):
            self._skip(f"the vendor refused the head step (returned {rc})")
            return
        self.sent += 1

    def recentre(self, sleep: Callable[[float], None] = time.sleep) -> bool:
        """After the follow: the head back to where it started, at the same slew (base still by then)."""
        t_end = time.monotonic() + RECENTRE_MAX_S
        while (self.slew.yaw != self.home or self.slew.v != 0.0) and time.monotonic() < t_end:  # (the slew lands on it)
            n = self.sent
            self(self.home)
            if self.sent == n:  # refused (gate, trip): leave it where it is
                break
            sleep(self.dt)
        self.r.gate.head_still()
        self._fresh = False  # the next follow reads the head again
        return abs(self.slew.yaw - self.home) <= HOME_TOL

    def summary(self) -> Dict:
        c = sorted(self.call_ms)
        return {"sent": self.sent, "skipped": self.skipped, "vel": self.slew.vel,
                "call_ms_p50": round(c[len(c) // 2], 3) if c else None, "call_ms_max": round(c[-1], 3) if c else None}


def attach(driver, robot, tools=None, say_log: Callable[[str], None] = print) -> Optional[RobotHead]:
    """The nav lane (ROPLAY_FOLLOW_HEAD=1, a robot driver with a person source): the follow loop's head hook turns
    the head; after a follow job the head comes back. None when off or there's no person source."""
    person = getattr(driver, "person", None)
    if not enabled() or person is None or not hasattr(person, "head"):
        return None
    head = RobotHead(robot, say_log=say_log)
    person.head = head
    if tools is not None:
        def end(name: str, _result) -> None:
            if name.startswith("follow"):
                head.recentre()
        tools.on_end.append(end)
    return head


# --- the twin difference ----------------------------------------------------------------------------------------------
HEAD_MODES = ("fixed", "cap", "natural", "ideal")  # today / at the joint cap now / the maker's speed / instant


def _mode_slew(mode: str, cap: float) -> Optional[HeadSlew]:
    if mode == "fixed":
        return None
    if mode == "ideal":
        return HeadSlew(vel=1e9, acc=1e9)
    return HeadSlew(vel=min(HEAD_YAW_VEL, cap) if mode == "cap" else HEAD_YAW_VEL)


def scenarios(speed: float = 1.0):
    """Scripted walkers (twin_drive.Walker): name -> (walker, others, seconds)."""
    from roplay.runtime.navigation.twin_drive import Walker

    return {
        "turn": (Walker([(1.5, 0.0), (5.0, 0.0), (5.0, 3.0)], speed=speed), [], 20.0),
        "side_step": (Walker([(1.6, 0.0), (1.6, 2.2), (1.6, -2.2), (1.6, 0.0)], speed=speed, pauses=[(1, 1.5), (2, 1.5)]),
                      [], 20.0),
        "loop_round": (Walker([(1.6, 0.0), (1.6, 2.0), (-1.4, 2.0), (-1.4, -1.0)], speed=speed), [], 25.0),
        "pillar_turn": (Walker([(1.5, 0.0), (4.0, 0.0), (4.0, -2.5), (6.0, -2.5)], speed=speed, hidden=[(3.0, 4.6)]),
                        [], 25.0),
        "stop_go": (Walker([(1.5, 0.0), (4.0, 0.0), (6.0, 1.0)], speed=speed, pauses=[(1, 4.0)]), [], 22.0),
        "crossing": (Walker([(1.5, 0.0), (5.0, 0.0), (5.0, 3.0)], speed=speed, hidden=[(2.0, 4.0)]),
                     [Walker([(3.5, -3.0), (3.5, 3.0)], speed=1.0, start_s=0.0)], 25.0),
    }


@dataclass
class HeadRun:
    in_view: int = 0
    counted: int = 0
    reacquire_s: List[float] = field(default_factory=list)
    lost: int = 0
    min_gap: float = math.inf
    min_gap_driving: float = math.inf  # m, the closest while the base drove forward (a person walking into a still
    #                                    robot is the script's, not the follow's: only this one is the follow's bar)
    states: List[str] = field(default_factory=list)
    said: List[str] = field(default_factory=list)
    hold_gaps: List[float] = field(default_factory=list)  # m, true gap while holding with the person standing


def run_follow(walker, others: Sequence, duration: float, mode: str, cap: float, lim=None) -> HeadRun:
    """twin_drive.follow's loop with the head as `mode` turns it (the camera sees through the head's real yaw)."""
    from roplay.runtime.navigation.base_limits import Limits
    from roplay.runtime.navigation.follow import HOLDING, LOST, FollowController
    from roplay.runtime.navigation.twin_drive import DT, KinematicBase, sees

    base = KinematicBase(lim=lim or Limits.ceiling())
    ctl = FollowController(base.lim)
    ctl.start(0.0, walker.at(0.0))
    slew = _mode_slew(mode, cap)
    head, t, out, gone_at = 0.0, 0.0, HeadRun(), None
    prev = walker.at(0.0)
    while t < duration:
        p = walker.at(t)
        visible = walker.visible(t)
        view = sees(base.pose, head, p)
        if visible:  # hidden spans (a pillar) are nobody's head's fault: not counted
            out.counted += 1
            out.in_view += view
            if not view and gone_at is None:
                gone_at = t
            elif view and gone_at is not None:
                out.reacquire_s.append(t - gone_at)
                gone_at = None
        seen = p if visible and view else None
        if seen is None:
            seen = next((o.at(t) for o in others if sees(base.pose, head, o.at(t))), None)
        cmd = ctl.step(t, DT, base.pose, seen)
        head = 0.0 if slew is None else slew.step(cmd.head_yaw, DT)
        base.step(DT, cmd.v, cmd.w)
        gap = math.dist(base.pose[:2], walker.at(t))
        out.min_gap = min(out.min_gap, gap)
        if base.v > DRIVING_V:
            out.min_gap_driving = min(out.min_gap_driving, gap)
        out.states.append(cmd.state)
        if cmd.state == HOLDING and math.dist(p, prev) < 1e-6 and t > 2.0:
            out.hold_gaps.append(gap)
        if cmd.say:
            out.said.append(cmd.say)
        if cmd.state == LOST:
            out.lost = 1
            break
        prev = p
        t += DT
    if gone_at is not None:
        out.reacquire_s.append(math.inf)  # never back in view
    return out


def twin_eval(speeds: Sequence[float] = (0.8, 1.0, 1.3), modes: Sequence[str] = HEAD_MODES, cap: float = 0.3) -> Dict:
    rows, agg = [], {m: {"in_view": 0, "counted": 0, "reacq": [], "lost": 0, "min_gap": math.inf,
                         "min_gap_driving": math.inf, "runs": 0}
                     for m in modes}
    for sp in speeds:
        for name, (w, others, secs) in scenarios(sp).items():
            for m in modes:
                r = run_follow(w, others, secs, m, cap)
                rows.append({"scenario": name, "speed": sp, "mode": m,
                             "in_view_pct": round(100.0 * r.in_view / max(r.counted, 1), 1),
                             "reacquire_s": [round(x, 2) if math.isfinite(x) else None for x in r.reacquire_s],
                             "lost": r.lost, "min_gap": round(r.min_gap, 3),
                             "min_gap_driving": round(r.min_gap_driving, 3), "said": r.said})
                a = agg[m]
                a["in_view"] += r.in_view
                a["counted"] += r.counted
                a["reacq"] += r.reacquire_s
                a["lost"] += r.lost
                a["min_gap"] = min(a["min_gap"], r.min_gap)
                a["min_gap_driving"] = min(a["min_gap_driving"], r.min_gap_driving)
                a["runs"] += 1
    summary = {}
    for m, a in agg.items():
        fin = sorted(x for x in a["reacq"] if math.isfinite(x))
        summary[m] = {"in_view_pct": round(100.0 * a["in_view"] / max(a["counted"], 1), 1),
                      "view_losses": len(a["reacq"]), "never_back": sum(1 for x in a["reacq"] if not math.isfinite(x)),
                      "reacquire_s_median": round(fin[len(fin) // 2], 2) if fin else None,
                      "reacquire_s_max": round(fin[-1], 2) if fin else None,
                      "lost_runs": a["lost"], "runs": a["runs"], "min_gap": round(a["min_gap"], 3),
                      "min_gap_driving": round(a["min_gap_driving"], 3)}
    return {"cap_rad_s": cap, "head_yaw_vel": HEAD_YAW_VEL, "head_yaw_acc": HEAD_YAW_ACC, "speeds": list(speeds),
            "summary": summary, "rows": rows}


HEAD_TEST_YAWS = (0.5, -0.5, 0.0)  # rad: runbook H0's turns (left, right, back), base still
HEAD_TEST_HOLD_S = 1.0  # s held at each


def head_test(robot, sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> Dict:
    """Runbook H0 (base still, nothing else moving): RobotHead at the follow loop's tick to each HEAD_TEST_YAWS and
    back; the measured head yaw against the command every tick (the 12-12 probe streamed at 100 Hz; follow sends at
    20 Hz: unmeasured). Returns the record (worst trail, call times, refusals)."""
    h = RobotHead(robot, say_log=print)
    worst, rows = 0.0, []
    for target in HEAD_TEST_YAWS:
        t_end = None
        while True:
            n = h.sent
            h(target)
            if h.sent == n:
                return {"ok": False, "why": f"refused: {h.skipped}", **h.summary()}
            sleep(h.dt)
            meas = float(robot.joint_positions([HEAD_YAW_JOINT])[0])
            worst = max(worst, abs(meas - h.slew.yaw))
            rows.append((round(h.slew.yaw, 4), round(meas, 4)))
            if h.slew.yaw == target and h.slew.v == 0.0:
                t_end = t_end or clock() + HEAD_TEST_HOLD_S
                if clock() >= t_end:
                    break
    robot.gate.head_still()
    return {"ok": True, "trail_max_rad": round(worst, 4), "ticks": len(rows), **h.summary()}


def _real_head_test() -> int:
    """H0 on the Thor: the head alone, the base still, through a read-only-arm RealG2 (no arm command is sent)."""
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "g2"))
    from g2common import gdk  # noqa: E402  (the vendor GDK: only on the Thor)
    from real_g2 import RealG2  # noqa: E402

    from roplay.runtime.g2.carry_pose_test import DEMO_TABLE, _open_floor
    from roplay.sim.tabletop import load, to_scene

    with gdk() as g:
        robot = RealG2(g.Robot(), to_scene(_open_floor(load(DEMO_TABLE))), torso=False)
        rec = head_test(robot)
    print(json.dumps(rec, indent=1))
    return 0 if rec["ok"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", default="eval", choices=("eval", "head-test"),
                    help="eval: the twin difference; head-test: runbook H0 on the Thor (needs --real)")
    ap.add_argument("--real", action="store_true", help="head-test: move the robot's head (base still, e-stop in hand)")
    ap.add_argument("--cap", type=float, default=0.3, help="the robot's joint speed cap now (rad/s)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.what == "head-test":
        if not args.real:
            print("head-test moves the robot's head: add --real (base still, e-stop in hand)")
            return 2
        return _real_head_test()
    t0 = time.perf_counter()
    rec = twin_eval(cap=args.cap)
    rec["wall_s"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(rec["summary"], indent=1))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(rec, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
