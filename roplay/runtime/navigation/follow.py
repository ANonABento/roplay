"""Follow-me: keep a set gap to one person, by velocity (docs/research/navigation_plan_1212.md §5).

Pure and stepped (no threads, no robot): each tick takes the time, the base pose (odom) and where the person was seen
this tick (odom x, y, or None), and returns the twist to send (velocity mode), the head yaw that keeps the person in
view, a state and, once, a line to say. The same object runs in the twin (`twin_drive.follow`) and, later, on the robot
behind `g2base` (smart velocity mode, `request_chassis_control(2)`, every tick renewed within SMART_TIMEOUT_S).

Rules, all from the vendor's own guarded navigation unless marked ours (`base_limits`):
- **The gap.** Drive only once the person is beyond PED_RESUME; stop by PED_STOP (+ ARRIVE_POS). Between the two the robot keeps
  rolling if it was rolling (hysteresis, no stop-go at the set point).
- **Never closer than PED_STOP**, by construction: the speed is capped by what still stops before PED_STOP from the
  person's last seen spot if they stopped dead (`Limits.v_for_room`), counting what the base covers in SENSE_LAG.
- **Speed.** A gap term plus the person's own speed along the robot's heading (so it keeps up instead of lagging), under
  the base ceiling (`Limits`): our 0.3 m/s until the stop tests, the vendor's 0.7 m/s once the user allows.
- **Turning.** Toward the person; the forward speed falls with the bearing (cos), so a big turn is made mostly on the spot.
- **One person.** A detection further than TRACK_GATE from the track's prediction is someone else: ignored.
- **Lost.** Unseen: brake to a stop at once (never drive toward someone it can't see), keep turning toward where they
  were heading for up to SEARCH_S, then LOST: stop and say LOST_LINE. Seen again in time: follow on.
- **Stop.** `stop(why)`: brake now, STOPPED for good (a stop word, the gate, the brain).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Optional, Tuple

from roplay.runtime.navigation.base_limits import (ARRIVE_POS, PED_ABORT_S, PED_RESUME, PED_STOP, TRACK_GATE, Limits)
from roplay.runtime.navigation.places import wrap

FOLLOWING, HOLDING, SEARCHING, LOST, STOPPED = "following", "holding", "searching", "lost", "stopped"
GIVING_WAY = "giving way"  # backing off the person who walks in (nav-follow2, docs/research/nav_backing.md)
SENSE_LAG = 0.1  # s, a person position is this old when it arrives: the head feed runs at 10 Hz (configs/social/head.yaml)
STOP_LAG_S = 0.3  # s (nav-smooth): the person's dead stop reaches the base this late for the stop's room (a frame's age, the
#                   person model, the DDS hop: unmeasured; SENSE_LAG's 0.1 left 2-3 cm over the 1.15 m bar in the twin)
STOP_BRAKE = 0.5  # m/s^2 the base slows at in velocity mode (robot 12-15: ~0.5 after a killed sender; 12-18: 0.57)
SEARCH_S = PED_ABORT_S  # s, look for a lost person this long: the vendor's own hold-then-abort time
K_GAP = 1.0  # 1/s, speed per metre of gap beyond PED_STOP (ours, tuned in the twin: 0.3 m over -> the 0.3 m/s ceiling)
K_TURN = 1.5  # 1/s, turn rate per radian of bearing (ours, twin-tuned: 20 deg -> 0.5 rad/s, the turn ceiling)
TRACK_ALPHA, TRACK_BETA = 0.6, 0.2  # alpha-beta filter gains on the person's floor position (ours, twin-tuned)
HEAD_YAW_MAX = 1.2217  # rad, the head yaw command limit (vendor MC/model/head_yaw.yaml, vendor_assets_thor_1212 #1)
LOST_LINE = "I lost you, so I'll wait here."
COAST_S = 0.5  # s: unseen this long, the track stops moving on its last speed and holds where it got to (a person
#                hidden by someone crossing is ~0.4 s behind them at 1.2 m/s; past that the speed is a guess)
GATE0 = 0.5  # m: a seen person moves this little between two 10 Hz frames plus the head's detection scatter (twin:
#              people_seen's spread on a still person is ~2-4 cm; a walk at WALK_MAX covers 0.15 m per frame)
WALK_MAX = 1.5  # m/s: a brisk walk (Winter ch. 4: 1.3-1.5 m/s fast walking); the gate grows this fast while unseen
APPROACH_ON = os.environ.get("ROPLAY_FOLLOW_APPROACH", "1") != "0"  # =0: the stop room without the person's approach
#                                                                  and the ramped stop (before nav-follow2; A/B benches)
GIVE_WAY_ON = os.environ.get("ROPLAY_FOLLOW_GIVE_WAY", "1") != "0"  # =0: never back away (before nav-follow2)
GIVE_WAY_IN = PED_STOP - 0.10  # m: the person this close and walking in -> back away ...
GIVE_WAY_OUT = PED_STOP  # m ... back to the stand-off
GIVE_WAY_NEAR = 1.00  # m: closer than this, back away even if they stand (to here; the vendor backs off by itself nearer)
APPROACH_STILL = 0.08  # m/s: slower than this toward the robot = standing (the track's speed scatter on a still person)
REV_GIVE_WAY = 0.15  # m/s: backing speed cap (backing.REV_MAX; a person stepping back)
REV_GIVE_MIN = 0.04  # m/s: the slowest backing step (the gap term alone creeps to the stand-off forever)
GIVE_WAY_TOL = 0.03  # m short of the stand-off where backing ends
GIVE_WAY_FACE_ON = os.environ.get("ROPLAY_FOLLOW_GIVEWAY_FACE", "1") != "0"  # =0: back straight whatever their bearing
GIVE_WAY_BEARING = math.radians(60)  # rad: the person further off the nose than this -> no backing (a reverse closes on them
#                                      beyond 90 deg and gains little past 60), face them first (nav-follow3)
VENDOR_RESUME = 0.2  # m further the person must be than at a vendor hold before follow drives again (ours, nav-follow2)
# nav-follow3 (simbench proc 5, procthor 14): a vendor hold with the person far off isn't for them (12-17's holds for the
# person came at 1.4-1.6 m) -- it is for something by the base. The person, waiting for the robot ~3 m on, never gets
# VENDOR_RESUME further, and the follow held for good (37 s, both still). Behind ROPLAY_FOLLOW_HOLD_LAPSE=1: a hold
# taken with the person at least VENDOR_PERSON_M off lapses after VENDOR_LAPSE_S (the drive tries again: the vendor's
# own dither, our watch / go-round see to the rest). Off: exactly as before
HOLD_LAPSE_ON = os.environ.get("ROPLAY_FOLLOW_HOLD_LAPSE", "0") == "1"
VENDOR_PERSON_M = 2.0  # m: a vendor hold with the person this far or further is not for them
VENDOR_LAPSE_S = 3.0  # s: such a hold's resume bar lapses after this
MIN_DT = 0.05  # s: the speed update's shortest interval (a 20 Hz tick). A detection folded in ~1 ms after the last one
#                (the enrolment frame read again on the first tick) made residual / 1 ms = a run-away speed (nav-follow2:
#                replan_twin's tracks ran off at enrolment); the position still takes the full alpha step


@dataclass
class FollowCmd:
    v: float  # m/s forward
    w: float  # rad/s
    head_yaw: float  # rad, relative to the base
    state: str
    say: Optional[str] = None
    gap: Optional[float] = None  # m to the person's estimate


class PersonTrack:
    """Constant-velocity (alpha-beta) track of one person on the floor, odom frame. Unseen, it runs on at its last
    speed for COAST_S only, then holds there; the gate a detection must fall in grows from GATE0 at WALK_MAX per
    unseen second, capped by TRACK_GATE (nav4: before, the prediction ran on forever under a fixed 2 m gate, so a
    person who turned while hidden was never taken back -- twin follow_head `pillar_turn` at 1.3 m/s: LOST)."""

    def __init__(self, t: float, xy: Tuple[float, float]):
        self.t, self.x, self.y, self.vx, self.vy = t, float(xy[0]), float(xy[1]), 0.0, 0.0
        self.last_seen = t

    def predict(self, t: float) -> Tuple[float, float]:
        dt = min(t, max(self.t, self.last_seen + COAST_S)) - self.t
        return self.x + self.vx * dt, self.y + self.vy * dt

    def gate(self, t: float) -> float:
        return min(TRACK_GATE, GATE0 + WALK_MAX * max(0.0, t - self.last_seen))

    def update(self, t: float, xy: Optional[Tuple[float, float]]) -> bool:
        """Fold in a detection (None: unseen). False: it was too far from the prediction (someone else), ignored."""
        if xy is None:
            return False
        px, py = self.predict(t)
        if math.hypot(xy[0] - px, xy[1] - py) > self.gate(t):
            return False
        # the residual built up since they were last seen: after a coast the track's own t is where it stopped (up to
        # COAST_S after last_seen, maybe a hair before now), and dividing by that left ~1 ms made a ~100 m/s speed
        # (nav-person-view 12-16: twin N6 seed 1 at the drive pitch, the user hidden 0.5 s by a crosser -> lost)
        dt = max(t - self.last_seen, MIN_DT)
        rx, ry = xy[0] - px, xy[1] - py
        self.x, self.y = px + TRACK_ALPHA * rx, py + TRACK_ALPHA * ry
        self.vx += TRACK_BETA * rx / dt
        self.vy += TRACK_BETA * ry / dt
        self.t = self.last_seen = t
        return True


def _steer(bearing: float, pose: Tuple[float, float, float], aim: Optional[Tuple[float, float]], moving: bool) -> float:
    """The bearing the base turns by: to `aim` while driving (follow_trail), else to the person."""
    if aim is None or not moving:
        return bearing
    return wrap(math.atan2(aim[1] - pose[1], aim[0] - pose[0]) - pose[2])


class FollowController:
    def __init__(self, limits: Limits = Limits.ceiling()):
        self.lim = limits
        self.track: Optional[PersonTrack] = None
        self.state = FOLLOWING
        self.v = 0.0
        self.moving = False
        self.why: Optional[str] = None
        self._said = False
        self.gap: Optional[float] = None  # the last step's gap to the track
        self.giving = False  # backing away from the person (give way)
        self.desire = 0.0  # m/s the last step wanted before the ramp (FollowCmd.v is ramped from the speed really sent:
        #                    under a cap it reads sent + accel * dt, nav-follow2 12-17 run c: "want 0.025-0.065")
        self.resume_at: Optional[float] = None  # after a vendor hold: drive again only past this gap (vendor_held)
        self.lapse_at: Optional[float] = None  # (HOLD_LAPSE_ON) when that bar lapses
        self.t_last = 0.0  # the last step's t

    def start(self, t: float, xy: Tuple[float, float]) -> None:
        """Enrol the person (the one who said "follow me": the caller picks them)."""
        self.track = PersonTrack(t, xy)
        self.state, self.v, self.moving, self.why, self._said = FOLLOWING, 0.0, False, None, False
        self.gap, self.resume_at, self.lapse_at = None, None, None
        self.giving = False

    def stop(self, why: str) -> None:
        self.state, self.why = STOPPED, why

    def vendor_held(self) -> None:
        """The base didn't move for our forward command (smooth.StallWatch: the vendor's smart mode holding -- in a
        follow, most often for the person themselves, a costmap obstacle 1.4-1.6 m out on 12-17). Stop asking: hold
        until they are VENDOR_RESUME m further than now (or the gap rule's own restart if that's further), instead of
        re-pushing into the hold every STALL_PAUSE (nav-follow2)."""
        self.moving = False
        if self.gap is not None:
            self.resume_at = self.gap + VENDOR_RESUME
            # (HOLD_LAPSE_ON: when the bar lapses -- only for a hold with the person far off, not theirs)
            self.lapse_at = self.t_last + VENDOR_LAPSE_S if HOLD_LAPSE_ON and self.gap >= VENDOR_PERSON_M else None

    def _ramp(self, want: float, dt: float) -> float:
        rate = self.lim.accel if want > self.v else self.lim.brake
        self.v = self.v + max(-rate * dt, min(rate * dt, want - self.v))
        return self.v

    def step(self, t: float, dt: float, pose: Tuple[float, float, float],
             seen: Optional[Tuple[float, float]], aim: Optional[Tuple[float, float]] = None) -> FollowCmd:
        """`aim` (nav-fix1, follow_trail): a point on the person's own trail to steer for instead of the person (round
        a door jamb or a table's corner they walked round); the gap, the speed and the head still go by the person.
        None: straight at the person (as before)."""
        if self.track is None:
            raise RuntimeError("follow: start() first")
        self.desire = 0.0
        self.t_last = t
        if self.lapse_at is not None and t >= self.lapse_at:
            self.resume_at = self.lapse_at = None
        if self.state in (STOPPED, LOST):
            return FollowCmd(self._ramp(0.0, dt), 0.0, 0.0, self.state)
        got = self.track.update(t, seen)
        px, py = self.track.predict(t)
        dx, dy = px - pose[0], py - pose[1]
        gap, bearing = math.hypot(dx, dy), wrap(math.atan2(dy, dx) - pose[2])
        head = max(-HEAD_YAW_MAX, min(HEAD_YAW_MAX, bearing))
        if not got and t - self.track.last_seen > SENSE_LAG * 1.5:  # unseen past one frame: search, never drive blind
            if t - self.track.last_seen > SEARCH_S:
                self.state = LOST
                say, self._said = (None if self._said else LOST_LINE), True
                return FollowCmd(self._ramp(0.0, dt), 0.0, head, LOST, say, gap)
            self.state, self.moving = SEARCHING, False
            w = max(-self.lim.wz, min(self.lim.wz, K_TURN * bearing))
            return FollowCmd(self._ramp(0.0, dt), w, head, SEARCHING, None, gap)
        self.gap = gap
        if gap > PED_RESUME and (self.resume_at is None or gap > self.resume_at):
            self.moving, self.resume_at = True, None
        elif gap <= PED_STOP + ARRIVE_POS:  # at the gap, within the arrival bar: stop (no creeping at the set point)
            self.moving, self.resume_at = False, None
        want = 0.0
        # the person's own speed toward the robot (nav-follow2, 12-17 gaze run: someone crossing in at ~1.2 m/s took the
        # gap 1.68 -> 1.07 m in 0.3 s while the command ramped 0.25 -> 0.10 m/s; the robot was still closing at 1.06 m)
        ux, uy = (dx / gap, dy / gap) if gap > 1e-6 else (1.0, 0.0)
        approach = max(0.0, -(self.track.vx * ux + self.track.vy * uy)) if APPROACH_ON else 0.0
        vf = max(0.0, self.v)  # (backing: no forward speed to stop)
        room = gap - PED_STOP - vf * STOP_LAG_S - approach * (STOP_LAG_S + vf / STOP_BRAKE)
        if self.moving:
            ff = max(0.0, self.track.vx * math.cos(pose[2]) + self.track.vy * math.sin(pose[2]))
            # the room to the stop is counted to where they were last SEEN (the track's prediction runs on a few frames
            # after a dead stop: beta 0.2), the base covering STOP_LAG_S more before it hears, braking at STOP_BRAKE (what
            # the base really does in velocity mode, not the 1.0 the vendor's stop controller is set to)
            raw = math.hypot(seen[0] - pose[0], seen[1] - pose[1]) if got and seen is not None else gap
            room = min(gap, raw) - PED_STOP - vf * STOP_LAG_S - approach * (STOP_LAG_S + vf / STOP_BRAKE)
            want = min(self.lim.vx, K_GAP * (gap - PED_STOP) + ff,
                       math.sqrt(2 * min(STOP_BRAKE, self.lim.brake) * max(0.0, room)))
            want *= max(0.0, math.cos(_steer(bearing, pose, aim, self.moving)))
        self.state = FOLLOWING if self.moving else HOLDING
        self.desire = max(0.0, want)
        w = max(-self.lim.wz, min(self.lim.wz, K_TURN * _steer(bearing, pose, aim, self.moving)))
        if GIVE_WAY_ON and not self.moving:
            # give way (docs/research/nav_backing.md): the person walks in inside the stand-off (or stands closer than
            # GIVE_WAY_NEAR) -> step back, facing them, to the stand-off PED_STOP, then hold. The driver judges
            # whether it may (the rear watch, its own trail): backing.py
            # once giving way it backs on to the stand-off even when they have stopped (12-18 R1b: it stopped at 1.0 m
            # and held there; the user expected the ~1.2 m stand-off back)
            if (gap < GIVE_WAY_IN and approach > APPROACH_STILL) or gap < GIVE_WAY_NEAR or \
                    (self.giving and gap < GIVE_WAY_OUT - GIVE_WAY_TOL):
                if GIVE_WAY_FACE_ON and abs(bearing) > GIVE_WAY_BEARING:
                    # nav-follow3: the person beside or behind -- backing straight away (the driver backs straight)
                    # would close on them (simbench procthor 14: backed at 0.15 m/s with them at 105 -> 175 deg, the
                    # gap 0.92 -> 0.73 m, 0.17 m off their body). No reverse: face them first (the holding turn, the
                    # turn guard's to allow), back off once they are ahead
                    self.giving, self.state, self.desire = True, GIVING_WAY, 0.0
                    self.v = 0.0
                    return FollowCmd(0.0, w, head, GIVING_WAY, None, gap)
                rev = min(REV_GIVE_WAY, max(REV_GIVE_MIN, K_GAP * (GIVE_WAY_OUT - gap) + approach))
                self.giving, self.state, self.desire = True, GIVING_WAY, -rev
                self.v += max(-self.lim.accel * dt, min(self.lim.accel * dt, -rev - self.v))
                return FollowCmd(self.v, w, head, GIVING_WAY, None, gap)
        self.giving = False
        if self.v < 0.0:  # (was backing: stop the reverse at the base's own brake, a zero command)
            self.v = 0.0
            return FollowCmd(0.0, w, head, self.state, None, gap)
        if APPROACH_ON and room <= 0.0 and self.v > 0.0:
            # no room left to the stand-off (they came in, or stopped dead close): a zero command now -- the base brakes
            # at what it can (~0.55 m/s^2 measured), not the command's ramp on top of the lag
            self.v = 0.0
            return FollowCmd(0.0, w, head, self.state, None, gap)
        return FollowCmd(self._ramp(max(0.0, want), dt), w, head, self.state, None, gap)
