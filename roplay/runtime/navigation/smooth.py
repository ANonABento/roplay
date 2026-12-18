"""Smooth driving near things in the vendor's smart velocity mode (nav-smooth, robot 12-18).

**The cause of the wiggle** (the user: "when there's an object ahead the wheels wiggle around a lot -- trying to go left,
trying to go right, not really going"): the smart mode (request_chassis_control(2), MPPI-filtered, collision check on)
slows a forward command from ~0.8-1 m and holds it ~0.35-0.40 m short of a box (12-15, 12-18). Our watch's own stop band
at 0.3 m/s is only stopping_distance(0.3) = 0.20 m, so it never fired: our loops went on commanding 0.3 m/s forward into
the vendor's hold, and the vendor's MPPI, given a forward wish it may not obey, kept trying sideways ways out (12-18
brake: 8 s at 0.002-0.024 m/s, the pose swinging +-1.2 cm, +-1 deg; the wheels steering back and forth). drive_path's
heading control then chased that yaw (small wz of flipping sign), and drive_path only gave up once the path's end came
inside our band (12-18 speed: 0.9 m in 38 s, "blocked 0.58 m ahead").

**The answer**: never ask the smart mode for what it won't do.
- `cap(distance)`: forward speed tapered to stop HOLD_GAP short of what our watch sees ahead (a stop band larger than
  the vendor's, never smaller than ours: our watch's limits stay as they are on top);
- `held(distance)`: inside HOLD_GAP a forward wish is held by us: a zero twist (no wz either while held), and the loop's
  own held path runs (drive_path: blocked after WATCH_HOLD_S -> "Should I wait, or go around?"; the replanning core:
  its ladder);
- `StallWatch`: commanding forward but not moving for STALL_S (the vendor holding for something our LiDAR doesn't see:
  low, glass, its ultrasonics) -> held the same way, a zero twist for STALL_PAUSE before trying again;
- `WzFilter`: a deadband with hysteresis on the turn: no heading trims of a few mrad/s flipping sign on the pose's
  noise (each flip re-steers the wheels), most of all at the taper's low speeds.
`ROPLAY_NAV_SMOOTH=0` turns it all off (the old behaviour, for A/B in the twin: smooth_twin).
"""

from __future__ import annotations

import math
import os
from typing import Optional, Tuple

SMOOTH_ENV = "ROPLAY_NAV_SMOOTH"
VENDOR_HOLD = 0.40  # m ahead (our strip distance) where the smart mode holds a forward command (12-15: 0.40; 12-18:
#                     0.31-0.39 while dithering)
HOLD_GAP = 0.45  # m: we stop this far short ourselves (VENDOR_HOLD + 5 cm: the vendor never has to hold us)
HOLD_K = 0.8  # 1/s: the taper's speed per metre beyond HOLD_GAP (the vendor's own slope, 12-18: 0.22 m/s at 0.48 m,
#               0.09 at 0.38 -- at most what it lets through, so it never fights us; full 0.3 m/s from 0.83 m)
MIN_V = 0.04  # m/s: the taper's slowest forward command short of HOLD_GAP (path_follow.MIN_DRIVE)
STALL_S = 1.0  # s commanding forward (> STALL_CMD) while the base is still (< STALL_SPEED) -> held
STALL_CMD = 0.05  # m/s
STALL_SPEED = 0.03  # m/s (the pose speed's noise is ~0.01; the 12-18 dither 0.002-0.024)
STALL_PAUSE = 1.0  # s of zero twist after a stall before a forward command is tried again
WZ_DEAD = 0.05  # rad/s: a turn command smaller than this while slower than LOW_V is sent as 0
LOW_V = 0.05  # m/s
WZ_TRIM_ON = 0.03  # rad/s: driving, a heading trim starts at this (path_follow K_HEAD 1.8: a 1 deg error) ...
WZ_TRIM_OFF = 0.015  # rad/s ... and ends under this


def enabled(env=None) -> bool:
    return (os.environ if env is None else env).get(SMOOTH_ENV, "1") != "0"


PLAIN_HOLD_GAP = 0.15  # m: nav-goto3, our hold gap when our velocity loops run in the vendor's plain mode
#                        (ROPLAY_NAV_PLAIN=1: no vendor hold to keep clear of; nav_simbench §5 step 1, 0.15-0.24 m short)


def hold_gap() -> float:
    """Our hold gap now: HOLD_GAP (the smart mode's hold + 5 cm), or PLAIN_HOLD_GAP under ROPLAY_NAV_PLAIN=1."""
    from roplay.runtime.navigation.vendor_pad import plain_on

    return PLAIN_HOLD_GAP if plain_on() else HOLD_GAP


def cap(distance: Optional[float]) -> float:
    """The fastest forward command with `distance` m free ahead (None / inf: nothing seen)."""
    if distance is None or not math.isfinite(distance):
        return math.inf
    g = hold_gap()
    if distance <= g:
        return 0.0
    return max(MIN_V, HOLD_K * (distance - g))


def held(distance: Optional[float]) -> bool:
    return distance is not None and distance <= hold_gap()


class WzFilter:
    """A deadband with hysteresis on the turn command: a trim starts at `on` rad/s and ends under `off` (driving:
    WZ_TRIM_ON / OFF; slower than LOW_V: WZ_DEAD / half); a trim that flips sign under `on` ends (no left-right
    hunting on the pose's 3 mm noise: each flip re-steers the wheels -- twin: 4 reversals/s in the taper)."""

    def __init__(self):
        self.sign = 0

    def __call__(self, vx: float, wz: float) -> float:
        on, off = (WZ_TRIM_ON, WZ_TRIM_OFF) if abs(vx) >= LOW_V else (WZ_DEAD, WZ_DEAD / 2)
        s = 1 if wz > 0 else -1 if wz < 0 else 0
        if abs(wz) >= on:
            self.sign = s
        elif abs(wz) < off or s != self.sign:
            self.sign = 0
        return wz if self.sign else 0.0


class StallWatch:
    """Forward commanded, base still: after STALL_S -> stalled; then STALL_PAUSE of hold (`holding(t)`)."""

    def __init__(self):
        self.since: Optional[float] = None
        self.until = -math.inf
        self.count = 0

    def holding(self, t: float) -> bool:
        return t < self.until

    def update(self, t: float, cmd_vx: float, speed: Optional[float]) -> bool:
        """One tick (after the command is known): True when it just stalled (hold from now)."""
        if cmd_vx <= STALL_CMD or speed is None or speed >= STALL_SPEED:
            self.since = None
            return False
        if self.since is None:
            self.since = t
            return False
        if t - self.since >= STALL_S:
            self.since, self.until = None, t + STALL_PAUSE
            self.count += 1
            return True
        return False


# --- nav-doorway: the tight mode, behind ROPLAY_NAV_TIGHT=1 (docs/research/nav_doorway.md) ----------------------------
# Why the 0.45 m above can't just be lowered: in the smart mode the vendor's collision check (remote_controller_smart.yaml
# enable_collision_check, enable_3d: the robot's sphere model -- base_link spheres inflated 0.16 m, the live arms, a
# 0.21 m sphere per hand, g02/robot_node.yaml) holds us ~0.35-0.40 m short ahead and, by the same inflation, ~0.13-0.16 m
# beyond each side of the chassis: a 0.66 m base is ~0.92-0.98 m wide to it, wider than a door. So a squeeze is driven in
# the vendor's PLAIN mode (0: remote_controller.yaml, enable_collision_check: false; already ours for the final approach,
# arrive.PLAIN_MODE), at crawl speed, with OUR watch as the stop, and only where our sensors show a passage our own
# envelope fits through; everywhere else the smart mode stays on (the vendor's check is a second layer).
TIGHT_ENV = "ROPLAY_NAV_TIGHT"
# The stop physics (robot): velocity-mode braking A_MEAS and the command latency LAT_CMD fitted to both stops we have --
# 12-15 velmode B (0.36 m/s -> 0.19 m) and 12-17 brake 093738 (our watch's zero at 0.187 m/s -> 0.065 m):
# d = v * LAT_CMD + v^2 / (2 A_MEAS) solves to A_MEAS 0.48 m/s^2, LAT_CMD 0.15 s.
A_MEAS = 0.48  # m/s^2
LAT_CMD = 0.15  # s from our zero twist to the wheels braking (DDS, the vendor's controller at 100 Hz, its ramp)
LAT_SENSE = 0.20  # s: an obstacle seen in CONFIRM (2) sweeps of the 10 Hz Mid-360 before the watch stops
SENSE_ERR = 0.03  # m: Mid-360 range sigma 2 cm + the quantile's spread on a face (watch.QUANTILE)
TIGHT_BASE = 0.05  # m always kept beyond the physics (pose noise ~3 mm, the 5 cm costmap cell, the unknown)
VENDOR_SIDE = 0.15  # m beyond each side of our footprint where the smart mode's check reacts, computed from its sphere
#                     config: the chassis mesh's half width 0.318 (model) + base_link inflation 0.16 = 0.478 -> 0.148
#                     past our 0.33 (the elbows: 0.344 + 0.05 = 0.394; the hands: 0.21 + 0.21 = 0.42 -- inside it). Its
#                     measured hold AHEAD (0.35-0.40) is more than the spheres give (0.14): if the sides hold wider too,
#                     the stall trigger (Squeeze.update `stalled`) still starts the squeeze
# nav-goto3: the vendor's padding as configured on the robot (vendor_pad: ROPLAY_VENDOR_BASE_INFLATION; unset = 0.16 =
# the numbers above, unchanged)
from roplay.runtime.navigation import vendor_pad as _vp  # noqa: E402

if abs(_vp.base_inflation() - _vp.TODAY) > 1e-9:
    VENDOR_HOLD = _vp.vendor_hold(_vp.base_inflation())
    HOLD_GAP = VENDOR_HOLD + _vp.HOLD_SPARE
    VENDOR_SIDE = _vp.smart_side(_vp.base_inflation())
CARRY_HALF_WIDTH = 0.344  # m: the robot's widest point in the carry pose, base_link frame -- the elbows (arm_*_link4,
#                           1.0-1.2 m up), from the twin model's FK of posture.carry_pose (12-17); the chassis is 0.318
SQUEEZE_V = 0.10  # m/s: the fastest forward speed in the plain mode (gap_for(0.1) = 0.125 m; the watch's own band 0.075 m)
SQUEEZE_SIDE = 0.03  # m: the watch's side margin while squeezing (0.66 m base -> a 0.72 m swept strip: a 0.76 m door
#                      leaves 2 cm a side, a 0.80 m one 4 cm, centred)
SQUEEZE_LOOK = 0.60  # m ahead (footprint contact, the vendor's envelope): a narrowing this near starts a squeeze (the
#                      vendor holds at 0.35-0.40 and lets 0.16-0.2 m/s through at 0.6: our 0.3 -> 0.1 m/s needs ~0.13 m)
SQUEEZE_PASS = 0.60  # m our swept strip must be clear ahead (or to the leg's end) for a squeeze: a passage, not a wall
SQUEEZE_FAN = math.radians(20)  # rad: the most a squeeze turns on the spot to square up to a passage
SQUEEZE_FAN_N = 8  # turns a side tested (2.5 deg apart)
ALIGN_TOL = math.radians(2.0)  # rad: squared up (the turn left under this is left to the path's own trims)
ALIGN_K = 1.0  # 1/s: turn rate per rad while squaring up (at most ALIGN_WZ)
ALIGN_WZ = 0.2  # rad/s
BODY_BAND = (0.05, 1.80)  # m over the floor: the robot's whole height incl. the carried arms (explore.OBST_BAND: base top
#                           + carry-pose arms ~1.8 m, above the robot's 1.5-1.6 m crouched top); the carry pose keeps the
#                           arms inside the footprint (preflight arms_ok; tests/test_navigation carry-pose checks)
TURN_R = 0.53  # m: a turn on the spot sweeps the corners to this (real_nav.TURN_SWEEP_R)
SIDESTEPS = (0.0, 0.04, -0.04, 0.08, -0.08, 0.12, -0.12)  # m sideways a passage may lie (the centring steps there)
SQUEEZE_EXIT_S = 0.5  # s the vendor's envelope must stay clear (ahead and alongside) before the smart mode comes back
SQUEEZE_CENTRE_K = 0.6  # 1/s: sideways speed per metre off the gap's middle (the wheels steer: no turn needed)
SQUEEZE_VY = 0.05  # m/s: the most sideways speed while centring (half SQUEEZE_V: the strip test follows the motion)
CENTRE_DEAD = 0.01  # m off the middle not corrected (the 2 cm LiDAR noise; each correction re-steers the wheels)
EXIT_SLACK = 0.03  # m: leaving a squeeze needs the vendor's envelope this much wider clear (+ 2x ahead) than entering
SQUEEZE_GOAL_KEEP = 1.0  # m: go_around starts no squeeze this near its goal (the arrival's last metre, as before)
SIDE_REACH = 0.25  # m beyond each side looked at for the gap's walls (a door jamb, a box, a corridor wall)
# nav-goto2: a squeeze the vendor's hold started (a stall: its envelope met something our model of it doesn't see -- a
# door jamb's thin edge gives the LiDAR fewer than MIN_POINTS in the envelope) stays in the plain mode until the base has
# crawled this far from where it began: the body's length and SQUEEZE_PASS, i.e. through the passage. Before (12-18
# simbench `doorway proc 1 --variant tight`), the model saw no narrowing, went back to the smart mode 0.5 s later and
# the vendor held it again at the jamb, until the drive's time ran out.
STALL_THROUGH_M = 0.40 + 0.39 + SQUEEZE_PASS  # m (FOOTPRINT front + back + SQUEEZE_PASS: 1.39)


# the body strip's side margin beyond FOOTPRINT (whole height: the elbows stick out 1.4 cm past the footprint's side):
# SQUEEZE_SIDE kept beyond the elbows -> a 0.748 m strip (a 0.80 m door: 2.6 cm a side to centre in; 0.76 m: 0.6 cm)
BODY_SIDE = 0.0  # (set below, once FOOTPRINT is known)


def tight_on(env=None) -> bool:
    return (os.environ if env is None else env).get(TIGHT_ENV, "") == "1"


def gap_for(v: float) -> float:
    """The speed-scaled stop gap (bare footprint, m): what the base needs to stop from `v` m/s on our own watch --
    sensing (LAT_SENSE) + command latency (LAT_CMD) + braking (A_MEAS) + SENSE_ERR + TIGHT_BASE. 0.08 m standing,
    0.10 m at MIN_V, 0.125 m at 0.1 m/s, 0.28 m at 0.3 m/s."""
    v = max(0.0, v)
    return TIGHT_BASE + SENSE_ERR + v * (LAT_SENSE + LAT_CMD) + v * v / (2 * A_MEAS)


TIGHT_HOLD_GAP = gap_for(MIN_V)  # m (0.096): a squeeze's hold gap (the taper below arrives at MIN_V)


def tight_stopping_distance(speed: float, sweep_period: float = 0.1) -> float:
    """The watch's stop band while squeezing: watch.stopping_distance with the measured braking and the command
    latency (the default one has DECEL 0.5 and no latency: at 0.3 m/s its 5 cm margin is all latency) and a 3 cm
    margin. 0.075 m at 0.1 m/s."""
    from roplay.runtime.navigation.watch import CONFIRM

    v = max(0.0, speed)
    return v * (sweep_period * CONFIRM + LAT_CMD) + v * v / (2 * A_MEAS) + SENSE_ERR


def cap_at(distance: Optional[float], gap: float) -> float:
    """`cap` with another hold gap (the squeeze's): the same HOLD_K taper, which stays outside gap_for at every speed
    (v = HOLD_K (d - gap) needs d = gap + v / 0.8: 0.47 m at 0.3 m/s where gap_for asks 0.28)."""
    if distance is None or not math.isfinite(distance):
        return math.inf
    if distance <= gap:
        return 0.0
    return max(MIN_V, HOLD_K * (distance - gap))


def _contact(pts, direction, side: float):
    from roplay.runtime.navigation.watch import travel_to_contact

    import numpy as np

    if pts is None or not len(pts):
        return np.zeros(0)
    t = travel_to_contact(pts, direction, side_margin=side)
    return t[np.isfinite(t)]


def _robust_min(t, k: int = 2) -> float:
    """The (k+1)-th smallest (one or two stray returns don't count; real_nav.BARE_KTH), inf when too few."""
    import numpy as np

    from roplay.runtime.navigation.watch import MIN_POINTS

    if len(t) < MIN_POINTS:
        return math.inf
    return float(np.partition(t, k)[k])


def alongside(pts, side: float, ahead: float = 0.0) -> int:
    """How many points lie beside / on the footprint widened by `side` (x from its back to `ahead` past its front):
    the vendor's check sees them as a collision now."""
    import numpy as np

    from roplay.runtime.navigation.watch import FOOTPRINT

    if pts is None or not len(pts):
        return 0
    f, b, s = FOOTPRINT
    p = np.asarray(pts, float)
    return int(np.sum((p[:, 0] > -b) & (p[:, 0] < f + ahead) & (np.abs(p[:, 1]) < s + side)))


def line_up(pts, remaining: float = math.inf, prefer: int = 0) -> Optional[Tuple[float, float]]:
    """(turn, sidestep): the smallest turn on the spot (rad, + left, up to SQUEEZE_FAN) and sideways step (m, SIDESTEPS)
    after which our swept strip (SQUEEZE_SIDE a side) is clear SQUEEZE_PASS straight ahead (or to the leg's end); None:
    no way through. (The footprint turns with the base: met at 13 deg a 0.76 m door is 0.88 m wide to it -- it must
    turn square first; off-centre it steps sideways: the wheels steer.) The strip must be clear for the whole body
    to pass (SQUEEZE_PASS + its length): a box turned 14 deg slides its front 0.7 m through a 0.80 m door before its
    widest part reaches the jambs. `prefer` (+1 / -1): among equal turns, that side first (no left-right hunting
    while squaring up)."""
    import numpy as np

    from roplay.runtime.navigation.watch import FOOTPRINT

    need = min(SQUEEZE_PASS + FOOTPRINT[0] + FOOTPRINT[1], max(0.0, remaining)) + TIGHT_HOLD_GAP
    p = np.asarray(pts, float).reshape(-1, 2) if pts is not None and len(pts) else np.zeros((0, 2))
    first = -1 if prefer < 0 else 1
    turns = [0.0] + [sgn * k * SQUEEZE_FAN / SQUEEZE_FAN_N for k in range(1, SQUEEZE_FAN_N + 1)
                     for sgn in (first, -first)]
    for a in turns:
        c, s_ = math.cos(a), math.sin(a)
        q = p @ np.array([[c, -s_], [s_, c]])  # (the points in the base's frame once turned by a)
        if a and len(p) and np.any(np.hypot(p[:, 0], p[:, 1]) < TURN_R):
            continue  # (no room to turn: a corner would sweep into something)
        for dy in SIDESTEPS:
            if dy and lateral_room(q, 1 if dy > 0 else -1) < abs(dy) + SENSE_ERR:
                continue
            if _robust_min(_contact(q - (0.0, dy), (1.0, 0.0), BODY_SIDE)) >= need:
                return a, dy
    return None


def lateral_room(pts, sign: int) -> float:
    """How far the body (BODY_SIDE wider a side than the footprint) can step sideways (`sign` +1 left, -1 right) before
    touching something (robust: the 3rd nearest; inf: nothing)."""
    return _robust_min(_contact(pts, (0.0, float(sign)), BODY_SIDE))


def centre_offset(pts, ahead: float = 0.60) -> Optional[float]:
    """Where the gap's middle is sideways (base frame, m, + left), from the nearest things beside the footprint (x
    from its back to `ahead` past its front, within SIDE_REACH of its sides): both sides seen -> their middle; one
    side -> the offset that keeps SQUEEZE_SIDE + 2 cm from it (0 if already further); none -> None."""
    import numpy as np

    from roplay.runtime.navigation.watch import FOOTPRINT, MIN_POINTS

    if pts is None or not len(pts):
        return None
    f, b, s = FOOTPRINT
    p = np.asarray(pts, float)
    band = (p[:, 0] > -b) & (p[:, 0] < f + ahead) & (np.abs(p[:, 1]) < s + SIDE_REACH) & (np.abs(p[:, 1]) >= s * 0.5)
    left, right = p[band & (p[:, 1] > 0), 1], p[band & (p[:, 1] < 0), 1]
    k = 2  # (BARE_KTH: one or two stray returns don't move the middle)
    yl = float(np.partition(left, k)[k]) if len(left) >= MIN_POINTS // 2 else None
    yr = float(-np.partition(-right, k)[k]) if len(right) >= MIN_POINTS // 2 else None
    if yl is not None and yr is not None:
        return (yl + yr) / 2
    keep = s + BODY_SIDE + 0.02
    if yl is not None:
        return min(0.0, yl - keep)
    if yr is not None:
        return max(0.0, yr + keep)
    return None


class Squeeze:
    """The tight mode's policy (pure: real_nav does the vendor calls). Each tick `update(now, pts, remaining, speed)`
    with the base-frame obstacle points (LiDAR band + the floor watch's low ones) says which vendor mode the drive
    wants (`want_plain`), the forward cap, the hold gap and the watch's side margin to use, and a centring vy:

    - smart mode (normal): a narrowing in the vendor's envelope (VENDOR_SIDE a side) within SQUEEZE_LOOK ahead or
      beside the base, with OUR swept strip (SQUEEZE_SIDE a side) clear SQUEEZE_PASS on (or to the leg's end): a
      passage the vendor would hold us in -> `want_plain` (the driver stops, switches, crawls through);
    - plain mode: forward capped at SQUEEZE_V and by the taper to TIGHT_HOLD_GAP, the watch at SQUEEZE_SIDE with the
      tight stop band, vy toward the gap's middle; the vendor's envelope clear ahead and alongside for SQUEEZE_EXIT_S
      -> back to the smart mode.
    A wall / box straight ahead (our strip blocked short of SQUEEZE_PASS) is no passage: the smart mode's own hold
    (HOLD_GAP) stays, and the loop's held path (ask / go around) as before."""

    def __init__(self, on: Optional[bool] = None, ahead_gap: Optional[float] = None):
        self.on = tight_on() if on is None else on
        # the hold gap straight ahead while squeezing (None: TIGHT_HOLD_GAP). The replanning core passes HOLD_GAP: it
        # squeezes through side narrowings only and is held 0.45 m short ahead as before -- a slow creep toward a wall
        # read as progress to its ladder (twin around_box: 90 s to its time limit instead of "blocked" at 64 s)
        self.ahead_gap = ahead_gap
        self.plain = False  # the vendor's mode now: the driver sets it after a switch (`switched`)
        self.want_plain = False
        self.clear_since: Optional[float] = None
        self.count = 0  # squeezes begun
        self.why = ""
        self.lined: Optional[Tuple[float, float]] = None  # line_up's (turn, sidestep) at the last look
        # the robot's whole height in our strip (SQUEEZE_SIDE a side): the policy's points are the full body band
        # (BODY_BAND, LiDARs + the floor watch), so a table top / shelf edge over the strip -- which the vendor's
        # sphere check sees and our 0.05-0.6 m watch doesn't -- blocks a squeeze's entry (line_up) and holds it in one
        self.body_gap = math.inf
        self.stall_from: Optional[Tuple[float, float]] = None  # nav-goto2: where a stall-started squeeze began (xy)

    def switched(self, plain: bool) -> None:
        self.plain = plain
        if plain:
            self.count += 1
        self.clear_since = None

    def _prefer(self) -> int:
        return 0 if self.lined is None or not self.lined[0] else (1 if self.lined[0] > 0 else -1)

    def passage(self, pts, remaining: float, direction=(1.0, 0.0)) -> bool:
        """A way through for OUR envelope: `line_up` found one (kept in self.lined)."""
        self.lined = line_up(pts, remaining, self._prefer())
        return self.lined is not None

    def vendor_narrow(self, pts, direction=(1.0, 0.0), slack: float = 0.0, remaining: float = math.inf) -> bool:
        """The vendor's envelope (VENDOR_SIDE + `slack` a side) meets something within SQUEEZE_LOOK + 2 `slack` ahead
        -- and near enough that it would hold us before the leg's end (`remaining` + VENDOR_HOLD: a wall past a path's
        end is no narrowing) --, or beside the base now. (`slack` > 0 while squeezing: the way out is harder than the
        way in -- no flapping.)"""
        if alongside(pts, VENDOR_SIDE + slack) >= 3:
            return True
        look = min(SQUEEZE_LOOK + 2 * slack, max(0.0, remaining) + VENDOR_HOLD + 0.05)
        return _robust_min(_contact(pts, direction, VENDOR_SIDE + slack)) < look

    def update(self, now: float, pts, remaining: float = math.inf, direction=(1.0, 0.0), stalled: bool = False,
               xy: Optional[Tuple[float, float]] = None) -> "Squeeze":
        """One tick. `stalled`: the smart mode is holding a forward command (smooth.StallWatch): its envelope is wider
        than VENDOR_SIDE here -- with a way through for us, that starts a squeeze too. `xy`: where the base is (map or
        odometry frame): a stall-started squeeze stays plain until STALL_THROUGH_M from where it began."""
        if not self.on:
            self.want_plain = False
            return self
        # (nav-goto2: the body hold's strip is the elbows' own width -- BODY_SIDE less SENSE_ERR: a 0.80 m door's jambs
        # read 2 cm in with the Mid-360's noise and held every squeeze inside it, simbench doorway tight 4 of 5)
        self.body_gap = _robust_min(_contact(pts, direction, BODY_HOLD_SIDE))
        narrow = self.vendor_narrow(pts, direction, EXIT_SLACK if self.plain else 0.0, remaining)
        if not self.plain:
            self.want_plain = (narrow or stalled) and self.passage(pts, remaining, direction)
            self.why = "narrow ahead, a passage for us" if self.want_plain else ""
            # (the vendor held us here: remember where, the exit then waits until through -- our model of its envelope
            # may not see what it held us for)
            self.stall_from = tuple(xy) if self.want_plain and stalled and xy is not None else None
            return self
        if self.stall_from is not None and xy is not None:
            if math.dist(self.stall_from, xy) < STALL_THROUGH_M:
                narrow = True  # (not through yet: the passage the vendor held us at is still round the body)
            else:
                self.stall_from = None
        if narrow:
            self.clear_since = None
            self.want_plain = True
            self.lined = line_up(pts, remaining, self._prefer())
        else:
            self.clear_since = now if self.clear_since is None else self.clear_since
            self.want_plain = now - self.clear_since < SQUEEZE_EXIT_S
        self.why = "squeezing" if self.want_plain else "clear: back to the smart mode"
        return self

    # --- what the loop uses ------------------------------------------------------------------------------------
    def hold_gap(self) -> float:
        if not self.plain:
            return hold_gap()
        return TIGHT_HOLD_GAP if self.ahead_gap is None else self.ahead_gap

    def held(self, distance: Optional[float]) -> bool:
        """Held short: `distance` (the watch's bare gap) within the hold gap; squeezing, also anything of the body band
        in our strip (an overhang the vendor's check would have seen) within it."""
        if self.plain and self.body_gap <= TIGHT_HOLD_GAP:
            return True
        return distance is not None and distance <= self.hold_gap()

    def cap(self, distance: Optional[float]) -> float:
        """The forward cap: the taper to this mode's hold gap; while squeezing (or about to) SQUEEZE_V too, and the
        taper to the body band's nearest thing in our strip."""
        c = cap_at(distance, self.hold_gap())
        if self.plain or self.want_plain:
            c = min(c, SQUEEZE_V)
        if self.plain:
            c = min(c, cap_at(self.body_gap, TIGHT_HOLD_GAP))
        return c

    def align_wz(self) -> Optional[float]:
        """While squeezing: the turn on the spot that squares the base up to the passage (None: square enough; the
        loop then drives). The loop sends it with vx = vy = 0 (the corners' room was checked by line_up)."""
        if not self.plain or self.lined is None or abs(self.lined[0]) < ALIGN_TOL:
            return None
        return max(-ALIGN_WZ, min(ALIGN_WZ, ALIGN_K * self.lined[0]))

    def vy(self, pts) -> float:
        """Sideways speed toward the gap's middle (plain mode only; 0 in the smart mode, with nothing beside, or with
        no room to step that way: lateral_room past the stop band at that speed)."""
        if not self.plain:
            return 0.0
        off = centre_offset(pts)
        if off is None or abs(off) < CENTRE_DEAD:
            return 0.0
        v = max(-SQUEEZE_VY, min(SQUEEZE_VY, SQUEEZE_CENTRE_K * off))
        if lateral_room(pts, 1 if v > 0 else -1) < tight_stopping_distance(abs(v)) + 0.01:
            return 0.0
        return v


__all__ = ["HOLD_GAP", "SQUEEZE_SIDE", "SQUEEZE_V", "Squeeze", "StallWatch", "TIGHT_HOLD_GAP", "VENDOR_HOLD",
           "VENDOR_SIDE", "WzFilter", "cap", "cap_at", "centre_offset", "enabled", "gap_for", "held", "tight_on",
           "tight_stopping_distance"]


def _body_side() -> float:
    from roplay.runtime.navigation.watch import FOOTPRINT

    return max(0.0, CARRY_HALF_WIDTH - FOOTPRINT[2]) + SQUEEZE_SIDE


BODY_SIDE = _body_side()  # 0.044 m
BODY_HOLD_SIDE = max(0.0, BODY_SIDE - SENSE_ERR)  # 0.014 m: the hold's strip, noise allowed for (Squeeze.update)
