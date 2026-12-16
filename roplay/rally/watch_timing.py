"""How old the person watch's view may be, per source, and what that age costs -- derived from the real sensors'
timing (12-15, robot 1, the empty-scene recording replayed by roplay.rally.watch_replay) instead of one flat keep_s.

Measured (20261216_151856_watchrec_empty, 30 s, idle Thor; first arrival of each unique frame, `rig.now()` vs the
stamp mapped by StampClock):

    source       frames/s   stamp -> getter (p50 / p99 / max)   period (p50 / max)   newest frame's age (p99 / max)
    head_depth   30.0       10 / 22 / 27 ms                     33.3 / 33.9 ms       51 / 58 ms
    lidar_*      10.0       112 / 124 / 151 ms                  99.8 / 100.3 ms      217 / 226 ms

- The LiDAR stamp is the START of a 0.1 s scan (the stamp -> getter time never goes under 104 ms = one scan + 4 ms
  transport), so its oldest points are a whole scan older than its freshest ones (SPAN_S).
- The getters hand back the same frame again until a new one lands (the recorder saw 54 Hz head depth, 50 Hz per
  LiDAR: 1.8 and 5 reads per frame), and each repeat's mapped stamp differs by microseconds: the watch processed
  every LiDAR scan ~5 times (robot_rig.StampClock holds its offset now; SenseLoop dedupes within DUP_STAMP_S).

The rules (each a sum of measured terms; nothing here is a hand margin):

1. Liveness (`keep_s`): a source whose newest processed frame is older than
       keep_s = latency_max + period_max + proc_budget + poll
   is failing (no frame came when the sensor's own timing says one must have): it reads as a point at the shoulder
   (fail closed). This is a health bound, not the safety bound: rule 2 carries the safety.
2. Age costs distance (PersonWatch.points): every point is pulled toward the shoulder by
       v_h * (now - stamp)        v_h = PERSON_SPEED_M_S, ISO 13855's walking speed (= profile person_speed_m_s)
   so the 1.1 m stop compares the nearest place the person could have walked to since the sensor saw them, at any
   age. A stale LiDAR point is not accepted at face value (before: up to keep_s old, unaccounted).
3. The arm's motion bound (`misregistration_m`): the self-filter and the paddle boxes are placed with joints; when
   those joints are not the frame's own, the arm's points sit up to
       v_link * dt            v_link = lever_m_per_rad (2.14, profile) * the stage's joint cap
   off the model and read as a person (fail safe, but a false stop). SenseLoop records the joints with their times
   and gives the watch the joints at the frame's capture (dt = the record's spacing) and, for a LiDAR scan, the
   joints across its 0.1 s span (the self-filter is the union over them).

The rally's old rule (any source older than 0.2 s = stop) cannot be met by the LiDAR at all: its newest scan is
already 0.104 s old when the getter first returns it and the next one comes 0.100 s later, so the newest scan's age
cycles 0.10 -> 0.23 s before the watch does any work (p99 0.217 s measured). It is replaced by rules 1 + 2: the
LiDAR's keep_s is what its timing allows, and its points pay for their age in distance (~0.4 m at the LiDAR's keep_s);
the head depth (~0.06 s old) is the near source in front of the robot, where the arm works, and the LiDARs are the
backup beside and behind the robot with their own (larger) distance cost.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

PERSON_SPEED_M_S = 1.6  # ISO 13855 walking speed (= configs/robots/*.yaml speed_caps.person_speed_m_s; not measured)
LEVER_M_PER_RAD = 2.14  # worst arm link-point speed per joint rad/s (= speed_caps.lever_m_per_rad, twin FK)
DUP_STAMP_S = 1e-3  # repeats of a frame differ by microseconds; real frames are >= 33 ms apart
POLL_S = 0.01  # SenseLoop's idle sleep between passes (robot_rig.SENSE_IDLE_S)
# the watch's own time for a frame, the worst a frame can wait: one other source's frame ahead of it in the same
# pass plus its own. 12-15 Thor watch_ms_p90 39.9-43.1 ms per frame (tracker in the same process, every LiDAR scan
# processed ~5 times); 2 x 45 ms. pp6-compute moves the watch to its own process: re-measure (`watch_age` line)
PROC_BUDGET_S = 0.09


@dataclass(frozen=True)
class SourceTiming:
    period_max_s: float  # frame to frame, worst seen
    latency_max_s: float  # stamp -> the getter returns it, worst seen (LiDAR: includes its scan, SPAN_S)
    span_s: float  # the frame's own capture time after its stamp (LiDAR: the scan; head depth: ~0)


# 12-15 empty-scene recording (module doc table)
SOURCE_TIMING: Dict[str, SourceTiming] = {
    "head_depth": SourceTiming(period_max_s=0.0339, latency_max_s=0.0266, span_s=0.0),
    "lidar_front": SourceTiming(period_max_s=0.1003, latency_max_s=0.1478, span_s=0.100),
    "lidar_rear": SourceTiming(period_max_s=0.1003, latency_max_s=0.1510, span_s=0.100),
}


def keep_s(source: str, proc_budget_s: float = PROC_BUDGET_S) -> float:
    """Rule 1: older than this, the source is failing (module doc)."""
    t = SOURCE_TIMING[source]
    return t.latency_max_s + t.period_max_s + proc_budget_s + POLL_S


def keep_by_source(sources, proc_budget_s: float = PROC_BUDGET_S) -> Dict[str, float]:
    return {s: keep_s(s, proc_budget_s) for s in sources}


def age_cost_m(age_s: float, person_speed_m_s: float = PERSON_SPEED_M_S) -> float:
    """Rule 2: how far a person may have walked since a frame of this age was captured."""
    return person_speed_m_s * max(0.0, age_s)


def misregistration_m(source: str, cap_rad_s: float, joints_dt_s: float, windowed: bool = True) -> float:
    """Rule 3: how far the arm's points can sit off its model in this source's frames at the joint cap, with joints
    sampled joints_dt_s apart. windowed: the self-filter is the union over the frame's span (SenseLoop does this),
    so only the sampling gap is left; else the whole span counts too."""
    t = SOURCE_TIMING[source]
    dt = joints_dt_s + (0.0 if windowed else t.span_s)
    return LEVER_M_PER_RAD * cap_rad_s * dt
