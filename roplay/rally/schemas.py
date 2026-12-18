"""Rally data contracts (spec v3 section 4, v4 deltas in docs/research/ping_pong.md).

v4: rung 0 ("hold the line") -- the robot calls a zone, sets the paddle there before the hit and
holds; the arm never chases the ball. Spin / shot-type intent are later rungs and not here."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal, Optional, Protocol

import numpy as np


class RallyPhase(str, Enum):
    INTERMISSION = "intermission"  # talking; the arm is wherever the last point left it
    SETTING = "setting"  # gliding the paddle to the called zone (<= the speed cap)
    READY = "ready"  # paddle held in the zone, waiting for the person's hit
    POINT = "point"  # ball in play; the arm holds still
    POST = "post"  # point over, short hold
    ABORTING = "aborting"  # stop word / safety: the arm holds where it is


AbortReason = Literal[
    "none",
    "person_in_reach",
    "person_near",  # inside the two-cap CLEAR radius (roplay.robot.speed_cap): the cap fell to NEAR
    "too_close_to_table",
    "too_close_to_net",
    "out_of_reach",
    "smash_too_fast",
    "low_tracking_confidence",
    "table_drift_detected",
    "voice_stop_word",
    "robot_refused",
]

RallyOutcome = Literal[
    "blocked",  # the ball hit the paddle: the robot held the line
    "passed",  # the ball got past the paddle on the robot's side
    "human_missed",  # net, long, wide: never bounced on the robot's half
    "aborted",
    "timeout",  # no hit came
    "returned",  # rally: the robot's return landed on the person's half (or the rally hit its cap)
    "return_out",  # rally: the robot hit it but it went into the net / long / wide
    "robot_missed",  # rally: the ball got past the robot's swing (or no swing could reach it)
]


@dataclass(frozen=True)
class BallObservation:
    stamp_s: float  # capture time (robot clock)
    pos_table_m: np.ndarray  # (3,)
    cov_m2: np.ndarray  # (3, 3)
    confidence: float  # [0, 1]
    source: Literal["stereo", "ray_prior", "sim"]


@dataclass(frozen=True)
class PersonPoint:
    """A tracked body point (wrist, hand, head) in the table frame -- for the person-in-reach rule."""
    stamp_s: float
    pos_table_m: np.ndarray
    name: str = "hand"
    # the clump it is the nearest point of, as a sphere holding all of it (the person watch: its bounding box's centre
    # and half diagonal); None / inf = unknown (never explained by a tracked ball: roplay.rally.head_depth.ball_explains)
    centre_table_m: Optional[np.ndarray] = None
    radius_m: float = float("inf")


@dataclass(frozen=True)
class RallyReceipt:
    outcome: RallyOutcome
    abort_reason: AbortReason
    zone: str
    peak_ball_speed_ms: float
    min_table_clearance_m: float  # lowest paddle box corner over the table during the call
    min_net_clearance_m: float
    contact_offset_m: Optional[float] = None  # blocked: ball-to-blade-centre distance at contact
    rally_hits: int = 0  # returns the robot made in this rally
    score_robot: int = 0
    score_human: int = 0
    notes: str = ""


class BallTracker(Protocol):
    def poll(self, now: float) -> list:
        """BallObservations that became available since the last poll (stamped at capture)."""
        ...


class PersonWatch(Protocol):
    def points(self, now: float) -> list:
        """Recent PersonPoints."""
        ...
