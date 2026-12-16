"""The twin speaks the robot's numbers (pp6-twinreal, 12-16): the 12-15 robot-1 session's measured sensing, view and
placement terms as opt-in twin options (`rally_eval --real-eye ... --place-err ... --belief-err ...`, the
`scripts/rally_scorecard_real.sh` rows). Twin only; nothing here runs on the robot, and every default is off.

Each constant carries its source. Real data: `data/robot/pp_1215/` (git-untracked), the six `2026121*_sensors` runs
(`summary.json` lines, `stereo/index.jsonl` per-pair stamps) and the setup's receipt; the watch numbers come from the
pp6-watch replay (`roplay/rally/watch_replay.py`, report `pp6_watch_REPORT.md`).

The ball pipeline, camera stamp -> an observation the planner can use, is two measured terms in series:
  * transport: camera stamp -> the pair read on the Thor (`index.jsonl` `read - stamp`), p50 24 / p90 40 / p99 47 ms
    (all six runs agree within 3 ms);
  * the tracker per pair (`track_ms_p90`): 48.0-54.0 ms p90 over the six runs (decode + detect + triangulate; its
    median was not logged).
So the twin's flat 50 ms (`RallyConfig.pipeline_latency_s`) is under the real path: today's typical frame is
~24 + ~52 = 76 ms old when it reaches the planner (p90 transport: 92 ms). Pairs: the camera runs at 30 Hz (stamp period
p50 33.4 ms) but only 24.4-25.6 pairs/s reach the tracker (24.6 typical): ~18 % of frames dropped. Whole flights:
on 12-15 only ~5 of ~30 served balls were tracked live (`found_in_flight.flights` 1-5 per run); inside a tracked flight
0.91-0.94 of the frames held the ball, which the drop rate above already covers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

# --- measured 12-15 (robot 1, data/robot/pp_1215/*_sensors) --------------------------------------------------------
TRANSPORT_P50_S = 0.024  # stamp -> read, stereo/index.jsonl, six runs: p50 22.4-25.2 ms
TRANSPORT_P90_S = 0.040  # p90 39.8-40.6 ms
TRACK_P90_S = 0.052  # summary.json track_ms_p90: 48.0 / 50.8 / 52.0 / 52.1 / 53.9 / 54.0 ms
EYE_LATENCY_TODAY_S = TRANSPORT_P50_S + TRACK_P90_S  # 0.076 s: a typical pair's age at the planner today
EYE_LATENCY_P90_S = TRANSPORT_P90_S + TRACK_P90_S  # 0.092 s: the slow tail
EYE_LATENCY_TWIN_S = 0.05  # the twin's assumption until today (RallyConfig.pipeline_latency_s)
CAMERA_HZ = 30.0  # stamp period p50 33.4 ms in every run
PAIRS_PER_S = 24.6  # summary.json pairs_per_s: 24.4 / 24.7 / 24.5 / 24.6 / 25.6 / 24.6
FRAME_DROP_TODAY = round(1.0 - PAIRS_PER_S / 29.94, 3)  # 0.178: pairs that never reach the tracker
FLIGHT_MISS_TODAY = round(1.0 - 5.0 / 30.0, 3)  # 0.833: ~5 of ~30 serves tracked live (12-15 session notes)
# after the fixes (pp6-sensing report 12-16, Mac replay of the 12-15 serve run 154420 with the new tracker; pp6-compute's
# tracker process): the eye the first robot run should have, if those branches are merged and S3 passes
TRACK_P90_FIXED_S = 0.030  # Thor estimate: ~25-35 ms p90 (12-15's Thor/Mac ratio 1.3-1.5x on 23.6 / 38.0 ms Mac p50 /
#                            p90, its own process): ASSUMED until S3 reads the Thor
EYE_LATENCY_FIXED_S = TRANSPORT_P50_S + TRACK_P90_FIXED_S  # 0.054 s (sensing: ~45-55 ms p50, ~75 ms p90)
FRAME_MISS_FIXED = 0.16  # 1 - found_in_flight 0.836-0.838 (crossing flights): frames inside a flight without the ball;
#                          the grab rate back at ~30 pairs/s with the tracker in its own process (pp6-compute, ASSUMED)
FLIGHT_MISS_FIXED = round(1.0 - 21.0 / 26.0, 3)  # 0.192: 21 of 26 reference serve tracks followed (pp6-sensing)
EYE_NOISE_REAL_1216 = (0.001, 0.007)  # sigma0 (m) + k r^2 per axis: the real tracker's scatter on 12-16 serves,
#   median 3-D residual 11-14 mm at < 1.5 m, 44-48 mm at 1.5-2.5 m with an ASSUMED lens (pp6-sensing EYES["real_1216"],
#   ~2.5-3x the twin's "colour" (0.004, 0.003))
EYE_NOISES = {"real_1216": EYE_NOISE_REAL_1216}
# the view: the head at the setup's pick (the twin's fixed head, roplay.rally.head_view), the vendor lens figure
HEAD_YAW_SETUP = -0.21  # rad: the setup's head pick (docs/ping_pong_mvp_plan.md P2 B: "lands on -0.21")
LENS_FX_VENDOR = 1014.0  # px at 1920x1536: the vendor's ISX031 figure (docs/research/vendor_assets_thor_1212.md s7);
#                          the twin's sim_rig assumed 1100 (narrower)
# placement and the table the robot believes in
PLACE_ERR_M, PLACE_ERR_DEG = 0.028, 2.2  # the setup's receipt 12-15: reached 2.8 cm / 2.2 deg off its spot
BELIEF_ERR_M, BELIEF_ERR_DEG = 0.012, 1.0  # one-look table fit vs another (summary table_repeat worst: 1.0 / 2.4 /
#   0.6 / 1.8 / 1.1 / 1.2 cm, 0.56-1.82 deg; table_drift 0.3-2.6 cm): the median worst-pair, as the belief's error
# the person watch: stops with nobody near after the empty-scene mask (pp6-watch replay, 25 s empty run)
WATCH_FALSE_STOP_FRAC = 0.0  # 1.0 before the mask; the twin opponent stands >= 2.7 m away (beyond the 1.1 m rule even
#   after the age pull: LiDAR 0.12-0.36 s x 1.6 m/s -> an effective ~1.6 m), so no stop is modelled

PRESETS: Dict[str, Dict[str, float]] = {
    # name: latency (s), frame drop, flight miss
    "twin": {"latency": EYE_LATENCY_TWIN_S, "drop": 0.0, "miss": 0.0},
    "today": {"latency": EYE_LATENCY_TODAY_S, "drop": FRAME_DROP_TODAY, "miss": 0.0},
    "today_p90": {"latency": EYE_LATENCY_P90_S, "drop": FRAME_DROP_TODAY, "miss": 0.0},
    "today_live": {"latency": EYE_LATENCY_TODAY_S, "drop": FRAME_DROP_TODAY, "miss": FLIGHT_MISS_TODAY},
    "fixed": {"latency": EYE_LATENCY_FIXED_S, "drop": FRAME_MISS_FIXED, "miss": FLIGHT_MISS_FIXED},
}


@dataclass
class RealEyeStats:
    obs: int = 0
    dropped: int = 0
    flights: int = 0
    flights_missed: int = 0
    lost: Dict[int, bool] = field(default_factory=dict)

    def summary(self) -> dict:
        return {"obs": self.obs, "dropped": self.dropped, "drop_frac": round(self.dropped / max(1, self.obs), 4),
                "flights": self.flights, "flights_missed": self.flights_missed}


class RealEye:
    """The robot's ball pipeline on top of the twin's eye (SimBallTracker or head_view.FovTracker): every observation
    arrives `latency` s after its frame, a frame is dropped with probability `drop`, and a whole flight (one person
    hit: one `tw.truths` entry) goes unseen with probability `miss`. It wraps the eye's `capture` in place (the rally
    and the twin keep their tracker object), so it composes with the field of view. Its random stream is its own: the
    twin's ball, noise and person draws are unchanged for the same seed."""

    def __init__(self, tw, latency: Optional[float] = None, drop: float = 0.0, miss: float = 0.0, seed: int = 0,
                 noise: Optional[Tuple[float, float]] = None):
        self.tw, self.tr = tw, tw.tracker
        if noise is not None:  # the eye's scatter, sigma0 + k r^2 per axis (SimBallTracker's model)
            self.tr.sigma0, self.tr.k = (float(v) for v in noise)
        self.drop, self.miss = float(drop), float(miss)
        self.rng = np.random.default_rng(seed + 77_000)
        self.stats = RealEyeStats()
        if latency is not None:
            self.tr.latency = float(latency)
        self._inner = self.tr.capture

    def install(self) -> "RealEye":
        object.__setattr__(self.tr, "capture", self.capture)  # FovTracker forwards only its FORWARD names
        self.tw.real_eye = self
        return self

    def _lost(self, k: int) -> bool:
        s = self.stats
        if k not in s.lost:
            s.lost[k] = bool(self.miss > 0 and self.rng.random() < self.miss)
            s.flights += 1
            s.flights_missed += int(s.lost[k])
        return s.lost[k]

    def capture(self, now: float) -> None:
        n0 = len(self.tr.pending)
        self._inner(now)
        pend = self.tr.pending
        if len(pend) <= n0:
            return
        k = len(self.tw.truths) - 1
        lost = k >= 0 and self._lost(k)
        keep = []
        for o in pend[n0:]:
            self.stats.obs += 1
            if lost or (self.drop > 0 and self.rng.random() < self.drop):
                self.stats.dropped += 1
                continue
            keep.append(o)
        pend[n0:] = keep


def place_offsets(seed: int, err_m: float, err_deg: float, salt: int) -> Tuple[float, float, float]:
    """A placement (or belief) error of the measured size in a random direction, fixed per seed: (d standoff m,
    d y m, d yaw rad). The magnitude is the measurement; only its direction and the yaw's sign are drawn."""
    rng = np.random.default_rng(seed * 1009 + salt)
    a = float(rng.uniform(0, 2 * math.pi))
    s = 1.0 if rng.random() < 0.5 else -1.0
    return err_m * math.cos(a), err_m * math.sin(a), s * math.radians(err_deg)


def real_lens_rig():
    """The head stereo with the vendor's lens figure (fx = fy = 1014 px, centred) at the factory mounts."""
    from roplay.rally.stereo_sim import SIM_K, sim_rig

    k = dict(SIM_K)
    k["intrinsic"] = [LENS_FX_VENDOR, LENS_FX_VENDOR] + list(SIM_K["intrinsic"][2:])
    return sim_rig(k)
