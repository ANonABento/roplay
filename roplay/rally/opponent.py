"""The twin's opponent with a body (12-18, pp-anticipate): each stroke has an intent -- direction (the robot's left /
middle / right), depth (short / long) and speed (push / drive / smash) -- and the body shows it before the hit, the way
a person's does, sometimes falsely (a disguised stroke: the body says one side, the bat sends it the other).

What the body shows (cues, one number each, ~unit separation between classes when fully legible):

  lateral   the hitting hand's side of the body + its lateral swing toward contact (the real study's hand_y_rel /
            hand_vy, scripts/pp_intent_pose.py): +1 the robot's left, -1 its right, 0 middle
  depth     the bat's height / upward brush at contact (a low, lifting bat: short; a flat, through-the-ball bat: long)
  speed     the backswing's size (a smash's big take-back is the earliest and loudest cue)

Each cue grows from nothing to its full size as the stroke unfolds (legibility ramp: zero before T_START before the
hit, full at T_FULL), plus noise. Timing (ASSUMED, from racket-sport temporal-occlusion studies: the stroke TYPE and
its power show in the take-back, ~0.3-0.5 s before contact; its DIRECTION mostly in the last ~0.1-0.2 s, from the bat
and forearm; experts read above chance from ~0.15 s before contact) -- the real 12-16 recordings are too few to fit
these (docs/research/pp_anticipate_1218.md, intent from pose), so they are parameters a later session's pose data
replaces (`OpponentModel.from_json`).

Deception (`p_disguise`): the body shows another direction until DISGUISE_SWITCH s before the hit, then the true
one -- too late for the robot to use. That is the person "out-juking" the robot: the benchmark counts the shot as
legible only from the switch (shot_class: such a ball may be outplayed, not a robot failure).

    opp = OpponentModel(rng)
    st = opp.stroke()                  # the next stroke's intent (+ disguise)
    target = opp.target(st)            # where SimHuman aims it (table frame)
    c = opp.cues(st, tau=0.12)         # what the body shows 0.12 s before the hit (noisy)
    reader = IntentReader(opp.params); post = reader.read(c, tau=0.12)
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np

DIRS = (-1, 0, 1)  # the robot's right, middle, left (+y = the robot's left)


@dataclass
class CueParams:
    """Legibility ramps (s before the hit: none before t_start, full from t_full) and noise (cue units) per cue."""
    dir_start: float = 0.30
    dir_full: float = 0.05
    dir_sigma: float = 0.45
    depth_start: float = 0.30
    depth_full: float = 0.08
    depth_sigma: float = 0.55
    speed_start: float = 0.50
    speed_full: float = 0.15
    speed_sigma: float = 0.40
    p_disguise: float = 0.15  # share of strokes whose body shows a false direction
    disguise_switch: float = 0.06  # s before the hit a disguised stroke's true direction shows
    # the stroke mix
    p_dir: tuple = (0.35, 0.30, 0.35)  # right, middle, left
    p_long: float = 0.5
    p_speed: tuple = (0.45, 0.40, 0.15)  # push, drive, smash
    y_wide: float = 0.45  # m: a sided stroke's target y off the robot's middle (+- y_sigma): wide enough that a good
    #                     placement can beat the robot
    y_sigma: float = 0.10
    x_long: float = 0.02  # m past routine.READY_X (5 cm behind the robot's end line) where a long stroke's path is aimed
    x_short: float = 0.22  # ... a short one's (over the table); the scorecard's feed spans READY_X + 0 .. 0.25

    def earlier(self, extra: float) -> "CueParams":
        """The same body, every cue legible `extra` s earlier (a player who telegraphs; or a reader that uses the
        stance / setup, not only the stroke) -- the disguise switch stays at the bat."""
        d = dict(self.__dict__)
        for k in ("dir", "depth", "speed"):
            d[f"{k}_start"] += extra
            d[f"{k}_full"] += extra
        return CueParams(**d)

    @staticmethod
    def ramp(tau: float, start: float, full: float) -> float:
        if tau >= start:
            return 0.0
        if tau <= full:
            return 1.0
        return (start - tau) / (start - full)


SPEEDS = ("push", "drive", "smash")
# SimHuman's shot types for each speed class (roplay.rally.sim_launcher.SHOT_TYPES)
SHOT_KIND = {"push": "backspin_push", "drive": "topspin_drive", "smash": "fast_drive"}


@dataclass
class Stroke:
    dir: int  # -1 right, 0 middle, +1 left (the robot's)
    long: bool
    speed: str  # push / drive / smash
    shown_dir: int  # what the body shows (= dir unless disguised)
    disguised: bool
    y: float  # target y offset from the robot's middle (m)

    def legible_s(self, p: CueParams, need: float = 0.6) -> float:
        """How long before the hit an ideal reader could tell the true direction (the cue at `need` of its full
        size): the benchmark's 'when the shot became predictable' (shot_class.ShotClassifier.classify)."""
        t_dir = p.dir_start - need * (p.dir_start - p.dir_full)
        if self.disguised:
            return min(t_dir, p.disguise_switch)
        return t_dir

    def row(self) -> dict:
        return asdict(self)


@dataclass
class OpponentModel:
    rng: np.random.Generator
    params: CueParams = field(default_factory=CueParams)
    cue_rng: Optional[np.random.Generator] = None  # the body's noise (its own stream: reading the body or not leaves
    #                                                the stroke sequence unchanged; None = rng)

    @classmethod
    def from_json(cls, rng, path) -> "OpponentModel":
        d = json.loads(Path(path).read_text())
        return cls(rng, CueParams(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()
                                     if k in CueParams.__dataclass_fields__}))

    def stroke(self) -> Stroke:
        p, r = self.params, self.rng
        d = int(DIRS[r.choice(3, p=np.array(p.p_dir) / sum(p.p_dir))])
        lg = bool(r.uniform() < p.p_long)
        sp = SPEEDS[int(r.choice(3, p=np.array(p.p_speed) / sum(p.p_speed)))]
        dis = bool(r.uniform() < p.p_disguise)
        shown = d
        if dis:  # the body says another side (a middle ball disguised as a sided one, a sided one as the other side)
            shown = int(r.choice([k for k in DIRS if k != d]))
        y = d * p.y_wide + float(r.normal(0.0, p.y_sigma))
        return Stroke(d, lg, sp, shown, dis, y)

    def target(self, st: Stroke, mid_y: float, ready_x: float, z: float = 0.30) -> np.ndarray:
        """Where SimHuman aims the ball (its path after the bounce passes here; table frame)."""
        p = self.params
        x = ready_x + (p.x_long if st.long else p.x_short)
        return np.array([x, mid_y + st.y, z])

    def cues(self, st: Stroke, tau: float) -> np.ndarray:
        """[lateral, depth, speed] the body shows tau s before the hit (noisy)."""
        p, r = self.params, (self.cue_rng if self.cue_rng is not None else self.rng)
        shown = st.shown_dir if (st.disguised and tau > p.disguise_switch) else st.dir
        lat = shown * p.ramp(tau, p.dir_start, p.dir_full) + r.normal(0, p.dir_sigma)
        dep = (1.0 if st.long else -1.0) * p.ramp(tau, p.depth_start, p.depth_full) + r.normal(0, p.depth_sigma)
        spd = {"push": -1.0, "drive": 0.0, "smash": 1.5}[st.speed] * p.ramp(tau, p.speed_start, p.speed_full) \
            + r.normal(0, p.speed_sigma)
        return np.array([lat, dep, spd])


@dataclass
class Belief:
    p_dir: np.ndarray  # P(right, middle, left)
    p_long: float
    p_smash: float
    tau: float

    @property
    def y_mean(self) -> float:
        return float(self.p_dir @ np.array(DIRS, float))

    @property
    def confidence(self) -> float:
        return float(self.p_dir.max())

    @property
    def side(self) -> int:
        return int(DIRS[int(np.argmax(self.p_dir))])


class IntentReader:
    """The robot's read of the person: Bayes over the cue model, accumulated over the cue frames of one stroke (each
    frame's noise independent). The robot does not know which strokes are disguised: it reads the body at face value
    with the disguise rate as the prior's doubt. On the robot the cues come from pose features
    (scripts/pp_intent_pose.py); here from OpponentModel.cues."""

    def __init__(self, params: CueParams):
        self.p = params
        self.reset()

    def reset(self) -> None:
        self.ll_dir = np.log(np.array(self.p.p_dir, float) / sum(self.p.p_dir))
        self.ll_long = np.log(np.array([1 - self.p.p_long, self.p.p_long]))
        ps = np.array(self.p.p_speed, float) / sum(self.p.p_speed)
        self.ll_speed = np.log(ps)
        self.tau = math.inf

    def update(self, c: np.ndarray, tau: float) -> Belief:
        p = self.p
        g = p.ramp(tau, p.dir_start, p.dir_full)
        if g > 0:
            # a disguised body: the shown side is any other one -- mix the likelihoods (the reader can't tell)
            lik_true = np.array([math.exp(-0.5 * ((c[0] - k * g) / p.dir_sigma) ** 2) for k in DIRS])
            lik_other = np.array([np.mean([math.exp(-0.5 * ((c[0] - j * g) / p.dir_sigma) ** 2) for j in DIRS if j != k])
                                  for k in DIRS])
            pdis = p.p_disguise if tau > p.disguise_switch else 0.0
            self.ll_dir += np.log((1 - pdis) * lik_true + pdis * lik_other + 1e-12)
        g = p.ramp(tau, p.depth_start, p.depth_full)
        if g > 0:
            self.ll_long += np.array([-0.5 * ((c[1] + g) / p.depth_sigma) ** 2, -0.5 * ((c[1] - g) / p.depth_sigma) ** 2])
        g = p.ramp(tau, p.speed_start, p.speed_full)
        if g > 0:
            self.ll_speed += np.array([-0.5 * ((c[2] - m * g) / p.speed_sigma) ** 2 for m in (-1.0, 0.0, 1.5)])
        self.tau = tau
        return self.belief()

    def belief(self) -> Belief:
        def soft(x):
            e = np.exp(x - x.max())
            return e / e.sum()

        return Belief(soft(self.ll_dir), float(soft(self.ll_long)[1]), float(soft(self.ll_speed)[2]), self.tau)


def stroke_cue_stream(opp: OpponentModel, st: Stroke, hz: float = 30.0, t_from: float = 0.6, t_to: float = 0.0,
                      latency: float = 0.05):
    """[(tau, available_at_tau, cues)]: the body read at `hz` from t_from to t_to s before the hit; a frame is usable
    `latency` s after it was taken (pose inference + transport; RTMW on the Thor's GPU is ~20-40 ms, ASSUMED)."""
    out = []
    n = int(round((t_from - t_to) * hz)) + 1
    for k in range(n):
        tau = t_from - k / hz
        out.append((tau, tau - latency, opp.cues(st, tau)))
    return out


class TwinOpponent:
    """The opponent with a body in the physics twin (rally_eval --opponent pose): each of the twin person's strokes
    gets an intent (OpponentModel.stroke) -- its target and shot type follow it -- and, if an Anticipator is attached,
    the body's cue frames reach it at CUE_HZ, CUE_LATENCY s late, from CUE_FROM s before the hit until the hit.
    Each ball's Shot carries `intent` (the stroke + legible_s) for the scorecard's classes (roplay.rally.shot_class).
    Twin only."""

    CUE_FROM, CUE_HZ, CUE_LATENCY = 0.6, 30.0, 0.05

    def __init__(self, tw, rng=None, params: Optional[CueParams] = None, anticipator=None):
        from roplay.rally.routine import READY_X

        self.tw = tw
        rng = rng if rng is not None else np.random.default_rng()
        self.opp = OpponentModel(rng, params or CueParams(), cue_rng=np.random.default_rng(rng.integers(1 << 31)))
        self.ant = anticipator
        self.stroke: Optional[Stroke] = None
        self.t_hit: Optional[float] = None
        self.next_tau: Optional[float] = None
        self.t_planned = 0.0
        self.strokes = []
        tw.intent_lead = self.CUE_FROM
        mid = float(tw.rally.zones["middle"][1])

        def plan_target(hint_from: float) -> None:
            st = self.opp.stroke()
            self.stroke, self.t_hit = st, hint_from + tw.intent_lead
            self.t_planned = tw.robot.now()
            self.next_tau = self.CUE_FROM
            self.strokes.append(st)
            tw._next_target = self.opp.target(st, mid, READY_X)
            tw._hint = None
            if self.ant is not None:
                self.ant.new_stroke()

        tw._plan_target = plan_target
        shot_at = tw.human.shot_at

        def shot_with_intent(target, start=None):
            st = self.stroke
            keep = tw.human.mix
            if st is not None:
                tw.human.mix = {SHOT_KIND[st.speed]: 1.0}
            try:
                s = shot_at(target) if start is None else shot_at(target, start=start)
            finally:
                tw.human.mix = keep
            if st is not None:
                s.intent = {**st.row(), "legible_s": round(st.legible_s(self.opp.params), 3)}
            return s

        tw.human.shot_at = shot_with_intent

    def tick(self, now: float) -> None:
        """Deliver the body frames taken up to now - CUE_LATENCY (frames from before the stroke was planned -- a
        re-hit planned 0.35 s ahead -- were never seen: skipped)."""
        if self.ant is None or self.stroke is None or self.next_tau is None:
            return
        while self.next_tau is not None and self.t_hit - self.next_tau + self.CUE_LATENCY <= now:
            tau = self.next_tau
            if self.t_hit - tau >= self.t_planned - 1e-9:
                self.ant.observe(self.opp.cues(self.stroke, tau), tau, t_frame=self.t_hit - tau)
            self.next_tau = tau - 1.0 / self.CUE_HZ
            if self.next_tau < -1e-9:
                self.next_tau = None


def summarize_strokes(strokes) -> Dict[str, float]:
    n = max(1, len(strokes))
    return {"n": len(strokes), "disguised": round(sum(s.disguised for s in strokes) / n, 3),
            "long": round(sum(s.long for s in strokes) / n, 3),
            **{f"speed_{k}": round(sum(s.speed == k for s in strokes) / n, 3) for k in SPEEDS},
            **{f"dir_{k}": round(sum(s.dir == k for s in strokes) / n, 3) for k in DIRS}}
