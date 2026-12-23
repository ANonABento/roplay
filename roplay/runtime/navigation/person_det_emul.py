"""The person detector + re-id as the sim bench sees it: a pure function of the truth (where the walkers are, what of
them the head camera shows) -> what follow's tracker would get with ROPLAY_FOLLOW_DETECTOR=1. MuJoCo renders don't
run through an RGB detector reliably, so the bench calls this instead (interface for sim2-realism's walkers; nothing
here reads the twin).

    from roplay.runtime.navigation.person_det_emul import SimPerson, emulate
    rng = np.random.default_rng(seed)
    dets = emulate([SimPerson(pid=0, xy=(2.0, 0.3), range_m=2.1, visible=1.0),
                    SimPerson(pid=1, xy=(3.0, -0.4), range_m=3.0, visible=0.4, cut_top=True)],
                   rng, clutter=[(1.5, 1.0)])
    people = [d.xy for d in dets]; embs = [d.emb for d in dets]   # -> PersonTracker.update(..., people, lidar, embs)

`visible`: the fraction of the person's body inside the image and not occluded (0: out of view / hidden: never
detected). `cut_top`: the view's top cuts them (the head pitched down: legs and hips only). `clutter`: map xy of
person-like things in view (coat racks, shelf posts, tall boxes): each may raise a false detection. The rates are
EmuRates; MEASURED is the 12-22 eval (docs/research/nav_sim2_sim2-person.md), each number marked measured / guess.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class SimPerson:
    pid: int
    xy: Tuple[float, float]  # map frame, the person's floor middle (truth)
    range_m: float  # from the head camera
    visible: float = 1.0
    cut_top: bool = False


@dataclass
class EmuDet:
    xy: Tuple[float, float]
    pid: int  # the truth's pid, -1 for a false detection (the bench's grader; the tracker must not read it)
    emb: Optional[np.ndarray]
    score: float = 1.0


@dataclass
class EmuRates:
    # recall of a person whole in view, by range from the camera (upper edges, m)
    range_edges: Tuple[float, ...] = (0.8, 4.5, 7.0)
    recall_whole: Tuple[float, ...] = (0.95, 0.99, 0.92)  # GUESS (n=23 near) / MEASURED 0.99 (boxes >= 115 px) /
    #                                                        MEASURED 0.92 (boxes < 115 px), RF-DETR-S @0.5, set B
    recall_part: float = 0.94  # MEASURED: set A, seated people cut off by the view's top / a desk, 2.2-3.6 m (n=54)
    min_visible: float = 0.15  # GUESS: less of a body than this is never found
    fp_per_clutter: float = 0.016  # MEASURED as a per-frame rate on set A (62 frames of shelves, conveyor, chairs:
    #                                1 placed false person); applied per clutter item per frame (conservative)
    fp_anywhere: float = 0.0  # MEASURED 0 placed per frame on set B (2693 frames; image-level 0.0 / 0.021 on C)
    pos_sd0, pos_sd_per_m = 0.05, 0.02  # m: floor point noise = sd0 + per_m * range. GUESS (depth-lifted box; the
    #                                     depth rule's own spread on a still person is 2-4 cm, follow.py)
    burst_miss: float = 0.5  # GUESS: P(miss | missed last frame) -- misses come in runs (motion blur, a turn)
    # re-id (OSNet x0.25, MSMT17 weights): MEASURED cosine sims, same person minutes apart / different people
    same_mean: float = 0.78
    same_sd: float = 0.10
    diff_mean: float = 0.47
    diff_sd: float = 0.11
    emb_dim: int = 32  # with base_cos and NOISE_K: the emulated sims match the measured ones (tests/test_person_det)
    base_cos: float = 0.60  # two people's appearance bases' shared part


MEASURED = EmuRates()


def recall(p: SimPerson, rates: EmuRates = MEASURED) -> float:
    """P(a detection of `p` this frame), before the burst correlation."""
    if p.visible < rates.min_visible:
        return 0.0
    if p.cut_top or p.visible < 0.6:
        return rates.recall_part
    for edge, r in zip(rates.range_edges, rates.recall_whole):
        if p.range_m <= edge:
            return r
    return 0.0  # past the last edge: out of the detector's useful range (and the depth's: no floor point)


@dataclass
class EmuState:
    """Per-bench-run memory: the last frame's misses (bursts) and each person's appearance base vector."""
    missed: set = field(default_factory=set)
    bases: dict = field(default_factory=dict)


def person_embedding(pid: int, rng: np.random.Generator, rates: EmuRates = MEASURED,
                     state: Optional[EmuState] = None) -> np.ndarray:
    """A unit appearance vector for one sighting of person `pid`: two sightings of the same person have cosine ~
    same_mean, of two people ~ diff_mean (person_reid's numbers). Built as base_pid (shared part sqrt(c) of a common
    vector: people look alike to a re-id net) + per-sighting noise."""
    st = state if state is not None else _STATE
    d = rates.emb_dim
    if "common" not in st.bases:
        st.bases["common"] = _unit(np.random.default_rng(12345).normal(size=d))
    if pid not in st.bases:
        c = rates.base_cos
        own = np.random.default_rng(1000 + pid if pid >= 0 else [7, -pid]).normal(size=d)  # (clutter: pid < 0)
        own = _unit(own - (own @ st.bases["common"]) * st.bases["common"])  # (orthogonal to the shared part: some
        #   pairs of people still look more alike than others, as own . own' varies ~ 1 / sqrt(d))
        st.bases[pid] = _unit(math.sqrt(c) * st.bases["common"] + math.sqrt(1 - c) * own)
    a = float(np.clip(rng.normal(rates.same_mean, rates.same_sd * NOISE_K), 0.05, 0.99))
    return _unit(math.sqrt(a) * st.bases[pid] + math.sqrt(1 - a) * _unit(rng.normal(size=d)))


_STATE = EmuState()
NOISE_K = 1.2  # per-sighting spread of the shared part, x same_sd (fitted: emulated same 0.78 / sd 0.10 / p5 0.60,
#                different 0.47 / sd 0.12 / p99 0.70 -- vs measured 0.78 / 0.10 / 0.56 and 0.47 / 0.11 / 0.66)


def emulate(people: Sequence[SimPerson], rng: np.random.Generator, clutter: Sequence[Tuple[float, float]] = (),
            rates: EmuRates = MEASURED, state: Optional[EmuState] = None, with_emb: bool = True) -> List[EmuDet]:
    """One head frame's detections (module doc). Pure given `rng` and `state` (pass an EmuState per bench run)."""
    st = state if state is not None else _STATE
    out = []
    missed = set()
    for p in people:
        r = recall(p, rates)
        if p.pid in st.missed and r > 0:
            r = min(r, 1.0 - rates.burst_miss)
        if rng.random() >= r:
            missed.add(p.pid)
            continue
        sd = rates.pos_sd0 + rates.pos_sd_per_m * p.range_m
        xy = (p.xy[0] + rng.normal(0, sd), p.xy[1] + rng.normal(0, sd))
        out.append(EmuDet(xy, p.pid, person_embedding(p.pid, rng, rates, st) if with_emb else None))
    for k, c in enumerate(clutter):
        if rng.random() < rates.fp_per_clutter:
            emb = person_embedding(-1000 - k, rng, rates, st) if with_emb else None
            out.append(EmuDet((c[0] + rng.normal(0, 0.05), c[1] + rng.normal(0, 0.05)), -1, emb, 0.55))
    st.missed = missed
    return out


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-12)
