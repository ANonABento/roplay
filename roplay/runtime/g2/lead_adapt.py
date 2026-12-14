"""The command lookahead's lead, from settings and adapted online (docs/research/dynamic_speed.md section 6).

The real arm trails its command by a near-constant time (arm_lookahead.py; 12-08: ~78 ms up to ~1.2 rad/s, ~100 ms
at 1.4-1.8 rad/s). The lead the lookahead sends a stream ahead by:

    lead(joint, v) = base(joint) x speed_factor(v)

- base(joint): the profile's `lookahead.lead_per_joint_s` (else `lead_s`) to start with; then the online estimate;
- speed_factor(v): the profile's `lookahead.lead_by_speed` table ([[v rad/s, lead s], ...], linear between rows),
  over its value at v = 0 (so it only shapes the lead with the stream's peak speed);
- clamped to the profile's `lookahead.bounds_s` (and never above arm_lookahead.TAU_MAX, code).

Online estimate (`LeadEstimator.observe`, RealG2 feeds it in each tick's slack): at a CLEAN sample of a streamed move
-- the joint commanded faster than `adapt_min_speed_rad_s`, at a steady speed (the step changed by < STEADY_FRAC of
itself), the gate open, no hold / pause / resume ease-in, the Servo didn't clip that tick, the contact watch didn't
flag it -- the arm's lag behind its command over the commanded speed is that tick's delay: tau = (cmd - meas) / v.
Over the speed factor it is a base sample; an EMA at `adapt_rate` moves the joint's base toward it (clamped to the
bounds). Every change of more than LOG_STEP_S is logged; `save()` writes the bases to $ROPLAY_DATA/lookahead_lead.json
per robot (embodiment id), and the next session starts from there.

`ROPLAY_LEAD_FREEZE=1` (or profile `lookahead.adapt: false`): the profile's values, nothing learned, nothing read or
written (the A/B switch).

Adaptation never changes a limit: the lead only shifts a planned stream in time, and arm_lookahead.advance checks
every led tick against the cap, the accel limit and the link limit -- a stream that fails goes out un-led.
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

FREEZE_ENV = "ROPLAY_LEAD_FREEZE"
FILE = "lookahead_lead.json"
STEADY_FRAC = 0.05  # a tick whose commanded step changed by more than this share of itself is not steady
LOG_STEP_S = 0.001  # a base that moved by more than this since it was last logged is logged again


def _on(v: Optional[str]) -> bool:
    return (v or "").strip().lower() in ("1", "on", "true", "yes")


def frozen(spec, env=None) -> bool:
    e = os.environ if env is None else env
    return _on(e.get(FREEZE_ENV)) or not spec.adapt


def speed_factor(spec, v: float) -> float:
    """lead_by_speed(v) / lead_by_speed(0): 1 without a table."""
    tab = sorted((float(a), float(b)) for a, b in (spec.lead_by_speed or []))
    if not tab:
        return 1.0

    def at(x):
        if x <= tab[0][0]:
            return tab[0][1]
        for (x0, y0), (x1, y1) in zip(tab, tab[1:]):
            if x <= x1:
                return y0 + (y1 - y0) * (x - x0) / max(x1 - x0, 1e-12)
        return tab[-1][1]

    return at(abs(v)) / max(at(0.0), 1e-9)


class LeadEstimator:
    """Per-joint lead bases (s), from the profile's `lookahead` spec, adapted online (see the module doc)."""

    def __init__(self, spec, embodiment: str, joints: Sequence[str], data_dir: Optional[str] = None,
                 log: Callable[[str], None] = print, env=None, ceiling_s: float = 0.15):
        self.spec, self.embodiment, self.log = spec, embodiment, log
        lo, hi = spec.bounds_s
        self.lo, self.hi = max(0.0, float(lo)), min(float(hi), ceiling_s)
        self.frozen = frozen(spec, env)
        e = os.environ if env is None else env
        self.path = None if self.frozen else os.path.join(data_dir or e.get("ROPLAY_DATA", "/data/roplay"), FILE)
        self.profile_base = {j: self._clamp(spec.lead_per_joint_s.get(j, spec.lead_s)) for j in joints}
        self.base: Dict[str, float] = dict(self.profile_base)
        self.n: Dict[str, int] = {j: 0 for j in joints}
        self._logged: Dict[str, float] = dict(self.base)
        self.changed = False
        self.source = "profile (frozen)" if self.frozen else "profile"
        if self.path:
            self._load()

    def _clamp(self, x: float) -> float:
        return min(max(float(x), self.lo), self.hi)

    def _load(self) -> None:
        try:
            with open(self.path) as f:
                d = json.load(f).get(self.embodiment) or {}
        except (OSError, ValueError):
            return
        got = {j: self._clamp(v) for j, v in (d.get("base_s") or {}).items() if j in self.base and isinstance(v, (int, float))}
        if got:
            self.base.update(got)
            self._logged.update(got)
            self.n.update({j: int((d.get("n") or {}).get(j, 0)) for j in got})
            self.source = f"learned ({self.path})"
            self.log(f"[lead] starting from the learned leads: " + ", ".join(f"{j[-6:]} {v * 1e3:.1f} ms" for j, v in got.items()))

    def lead(self, joint: str, v: float = 0.0) -> float:
        """The lead (s) for `joint` in a stream whose peak speed is `v` rad/s. Joints without a base: 0."""
        b = self.base.get(joint)
        return 0.0 if b is None else self._clamp(b * speed_factor(self.spec, v))

    def taus(self, names: Sequence[str], v: float, uniform: bool = True) -> List[float]:
        """Leads for a stream's joints: `uniform` (every arm joint the median of theirs: each command a pose on the
        planned path) or each its own. Joints the estimator doesn't know (torso, head): 0."""
        own = [self.lead(n, v) for n in names]
        if not uniform:
            return own
        known = sorted(x for n, x in zip(names, own) if n in self.base)
        if not known:
            return [0.0] * len(names)
        m = known[len(known) // 2] if len(known) % 2 else 0.5 * (known[len(known) // 2 - 1] + known[len(known) // 2])
        return [m if n in self.base else 0.0 for n in names]

    def observe(self, names: Sequence[str], prev_cmd: Sequence[float], cmd: Sequence[float],
                prev_step: Optional[Sequence[float]], meas: Sequence[float], dt: float, clean: bool) -> int:
        """One tick: the commands sent (prev_cmd -> cmd), the step before (prev_cmd minus the one before it), the
        joints measured just after. `clean`: no hold / pause / ease-in / clip / contact flag this tick. Returns how
        many joints took a sample."""
        if self.frozen or not clean or prev_step is None:
            return 0
        took = 0
        for n, a, b, s0, q in zip(names, prev_cmd, cmd, prev_step, meas):
            if n not in self.base:
                continue
            step = b - a
            v = step / dt
            if abs(v) < self.spec.adapt_min_speed_rad_s:
                continue
            if abs(step - s0) > STEADY_FRAC * abs(step):  # speeding up / slowing down: not a pure delay
                continue
            tau = (b - q) / v  # how long ago the arm was commanded where it is now
            if not math.isfinite(tau):
                continue
            base = self._clamp(tau) / speed_factor(self.spec, v)
            new = self._clamp((1.0 - self.spec.adapt_rate) * self.base[n] + self.spec.adapt_rate * base)
            self.base[n] = new
            self.n[n] += 1
            took += 1
            self.changed = True
            if abs(new - self._logged[n]) > LOG_STEP_S:
                self.log(f"[lead] {n}: {self._logged[n] * 1e3:.1f} -> {new * 1e3:.1f} ms ({self.n[n]} samples)")
                self._logged[n] = new
        return took

    def save(self) -> Optional[str]:
        """Write the bases for this robot (merged into the file, other robots kept). None when frozen / unchanged."""
        if self.frozen or not self.changed or not self.path:
            return None
        try:
            with open(self.path) as f:
                d = json.load(f)
        except (OSError, ValueError):
            d = {}
        d[self.embodiment] = {"base_s": {j: round(v, 5) for j, v in self.base.items()}, "n": dict(self.n),
                              "t": time.time()}
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(d, f, indent=1)
        os.replace(tmp, self.path)
        self.changed = False
        return self.path

    def summary(self) -> Dict[str, object]:
        return {"frozen": self.frozen, "source": self.source,
                "base_ms": {j: round(v * 1e3, 1) for j, v in self.base.items() if self.n.get(j) or j in self.spec.lead_per_joint_s},
                "samples": {j: k for j, k in self.n.items() if k}}


def clean_tick(held: bool, resuming: bool, clipped: bool, contact_flag: bool) -> bool:
    return not (held or resuming or clipped or contact_flag)


def simulate_delay(estimator: "LeadEstimator", names: Sequence[str], delay_s: float, dt: float = 0.01,
                   speeds: Tuple[float, ...] = (0.4, 0.8), seconds: float = 3.0) -> None:
    """Tests / offline: run ramps through an arm that follows its command exactly `delay_s` late, feeding observe."""
    hist: List[List[float]] = []
    q = [0.0] * len(names)
    prev, prev_step = list(q), None
    k_delay = delay_s / dt
    t = 0
    for v in speeds:
        for _ in range(int(seconds / dt)):
            cmd = [c + v * dt for c in prev]
            hist.append(cmd)
            t += 1
            # the arm: the command k_delay ticks ago (linear between ticks)
            x = len(hist) - 1 - k_delay
            if x <= 0:
                meas = [0.0] * len(names)
            else:
                i = int(x)
                f = x - i
                meas = [hist[i][j] + f * (hist[min(i + 1, len(hist) - 1)][j] - hist[i][j]) for j in range(len(names))]
            estimator.observe(names, prev, cmd, prev_step, meas, dt, clean=True)
            prev_step = [b - a for a, b in zip(prev, cmd)]
            prev = cmd
