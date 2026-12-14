"""Today's stack for the GPU stroke trainer (12-14, TWIN ONLY): a recorded ball + a residual action -> the servo
targets the twin's planner + Drive would have sent, for the P2 base (scripts/rally_scorecard_base.sh: grip B in the
sleeve, the real-lag arm "fast", the RealG2-style command lead, acc 22).

`stroke_residual.Rebuilder` (12-08) rebuilds run 5's natural_chain twin and shifts commands by the twin's model
feedforward. Today's base has no feedforward: the command leads the plan by `rally_play.LAG_S` (`--lag-comp lead`),
and the arm answers each joint's target after a dead time (`--arm-response fast`). So here:

- the twin + planner come from the recording's own arguments (`rally_eval.one_seed_lowcap(_setup_only)`): every
  option the bank was recorded with is the rebuild's option too;
- the planner's last plan for the ball is rebuilt from its recorded `_build` arguments, as recorded (the base) and
  with the residual (`stroke_residual.modify`); the modified stroke must pass `swing.check_plan` (else refused: the
  recorded targets stand, as `stroke_residual.install` falls back on the CPU);
- targets = the recorded *sent* targets + (modified plan - base plan) at (tick time + LAG_S), from the plan's
  first tick until the base plan ends, then kept inside the safe range and stepped at most STEP_SHARE x cap per tick
  as `Drive` does (ticks clipped before contact are counted). The arm's dead time is the env's
  (`warp_stroke_env.StrokeEnv(dead=)`), applied to the whole target sequence.

A zero action gives the recorded targets exactly (tests/test_rally_learn.py).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from roplay.rally.stroke_residual import TGT_PRE, jacobian, modify

ROOT = Path(__file__).resolve().parents[2]
STEP_SHARE = 0.98  # rally_play.Drive steps at most this share of the cap per tick


def _rally_eval():
    """scripts/rally_eval.py as a module (it is a script; its lowcap setup is the one place the twin is built)."""
    name = "_rally_eval_for_rebuild"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "rally_eval.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def setup_from_args(args: dict, seed: int = 0):
    """(RallyTwin, LowCapStroke, Limits) exactly as `rally_eval --mode lowcap` with `args` builds them, unplayed.
    Recording / residual / trace outputs are switched off (this is a rebuild, not a run)."""
    a = dict(args, _setup_only=True, record=None, residual=None, grip_trace=None, pred_log=None, plan_async=None)
    out = _rally_eval().one_seed_lowcap((seed, a))
    return out["tw"], out["lc"], out["lim"]


def pad(cmd: np.ndarray, H: int) -> np.ndarray:
    """The first H commands; past the recording the arm holds its last command (the ball is long gone: every
    recorded contact is within 1.2 s of the launch, the horizon covers the return's landing)."""
    cmd = np.asarray(cmd)
    if len(cmd) >= H:
        return cmd[:H]
    return np.concatenate([cmd, np.repeat(cmd[-1:], H - len(cmd), 0)])


def targets_of(rec: dict, H: int) -> np.ndarray:
    """(TGT_PRE + H, 7): a 12-14 record's sent targets, its pre-launch history front-padded to TGT_PRE ticks."""
    t = np.asarray(rec["tgt"], float)
    pre = int(rec["tgt_pre"])
    if pre < TGT_PRE:
        t = np.concatenate([np.repeat(t[:1], TGT_PRE - pre, 0), t])
    return pad(t, TGT_PRE + H)


def apply_dead_time(tgt: np.ndarray, dead: np.ndarray, rate: float, substeps: int) -> np.ndarray:
    """The actuator targets per servo tick for targets `tgt` (n, TGT_PRE + H, 7) sent at tick times and a command
    dead time `dead` (n, 7) s per joint: (H, n, 7).

    The CPU twin (SimRobot._apply_delay) holds, at each physics step of tick i, the last target sent at least
    `dead` before it: with dead = (D + f) ticks, the first ceil(f x substeps) steps of tick i see target i - D - 1
    and the rest target i - D. The GPU arm takes one target per tick, so it gets the tick's mean of the two."""
    n, L, J = tgt.shape
    H = L - TGT_PRE
    x = np.asarray(dead, float) * rate
    D = np.floor(x + 1e-9).astype(int)
    f = np.ceil((x - D) * substeps - 1e-6) / substeps
    if D.max() + 1 > TGT_PRE:
        raise ValueError(f"dead time {dead.max():.3f} s needs more than the {TGT_PRE} ticks of history recorded")
    i = np.arange(H)[None, :, None]  # (1, H, 1)
    k0 = TGT_PRE + i - D[:, None, :]  # (n, H, J)
    w, jj = np.arange(n)[:, None, None], np.arange(J)[None, None, :]
    out = (1 - f[:, None, :]) * tgt[w, k0, jj] + f[:, None, :] * tgt[w, k0 - 1, jj]
    return np.ascontiguousarray(out.transpose(1, 0, 2), np.float32)


class LeadRebuilder:
    """CPU side of the trainer for today's base (the command-lead stack). `targets(key, rec, a)` -> (targets
    (PRE + H, 7) incl. the record's pre-launch history, info)."""

    def __init__(self, args: dict, lead_offset: Optional[float] = None):
        import roplay.rally.rally_play as rp

        self.tw, self.lc, self.lim = setup_from_args(args)
        self.r = self.tw.rally
        if self.r.feedforward is not None:
            raise ValueError("LeadRebuilder is for the command-lead stack (--lag-comp lead); this bank has a feedforward")
        self.cap = float(self.r.robot.profile.control.max_joint_vel_rad_s)
        self.names = list(self.r.names)
        prof = self.r.kin.profile
        self.lo = np.array([prof.safe_range(j)[0] for j in self.names])
        self.hi = np.array([min(prof.safe_range(j)[1], (prof.safety_rules.max_position or {}).get(j, 9e9)) for j in self.names])
        self.step = STEP_SHARE * self.cap / self.r.rate
        # the target recorded at tick time t is the plan at t + LAG_S (Drive.follow without a feedforward); measured on
        # the 12-14 bank (stroke_bank_check.py): exact on the ticks no late re-aim touched, +-1 tick is never exact
        self.lead = rp.LAG_S if lead_offset is None else float(lead_offset)
        self._cache: Dict[object, tuple] = {}

    def _plan_q(self, plan, ts) -> np.ndarray:
        return np.array([[plan.at(t + self.lead, self.names)[j] for j in self.names] for t in ts])

    def _base(self, key, rec):
        if key not in self._cache:
            from roplay.rally.swing import Limits

            p = rec["plan"]
            lim = Limits(*p["lim"])
            kw = {"chain": True} if p["chain"] else {}
            plan, _ = self.lc._build(p["ch"], p["t_go"], p["state"], lim, None, p["shaped"], **kw)
            J = jacobian(self.r.kin, self.r.table, p["ch"].q_hit)
            k0 = int(np.searchsorted(rec["t"], p["now"] + 1e-6))  # first tick that follows this plan
            self._cache[key] = (plan, J, k0, lim, kw)
        return self._cache[key]

    def targets(self, key, rec, a, check: bool = True, H: Optional[int] = None):
        from roplay.rally.swing import check_plan
        H = H or len(rec["t"])
        pre = int(rec["tgt_pre"])
        tgt = pad(rec["tgt"], pre + H).astype(float).copy()
        info = {"used": False, "why": "", "clip_ticks": 0}
        p = rec["plan"]
        if p is None:
            info["why"] = "no plan"
            return tgt, info
        if not np.any(np.abs(np.asarray(a, float)) > 0):
            info["why"] = "zero action"
            return tgt, info
        base, J, k0, lim, kw = self._base(key, rec)
        if base is None:
            info["why"] = "base not rebuilt"
            return tgt, info
        ch2 = modify(p["ch"], a, p["normal"], J, lim.vel * p.get("plan_use", 0.8), self.r.kin.profile)
        plan, why = self.lc._build(ch2, p["t_go"], p["state"], lim, None, p["shaped"], **kw)
        if plan is None:
            info["why"] = "build: " + why[:40]
            return tgt, info
        if check:
            g = check_plan(plan, self.r, lim)
            if not g.ok:
                info["why"] = "check_plan: " + g.reason
                return tgt, info
        t = np.asarray(rec["t"], float)
        ts = t0 = t[k0:min(H, len(t))]
        ts = ts[ts + self.lead <= base.t_end]  # the base plan's span; after it the recorded glide-back stands
        if len(ts):
            delta = self._plan_q(plan, ts) - self._plan_q(base, ts)
            k1 = k0 + len(ts)
            tgt[pre + k0:pre + k1] += delta
            prev = tgt[pre + k0 - 1].copy()
            n_clip = 0
            t_contact = min(base.t_contact, plan.t_contact)
            for k in range(k0, min(H, len(t0) + k0)):
                c = np.clip(tgt[pre + k], self.lo, self.hi)
                c2 = np.clip(c, prev - self.step, prev + self.step)
                if np.any(np.abs(c2 - tgt[pre + k]) > 1e-9) and t[k] < t_contact:
                    n_clip += 1
                tgt[pre + k] = prev = c2
            info["clip_ticks"] = n_clip
        info["used"] = True
        return tgt, info
