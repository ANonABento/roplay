"""Contact / blockage watch on the real arm's servo stream. LOGGING ONLY: it never stops, holds,
slows or changes a command (docs/research/arm_loop_rt.md).

The tube (RealG2._check_tube) compares what is *commanded* with the rehearsal, so an arm that is
blocked (a person, the bin, an item the eyes missed) keeps commanding along the rehearsed path and
nothing trips. This watch compares what the arm *does* with what it should be doing, every tick, in
the slack after the command went out (RealG2.on_slack; a tick without room is skipped, never late):

- **tracking residual** (rad, per joint): the measured joint minus where a first-order lag behind the
  commands says it should be (tau = the profile's speed_caps.tracking_lag_s, 75 ms from the 12-02
  stop test). Free motion: a few mrad; an arm held back: grows with every tick it is held.
- **torque residual** (N*m, per joint), when the GDK reports `effort`: measured effort minus the
  twin's predicted torque for this tick -- the mirror model's inverse dynamics (gravity + Coriolis,
  mj_rne) at the measured joints and velocity, plus its Coulomb friction. A push shows up here
  before the arm is far off its path (joint impedance, kp ~400 N*m/rad).

Per move it keeps the max of each (and which joint, when), and counts the ticks that *would have
stopped* the arm under the proposed thresholds (either residual over its limit for N_TICKS measured
ticks in a row). The first such tick of a move is logged ("[contact] would have stopped ..."). The
numbers go into the run receipt (RealG2.receipt: `contact`). Robot day: read them on free moves and
on a deliberate push, then set the thresholds and decide whether it stops the arm.

$ROPLAY_CONTACT_WATCH=0 turns it off (default on: it only reads and logs).
"""

from __future__ import annotations

import math
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

# Thresholds fitted 12-15 on the real moves of 12-12..12-15 (the profile's contact_watch comment has the numbers):
# normal arm moves <= 4.0 N*m (carrying included) and <= 72 mrad; the vendor's contact trips 7.6-12.4 N*m. Still
# LOGGING ONLY. RealG2 takes them from the profile's `contact_watch` section (thresholds(): profile, then
# $ROPLAY_CONTACT_* overrides, each logged with its source); these module values are the code defaults (= the G2
# profile's).
TRACK_RAD = 0.10  # worst joint, vs the lag model (a blockage backstop: free moves reach 72 mrad)
TORQUE_NM = 6.0  # worst joint, vs the twin's torque
N_TICKS = 3  # measured ticks in a row over a limit
# Joints (name contains) left out of the torque residual: the torso's effort is not reported (reads ~0 while the
# model's gravity torque on idx02_body_joint2 is ~171 N*m), so its residual is the model, not a push.
TORQUE_SKIP = ("body_joint",)
ENV_LIMITS = {"track_rad": ("ROPLAY_CONTACT_TRACK_RAD", float), "torque_nm": ("ROPLAY_CONTACT_TORQUE_NM", float),
              "n_ticks": ("ROPLAY_CONTACT_N_TICKS", int),
              "torque_skip": ("ROPLAY_CONTACT_TORQUE_SKIP", lambda s: [x.strip() for x in s.split(",") if x.strip()])}
MIN_SLACK_S = 0.002  # read only with at least this much time before the next tick is due
FRICTION_V = 0.01  # rad/s: Coulomb friction's sign is smoothed over this speed
KEEP_MOVES = 200
SKIPPED_WARN_FRAC = 0.2  # RT-15: a move whose reads were skipped this often (no slack) can't set thresholds


def thresholds(profile=None, env=None) -> Dict[str, Any]:
    """{"track_rad", "torque_nm", "n_ticks", "source", "provenance"}: the profile's contact_watch section (code
    defaults without one), then any $ROPLAY_CONTACT_* override (named in `source`). Logging only either way."""
    e = os.environ if env is None else env
    out: Dict[str, Any] = {"track_rad": TRACK_RAD, "torque_nm": TORQUE_NM, "n_ticks": N_TICKS,
                           "torque_skip": list(TORQUE_SKIP), "source": "code default",
                           "provenance": "code default (12-15 fit on real moves; logging only)"}
    if profile is not None:
        from roplay.runtime.g2.profile_extra import section

        sec, src = section(profile, "contact_watch")
        out.update({k: sec[k] for k in ("track_rad", "torque_nm", "n_ticks")}, source=src,
                   provenance=str(sec.get("provenance", "")))
        out["torque_skip"] = list(sec.get("torque_skip") or [])
    over = []
    for k, (var, typ) in ENV_LIMITS.items():
        if e.get(var):
            out[k] = typ(e[var])
            over.append(var)
    if over:
        out["source"] += " + env " + ", ".join(over)
    out["track_rad"], out["torque_nm"], out["n_ticks"] = float(out["track_rad"]), float(out["torque_nm"]), int(out["n_ticks"])
    out["torque_skip"] = [str(x) for x in out["torque_skip"]]
    return out


def torque_joints(names: Sequence[str], skip: Sequence[str]) -> List[int]:
    """Indices of `names` the torque residual reads: every joint whose name contains none of `skip`."""
    return [i for i, n in enumerate(names) if not any(s and s in n for s in skip)]


def enabled() -> bool:
    return os.environ.get("ROPLAY_CONTACT_WATCH", "1") != "0"


class ContactWatch:
    """read() -> {joint name: {"position": rad, "effort": N*m (optional), "velocity": rad/s (optional)}}
    (g2common.joints). model / qpos0: the mirror's MjModel and a qpos to start the scratch state from
    (items, base); a new move takes them again (the mirror is rebuilt on a new look)."""

    def __init__(self, read: Callable[[], Dict[str, Dict[str, Any]]], tau_s: float, rate: float,
                 log: Callable[[str], None] = print, limits: Optional[Dict[str, Any]] = None):
        self.read, self.tau, self.rate, self.log = read, float(tau_s), float(rate), log
        self.limits = dict(limits) if limits is not None else thresholds()
        self.track_rad = float(self.limits["track_rad"])
        self.torque_nm = float(self.limits["torque_nm"])
        self.n_ticks = int(self.limits["n_ticks"])
        self.torque_skip = list(self.limits.get("torque_skip", TORQUE_SKIP))
        self.alpha = 1.0 - math.exp(-1.0 / (self.rate * self.tau)) if self.tau > 0 else 1.0
        self.moves: List[Dict[str, Any]] = []
        self.cur: Optional[Dict[str, Any]] = None
        self.errors = 0
        self.skipped = 0

    # -- one move ----------------------------------------------------------------------------------
    def start(self, names: Sequence[str], model=None, qpos0=None, what: str = "") -> None:
        self.end()
        self.names = list(names)
        self.tq_idx = torque_joints(self.names, self.torque_skip)
        self.q_exp: Optional[np.ndarray] = None
        self.q_prev: Optional[np.ndarray] = None
        self.k_prev = 0
        self.k = 0
        self.run_track = 0
        self.run_torque = 0
        self.m = model
        self.d = None
        if model is not None:
            import mujoco

            self.d = mujoco.MjData(model)
            if qpos0 is not None and len(qpos0) == model.nq:
                self.d.qpos[:] = qpos0
            jid = {n: model.joint(n).id for n in self.names if _has_joint(model, n)}
            self.dof = {n: int(model.jnt_dofadr[j]) for n, j in jid.items()}
            self.qadr = {n: int(model.jnt_qposadr[j]) for n, j in jid.items()}
            self.all_qadr = {model.joint(i).name: int(model.jnt_qposadr[i]) for i in range(model.njnt)
                             if int(model.jnt_type[i]) in (int(mujoco.mjtJoint.mjJNT_SLIDE),
                                                           int(mujoco.mjtJoint.mjJNT_HINGE))}  # the robot's joints
            self.fric = {n: float(model.dof_frictionloss[self.dof[n]]) for n in self.dof}
        self.cur = {"what": what, "joints": len(self.names), "ticks": 0, "measured": 0,
                    "track_max_mrad": 0.0, "track_joint": None, "track_t": None,
                    "torque_max_nm": None, "torque_joint": None, "torque_t": None, "effort": False,
                    "would_stop_ticks": 0, "first_would_stop": None, "cost_max_ms": 0.0}

    def tick(self, cmd: Sequence[float], held: bool, slack_s: float) -> None:
        """Right after a command went out. Never raises, never sleeps."""
        c = self.cur
        if c is None:
            return
        t0 = time.perf_counter()
        try:
            self._tick(np.asarray(cmd, dtype=float), held, slack_s)
        except Exception as e:  # noqa: BLE001 -- a logging aid must never touch the stream
            self.errors += 1
            if self.errors <= 3:
                self.log(f"[contact] watch error (ignored): {type(e).__name__}: {e}")
        c["cost_max_ms"] = max(c["cost_max_ms"], round((time.perf_counter() - t0) * 1e3, 3))

    def _tick(self, cmd: np.ndarray, held: bool, slack_s: float) -> None:
        c = self.cur
        self.k += 1
        c["ticks"] += 1
        if self.q_exp is not None and not held:  # the lag model follows the command just sent
            self.q_exp = self.q_exp + self.alpha * (cmd - self.q_exp)
        first = self.q_exp is None
        if not first and slack_s < MIN_SLACK_S:
            self.skipped += 1
            c["skipped"] = c.get("skipped", 0) + 1
            return
        st = self.read()
        q = np.array([float(st[n]["position"]) for n in self.names])
        dk = self.k - self.k_prev
        v = (q - self.q_prev) * self.rate / dk if self.q_prev is not None and dk > 0 else np.zeros_like(q)
        self.q_prev, self.k_prev = q, self.k
        if first or held:  # a gate hold freezes the arm where it is: start the model again from there
            self.q_exp = q.copy()
            self.run_track = self.run_torque = 0
            return
        c["measured"] += 1
        t = round(self.k / self.rate, 2)
        r = q - self.q_exp
        i = int(np.argmax(np.abs(r)))
        tr = float(abs(r[i]))
        if tr * 1e3 > c["track_max_mrad"]:
            c["track_max_mrad"], c["track_joint"], c["track_t"] = round(tr * 1e3, 2), self.names[i], t
        over_track = tr > self.track_rad
        over_torque = False
        sel = self.tq_idx  # the joints whose effort is a motor torque the model can predict (not the torso)
        eff = [st[self.names[k]].get("effort") for k in sel]
        if self.d is not None and sel and all(e is not None for e in eff):
            vel = [st[n].get("velocity") for n in self.names]
            vv = np.array(vel, dtype=float) if all(x is not None for x in vel) else v
            pred = self._predicted(st, vv)
            if pred is not None:
                res = np.array(eff, dtype=float) - pred[sel]
                j = int(np.argmax(np.abs(res)))
                tq = float(abs(res[j]))
                c["effort"] = True
                if c["torque_max_nm"] is None or tq > c["torque_max_nm"]:
                    c["torque_max_nm"], c["torque_joint"], c["torque_t"] = round(tq, 3), self.names[sel[j]], t
                over_torque = tq > self.torque_nm
        self.run_track = self.run_track + 1 if over_track else 0
        self.run_torque = self.run_torque + 1 if over_torque else 0
        n = self.n_ticks
        if self.run_track >= n or self.run_torque >= n:
            c["would_stop_ticks"] += 1
            if c["first_would_stop"] is None:
                why = ("tracking" if self.run_track >= n else "") + \
                      ("+torque" if self.run_track >= n and self.run_torque >= n else
                       ("torque" if self.run_torque >= n else ""))
                c["first_would_stop"] = {"t": t, "why": why, "track_mrad": round(tr * 1e3, 1),
                                         "joint": self.names[i]}
                self.log(f"[contact] would have stopped ({why}, logging only): {c['what']} at {t:.2f} s, "
                         f"{self.names[i]} {tr * 1e3:.1f} mrad off the lag model (limit {self.track_rad * 1e3:.0f})"
                         + (f", torque residual max {c['torque_max_nm']:.1f} N*m (limit {self.torque_nm:g})"
                            if c["torque_max_nm"] is not None else "")
                         + f"; thresholds: {self.limits.get('source', '?')}, {self.limits.get('provenance', '')}")

    def _predicted(self, st: Dict[str, Dict[str, Any]], v: np.ndarray) -> Optional[np.ndarray]:
        """The twin's torque for the streamed joints: inverse dynamics (gravity + Coriolis) at the measured
        joints and speeds, plus Coulomb friction (the model's frictionloss)."""
        import mujoco

        m, d = self.m, self.d
        if not self.dof or len(self.dof) != len(self.names):
            return None
        for n, s in st.items():
            a = self.all_qadr.get(n)
            if a is not None:
                d.qpos[a] = float(s["position"])
        d.qvel[:] = 0.0
        for n, x in zip(self.names, v, strict=True):
            d.qvel[self.dof[n]] = float(x)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_comVel(m, d)
        out = np.zeros(m.nv)
        mujoco.mj_rne(m, d, 0, out)
        return np.array([out[self.dof[n]] + self.fric[n] * math.tanh(float(x) / FRICTION_V)
                         for n, x in zip(self.names, v, strict=True)])

    def end(self) -> Optional[Dict[str, Any]]:
        c, self.cur = self.cur, None
        if c is None or c["ticks"] == 0:
            return None
        self.moves.append(c)
        del self.moves[:-KEEP_MOVES]
        return c

    # -- the run -----------------------------------------------------------------------------------
    def summary(self) -> Dict[str, Any]:
        ms = list(self.moves) + ([self.cur] if self.cur and self.cur["ticks"] else [])
        tq = [m["torque_max_nm"] for m in ms if m["torque_max_nm"] is not None]
        ticks = sum(m["ticks"] for m in ms)
        return {"logging_only": True, "thresholds": {"track_mrad": self.track_rad * 1e3, "torque_nm": self.torque_nm,
                                                     "n_ticks": self.n_ticks, "lag_tau_s": self.tau,
                                                     "torque_skip": list(self.torque_skip),
                                                     "source": self.limits.get("source"),
                                                     "provenance": self.limits.get("provenance")},
                "moves": len(ms), "track_max_mrad": max((m["track_max_mrad"] for m in ms), default=0.0),
                "torque_max_nm": max(tq) if tq else None,
                "would_stop_ticks": sum(m["would_stop_ticks"] for m in ms),
                "moves_that_would_stop": sum(1 for m in ms if m["would_stop_ticks"]),
                "skipped_reads": self.skipped, "errors": self.errors,
                # RT-15: moves read in under (1 - SKIPPED_WARN_FRAC) of their ticks are no basis for thresholds
                "skipped_frac": round(self.skipped / ticks, 3) if ticks else 0.0,
                "moves_mostly_skipped": sum(1 for m in ms if m["ticks"] and
                                            m.get("skipped", 0) / m["ticks"] > SKIPPED_WARN_FRAC),
                "per_move": [{k: m[k] for k in ("what", "ticks", "measured", "track_max_mrad", "track_joint",
                                                "torque_max_nm", "torque_joint", "would_stop_ticks",
                                                "first_would_stop", "cost_max_ms")} for m in ms[-50:]]}


def _has_joint(model, name: str) -> bool:
    try:
        model.joint(name)
        return True
    except KeyError:
        return False
