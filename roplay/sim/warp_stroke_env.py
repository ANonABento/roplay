"""Stroke learning env on the batched GPU rally twin (roplay.sim.warp_rally.WarpRally): one incoming ball per world
per episode, the arm commanded every 10 ms servo tick, rewards from the ball scene's touch log (offline, TWIN ONLY;
docs/research/stroke_learning_warp.md).

Episodes come from a *stroke bank* recorded in the CPU RallyTwin (roplay.rally.stroke_residual.Recorder, through
`scripts/rally_eval.py --record`): per incoming ball, the arm's state at the end of the tick before the person's
hit, the shot (position, velocity, spin; gentle feed or DeepMind shots), the next H servo commands the CPU twin's
planner + Drive sent, and the planner's last accepted plan for that ball. A world's episode:

    reset   arm -> the record's start state, ball launched (optionally jittered: per-world launch randomisation);
            a rally re-hit's ball is launched one tick later (`delay`), as in the CPU twin
    tick    H times: the world's command for that tick, clipped in the env to the safe range and to cap / rate
            (WarpRally._cmd; clipped ticks are counted per world -- the cap is enforced here, not trusted)
    score   from the touch log: touched (first blade / handle event), returned (then the table top at x > 0, the
            CPU twin's `metrics.ball_rows` rule), landing point, net touch, clipped ticks

    env = StrokeEnv(tw, n=4096, cap=2.0, bank=records)
    idx = env.reset()                        # per world: which record (random, or given), launch jittered
    env.obs()                                # (n, 36) the planner's choice for that ball (stroke_residual.obs_of)
    out = env.run(cmds)                      # cmds (H, n, 7) numpy / wp array -> dict of (n,) arrays
    out = env.run()                          # the recorded commands (the scripted planner policy)

The cap is a labelled env parameter: 1.0 / 2.0 rad/s are twin-only what-ifs (the robot profile's control cap stays
0.3 rad/s and is the default when cap is None).
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import warp as wp

# (12-14: pad / targets_of / apply_dead_time live in roplay.rally.stroke_rebuild, warp-free for the CPU tests)
from roplay.rally.stroke_rebuild import apply_dead_time, pad, targets_of  # noqa: F401
from roplay.sim.warp_rally import WarpRally


class StrokeEnv:
    def __init__(self, tw, n: int, bank: Sequence[dict], cap: Optional[float] = None, horizon: int = 190,
                 jitter: Optional[Dict[str, float]] = None, seed: int = 0):
        self.n, self.H, self.bank = n, horizon, list(bank)
        self.env = WarpRally(tw, n=n, cap=cap)
        self.cap = self.env.cap
        self.rng = np.random.default_rng(seed)
        self.jitter = jitter or {}
        names = self.env.ball._names
        self.g_blade = {names.index(x) for x in ("blade", "handle") if x in names}
        self.g_table = names.index("table_top")
        self.g_net = names.index("net")
        self._cmd = wp.zeros((horizon, n, 7), dtype=float)
        self.idx = np.zeros(n, int)
        self.sim_s = 0.0  # simulated seconds (world-seconds) so far
        self.wall = 0.0

    # --- episodes --------------------------------------------------------------------------
    def reset(self, idx: Optional[np.ndarray] = None, paired: bool = False) -> np.ndarray:
        """Every world to the start of a bank record (`idx` (n,), or drawn at random); the ball launched with the
        per-world jitter (pos_m, vel_frac, spin_frac: Gaussian sigmas). Returns the record index per world."""
        self.idx = self.rng.integers(0, len(self.bank), self.n) if idx is None else np.asarray(idx, int)
        R = [self.bank[i] for i in self.idx]
        q0 = np.array([r["q0"] for r in R])
        qd0 = np.array([r["qd0"] for r in R])
        c0 = np.array([r["c0"] for r in R])
        pos = np.array([r["pos"] for r in R])
        vel = np.array([r["vel"] for r in R])
        spin = np.array([r["spin"] for r in R])
        j = self.jitter
        h = self.n // 2

        def draw(shape):  # paired: world h + i gets world i's draw (common random numbers for a paired comparison)
            z = self.rng.standard_normal(shape)
            if paired:
                z[h:2 * h] = z[:h]
            return z
        if j.get("pos_m"):
            pos = pos + j["pos_m"] * draw(pos.shape)
        if j.get("vel_frac"):
            vel = vel * (1 + j["vel_frac"] * draw((self.n, 1)))
            vel = vel + np.linalg.norm(vel, axis=1, keepdims=True) * (j["vel_frac"] / 2) * draw(vel.shape)
        if j.get("spin_frac"):
            spin = spin * (1 + j["spin_frac"] * draw((self.n, 1)))
        self.env.reset(q0, qd0, c0)
        self.env.ball.clear_touches()
        self._delay = np.array([int(r.get("delay", 0)) for r in R])
        self._launch = (pos, vel, spin)
        if np.any(self._delay == 0):
            self.env.launch(pos, vel, spin, mask=self._delay == 0)
        return self.idx

    def obs(self) -> np.ndarray:
        """(n, 36): the observation of each world's final planner choice (zeros where the planner made none)."""
        from roplay.rally.stroke_residual import N_OBS

        return np.array([r["obs"] if r.get("obs") is not None else np.zeros(N_OBS, np.float32) for r in (self.bank[i] for i in self.idx)])

    def recorded(self) -> np.ndarray:
        """(H, n, 7) the recorded commands of each world's record."""
        return np.ascontiguousarray(np.stack([pad(self.bank[i]["cmd"], self.H) for i in self.idx], 1), np.float32)

    def recorded_targets(self) -> np.ndarray:
        """(n, TGT_PRE + H, 7) each world's recorded *sent* targets with their pre-launch history (12-14 banks)."""
        return np.stack([targets_of(self.bank[i], self.H) for i in self.idx])

    def set_table_mu(self, mu) -> None:
        """Ball-table sliding friction per world (`mu` scalar or (n,); domain randomisation). The ball scene's
        ball x table_top contact pair (ping_pong_scene: 0.25) is a batched mujoco_warp model field: expanded to one
        row per world on first use (the CUDA graphs are re-captured once), then written in place."""
        ball = self.env.ball
        mjm = ball.mjm
        if not hasattr(self, "_pair_tab"):
            g_ball, g_tab = mjm.geom("ball").id, mjm.geom("table_top").id
            self._pair_tab = next(i for i in range(mjm.npair) if {int(mjm.pair_geom1[i]), int(mjm.pair_geom2[i])} == {g_ball, g_tab})
            base = np.asarray(mjm.pair_friction, np.float32)
            self._pair_fr = np.ascontiguousarray(np.tile(base[None], (self.n, 1, 1)))
            ball.m.pair_friction = wp.array(self._pair_fr, dtype=ball.m.pair_friction.dtype)
            ball._graphs = {}
            self.env._graph = None
        mu = np.broadcast_to(np.asarray(mu, np.float32), (self.n,))
        self._pair_fr[:, self._pair_tab, 0] = mu
        self._pair_fr[:, self._pair_tab, 1] = mu
        ball.m.pair_friction.assign(self._pair_fr)

    def table_mu(self) -> np.ndarray:
        """(n,) the ball-table sliding friction per world."""
        if not hasattr(self, "_pair_tab"):
            return np.full(self.n, float(self.env.ball.mjm.pair_friction[0][0]))
        return self._pair_fr[:, self._pair_tab, 0].astype(float)

    def run(self, cmds=None) -> Dict[str, np.ndarray]:
        """Play H ticks with `cmds` (H, n, 7) (default: the recorded ones) and score each world."""
        t0 = time.perf_counter()
        if cmds is None:
            cmds = self.recorded()
        if isinstance(cmds, wp.array):
            wp.copy(self._cmd, cmds)
        else:
            self._cmd.assign(np.ascontiguousarray(cmds, np.float32))
        for k in range(self.H):
            if k > 0 and np.any(self._delay == k):  # rally re-hits: launched after the first tick's ball step
                self.env.launch(*self._launch, mask=self._delay == k)
            self.env.tick(self._cmd[k])
        out = self.score()
        wp.synchronize()
        self.wall += time.perf_counter() - t0
        self.sim_s += self.n * self.H / self.env.rate
        return out

    def score(self) -> Dict[str, np.ndarray]:
        n_ev, t_ev, g_ev, x_ev = self.env.ball.touch_arrays()
        n = self.n
        touched = np.zeros(n, bool)
        returned = np.zeros(n, bool)  # clean: the first table touch after the hit is on the far half
        returned_any = np.zeros(n, bool)  # metrics.ball_rows' rule: any far-half table touch after the hit
        net = np.zeros(n, bool)
        land = np.full((n, 2), np.nan)
        t_contact = np.full(n, np.nan)
        for w in range(n):
            hit = False
            for k in range(min(int(n_ev[w]), g_ev.shape[1])):
                g = int(g_ev[w, k])
                if not hit and g in self.g_blade:
                    hit, touched[w], t_contact[w] = True, True, t_ev[w, k]
                elif hit and g == self.g_net:
                    net[w] = True
                elif hit and g == self.g_table:
                    first = np.isnan(land[w, 0])
                    if first:
                        land[w] = x_ev[w, k, :2]
                    if x_ev[w, k, 0] > 0:
                        returned_any[w] = True
                        returned[w] = first and not net[w]
                        break
        return {"touched": touched, "returned": returned, "returned_any": returned_any, "net": net, "land": land, "t_contact": t_contact,
                "clipped": self.env.clipped.numpy().astype(int)}


REHIT_AFTER = 0.35  # s: RallyTwin._rally_person hits the robot's return back this long after it bounces on their half


def rehit_delays(recs: Sequence[dict]) -> np.ndarray:
    """Launch delays for records of one file in launch order, from timing alone (for records made before the
    recorder flagged re-hits): a re-hit is launched REHIT_AFTER after the previous ball's return landed (both on
    10 ms ticks); a serve isn't."""
    out = np.zeros(len(recs), int)
    for i in range(1, len(recs)):
        p = recs[i - 1]["cpu"]
        # (the bounce is seen at the end of its tick and the hit waits for the next tick at or after +0.35 s: the
        # launch tick lands 0.01-0.03 s after land + 0.35 in the recordings that carry the flag)
        if p["returned"] and p["land_t"] is not None and -0.005 < recs[i]["t0"] + 0.01 - (p["land_t"] + REHIT_AFTER) < 0.045:
            out[i] = 1
    return out


def load_bank(paths: Sequence[str], need_plan: bool = False, horizon: int = 160) -> List[dict]:
    """Records from `rally_eval.py --record` pickles; each gets `seed`, `shots`, `cap` and its observation (and a
    launch delay from timing if the recorder didn't flag it: `rehit_delays`)."""
    import pickle

    from roplay.rally.stroke_residual import obs_of

    out = []
    for p in paths:
        with open(p, "rb") as f:
            d = pickle.load(f)
        a = d["args"]
        inferred = rehit_delays(d["balls"])
        for r, dl in zip(d["balls"], inferred):
            if "delay" not in r:
                r["delay"], r["delay_inferred"] = int(dl), True
            if not r["cpu"]["counted"]:
                continue
            if need_plan and r["plan"] is None:
                continue
            r = dict(r, seed=d["seed"], shots=a["shots"], cap=a["cap"], src=str(p))
            pl = r["plan"]
            if pl is not None:
                ch = pl["ch"]
                r["obs"] = obs_of(ch, pl["t_go"], pl["state"], a["cap"], pl.get("normal", _normal_guess(ch)), pl["chain"], pl["replan"])
            out.append(r)
    return out


def _normal_guess(ch) -> np.ndarray:
    """The face normal of a recorded choice: the swing library's normal grid (swing_lib.PITCHES x YAWS) at ch.face."""
    import itertools

    from roplay.rally.swing_lib import PITCHES, YAWS, face

    return face(*list(itertools.product(PITCHES, YAWS))[ch.face])


def infer_delays(bank: Sequence[dict], air) -> np.ndarray:
    """For records made before the recorder flagged re-hits: the launch delay (0 / 1 tick) that puts a ball-only
    Warp flight's first touch at the CPU record's first touch time (CPU times are from the end of the tick before
    the launch tick)."""
    from roplay.sim.warp_pingpong import WarpPingPong

    n = len(bank)
    w = WarpPingPong(n, contact="published", air=air)
    w.launch(np.array([r["pos"] for r in bank]), np.array([r["vel"] for r in bank]), np.array([r["spin"] for r in bank]))
    t0 = w.now()
    for _ in range(80):
        w.step(0.01)
    ev_n, ev_t, _, _ = w.touch_arrays()
    out = np.zeros(n, int)
    for i, r in enumerate(bank):
        tc = r["cpu"].get("touches") or []
        if not tc or ev_n[i] == 0:
            continue
        out[i] = int(np.clip(round((tc[0][0] - (ev_t[i, 0] - t0[i])) / 0.01), 0, 1))
    return out
