"""Ping pong on MuJoCo Warp vs the CPU twin (docs/research/mujoco_warp_5090.md section 3).

record: run the CPU rally twin (RallyTwin + BlockGame, the robot's own 0.3 rad/s cap; or rally mode) and
        keep every call into its ball scene: launches, each paddle pose the arm's FK put there, each
        2 ms chunk; plus the ball's path and touches (the twin's truth).
replay: play the recorded points again from those exact inputs -- CPU PingPongScene one point at a time,
        and all points at once on Warp -- and compare ball path, touches and the paddle-contact outcome.
speed:  the same replay tiled to N = 1 .. 16384 worlds on Warp vs CPU (one core, and a 24-process pool).

    PY=~/roplay_agents/.venv-warp/bin/python
    $PY scripts/warp/bench_pingpong.py record --contact published --mode block --seeds 0 1 2 --points 12 --out results/warp/pp_rec_pub.pkl
    $PY scripts/warp/bench_pingpong.py replay --rec results/warp/pp_rec_pub.pkl --out results/warp/pp_agree_pub.json
    $PY scripts/warp/bench_pingpong.py speed --rec results/warp/pp_rec_pub.pkl --n 1 64 1024 4096 --out results/warp/pp_speed_pub.json
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import warp as wp

CHUNK = 0.002


# --- record -------------------------------------------------------------------------------------
class SceneTap:
    """Wraps a PingPongScene: every launch / set_paddle / step, in order, with the paddle state at launches."""

    def __init__(self, sc):
        self.sc = sc
        self.log = []
        self._parking = False
        o_launch, o_park, o_set, o_step = sc.launch, sc.park_ball, sc.set_paddle, sc.step

        def launch(pos, vel, spin=None):
            if not self._parking:
                self.log.append(("launch", sc.now(), np.array(pos, float), np.array(vel, float),
                                 np.zeros(3) if spin is None else np.array(spin, float), self._paddle_state()))
            o_launch(pos, vel, spin)

        def park():
            self._parking = True
            try:
                o_park()
            finally:
                self._parking = False
            self.log.append(("park", sc.now()))

        def set_paddle(pos, R=None):
            self.log.append(("set", sc.now(), np.array(pos, float), None if R is None else np.array(R, float)))
            o_set(pos, R)

        def step(dt):
            o_step(dt)
            self.log.append(("step", sc.now(), float(dt), sc.ball_pos(), sc.ball_vel(), sc.ball_spin(), list(sc.touches)))

        sc.launch, sc.park_ball, sc.set_paddle, sc.step = launch, park, set_paddle, step

    def _paddle_state(self):
        sc = self.sc
        prev = sc._paddle_prev
        return {"mocap_pos": sc.d.mocap_pos[sc._mocap].copy(), "mocap_quat": sc.d.mocap_quat[sc._mocap].copy(),
                "prev_pos": None if prev is None else prev[0].copy(), "prev_t": None if prev is None else prev[1],
                "v": sc._paddle_v.copy(), "w": sc._paddle_w.copy(), "in_blade": sc._in_blade}


def points_from_log(log):
    """Split the tap's log into points: launch -> (sets, step)* until the next launch / park."""
    pts, cur = [], None
    for e in log:
        if e[0] == "launch":
            if cur is not None:
                pts.append(cur)
            cur = {"t0": e[1], "pos": e[2], "vel": e[3], "spin": e[4], "paddle": e[5], "chunks": [], "pending": []}
        elif cur is None:
            continue
        elif e[0] == "park":
            pts.append(cur)
            cur = None
        elif e[0] == "set":
            cur["pending"].append((e[1] - cur["t0"], e[2], e[3]))
        elif e[0] == "step":
            assert abs(e[2] - CHUNK) < 1e-12, e[2]
            cur["chunks"].append({"sets": cur["pending"], "pos": e[3], "vel": e[4], "spin": e[5], "touches": e[6]})
            cur["pending"] = []
    if cur is not None:
        pts.append(cur)
    for p in pts:
        p.pop("pending", None)
    return [p for p in pts if p["chunks"]]


def record(a):
    import roplay.rally.rally_play as rp
    from roplay.rally import ball_physics as bp
    from roplay.rally.block import BlockGame
    from roplay.rally.sim_launcher import ATTACK
    from roplay.rally.swing import Limits
    from roplay.rally.swing_lib import SwingLibrary
    from roplay.rally.twin import RallyTwin

    out = {"contact": a.contact, "mode": a.mode, "points": [], "wall": {}}
    for seed in a.seeds:
        t0 = time.perf_counter()
        if a.mode == "block":
            tw = RallyTwin(seed=seed, stand_name="twin_stand", contact=a.contact, shots=ATTACK)  # profile cap 0.3 rad/s
            tap = SceneTap(tw.scene)
            r = tw.rally
            prm = tw.scene.air or bp.BallParams()
            r.predictor, r.ball_prm = "spin", prm
            game = BlockGame(r, prm=prm, seed=seed)
            zones = [z for z in ("middle", "forehand", "backhand") if z in r.zones]
            t1 = time.perf_counter()
            for k in range(a.points):
                game.play(zones[k * len(zones) // a.points])
        else:  # rally mode (rally_eval defaults: twin-only cap 3.6, swing limits 2.5 rad/s)
            tw = RallyTwin(seed=seed, vel_override=3.6, stand_name="rally_stand", contact=a.contact)
            tap = SceneTap(tw.scene)
            tw.rally_mode, tw.rally_spread = True, 0.45
            tw.rally.swing_lib = SwingLibrary.build_or_load(tw.rally, rp.ready_pose(tw.rally))
            t1 = time.perf_counter()
            for _ in range(a.points):
                rp.play_rally(tw.rally, Limits(2.5, 25.0, 600.0), max_hits=4)
        t2 = time.perf_counter()
        pts = points_from_log(tap.log)
        for p in pts:
            p["seed"] = seed
        out["points"] += pts
        out["wall"][seed] = {"setup_s": t1 - t0, "play_s": t2 - t1, "points": len(pts),
                             "ball_sim_s": sum(len(p["chunks"]) for p in pts) * CHUNK}
        print(f"seed {seed}: {len(pts)} ball flights, setup {t1 - t0:.1f} s, play {t2 - t1:.1f} s", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "wb") as f:
        pickle.dump(out, f)


# --- replay -------------------------------------------------------------------------------------
def _quat(R):
    import mujoco

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
    return q


def cpu_replay(rec_point, contact):
    """One recorded point through a fresh CPU PingPongScene (time shifted to 0 at the launch)."""
    from roplay.sim.ping_pong_scene import PingPongScene

    sc = PingPongScene(contact=contact)
    ps = rec_point["paddle"]
    sc.d.mocap_pos[sc._mocap] = ps["mocap_pos"]
    sc.d.mocap_quat[sc._mocap] = ps["mocap_quat"]
    sc._paddle_prev = None if ps["prev_pos"] is None else (ps["prev_pos"].copy(), ps["prev_t"] - rec_point["t0"])
    sc._paddle_v, sc._paddle_w = ps["v"].copy(), ps["w"].copy()
    sc.d.time = 0.0
    sc.launch(rec_point["pos"], rec_point["vel"], rec_point["spin"])
    path, touches = [], []
    for ch in rec_point["chunks"]:
        for t, p, R in ch["sets"]:
            sc.set_paddle(p, R)
        sc.step(CHUNK)
        path.append(sc.ball_pos())
        touches += sc.touches
        sc.clear_touches()
    return np.array(path), touches


class StreamReplay:
    """All recorded points as parallel Warp worlds (world i plays point idx[i]); per-chunk paddle
    poses streamed from device arrays inside one captured graph per chunk."""

    def __init__(self, points, contact, idx=None):
        import warp as wp

        from roplay.sim.warp_pingpong import WarpPingPong

        self.wp = wp
        self.points = points
        idx = np.arange(len(points)) if idx is None else np.asarray(idx)
        self.idx, n = idx, len(idx)
        self.T = max(len(p["chunks"]) for p in points)
        K = len(points)
        P = np.zeros((self.T, 2, K, 3), np.float32)
        Q = np.zeros((self.T, 2, K, 4), np.float32)
        Q[..., 0] = 1
        U = np.zeros((self.T, 2, K), np.int32)
        for k, p in enumerate(points):
            for t, ch in enumerate(p["chunks"]):
                sets = ch["sets"][-2:]
                assert len(ch["sets"]) <= 2, len(ch["sets"])
                for j, (_, pos, R) in enumerate(sets):
                    P[t, j, k], Q[t, j, k], U[t, j, k] = pos, _quat(R), 1
        self.env = env = WarpPingPong(n, contact=contact)
        dev = env.device
        self.P, self.Q, self.U = (wp.array(x, device=dev) for x in (P.reshape(self.T, 2, K * 3), Q.reshape(self.T, 2, K * 4), U))
        self.idx_d = wp.array(idx.astype(np.int32), device=dev)
        self.counter = wp.zeros(1, dtype=int, device=dev)
        self.sp = [wp.zeros(n, dtype=wp.vec3, device=dev) for _ in range(2)]
        self.sq = [wp.zeros(n, dtype=wp.quat, device=dev) for _ in range(2)]
        self.su = [wp.zeros(n, dtype=int, device=dev) for _ in range(2)]
        self.path = None
        self._graph = None
        self._k_stream, self._k_inc, self._k_rec = _k_stream, _k_inc, _k_rec

    def reset(self):
        """Every world to its point's launch state (time 0 at the launch)."""
        import mujoco_warp as mjw

        wp, env, n = self.wp, self.env, len(self.idx)
        mjw.reset_data(env.m, env.d)
        pts = [self.points[i] for i in self.idx]
        mp = np.array([p["paddle"]["mocap_pos"] for p in pts], np.float32)
        mq = np.array([p["paddle"]["mocap_quat"] for p in pts], np.float32)
        env.d.mocap_pos.assign(mp[:, None])
        env.d.mocap_quat.assign(mq[:, None])
        pp = np.array([p["paddle"]["prev_pos"] if p["paddle"]["prev_pos"] is not None else np.zeros(3) for p in pts], np.float32)
        pt = np.array([(p["paddle"]["prev_t"] - p["t0"]) if p["paddle"]["prev_t"] is not None else -1e9 for p in pts], np.float32)
        env.prev_pos.assign(pp)
        env.prev_t.assign(pt)
        env.pv.assign(np.array([p["paddle"]["v"] for p in pts], np.float32))
        env.pw.assign(np.array([p["paddle"]["w"] for p in pts], np.float32))
        env.in_blade.assign(np.array([int(p["paddle"]["in_blade"]) for p in pts], np.int32))
        env.launch(np.array([p["pos"] for p in pts]), np.array([p["vel"] for p in pts]), np.array([p["spin"] for p in pts]))
        self.counter.zero_()

    def _chunk(self, rec):
        wp, env, n = self.wp, self.env, len(self.idx)
        for j in range(2):
            wp.launch(self._k_stream, n, inputs=[self.counter, j, self.P, self.Q, self.U, self.idx_d, self.sp[j], self.sq[j], self.su[j]],
                      device=env.device)
            env._launch_set_paddle(self.sp[j], self.sq[j], self.su[j])
        for _ in range(round(CHUNK / 0.0005)):
            env._substep()
        if rec is not None:
            wp.launch(self._k_rec, n, inputs=[self.counter, env.d.qpos, env._jq, rec], device=env.device)
        wp.launch(self._k_inc, 1, inputs=[self.counter], device=env.device)

    def run(self, keep_path: bool = True, graph: bool = True):
        wp, env = self.wp, self.env
        n = len(self.idx)
        rec = wp.zeros((self.T, n), dtype=wp.vec3, device=env.device) if keep_path else None
        self.reset()
        if graph:
            if self._graph is None or self._graph[1] is not keep_path:
                with wp.ScopedCapture(device=env.device) as cap:
                    self._chunk(rec)
                self._graph = (cap.graph, keep_path, rec)
            g, _, rec_g = self._graph
            rec = rec_g
            self.reset()
        wp.synchronize_device(env.device)
        t0 = time.perf_counter()
        for _ in range(self.T):
            if graph:
                wp.capture_launch(self._graph[0])
            else:
                self._chunk(rec)
        wp.synchronize_device(env.device)
        wall = time.perf_counter() - t0
        self.path = rec.numpy() if keep_path else None
        return wall


@wp.kernel
def _k_stream(counter: wp.array[int], j: int, P: wp.array3d[float], Q: wp.array3d[float], U: wp.array3d[int],
              idx: wp.array[int], sp: wp.array[wp.vec3], sq: wp.array[wp.quat], su: wp.array[int]):
    w = wp.tid()
    t = counter[0]
    k = idx[w]
    if t >= U.shape[0]:
        su[w] = 0
        return
    su[w] = U[t, j, k]
    sp[w] = wp.vec3(P[t, j, 3 * k], P[t, j, 3 * k + 1], P[t, j, 3 * k + 2])
    sq[w] = wp.quat(Q[t, j, 4 * k], Q[t, j, 4 * k + 1], Q[t, j, 4 * k + 2], Q[t, j, 4 * k + 3])


@wp.kernel
def _k_inc(counter: wp.array[int]):
    counter[0] = counter[0] + 1


@wp.kernel
def _k_rec(counter: wp.array[int], qpos: wp.array2d[float], jq: int, out: wp.array2d[wp.vec3]):
    w = wp.tid()
    t = counter[0]
    if t < out.shape[0]:
        out[t, w] = wp.vec3(qpos[w, jq], qpos[w, jq + 1], qpos[w, jq + 2])


def _chunk_of(t: float) -> int:
    """The 2 ms chunk an event at time t (s after the launch) happened in (robust to float32 time)."""
    return max(0, int(np.ceil(t / CHUNK - 0.05)) - 1)  # events fall on 0.25-chunk substeps; float32 time drifts ~1e-5 s/s


def outcome(path, touches, n_chunks):
    """Paddle-contact outcome of one point from its touches: hit?, first blade touch time, the return's
    first table touch on the person's half (x > 0) after the hit, and the ball 50 ms after the hit."""
    hit = next((t for t, g in touches if g in ("blade", "handle")), None)
    land = None
    if hit is not None:
        k_hit = min(_chunk_of(hit), n_chunks - 1)
        for t, g in touches:
            if g == "table_top" and t > hit:
                k = min(_chunk_of(t), n_chunks - 1)
                if path[k][0] > 0:
                    land = (t, path[k][:2].tolist())
                break
        after = path[min(k_hit + 25, n_chunks - 1)]
    else:
        after = None
    return {"hit": hit is not None, "hit_t": hit, "return_in": land is not None, "land": land,
            "after_hit": None if after is None else np.asarray(after).tolist(),
            "seq": [g for _, g in touches]}


def _horizon(pts, horizon):
    """Each point cut at `horizon` chunks after its launch (a point otherwise lasts until the next serve:
    up to ~40 s of a ball lying on the floor)."""
    out = []
    for p in pts:
        q = dict(p)
        q["chunks"] = p["chunks"][:horizon]
        out.append(q)
    return out


def _dedupe(touches):
    """The twin clears its touches once per servo tick, the tap logs them every chunk: keep each once."""
    out = []
    for t, g in touches:
        if (t, g) not in out:
            out.append((t, g))
    return out


def replay(a):
    from roplay.sim.warp_pingpong import MAX_EVENTS

    wp.config.quiet = True
    rec = pickle.load(open(a.rec, "rb"))
    pts, contact = _horizon(rec["points"], a.horizon), rec["contact"]
    print(f"{len(pts)} recorded ball flights ({contact}, {rec['mode']})", flush=True)
    rows = []
    t0 = time.perf_counter()
    cpu = [cpu_replay(p, contact) for p in pts]
    cpu_wall = time.perf_counter() - t0
    sr = StreamReplay(pts, contact)
    sr.run(keep_path=True)
    wall = sr.run(keep_path=True)
    n_e, ev_t, ev_g, _ = sr.env.touch_arrays()
    names = sr.env._names
    agree = {"hit": 0, "return_in": 0, "seq": 0, "exact_replay": 0}
    for k, p in enumerate(pts):
        n = len(p["chunks"])
        truth_path = np.array([c["pos"] for c in p["chunks"]])
        truth_touch = _dedupe([(t - p["t0"], g) for c in p["chunks"] for t, g in c["touches"]])
        cp, ct = cpu[k]
        wp_path = sr.path[:n, k].astype(float)
        wt = [(float(ev_t[k, j]), names[int(ev_g[k, j])]) for j in range(min(int(n_e[k]), ev_t.shape[1]))
              if ev_t[k, j] <= n * CHUNK + 1e-6]  # (a world whose point ended earlier runs on to the batch's end)
        o_c, o_w = outcome(cp, ct, n), outcome(wp_path, wt, n)
        exact = bool(np.max(np.abs(cp - truth_path)) < 1e-9 and [g for _, g in ct] == [g for _, g in truth_touch])
        err = np.linalg.norm(wp_path - cp, axis=1)
        # error before the first touch, up to the hit, and over the whole point
        first = next((_chunk_of(t) for t, _ in ct), n)
        k_hit = _chunk_of(o_c["hit_t"]) if o_c["hit"] else n
        dt_touch = [abs(a_[0] - b_[0]) for a_, b_ in zip(ct[:MAX_EVENTS], wt) if a_[1] == b_[1]]
        row = {"seed": p["seed"], "chunks": n, "kind": None, "exact_cpu_replay": exact,
               "err_mm_flight": float(err[:max(1, first)].max() * 1e3), "err_mm_to_hit": float(err[:max(1, k_hit)].max() * 1e3),
               "err_mm_all": float(err.max() * 1e3), "cpu": o_c, "warp": o_w,
               "touch_dt_ms_max": float(max(dt_touch) * 1e3) if dt_touch else None,
               "after_hit_mm": (float(np.linalg.norm(np.subtract(o_c["after_hit"], o_w["after_hit"])) * 1e3)
                                if o_c["after_hit"] and o_w["after_hit"] else None)}
        agree["hit"] += o_c["hit"] == o_w["hit"]
        agree["return_in"] += o_c["return_in"] == o_w["return_in"]
        agree["seq"] += o_c["seq"][:MAX_EVENTS] == o_w["seq"][:MAX_EVENTS]
        agree["exact_replay"] += exact
        rows.append(row)
    summ = {"points": len(pts), "contact": contact, "mode": rec["mode"], "horizon_s": a.horizon * CHUNK, "agree": agree,
            "cpu_hits": sum(r["cpu"]["hit"] for r in rows), "cpu_returns_in": sum(r["cpu"]["return_in"] for r in rows),
            "warp_hits": sum(r["warp"]["hit"] for r in rows), "warp_returns_in": sum(r["warp"]["return_in"] for r in rows),
            "err_mm_flight_max": max(r["err_mm_flight"] for r in rows),
            "err_mm_to_hit_median": float(np.median([r["err_mm_to_hit"] for r in rows])),
            "err_mm_to_hit_max": max(r["err_mm_to_hit"] for r in rows),
            "after_hit_mm_median": float(np.median([r["after_hit_mm"] for r in rows if r["after_hit_mm"] is not None] or [np.nan])),
            "after_hit_mm_max": float(max([r["after_hit_mm"] for r in rows if r["after_hit_mm"] is not None] or [np.nan])),
            "touch_dt_ms_max": max([r["touch_dt_ms_max"] for r in rows if r["touch_dt_ms_max"] is not None] or [0]),
            "cpu_replay_wall_s": cpu_wall, "warp_wall_s": wall, "twin_wall": rec["wall"]}
    print(json.dumps(summ, indent=1, default=str))
    Path(a.out).write_text(json.dumps({"summary": summ, "rows": rows}, indent=1, default=str))


# --- speed --------------------------------------------------------------------------------------
def _cpu_one(args):
    p, contact = args
    t0 = time.perf_counter()
    cpu_replay(p, contact)
    return time.perf_counter() - t0


def speed(a):
    import multiprocessing as mp

    import warp as wp

    wp.config.quiet = True
    rec = pickle.load(open(a.rec, "rb"))
    pts, contact = _horizon(rec["points"], a.horizon), rec["contact"]
    T = max(len(p["chunks"]) for p in pts)
    sub = round(CHUNK / 0.0005)
    out = {"contact": contact, "points": len(pts), "T_chunks": T, "rows": []}
    # CPU, one core: every point once
    t0 = time.perf_counter()
    walls = [_cpu_one((p, contact)) for p in pts]
    cpu_wall = time.perf_counter() - t0
    cpu_steps = sum(len(p["chunks"]) for p in pts) * sub
    out["cpu_1core"] = {"wall_s": cpu_wall, "substeps_per_s": cpu_steps / cpu_wall, "points_per_s": len(pts) / cpu_wall,
                        "sim_s_per_wall_s": cpu_steps * 0.0005 / cpu_wall}
    print("cpu 1 core", out["cpu_1core"], flush=True)
    # CPU pool (all cores): 4x the points
    with mp.get_context("spawn").Pool(a.procs) as pool:
        pool.map(_cpu_one, [(pts[0], contact)] * a.procs)  # warm
        job = [(p, contact) for p in pts] * 4
        t0 = time.perf_counter()
        pool.map(_cpu_one, job)
        w = time.perf_counter() - t0
    out["cpu_pool"] = {"procs": a.procs, "wall_s": w, "points_per_s": len(job) / w,
                       "substeps_per_s": cpu_steps * 4 / w}
    print("cpu pool", out["cpu_pool"], flush=True)
    for n in a.n:
        idx = np.arange(n) % len(pts)
        sr = StreamReplay(pts, contact, idx)
        sr.run(keep_path=False)  # capture + warm
        walls = [sr.run(keep_path=False) for _ in range(a.reps)]
        w = min(walls)
        steps = n * T * sub
        row = {"n": n, "wall_s": w, "world_substeps_per_s": steps / w, "points_per_s": n / w,
               "sim_s_per_wall_s_per_world": T * CHUNK / w, "gpu_mem_mb": _gpu_mem()}
        print(row, flush=True)
        out["rows"].append(row)
        del sr
    Path(a.out).write_text(json.dumps(out, indent=1))


def _gpu_mem():
    import subprocess

    try:
        import os

        q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True).stdout
        for line in q.strip().splitlines():
            pid, mem = (x.strip() for x in line.split(","))
            if int(pid) == os.getpid():
                return int(mem)
    except Exception:
        pass
    return None


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("record")
    r.add_argument("--contact", default="published", choices=["soft", "published"])
    r.add_argument("--mode", default="block", choices=["block", "rally"])
    r.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    r.add_argument("--points", type=int, default=12)
    r.add_argument("--out", required=True)
    p = sp.add_parser("replay")
    p.add_argument("--rec", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--horizon", type=int, default=1000, help="chunks (2 ms) per point after its launch")
    s = sp.add_parser("speed")
    s.add_argument("--rec", required=True)
    s.add_argument("--n", type=int, nargs="+", default=[1, 64, 1024, 4096])
    s.add_argument("--reps", type=int, default=3)
    s.add_argument("--procs", type=int, default=24)
    s.add_argument("--out", required=True)
    s.add_argument("--horizon", type=int, default=1000, help="chunks (2 ms) per point after its launch")
    a = ap.parse_args()
    {"record": record, "replay": replay, "speed": speed}[a.cmd](a)


if __name__ == "__main__":
    main()
