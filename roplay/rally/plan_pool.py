"""The low-cap planner's heavy parts on several processes (12-14): the same plan, sooner.

Where a plan's time goes (5090 desktop, robot code path, after this step's single-process cuts, p50 ~32 / p90 ~55 ms a
job): the screen (`LowCapStroke._options`: a library pose, a Jacobian and ~26 pushes per contact x face, every return
flown) and the exact solves (`_exact`: an IK from the library pose toward the arm's posture, up to MAX_EXACT of them,
most of which then fail "no time to stage"). Both are independent per piece, so:

- the screen: every process screens its share of the contact candidates (round robin); the best (direction, speed) per
  (candidate, face) is the same wherever it is computed, and the merge sorts them by score as `_options` does;
- the exact solves: in rank order, a batch of one per process at a time; the main worker thread builds and gate-checks
  each in rank order and takes the first that passes -- what the one-process loop takes. Later batches only go out
  while no option has passed.

Each process holds its own copy of the arm model (PaddleKin with the frozen body as it stands), the table frame, the
swing library and the planner's settings, built once when the pool starts ("spawn": the robot process has threads).
Not bit-identical in one respect: each process's Jacobian cache (LowCapStroke._J, keyed on the pose rounded to 1 mrad)
has its own history; `scripts/analysis/plan_pool_check.py` compares pool and one-process plans on recorded jobs.

Use: `PlanPool(lc).attach()` after `LowCapStroke(...).install()`; `pool.close()` at the end. The twin scorecard keeps
the one-process planner (same results; the pool only changes how long a plan takes).
"""

from __future__ import annotations

import multiprocessing as mp
import time
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Optional

import numpy as np

# processes: the Thor's free CPU cores for planning (orchestrator brief 12-14: 3); the worker thread in the robot
# process only dispatches and builds / checks the winning option
POOL_PROCS = 3
POOL_NICE = int(__import__("os").environ.get("ROPLAY_POOL_NICE", "0"))  # 12-16: the planner processes' nice (see
#                                                                         pp6_compute_REPORT.md for the measured choice)
# pp9 (12-17): how the exact solves go out; the same options taken in the same order in every mode. "batch": one per
# process, then wait for the whole batch (12-14); "push": the worker hands the next rank to whichever process is free;
# "pull": every process takes the next rank off a shared counter itself (no worker round trip per solve: the worker
# shares the GIL and its core with the control loop). $ROPLAY_POOL_MODE
POOL_MODES = ("batch", "push", "pull")
POOL_MODE = __import__("os").environ.get("ROPLAY_POOL_MODE", "push").strip().lower()
if POOL_MODE not in POOL_MODES:
    POOL_MODE = "push"
START_TIMEOUT_S = 120.0  # a process imports roplay, compiles the arm model and loads the numba cache (~3-6 s here)
SETTINGS = ("plan_use", "directions", "jacobian", "push_ref", "off_centre", "off_mode", "max_candidates", "scales")


def _settings(lc) -> Dict[str, Any]:
    out = {}
    for k in SETTINGS:
        v = getattr(lc, k, None)
        out[k] = v.tolist() if isinstance(v, np.ndarray) else v
    return out


def _spec(lc) -> Dict[str, Any]:
    r = lc.rally
    lib = r.swing_lib
    return {"profile": r.kin.profile, "cfg": r.cfg, "q0_full": np.array(r.kin.q0_full, float),
            "table": (np.array(r.table.R, float), np.array(r.table.t, float)), "names": list(r.names),
            "lib": (lib.origin, tuple(lib.shape), lib.normals, list(lib.names), lib.Q, lib.ok, lib.loose),
            "prm": lc._prm(), "settings": _settings(lc), "nice": POOL_NICE}


class _Kit:
    """A process's planner: a LowCapStroke on a stand-in rally holding only what the screen and the exact solve read."""

    def __init__(self, spec: Dict[str, Any]):
        from roplay.rally.geometry import TableFrame
        from roplay.rally.lowcap import LowCapStroke
        from roplay.rally.paddle import PaddleKin
        from roplay.rally.swing_lib import SwingLibrary

        kin = PaddleKin(spec["profile"], spec["cfg"])
        kin.q0_full = np.array(spec["q0_full"], float)  # the frozen body as the robot process has it (= set_body)
        kin.ik.cfg.update(kin.q0_full)
        origin, shape, normals, names, Q, ok, loose = spec["lib"]
        lib = SwingLibrary(origin, shape, normals, names, Q, ok)
        lib.loose = loose
        rally = SimpleNamespace(kin=kin, table=TableFrame(*spec["table"]), swing_lib=lib, names=spec["names"],
                                cfg=spec["cfg"], ball_prm=spec["prm"])
        lc = LowCapStroke(rally, prm=spec["prm"])
        for k, v in spec["settings"].items():
            if v is not None:
                setattr(lc, k, np.asarray(v) if k == "scales" else (tuple(v) if k == "directions" else v))
        self.lc = lc
        from roplay.rally.safety_gate import SafetyGate

        self.gate = SafetyGate(spec["cfg"], kin, rally.table)
        try:
            from roplay.rally.robot_play import _warm_jit

            _warm_jit()
        except Exception:  # noqa: BLE001
            pass

    def screen(self, cands, cis, vmax):
        return self.lc._screen(cands, cis, vmax)

    def check(self, qs, need, margin):
        """swing.check_plan's per-sample checks on `qs` in order: (first failure (index, kind, value) or None, the
        sample with the lowest table clearance (index, GateResult) or None)."""
        from roplay.rally.routine import arm_body_gap
        from roplay.robot.safety import position_violations

        kin, worst = self.lc.rally.kin, None
        for k, q in enumerate(qs):
            bad = position_violations(kin.profile, q)
            if bad:
                return (k, "limits", bad[0]), worst
            r = self.gate.pose(q, margin)
            if not r.ok:
                return (k, "gate", r), worst
            if need is not None:
                g = arm_body_gap(kin, q)
                if g < need:
                    return (k, "body", g), worst
            if worst is None or r.table_clearance < worst[1].table_clearance:
                worst = (k, r)
        return None, worst

    def exact(self, ch, cands, lim, posture):
        self.lc.stats.clear()
        ex = self.lc._exact(ch, cands, lim, posture)
        return ex, dict(self.lc.stats)


def _pull(conn, kit, shared, top, cands, lim, posture, gen) -> None:
    """pp9 "pull": take the next rank of `top` off the shared counter while this call (gen) is still the pool's, solve
    it, send it ("part", (gen, rank, (ex, notes))) or ("part_error", (gen, rank, why)); then ("done", gen)."""
    cur, nxt = shared
    while True:
        with nxt.get_lock():
            if cur.value != gen or nxt.value >= len(top):
                break
            k = nxt.value
            nxt.value = k + 1
        try:
            conn.send(("part", (gen, k, kit.exact(top[k], cands, lim, posture))))
        except Exception as e:  # noqa: BLE001 -- raised in the planner at this rank
            conn.send(("part_error", (gen, k, f"{type(e).__name__}: {e}")))
    conn.send(("done", gen))


def _serve(conn, spec, shared=None) -> None:
    if spec.get("nice"):
        import os

        os.nice(int(spec["nice"]))  # below the control process (12-16: the control loop wins wakeup races)
    try:
        kit = _Kit(spec)
    except Exception as e:  # noqa: BLE001 -- reported to the pool, which then isn't used
        conn.send(("error", f"{type(e).__name__}: {e}"))
        return
    conn.send(("ready", None))
    while True:
        msg = conn.recv()
        if msg is None:
            break
        op, args = msg
        if op == "exacts_pull":
            _pull(conn, kit, shared, *args)
            continue
        try:
            conn.send(("ok", getattr(kit, op)(*args)))
        except Exception as e:  # noqa: BLE001 -- the caller raises it in the planner (the job fails, the loop goes on)
            conn.send(("error", f"{type(e).__name__}: {e}"))


class PoolError(RuntimeError):
    pass


class PlanPool:
    """LowCapStroke's screen and exact solves on `procs` processes (module doc)."""

    def __init__(self, lc, procs: int = POOL_PROCS):
        if procs < 1:
            raise ValueError("a planner pool needs at least one process")
        ctx = mp.get_context("spawn")
        spec = _spec(lc)
        self._sig = _settings(lc)
        self._conns, self._procs = [], []
        # pp9 "pull": the exacts call the processes serve (gen) and the next rank to take, shared by all of them
        self._shared = (ctx.Value("q", 0, lock=False), ctx.Value("q", 0))
        t0 = time.perf_counter()
        for _ in range(procs):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_serve, args=(b, spec, self._shared), daemon=True, name="rally-plan-pool")
            p.start()
            self._conns.append(a)
            self._procs.append(p)
        for c in self._conns:
            if not c.poll(START_TIMEOUT_S):
                self.close()
                raise PoolError(f"a planner process didn't start in {START_TIMEOUT_S:.0f} s")
            kind, why = c.recv()
            if kind != "ready":
                self.close()
                raise PoolError(f"a planner process failed to start: {why}")
        self.start_s = time.perf_counter() - t0
        self.lc = lc

    @property
    def procs(self) -> int:
        return len(self._conns)

    def attach(self) -> "PlanPool":
        self.lc.pool = self
        return self

    def usable(self, lc) -> bool:
        """Only for the planner it was built from, with the settings it was built with, and none of the options whose
        state lives in the one process (the run-7 contact-spread terms read the predictor's covariance per plan)."""
        return lc is self.lc and _settings(lc) == self._sig and not lc.unc_weight and lc.defer_sigma is None \
            and self._conns != []

    def _call(self, i: int, op: str, *args):
        self._drain(i)
        self._conns[i].send((op, args))

    def _get(self, i: int):
        kind, out = self._conns[i].recv()
        if kind != "ok":
            raise PoolError(out)
        return out

    # -- pp9: exact solves without the batch barrier ("push": the worker hands the next rank to a free process; "pull":
    # the processes take the next rank off a shared counter themselves, no worker round trip per solve) --
    def _busy_map(self) -> Dict[int, Any]:
        """{process: (exacts call, rank)} ("push") or {process: (exacts call, None)} ("pull": messages until its "done")
        of the exact solves whose results haven't been read yet."""
        if "_busy" not in self.__dict__:
            self._busy = {}
        return self._busy

    def _take(self, i: int) -> None:
        """Read one outstanding exact message of process i: into the running exacts() call's results if it is that
        call's, else dropped (a solve a finished plan didn't need)."""
        busy = self._busy_map()
        gen, rank = busy[i]
        msg = self._conns[i].recv()
        if rank is None:  # pull
            kind, out = msg
            if kind == "done":
                del busy[i]
                return
            gen, rank, out = out
            msg = ("ok" if kind == "part" else "error", out)
        else:
            del busy[i]
        sink = self.__dict__.get("_sink")
        if sink is not None and gen == sink[0]:
            sink[1][rank] = msg

    def _drain(self, i: int) -> None:
        """Before anything else goes to process i: its outstanding exact messages read first (the pipe is in order)."""
        while i in self._busy_map():
            self._take(i)

    def _collect(self) -> None:
        """Block until at least one outstanding exact message is in; read every one that is."""
        from multiprocessing.connection import wait

        busy = self._busy_map()
        ready = wait([self._conns[i] for i in busy])
        for i in [i for i in list(busy) if self._conns[i] in ready]:
            self._take(i)

    def _exacts_dynamic(self, lc, top, cands, lim, posture, pull: bool = False) -> Iterator:
        """exacts() without the batch barrier: every process takes the next rank as soon as it is free; results are
        yielded in rank order (the caller takes the first that builds and passes, as before). Solves still running when
        the caller stops are read and dropped before that process's next call; pull: no process takes a new rank after
        that."""
        busy = self._busy_map()
        self._gen = gen = self.__dict__.get("_gen", 0) + 1
        got: Dict[int, Any] = {}
        nxt = 0
        if pull:
            for i in range(self.procs):
                self._drain(i)
            cur, ctr = self._shared
            with ctr.get_lock():
                cur.value, ctr.value = gen, 0
            for i in range(self.procs):
                self._conns[i].send(("exacts_pull", (top, cands, lim, posture, gen)))
                busy[i] = (gen, None)
        self._sink = (gen, got)
        try:
            for k in range(len(top)):
                while k not in got:
                    if not pull:
                        for i in range(self.procs):
                            if nxt < len(top) and i not in busy:
                                self._conns[i].send(("exact", (top[nxt], cands, lim, posture)))
                                busy[i] = (gen, nxt)
                                nxt += 1
                    elif not busy:
                        raise PoolError(f"exact rank {k} never came back")
                    self._collect()
                kind, out = got.pop(k)
                if kind != "ok":
                    raise PoolError(out)
                ex, notes = out
                for key, v in notes.items():
                    lc.stats[key] = lc.stats.get(key, 0) + v
                yield None if ex is None else self._rebind(ex, cands)
        finally:
            if pull:
                cur, ctr = self._shared
                with ctr.get_lock():
                    if cur.value == gen:
                        cur.value = 0  # no process takes another rank of this call
            if self.__dict__.get("_sink") is not None and self._sink[0] == gen:
                self._sink = None

    @staticmethod
    def _rebind(ch, cands):
        """A choice from a process holds copies of its candidate's arrays: point them at the caller's (identity)."""
        t_c, p, v, w = cands[ch.ci]
        ch.t_c, ch.p_ball, ch.v_ball, ch.w_ball = t_c, p, v, w
        return ch

    def options(self, lc, cands, vmax: float) -> List:
        n = self.procs
        shares = [list(range(i, len(cands), n)) for i in range(n)]
        busy = [i for i in range(n) if shares[i]]
        for i in busy:
            self._call(i, "screen", cands, shares[i], vmax)
        out = []
        for i in busy:
            out += [self._rebind(ch, cands) for ch in self._get(i)]
        return sorted(out, key=lambda c: c.score)

    def exacts(self, lc, top, cands, lim, posture) -> Iterator:
        """The exact choice (or None) for each of `top`, in order: POOL_MODE "batch" a batch of one per process at a time,
        "push" / "pull" no batches (a process takes the next rank as soon as it is free)."""
        if POOL_MODE in ("push", "pull"):
            yield from self._exacts_dynamic(lc, top, cands, lim, posture, pull=POOL_MODE == "pull")
            return
        n = self.procs
        for b in range(0, len(top), n):
            batch = top[b:b + n]
            for i, ch in enumerate(batch):
                self._call(i, "exact", ch, cands, lim, posture)
            res = [self._get(i) for i in range(len(batch))]
            for ex, notes in res:
                for k, v in notes.items():
                    lc.stats[k] = lc.stats.get(k, 0) + v
                yield None if ex is None else self._rebind(ex, cands)

    def check_samples(self, qs, need: Optional[float]):
        """check_plan's samples split in contiguous chunks over the processes: (the first failure in sample order
        (global index, kind, value) or None, the first sample with the lowest table clearance's GateResult)."""
        from roplay.rally.swing import FAST_MARGIN

        n = self.procs
        size = -(-len(qs) // n)
        chunks = [(i, qs[i * size:(i + 1) * size]) for i in range(n) if qs[i * size:(i + 1) * size]]
        for i, part in chunks:
            self._call(i, "check", part, need, FAST_MARGIN)
        res = [(i, self._get(i)) for i, _ in chunks]
        first, worst = None, None
        for i, (fail, w) in res:  # (chunks in sample order: the first failing chunk holds the first failure)
            if fail is not None and first is None:
                first = (i * size + fail[0], fail[1], fail[2])
            if w is not None and (worst is None or w[1].table_clearance < worst.table_clearance):
                worst = w[1]
        return first, worst

    def attach_checks(self, rally) -> "PlanPool":
        """check_plan's samples on this pool too (swing.check_plan reads rally.check_pool)."""
        rally.check_pool = self
        self._check_rally = rally
        return self

    def close(self) -> None:
        r = getattr(self, "_check_rally", None)
        if r is not None and getattr(r, "check_pool", None) is self:
            r.check_pool = None
        for c in self._conns:
            try:
                c.send(None)
            except (OSError, EOFError, BrokenPipeError):
                pass
        for p in self._procs:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()
        self._conns, self._procs = [], []
        if getattr(self, "lc", None) is not None and getattr(self.lc, "pool", None) is self:
            self.lc.pool = None
