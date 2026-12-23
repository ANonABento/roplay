"""12-14 (step returns): planning beside the control loop, and the planner's compute cuts.

- the cuts give the same numbers as before: PaddleKin.fk (positions bit-identical, rotations within 1e-14), the
  compiled landing (bit-identical to its numpy reference), the swing library's lookup (bit-identical), the analytic
  blade Jacobian (within the old central differences' truncation error), the vectorised paddle corners;
- plan_async.PlanWorker's contract: one job at a time, applied at t_req + budget, late / stale jobs dropped, a thread
  worker that doesn't hold up a real-time loop;
- the rally loop with a worker on the twin: plays, applies plans, no faults.
"""

from __future__ import annotations

import itertools
import threading
import time

import numpy as np
import pytest

from roplay.embodiment.profile import load_profile
from roplay.rally import plan_async


@pytest.fixture(scope="module")
def kin():
    from roplay.rally.config import load_rally
    from roplay.rally.paddle import PaddleKin

    return PaddleKin(load_profile("agibot_g2_omnipicker"), load_rally())


def _old_fk(kin, q):
    from roplay.rally.geometry import blade_rotation

    kin.ik.cfg.update(kin.q0_full)
    kin.ik.set_joints(q)
    T = kin.ik.cfg.get_transform_frame_to_world("paddle", "site")
    Tb = kin.ik._base().inverse() @ T
    return Tb.translation().copy(), blade_rotation(Tb.rotation().as_matrix())


def _poses(kin, n, seed=0):
    rng = np.random.default_rng(seed)
    return [{j: float(rng.uniform(*kin.profile.safe_range(j))) for j in kin.joints} for _ in range(n)]


def test_fast_fk_matches_the_mink_path(kin):
    for q in _poses(kin, 200):
        p0, R0 = _old_fk(kin, q)
        p1, R1 = kin.fk(q)
        assert np.array_equal(p0, p1)
        assert np.abs(R0 - R1).max() < 1e-14


def test_fk_is_thread_safe(kin):
    """The loop and the plan worker call fk at once: each thread has its own MjData."""
    qs = _poses(kin, 60, seed=1)
    want = [kin.fk(q) for q in qs]
    bad = []

    def run():
        for _ in range(5):
            for q, (p, R) in zip(qs, want):
                p1, R1 = kin.fk(q)
                if not (np.array_equal(p, p1) and np.array_equal(R, R1)):
                    bad.append(1)

    ts = [threading.Thread(target=run) for _ in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not bad


def test_analytic_jacobian_matches_central_differences(kin):
    from roplay.rally.block import task_jacobian
    from roplay.rally.geometry import TableFrame

    tf = TableFrame.behind_end()
    for q in _poses(kin, 50, seed=2):
        Jp, Jn, (p0, n0), names = task_jacobian(kin, tf, q)
        pos, R, Ap, An = kin.jacobian(q)
        assert np.abs(Jp - tf.R @ Ap).max() < 1e-7
        assert np.abs(Jn - tf.R @ An).max() < 1e-7
        assert np.allclose(tf.to_table(pos), p0) and np.allclose(tf.R @ R[:, 2], n0)


def test_compiled_landing_is_bit_identical():
    from roplay.rally import ball_physics as bp
    from roplay.rally import flight_jit

    if not flight_jit.AVAILABLE:
        pytest.skip("numba not installed: landing runs the numpy reference")
    prm, rng = bp.BallParams(), np.random.default_rng(3)
    for k in (1, 7, 150):
        P = np.c_[rng.uniform(-1.9, -1.2, k), rng.uniform(-0.6, 0.6, k), rng.uniform(0.05, 0.4, k)]
        V = np.c_[rng.uniform(0.5, 7, k), rng.uniform(-1.5, 1.5, k), rng.uniform(-1, 4, k)]
        W = rng.normal(0, 80, (k, 3))
        a, b = bp.landing(P, V, W, prm, dt=0.01, net_margin=0.03), bp.landing_np(P, V, W, prm, dt=0.01, net_margin=0.03)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1], equal_nan=True)


def test_mount_corners_match_the_part_loop():
    from roplay.rally import mount
    from roplay.rally.config import load_rally

    cfg = load_rally().model_copy(update={"paddle_mount_deg": [0.0, 90.0], "paddle_grip": "sleeve"})
    rng = np.random.default_rng(4)
    for _ in range(20):
        pos = rng.normal(size=3)
        R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        old = []
        for p in mount.parts(cfg):
            A = R @ p.R
            for a, b, c in itertools.product((-0.5, 0.5), repeat=3):
                old.append(pos + R @ p.centre + A @ (np.array([a, b, c]) * np.array(p.size)))
        assert np.abs(np.array(old) - mount.corners(pos, R, cfg)).max() < 1e-12


def test_worker_fixed_mode_applies_at_t_req_plus_budget():
    w = plan_async.PlanWorker(0.05, "fixed")
    seen = []
    assert w.submit("plan", 3, 1.0, lambda t: seen.append(t) or "p")
    assert seen == [pytest.approx(1.05)]
    assert w.busy and not w.submit("plan", 3, 1.01, lambda t: "q")  # one job at a time
    assert w.poll(1.04, 3) is None  # not time yet
    job = w.poll(1.05, 3)
    assert job is not None and job.result == "p" and not w.busy


def test_worker_drops_stale_and_wall_late_jobs():
    w = plan_async.PlanWorker(0.05, "fixed")
    w.submit("update", 1, 0.0, lambda t: "x")
    assert w.poll(0.06, 2) is None and w.stats.stale == {"update": 1}  # the plan changed since it was asked
    w = plan_async.PlanWorker(0.001, "wall")
    w.submit("plan", 0, 0.0, lambda t: time.sleep(0.01) or "slow")
    assert w.poll(0.01, 0) is None and w.stats.late == {"plan": 1}
    w = plan_async.PlanWorker(0.05, "fixed", update_budget_s=0.01)
    w.submit("update", 0, 0.0, lambda t: t)
    assert w.poll(0.01, 0).result == pytest.approx(0.01)


def test_worker_thread_mode_late_then_free():
    w = plan_async.PlanWorker(0.02, "thread")
    try:
        gate = threading.Event()
        w.submit("plan", 0, time.perf_counter(), lambda t: gate.wait(2.0) and "late")
        time.sleep(0.03)
        assert w.poll(time.perf_counter(), 0) is None and w.stats.late == {"plan": 1}
        assert w.busy  # the thread still runs: no second job beside it
        gate.set()
        w.wait_idle()
        assert not w.busy
        t0 = time.perf_counter()
        w.submit("plan", 0, t0, lambda t: "ok")
        time.sleep(0.03)
        assert w.poll(time.perf_counter(), 0).result == "ok"
    finally:
        w.close()


def test_thread_worker_keeps_a_100hz_loop(kin):
    """A planner-like job (FK-heavy Python) in the worker thread while a real-time 100 Hz loop runs: every tick within
    the HAL's 15 ms watchdog (scripts/analysis/plan_async_probe.py measures it with the real planner's jobs)."""
    qs = _poses(kin, 40, seed=5)

    def job(t):
        for _ in range(30):
            for q in qs:
                kin.fk(q)
        return t

    w = plan_async.PlanWorker(0.05, "thread")
    gaps, last = [], None
    try:
        t0 = time.perf_counter()
        nxt = t0
        while time.perf_counter() - t0 < 1.5:
            nxt += 0.01
            time.sleep(max(0.0, nxt - time.perf_counter()))
            t = time.perf_counter()
            if last is not None:
                gaps.append(t - last)
            last = t
            kin.fk(qs[0])
            if not w.busy:
                w.submit("plan", 0, t, job)
            else:
                w.poll(t, 0)
        w.wait_idle()
    finally:
        w.close()
    assert max(gaps) < 0.015, f"tick gap {max(gaps) * 1e3:.1f} ms"


def test_twin_rally_with_the_worker_plays_without_faults(tmp_path, monkeypatch):
    """The robot code path on the twin with the worker charging this machine's wall time ("wall"): it plays, applies
    plans and re-aims, and nothing faults."""
    import json
    import sys
    from pathlib import Path

    monkeypatch.setenv("ROPLAY_DATA", str(tmp_path))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import importlib

    M = importlib.import_module("play_rally_robot")
    monkeypatch.setattr(M, "DATA", tmp_path)
    M.main(["returns", "--twin", "--points", "2", "--plan-budget", "0.08", "--plan-procs", "0"])
    s = json.loads(next(tmp_path.rglob("summary.json")).read_text())
    assert s["lines"]["no_faults"]["ok"]
    jobs = s["plan_jobs"]
    assert jobs["jobs"] > 0 and sum(jobs["applied"].values()) > 0


def test_pooled_plan_checks_give_the_one_process_answer():
    """swing.check_plan with its samples on the planner pool (plan_pool.check_samples): the same GateResult -- the
    first failure in sample order (limits, gate or body, with its message), else the lowest table clearance."""
    import roplay.rally.rally_play as rp
    from roplay.rally.lowcap import LowCapStroke
    from roplay.rally.plan_pool import PlanPool
    from roplay.rally.swing import Limits, Segment, SwingPlan, check_plan
    from roplay.rally.swing_lib import SwingLibrary
    from roplay.rally.twin import RallyTwin

    tw = RallyTwin(seed=0, vel_override=1.5, stand_name="rally_stand", contact="published")
    r = tw.rally
    names = r.names
    # a stand-in library (the checks never read it; the pool's processes need one to start)
    r.swing_lib = SwingLibrary(np.zeros(3), (2, 2, 2), np.array([[1.0, 0.0, 0.0]]), names,
                               np.zeros((1, 2, 2, 2, len(names))), np.zeros((1, 2, 2, 2), bool))
    lc = LowCapStroke(r)
    q0 = rp.ready_pose(r)
    rng = np.random.default_rng(7)
    plans = []
    for k in range(10):
        q1 = {j: q0[j] + float(rng.normal(0, 0.25 + 0.1 * k)) for j in names}
        seg = Segment(0.0, 0.6, [dict(q0), q1])
        plans.append(SwingPlan(0.3, np.zeros(3), np.array([1.0, 0, 0]), 1.0, np.zeros(2), [seg], "lowcap"))
    lim = Limits(1.4, 17.4, 600.0)
    want = [check_plan(p, r, lim) for p in plans]
    pool = PlanPool(lc, 2).attach_checks(r)
    try:
        got = [check_plan(p, r, lim) for p in plans]
    finally:
        pool.close()
    assert r.check_pool is None
    assert {w.ok for w in want} == {True, False}  # both kinds exercised
    for w, g in zip(want, got):
        assert (w.ok, w.reason, w.detail) == (g.ok, g.reason, g.detail)
        assert w.table_clearance == g.table_clearance and w.net_clearance == g.net_clearance


def test_robot_path_runs_with_the_planner_pool(tmp_path, monkeypatch):
    import json
    import sys
    from pathlib import Path

    monkeypatch.setenv("ROPLAY_DATA", str(tmp_path))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import importlib

    M = importlib.import_module("play_rally_robot")
    monkeypatch.setattr(M, "DATA", tmp_path)
    M.main(["returns", "--twin", "--points", "1", "--plan-procs", "2", "--plan-budget", "0.08"])
    s = json.loads(next(tmp_path.rglob("summary.json")).read_text())
    assert s["config"]["plan_procs"] == 2 and s["lines"]["no_faults"]["ok"]
    assert s["plan_jobs"]["jobs"] > 0
