"""Rehearsal speed (12-05): the faster planner pieces give the very same numbers as the plain ones they
replaced (the rehearsal's plan, and so what the gate checks, can't change). The finger fit's own
check is in test_fingers.py; the whole-rehearsal check (verdict, clearances, path on the 12-05 looks)
is in test_a1.py's recorded-look runs."""

import mujoco
import numpy as np
import pytest

from roplay.embodiment.profile import load_profile

PROFILE = load_profile("agibot_g2_omnipicker")


@pytest.fixture(autouse=True)
def _legacy_grips(monkeypatch):
    """These goldens pin the hand-made grip families' rehearsal bit for bit (the speed-ups mustn't change it): the
    grasp search off here (roplay/motion/grasp_search.py; its own verdicts on these looks: test_grasp_search.py)."""
    monkeypatch.setenv("ROPLAY_GRASP_SEARCH", "0")


@pytest.fixture(scope="module")
def twin():
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import BinMeas, ItemMeas, TableMeas, TabletopMeas, to_scene

    meas = TabletopMeas(table=TableMeas(near_x=0.46, height=0.76), bin=BinMeas(x=0.66, y=-0.55, size=(0.25, 0.2, 0.15), z=0.76),
                        items=[ItemMeas(name="cube_0", kind="thing", shape="box", dims=[0.075, 0.075, 0.075], x=0.64,
                                        y=-0.12, yaw=0.0, mass=0.1)])
    return SimRobot(scene=to_scene(meas), sensor_noise=False)


def _brute_body_clearance(m, d, robot_prefixes, skip_prefixes, look=0.1):
    name = lambda g: m.body(m.geom_bodyid[g]).name  # noqa: E731
    coll = [g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g])
            and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE]
    mine = [g for g in coll if name(g).startswith(robot_prefixes)]
    world = [g for g in coll if not name(g).startswith(skip_prefixes)]
    best, ft = look, np.zeros(6)
    for a in mine:
        for b in world:
            best = min(best, mujoco.mj_geomDistance(m, d, a, b, look, ft))
    return float(best)


def test_body_clearance_is_the_every_pair_distance(twin):
    from roplay.motion.stance import ROBOT_BODY, body_clearance

    m = twin.m
    d = mujoco.MjData(m)
    rng = np.random.default_rng(1)
    torso = [m.joint(j).id for j in PROFILE.groups["body"]]
    base_z = m.jnt_qposadr[m.joint("base_x").id]
    near = 0
    for k in range(40):
        d.qpos[:] = twin.d.qpos
        for j in torso:  # torso leaned anywhere in its range, the base nudged toward the table
            lo, hi = m.jnt_range[j] if m.jnt_limited[j] else (-0.5, 0.5)
            d.qpos[m.jnt_qposadr[j]] = rng.uniform(lo, hi)
        d.qpos[base_z] += rng.uniform(-0.1, 0.35)
        mujoco.mj_kinematics(m, d)
        for look in (0.1, 0.03):
            a = _brute_body_clearance(m, d, ROBOT_BODY, ROBOT_BODY + ("arm_", "gripper_"), look)
            b = body_clearance(m, d, ROBOT_BODY, ROBOT_BODY + ("arm_", "gripper_"), look)
            assert a == b, (k, look, a, b)
            near += a < look
    assert near > 5  # the poses do come near the world (not only the capped answer)


def test_safety_limit_rows_are_the_row_by_row_ones(twin):
    import mink

    from roplay.motion.ik import ArmIK, _SafetyLimit

    ik = ArmIK(PROFILE, twin.m, "right")
    lim = next(x for x in ik.limits if isinstance(x, _SafetyLimit))
    rng = np.random.default_rng(2)
    for _ in range(20):
        q = ik.cfg.q.copy()
        for j in ik.joints:
            lo, hi = PROFILE.safe_range(j)
            q[ik.m.jnt_qposadr[ik.m.joint(j).id]] = rng.uniform(lo - 0.05, hi + 0.05)
        ik.cfg.update(q)
        G, h = [], []  # the old row-by-row build
        for j, lo, hi in lim.box:
            row = np.zeros(lim.nv)
            row[lim.dof[j]] = 1.0
            qj = q[lim.qadr[j]]
            G += [row, -row]
            h += [lim.gain * (hi - qj), lim.gain * (qj - lo)]
        for names, mx in lim.rules:
            qs = [q[lim.qadr[n]] for n in names]
            for signs in np.ndindex(*(2,) * len(names)):
                sg = [1.0 if s == 0 else -1.0 for s in signs]
                row = np.zeros(lim.nv)
                for n, sgn in zip(names, sg, strict=True):
                    row[lim.dof[n]] = sgn
                G.append(row)
                h.append(lim.gain * (mx - 1e-3 - sum(sgn * v for sgn, v in zip(sg, qs, strict=True))))
        c = lim.compute_qp_inequalities(ik.cfg, 0.05)
        assert isinstance(c, mink.Constraint)
        assert np.array_equal(c.G, np.array(G)) and np.array_equal(c.h, np.array(h))


def test_ik_solves_are_unchanged_by_the_shared_projector(twin):
    """Two IKs on the same model, one with the projector shared between the elbow and posture tasks
    (the default now), one recomputing it for each: the same joints, bit for bit."""
    from roplay.motion import ik as IK

    a = IK.ArmIK(PROFILE, twin.m, "right")
    b = IK.ArmIK(PROFILE, twin.m, "right")
    orig = IK._NullSpace._projector

    def fresh(self, configuration):  # no sharing: drop what the last call kept
        self.primary._null_projector = None
        return orig(self, configuration)

    a.sync(twin.d.qpos)
    b.sync(twin.d.qpos)
    p0, q0 = a.fk(frame="world")
    rng = np.random.default_rng(3)
    for k in range(4):
        p = p0 + rng.uniform(-0.12, 0.12, 3)
        ra = a.solve(p, q0, frame="world", max_iters=80)
        IK._NullSpace._projector = fresh
        try:
            rb = b.solve(p, q0, frame="world", max_iters=80)
        finally:
            IK._NullSpace._projector = orig
        assert ra.q == rb.q and ra.iters == rb.iters and ra.pos_err == rb.pos_err, k


def test_ik_with_only_the_near_collision_rows_is_bit_identical(twin):
    """The IK's collision limit hands the QP only the rows of pairs within its detection distance
    (mink gives every pair a row, the far ones h = inf): the same joints, bit for bit, on reaches that
    come near the table and the cube (the rows that do bind)."""
    import mink

    from roplay.motion import ik as IK

    a = IK.ArmIK(PROFILE, twin.m, "right")
    b = IK.ArmIK(PROFILE, twin.m, "right")
    a.sync(twin.d.qpos)
    b.sync(twin.d.qpos)
    p0, q0 = a.fk(frame="world")
    cube = twin.d.body("cube_0").xpos.copy()
    rng = np.random.default_rng(4)
    targets = [cube + [0.0, 0.0, 0.06], cube + [-0.05, 0.0, 0.0], cube + [0.0, 0.0, 0.01]]
    targets += [p0 + rng.uniform(-0.1, 0.1, 3) for _ in range(2)]
    orig = IK._CollisionLimit
    near = 0
    for k, p in enumerate(targets):
        ra = a.solve(p, q0, frame="world", max_iters=80, ignore=("cube_0",) if k == 2 else ())
        IK._CollisionLimit = mink.CollisionAvoidanceLimit  # mink's own: a row per pair
        b._ignore = None  # rebuild the limits with it
        try:
            rb = b.solve(p, q0, frame="world", max_iters=80, ignore=("cube_0",) if k == 2 else ())
        finally:
            IK._CollisionLimit = orig
            b._ignore = None
        assert ra.q == rb.q and ra.iters == rb.iters and ra.pos_err == rb.pos_err and ra.problems == rb.problems, k
        b.set_joints(rb.q)
        near += b.min_gap() < IK.COLLISION_LOOK
        b.sync(twin.d.qpos)
    assert near >= 2  # the solves did have collision rows in play



def test_ik_stops_at_its_fixed_point_with_the_same_answer(twin):
    """12-06: a natural line's solves sat at their fixed point a few mm short (steps of 1e-15 rad) for
    ~105 of their 120 shaping iterations. Stopping there (ik.STALL_STEP) gives the same joints, error,
    problems and iteration count as running them out, on a rehearse_poses-like chain of 1 cm steps."""
    from roplay.motion import ik as IK

    a = IK.ArmIK(PROFILE, twin.m, "right")
    b = IK.ArmIK(PROFILE, twin.m, "right")
    a.sync(twin.d.qpos)
    b.sync(twin.d.qpos)
    p0, q0 = a.fk(frame="world")
    seed_a = seed_b = a.arm_q()
    stalled = 0
    for k in range(1, 13):
        p = p0 + np.array([-0.01, 0.006, -0.008]) * k
        ra = a.solve(p, q0, frame="world", seed=seed_a, max_iters=120)
        orig, IK.STALL_STEP = IK.STALL_STEP, -1.0  # never stop early: every iteration runs
        try:
            rb = b.solve(p, q0, frame="world", seed=seed_b, max_iters=120)
        finally:
            IK.STALL_STEP = orig
        assert ra.iters == rb.iters and ra.ok == rb.ok and ra.problems == rb.problems, k
        assert max(abs(ra.q[j] - rb.q[j]) for j in ra.q) < 1e-9 and abs(ra.pos_err - rb.pos_err) < 1e-9, k
        stalled += ra.iters >= 120
        seed_a, seed_b = ra.q, rb.q
    assert stalled  # the chain did reach the stall the shortcut is for


def test_stationary_empty_hand_retreat_plans_home_instead_of_the_carry_search(twin, monkeypatch):
    """When neither straight way home is clear, a stationary robot's empty hand takes a planned joint
    path to the rest pose; a robot that drives (demo 2) still gets the carry search, as before."""
    from roplay.motion import cartesian, grab
    from roplay.sim.skills import SimSkills

    monkeypatch.setattr(cartesian, "rehearse_poses", lambda *a, **k: None)  # no line home
    monkeypatch.setattr(grab, "joint_reach_clear", lambda *a, **k: False)  # no straight joint move
    planned = []

    def plan(self, now, goal, loose):
        planned.append(loose)
        return [dict(now), dict(goal)]

    monkeypatch.setattr(SimSkills, "_planned_home", plan)
    for stationary, how in ((True, "planned"), (False, "carry_search")):
        sk = SimSkills(twin, stationary=stationary, arms=["right"])
        ik = sk.gp.iks["right"]
        now = dict(zip(ik.joints, twin.commanded_positions(ik.joints), strict=True))
        sk.rest = {j: v + 0.2 for j, v in now.items()}
        path, got = sk._retreat_path("right", ("cube_0", "bin"))
        assert got == how and (path is not None) == stationary
    assert planned == [("cube_0",)]  # the item just let go of doesn't count (as for the straight ways); the bin does


def test_planned_home_keeps_the_gates_unseen_space_rule(twin, monkeypatch):
    """The planned way home checks every pose against the rehearsal's unseen space (stance._unseen, the
    gate's rule, as a grip's reach does) when the planner has the keepout; without one, nothing extra."""
    from roplay.sim.skills import SimSkills

    sk = SimSkills(twin, stationary=True, arms=["right"])
    ik = sk.gp.iks["right"]
    now = dict(zip(ik.joints, twin.commanded_positions(ik.joints), strict=True))
    goal = {j: v + 0.15 for j, v in now.items()}
    assert sk.gp.keepout is None and sk._planned_home(now, goal, ()) is not None
    seen = []

    def unseen(arm, qs, qpos, q_from):
        seen.append((arm, q_from))
        return "into space the eyes didn't see"  # every pose refused: no way home this way

    sk.gp.keepout = object()
    monkeypatch.setattr(sk.gp, "_unseen", unseen)
    assert sk._planned_home(now, goal, ()) is None
    assert seen and all(a == "right" and q == now for a, q in seen)


def test_planned_home_ignores_only_what_its_told(twin):
    """jointplan's `ignore`: the default keeps every body (unchanged); an ignored item stops counting."""
    from roplay.motion import ik as IK
    from roplay.motion.jointplan import _gap

    a = IK.ArmIK(PROFILE, twin.m, "right")
    a.sync(twin.d.qpos)
    q = a.arm_q()
    assert _gap({"right": a}, q) == a.min_gap()
    assert _gap({"right": a}, q, ("cube_0",)) == a.min_gap(("cube_0",))


def _ik_targets(twin, a):
    """Reaches near the cube and the table (collision rows binding) and around the hand."""
    p0, q0 = a.fk(frame="world")
    cube = twin.d.body("cube_0").xpos.copy()
    rng = np.random.default_rng(5)
    return q0, [cube + [0.0, 0.0, 0.06], cube + [-0.05, 0.0, 0.0], cube + [0.0, 0.0, 0.01],
                cube + [0.0, 0.0, -0.03]] + [p0 + rng.uniform(-0.15, 0.15, 3) for _ in range(4)]


def test_reduced_qp_solves_as_the_whole_model_qp(twin, monkeypatch):
    """12-11 (docs/research/rehearsal_speed.md): the IK's QP over its free dofs alone (ik._solve_reduced) gives the
    whole-model QP's answers (mink.solve_ik with the frozen dofs held by equality rows) up to round-off: the same
    verdict, problems and iterations, the joints within 1e-9 rad; and a streaming step the same."""
    from roplay.motion import ik as IK

    a = IK.ArmIK(PROFILE, twin.m, "right")
    a.sync(twin.d.qpos)
    q0, targets = _ik_targets(twin, a)
    worst = 0.0
    for k, p in enumerate(targets):
        res = {}
        for mode in ("0", "1"):
            monkeypatch.setenv("ROPLAY_IK_REDUCED", mode)
            a.sync(twin.d.qpos)
            res[mode] = a.solve(p, q0, frame="world", max_iters=120, ignore=("cube_0",) if k == 2 else ())
        r0, r1 = res["0"], res["1"]
        assert (r0.ok, r0.problems, r0.iters, r0.natural) == (r1.ok, r1.problems, r1.iters, r1.natural), k
        worst = max(worst, max(abs(r0.q[j] - r1.q[j]) for j in r0.q))
    assert worst < 1e-9
    steps = {}
    for mode in ("0", "1"):
        monkeypatch.setenv("ROPLAY_IK_REDUCED", mode)
        a.sync(twin.d.qpos)
        steps[mode] = [a.step(p, q0, frame="world", dt=0.01) for p in targets[:3] for _ in range(5)]
    assert max(abs(x[j] - y[j]) for x, y in zip(steps["0"], steps["1"]) for j in x) < 1e-9


def test_near_pairs_give_the_very_rows_of_every_pair(twin):
    """The reduced QP's collision rows with the pairs the motion bound leaves out (ik._CollisionLimit._near_pairs)
    are those of every pair mink's broadphase keeps, bit for bit, along a walk of small and big arm moves and a
    re-sync to another scene state (the bound is exact: it only drops pairs that can only measure distmax)."""
    from roplay.motion import ik as IK

    a = IK.ArmIK(PROFILE, twin.m, "right")
    a.sync(twin.d.qpos)
    lims = a._collision_limit(("cube_0",))
    assert len(lims) == 3  # world, self, the item vs the non-pad gripper parts
    rng = np.random.default_rng(6)
    q = a.arm_q()
    rows = 0
    for k in range(120):
        big = k % 17 == 0
        q = {j: float(np.clip(v + rng.normal(0.0, 0.3 if big else 0.01), *PROFILE.safe_range(j))) for j, v in q.items()}
        if k == 60:
            qp = np.array(twin.d.qpos)
            qp[twin.m.jnt_qposadr[int(twin.m.body("cube_0").jntadr[0])]] += 0.02
            a.sync(qp)  # the item moved: the B side of the bound
        a.set_joints(q)
        for lim in lims:
            IK._NEAR_ON = True
            try:
                G1, h1 = lim.rows_free(a.cfg, a._fi)
            finally:
                IK._NEAR_ON = False
            try:
                G0, h0 = lim.rows_free(a.cfg, a._fi)
            finally:
                IK._NEAR_ON = True
            assert (G0 is None) == (G1 is None), k
            if G0 is not None:
                assert np.array_equal(G0, G1) and np.array_equal(h0, h1), k
                rows += len(G0)
    assert rows > 50  # rows were in play


def test_line_reach_takes_the_planners_line(twin, monkeypatch):
    """grab.line_reach: the same line asked again from a start within LINE_REUSE_TOL (the grab from the commanded
    joints after the planner's dry run from the read ones), everything else equal, is the first answer, not a second
    solve; another scene state, target or a start further off is solved again."""
    from roplay.motion import grab as G
    from roplay.motion import ik as IK

    calls = []
    real = G._line_reach

    def counted(*a, **kw):
        calls.append(1)
        return real(*a, **kw)

    monkeypatch.setattr(G, "_line_reach", counted)
    ik = IK.ArmIK(PROFILE, twin.m, "right")
    qpos = np.array(twin.d.qpos)
    ik.sync(qpos)
    q_from = ik.arm_q()
    target = twin.d.body("cube_0").xpos + np.array([-0.05, 0.0, 0.15])
    pre = ik.solve(target, None, frame="world")
    assert pre.ok
    q0 = ik.fk(pre.q, frame="world")[1]
    ik.sync(qpos)
    a1 = G.line_reach(ik, q_from, target, q0, pre.q, qpos)
    a2 = G.line_reach(ik, {j: v + 5e-10 for j, v in q_from.items()}, target, q0, pre.q, qpos)
    assert len(calls) == 1 and a1 == a2  # (a line that fails is remembered as such too)
    G.line_reach(ik, {j: v + 1e-4 for j, v in q_from.items()}, target, q0, pre.q, qpos)
    qpos2 = qpos.copy()
    qpos2[twin.m.jnt_qposadr[int(twin.m.body("cube_0").jntadr[0])]] += 0.01
    G.line_reach(ik, q_from, target, q0, pre.q, qpos2)
    G.line_reach(ik, q_from, target + [0.0, 0.01, 0.0], q0, pre.q, qpos)
    assert len(calls) == 4


def test_timing_config_is_read_once_per_change(tmp_path, monkeypatch):
    """timing._config: the file parsed once per change (it was parsed on every move, ~250 times a rehearsal),
    the env overrides still applied on each call, and a caller's edits never reach the next caller."""
    import os

    from roplay.motion import timing

    f = tmp_path / "motion_timing.yaml"
    f.write_text("vel_margin: 0.9\nspeed_scale: 1.0\n")
    monkeypatch.setattr(timing, "CONFIG", f)
    monkeypatch.delenv("ROPLAY_SPEED_SCALE", raising=False)
    c = timing._config()
    assert c["vel_margin"] == 0.9
    c["vel_margin"] = 0.1
    assert timing._config()["vel_margin"] == 0.9
    monkeypatch.setenv("ROPLAY_SPEED_SCALE", "0.5")
    assert timing._config()["speed_scale"] == 0.5
    f.write_text("vel_margin: 0.8\nspeed_scale: 1.0\n")
    os.utime(f, ns=(1, 10 ** 18))  # (a different mtime, whatever the clock's resolution)
    assert timing._config()["vel_margin"] == 0.8


GOLDEN = "rehearsal_1205_golden.json"
# look -> (scene, item, start joints: a file in the look's folder, None = the look's own view joints,
# "snap" = the 11-30 snapshot pose test_a1 / test_lift_probe start from; arm; lift probe on)
LOOKS = {"cube_1205/right": ("cube_1205/scene.yaml", "obj_4", None, "right", False),
         "cube_right_1641/right": ("cube_right_1641/scene.yaml", "obj_2", "cube_right_1641/start_joints.json", "right", False),
         "cube_left_1446/left": ("cube_left_1305/scene_mirror_1446.yaml", "obj_4", "cube_left_1305/start_joints.json", "left", False),
         # the cube from the snapshot pose: the empty hand's way home after the drop is the stationary planned
         # one (the straight ways are refused: the resting left gripper's camera is 22.9 mm from a seen obstacle)
         "cube_1205_snap/right": ("cube_1205/scene.yaml", "obj_4", "snap", "right", False),
         # ... with the lift probe: side25@f2~ slips under the fitted contact, the put-back, the planned way
         # home (the carry search took arm_r_link5 20 mm into unseen space there), the retry holds with f2^7~
         "cube_1205_snap_probe/right": ("cube_1205/scene.yaml", "obj_4", "snap", "right", True)}


def _drop_stage_gap(got):
    """12-15 (rehearsal gap by phase): each stage's clearance now also says the gap it was held to (need_m). These
    looks rehearse at the near cap, where no stage's gap is widened -- each kind (world, self, unseen) keeps one gap
    over every stage, checked here -- and the rest of the receipt must be exactly the golden one."""
    for k in ("min_world_m", "min_self_m", "min_unseen_m"):
        needs = {st.pop("need_m") for st in (got.get(k) or {}).values() if isinstance(st, dict) and "need_m" in st}
        assert len(needs) <= 1, (k, needs)
    return got


@pytest.mark.slow
@pytest.mark.parametrize("look", list(LOOKS))
def test_recorded_looks_rehearse_exactly_as_before(look, monkeypatch):
    """The robot-day 12-05 looks rehearse exactly as before the speed-up: the same verdict, grip, drop
    spot, gate verdict and per-stage smallest clearances (world, self, unseen), the same violations,
    physics steps and gate checks, and the same recorded path (stages, samples, last pose). The numbers
    are the pre-speed-up rehearsal's (fixtures/rehearsal_1205_golden.json, made on this Mac); the
    snapshot-pose looks were added after it (with the fitted grip contact and the planned way home)."""
    import json
    import os
    from pathlib import Path

    from roplay.sim.rehearse import rehearse_grips
    from roplay.sim.tabletop import load
    from tests.test_a1 import _snap_joints

    root = Path(__file__).resolve().parents[1]
    a1 = root / "data" / "robot" / "a1"
    sf, item, jf, arm, probe = LOOKS[look]
    monkeypatch.setenv("ROPLAY_LIFT_PROBE", "on" if probe else "off")
    monkeypatch.setenv("ROPLAY_REHEARSAL_PAR", "0")  # (one after another: every way home is seen by the hook below;
    # test_recorded_looks_rehearse_the_same_with_workers checks the same looks with the workers on)
    meas = load(a1 / sf)
    joints = (_snap_joints() if jf == "snap" else json.loads((a1 / jf).read_text()) if jf
              else dict(meas.views[0].joints))
    from roplay.sim.skills import SimSkills

    hows, real_path = [], SimSkills._retreat_path

    def retreat_path(self, *a, **kw):  # (every way home the empty hand was given, in order)
        path, how = real_path(self, *a, **kw)
        hows.append(how)
        return path, how

    monkeypatch.setattr(SimSkills, "_retreat_path", retreat_path)
    out = rehearse_grips(meas, item, joints, arms=[arm], record=True, prior=False)
    c = out.get("clearance") or {}
    tr = out.get("traj") or {}
    got = {"ok": out.get("ok"), "why": out.get("why"), "hits": out.get("hits"),
           "grip": ((out.get("pick") or {}).get("data") or {}).get("grip"),
           "drop": ((out.get("drop") or {}).get("data") or {}).get("spot"), "tries": out.get("tries"),
           "min_world_m": c.get("min_world_m"), "min_self_m": c.get("min_self_m"),
           "min_unseen_m": c.get("min_unseen_m"), "violations": c.get("violations"), "steps": c.get("steps"),
           "checks": c.get("checks"), "t_sim_s": out.get("t_sim_s"), "traj_len": len(tr.get("t") or []),
           "traj_q_end": (tr.get("q") or [[None]])[-1], "stages": tr.get("stages")}
    if jf == "snap":  # (what these looks are for: the way home they took, and every grip tried)
        got["retreat_how"] = hows
        got["grips_tried"] = [[g.get("grip"), g.get("result")] for g in out.get("grips") or []]
    got = _drop_stage_gap(json.loads(json.dumps(got, default=str)))
    path = root / "tests" / "fixtures" / GOLDEN
    gold = json.loads(path.read_text())
    if os.environ.get("ROPLAY_REGEN_GOLDEN"):
        gold[look] = got
        path.write_text(json.dumps(gold, indent=1))
    assert got == gold[look]


@pytest.mark.slow
@pytest.mark.parametrize("look", list(LOOKS))
def test_recorded_looks_rehearse_the_same_with_workers(look, monkeypatch):
    """12-07 (docs/research/rehearsal_speed.md): with the planner's shortlist and rehearse_grips' next tries worked
    out ahead in worker processes (roplay.sim.rehearse_par), the recorded looks rehearse exactly as the golden
    fixture says (everything but the ways home, which a hook in this process can't see in a worker), and no worker
    is left behind."""
    import json
    from pathlib import Path

    from roplay.sim import rehearse_par
    from roplay.sim.rehearse import rehearse_grips
    from roplay.sim.tabletop import load
    from tests.test_a1 import _snap_joints

    root = Path(__file__).resolve().parents[1]
    a1 = root / "data" / "robot" / "a1"
    sf, item, jf, arm, probe = LOOKS[look]
    monkeypatch.setenv("ROPLAY_LIFT_PROBE", "on" if probe else "off")
    monkeypatch.setenv("ROPLAY_REHEARSAL_PAR", "2")
    meas = load(a1 / sf)
    joints = (_snap_joints() if jf == "snap" else json.loads((a1 / jf).read_text()) if jf
              else dict(meas.views[0].joints))
    forks = rehearse_par.STATS["forks"]
    out = rehearse_grips(meas, item, joints, arms=[arm], record=True, prior=False)
    assert rehearse_par.live() == []
    c = out.get("clearance") or {}
    tr = out.get("traj") or {}
    got = {"ok": out.get("ok"), "why": out.get("why"), "hits": out.get("hits"),
           "grip": ((out.get("pick") or {}).get("data") or {}).get("grip"),
           "drop": ((out.get("drop") or {}).get("data") or {}).get("spot"), "tries": out.get("tries"),
           "min_world_m": c.get("min_world_m"), "min_self_m": c.get("min_self_m"),
           "min_unseen_m": c.get("min_unseen_m"), "violations": c.get("violations"), "steps": c.get("steps"),
           "checks": c.get("checks"), "t_sim_s": out.get("t_sim_s"), "traj_len": len(tr.get("t") or []),
           "traj_q_end": (tr.get("q") or [[None]])[-1], "stages": tr.get("stages")}
    if jf == "snap":
        got["grips_tried"] = [[g.get("grip"), g.get("result")] for g in out.get("grips") or []]
    got = _drop_stage_gap(json.loads(json.dumps(got, default=str)))
    gold = {k: v for k, v in json.loads((root / "tests" / "fixtures" / GOLDEN).read_text())[look].items()
            if k != "retreat_how"}
    assert got == gold
    if len(out["tries"]) > 1:
        assert rehearse_par.STATS["forks"] > forks  # (the workers did run)


def _square(x):
    return x * x


def test_ordered_gives_each_answer_in_order_and_leaves_no_worker(monkeypatch):
    """rehearse_par.ordered: fn(item) in order whether worked out here or ahead in a worker; stopping early
    kills the workers still busy; a worker that dies has its item worked out here; 0 workers: no fork."""
    import os

    from roplay.sim import rehearse_par

    monkeypatch.setenv("ROPLAY_REHEARSAL_PAR", "2")
    assert list(rehearse_par.ordered(_square, range(7))) == [x * x for x in range(7)]
    assert rehearse_par.live() == []
    gen = rehearse_par.ordered(_square, range(7))
    assert next(gen) == 0 and next(gen) == 1
    gen.close()
    assert rehearse_par.live() == []
    me = os.getpid()

    def dies_in_a_worker(x):
        if os.getpid() != me:
            os._exit(3)
        return -x

    assert list(rehearse_par.ordered(dies_in_a_worker, range(4))) == [0, -1, -2, -3]
    assert rehearse_par.live() == []
    monkeypatch.setenv("ROPLAY_REHEARSAL_PAR", "0")
    forks = rehearse_par.STATS["forks"]
    assert list(rehearse_par.ordered(_square, range(5))) == [x * x for x in range(5)]
    assert rehearse_par.STATS["forks"] == forks


def test_speculative_tries_are_the_sequential_ones(monkeypatch):
    """rehearse_grips with the next try started early gives the very tries of one after another, also when a try
    ends on another grip than it first planned (its successor's early start is then thrown away)."""
    from roplay.sim import rehearse as R
    from roplay.sim import rehearse_par

    def fake(meas, item, joints=None, avoid=(), stop_early=False, on_plan=None, memo=None, **kw):
        avoid = list(avoid)
        fams = [f for f in ("side25@f0", "side25@f1", "top@f0", "side50@f0") if f not in avoid]
        planned = f"r:{fams[0]}" if fams else None
        if on_plan is not None and planned:
            on_plan(planned)
        # the second try re-plans and ends on its second choice (as the pick's `_again` / a put-back can)
        final = f"r:{fams[1]}" if len(avoid) == 1 and len(fams) > 1 else planned
        ok = final == "r:side25@f1" and len(avoid) == 2
        return {"ok": ok, "why": "done" if ok else f"refused avoiding {avoid}",
                "pick": {"data": {"grip": final}} if final else None, "stop_early": stop_early}

    monkeypatch.setattr(R, "rehearse", fake)
    runs = {}
    for par in ("0", "2"):
        monkeypatch.setenv("ROPLAY_REHEARSAL_PAR", par)
        out = R.rehearse_grips(None, "obj", {}, tries=4)
        runs[par] = (out["tries"], out["ok"], out["pick"], out["stop_early"])
        assert rehearse_par.live() == []
    assert runs["0"] == runs["2"]
    assert [t["grip"] for t in runs["0"][0]] == ["r:side25@f0", "r:top@f0", "r:side25@f1"] and runs["0"][1]
