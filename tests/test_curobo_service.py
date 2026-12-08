"""The cuRobo planner service's client side (roplay.sim.curobo_service) and the split rehearsal's fallback
(roplay.sim.split: a planner's leg on trial through the gate). None of this needs CUDA or cuRobo: the
service is replaced by fakes; the one GPU test skips cleanly when cuRobo or a GPU is absent."""

import os
import shutil
import socket
import threading

import mujoco
import numpy as np
import pytest

from roplay.embodiment.profile import load_profile

PROFILE = load_profile("agibot_g2_omnipicker")


@pytest.fixture(scope="module")
def twin():
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import BinMeas, ItemMeas, TableMeas, TabletopMeas, to_scene

    meas = TabletopMeas(table=TableMeas(near_x=0.46, height=0.76), bin=BinMeas(x=0.66, y=-0.55, size=(0.25, 0.2, 0.15), z=0.76),
                        items=[ItemMeas(name="cube_0", kind="thing", shape="box", dims=[0.075, 0.075, 0.075], x=0.64,
                                        y=-0.12, yaw=0.0, mass=0.1)])
    return SimRobot(scene=to_scene(meas), sensor_noise=False)


def _poses(twin, n, seed, spread=0.5):
    m = twin.m
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        q = {}
        for j in PROFILE.arms["right"].joints:
            lo, hi = PROFILE.safe_range(j)
            q[j] = float(np.clip(twin.d.qpos[m.jnt_qposadr[m.joint(j).id]] + rng.uniform(-spread, spread), lo, hi))
        out.append(q)
    return out


# --- the gate's trial check -----------------------------------------------------------------------------------
def _report_without_timing(gate):
    return {k: v for k, v in gate.report().items() if k != "cost_s"}


def test_a_refused_trial_leaves_the_gate_as_if_it_never_happened(twin):
    """TrajectoryGate.snapshot / restore: a leg checked and then undone leaves the gate's report, verdict,
    books and unseen-space cache exactly as before; the next leg's check is the same as without it."""
    from roplay.sim.gate_traj import TrajectoryGate

    m = twin.m
    a = TrajectoryGate(m, item="cube_0", start_qpos=twin.d.qpos)
    b = TrajectoryGate(m, item="cube_0", start_qpos=twin.d.qpos)
    good = [(0.01 * k, q, "discard:retreat:cube_0") for k, q in enumerate(_poses(twin, 10, 1, 0.05))]
    bad = [(0.01 * k, q, "discard:retreat:cube_0") for k, q in enumerate(_poses(twin, 40, 2, 1.2))]
    snap = a.snapshot()
    chk = a.check_leg(twin.d.qpos, bad)
    assert not chk["ok"]  # (the wide poses do hit something: the trial is refused)
    a.restore(snap)
    ra = a.check_leg(twin.d.qpos, good)
    rb = b.check_leg(twin.d.qpos, good)
    assert ra == rb

    assert _report_without_timing(a) == _report_without_timing(b) and a.ok == b.ok and a.n_samples == b.n_samples


class _Planner:
    """A planner returning a given leg; fallback on; records what the run told it."""

    fallback = True

    def __init__(self, make):
        self.make, self.seen, self.bound = make, [], 0

    def bind(self, sr):
        self.bound += 1

    def __call__(self, leg):
        return self.make(leg)

    def judged(self, leg):
        self.seen.append((leg.stage, leg.source, leg.check.get("ok"), leg.alt is not None))


def _split_run(twin, planner):
    from roplay.sim.gate import ClearanceGate
    from roplay.sim.split import FreeLeg, SplitRun

    class Sk:
        activity, held = "", None

    gate = ClearanceGate(twin, item="cube_0")
    gate.check(clear=True)
    sr = SplitRun(twin, Sk(), gate, planner=planner)
    q0 = {j: float(twin.d.qpos[twin.m.jnt_qposadr[twin.m.joint(j).id]]) for j in PROFILE.joints}
    q1 = {**q0, **_poses(twin, 1, 3, 0.1)[0]}
    T = np.linspace(0, 1, 30)
    skills = [(float(t), {j: q0[j] + t * (q1[j] - q0[j]) for j in q0}, "discard:retreat:cube_0") for t in T]
    leg = FreeLeg("discard:retreat", 0.0, twin.d.qpos.copy(), None, {"grasp_seen": True, "released": True}, list(skills))
    return sr, leg, q0, q1


def test_the_skills_leg_stands_in_when_the_gate_refuses_the_planners(twin):
    """SplitRun with a fallback planner: a planner leg that ends where the skills' does but swings through
    the table is refused, undone, and the skills' own leg is checked: the run's verdict is the skills' leg's,
    as with no planner at all."""
    from roplay.sim.gate import ClearanceGate
    from roplay.sim.gate_traj import TrajectoryGate

    def swing(leg):  # out through the table and back, same ends
        q0, q1 = leg.q_start(), leg.q_end()
        out = []
        for k, t in enumerate(np.linspace(0, 1, 60)):
            q = {j: q0[j] + t * (q1[j] - q0[j]) for j in q0}
            q["idx62_arm_r_joint2"] += 1.4 * np.sin(np.pi * t)
            q["idx64_arm_r_joint4"] -= 1.2 * np.sin(np.pi * t)
            out.append((0.02 * k, q, "discard:retreat:cube_0"))
        return out

    p = _Planner(swing)
    sr, leg, q0, q1 = _split_run(twin, p)
    assert p.bound == 1 and sr.fallback
    sr.leg = leg
    sr._end_leg()
    assert leg.source.startswith("skills") and leg.alt is not None and leg.alt["violations"]
    assert p.seen == [("discard:retreat", leg.source, True, True)]
    # the same leg with no planner: the same verdict and books
    g2 = ClearanceGate(twin, item="cube_0")
    g2.check(clear=True)
    ref = TrajectoryGate(gate=g2).check_leg(leg.qpos0, leg.samples, phase=leg.phase)
    assert leg.check == ref and _report_without_timing(sr.gate) == _report_without_timing(g2)


def test_a_planner_leg_the_gate_passes_is_used(twin):
    def straight(leg):  # the skills' own path, resampled at 10 ms: passes as theirs does
        q0, q1 = leg.q_start(), leg.q_end()
        return [(0.01 * k, {j: q0[j] + t * (q1[j] - q0[j]) for j in q0}, "discard:retreat:cube_0")
                for k, t in enumerate(np.linspace(0, 1, 101))]

    p = _Planner(straight)
    sr, leg, q0, q1 = _split_run(twin, p)
    sr.leg = leg
    sr._end_leg()
    assert leg.source == "planner" and leg.check["ok"] and len(leg.samples) == 101 and leg.alt is None
    assert sr.cost["trial_check_s"] > 0


def test_split_without_a_fallback_planner_is_as_before(twin):
    """A planner without `fallback` (the export's capture hook): its leg is what the gate judges, as before."""
    from roplay.sim.gate import ClearanceGate
    from roplay.sim.split import SplitRun

    class Sk:
        activity, held = "", None

    gate = ClearanceGate(twin, item="cube_0")
    sr = SplitRun(twin, Sk(), gate, planner=lambda leg: None)
    assert not sr.fallback


# --- the request the client builds ---------------------------------------------------------------------------
def test_leg_world_is_the_gates_world_in_the_arm_base_frame(twin):
    """leg_world: the table / bin / items land where the twin has them, seen from arm_base_link; the item
    being reached for is shrunk (its own name), left out when held; the other arm, torso and head are
    eroded hulls; nothing of the planned arm is in it."""
    from roplay.sim.curobo_service import leg_world

    m = twin.m
    d = mujoco.MjData(m)
    d.qpos[:] = twin.d.qpos
    mujoco.mj_kinematics(m, d)
    meshes = {}
    w, Tbw, note = leg_world(m, d, "right", "cube_0", "reach", 0.02, 0.012, meshes)
    ab = d.body("arm_base_link")
    cube = m.body("cube_0").id
    g = next(g for g in range(m.ngeom) if m.geom_bodyid[g] == cube)
    want = ab.xmat.reshape(3, 3).T @ (d.geom_xpos[g] - ab.xpos)
    name = f"cube_0_g{g}@shrunk"
    assert np.allclose(w["cuboid"][name]["pose"][:3], want, atol=1e-6)
    assert max(w["cuboid"][name]["dims"]) < 0.075 - 0.02  # shrunk by 2 * 20 / sqrt(3) mm per axis
    assert np.allclose(Tbw @ np.r_[d.geom_xpos[g], 1.0], np.r_[want, 1.0])
    names = [n for objs in w.values() for n in objs]
    assert not any("arm_r_" in n or "gripper_r_" in n for n in names)
    assert any(n.startswith("robot_arm_l_") or n.startswith("robot_gripper_l_") for n in names)
    assert any(n.startswith("robot_body_link") for n in names) and note["locked_meshes"] > 5
    assert all(v["key"] in meshes for v in w["mesh"].values())
    w2, _, _ = leg_world(m, d, "right", "cube_0", "held", 0.02, 0.012, {})
    assert not any(n.startswith("cube_0_") for objs in w2.values() for n in objs)
    w3, _, _ = leg_world(m, d, "right", "cube_0", "keep", 0.02, 0.012, {})
    assert w3["cuboid"][f"cube_0_g{g}"]["dims"] == pytest.approx([0.075] * 3, abs=1e-6)


def test_finger_link_moves_follow_the_linkage(twin):
    """The service moves the finger links' spheres by T_ref^-1 T_actual (both in the hand's frame): at the
    open command it's the identity; closed, a fingertip moves, the hand's own base doesn't."""
    from roplay.sim.curobo_service import finger_link_T, finger_q

    m = twin.m
    ref = finger_link_T(m, PROFILE, "right", finger_q(m, PROFILE, "right"))
    shut = finger_link_T(m, PROFILE, "right", finger_q(m, PROFILE, "right", -0.2))
    assert np.allclose(ref["gripper_r_base_link"], shut["gripper_r_base_link"])
    tip = np.linalg.inv(ref["gripper_r_outer_link4"]) @ shut["gripper_r_outer_link4"]
    assert np.linalg.norm(tip[:3, 3]) > 0.005


def test_held_spheres_fit_the_slots_and_still_cover_the_item():
    """A big held item: the cover cells grow until the spheres fit the attached slots; every point of the
    item stays within the gap of a sphere."""
    from roplay.sim.curobo_export import _quat_mat, _T_of
    from roplay.sim.curobo_service import held_spheres

    held = {"pose_in_link": [0.2, 0.0, 0.0, 1, 0, 0, 0],
            "geoms": [{"type": "box", "size": [0.09, 0.07, 0.06], "pose_in_item": [0, 0, 0, 1, 0, 0, 0]}]}
    S, cell = held_spheres(held, 0.02, 0.035, 64)
    assert len(S) <= 64 and cell > 0.035
    T = _T_of(held["pose_in_link"][:3], _quat_mat(held["pose_in_link"][3:]))
    rng = np.random.default_rng(0)
    P = rng.uniform(-1, 1, (4000, 3)) * [0.09, 0.07, 0.06]
    P = np.vstack([P, np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * [0.09, 0.07, 0.06]])
    Q = P @ T[:3, :3].T + T[:3, 3]
    C, R = np.array([s["center"] for s in S]), np.array([s["radius"] for s in S])
    assert ((np.linalg.norm(Q[:, None] - C[None], axis=2) - R).min(1)).max() <= 0.02 + 1e-6


def test_blend_end_puts_the_plan_on_its_ends():
    from roplay.sim.curobo_service import _blend_end

    Q = np.linspace(0, 1, 200)[:, None] * np.ones((1, 7))
    Q[0] += 1e-4
    Q[-1] -= 3e-3
    out = _blend_end(Q, np.zeros(7), np.ones(7))
    assert np.allclose(out[0], 0) and np.allclose(out[-1], 1)
    assert np.abs(np.diff(out, axis=0)).max() < np.abs(np.diff(Q[1:-1], axis=0)).max() + 3e-3 / 50 + 1e-9


# --- the wire and the client --------------------------------------------------------------------------------
def test_the_wire_round_trips_and_the_client_resends_what_the_service_lacks(tmp_path):
    """A fake service on a Unix socket: the client sends put (meshes, the voxel grid) before its first plan,
    re-sends them when the service says they're missing, and returns None (fallback) with no service."""
    from roplay.sim.curobo_service import Client, recv_msg, send_msg

    import tempfile
    short = tempfile.mkdtemp(prefix="rc", dir="/tmp")  # AF_UNIX paths max ~104 bytes on macOS; pytest's tmp_path is longer
    path = os.path.join(short, "s.sock")
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(path)
    srv.listen(1)
    got = []

    def run():
        conn, _ = srv.accept()
        with conn:
            have = set()
            while True:
                msg = recv_msg(conn)
                if msg is None:
                    return
                got.append(msg["op"])
                if msg["op"] == "put":
                    have |= set(msg["mesh"])
                    send_msg(conn, {"ok": True})
                elif msg["op"] == "plan":
                    need = [k for k in msg["leg"]["world"]["mesh"].values() if k["key"] not in have]
                    if need:
                        send_msg(conn, {"ok": False, "missing": {"mesh": [k["key"] for k in need]}})
                    else:
                        send_msg(conn, {"ok": True, "q": [[0.0] * 7, [1.0] * 7], "joint_names": list("abcdefg")})
                    have.clear()  # (as if it restarted: the next plan finds its cache empty)

    th = threading.Thread(target=run, daemon=True)
    th.start()
    from roplay.sim.curobo_service import CuroboLegs

    c = Client(path, timeout_s=5)
    legs = CuroboLegs(c)
    legs.keepout = None
    req = {"world": {"mesh": {"x": {"key": "k1", "pose": [0] * 7}}}, "voxel": None}
    meshes = {"k1": (np.zeros((4, 3)), np.array([[0, 1, 2], [0, 2, 3]]))}
    r1 = legs._send_plan(req, meshes)
    assert r1["ok"] and got == ["put", "plan"]
    r2 = legs._send_plan(req, meshes)  # the client thinks k1 is there; the service doesn't: put again
    assert r2["ok"] and got == ["put", "plan", "plan", "put", "plan"]
    c.close()
    th.join(timeout=5)
    srv.close()
    assert Client(os.path.join(short, "none.sock")).send({"op": "ping"}) is None
    shutil.rmtree(short, ignore_errors=True)


def test_no_service_means_every_leg_is_todays(twin):
    """CuroboLegs with nothing listening: each leg is asked, gets None (fallback), and says why."""
    from roplay.sim.curobo_service import Client, CuroboLegs

    legs = CuroboLegs(Client("/nonexistent/roplay_curobo.sock"))
    sr, leg, q0, q1 = _split_run(twin, legs)
    sr.leg = leg
    sr._end_leg()
    assert leg.source == "skills" and legs.records[-1]["curobo"].startswith("no service")
    assert legs.records[-1]["used"] == "today" and legs.records[-1]["gate_ok"] == leg.check["ok"]


def test_a_plan_the_servo_would_refuse_goes_to_todays_leg(twin):
    """A cuRobo plan with a sample outside a joint's safe range (or breaking the wrist rule) is not handed to
    the gate: the servo's position check refuses it first and the skills' leg is used."""
    from roplay.sim.curobo_service import CuroboLegs

    class Fake(CuroboLegs):
        def _send_plan(self, req, meshes):
            s, g = np.array(req["start"]), np.array(req["goal"])
            Q = np.linspace(0, 1, 50)[:, None] * (g - s) + s
            j = 0
            hi = PROFILE.safe_range(PROFILE.arms["right"].joints[j])[1]
            Q[25, j] = hi + 0.05
            return {"ok": True, "q": Q.tolist(), "joint_names": list(PROFILE.arms["right"].joints), "dt": 0.01}

    legs = Fake(client=object())
    sr, leg, q0, q1 = _split_run(twin, legs)
    sr.leg = leg
    sr._end_leg()
    assert legs.records[-1]["curobo"].startswith("servo rule broken at sample 25")
    assert leg.source == "skills" and legs.records[-1]["used"] == "today"


def test_curobo_plans_a_free_leg_on_the_gpu():
    """With cuRobo and a GPU: the service's backend plans a short joint move in the warm-up world."""
    pytest.importorskip("curobo")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from roplay.sim.curobo_service import Backend, ServiceCfg

    from roplay.sim.curobo_service import FINE

    be = Backend(ServiceCfg(), arms=["right"], log=lambda *a: None)
    assert f"right{FINE}" in be.planners  # (the fine-fingertip retry planner)
    p = be.planners["right"]
    start = [sum(PROFILE.safe_range(j)) / 2 for j in PROFILE.arms["right"].joints]
    goal = list(start)
    goal[3] += 0.2
    ok, q, ms, info = p.plan(start, goal)
    assert ok and len(q) > 2
    # the whole request path: a world far from the arm, no voxel grid, no held item
    req = {"arm": "right", "start": start, "goal": goal, "fingers": {}, "held": None, "voxel": None,
           "world": {"cuboid": {"box": {"dims": [0.1, 0.1, 0.1], "pose": [3.0, 0.0, 0.0, 1, 0, 0, 0]}}}}
    out = be.plan(req)
    assert out["ok"] and out["planner"] == "right" and len(out["q"][0]) == len(out["joint_names"])
