"""Offline, the twin only: what command lookahead (roplay/runtime/g2/arm_lookahead.py) does to the arm's tracking
of its plan, on the twin with the real arm's fitted response (docs/research/arm_lookahead.md). No robot.

    .venv/bin/python scripts/analysis/arm_lookahead_twin.py [--out docs/research/arm_lookahead_twin.json] [--no-pick]

Two arms, both fed the same command streams (100 Hz):
- "twin": the MuJoCo hardware twin (SimRobot.use_measured_arm_response(): the per-joint dead time + controller D
  term fitted on the real arm's records, g2_model.ARM_RESPONSE_MEASURED), with a study cap (a stub governor:
  SimRobot's own per-tick speed rule at that cap; no link limit, CLEAR);
- "so": the 12-08 dead-time + second-order fits of right joints 1 / 2 / 4 (arm_lag_fit.py --resp), linear.

Scenarios, each without and with lookahead (ROPLAY_LOOKAHEAD=1: one shared 78 ms lead):
1. the stop test's swing (stop_test.py: joints 1 + 4, +-0.15 rad, peak 5/6 of the cap; with --lookahead the
   lead warps in over 2 s after the 1 s ease-in), steady part;
2. planned moves: the live4 rehearsal's reach and carry (right arm, 7 joints) re-timed at the cap
   (timing.time_path, accel 2 x cap rad/s^2), lookahead from timing.lookahead's advance (a pre-roll);
3. (unless --no-pick) one whole real pick replay on twin hardware at the real 0.3 cap: RealG2 (the real
   streaming path, tube on, the rehearsal's own reach / carry / retreat replayed) over the hardware twin,
   lookahead off vs on.
Per run: the arm vs the plan at the same tick (time-indexed, worst joint: max / rms), the arm vs the command
sent, the arm's distance from the planned PATH (nearest planned pose, worst joint: what the nearest-pose tube
measures), and for moves the overshoot past the goal and the time to arrive within 2 mrad after the plan's end.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import types
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

from roplay.embodiment.profile import load_profile  # noqa: E402
from roplay.runtime.g2 import arm_lookahead as LA  # noqa: E402

PROFILE = load_profile("agibot_g2_omnipicker")
RIGHT = PROFILE.arms["right"].joints
J1, J2, J4 = RIGHT[0], RIGHT[1], RIGHT[3]
CAPS = (0.3, 0.75, 1.0, 1.5, 2.0)
SCENE_DIR = ROOT / "data" / "robot" / "a1" / "live4"
SNAP = ROOT / "data" / "robot" / "snap_1130" / "pose_tf.json"
DT = 0.01
# 12-08 dead time + second-order fits (arm_lag_fit.py --resp arm_resp_20261208.npz): (wn rad/s, zeta, dead s)
SO_FIT = {J1: (25.52, 0.655, 0.0258), J2: (26.52, 0.650, 0.0315), J4: (48.65, 0.653, 0.0502)}
SO_STOPS = (18.0, 0.60, 0.010)  # the shared fit to the 12-08 stop tests' lags (0.25-1.67 rad/s)


class StudyCap:
    """A governor stub: SimRobot's per-tick speed rule at the study's cap, no link limit (CLEAR)."""

    link_limit = None

    def __init__(self, cap: float):
        self.cap = cap

    def limit_at(self, t):
        return self.cap

    def update(self, t):
        pass


def start_joints():
    j = json.loads(SNAP.read_text())["joints"]
    return {k: v for k, v in j.items() if "_arm_" in k or "_body_" in k or "_head_" in k}


def hw_twin(cap: float, scene=None, joints=None):
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import load, to_scene

    # twin-only: the study cap as this simulated arm's CLEAR cap (as roplay/rally/twin.py's clear_cap); the
    # stub governor asks for it every tick, so SimRobot's own speed rule runs at it
    prof = PROFILE.model_copy(update={"control": PROFILE.control.model_copy(
        update={"max_joint_vel_clear_rad_s": max(cap, PROFILE.control.max_joint_vel_rad_s)})})
    hw = SimRobot(scene=scene or to_scene(load(SCENE_DIR / "scene.yaml")), start_joints=joints or start_joints(),
                  sensor_noise=False, profile=prof)
    hw.use_measured_arm_response()
    hw.speed_cap = StudyCap(cap)
    return hw


def so_response(C, names, fit=None):
    """The linear fits' joints answering the command stream C ((N, J) at DT)."""
    import arm_lag_fit as F

    t = np.arange(len(C)) * DT
    out = np.empty_like(C)
    for j, n in enumerate(names):
        p = fit or SO_FIT.get(n, SO_FIT[J1])
        out[:, j] = F.sim(t, C[:, j], C[0, j], "so", list(p))
    return out


def twin_response(hw, names, C, hold=0):
    out = []
    for i in range(len(C) + hold):
        hw.servo(names, [float(v) for v in C[min(i, len(C) - 1)]])
        out.append(hw.joint_positions(names))
    hw.end_servo()
    return np.array(out)


def path_dist(Qm, P):
    """Per measured pose: the distance (rad, worst joint) to the nearest planned pose (P densified to 1 mrad)."""
    dense = [P[0]]
    for a, b in zip(P[:-1], P[1:]):
        k = max(1, int(np.ceil(np.abs(b - a).max() / 1e-3)))
        dense += [a + (b - a) * s for s in np.arange(1, k + 1) / k]
    D = np.array(dense)
    return np.array([np.abs(D - q).max(axis=1).min() for q in Qm])


def metrics(P, C, Qm, keep=None, goal=None, start=None, t_plan_end=None):
    n = min(len(P), len(Qm))
    k = np.ones(n, bool) if keep is None else keep[:n]
    e_plan = np.abs(Qm[:n] - P[:n]).max(axis=1)[k]
    e_cmd = np.abs(Qm[:n] - C[:n]).max(axis=1)[k]
    pd = path_dist(Qm[:n][k], P)
    r = {"plan_max_mrad": round(float(e_plan.max()) * 1e3, 1),
         "plan_rms_mrad": round(float(np.sqrt(np.mean(e_plan ** 2))) * 1e3, 1),
         "cmd_max_mrad": round(float(e_cmd.max()) * 1e3, 1),
         "path_max_mrad": round(float(pd.max()) * 1e3, 1)}
    if goal is not None:
        # the direction each joint comes in to the goal: its plan's last move (a joint may pass the goal's value
        # on the way); overshoot = the arm past the goal that way, from the moment the plan's final approach began
        far = np.abs(P - goal) > 0.002
        last = [int(np.flatnonzero(far[:, j])[-1]) if far[:, j].any() else 0 for j in range(P.shape[1])]
        sgn = np.array([np.sign(goal[j] - P[last[j], j]) for j in range(P.shape[1])])
        over = max(float(((Qm[last[j]:, j] - goal[j]) * sgn[j]).max()) for j in range(P.shape[1]))
        r["overshoot_mrad"] = round(max(0.0, over) * 1e3, 2)
        r["cmd_overshoot_mrad"] = round(max(0.0, max(float(((C[last[j]:, j] - goal[j]) * sgn[j]).max())
                                                       for j in range(P.shape[1]))) * 1e3, 3)
        near = np.abs(Qm - goal).max(axis=1) < 0.002
        settled = next((i for i in range(len(Qm)) if near[i:].all()), None)  # within 2 mrad from then on
        r["arrive_after_plan_end_ms"] = None if settled is None else round((settled * DT - t_plan_end) * 1e3)
        r["arrive_after_start_ms"] = None if settled is None else round(settled * DT * 1e3)  # wall time
    return r


# --- 1. the stop test's swing ------------------------------------------------------------------------------
def sine(cap: float, lookahead: bool, arm: str, T: float = 9.0):
    amp = 0.15
    period = 2 * math.pi * amp / (cap * 5 / 6)
    names = [J1, J4]
    q0 = start_joints()
    q0 = [q0[J1], q0[J4]]
    tau = LA.TAU_UNIFORM if lookahead else 0.0
    t = np.arange(int(T / DT)) * DT
    PC = np.array([[LA.sine_command(x, q, amp, period, tau, 1.0, 2.0) for q in q0] for x in t])
    P, C = PC[:, :, 0], PC[:, :, 1]
    cmd_peak = float(np.abs(np.diff(C, axis=0)).max() / DT)
    if arm == "twin":
        Qm = twin_response(hw_twin(cap), names, C)
    else:
        Qm = so_response(C, names, SO_STOPS if arm == "so_stops" else None)
    keep = t > 3.5
    r = metrics(P, C, Qm, keep)
    r["cmd_peak_rad_s"] = round(cmd_peak, 3)
    r["plan_peak_rad_s"] = round(float(np.abs(np.diff(P, axis=0)).max() / DT), 3)
    return r


# --- 2. planned moves from the rehearsal --------------------------------------------------------------------
def moves(traj, cap: float, arm: str):
    from roplay.motion import timing
    from roplay.sim.rehearse import rehearsed_segment

    lim = timing.limits(PROFILE)
    lim = replace(lim, vel=cap * 0.95, acc=2.0 * cap, cap=cap)
    out = {}
    for seg_name in ("pick:reach", "discard:carry"):
        seg = rehearsed_segment(traj, seg_name)
        W = np.array([[w[j] for j in RIGHT] for w in seg], float)
        W = W[np.r_[0, np.flatnonzero(np.abs(np.diff(W, axis=0)).max(axis=1) > 1e-4) + 1]]
        S = timing.time_path(W, lim)
        Q = np.vstack([W[:1], S])  # row 0: where the arm stands
        res = {}
        for la_on in (False, True):
            if la_on:
                C, P, info = LA.advance(Q, DT, LA.taus(RIGHT, "1"), cap_step=cap * DT, acc_step=lim.acc * DT * DT)
            else:
                C, P, info = Q.copy(), Q.copy(), {"mode": None, "preroll": 0}
            hold = int(0.6 / DT)
            Cx = np.vstack([C, np.repeat(C[-1:], hold, axis=0)])
            Px = np.vstack([P, np.repeat(P[-1:], hold, axis=0)])
            if arm == "twin":
                js = start_joints()
                js.update(dict(zip(RIGHT, W[0])))
                Qm = twin_response(hw_twin(cap, joints=js), RIGHT, Cx)
            else:
                Qm = so_response(Cx, RIGHT)
            r = metrics(Px, Cx, Qm, goal=W[-1], start=W[0], t_plan_end=(len(P) - 1) * DT)
            r.update(mode=info["mode"], preroll_ticks=info["preroll"], plan_s=round((len(Q) - 1) * DT, 2),
                     cmd_peak_rad_s=round(float(np.abs(np.diff(C, axis=0)).max() / DT), 3),
                     plan_peak_rad_s=round(float(np.abs(np.diff(Q, axis=0)).max() / DT), 3),
                     cmd_acc_peak=round(float(np.abs(np.diff(C, 2, axis=0)).max() / DT / DT), 2),
                     plan_acc_peak=round(float(np.abs(np.diff(Q, 2, axis=0)).max() / DT / DT), 2))
            res["on" if la_on else "off"] = r
        out[seg_name] = res
    return out


# --- 3. one whole pick replay through RealG2 on twin hardware ------------------------------------------------
class _SimGDK:
    """tests/test_a1.py's: the vendor GDK's calls answered by a SimRobot (RealG2's whole path over physics)."""

    def __init__(self, sim):
        self.sim = sim

    def sleep(self, dt):
        if dt > 0:
            if self.sim._last_servo_t is not None:
                self.sim.end_servo()
            self.sim.advance(dt)

    def get_joint_states(self):
        from roplay.runtime.navigation.twin_hw import joint_states

        return joint_states(self.sim)

    def get_joint_limits(self):
        from g2math import LIMIT_MARGIN
        return {n: {"min": self.sim.profile.safe_range(n)[0] - LIMIT_MARGIN,
                    "max": self.sim.profile.safe_range(n)[1] + LIMIT_MARGIN} for n in self.sim.profile.joints}

    def joint_servo_control(self, req):
        gap = self.sim.profile.control.watchdog_gap_s
        if self.sim._last_servo_t is not None and self.sim.now() - self.sim._last_servo_t > gap:
            self.sim.end_servo()
        self.sim.servo(list(req.joint_names), list(req.joint_positions))
        return 0

    def get_motion_control_status(self):
        return types.SimpleNamespace(error_code=0, error_msg="")

    def get_whole_body_status(self):
        return {}

    def move_end_effector_joint(self, pos, vel, group):
        self.sim.command_end_effector(group, list(pos))

    def get_end_state(self):
        return {f"{n.split('_')[0]}_end_state": {"end_states": [
            {"position": self.sim.end_effector_state(n).position[0], "effort": 0.0, "err_code": 0}]}
            for n in self.sim.profile.end_effectors}


def _rehearse():
    from roplay.sim import g2_model
    from roplay.sim.rehearse import rehearse
    from roplay.sim.tabletop import load

    g2_model._grip = g2_model.GripContact(pad_mu=1.5, pad_torsion=0.02, grip_torque_nm=6.0, item_pairs=False)
    meas = load(SCENE_DIR / "scene.yaml")
    reh = rehearse(meas, "can_0", start_joints(), arms=["right"], record=True, draws=())
    assert reh["ok"], reh["why"]
    return meas, reh


def pick(meas, reh, lookahead: bool, tmp: Path):
    """The live4 can, rehearsed once, replayed through RealG2 over the hardware twin (tests/test_a1.py's
    test_realg2_on_the_twin_plans_and_lands_like_the_rehearsal, + the measured arm response, + lookahead)."""
    import importlib

    g2 = str(ROOT / "roplay" / "runtime" / "g2")
    fake = types.ModuleType("agibot_gdk")
    fake.JointServoControlReq = lambda: types.SimpleNamespace()
    sys.modules["agibot_gdk"] = fake
    if g2 not in sys.path:
        sys.path.insert(0, g2)
    os.environ["ROPLAY_NO_DEADMAN"] = "1"
    os.environ["ROPLAY_DATA"] = str(tmp)
    os.environ["ROPLAY_LOOKAHEAD"] = "1" if lookahead else "0"
    for m in ("g2common", "motion_gate", "g2math", "real_g2"):
        sys.modules.pop(m, None)
    g2common = importlib.import_module("g2common")
    motion_gate = importlib.import_module("motion_gate")
    real_g2 = importlib.import_module("real_g2")
    from roplay.runtime.g2 import motion_gate as pkg_gate
    from roplay.sim.rehearse import rehearsed_segment, run_pick_place
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import to_scene

    motion_gate.DIR = pkg_gate.DIR = str(tmp)
    hw = SimRobot(scene=to_scene(meas), start_joints=start_joints(), sensor_noise=False)
    hw.use_measured_arm_response()
    gdk = _SimGDK(hw)
    real_sleep = real_g2.time.sleep  # (g2common.time is real_g2.time: the one time module)

    def sleep(s):  # the Servo's tick pacing: nothing (each command is one 10 ms physics tick); any other wait
        if sys._getframe(1).f_globals.get("__name__") != g2common.__name__:  # lets the physics run that long
            gdk.sleep(s)

    real_g2.time.sleep = sleep
    try:
        robot = real_g2.RealG2(gdk, to_scene(meas), log=lambda s: None)
        sk = SimSkills(robot, stationary=True, allow_torso=False, arms=["right"])
        sk.only_grip = reh["pick"]["data"]["grip"]
        sk.only_drop = reh["drop"]["data"]["spot"]
        sk.replay_reach = rehearsed_segment(reh["traj"], "pick:reach")[:-2]
        sk.replay_carry = rehearsed_segment(reh["traj"], "discard:carry")[:-2]
        sk.replay_retreat = rehearsed_segment(reh["traj"], "discard:retreat", to_end=True)
        robot.set_tube(reh["traj"])
        log = []
        orig = robot.servo

        def servo(names, positions, plan=None):
            if plan is None:
                orig(names, positions)
            else:
                orig(names, positions, plan=plan)
            log.append((tuple(names), list(positions), list(plan if plan is not None else positions),
                        hw.joint_positions(list(names))))

        robot.servo = servo
        arm = [j for a in PROFILE.arms.values() for j in a.joints]
        out = run_pick_place(robot, sk, "can_0", dict(zip(arm, robot.joint_positions(arm))))
        rc = robot.receipt()
        b, p = meas.bin, hw.d.body("can_0").xpos
        in_bin = bool(abs(p[0] - b.x) < b.size[0] / 2 and abs(p[1] - b.y) < b.size[1] / 2 and p[2] < b.z + b.size[2])
        e_plan, e_cmd, tube = [], [], []
        for names, c, pl, q in log:
            e_plan.append(max(abs(a - b) for a, b in zip(q, pl)))
            e_cmd.append(max(abs(a - b) for a, b in zip(q, c)))
            tube.append(robot.tube_off(dict(zip(names, q))) or 0.0)
        e_plan, e_cmd, tube = np.array(e_plan), np.array(e_cmd), np.array(tube)
        la = [e.data for e in robot.entries("lookahead")]
        res = {"ok": bool(out["ok"]), "why": out.get("why"), "in_bin": in_bin, "ticks": len(log),
               "sim_s": round(hw.now(), 2),
               "plan_max_mrad": round(float(e_plan.max()) * 1e3, 1),
               "plan_p99_mrad": round(float(np.percentile(e_plan, 99)) * 1e3, 1),
               "plan_rms_mrad": round(float(np.sqrt(np.mean(e_plan ** 2))) * 1e3, 1),
               "cmd_max_mrad": round(float(e_cmd.max()) * 1e3, 1),
               "measured_tube_max_mrad": round(float(tube.max()) * 1e3, 1),
               "receipt_ok": rc["ok"], "violations": rc["violations"], "tube_max_mrad (commands+plan)": rc["tube_max_mrad"],
               "top_speed_rad_s": rc["top_speed_rad_s"], "requested_top_speed_rad_s": rc["requested_top_speed_rad_s"],
               "lookahead_streams": {m: sum(1 for d in la if d.get("mode") == m) for m in ("warp", "preroll", None)},
               "lookahead_not_why": sorted({str(d.get("why"))[:80] for d in la if d.get("mode") is None}),
               "receipt_lookahead": rc.get("lookahead"),
               "grip": out["pick"]["data"].get("grip") if out.get("pick") else None}
        return res
    finally:
        real_g2.time.sleep = real_sleep
        try:
            motion_gate.release_motion()
        except Exception:  # noqa: BLE001
            pass
        for m in ("g2common", "motion_gate", "g2math", "real_g2"):
            sys.modules.pop(m, None)
        os.environ.pop("ROPLAY_LOOKAHEAD", None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "research" / "arm_lookahead_twin.json"))
    ap.add_argument("--no-pick", action="store_true")
    a = ap.parse_args()
    res = {"sine": {}, "moves": {}, "pick": {}}
    t0 = time.time()
    for arm in ("twin", "so", "so_stops"):
        for cap in CAPS:
            res["sine"][f"{arm} {cap}"] = {"off": sine(cap, False, arm), "on": sine(cap, True, arm)}
            o, n = res["sine"][f"{arm} {cap}"]["off"], res["sine"][f"{arm} {cap}"]["on"]
            print(f"sine {arm:8s} {cap:4.2f}: vs plan max {o['plan_max_mrad']:6.1f} -> {n['plan_max_mrad']:6.1f} "
                  f"(rms {o['plan_rms_mrad']:5.1f} -> {n['plan_rms_mrad']:5.1f}); path {o['path_max_mrad']:5.1f} -> "
                  f"{n['path_max_mrad']:5.1f}; cmd peak {n['cmd_peak_rad_s']:.3f} (plan {n['plan_peak_rad_s']:.3f})",
                  flush=True)
    meas, reh = _rehearse()
    print(f"rehearsed live4 can_0 ({time.time() - t0:.0f} s)", flush=True)
    for arm in ("twin", "so"):
        for cap in CAPS:
            r = moves(reh["traj"], cap, arm)
            res["moves"][f"{arm} {cap}"] = r
            for seg, v in r.items():
                o, n = v["off"], v["on"]
                print(f"move {arm:4s} {cap:4.2f} {seg:14s} {o['plan_s']:5.2f} s peak {o['plan_peak_rad_s']:.2f}: vs plan max "
                      f"{o['plan_max_mrad']:6.1f} -> {n['plan_max_mrad']:6.1f}; path {o['path_max_mrad']:5.1f} -> "
                      f"{n['path_max_mrad']:5.1f}; overshoot {o['overshoot_mrad']} -> {n['overshoot_mrad']} (cmd "
                      f"{n['cmd_overshoot_mrad']}); in at {o['arrive_after_start_ms']} -> {n['arrive_after_start_ms']} ms "
                      f"(after the plan's end {o['arrive_after_plan_end_ms']} -> {n['arrive_after_plan_end_ms']}) ({n['mode']}, "
                      f"+{n['preroll_ticks']} ticks)", flush=True)
    if not a.no_pick:
        import tempfile

        for on in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                r = pick(meas, reh, on, Path(tmp))
            res["pick"]["on" if on else "off"] = r
            print("pick", "on " if on else "off", json.dumps(r), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"-> {a.out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
