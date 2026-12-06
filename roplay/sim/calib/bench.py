"""The gripper bench (scripts/sim_calib_bench.py on the robot), rerun in the twin.

An item floats between the right fingers at a given depth (its centre that far behind the
fingertips; the hand that held it loosely on the robot is a little damping and no gravity), and the
fingers close the way the bench did: "ramp" (1 mm per 40 ms to 2 mm inside the item, then 2 mm
steps until they stall) or "snap" (from fully open, one command). The result is the same as the
robot's: where the fingers stalled, or that they never did (the item was squeezed out).

    python -m roplay.sim.calib.bench                 # the robot's cases vs the twin as it is
    python -m roplay.sim.calib.bench --pads cad --mu 0.5
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import List, Optional

import mujoco
import numpy as np

from roplay.sim.g2_model import (DEFAULT_GRIP, add_grip_pairs, OBJECT_CONAFF, OBJECT_CONTYPE, OBJECT_SOLREF, GripContact,
                                 load_model, use_grip_contact)

DRIVER = "idx71_gripper_r_inner_joint1"
START_INSIDE_M, STEP_M, MAX_SQUEEZE_M, CONTACT_LAG_M = 0.002, 0.002, 0.012, 0.0015
SETTLE_S, PRESHAPE_M, RAMP_STEP_M, RAMP_DT_S = 0.3, 0.015, 0.001, 0.04


@dataclass(frozen=True)
class Item:
    name: str
    shape: str  # "box" | "cylinder" (upright: its axis across the fingers' plane)
    width: float  # across the fingers (m)
    height: float
    mass: float
    friction: float = 0.6


CUBE = Item("cube", "box", 0.075, 0.075, 0.10)
EMPTY_CAN = Item("empty can", "cylinder", 0.066, 0.122, 0.015)
FULL_CAN = Item("full can", "cylinder", 0.066, 0.122, 0.37)


@dataclass(frozen=True)
class Case:
    """One bench test on the robot (2026-12-02) and what happened."""
    label: str
    item: Item
    depth: float  # item centre behind the fingertips (m); for the cube, where its centre sat
    mode: str
    real_stall: Optional[float]  # settled width the fingers stalled at; None = never stalled (squeezed out)


# depth = the item's centre behind the fingertips. The cube went in front face first: its centre is
# 37.5 mm nearer the tips than its face (negative = outside the fingers). "palm" ~ as deep as it went.
CASES = [
    Case("cube_d10", CUBE, 0.010 - 0.0375, "ramp", None),  # fingertips ~10 mm onto the cube
    Case("cube_groove", CUBE, 0.0275 - 0.0375, "ramp", 0.0845),  # 25-30 mm in, in the groove
    Case("cube_groove_snap", CUBE, 0.0275 - 0.0375, "snap", 0.0771),
    Case("emptycan_edge25", EMPTY_CAN, 0.025 - 0.033, "ramp", None),  # front edge 25 mm in
    Case("emptycan_c15", EMPTY_CAN, 0.015, "ramp", None),
    Case("emptycan_c25", EMPTY_CAN, 0.025, "ramp", None),
    Case("emptycan_palm", EMPTY_CAN, 0.033, "ramp", 0.0716),  # against the palm
    Case("fullcan_c15", FULL_CAN, 0.015, "ramp", None),
]


# Fitted to CASES and the free-close times (2026-12-02): CAD pads, pad friction 0.3 (the pad's own),
# slightly soft pads, stiff fingers, the drive damped to the robot's closing speed. 8/8 held/out on the
# bench with fingers within ~5 mm. Not yet the twin's default: it still holds the logged A1 cans
# the robot dropped (docs/research/sim_realism.md).
BENCH_FIT = GripContact(pad_mesh="cad", pad_mu=0.3, pad_priority=1, pad_solref=(0.02, 1.0), grip_damping=4.0)


class TwinBench:
    def __init__(self, item: Item, depth: float, gc: GripContact = DEFAULT_GRIP, damping: float = 0.05,
                 mode: str = "ramp"):
        from roplay.embodiment.profile import load_profile

        P = load_profile("agibot_g2_omnipicker")
        self.spec_ee = P.end_effectors[P.arms["right"].end_effector]
        with use_grip_contact(gc):
            spec = load_model()
        spec.option.gravity = [0, 0, 0]
        # where the fingertips are at the opening the item was put in at (they move out as they close)
        m0 = spec.compile()
        d0 = mujoco.MjData(m0)
        start_w = 0.12 if mode == "snap" else min(0.12, item.width + PRESHAPE_M)
        self._hold(m0, d0, self.spec_ee.command_for_width(start_w), 1.0)
        R, p, tip_z = self._frame(m0, d0)
        mid = R.T @ ((d0.site("gripper_r_tip_inner_site").xpos + d0.site("gripper_r_tip_outer_site").xpos) / 2 - p)
        body = spec.worldbody.add_body()
        body.name = "item"
        body.pos = (p + R @ np.array([mid[0], mid[1], tip_z - depth])).tolist()
        # box: faces square to the fingers; cylinder: axis along the hand's x (upright can, side grip)
        Rq = R if item.shape == "box" else R @ np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, Rq.flatten())
        body.quat = q.tolist()
        j = body.add_freejoint()
        j.damping = [damping, 0, 0]  # the loose hand
        g = body.add_geom()
        if item.shape == "box":
            g.type, g.size = mujoco.mjtGeom.mjGEOM_BOX, [item.width / 2, item.width / 2, item.height / 2]
        else:
            g.type, g.size = mujoco.mjtGeom.mjGEOM_CYLINDER, [item.width / 2, item.height / 2, 0]
        g.mass = item.mass
        g.friction = [item.friction, 0.01, 0.001]
        g.condim = 4
        g.solref = list(OBJECT_SOLREF)
        g.contype, g.conaffinity = OBJECT_CONTYPE, OBJECT_CONAFF
        with use_grip_contact(gc):
            add_grip_pairs(spec, {"item": item.friction})
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        self.item, self.depth = item, depth
        self.act = self.m.actuator(DRIVER).id
        self.qa = self.m.jnt_qposadr[self.m.joint(DRIVER).id]
        self.hold_q = {a: d0.qpos[self.m.jnt_qposadr[self.m.actuator_trnid[a, 0]]]
                       for a in range(self.m.nu) if a != self.act}
        self.d.qpos[:m0.nq] = d0.qpos  # the fingers as settled open (the item's free joint comes last)
        self.ctrl(self.spec_ee.command_for_width(start_w))
        mujoco.mj_forward(self.m, self.d)
        self.item_start = self.d.body("item").xpos.copy()

    @staticmethod
    def _hold(m, d, cmd, secs):
        a = m.actuator(DRIVER).id
        for _ in range(int(secs / m.opt.timestep)):
            d.ctrl[a] = cmd
            mujoco.mj_step(m, d)

    @staticmethod
    def _frame(m, d):
        B = d.body("gripper_r_base_link")
        R = B.xmat.reshape(3, 3)
        tip = -1.0
        for side in ("inner", "outer"):
            b = m.body(f"gripper_r_{side}_link4").id
            for gi in range(m.ngeom):
                if m.geom_bodyid[gi] == b and m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_contype[gi]:
                    mid = m.geom_dataid[gi]
                    v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                    w = d.geom_xpos[gi] + v @ d.geom_xmat[gi].reshape(3, 3).T
                    tip = max(tip, float(((w - B.xpos) @ R)[:, 2].max()))
        return R, B.xpos.copy(), tip

    def ctrl(self, cmd):
        self.d.ctrl[self.act] = cmd
        for a, q in self.hold_q.items():
            self.d.ctrl[a] = q

    def width(self) -> float:
        return self.spec_ee.width_for_command(self.d.qpos[self.qa])

    def send(self, w):
        self.ctrl(self.spec_ee.command_for_width(w))

    def run(self, secs):
        for _ in range(max(1, int(secs / self.m.opt.timestep))):
            mujoco.mj_step(self.m, self.d)

    def settled(self) -> float:
        self.run(SETTLE_S)
        w = self.width()
        for _ in range(12):
            self.run(0.1)
            w2 = self.width()
            if abs(w2 - w) < 0.0005:
                return w2
            w = w2
        return w

    def close(self, mode: str) -> dict:
        wid = self.item.width
        if mode == "ramp":
            self.send(min(0.12, wid + PRESHAPE_M))
            self.settled()
        else:
            self.send(0.12)
            self.settled()
        floor, target = wid - MAX_SQUEEZE_M, wid - START_INSIDE_M
        if mode == "ramp":
            w = self.width()
            while w - target > RAMP_STEP_M:
                w -= RAMP_STEP_M
                self.send(w)
                self.run(RAMP_DT_S)
        steps = []
        while True:
            self.send(target)
            got = self.settled()
            steps.append((round(target, 4), round(got, 4)))
            if got > target + CONTACT_LAG_M or target <= floor:
                break
            target = max(floor, target - STEP_M)
        stalled = steps[-1][1] > steps[-1][0] + CONTACT_LAG_M
        R = self.d.body("gripper_r_base_link").xmat.reshape(3, 3)
        moved = R.T @ (self.d.body("item").xpos - self.item_start)
        pinched = self.pinched()
        # held, as the robot saw it: the fingers stalled AND it is still between both fingers. (Fingers
        # that bend round it without stalling, or that stall on nothing, are not a hold.)
        held = stalled and pinched
        return dict(stall=steps[-1][1] if held else None, stalled=stalled, pinched=pinched, steps=steps,
                    out_mm=round(float(moved[2]) * 1e3, 1), side_mm=round(float(moved[1]) * 1e3, 1))

    def pinched(self) -> bool:
        """The item touches both fingers' tip links."""
        item = self.m.body("item").id
        sides = set()
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            other = b2 if b1 == item else b1 if b2 == item else None
            if other is not None:
                n = self.m.body(other).name
                for side in ("inner", "outer"):
                    if n.startswith(f"gripper_r_{side}_link"):
                        sides.add(side)
        return sides == {"inner", "outer"}


def run_cases(gc: GripContact = DEFAULT_GRIP, cases: List[Case] = CASES) -> List[dict]:
    out = []
    for c in cases:
        r = TwinBench(c.item, c.depth, gc, mode=c.mode).close(c.mode)
        agree = (r["stall"] is None) == (c.real_stall is None)
        err = None if r["stall"] is None or c.real_stall is None else r["stall"] - c.real_stall
        out.append(dict(case=c, twin=r, agree=agree, err=err))
    return out


def table(rows) -> str:
    lines = [f"{'case':16} {'robot':>9} {'twin':>9}  {'':5} item moved out/side"]
    for r in rows:
        c, t = r["case"], r["twin"]

        def f(w):
            return "out" if w is None else f"{w * 1e3:.1f}"

        lines.append(f"{c.label:16} {f(c.real_stall):>9} {f(t['stall']):>9}  {'ok' if r['agree'] else 'WRONG':5} "
                     f"{t['out_mm']:+.0f} / {t['side_mm']:+.0f} mm  stalled={t['stalled']} pinched={t['pinched']}")
    n = sum(r["agree"] for r in rows)
    errs = [abs(r["err"]) for r in rows if r["err"] is not None]
    lines.append(f"held/out agrees {n}/{len(rows)}; stall width error {np.mean(errs) * 1e3:.1f} mm mean" if errs
                 else f"held/out agrees {n}/{len(rows)}")
    return "\n".join(lines)


def main(argv=None):
    from roplay.sim.calib.replay import grip_from_args

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pads", dest="pad_mesh", choices=("hull", "cad"))
    ap.add_argument("--mu", dest="pad_mu", type=float)
    ap.add_argument("--torque", dest="grip_torque_nm", type=float)
    ap.add_argument("--damping", dest="grip_damping", type=float)
    ap.add_argument("--priority", dest="pad_priority", type=int)
    ap.add_argument("--pad-soft", type=float, help="pad contact time constant (s): larger = softer")
    ap.add_argument("--finger-soft", type=float, help="finger linkage time constant (s): larger = the fingers flex")
    a = ap.parse_args(argv)
    print(table(run_cases(grip_from_args(a))))


if __name__ == "__main__":
    main()
