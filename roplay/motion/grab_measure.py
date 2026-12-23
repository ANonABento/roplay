"""What the grab measures: where the hand really is, the arm's steady error at a still pose, the gripper's effort
and the item's weight in the hand (moved from roplay/motion/grab.py, which still offers every name).
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Tuple

import numpy as np

from roplay.motion.grab_common import SETTLE_ALLOW_MAX_M
from roplay.motion.ik import ArmIK
from roplay.robot.interface import Robot


def measured_tcp(robot: Robot, ik: ArmIK, restore: Mapping[str, float]) -> np.ndarray:
    """Where the hand really is: FK of the measured joints (the IK's model is put back to `restore`)."""
    ik.set_joints(dict(zip(ik.joints, robot.joint_positions(ik.joints), strict=True)))
    p = np.asarray(ik.fk(frame="world")[0], float)
    ik.set_joints(dict(restore))
    return p


def static_sag(ik: ArmIK, q: Mapping[str, float]) -> float:
    """Model (m): how far the TCP sags at arm pose `q` under the gripper's own weight held by the joint impedance
    alone: |J_tcp K^-1 sum_b J_b^T m_b g| over the gripper's bodies (the twin model's masses), K = the profile's
    arms.*.impedance_kp. The vendor's gravity compensation is identified without a gripper
    (configs/robots/*_arm_dynamics.yaml), so the gripper is what it may not carry; how much of this really shows
    is fitted (gripper calib sag_residual_k). 0 if the profile has no impedance gains."""
    import mujoco

    spec = ik.profile.arms[ik.arm]
    if not spec.impedance_kp or len(spec.impedance_kp) != len(ik.joints):
        return 0.0
    m = ik.m
    saved = ik.cfg.q.copy()
    try:
        ik.set_joints(dict(q))
        d = ik.cfg.data
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        dofs = [int(m.jnt_dofadr[m.joint(j).id]) for j in ik.joints]
        s = "r" if ik.arm == "right" else "l"
        tau = np.zeros(m.nv)
        jac = np.zeros((3, m.nv))
        for b in range(m.nbody):
            if m.body(b).name.startswith(f"gripper_{s}_") and m.body_mass[b] > 0:
                mujoco.mj_jac(m, d, jac, None, d.xipos[b], b)
                tau += jac.T @ np.array([0.0, 0.0, -9.81 * float(m.body_mass[b])])
        dq = tau[dofs] / np.asarray(spec.impedance_kp, float)
        mujoco.mj_jacSite(m, d, jac, None, m.site(ik.site).id)
        return float(np.linalg.norm(jac[:, dofs] @ dq))
    finally:
        ik.cfg.update(saved)


def settle_allowance(robot: Robot, ik: ArmIK, q: Mapping[str, float]) -> Tuple[float, str, Optional[float]]:
    """What the pre-close gate allows on top of LAND_SHORT_M / MEAS_GRASP_TOL for the arm's own steady error at
    the grasp pose `q`: (allow m, where it came from, the sag model m or None). MOT-02 (audit 12-08).
    - the twin: 0 (its arm is gravity-compensated and exact: what it measures is what happened);
    - the real robot, gripper calib free_air_settle_err_m measured: that;
    - unmeasured (12-08): max(tracking_floor_m, sag_residual_k x static_sag(q)) -- the logged real settle error,
      or the static-sag model scaled to it, whichever is larger, so a far reach gets the larger sag its pose
      implies instead of a blind constant;
    capped at SETTLE_ALLOW_MAX_M. Logged on every grasp_pose record (allow_m / allow_src / sag_model_m)."""
    if getattr(robot, "sees_truth", True):
        return 0.0, "twin", None
    from roplay.motion.fingers import calib_value

    v, prov = calib_value(robot.profile, "free_air_settle_err_m")
    if v is not None:
        return min(SETTLE_ALLOW_MAX_M, float(v)), f"free_air_settle_err_m ({prov})", None
    floor, _ = calib_value(robot.profile, "tracking_floor_m")
    k, kprov = calib_value(robot.profile, "sag_residual_k")
    sag = static_sag(ik, q)
    model = float(k) * sag if k is not None else 0.0
    allow = max(float(floor or 0.0), model)
    src = (f"model: max(tracking floor {float(floor or 0) * 1e3:.1f} mm, {k} x sag {sag * 1e3:.1f} mm) "
           f"(free_air_settle_err_m unmeasured; k {kprov})")
    if allow > SETTLE_ALLOW_MAX_M:
        src += f", capped at {SETTLE_ALLOW_MAX_M * 1e3:.0f} mm"
    return min(SETTLE_ALLOW_MAX_M, allow), src, sag


def _free_air_err(robot: Robot) -> float:
    """(Old name) the pose-free part of settle_allowance: the calibrated free-air error, else the tracking floor
    (real robot), 0 in the twin."""
    if getattr(robot, "sees_truth", True):
        return 0.0
    from roplay.motion.fingers import calib_value

    v, _ = calib_value(robot.profile, "free_air_settle_err_m")
    if v is None:
        v, _ = calib_value(robot.profile, "tracking_floor_m")
    return float(v or 0.0)


def _effort_now(tool) -> Optional[float]:
    """The gripper's effort reading now, for receipts (None when the tool or backend gives none; never raises)."""
    try:
        e = tool.effort() if hasattr(tool, "effort") else None
        return None if e is None else round(float(e), 3)
    except Exception:  # noqa: BLE001 -- a receipt field
        return None


def weigh_at_rest(robot: Robot, item: str, n: int = 8, dt: float = 0.01) -> Optional[Dict]:
    """A pick that lifted without a hold of its own leaves its weighing pending (the reference window taken): the
    next time the arm is at rest with the item in the hand (the real run: the start of the drop, the brain's turn
    after the pick has passed meanwhile), a few quick readings are the loaded window -- no hold, no motion, ~n x dt.
    Returns the `payload` record, or None (nothing pending for this item, or the arm wasn't still)."""
    w = getattr(robot, "_weigh_pending", None)
    robot._weigh_pending = None
    if w is None or w.item != item:
        return None
    for _ in range(max(2, n)):
        w.sample("loaded")
        robot.wait(dt)
    from roplay.motion import payload

    est = w.estimate(payload.BiasModel.load() if not getattr(robot, "sees_truth", True) else None, skip_s=0.0)
    if est is None:
        return None
    rec = dict(est.as_dict(), at="rest")
    if hasattr(robot, "_record"):
        robot._record("payload", **rec)
    return rec


def _weigh_out(robot: Robot, weigher) -> None:
    """The weighing's estimate into the robot log (`payload`), once, when it has a loaded window."""
    if weigher is None or not weigher.samples["loaded"] or getattr(weigher, "done", False):
        return
    weigher.done = True
    from roplay.motion import payload

    est = weigher.estimate(payload.BiasModel.load() if not getattr(robot, "sees_truth", True) else None)
    if est is not None and hasattr(robot, "_record"):
        robot._record("payload", **est.as_dict())
