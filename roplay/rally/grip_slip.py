"""Run 7 (twin option, off by default): the paddle really turns in the fingers. GripLoadLog (run 6) only reported
the torque the grip must hold; here the excess turns the paddle relative to the gripper and the twin plays on with
the turned paddle (the planner is not told: it still plans with the nominal mount).

Per grip axis a (unit vector in the gripper's tool frame), a 1-DOF stick-slip model of the paddle relative to the hand:

    stuck   while |tau_need . a| <= cap_a          (tau_need: the torque the hand must put on the paddle to carry it
                                                    with the hand -- GripLoadLog's inertial + gravity torque at the TCP)
    sliding I_a dw/dt = -tau_need . a - cap_a sign(w)   (kinetic = static, I_a = a' I_tcp a, the payload about the TCP)
    a hit   w += (L . a) / I_a                     (L: the ball's angular impulse on the paddle about the TCP; during a
                                                    ~1 ms contact friction is negligible -> slip L^2 / (2 I cap) per hit)

Axis kinds:
    "friction"  slip accumulates (nothing brings the paddle back): the pads on a flat handle about the pads' normal
                (y): today's grip and the in-hand grip
    "stop"      as friction within +-backlash, then held by geometry: a fingertip in a pocket (the sleeve, about y,
                0.5 deg), or a flat face seated between the pads (about z and x: turning would force the fingers
                open; SEAT_DEG = the pads' compliance); the squeeze re-seats it when the load drops (the angle relaxes
                to 0 with time constant RESEAT_S while stuck)
    "corner"    (in-hand twist only) the handle held off its flats rides on two corners: friction at the corners plus
                the squeeze's own torque toward the flat (-N dW/dphi, W = the handle's width across the pads); once the
                flats reach the pads it is seated ("stop", 0 backlash)

Only the pivot about the pads' normal (y) is held by friction alone on a flat handle: turning about it does not
change the width between the pads. Capacities (assumed, from docs/research/landscape/grip_realism.md and run 6's part.md; squeeze N = 25 N, pad mu 0.425,
pad torsion mu_t 3 mm, pad length 25 mm, TPU 95A on the pads' rubber mu ~0.85 (assumed)):
    handle   y friction 2 mu_t N = 0.15     z seated (2 mu N 15 mm = 0.32 inside 1.5 deg)   x seated (N L/3 = 0.21)
    in_hand  y friction 0.15  (line contacts on the handle's edges when twisted; same order)
             h (the handle's own axis, tilted in the x-z plane): twisted -> "corner" (2 mu N r_c, r_c = the corner's
             distance 19 mm, = 0.41) with the squeeze's torque toward flat; untwisted -> seated
             y x h seated
    sleeve   y stop (the fingertip pocket: backlash 0.5 deg; inside it TPU torsion 2 x 6 mm x N = 0.30)
             z seated (2 x 0.85 N 15 mm = 0.64 inside 1.5 deg)   x seated
The stops are assumed to hold (no cam-out); the pocket's holding torque is estimated in the report.

    slip = GripSlip(tw); tw.grip_slip = slip   # rally_eval --grip-slip; the twin's _sync_paddle applies slip.R()
"""

from __future__ import annotations

import math
from typing import Dict, List

import numpy as np

from roplay.rally import mount as mnt
from roplay.rally.grip_load import GripLoadLog

N_SQUEEZE = 25.0
MU, MU_T, L_PAD = 0.425, 0.003, 0.025
MU_TPU, MU_T_TPU = 0.85, 0.006
BACKLASH_DEG = 0.5  # the sleeve's fingertip pocket
SEAT_DEG = 1.5  # a flat face seated between the pads: the pads' compliance (~0.4 mm over a ~15 mm half-width)
LOST_DEG = 30.0  # the paddle counts as lost in the grip past this total turn (reported; the twin plays on)
RESEAT_S = 0.03
SUB_S = 0.0005  # integration sub-step


def _skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def rotvec(v: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    K = _skew(v / th)
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def grip_axes(cfg, squeeze: float = N_SQUEEZE, mu_t: float = MU_T) -> List[dict]:
    """The grip's axes (tool frame) with kind / capacity / backlash, per `paddle_grip` (squeeze N, pad torsion m)."""
    grip = mnt.grip_of(cfg)
    tilt, twist, _ = mnt.mount_of(cfg)
    N = squeeze
    MU_T = mu_t  # noqa: N806
    y, z, x = np.array([0.0, 1, 0]), np.array([0.0, 0, 1]), np.array([1.0, 0, 0])
    seat = math.radians(SEAT_DEG)
    # a flat face between the pads: turning about z (or tipping about x) needs the fingers to open -> held by the
    # geometry up to the pads' compliance (SEAT_DEG), re-seated by the squeeze
    z_seat = {"name": "z", "a": z, "kind": "stop", "cap": 2 * MU * N * 0.015, "backlash": seat}
    x_seat = {"name": "x", "a": x, "kind": "stop", "cap": N * L_PAD / 3, "backlash": seat}
    if grip == "sleeve":
        return [{"name": "y", "a": y, "kind": "stop", "cap": 2 * MU_T_TPU * N, "backlash": math.radians(BACKLASH_DEG)},
                {**z_seat, "cap": 2 * MU_TPU * N * 0.015}, x_seat]
    if grip == "in_hand":
        h = mnt.mount_rotation(tilt, twist)[:, 2]  # the handle in tool coordinates (tilt about y; twist leaves it)
        third = np.cross(y, h)
        hx, _, hz = cfg.paddle_handle_box_m
        tw_ax = ({"name": "h", "a": h, "kind": "corner", "cap": 2 * MU * N * math.hypot(hx, hz) / 2,
                  "phi0": math.radians(twist), "sec_w": hx, "sec_t": hz} if twist else {**z_seat, "name": "h", "a": h})
        return [{"name": "y", "a": y, "kind": "friction", "cap": 2 * MU_T * N}, tw_ax, {**x_seat, "name": "yxh", "a": third}]
    return [{"name": "y", "a": y, "kind": "friction", "cap": 2 * MU_T * N}, z_seat, x_seat]


def corner_bias(phi: float, w: float, t: float, n: float = N_SQUEEZE) -> float:
    """The squeeze's torque on a w x t section turned phi off its flats (about its axis, toward phi = 0):
    W(phi) = w |cos phi| + t |sin phi|; tau = -n dW/dphi."""
    s = math.copysign(1.0, phi) if phi else 0.0
    return -n * (-w * math.sin(abs(phi)) + t * math.cos(abs(phi))) * s


class GripSlip(GripLoadLog):
    """GripLoadLog plus the relative rotation it implies (see the module doc). Read by RallyTwin._sync_paddle."""

    def __init__(self, tw, squeeze: float = N_SQUEEZE, mu_t: float = MU_T):
        super().__init__(tw)
        self.squeeze, self.mu_t = squeeze, mu_t
        self.axes = grip_axes(tw.cfg, squeeze, mu_t)
        for ax in self.axes:
            ax["I"] = float(ax["a"] @ self.I_tcp() @ ax["a"])
            ax["th"], ax["w"] = 0.0, 0.0
            ax["seated"] = False
            ax["th_max"], ax["slips"] = 0.0, []
        self._last = None
        self.hit_slip: List[Dict[str, float]] = []
        self._pending = None
        self.lost_at = None

    def I_tcp(self) -> np.ndarray:
        c = self.com_t
        return self.I_t + self.M * (c @ c * np.eye(3) - np.outer(c, c))

    # --- the relative rotation ---------------------------------------------------------------------
    def R(self) -> np.ndarray:
        return rotvec(sum(ax["th"] * ax["a"] for ax in self.axes))

    def apply(self, pos: np.ndarray, R_blade: np.ndarray):
        """The slipped blade pose from the nominal one (same frame): the paddle turned about the TCP by R() in the
        gripper's tool axes."""
        Rt = R_blade @ self.R_tool_b  # gripper tool axes
        tcp = pos + R_blade @ self.tcp_b
        Rb = Rt @ self.R() @ self.R_tool_b.T
        return tcp - Rb @ self.tcp_b, Rb

    def _hit(self, v0, v1, p_ball):
        super()._hit(v0, v1, p_ball)
        Lt = np.array(self.hits[-1]["ang_impulse_tool_Nms"])
        th0 = {ax["name"]: ax["th"] for ax in self.axes}
        for ax in self.axes:
            if ax.get("seated") and ax["kind"] == "corner":
                continue
            ax["w"] += float(Lt @ ax["a"]) / ax["I"]
        if self._pending is None:
            self._pending = (th0, self._last if self._last is not None else 0.0)

    def _step(self, ax, tau, dt):
        a_need = -float(tau @ ax["a"])  # torque on the paddle if the grip gave nothing
        kind = "stop" if (ax["kind"] == "corner" and ax["seated"]) else ax["kind"]
        bias = corner_bias(ax["phi0"] + ax["th"], ax["sec_w"], ax["sec_t"]) if kind == "corner" else 0.0
        cap, I = ax["cap"], ax["I"]
        drive = a_need + bias
        c = ax.get("centre", 0.0)
        if ax["w"] == 0.0:
            if abs(drive) <= cap:
                if kind == "stop" and ax["th"] != c:
                    ax["th"] = c + (ax["th"] - c) * math.exp(-dt / RESEAT_S)
                return
            ax["w"] = (drive - math.copysign(cap, drive)) / I * dt
        else:
            w0 = ax["w"]
            w1 = w0 + (drive - math.copysign(cap, w0)) / I * dt
            ax["w"] = 0.0 if w1 * w0 < 0 else w1
        ax["th"] += ax["w"] * dt
        if kind == "stop" and abs(ax["th"] - c) > ax.get("backlash", 0.0):
            ax["th"] = c + math.copysign(ax.get("backlash", 0.0), ax["th"] - c)
            ax["w"] = 0.0
        if kind == "corner" and ax["phi0"] and (ax["phi0"] + ax["th"]) * ax["phi0"] <= 0:  # reached the flats: seated
            ax["th"], ax["w"], ax["seated"], ax["centre"], ax["backlash"] = -ax["phi0"], 0.0, True, -ax["phi0"], 0.0
        ax["th_max"] = max(ax["th_max"], abs(ax["th"]))

    def tick(self, now: float) -> None:
        super().tick(now)
        tau = self._tau_last
        dt = 0.0 if self._last is None else max(0.0, now - self._last)
        self._last = now
        n = max(1, int(math.ceil(dt / SUB_S)))
        for ax in self.axes:
            for _ in range(n):
                self._step(ax, tau, dt / n)
        if self._pending is not None and (all(ax["w"] == 0.0 for ax in self.axes) or now - self._pending[1] > 0.1):
            th0 = self._pending[0]  # a hit's slip: once the paddle has stopped again (or 0.1 s on)
            self.hit_slip.append({ax["name"]: round(math.degrees(ax["th"] - th0[ax["name"]]), 4) for ax in self.axes})
            self._pending = None
        if self.lost_at is None and math.degrees(float(np.linalg.norm(sum(ax["th"] * ax["a"] for ax in self.axes)))) > LOST_DEG:
            self.lost_at = {"t": round(now, 2), "hits": len(self.hits)}

    def summary(self) -> dict:
        out = super().summary()
        hs = self.hit_slip
        out["slip"] = {
            "grip": mnt.grip_of(self.tw.cfg),
            "axes": {ax["name"]: {"kind": ax["kind"], "cap_Nm": round(ax["cap"], 3), "I_kgm2": round(ax["I"], 6),
                                  "final_deg": round(math.degrees(ax["th"]), 3), "max_deg": round(math.degrees(ax["th_max"]), 3),
                                  **({"seated": ax["seated"]} if ax["kind"] == "corner" else {})} for ax in self.axes},
            "per_hit_abs_med_deg": {k: round(float(np.median([abs(h[k]) for h in hs])), 4) for k in (hs[0] if hs else {})},
            "per_hit_abs_max_deg": {k: round(float(np.max([abs(h[k]) for h in hs])), 4) for k in (hs[0] if hs else {})},
            "lost": self.lost_at, "hits": len(self.hits),
            "total_turn_deg": round(math.degrees(float(np.linalg.norm(sum(ax["th"] * ax["a"] for ax in self.axes)))), 3),
            "assumed": {"squeeze_N": self.squeeze, "mu": MU, "mu_t_m": self.mu_t, "pad_m": L_PAD, "mu_tpu": MU_TPU,
                        "mu_t_tpu_m": MU_T_TPU, "backlash_deg": BACKLASH_DEG, "seat_deg": SEAT_DEG,
                        "reseat_s": RESEAT_S, "lost_deg": LOST_DEG}}
        return out
