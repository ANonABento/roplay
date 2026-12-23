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

Run 8 (12-08 robot facts; opt-in `contact="vtip"`, rally_eval --grip-contact vtip): the real fingertips splay into a V
and only their end edges touch the 25 mm handle (wrist photo + the stall at -0.120 rad against the official meshes'
~17-18 mm there: docs/research/ping_pong_run8_1208/vtip.md). Each finger touches along a short line across its end
(TIP_LINE_M) instead of a flat pad, so:
    y (pads' normal)   friction, a line contact's torsion: 2 x mu N b / 4 (mu_t = MU_T_VTIP = 2.1 mm -> 0.106 N*m)
    third axis         (perpendicular to the handle and the pads' normal) the handle pivots about the two tip lines:
                       friction mu N d inside the V's free play (+-V_DEG, d = the section across the pads), then the
                       handle meets the finger further back ("stop" with backlash V_DEG, no re-seat: nothing pushes
                       it back to the middle of the V)
    handle axis        seated, as before (a flat face between the two lines)
Grips: "handle" = grip A (pads on the handle's thin edges, face normal = tool x); grip B = "in_hand" at twist 90 (pads
on the flat faces, face normal = the pads' normal; seated on the flats, not on corners); "tube" = run 8's plain TPU
tube round the handle as printed (no pocket, not V-matched: tip lines on TPU, mu 0.85); "sleeve" = V-matched faces
(full pad contact) with the fingertip pocket, as run 7.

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
# run 8: the V-tip contact (assumed / estimated; docs/research/ping_pong_run8_1208/vtip.md)
V_DEG = 5.0  # the fingers' V half-angle against the handle's faces (estimate; plausible 3-8 deg)
TIP_LINE_M = 0.020  # each fingertip's end edge touching the handle (the finger is ~22 mm wide; 20 mm effective)
MU_T_VTIP = MU * TIP_LINE_M / 4  # 2.1 mm: torsion of a uniform line contact about its middle, per unit normal force
CONTACTS = ("pad", "vtip")


def _skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def rotvec(v: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    K = _skew(v / th)
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def default_mu_t(cfg, contact: str = "pad") -> float:
    """The torsional friction length (m) the y axis holds with, per grip and contact (run 8)."""
    grip = mnt.grip_of(cfg)
    if grip == "tube":
        return MU_TPU * TIP_LINE_M / 4 if contact == "vtip" else MU_T_TPU
    return MU_T_VTIP if contact == "vtip" else MU_T


def across_pads(cfg) -> float:
    """The handle's (or the tube's) section across the pads, m (run 8: 26 mm in grip A, 25 mm in grip B)."""
    hx, _, hz = cfg.paddle_handle_box_m
    R_tool, _ = mnt.tool_in_blade(cfg)
    ty = R_tool[:, 1]  # the pads' normal in blade coords
    d = abs(ty[0]) * hx + abs(ty[2]) * hz
    if mnt.grip_of(cfg) == "tube":
        d += 2 * mnt.TUBE_WALL_M
    return float(d)


def grip_axes(cfg, squeeze: float = N_SQUEEZE, mu_t=None, contact: str = "pad") -> List[dict]:
    """The grip's axes (tool frame) with kind / capacity / backlash, per `paddle_grip` (squeeze N, pad torsion m;
    None = the grip's default) and the fingertip contact ("pad" = run 7's flat pads, "vtip" = run 8's V tips)."""
    if contact not in CONTACTS:
        raise ValueError(f"contact {contact!r}: one of {CONTACTS}")
    grip = mnt.grip_of(cfg)
    tilt, twist, _ = mnt.mount_of(cfg)
    N = squeeze
    MU_T = default_mu_t(cfg, contact) if mu_t is None else mu_t  # noqa: N806
    y, z, x = np.array([0.0, 1, 0]), np.array([0.0, 0, 1]), np.array([1.0, 0, 0])
    seat = math.radians(SEAT_DEG)
    # a flat face between the pads: turning about z (or tipping about x) needs the fingers to open -> held by the
    # geometry up to the pads' compliance (SEAT_DEG), re-seated by the squeeze
    z_seat = {"name": "z", "a": z, "kind": "stop", "cap": 2 * MU * N * 0.015, "backlash": seat}
    x_seat = {"name": "x", "a": x, "kind": "stop", "cap": N * L_PAD / 3, "backlash": seat}
    if grip == "sleeve":
        return [{"name": "y", "a": y, "kind": "stop", "cap": 2 * MU_T_TPU * N, "backlash": math.radians(BACKLASH_DEG)},
                {**z_seat, "cap": 2 * MU_TPU * N * 0.015}, x_seat]
    mu = MU_TPU if grip == "tube" else MU
    if contact == "vtip":  # run 8: the handle pivots about the two tip lines inside the V, then meets the fingers
        x_seat = {"name": "x", "a": x, "kind": "stop", "cap": mu * N * across_pads(cfg), "backlash": math.radians(V_DEG),
                  "reseat": False}
    if grip == "tube":
        return [{"name": "y", "a": y, "kind": "friction", "cap": 2 * MU_T * N}, {**z_seat, "cap": 2 * MU_TPU * N * 0.015}, x_seat]
    if grip == "in_hand":
        h = mnt.mount_rotation(tilt, twist)[:, 2]  # the handle in tool coordinates (tilt about y; twist leaves it)
        third = np.cross(y, h)
        hx, _, hz = cfg.paddle_handle_box_m
        on_flats = abs(math.remainder(twist, 90.0)) < 1e-9  # run 8: twist 0 / 90 = a flat face on the pads (seated)
        tw_ax = ({"name": "h", "a": h, "kind": "corner", "cap": 2 * MU * N * math.hypot(hx, hz) / 2,
                  "phi0": math.radians(twist), "sec_w": hx, "sec_t": hz} if not on_flats else {**z_seat, "name": "h", "a": h})
        return [{"name": "y", "a": y, "kind": "friction", "cap": 2 * MU_T * N}, tw_ax, {**x_seat, "name": "yxh", "a": third}]
    return [{"name": "y", "a": y, "kind": "friction", "cap": 2 * MU_T * N}, z_seat, x_seat]


def static_hold(cfg, R_blade: np.ndarray, gravity=(0.0, 0.0, -9.81), squeeze: float = N_SQUEEZE, mu_t=None,
                contact: str = "pad") -> Dict[str, dict]:
    """Run 8: the paddle held still at blade orientation R_blade (columns: blade axes in a frame whose `gravity` is
    given): per grip axis, the gravity torque the grip must hold about the TCP (N*m) and the axis' capacity. Used to
    keep a ready pose inside what a friction axis holds (scripts/analysis/natural_ready.py --hold-frac)."""
    R_tool_b, tcp = mnt.tool_in_blade(cfg)
    M, com_b, _ = mnt.inertia_about(cfg, np.zeros(3))
    r_t = R_tool_b.T @ (com_b - tcp)  # the payload's centre of mass from the TCP, tool frame
    Rt = R_blade @ R_tool_b  # tool axes in the given frame
    g_t = Rt.T @ np.asarray(gravity, float)
    tau = np.cross(r_t, M * g_t)  # gravity's torque on the payload about the TCP: the grip must hold -tau
    out = {}
    for ax in grip_axes(cfg, squeeze, mu_t, contact):
        out[ax["name"]] = {"kind": ax["kind"], "tau_Nm": round(float(abs(tau @ ax["a"])), 4), "cap_Nm": round(ax["cap"], 4)}
    return out


def corner_bias(phi: float, w: float, t: float, n: float = N_SQUEEZE) -> float:
    """The squeeze's torque on a w x t section turned phi off its flats (about its axis, toward phi = 0):
    W(phi) = w |cos phi| + t |sin phi|; tau = -n dW/dphi."""
    s = math.copysign(1.0, phi) if phi else 0.0
    return -n * (-w * math.sin(abs(phi)) + t * math.cos(abs(phi))) * s


class GripSlip(GripLoadLog):
    """GripLoadLog plus the relative rotation it implies (see the module doc). Read by RallyTwin._sync_paddle."""

    def __init__(self, tw, squeeze: float = N_SQUEEZE, mu_t=None, contact: str = "pad", trace: bool = False,
                 start: str = "start", hold: str = None, hold_mu: float = None):
        super().__init__(tw)
        # run 8: "start" (run 7) = the paddle can slip from the twin's first tick (the walk-up from the travel tuck to
        # the ready pose included); "serve" = from the first ball launched (the paddle seated at the ready pose, as
        # when it is handed to the robot there): the in-play loads only
        self.start = start
        self.squeeze, self.contact = squeeze, contact
        self.mu_t = default_mu_t(tw.cfg, contact) if mu_t is None else mu_t
        self.hold = hold
        if hold:  # pp6 (12-16): a hold calibrated to robot 1 (roplay.rally.grip_cal): passive tip hinges about x
            from roplay.rally import grip_cal

            self.axes = grip_cal.axes(hold, squeeze, hold_mu)
        else:
            self.axes = grip_axes(tw.cfg, squeeze, self.mu_t, contact)
        self.trace = {"t": [], "tau": [], "hit_t": [], "hit_L": []} if trace else None  # run 8: offline friction sweeps
        for ax in self.axes:
            ax["I"] = float(ax["a"] @ self.I_tcp() @ ax["a"])
            ax["th"], ax["w"] = 0.0, 0.0
            ax["seated"] = False
            ax["th_max"], ax["slips"] = 0.0, []
        self._last = None
        self.hit_slip: List[Dict[str, float]] = []
        self._pending = None
        self.lost_at = None
        self.face_err: List[float] = []  # run 8: the face normal's error from the slip, deg, at each hit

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
        n_t = self.R_tool_b.T @ np.array([0.0, 0.0, 1.0])  # the face normal, tool frame
        self.face_err.append(math.degrees(math.acos(float(np.clip(n_t @ (self.R() @ n_t), -1, 1)))))  # at this hit
        if self.trace is not None:
            self.trace["hit_t"].append(self._last if self._last is not None else 0.0)
            self.trace["hit_L"].append(Lt.copy())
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
        if kind == "corner":
            bias = corner_bias(ax["phi0"] + ax["th"], ax["sec_w"], ax["sec_t"])
        elif kind == "passive":  # pp6: a sprung passive joint (the tip hinges): spring toward 0, a stop at +-backlash
            bias, kind = -ax["k"] * ax["th"], "stop"
        else:
            bias = 0.0
        cap, I = ax["cap"], ax["I"]
        drive = a_need + bias
        c = ax.get("centre", 0.0)
        if ax["w"] == 0.0:
            if abs(drive) <= cap:
                if kind == "stop" and ax["th"] != c and ax.get("reseat", True):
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
        if self.start == "serve" and not self.tw.truths:
            self._last = now  # not armed yet: the paddle is seated at the ready pose when the first ball comes
            return
        if self.trace is not None:
            self.trace["t"].append(now)
            self.trace["tau"].append(np.asarray(tau, np.float32).copy())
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
            "face_err_at_hit_deg": {"med": round(float(np.median(self.face_err)), 3) if self.face_err else None,
                                    "p90": round(float(np.percentile(self.face_err, 90)), 3) if self.face_err else None,
                                    "max": round(float(max(self.face_err)), 3) if self.face_err else None},
            "contact": self.contact, "start": self.start, "hold": self.hold, "squeeze_N": round(self.squeeze, 2), "backlash_deg": {ax["name"]: round(math.degrees(ax.get("backlash", 0.0)), 2) for ax in self.axes},
            "assumed": {"squeeze_N": self.squeeze, "mu": MU, "mu_t_m": self.mu_t, "v_deg": V_DEG, "tip_line_m": TIP_LINE_M, "pad_m": L_PAD, "mu_tpu": MU_TPU,
                        "mu_t_tpu_m": MU_T_TPU, "backlash_deg": BACKLASH_DEG, "seat_deg": SEAT_DEG,
                        "reseat_s": RESEAT_S, "lost_deg": LOST_DEG}}
        return out

    def save_trace(self, path) -> None:
        """Run 8: the per-tick load (tool frame) and each hit's angular impulse, for offline friction sweeps
        (scripts/analysis/grip_threshold.py)."""
        if self.trace is None:
            return
        tr = self.trace
        np.savez_compressed(path, t=np.array(tr["t"], np.float64), tau=np.array(tr["tau"], np.float32).reshape(-1, 3),
                            hit_t=np.array(tr["hit_t"], np.float64), hit_L=np.array(tr["hit_L"], np.float64).reshape(-1, 3),
                            I=np.array([ax["I"] for ax in self.axes]), names=np.array([ax["name"] for ax in self.axes]),
                            a=np.array([ax["a"] for ax in self.axes]), kind=np.array([ax["kind"] for ax in self.axes]),
                            cap=np.array([ax["cap"] for ax in self.axes]),
                            backlash=np.array([ax.get("backlash", 0.0) for ax in self.axes]),
                            reseat=np.array([ax.get("reseat", True) for ax in self.axes]))


def replay(tr, scale: float = 1.0, lost_deg: float = LOST_DEG) -> dict:
    """Run 8: re-run the stick-slip on a saved trace (GripSlip.save_trace) with every "friction" axis' capacity x
    `scale`. Open loop: the turned paddle's effect on later hits is not fed back (in the twin it changes the ball's
    contact a little). Returns the max / final turn (deg) and when the paddle was lost (s, None if never)."""
    axes = []
    for i in range(len(tr["names"])):
        k = str(tr["kind"][i])
        if k == "corner":
            raise ValueError("replay: corner axes (a twisted in-hand grip) are not supported")
        axes.append({"name": str(tr["names"][i]), "a": np.asarray(tr["a"][i], float), "kind": k, "I": float(tr["I"][i]),
                     "cap": float(tr["cap"][i]) * (scale if k == "friction" else 1.0), "backlash": float(tr["backlash"][i]),
                     "reseat": bool(tr["reseat"][i]), "th": 0.0, "w": 0.0, "seated": False, "th_max": 0.0})
    s = object.__new__(GripSlip)
    s.axes = axes
    t, tau = np.asarray(tr["t"]), np.asarray(tr["tau"], float)
    ht, hL = list(np.asarray(tr["hit_t"])), np.asarray(tr["hit_L"], float)
    hi, last, lost, turn_max = 0, None, None, 0.0
    for k in range(len(t)):
        now = float(t[k])
        while hi < len(ht) and last is not None and ht[hi] <= last + 1e-12:  # a hit lands between ticks
            for ax in axes:
                ax["w"] += float(hL[hi] @ ax["a"]) / ax["I"]
            hi += 1
        dt = 0.0 if last is None else max(0.0, now - last)
        last = now
        n = max(1, int(math.ceil(dt / SUB_S)))
        for ax in axes:
            for _ in range(n):
                s._step(ax, tau[k], dt / n)
        turn = math.degrees(float(np.linalg.norm(sum(ax["th"] * ax["a"] for ax in axes))))
        turn_max = max(turn_max, turn)
        if lost is None and turn > lost_deg:
            lost = now
    return {"scale": scale, "turn_max_deg": round(turn_max, 3), "turn_final_deg": round(turn, 3) if len(t) else 0.0,
            "lost_t": lost, "axes_max_deg": {ax["name"]: round(math.degrees(ax["th_max"]), 3) for ax in axes}}
