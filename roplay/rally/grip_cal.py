"""pp6 (12-16, twin only): the grip's hold calibrated to robot 1 (12-15), and the candidate holds for the morning.

Robot facts (12-15, `docs/ping_pong_session_1214.md` "12-16 fixes"):
* vendor gripper force 0.85 of 30 N full scale (`default_force_data`): squeeze ~25.5 N; a close to -0.07 held the sleeve
  at -0.115 with effort ~22.4 (the reading saturates) and the pads squashed ~10 mm;
* pushed side to side by hand, the paddle turns about the pinch axis (the line between the fingers, tool y) and stays
  turned: friction alone holds that axis -- run 8's fingertip pocket did not lock (the V tips only touch at their end
  line, and a line across the finger has nothing to bear on in a channel along the handle);
* the OmniPicker's tip segments sit on passive joints (hinge axes along tool x): the paddle flaps about x with them;
* after ~1 h of holding, the fingers read -0.069 at release (the close target): the TPU sleeve crept (or the paddle
  shifted) until the fingers reached their position target, where the squeeze relaxes to effort ~7 of ~22 (12-15
  runbook note: "a target at contact relaxes to ~7 and wiggles") -> ~8 N. `SQUEEZE_CREPT_N`.

The model (`axes`): three tool axes, each a GripSlip axis (roplay.rally.grip_slip):
    y  (pinch axis)   "friction": 2 x mu x N x r_patch (both fingers; r_patch = the mean distance of a uniform-pressure
                      patch from its centre), or "stop": friction inside +-backlash, then a wall bears (no re-seat)
    x  (tip hinges)   "passive": a spring k = TIP_K_NM_RAD x N / N(0.85) (from the 12-15 static face check) +
                      joint friction TIP_FRICTION_NM inside +-TIP_PLAY_DEG, then the linkage's end stop
    z  (approach)     seated (turning needs the fingers to open: run 7's z seat at this hold's mu)

Holds (`HOLDS`): the 12-15 sleeve as it behaved, the bare handle, and the candidates (cad/pingpong/):
    sleeve_now  the printed V-matched TPU sleeve, pocket not engaging: TPU on the fingers' pads, patch 20 x 12 mm
    bare        the bare handle on the V tips (run 8's line contact)
    flatcaps    Route A: printed fingertip caps that stay on the robot, a flat friction face (TPU 95A) 20 x 22 mm
    lipcaps     Route A+: the same caps with two PETG lips along the handle's edges (26.4 mm channel): the handle
                bears on a lip after ~1.2 deg (0.2 mm clearance over a 10 mm half-length), +0.8 deg compliance
    lock        Route B: the quick-release clamshell sleeve with deep fingertip slots (PETG): the finger's sides bear
                on the slot walls after ~1.5 deg (0.3 mm clearance over a 12 mm half-length)
Every number below is an assumption or an estimate, labelled; the ranges are what `scripts/analysis/grip_cal.py`
sweeps.
"""

from __future__ import annotations

import math
from typing import Dict, List

import numpy as np

FULL_SCALE_N = 30.0  # vendor OmniPicker force full scale (12-15 HAL config: force 0.85 ~ 25 N)
FORCE_NOW = 0.85  # 12-15 robot 1 `default_force_data`
SQUEEZE_CREPT_N = FULL_SCALE_N * FORCE_NOW * 7.0 / 22.4  # ~8 N: the squeeze once the fingers reach their target
TIP_PLAY_DEG = 5.0  # run 8 estimate of the V tips' play about x (plausible 3-8 deg)
TIP_K_NM_RAD = 3.0  # CALIBRATED (12-15 blade check): held still at grip B the face sat 1-3 deg off with gravity ~0.1-0.17
# N*m about x -> k ~ 0.15 N*m / 3 deg ~ 3 N*m/rad at force 0.85 (plausible 1.5-6); scaled with the squeeze
TIP_FRICTION_NM = 0.02  # ASSUMED: friction in the tip hinges (small; underactuated linkages run on plain bushings)
Z_SEAT_DEG = 1.5  # run 7's SEAT_DEG: a flat face seated between the pads
Z_HALF_W = 0.015  # run 7: the z seat's friction lever (half the section across the finger)
HAND_PUSH_NM = (0.3, 0.5)  # ESTIMATE: a finger push of 3-4 N at the blade's centre (11.6 cm) to edge (19 cm)


def patch_r(a: float, b: float, n: int = 81) -> float:
    """Mean distance from the centre of a uniform-pressure a x b rectangle (m): torsional friction = mu N patch_r."""
    u = (np.arange(n) + 0.5) / n - 0.5
    X, Y = np.meshgrid(u * a, u * b)
    return float(np.hypot(X, Y).mean())


def line_r(b: float) -> float:
    """A uniform line contact of length b about its middle: b / 4 (run 8's V tip)."""
    return b / 4.0


# name -> y-axis model (mu, contact radius m, kind, backlash deg) + provenance. mu ranges are swept by grip_cal.py.
HOLDS: Dict[str, dict] = {
    "sleeve_now": {"mu": 0.85, "mu_range": (0.6, 1.0), "r": patch_r(0.020, 0.012), "kind": "friction",
                   "why": "TPU 95A on the fingers' rubber (assumed mu 0.85, run 7); pads squash ~10 mm (12-15) -> a "
                          "20 x 12 mm patch (estimate, 20 x 5 .. 20 x 25 plausible); the pocket does not engage (12-15)"},
    "bare": {"mu": 0.425, "mu_range": (0.3, 0.6), "r": line_r(0.020), "kind": "friction",
             "why": "run 8: the V tips' 20 mm end lines on the lacquered handle (mu 0.425, grip_realism.md)"},
    "flatcaps": {"mu": 0.85, "mu_range": (0.6, 1.0), "r": patch_r(0.020, 0.022), "kind": "friction",
                 "why": "Route A: a TPU 95A face 20 x 22 mm on each finger, flat to the handle (the cap's wedge takes "
                        "out the V); TPU on lacquered wood mu 0.85 assumed"},
    "lipcaps": {"mu": 0.45, "mu_range": (0.35, 0.6), "r": patch_r(0.020, 0.022), "kind": "stop", "backlash_deg": 2.0,
                "why": "Route A+: PETG caps, lips 0.2 mm clear of the 26 mm handle over a 10 mm half-length = 1.15 "
                       "deg, + ~0.8 deg (rounded handle edges, PETG / linkage compliance); PETG on wood mu 0.45"},
    "lock": {"mu": 0.5, "mu_range": (0.35, 0.7), "r": patch_r(0.020, 0.015), "kind": "stop", "backlash_deg": 1.5,
             "why": "Route B: a PETG clamshell, fingertip slots 0.3 mm wider than the finger, 12 mm half-length "
                    "engaged -> 1.4 deg; PETG on the fingers' rubber mu 0.5 assumed"},
}


def squeeze_n(force_frac: float) -> float:
    return FULL_SCALE_N * float(force_frac)


def axes(hold: str, squeeze: float, mu: float = None) -> List[dict]:
    """GripSlip axes (tool frame) for a calibrated hold at squeeze N (newtons); `mu` overrides the hold's y friction."""
    h = HOLDS[hold]
    m = h["mu"] if mu is None else mu
    y = {"name": "y", "a": np.array([0.0, 1, 0]), "kind": h["kind"], "cap": 2 * m * squeeze * h["r"]}
    if h["kind"] == "stop":
        y.update(backlash=math.radians(h["backlash_deg"]), reseat=False)
    x = {"name": "x", "a": np.array([1.0, 0, 0]), "kind": "passive", "cap": TIP_FRICTION_NM,
         "k": TIP_K_NM_RAD * squeeze / squeeze_n(FORCE_NOW), "backlash": math.radians(TIP_PLAY_DEG), "reseat": False}
    z = {"name": "z", "a": np.array([0.0, 0, 1]), "kind": "stop", "cap": 2 * max(m, 0.425) * squeeze * Z_HALF_W,
         "backlash": math.radians(Z_SEAT_DEG)}
    return [y, x, z]


HAND_LET_GO_DEG = 10.0  # a person pushing the blade lets go once they see it turn this far


def push_test(ax: dict, I: float, tau_peak: float, ramp_s: float = 0.4, hold_s: float = 0.4, rel_s: float = 0.6) -> dict:
    """A hand push about one axis (quasi-static): the torque ramps to tau_peak, holds, ramps back to 0 and rests; the hand
    lets go once the paddle has turned HAND_LET_GO_DEG. Returns the peak and the residual turn (deg) -- "slips" = a
    turn that stays after the hand lets go."""
    from roplay.rally.grip_slip import SUB_S, GripSlip

    a = dict(ax, th=0.0, w=0.0, seated=False, th_max=0.0, I=I)
    s = object.__new__(GripSlip)
    t, T = 0.0, 2 * ramp_s + hold_s + rel_s
    peak, let_go = 0.0, False
    while t < T:
        let_go = let_go or abs(a["th"]) > math.radians(HAND_LET_GO_DEG)
        f = 0.0 if let_go else min(t / ramp_s, 1.0, max(0.0, (2 * ramp_s + hold_s - t) / ramp_s))
        tau = -tau_peak * f * a["a"]  # GripSlip's tau is what the hand must supply; the push is its opposite
        s._step(a, tau, SUB_S)
        peak = max(peak, abs(a["th"]))
        t += SUB_S
    res = math.degrees(a["th"])
    return {"tau_Nm": tau_peak, "peak_deg": round(math.degrees(peak), 2), "residual_deg": round(res, 2),
            "slips": abs(res) > 0.5 and ax["kind"] == "friction"}
