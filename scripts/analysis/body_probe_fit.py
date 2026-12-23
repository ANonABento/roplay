"""Fit the 12-12 waist / head servo probes: how the real torso and head follow a slow command (12-12).

    python scripts/analysis/body_probe_fit.py [~/roplay_data/gestures/vendor_src/probes/*.json]

Each probe (roplay/runtime/g2/waist_servo_probe.py, head_servo_probe.py on the Thor; records copied read-only from
/data/roplay/{waist,head}_servo_probe/) streamed one joint 0.05 rad out and back at 0.047 rad/s and recorded command
and measurement per tick. For each record: the pure dead time tau that best maps the command onto the measurement
(meas(t) ~ cmd(t - tau)), the best first-order lag, and the RMS error left by each and by no delay at all. Result
(12-12): the waist joints are a dead time of 0.12-0.155 s, the head 0.105 s (roplay.sim.g2_model.BODY_RESPONSE_MEASURED).
"""
import glob
import json
import os
import sys

import numpy as np

DEFAULT = os.path.expanduser("~/roplay_data/gestures/vendor_src/probes/*.json")
GRID_S = np.arange(0.0, 0.40, 0.005)  # the delays / time constants tried (s): well past anything seen


def series(rec: dict):
    """(t s, command, measurement) of the probed joint (a head record keeps all three head joints: the first moves)."""
    k = 0
    first = lambda x: x[k] if isinstance(x, list) else x  # noqa: E731
    t = np.array([x["t"] for x in rec["ticks"]], float)
    return t - t[0], np.array([first(x["cmd"]) for x in rec["ticks"]]), np.array([first(x["meas"]) for x in rec["ticks"]])


def rms(a: np.ndarray) -> float:
    return float(np.sqrt(np.mean(a * a)))


def fit(t: np.ndarray, c: np.ndarray, m: np.ndarray) -> dict:
    dead = min(((tau, rms(m - np.interp(t - tau, t, c))) for tau in GRID_S), key=lambda x: x[1])

    def lag(tc: float) -> np.ndarray:
        y = np.empty_like(c)
        y[0] = c[0]
        for k in range(1, len(c)):
            dt = t[k] - t[k - 1]
            y[k] = y[k - 1] + (dt / (tc + dt)) * (c[k - 1] - y[k - 1])
        return y

    first = min(((tc, rms(m - lag(tc))) for tc in GRID_S), key=lambda x: x[1])
    return {"dead_time_s": round(float(dead[0]), 3), "dead_rms_mrad": round(dead[1] * 1e3, 2),
            "first_order_s": round(float(first[0]), 3), "first_order_rms_mrad": round(first[1] * 1e3, 2),
            "no_delay_rms_mrad": round(rms(m - c) * 1e3, 2)}


def main(argv) -> int:
    for f in sorted(glob.glob(argv[0] if argv else DEFAULT)):
        rec = json.loads(open(f).read())
        print(os.path.basename(f), rec["joint"], json.dumps(fit(*series(rec))))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
