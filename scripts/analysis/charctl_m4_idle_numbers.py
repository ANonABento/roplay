"""Character controller M4: the vendor numbers the idle layer's breath is made of (configs/gestures/character.yaml
`idle`). Reads the vendor's idle clip(s) (registry_vendor_full/vendor_idle_*.yaml, the robot's own 100 Hz rows in
params.motion.track) and the vendor wave's waist (the vendor's only torso micro-motion: idle_v1 moves the head only).

    python scripts/analysis/charctl_m4_idle_numbers.py [registry_dir] > results/charctl/m4_idle_numbers.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml

from roplay.factory.gesture.timing import decode

REG = Path("~/roplay_data/gestures/registry_vendor_full").expanduser()
STILL = 0.1  # a still span: joint-space speed under this share of the clip's peak (clip_phases.STILL_RATIO)
MIN_STILL_S = 0.2  # still spans shorter than this are not reported


def track(path: Path):
    p = yaml.safe_load(path.read_text())["params"]
    return list(p["joints"]), decode(p["motion"]["track"]), float(p["motion"]["fps"])


def axis(x: np.ndarray, fps: float) -> dict:
    v = np.gradient(x) * fps
    xc = x - x.mean()
    F = np.abs(np.fft.rfft(xc * np.hanning(len(xc))))
    fr = np.fft.rfftfreq(len(xc), 1.0 / fps)
    top = (np.argsort(F[1:])[::-1][:3] + 1)
    return {"from_start_min": round(float((x - x[0]).min()), 4), "from_start_max": round(float((x - x[0]).max()), 4),
            "p2p": round(float(np.ptp(x)), 4), "rms": round(float(x.std()), 4),
            "peak_speed": round(float(np.abs(v).max()), 4), "fft_top_periods_s": [round(1.0 / fr[k], 2) for k in top]}


def main(argv=None) -> int:
    reg = Path(argv[0]).expanduser() if argv else REG
    out = {"registry": str(reg), "idle": {}, "waist": {}}
    for f in sorted(reg.glob("vendor_idle_*.yaml")):
        J, M, fps = track(f)
        s = np.linalg.norm(np.gradient(M, axis=0), axis=1) * fps
        still = s < STILL * s.max()
        runs, a = [], None
        for i, b in enumerate(list(still) + [False]):
            if b and a is None:
                a = i
            elif not b and a is not None:
                if (i - a) / fps >= MIN_STILL_S:
                    runs.append([round(a / fps, 2), round((i - a) / fps, 2)])
                a = None
        out["idle"][f.stem] = {"duration_s": round(len(M) / fps, 2), "joints": {j: axis(M[:, k], fps) for k, j in enumerate(J)},
                               "still_spans_s": runs}
    for name in ("vendor_wave_one_hand", "vendor_wave_two_hand", "vendor_thinking"):
        f = reg / f"{name}.yaml"
        if f.exists():
            J, M, fps = track(f)
            out["waist"][name] = {j: axis(M[:, k], fps) for k, j in enumerate(J) if "body" in j}
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
