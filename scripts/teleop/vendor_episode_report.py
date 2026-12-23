"""Summarise episodes recorded by vendor_teleop_record.py: length, the gripper's hold (how long, at what reading and
effort), and the right/left arm's peak joint speeds against our 0.3 rad/s cap. Optionally a contact sheet per episode.

    python scripts/teleop/vendor_episode_report.py ~/roplay_data/teleop_vendor/session_1214 [--sheets OUT_DIR]

A "hold" = the gripper closed at least HOLD_MIN_RAD from open for HOLD_MIN_S with the effort over HOLD_EFFORT
(fingers stalled on something and pushing). Effort is the OmniPicker end state's effort as the GDK gives it
(a full close on a can reads ~22; the empty hand reads 0-3).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

OPEN_RAD = -0.785
M_PER_RAD = 0.150  # roplay/runtime/g2/g2math.py: reading width = -angle x 0.150
HOLD_MIN_RAD = 0.05
HOLD_EFFORT = 5.0
HOLD_MIN_S = 1.0
CAP_RAD_S = 0.3


def holds(t, pos, eff):
    on = (pos - OPEN_RAD > HOLD_MIN_RAD) & (eff > HOLD_EFFORT)
    out, i = [], 0
    while i < len(on):
        if on[i]:
            j = i
            while j + 1 < len(on) and on[j + 1]:
                j += 1
            if t[j] - t[i] >= HOLD_MIN_S:
                seg = slice(i, j + 1)
                out.append({"from_s": round(float(t[i]), 1), "to_s": round(float(t[j]), 1),
                            "width_mm": round(float(-np.median(pos[seg]) * M_PER_RAD * 1e3), 1),
                            "effort_median": round(float(np.median(eff[seg])), 2),
                            "effort_min": round(float(eff[seg].min()), 2)})
            i = j + 1
        else:
            i += 1
    return out


def summarise(ep: Path) -> dict:
    meta = json.loads((ep / "meta.json").read_text())
    z = np.load(ep / "joints.npz")
    t = (z["t_ns"] - z["t_ns"][0]) / 1e9
    names = [str(n) for n in z["names"]]
    pos = z["position"]
    dt = np.diff(t)
    row = {"episode": ep.name, "seconds": meta.get("seconds"), "ended_by": meta.get("ended_by"),
           "max_gap_ms": round(float(dt.max() * 1e3), 0) if len(dt) else None}
    for side, tag in (("right", "_r_"), ("left", "_l_")):
        h = holds(t, z[f"grip_{side}_position"], z[f"grip_{side}_effort"])
        if h:
            row[f"holds_{side}"] = h
        arm = [k for k, n in enumerate(names) if f"arm{tag}" in n]
        if arm and len(dt):
            qd = np.abs(np.diff(pos[:, arm], axis=0)) / np.maximum(dt[:, None], 1e-3)
            peak = float(qd.max())
            if peak > 0.05:
                row[f"peak_{side}_rad_s"] = round(peak, 2)
                row[f"over_cap_{side}_s"] = round(float((qd.max(1) > CAP_RAD_S).sum() * np.median(dt)), 1)
    return row


def sheet(ep: Path, out: Path, cam: str = "hand_right_color", n: int = 12) -> None:
    import cv2

    d = ep / "cams" / cam
    fs = sorted(d.iterdir())
    if not fs:
        return
    idx = np.linspace(0, len(fs) - 1, n).astype(int)
    t0 = int(fs[0].stem)
    ims = []
    for i in idx:
        im = cv2.resize(cv2.imread(str(fs[i])), (320, 264))
        cv2.putText(im, f"{(int(fs[i].stem) - t0) / 1e9:.1f}s", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        ims.append(im)
    cols = 4
    rows = [np.hstack(ims[r * cols:(r + 1) * cols]) for r in range(len(ims) // cols)]
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / f"{ep.name}_{cam}.jpg"), np.vstack(rows))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("session")
    ap.add_argument("--sheets", default=None)
    ap.add_argument("--only", nargs="*", default=None, help="episode name prefixes, e.g. ep_009")
    a = ap.parse_args(argv)
    for ep in sorted(Path(a.session).expanduser().glob("ep_*")):
        if a.only and not any(ep.name.startswith(p) for p in a.only):
            continue
        if not (ep / "joints.npz").exists():
            print(json.dumps({"episode": ep.name, "open": True}))
            continue
        print(json.dumps(summarise(ep)))
        if a.sheets:
            sheet(ep, Path(a.sheets))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
