"""Character controller M4: plan §2.6's good-motion score (roplay.factory.gesture.good_motion) for the vendor's clips
(their own 100 Hz rows: the reference) and for our factory clips as the factory's gate replays them (the generation
case from the reference pose in the open scene: way in, clip, way out, as the twin's joints moved).

    python scripts/analysis/charctl_m4_good_motion.py > results/charctl/m4_good_motion.json
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

VENDOR = Path("~/roplay_data/gestures/registry_vendor_full").expanduser()
OURS = [Path(p).expanduser() for p in ("~/roplay_data/gestures/registry_modular_core_envelope",
                                       "~/roplay_data/gestures/registry_modular_core")]
WORKERS = 6  # the brief's CPU budget


def vendor(path: Path) -> dict:
    from roplay.factory.gesture import clip_phases as C
    from roplay.factory.gesture import good_motion as G
    from roplay.factory.gesture.timing import decode

    p = yaml.safe_load(path.read_text())["params"]
    M, fps = decode(p["motion"]["track"]), float(p["motion"]["fps"])
    cut = C.cut_phases(decode(p["knots"]), float(p["tape_hz"]))
    r = fps / float(p["tape_hz"])
    tr = None if (cut.ready == 0 and cut.relax == cut.last) else (int(cut.ready * r), int(cut.relax * r))
    return {"clip": path.stem, **G.score(list(p["joints"]), M, 1.0 / fps, transports=tr, wave=G.is_wave(path.stem))}


def ours(path: str) -> dict:
    from roplay.factory.gesture import gate as GT
    from roplay.factory.gesture import worlds as W
    from roplay.factory.planner.stages import read_manifest

    m = read_manifest(Path(path))
    row = GT.run_case(m, "open", W.REFERENCE)
    return {"clip": f"{Path(path).parent.name}/{m.name}", "played_s": row["played_s"], "ok": row["ok"],
            "why": row["why"], **(row.get("style") or {"pass": None, "fails": ["not scored (did not run whole)"]})}


def main() -> int:
    out = {"vendor": [vendor(f) for f in sorted(VENDOR.glob("*.yaml"))]}
    files = [str(f) for d in OURS if d.is_dir() for f in sorted(d.glob("*.yaml"))]
    with ProcessPoolExecutor(WORKERS) as ex:
        out["ours"] = list(ex.map(ours, files))
    from roplay.factory.gesture import good_motion as G

    out["bars"] = G.bars()
    print(json.dumps(out, indent=1, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else str(x)))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("MUJOCO_GL", "egl")
    sys.exit(main())
