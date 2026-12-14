"""Real-robot preflight for the motion side (self-check S6, gripper half; magic-number audit 12-08, batch B3).

Cheap checks of what the grab's gates rest on, run once at a real session's start (and printable on the Mac):

- every gripper calibration entry with its provenance; the ones still an estimate / unmeasured / a code default
  are WARN rows (fingers.calib_status) -- e.g. centre_offset_m and free_air_settle_err_m (unmeasured, 12-08);
- the gripper's `max_width_m` against what its command range can really open (shared.max_opening);
- the timing backend (toppra or the numpy fallback): a rehearsal timed one way and a real run timed another breaks
  "what runs is what was rehearsed" (MOT-55) -- reported so the runtime can compare;
- the grip log is writable (MOT-62).

Nothing here refuses: `report()` returns the rows and a list of warnings and logs them loudly. The runtime (batch B4,
real_g2 / the session start) decides what to do with them.

    python -m roplay.motion.preflight            # the G2 profile
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

from roplay.embodiment.profile import EmbodimentProfile

log = logging.getLogger(__name__)


def report(profile: EmbodimentProfile, grip_log: Optional[Path] = None, quiet: bool = False) -> Dict:
    """{"calib": [rows], "grippers": {ee: {...}}, "timing_backend": str, "grip_log": {...}, "warnings": [str]}."""
    from roplay.motion import timing
    from roplay.motion.fingers import calib_status
    from roplay.motion.grip_log import robot_log_path
    from roplay.motion.shared import spec_max_opening

    warnings: List[str] = []
    rows = calib_status(profile)
    for r in rows:
        if r["state"] == "warn":
            warnings.append(f"gripper calib {r['key']} = {r['value']!r}: {r['provenance']}")
    grippers = {}
    for name, spec in profile.end_effectors.items():
        if not hasattr(spec, "open_command"):
            continue
        usable = spec_max_opening(spec)
        grippers[name] = {"max_width_m": spec.max_width_m, "usable_m": round(usable, 4)}
        if spec.max_width_m > usable + 1e-4:
            warnings.append(f"{name}: profile max_width_m {spec.max_width_m * 1e3:.1f} mm > what the command range opens "
                            f"({usable * 1e3:.1f} mm): the planner uses {usable * 1e3:.1f} mm")
    if timing.BACKEND != "toppra":
        warnings.append(f"motion timing backend is {timing.BACKEND!r} (toppra missing): moves are timed by the fallback")
    path = Path(grip_log) if grip_log else robot_log_path()
    gl = {"path": str(path), "writable": _writable(path)}
    if not gl["writable"]:
        warnings.append(f"grip log {path} is not writable: real grip records would be lost")
    out = {"calib": rows, "grippers": grippers, "timing_backend": timing.BACKEND, "grip_log": gl, "warnings": warnings}
    if not quiet:
        for w in warnings:
            log.warning("preflight: %s", w)
    return out


def _writable(path: Path) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a"):
            pass
        return True
    except OSError:
        return False


def main() -> None:
    import argparse
    import json

    from roplay.embodiment.profile import load_profile

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--profile", default="agibot_g2_omnipicker")
    a = ap.parse_args()
    out = report(load_profile(a.profile), quiet=True)
    for r in out["calib"]:
        print(f"{'WARN' if r['state'] == 'warn' else ' ok '}  {r['key']:26s} {json.dumps(r['value']):>10s}  {r['provenance']}")
    print("grippers:", out["grippers"])
    print("timing backend:", out["timing_backend"], "| grip log:", out["grip_log"])
    for w in out["warnings"]:
        print("WARN", w)


if __name__ == "__main__":
    main()
