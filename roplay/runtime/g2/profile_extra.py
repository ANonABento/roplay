"""Profile sections the EmbodimentProfile model doesn't carry (audit 12-08, B4): `runtime_checks`, `scene_checks`,
`contact_watch` in configs/robots/<embodiment_id>.yaml. Read from the same file the profile came from; every value
comes back with where it came from (the profile, or the code default when the file has none -- a test fixture's
profile, another robot), so a receipt can say which numbers a check ran on.

Code defaults here equal the G2 profile's values (tests/test_b4_runtime_audit.py pins them): a profile without the
section gets the same checks, never none.
"""

from __future__ import annotations

import functools
from typing import Any, Dict, Tuple

import yaml

DEFAULTS: Dict[str, Dict[str, Any]] = {
    "runtime_checks": {"joint_state_rate_hz": 100.0, "joint_state_stale_periods": 10,
                       "joint_state_stale_travel_rad": 0.01},
    "scene_checks": {"table_height_m": (0.40, 1.20), "table_near_x_m": (0.10, 1.00), "table_min_size_m": 0.20,
                     "bin_min_opening_m": 0.05, "item_off_table_m": 0.03, "reach_margin_m": 0.10,
                     "max_look_age_s": 120.0, "table_jump_warn_m": 0.03},
    "head_motion": {"command_peak_ratio": 2.6},
    "contact_watch": {"track_rad": 0.10, "torque_nm": 6.0, "n_ticks": 3, "torque_skip": ["body_joint"],
                      "provenance": "code default (12-15 fit on real moves; logging only)"},
}


@functools.lru_cache(maxsize=8)
def _raw(embodiment_id: str) -> Dict[str, Any]:
    from roplay.embodiment.profile import ROBOT_CONFIG_DIR

    try:
        return yaml.safe_load((ROBOT_CONFIG_DIR / f"{embodiment_id}.yaml").read_text()) or {}
    except (OSError, yaml.YAMLError):
        return {}


def section(profile, name: str) -> Tuple[Dict[str, Any], str]:
    """(values, source) for one section: the profile file's values over the code defaults; source "profile" when
    the file has the section, else "code default"."""
    raw = _raw(str(getattr(profile, "embodiment_id", "") or ""))
    got = raw.get(name) if isinstance(raw.get(name), dict) else None
    out = dict(DEFAULTS[name])
    if got:
        out.update(got)
    return out, ("profile" if got else "code default")


def stale_s(profile) -> float:
    """S7: seconds of unchanged joint readings (while the command moves) that count as a stale state topic."""
    rc, _ = section(profile, "runtime_checks")
    return float(rc["joint_state_stale_periods"]) / float(rc["joint_state_rate_hz"])
