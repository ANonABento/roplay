"""Console Library: an operator-mode run asked above the evidence ceiling is rehearsed at the vendor's per-joint limits
(robot 12-12: the slider's robot mark became the vendor top 4.7 rad/s and RunSpec refused it)."""

import types

import pytest

pytest.importorskip("aiohttp")  # the console needs it (pyproject: its tests skip without it)

from roplay.factory.bench.spec import RunSpec  # noqa: E402
from roplay.factory.gesture.speeds import VENDOR_LIMITS  # noqa: E402
from roplay.runtime.g2.console import bench as B  # noqa: E402

SPEC = {"skill": "gestures_vendor_full/vendor_wave_one_hand", "scene": "empty", "speed_class": "near",
        "speed_rad_s": 4.7}


def bench(mode: str):
    cls = next(getattr(B, n) for n in dir(B) if isinstance(getattr(B, n), type) and hasattr(getattr(B, n), "vendor_spec"))
    o = cls.__new__(cls)
    o.c = types.SimpleNamespace(settings={"speed": mode})
    return o


def test_operator_above_ceiling_is_vendor_class():
    out = bench("operator").vendor_spec(SPEC)
    assert out["speed_class"] == VENDOR_LIMITS and out["speed_rad_s"] is None
    assert RunSpec.model_validate(out).speed_class == VENDOR_LIMITS


def test_under_ceiling_or_near_unchanged():
    assert bench("operator").vendor_spec({**SPEC, "speed_rad_s": 1.5}) == {**SPEC, "speed_rad_s": 1.5}
    assert bench("near").vendor_spec(SPEC) == SPEC  # near never sends it; RunSpec still refuses it there


def test_vendor_class_run_fits_in_operator_only():
    run = types.SimpleNamespace(spec={"speed_class": VENDOR_LIMITS, "speed_rad_s": None})
    assert bench("operator").speed_fits(run, {"mode": "operator", "cap_rad_s": 1.5, "link_m_s": 1.0}) is None
    assert bench("near").speed_fits(run, {"mode": "near", "cap_rad_s": 0.3, "link_m_s": 0.25}) is not None
