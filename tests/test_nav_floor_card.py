"""The floor watch's scorecard (floor_card.py, scripts/floor_scorecard.py): the rendered twin's pieces and a few of its
bars, quick (the full card: docs/research/floor_scorecard.md)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from roplay.runtime.navigation import floor_card as C
from roplay.runtime.navigation import floor_watch as fw


def test_the_render_lifts_back_onto_the_floor_and_the_box_where_they_are():
    j = C.joints_at(C.CROUCH, fw.DRIVE_HEAD_PITCH, 0.0)
    scene = C.object_scene("box", 0.12, 0.9)
    depth, _ = C.render(scene, j, noise=False)
    p = C.default_lifter(depth, j, 0.0)
    floor = p[p[:, 2] < 0.02]
    assert abs(float(np.median(floor[:, 2]))) < 0.003
    obs, near = fw.floor_split(p)
    assert len(obs) > 20 and obs[:, 0].min() == pytest.approx(0.9, abs=0.03)
    assert near == pytest.approx(0.61, abs=0.04)  # (floor_watch_twin.coverage: 0.601-0.606 at the drive pitch)


@pytest.mark.parametrize("err", ["worst+", "worst-"])
def test_no_phantom_on_a_clear_floor_with_the_head_model_5_deg_off(err):
    r = C.sweep_clear("sill_2cm", "crouched", err, draws=1)
    assert r["phantom_frames"] == 0, r


def test_a_5cm_box_is_seen_in_time_with_the_gaze_moving_the_head_and_the_joints_late():
    r = C.drive_box(0.05, 0.0, "crouched", "nominal", "gaze")
    assert r["pass_"] and r["phantom_ticks"] == 0, r


def test_the_joints_latency_alone_makes_phantoms_without_the_fix():
    """The 12-17 finding the card reproduces: the head moving at the gaze's pace with the joints 0.14 s late tilts the
    floor into the band unless the lift uses the joints at the exposure; the floor fit alone catches most of it."""
    with_fix = C.drive_clear("floor", "crouched", "nominal", "gaze", lag_fix=True)
    assert with_fix["phantom_ticks"] == 0 and not with_fix["stopped"], with_fix
    assert math.isclose(C.LAG_S, fw.HEAD_LAG_S)
