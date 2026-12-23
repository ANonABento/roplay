"""pp-robotpath (12-22): the person watch's moving-arm mask (head_depth.PersonWatch.motion_pad_s, ROPLAY_WATCH_MOTION_PAD;
off by default). A frame masked with joints read 30 ms before its capture misses a paddle moving at 3 m/s by 9 cm (past
PADDLE_PAD) and reads it as a person; with the pad the paddle is masked where it is / was within +- the pad at the speed
of the last frame."""

import numpy as np

from roplay.rally import head_depth as hd
from roplay.rally.geometry import TableFrame

SHOULDER = np.array([-1.6, 0.0, 0.3])
R_BLADE = np.eye(3)


def _blade_points(centre, step=0.01):
    u, v = np.meshgrid(np.arange(-0.075, 0.076, step), np.arange(-0.075, 0.076, step))
    return np.stack([centre[0] + u.ravel(), centre[1] + v.ravel(), np.full(u.size, centre[2])], 1)


def _watch(pad):
    w = hd.PersonWatch(SHOULDER, TableFrame(np.eye(3), np.zeros(3)), keep_s=1e9, robot_mask=False, gpu=False)
    w.motion_pad_s = pad
    return w


def _frames(w, speed=3.0, lag_s=0.03, fps=30.0):
    """Two frames of a blade moving along +y at `speed`; the watch gets the blade where it was lag_s earlier."""
    out = []
    for k in range(2):
        t = k / fps
        true = np.array([-1.2, -0.2 + speed * t, 0.4])
        read = true - np.array([0.0, speed * lag_s, 0.0])
        out.append(w.find_points(_blade_points(true), {}, read, t, R_BLADE, source="head_depth"))
    return out


def test_off_by_default():
    assert hd.MOTION_PAD_S == 0.0 and _watch(hd.MOTION_PAD_S).motion_pad_s == 0.0


def test_a_lagging_paddle_reads_as_a_person_without_the_pad_and_not_with_it():
    assert _frames(_watch(0.0))[1], "the 9 cm lag should leave the blade's edge unmasked"
    assert not _frames(_watch(0.035))[1]


def test_a_still_paddle_and_a_person_beside_it_are_unchanged():
    w = _watch(0.035)
    for t in (0.0, 0.033):  # the blade still: no speed, no extra mask
        hand = _blade_points(np.array([-1.2, 0.35, 0.4]))  # a hand-sized clump 35 cm beside the blade
        pts = w.find_points(np.concatenate([_blade_points(np.array([-1.2, 0.0, 0.4])), hand]), {},
                            np.array([-1.2, 0.0, 0.4]), t, R_BLADE, source="head_depth")
    assert len(pts) == 1 and pts[0].centre_table_m[1] > 0.25
