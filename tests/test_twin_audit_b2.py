"""Audit B2 (12-08) small twin fixes: named rehearsal constants (SIM-36/40), the rehearsed segment's pause read from
the recording's own tick period (SIM-43), the bin checked against items by height overlap (SIM-22), one grasp
tolerance with motion (B3 handed on: sim/skills.GRASP_TOL), the release opening named."""

import pytest

from roplay.sim.tabletop import BinMeas, ItemMeas, TableMeas, TabletopMeas, resolve_overlaps


def _cmd(dt: float, n_move: int = 6, n_still: int = 3, gap_at=None):
    """A command log: a move of n_move ticks (0.01 rad per tick), then still, then another move; ticks dt apart
    (a pause of 5 dt before tick `gap_at`)."""
    q, t, x = [], [], 0.0
    for k in range(2 * n_move + n_still):
        moving = k < n_move or k >= n_move + n_still
        x += 0.01 if moving else 0.0
        q.append([x])
        t.append((t[-1] if t else 0.0) + (5 * dt if k == gap_at else dt))
    marks = [(0, "pick:reach"), (n_move + n_still, "pick:grasp")]
    return {"cmd": {"marks": marks, "t": t, "q": q, "names": ["j"], "const": {}}}


@pytest.mark.parametrize("dt", (0.01, 0.02))
def test_rehearsed_segment_pause_follows_the_recordings_tick(dt):
    """SIM-43: a 100 Hz and a 50 Hz recording of the same motion give the same segment (the grasp blended on from the
    reach: no rest at its mark); before, at 50 Hz every tick (20 ms apart) counted as a pause (fixed 15 ms), so the
    segment was cut at the next mark. A real pause (5 ticks' gap) at the mark still ends it, at either rate."""
    from roplay.sim.rehearse import rehearsed_segment

    assert len(rehearsed_segment(_cmd(dt), "pick:reach")) == 15
    assert len(rehearsed_segment(_cmd(dt, gap_at=9), "pick:reach")) == 9


def test_rehearsal_constants_are_named():
    from roplay.sim import rehearse as R

    assert R.HOME_TOL_RAD == 0.02 and R.AT_HOME_RAD == 0.01 and R.SETTLE_AFTER_S == 0.3
    assert R.AT_HOME_RAD < R.HOME_TOL_RAD  # "already there" is tighter than "got home"


def _bin_meas(bin_z: float, bin_h: float):
    t = TableMeas(near_x=0.5, height=0.75, depth=0.8, length=1.6)
    # a can 15 mm into the bin's near wall (a fit error: OVERLAP_MAX 50 mm)
    can = ItemMeas(name="can_0", kind="can", shape="cylinder", dims=[0.033, 0.122], x=0.80, y=-0.13)
    b = BinMeas(x=0.80, y=-0.30, size=(0.30, 0.30, bin_h), z=bin_z)
    return TabletopMeas(table=t, bin=b, items=[can])


@pytest.mark.parametrize("bin_z,bin_h,checked", [
    (0.75, 0.12, True),   # on the table top: checked (as before)
    (0.70, 0.20, True),   # on a 5 cm box beside the items, rim above the table: checked now (was skipped: > 5 cm off)
    (0.0, 0.40, False),   # on the floor, rim below the table top: can't touch an item on the table
    (0.0, 0.90, True),    # a tall floor bin, rim above the table: its wall is beside the items (was skipped)
])
def test_bin_overlap_checked_by_height_span(bin_z, bin_h, checked):
    out, said = resolve_overlaps(_bin_meas(bin_z, bin_h))
    pulled = any(s.startswith("bin:") for s in said)
    assert pulled == checked, said
    if checked:
        assert out.bin.size[1] < 0.30  # its wall moved back off the can, the can stayed where seen
        assert out.items[0].y == pytest.approx(-0.13)


def test_one_grasp_tolerance_and_named_release_opening():
    from roplay.motion.shared import GRASP_TOL_M
    from roplay.sim import skills

    assert skills.GRASP_TOL == GRASP_TOL_M  # B3: the twin's grasp gate is the planner's and the real gate's rule
    assert skills.RELEASE_OPEN_MARGIN_M == 0.03 and skills.RELEASE_OPEN_MAX_M == 0.12
    import inspect

    assert "min(0.12," not in inspect.getsource(skills)  # the four literals are gone


def test_too_wide_reads_the_real_opening():
    """An item with no skill is refused as too wide against the gripper's real widest opening (the command's
    0.1178 m, motion/shared.max_opening), not the profile's 0.120: a 109 mm item was let through to the planner."""
    from roplay.embodiment import load_profile
    from roplay.motion.shared import max_opening
    from roplay.sim import skills

    P = load_profile("agibot_g2_omnipicker")
    ee = P.arms[next(iter(P.arms))].end_effector
    limit = max_opening(P, ee) - skills.WIDE_MARGIN_M
    assert limit < P.end_effectors[ee].max_width_m - skills.WIDE_MARGIN_M  # stricter than before
    assert 0.105 < limit < 0.109


def test_twin_segmenter_noise_off_is_exact_and_on_is_less_perfect():
    """EYE-76: SegNoise() changes nothing (the twin's exact masks, as before); with noise the masks' edges move,
    some masks drop out and scores spread -- deterministic per seed."""
    import numpy as np

    from roplay.perception.eyes.twin import SegNoise, TwinSegmenter

    meas = TabletopMeas(table=TableMeas(near_x=0.5, height=0.75), bin=BinMeas(x=1, y=0, size=(0.3, 0.3, 0.1)),
                        items=[ItemMeas(name=f"can_{k}", kind="can", shape="cylinder", dims=[0.033, 0.12], x=0.7,
                                        y=0.1 * k, rgba=[0.85, 0.1, 0.1, 1]) for k in range(20)])
    H, W = 60, 400
    masks = {}
    for k in range(20):
        m = np.zeros((H, W), bool)
        m[20:40, 20 * k + 4:20 * k + 16] = True
        masks[f"can_{k}"] = m
    enc = {"masks": masks, "shape": (H, W)}
    boxes = [(20 * k + 4, 20, 20 * k + 15, 39) for k in range(20)]
    exact = TwinSegmenter(None, meas).boxes(enc, boxes)
    assert all(m.score == 0.95 and (m.mask == masks[f"can_{k}"]).all() for k, m in enumerate(exact))
    same = TwinSegmenter(None, meas, noise=SegNoise()).boxes(enc, boxes)
    assert all((a.mask == b.mask).all() and a.score == b.score for a, b in zip(exact, same))
    nz = SegNoise(edge_px=2, dropout=0.2, score_jitter=0.1, seed=3)
    noisy = TwinSegmenter(None, meas, noise=nz).boxes(enc, boxes)
    dropped = sum(m.score == 0.0 for m in noisy)
    assert 0 < dropped < 20
    kept = [(k, m) for k, m in enumerate(noisy) if m.score > 0]
    assert any(m.mask.sum() != masks[f"can_{k}"].sum() for k, m in kept)  # edges moved
    assert len({round(m.score, 3) for _, m in kept}) > 1  # scores spread
    again = TwinSegmenter(None, meas, noise=nz).boxes(enc, boxes)
    assert [m.score for m in again] == [m.score for m in noisy]  # deterministic per seed
    said = TwinSegmenter(None, meas, noise=nz).text(enc, "the red can")
    assert 0 < len(said) < 20
