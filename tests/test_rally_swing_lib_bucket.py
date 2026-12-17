"""pp9: the robot path's swing library keyed and built at the session table snapped to a bucket (swing_lib.bucket_table),
so a table that moved a few mm between sessions reuses the library instead of a 4-13 min rebuild."""

from __future__ import annotations

import math

import numpy as np
import pytest

from roplay.rally import swing_lib as SL
from roplay.rally.geometry import TableFrame


def _yawed(dx=0.0, dy=0.0, yaw_deg=0.0, base=(-2.134, 0.30, -0.719)):
    t = TableFrame.behind_end(standoff=0.0, y=0.0, yaw=math.radians(yaw_deg))
    return TableFrame(t.R, np.array(base) + np.array([dx, dy, 0.0]))


def test_tables_a_few_mm_apart_share_a_bucket_and_far_ones_dont():
    a, b = SL.bucket_table(_yawed(yaw_deg=-8.02)), SL.bucket_table(_yawed(0.003, -0.002, -8.1))
    assert np.array_equal(a.t, b.t) and np.array_equal(a.R, b.R)
    c = SL.bucket_table(_yawed(0.02, 0.0, -8.02))  # 2 cm: another bucket
    d = SL.bucket_table(_yawed(0.0, 0.0, -9.0))  # 1 deg: another bucket
    assert not np.array_equal(a.t, c.t) and not np.allclose(a.R, d.R)
    # the snapped table is within half a bucket of the real one
    real = _yawed(0.003, -0.002, -8.1)
    assert np.abs(b.t - real.t).max() <= SL.TABLE_BUCKET_M / 2 + 1e-12
    ang = math.degrees(math.acos(min(1.0, (np.trace(b.R @ real.R.T) - 1) / 2)))
    assert ang <= SL.TABLE_BUCKET_DEG * math.sqrt(3) / 2 + 1e-9
    assert np.allclose(b.R @ b.R.T, np.eye(3)) and np.isclose(np.linalg.det(b.R), 1.0)


def test_library_key_follows_the_bucket_on_the_robot_path():
    from roplay.rally.twin import RallyTwin
    import roplay.rally.rally_play as rp

    r = RallyTwin(seed=0, vel_override=1.5, stand_name="rally_stand", contact="published").rally
    ready = rp.ready_pose(r)
    t0 = SL.bucket_table(r.table)  # a bucket's centre: +-4 mm stays inside it, 2 cm doesn't
    keys = {}
    for dx in (0.0, 0.002, -0.004, 0.02):
        r.table = TableFrame(t0.R, t0.t + np.array([dx, 0.0, 0.0]))
        keys[dx] = SL.SwingLibrary._key(SL._AtTable(r, SL.bucket_table(r.table)), ready)
        if dx == 0.002:
            assert SL.SwingLibrary._key(r, ready) != keys[0.0]  # the old key: to the mm
    assert keys[0.0] == keys[0.002] == keys[-0.004] != keys[0.02]
    at = SL._AtTable(r, t0)
    assert at.kin is r.kin and at.cfg is r.cfg and at.gate.table is at.table  # everything else is the rally's


@pytest.mark.parametrize("bucket", [False, True])
def test_build_or_load_builds_at_the_snapped_table(monkeypatch, tmp_path, bucket):
    seen = {}

    class Stop(Exception):
        pass

    def fake_build(cls, src, ready, log):
        seen["table"] = src.table
        raise Stop

    monkeypatch.setattr(SL, "CACHE", tmp_path)
    monkeypatch.setattr(SL.SwingLibrary, "build", classmethod(fake_build))
    monkeypatch.setattr(SL.SwingLibrary, "_key", staticmethod(lambda rally, ready: "k"))
    monkeypatch.setattr(SL, "_AtTable", lambda rally, table: type("A", (), {"table": table})())
    real = _yawed(0.003, -0.002, -8.1)
    rally = type("R", (), {"table": real})()
    with pytest.raises(Stop):
        SL.SwingLibrary.build_or_load(rally, {}, bucket=bucket)
    want = SL.bucket_table(real) if bucket else real
    assert np.array_equal(seen["table"].t, want.t)


def test_bucketed_key_keeps_the_body():
    """robot_rig.build_rally's stance_tag (the frozen body) stays in the bucketed key: a library from another torso
    posture is never loaded because the snapped tables match."""
    from roplay.rally.twin import RallyTwin
    import roplay.rally.rally_play as rp

    r = RallyTwin(seed=0, vel_override=1.5, stand_name="rally_stand", contact="published").rally
    ready = rp.ready_pose(r)
    keys = []
    for tag in ("body:a=0.00", "body:a=0.30"):
        r.stance_tag = tag
        keys.append(SL.SwingLibrary._key(SL._AtTable(r, SL.bucket_table(r.table)), ready))
    assert keys[0] != keys[1]
