"""Demo 1 rehearsal state, with the moves replaced by receipts."""

from types import SimpleNamespace

import pytest

from roplay.runtime.g2.rehearsed import RehearsedSkills
from roplay.sim import rehearse
from roplay.sim.skills import SimSkills
from roplay.storage.schemas import Receipt
from roplay.voice.table_live import TableLive


@pytest.mark.parametrize("status, observed, expected", [
    ("done", (0.62, 0.24), (0.62, 0.24)),
    ("done", None, (0.65, 0.27)),
    ("failed", (0.62, 0.24), (0.62, 0.24)),
])
def test_next_rehearsal_uses_the_observed_bin_position(monkeypatch, status, observed, expected):
    item = SimpleNamespace(name="can_0", kind="can", shape="cylinder", dims=(0.06, 0.13), mass=0.08)
    obj = SimpleNamespace(object_id=item.name, pose=(0.7, 0.0))
    sk = RehearsedSkills.__new__(RehearsedSkills)
    sk.r = SimpleNamespace(scene=SimpleNamespace(items=[item]))
    sk.binned = [{"x": 0.7, "y": 0.4}]
    sk.held = None
    sk.on_real = None
    sk._weigh_at_rest = lambda _: None
    sk._tube = lambda _: None
    monkeypatch.setattr(SimSkills, "discard", lambda *_: Receipt(
        tool="discard", status=status, stage="release", say="Released.", data={"spot_xyz": (0.65, 0.27, 0.7)},
    ))

    live = TableLive.__new__(TableLive)
    live.skills = sk
    live._dc = object()  # the test supplies the drop verdict below

    def check(*_):
        if observed is None:
            return Receipt(tool="discard", status="done", say="Unchecked.", data={"checked": False})
        x_mm, y_mm = (round(n * 1000) for n in observed)
        return Receipt(tool="discard", status="done", say="In the bin.", data={
            "checked": True, "check": {"where": "bin", "bin_x_mm": x_mm, "bin_y_mm": y_mm},
        })

    live._checked = check
    live.wrap_drop_check()
    assert sk.discard(obj).ok
    assert [(b["x"], b["y"]) for b in sk.binned] == [(0.7, 0.4), expected]


@pytest.mark.parametrize("raise_during_pick", [False, True])
def test_a_failed_pick_clears_every_pending_drop_segment(monkeypatch, raise_during_pick):
    obj = SimpleNamespace(object_id="can_0")
    sk = RehearsedSkills.__new__(RehearsedSkills)
    sk.r = SimpleNamespace(now=lambda: 0.0)
    sk.lost = set()
    sk.before_real = sk.on_stage = sk.on_real = sk.held = None
    sk.gp = SimpleNamespace(allow_torso=False)
    sk._avoid = lambda _: []
    sk.rehearse_pick = lambda *_: (True, "", {"grip": "top_0", "drop": (0.65, 0.27, 0.7), "traj": {}})
    sk._use_arm_of = lambda _: None
    sk._remember = lambda *_: None
    sk._tube = lambda _: None
    names = ("next_drop", "next_carry", "next_lower", "next_retreat")
    monkeypatch.setattr(rehearse, "rehearsed_segment",
                        lambda _, name, **kw: [name] if name.startswith("discard:") else None)

    def pick(*_):
        assert all(getattr(sk, name) for name in names)
        sk.held = SimpleNamespace(item=obj.object_id)
        if raise_during_pick:
            raise RuntimeError("failed pick")
        return Receipt(tool="pick", status="failed", stage="lift", say="Missed.")

    monkeypatch.setattr(SimSkills, "pick", pick)
    if raise_during_pick:
        with pytest.raises(RuntimeError, match="failed pick"):
            sk.pick(obj)
    else:
        assert not sk.pick(obj).ok
    assert all(getattr(sk, name) is None for name in names)
    monkeypatch.setattr(SimSkills, "discard", lambda *_: pytest.fail("discard would plan an unchecked fallback"))
    result = sk.discard(obj)
    assert result.status == "refused" and result.data["holding"] == obj.object_id
