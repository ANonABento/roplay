"""pp9: the swings' edge rule (SafetyGate.pose edge=, swing.SWING_EDGE_M): a paddle behind the end line but a few cm
from the table's end face passes the over-the-table clearance (+inf there) and must fail the edge rule."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from roplay.rally import safety_gate as G
from roplay.rally import swing
from roplay.rally.geometry import TABLE_X, TableFrame


def _gate(monkeypatch, corners_table):
    g = G.SafetyGate.__new__(G.SafetyGate)
    g.cfg = SimpleNamespace(table_clearance_m=0.12, net_clearance_m=0.15)
    g.kin = SimpleNamespace(fk=lambda q: (np.zeros(3), np.eye(3)))
    g.table = TableFrame(np.eye(3), np.zeros(3))
    monkeypatch.setattr(G, "paddle_corners", lambda pos, R, cfg: np.asarray(corners_table, float))
    return g


def test_edge_rule_catches_the_paddle_by_the_end_face(monkeypatch):
    # every corner 5 cm behind the robot's end line (x = -TABLE_X), at the top's height: never "over the table"
    near = [[-TABLE_X - 0.05, y, 0.0] for y in (-0.1, 0.1)]
    g = _gate(monkeypatch, near)
    assert g.pose({}, swing.FAST_MARGIN).ok  # the old rule: +inf over-the-table clearance
    r = g.pose({}, swing.FAST_MARGIN, edge=0.12)
    assert not r.ok and r.reason == "too_close_to_table" and "edge" in r.detail
    far = [[-TABLE_X - 0.13, y, 0.0] for y in (-0.1, 0.1)]  # 13 cm back: clear of 12 cm (FAST_MARGIN not added)
    assert _gate(monkeypatch, far).pose({}, swing.FAST_MARGIN, edge=0.12).ok


def test_swings_use_the_edge_rule_by_default():
    assert swing.SWING_EDGE_M == 0.10 + swing.SWING_LAG_M
