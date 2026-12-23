"""The vendor-teleop recorder's attempt boundaries (scripts/teleop/vendor_teleop_record.py Cutter), on real log
lines from robot 1 on 12-14: a reset ends an attempt; a vendor jump / stale-data cut that control comes back from
within the grace doesn't; one that nothing comes back from ends it after the grace."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "vendor_teleop_record", Path(__file__).resolve().parents[1] / "scripts/teleop/vendor_teleop_record.py")
vtr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vtr)

START = "W1214 16:40:45.000000  8116 cosbus_base.cpp:940] [teleop][cosbus_base]Takeover start detected, enabling control"
RESET = "W1214 16:40:42.972993  8116 cosbus_base.cpp:851] [teleop][cosbus_base]enable_takeover -> false: reset in progress"
JUMP = ("E1214 16:29:42.000000  8116 vr_utils.hpp:765] [teleop][vr utils] VR jump detected, disabling takeover. "
        "left_pos_delta=1.4m (thresh=0.15) right_pos_delta=0.635m (thresh=0.15)")
HARD = ("W1214 16:37:14.000000  8116 cosbus_base.cpp:851] [teleop][cosbus_base]enable_takeover -> false: "
        "VR raw hard-error (NaN/Inf/timestamp/frame)")
PENDING = ("W1214 16:19:04.000000  8116 cosbus_base.cpp:946] [teleop][cosbus_base]enable_takeover -> false: "
           "takeover pending detected, disabling control")


class FakeRec:
    def __init__(self):
        self.ep, self.events = None, []

    def start(self, line):
        self.ep = {}
        self.events.append("start")

    def stop(self, why, line=""):
        if self.ep is not None:
            self.events.append(f"stop:{why}")
        self.ep = None

    def mark(self, what):
        self.events.append("mark:" + what.split(":")[0].split(" after")[0])


def run(lines_at):
    rec = FakeRec()
    c = vtr.Cutter(rec, grace_s=5.0)
    for t, ln in lines_at:
        if ln is None:
            c.tick(t)
        else:
            c.line(ln, t)
    return rec.events


def test_reset_ends_an_attempt():
    assert run([(0, START), (30, RESET), (33, START), (50, RESET)]) == [
        "start", "stop:takeover ended", "start", "stop:takeover ended"]


def test_a_cut_that_resumes_is_one_attempt():
    ev = run([(0, START), (10, JUMP), (11, None), (12.5, START), (20, HARD), (22, START), (30, RESET)])
    assert ev == ["start", "mark:vendor cut", "mark:resumed", "mark:vendor cut", "mark:resumed", "stop:takeover ended"]


def test_a_cut_with_no_resume_ends_after_the_grace():
    ev = run([(0, START), (10, JUMP), (14, None), (15.5, None), (40, START)])
    assert ev == ["start", "mark:vendor cut", "stop:vendor cut, no resume", "start"]


def test_release_ends_it_even_while_a_cut_is_pending():
    ev = run([(0, START), (10, JUMP), (11, PENDING), (13, START)])
    assert ev == ["start", "mark:vendor cut", "stop:takeover ended", "start"]
