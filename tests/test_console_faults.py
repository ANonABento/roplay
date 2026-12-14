"""The robot's faults as alarms (plan console_redesign_1213 M3): FaultWatch's ISA-18.2 states, ack and shelve, NoData,
the vendor's log read on page open, fault injection in the fake feed, and every page told (events + the list)."""

import asyncio
import os
import time

import pytest

from roplay.runtime.g2 import vendor_faults as VF
from roplay.runtime.g2.console import faults as F

J = {"id": "joint:idx21_arm_l_joint1", "kind": "joint", "code": 0xFF57, "text": "idx21_arm_l_joint1 error 65367 (0xFF57)"}
E = {"id": "estop:left_arm", "kind": "estop", "code": 1, "text": "left arm e-stop"}


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _w():
    clk = Clock()
    return F.FaultWatch(clk), clk


def test_isa_states_raise_ack_return_to_normal():
    w, clk = _w()
    ch = w.update([J])
    assert [c[0] for c in ch] == ["data", "raised"] and w.recs[J["id"]]["state"] == F.UNACK
    assert w.update([J]) == []  # still there: no news
    w.ack(J["id"], "p1")
    r = w.recs[J["id"]]
    assert r["state"] == F.ACKED and r["acked_by"] == "p1"
    clk.t += 5
    ch = w.update([])
    assert ch[0][0] == "cleared" and J["id"] not in w.recs  # acked + gone: normal, into the history
    assert w.history[-1]["state"] == F.NORMAL and w.history[-1]["cleared_at"] == clk.t
    w.update([J])  # back: a new alarm, counted
    assert w.recs[J["id"]]["state"] == F.UNACK and w.recs[J["id"]]["count"] == 2


def test_a_fault_that_came_and_went_stays_until_seen():
    w, clk = _w()
    w.update([J])
    w.update([])
    r = w.recs[J["id"]]
    assert r["state"] == F.RTN_UNACK and not r["present"]  # cleared, not seen: still listed
    w.update([J])
    assert r["state"] == F.UNACK and r["present"] and r["count"] == 2
    w.update([])
    assert [x["id"] for x in w.ack(None, "p2")] == [J["id"]] and J["id"] not in w.recs  # ack all: back to normal


def test_shelve_expires_and_unshelve():
    w, clk = _w()
    w.update([J, E])
    assert w.shelve(J["id"], 15, "p1")["shelved_until"] == clk.t + 900
    assert w.expire() == []
    clk.t += 901
    assert [r["id"] for r in w.expire()] == [J["id"]] and w.recs[J["id"]]["shelved_until"] is None
    w.shelve(E["id"], 60, "p1")
    assert w.unshelve(E["id"])["shelved_by"] is None and w.unshelve(E["id"]) is None
    assert w.recs[E["id"]]["state"] == F.UNACK  # shelving silences; the state underneath goes on


def test_nodata_is_never_none():
    w, clk = _w()
    assert w.msg()["nodata"]  # nothing heard yet
    w.update([])
    assert not w.msg()["nodata"] and not w.check_data()
    clk.t += F.NODATA_S + 0.1
    assert w.check_data() and w.msg()["nodata"] and not w.check_data()  # said once
    assert w.update([])[0][0] == "data"


def test_list_order_unack_first():
    w, clk = _w()
    w.update([J])
    clk.t += 1
    w.update([J, E])
    w.ack(J["id"], None)
    assert [r["id"] for r in w.msg()["list"]] == [E["id"], J["id"]]


# --- the vendor's logs (glog), read on page open
def _glog(path, lines):
    with open(path, "w") as f:
        f.write("Log file created at: 2026/12/12 13:00:00\n")
        f.writelines(x + "\n" for x in lines)


def _stamp(t):
    lt = time.localtime(t)
    return time.strftime("%m%d %H:%M:%S", lt) + ".123456"


def test_scan_vendor_logs_folds_repeats_and_keeps_the_window(tmp_path):
    now = time.time()
    t1, t2, old = now - 600, now - 590, now - 7200
    _glog(tmp_path / "fault_manager.log.INFO.20261212-130000.1", [
        f"I{_stamp(old)}  4242 fault_manager.cpp:88] joint idx21 fault code : 65367",  # before `since`
        f"I{_stamp(t1)}  4242 fault_manager.cpp:88] joint idx21 fault code : 65367",
        f"I{_stamp(t2)}  4242 fault_manager.cpp:88] joint idx21 fault code : 65370",  # same line, other number
        f"I{_stamp(t2)}  4242 heartbeat.cpp:10] all good",
        f"E{_stamp(t2)}  4242 mc.cpp:5] mc has detected error from state 3, reject to exit STOP",
    ])
    res = F.scan_vendor_logs(now - 3600, now, str(tmp_path))
    assert res["read"] == ["fault_manager.log.INFO.20261212-130000.1"] and not res["partial"] and res["err"] is None
    rows = res["lines"]
    assert len(rows) == 2 and rows[0]["count"] == 2 and abs(rows[0]["first_at"] - t1) < 1
    assert "reject to exit STOP" in rows[1]["text"] and rows[1]["level"] == "E"
    w, _ = _w()
    recs = w.past(rows)
    assert all(r["state"] == F.RTN_UNACK and r["source"] == "vendor log" for r in recs)
    assert w.past(rows) == []  # read twice: listed once


def test_scan_says_when_it_could_not_read_back_far_enough(tmp_path):
    now = time.time()
    _glog(tmp_path / "mc_hal_app.log.INFO.x", [f"E{_stamp(now - 10)}  1 a.cpp:1] boom {i}" for i in range(2000)])
    res = F.scan_vendor_logs(now - 3600, now, str(tmp_path), tail=4096)
    assert res["partial"] and res["lines"] and res["lines"][0]["count"] < 2000
    assert F.scan_vendor_logs(0, now, str(tmp_path / "nope"))["read"] == []


# --- the fake robot's faults (feed.py --fake, fault_clear --fake)
def test_fake_vendor_schedule_latches_until_a_clear_after_the_cause(tmp_path):
    v = VF.FakeVendor(str(tmp_path / "v.json"))
    t0 = 100.0
    v.save({"faults": VF.parse_schedule("estop:left_arm@2+6,joint:idx21_arm_l_joint1=0xFF57@2,mc=0x0103040000000002@2", t0)})
    assert v.active(101) == []
    ids = lambda t: sorted(f["id"] for f in v.active(t))  # noqa: E731
    assert ids(103) == ["estop:left_arm", "joint:idx21_arm_l_joint1", "mc"]
    v.clear(VF.HAL_KINDS, now=104)  # the joint's cause ended at 102: cleared; the e-stop is still pressed
    assert ids(105) == ["estop:left_arm", "mc"]
    assert ids(109) == ["mc"]  # e-stop released: an e-stop never latches
    v.clear(VF.MC_KINDS, now=110)
    assert ids(111) == []
    with pytest.raises(ValueError):
        VF.parse_schedule("joint@x", 0)


def test_vendor_faults_read_matches_the_old_health_words():
    import types

    mc = types.SimpleNamespace(error_code=7, error_msg="boom")
    fs = VF.read(mc, {"left_arm_error": 5, "chassis_error": 0, "left_arm_estop": True},
                 [{"name": "idx21_arm_l_joint1", "error_code": 65367}, {"name": "x", "error_code": 0}],
                 {"left_end_state": {"end_states": [{"err_code": 3}]}})
    assert [f["id"] for f in fs] == ["mc", "wb:left_arm_error", "joint:idx21_arm_l_joint1", "gripper:left", "estop:left_arm"]
    assert VF.errors_of(fs) == ["motion control 0x7 boom", "left_arm_error=5", "idx21_arm_l_joint1 error 65367 (0xFF57)",
                                "left gripper error 3"]
    assert VF.estops_of(fs) == {"left_arm": True, "right_arm": False}


def test_fake_feed_reports_injected_faults(tmp_path, monkeypatch):
    monkeypatch.setenv("ROPLAY_FAKE_VENDOR", str(tmp_path / "v.json"))
    from roplay.runtime.g2.console import feed

    src = feed.FakeSource(str(tmp_path), "estop:right_arm@0+30")
    h = src.health()
    assert h["estop"]["right_arm"] and h["faults"][0]["id"] == "estop:right_arm" and h["errors"] == []
    assert feed.FakeSource(str(tmp_path), "estop:right_arm@0+30").health()["faults"]  # a restart keeps them


# --- the console: every page told
aiohttp = pytest.importorskip("aiohttp")
from test_console_server import _WS, console  # noqa: E402,F401


def _settle():
    async def go(f):
        f()
        for _ in range(20):
            await asyncio.sleep(0)
    return lambda f: asyncio.run(go(f))


def last(ws, t):
    return [m for m in ws.sent if m.get("t") == t][-1]


def test_a_robot_fault_reaches_every_page_as_an_event_and_the_list(console):
    c, ws, gate, run = console
    other = _WS()
    c.clients.add(other)
    _settle()(lambda: c.feed.on_health({"faults": [J], "errors": [J["text"]], "estop": {}}))
    for page in (ws, other):
        ev = [m for m in page.sent if m.get("t") == "event" and m["kind"] == "fault"]
        assert [(e["what"], e["id"], e["state"]) for e in ev] == [("raised", J["id"], F.UNACK)]
        lst = last(page, "faults")
        assert lst["list"][0]["id"] == J["id"] and not lst["nodata"]
        assert any("ROBOT FAULT" in (m.get("line") or {}).get("msg", "") for m in page.sent)


def test_any_page_acks_and_shelves_without_control(console):
    c, ws, gate, run = console
    other = _WS()
    c.clients.add(other)
    c.lease.take(c.page_of(ws))  # the first page has control; the other acks anyway
    _settle()(lambda: c.faults.on_health({"faults": [J, E]}))
    asyncio.run(c.command(other, {"cmd": "fault_ack", "id": J["id"]}))
    assert c.faults.watch.recs[J["id"]]["state"] == F.ACKED and c.faults.watch.recs[J["id"]]["acked_by"] == c.page_of(other)
    asyncio.run(c.command(other, {"cmd": "fault_shelve", "id": E["id"], "minutes": 7}))
    assert [m for m in ws.sent if m.get("kind") == "refusal"][-1]["cmd"] == "fault_shelve"
    asyncio.run(c.command(other, {"cmd": "fault_shelve", "id": E["id"], "minutes": 60}))
    assert c.faults.watch.recs[E["id"]]["shelved_until"]
    whats = [m["what"] for m in ws.sent if m.get("kind") == "fault"]
    assert whats == ["raised", "raised", "ack", "shelve"]
    asyncio.run(c.command(other, {"cmd": "fault_ack", "id": "nope"}))
    assert "no unacknowledged fault" in [m for m in ws.sent if m.get("kind") == "refusal"][-1]["why"]


def test_old_feed_health_still_counts():
    from roplay.runtime.g2.console.faultdesk import faults_of

    fs = faults_of({"errors": ["motion control 7"], "estop": {"left_arm": True, "right_arm": False}})
    assert [f["id"] for f in fs] == ["err:motion control 7", "estop:left_arm"]


def test_first_page_reads_the_vendor_log_for_the_unwatched_time(console, tmp_path):
    c, ws, gate, run = console
    d = tmp_path / "vlogs"
    d.mkdir()
    _glog(d / "fault_manager.log.INFO.1", [f"I{_stamp(time.time() - 60)}  1 fm.cpp:1] chassis fault code : 15"])
    c.faults.log_dir = str(d)

    async def go():
        await c.faults.page_opened(True)
        for _ in range(50):
            await asyncio.sleep(0.01)
            if c.faults.scan:
                break
    asyncio.run(go())
    assert c.faults.scan["found"] == 1 and c.faults.scan["read"] == ["fault_manager.log.INFO.1"]
    rec = next(r for r in c.faults.watch.recs.values() if r["source"] == "vendor log")
    assert rec["state"] == F.RTN_UNACK and "fault code" in rec["text"]
    assert [m["what"] for m in ws.sent if m.get("kind") == "fault"] == ["logged"]
    asyncio.run(c.faults.page_opened(False))  # a second page: no second read
    assert os.path.isdir(d)


def test_the_health_message_stamps_the_last_robot_report(console):
    """The list is pushed only on a change; the last report's time rides the 1 Hz health message, so a page can tell a
    fresh "no fault" from a stale one (polish 12-14 #3: "live · 38.8 s old" next to "no fault")."""
    c, ws, gate, run = console
    _settle()(lambda: c.feed.on_health({"faults": [], "errors": [], "estop": {}}))
    assert last(ws, "faults")["nodata_s"] == F.NODATA_S
    asyncio.run(c.health_tick())
    h = last(ws, "health")
    assert h["faults_at"] == c.faults.watch.data_at and h["faults_at"] is not None
