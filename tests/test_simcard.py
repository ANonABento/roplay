"""sim2-infra: scorecard v2 (simcard), the job sets / failure bank (simbench_jobs) and the stop counter."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

from roplay.runtime.navigation import simbench_jobs as J
from roplay.runtime.navigation import simcard


def _row(task="goto", ok=1, rep=0, floor="wood", noise=1.0, contacts=0, path=10.0, phantom=0, **kw):
    return {"task": task, "source": "proc", "seed": 1, "success": ok, "status": "done" if ok else "blocked",
            "repeat": rep, "world": {"floor": floor, "clutter": 3}, "knobs": {"noise": noise, "lockstep": True},
            "contacts_robot": contacts, "box_runovers": 0, "path_m": path, "phantom_stops": phantom,
            "wiggles_per_m": 0.1, **kw}


def test_buckets_take_any_knob_dict_and_split_by_task():
    rows = [_row(floor="carpet"), _row(task="follow", following=0.9, floor="tile"), _row(task="follow_to_table")]
    keys = simcard.bucket_keys(rows)
    assert "floor=carpet" in keys[0] and "floor=carpet|task=goto" in keys[0]
    assert "task=follow_to_table" in keys[2] and "noise=x1" in keys[0]
    assert not any(k.startswith("lockstep") for k in keys[0])


def test_bars_and_phantom_rate():
    card = simcard.build([_row(), _row(ok=0), _row(contacts=1, phantom=2, path=50.0)])
    a = card["buckets"]["all"]
    assert a["contacts"] == 1 and a["bars"]["contacts"] is False and card["hard_pass"] is False
    assert math.isclose(a["phantom_per_50m"], 2 * 50 / 70.0, rel_tol=1e-3)
    assert card["buckets"]["task=goto"]["bars"]["goto_success"] is False


def test_ci_from_repeats_and_the_gate():
    base_rows = [_row(ok=1, rep=r) for r in range(3) for _ in range(10)]
    base = simcard.build(base_rows)
    assert base["buckets"]["all"]["ci"]["success"] == 0.0
    same = simcard.compare(base, simcard.build(base_rows))
    assert same["gate_pass"]
    worse_rows = [_row(ok=int(i % 2 == 0), rep=r) for r in range(3) for i in range(10)]
    rep = simcard.compare(base, simcard.build(worse_rows))
    assert not rep["gate_pass"] and "all:success" in rep["worse"]
    hurt = simcard.compare(base, simcard.build(base_rows[:-1] + [_row(contacts=1, rep=2)]))
    assert "all:contacts" in hurt["worse"]


def test_sets_are_disjoint_and_hold_houses_out():
    tr = {(j["source"], j["seed"]) for j in J.set_jobs("train", 100)}
    te = {(j["source"], j["seed"]) for j in J.set_jobs("test", 100)}
    assert not tr & te
    assert all(s % J.N_SMALL_HOUSES >= J.HOLDOUT_HOUSE for src, s in te if src == "procthor")
    assert all(s % J.N_SMALL_HOUSES < J.HOLDOUT_HOUSE for src, s in tr if src == "procthor")
    jobs = J.with_repeats([{"task": "goto", "source": "proc", "seed": 1}], 3)
    assert [j["repeat"] for j in jobs] == [0, 1, 2]
    v = J.generator_version()
    assert v == J.generator_version() and len(v["hash"]) == 12
    assert J.check_frozen({"generator": v}) == []


def test_failure_bank_roundtrip(tmp_path):
    p = tmp_path / "bank.jsonl"
    rows = [_row(), _row(ok=0, why="something stayed in the way", station="shelf"),
            _row(contacts=1, contact_with=["low box [robot]"], station="table"),
            {"task": "follow", "status": "error", "why": "ValueError: x", "trace": 'File "fake_vendor.py", line 3'}]
    assert J.bank_add(rows, p) == 3
    assert J.bank_add(rows, p) == 0  # (kept once)
    kinds = [e["kind"] for e in J.bank_read(p)]
    assert kinds == ["unclassified", "real_bug", "fake_vendor_artefact"]
    assert len(J.bank_jobs(p)) == 2  # (the two goto failures are one job)
    assert json.loads(p.read_text().splitlines()[1])["cause"].startswith("contact x1")


def test_stop_counter_phantom_vs_person():
    from roplay.runtime.navigation.simbench_stops import StopCounter

    w = SimpleNamespace(vx=0.0, vy=0.0, wz=0.0, lock=__import__("threading").Lock())
    mon = SimpleNamespace(w=w, t0=0.0, target=None, _phist=[], cats={"static": [], "low": [], "person": []})
    sc = StopCounter(mon)
    t = 0.0

    def drive(v, secs, person=9.0):
        nonlocal t
        for _ in range(int(secs / 0.05)):
            t += 0.05
            w.vx = v
            x = mon._phist[-1][1][0] + v * 0.05 if mon._phist else 0.0
            mon._phist.append((t, (x, 0.0, 0.0)))
            del mon._phist[:-22]
            sc.sample(t, (x, 0.0, 0.0), 0.0, person)
    drive(0.5, 2.0)
    drive(0.0, 1.0)  # stops with nothing ahead ...
    drive(0.5, 1.0)  # ... and goes on: a phantom stop
    drive(0.0, 1.0, person=0.8)  # stops for a person
    drive(0.5, 1.0)
    drive(0.0, 1.0)  # the final stop: not counted
    assert (sc.stops, sc.phantoms) == (2, 1)


def test_stalled_lockstep_rows_are_dropped():
    ok = _row(clock={"clock": "lockstep", "stalls": 0})
    bad = _row(ok=0, clock={"clock": "lockstep", "stalls": 1})
    card = simcard.build([ok, bad])
    assert card["clock_invalid"] == 1 and card["buckets"]["all"]["success"] == 1.0


def test_classify_carried_contact_and_review_rules(tmp_path):
    """sim2-infra2 (bank review): a contact inherited from the station before (t~0, base still) is the bench's; a
    follow that ran out without following and a goto our watch gave up on with a truth path are real bugs."""
    carried = "furniture/wall [robot] t=0.0 at 2.43,4.47 fp(+0.40,-0.33) v=0.00 w=+0.00"
    driving = "furniture/wall [robot] t=9.7 at 2.86,4.20 fp(+0.40,-0.33) v=0.21 w=+0.00"
    assert J.carried(carried) and not J.carried(driving)
    assert not J.carried("low box [robot] t=0.6 at 7.60,4.28 fp(+0.40,+0.33) v=0.00 w=-1.00")  # (a turn: ours)
    done = dict(_row(ok=0, contacts=1, contact_with=[carried], station="shelf"), status="done", shortest_m=0.9)
    assert J.classify(done) == "fake_vendor_artefact"
    assert J.classify(dict(done, contact_with=[carried, driving], contacts_robot=2)) == "real_bug"
    assert J.classify(dict(done, body_contacts=1)) == "real_bug"
    assert J.classify(_row(task="follow", ok=0, status="stopped")) == "real_bug"
    assert J.classify(_row(ok=0, why="something stayed in the way", shortest_m=3.1)) == "real_bug"
    assert J.classify(_row(ok=0, why="something stayed in the way")) == "unclassified"  # (no truth path known)
    p = tmp_path / "bank.jsonl"
    J.bank_add([done], p)
    e = J.bank_read(p)[0]
    p.write_text(json.dumps(dict(e, kind="real_bug")) + "\n")  # (as the old rule banked it)
    assert J.bank_reclassify([done], p) == {"matched": 1, "changed": 1}
    assert J.bank_read(p)[0]["kind"] == "fake_vendor_artefact" and J.bank_read(p)[0]["kind_was"] == "real_bug"
    p.write_text(json.dumps(dict(e, kind="real_bug", kind_by="review")) + "\n")
    assert J.bank_reclassify([done], p)["changed"] == 0  # (a person's verdict stays)
