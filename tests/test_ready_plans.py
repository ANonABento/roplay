"""Ready plans (roplay.runtime.g2.ready_plans): the validity rules, the call-off, the eyes' kept frame. Quick: no
rehearsal runs here (the twin bench, roplay.orchestrator.three_twin --ready, runs the whole thing)."""

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from roplay.runtime.g2 import ready_plans as rp
from roplay.sim.tabletop import TabletopMeas

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "data" / "bench" / "three_twin_scenes_1206" / "demo_table_0.json"


def _meas() -> TabletopMeas:
    return TabletopMeas.model_validate(json.loads(SCENE.read_text())["meas"])


def _moved(meas, name, dx=0.0, dy=0.0, **kw):
    items = [it.model_copy(update={"x": it.x + dx, "y": it.y + dy, **kw}) if it.name == name else it for it in meas.items]
    return meas.model_copy(update={"items": items})


def test_tolerances_are_the_documented_ones():
    from roplay.runtime.g2.rehearsed import START_TOL

    assert rp.JOINT_TOL_RAD == START_TOL  # the rule today's path applies between a rehearsal and the real run
    assert rp.MOVED_TOL_M == 0.004  # the eyes' measured repeat, p90 (docs/roadmap.md, Results 12-09)


def test_same_scene_is_the_same():
    a = _meas()
    assert rp.scene_diff(a, a.model_copy(deep=True), item="can_0") is None


def test_the_plans_item_within_the_eyes_repeat_is_the_same_beyond_it_is_not():
    a = _meas()
    assert rp.scene_diff(a, _moved(a, "can_0", dx=0.003), item="can_0") is None
    w = rp.scene_diff(a, _moved(a, "can_0", dx=0.006), item="can_0")
    assert w and "moved" in w
    w = rp.scene_diff(a, _moved(a, "can_0", mass=(a.items[1].mass or 0.1) * 2), item="can_0")
    assert w and "differently" in w  # named / weighed differently: another rehearsal
    assert "isn't in" in rp.scene_diff(a, a.model_copy(update={"items": a.items[:1]}), item="can_0")


def test_a_box_turn_counts_at_its_corner():
    a = _meas()
    cube = next(i for i in a.items if i.shape == "box")
    half = 0.5 * np.hypot(cube.dims[0], cube.dims[1])
    ok = rp.scene_diff(a, _moved(a, cube.name, yaw=cube.yaw + 0.8 * rp.MOVED_TOL_M / half), item=cube.name)
    bad = rp.scene_diff(a, _moved(a, cube.name, yaw=cube.yaw + 1.5 * rp.MOVED_TOL_M / half), item=cube.name)
    assert ok is None and bad and "turned" in bad
    assert rp.scene_diff(a, _moved(a, cube.name, yaw=cube.yaw + np.pi), item=cube.name) is None  # half a turn: same box


def test_other_items_matter_only_near_the_path():
    a = _meas()
    other = "sock_roll_0"
    b = _moved(a, other, dx=0.05)
    assert rp.scene_diff(a, b, item="can_0") is not None  # no path: every thing counts
    far = np.array([[0.0, 0.9, 1.5, 0.05]])  # a path far from every item (and no camera views in the way)
    a2, b2 = a.model_copy(update={"views": []}), b.model_copy(update={"views": []})
    assert rp.scene_diff(a2, b2, path=far, near_m=0.05, item="can_0") is None
    it = next(i for i in a.items if i.name == other)
    near = np.array([[it.x, it.y, a.table.height + 0.05, 0.03]])
    assert rp.scene_diff(a2, b2, path=near, near_m=0.05, item="can_0") is not None
    new = a2.model_copy(update={"items": list(a2.items) + [it.model_copy(update={"name": "new_0", "x": it.x + 0.2})]})
    assert rp.scene_diff(a2, new, path=far, near_m=0.05, item="can_0") is None
    assert "new" in rp.scene_diff(a2, new, path=np.array([[it.x + 0.2, it.y, a.table.height, 0.03]]), near_m=0.05,
                                  item="can_0")


def test_a_thing_between_a_camera_and_the_path_counts():
    cams = [np.array([0.0, 0.0, 1.5])]
    path = np.array([[0.8, 0.0, 0.8, 0.02]])
    mid = np.array([[0.4, 0.0, 1.15]])  # on the camera's ray to the path, far from the path itself
    assert rp._near_mask(mid, np.array([0.03]), path, 0.05, cams)[0]
    assert not rp._near_mask(mid, np.array([0.03]), path, 0.05, [])[0]


def test_table_bin_and_views():
    a = _meas()
    t = a.model_copy(update={"table": a.table.model_copy(update={"height": a.table.height + 0.006})})
    assert "table" in rp.scene_diff(a, t, item="can_0")
    b = a.model_copy(update={"bin": a.bin.model_copy(update={"x": a.bin.x + 0.006})})
    assert "bin" in rp.scene_diff(a, b, item="can_0")
    if a.views:
        v = a.views[0]
        T = np.asarray(v.T, float).copy()
        T[0, 3] += 0.006
        moved = a.model_copy(update={"views": [v.model_copy(update={"T": T.tolist()})] + list(a.views[1:])})
        assert "camera" in rp.scene_diff(a, moved, item="can_0")


class _Skills:
    def __init__(self):
        self.P = SimpleNamespace(model_dump=lambda: {"name": "g2", "cap": 1.5})
        self.grip_log = SimpleNamespace(records=[])


def _plan(meas, joints, **inp):
    base = {"item": "can_0", "scene": meas, "look": meas, "joints": dict(joints), "pose_std": {"can_0": [0.009, 0.0]},
            "xy": (0.58, -0.14), "runs": [(["right"], [], False)], "avoid": [], "cap_rad_s": 1.5, "rest": None,
            "ready": False}
    base.update(inp)
    sk = _Skills()
    return rp.ReadyPlan(word="can", phrase="the can", oid="can_0", look_id="1", look_t=time.time(), scene_path="/x/scene.yaml",
                        meas=meas, inputs=base, result=({"ok": True}, [], []), fp=rp.fingerprint(sk), rehearse_s=1.0), sk, base


def test_mismatch_holds_every_input():
    m = _meas()
    j = {"a": 0.1, "b": -0.2}
    plan, sk, inp = _plan(m, j)
    assert rp.mismatch(plan, dict(inp), sk) is None
    assert "moved" in rp.mismatch(plan, dict(inp, joints={"a": 0.1 + 0.02, "b": -0.2}), sk)
    assert rp.mismatch(plan, dict(inp, joints={"a": 0.1 + 0.005, "b": -0.2}), sk) is None
    assert "avoid" in rp.mismatch(plan, dict(inp, avoid=["r:top"]), sk)
    assert "retry" in rp.mismatch(plan, dict(inp, runs=[(["left"], [], False)]), sk)
    assert "cap" in rp.mismatch(plan, dict(inp, cap_rad_s=0.3), sk)
    assert rp.mismatch(plan, dict(inp, ready=True), sk) is None  # ends at the start pose: may serve an order
    plan2, sk2, inp2 = _plan(m, j, ready=True)
    assert "ready pose" in rp.mismatch(plan2, dict(inp2, ready=False), sk2)
    assert "spread" in rp.mismatch(plan, dict(inp, pose_std={"can_0": [0.012, 0.0]}), sk)
    assert "table changed" in rp.mismatch(plan, dict(inp, scene=_moved(m, "can_0", dx=0.01)), sk)
    sk.grip_log.records.append({"grip": "r:top"})  # a real grip since: the grip memory changed
    assert "grip memory" in rp.mismatch(plan, dict(inp), sk)
    bad = rp.ReadyPlan(**{**plan.__dict__, "result": ({"ok": False}, [], [])})
    assert "didn't pass" in rp.mismatch(bad, dict(inp), _Skills())


def test_fingerprint_follows_the_settings(monkeypatch):
    sk = _Skills()
    a = rp.fingerprint(sk)
    monkeypatch.setenv("ROPLAY_SLIP_VETO", "1")
    assert rp.fingerprint(sk) != a


def test_run_cancellable_stops_at_the_next_call():
    flag = [False]
    seen = []

    def step():
        return 1

    def work():
        n = 0
        while True:
            n += step()
            seen.append(n)
            if n > 10_000_000:
                return "never"

    threading.Timer(0.2, lambda: flag.__setitem__(0, True)).start()
    t0 = time.time()
    with pytest.raises(rp.ReadyCancelled):
        rp.run_cancellable(work, flag)
    assert time.time() - t0 < 2.0 and seen
    import sys

    assert sys.gettrace() is None  # (the trace is gone after)


def test_cancel_kills_a_forked_rehearsal_at_once():
    from roplay.sim import rehearse_par

    if rehearse_par.workers() <= 0:
        pytest.skip("no worker processes here")
    sess = SimpleNamespace(_moves=0, real=False, look_secs=[])
    pl = rp.ReadyPlanner(sess)
    out = {}

    def slow():
        time.sleep(30)
        return "done"

    th = threading.Thread(target=lambda: out.setdefault("got", pl._rehearse(slow, "obj_1")))
    th.start()
    for _ in range(100):
        if pl._worker is not None:
            break
        time.sleep(0.05)
    t0 = time.time()
    assert pl.cancel("test")
    th.join(10)
    assert not th.is_alive() and out["got"] is None and time.time() - t0 < 5.0
    assert pl._phase == "idle" and pl._done.is_set()


def test_twin_eyes_kept_frame_names_as_a_look_does(tmp_path):
    from roplay.sim import gl

    if not gl.available():
        pytest.skip("no rendering here")
    import yaml

    from roplay.runtime.g2.eyes_look import TwinEyes

    m = _meas()
    eyes = TwinEyes(lambda: m, out=str(tmp_path))
    look = eyes.look("the can")
    kept = eyes.look_kept("the can")
    assert look.kind == kept.kind == "chosen" and look.chosen == kept.chosen
    a, b = (yaml.safe_load(Path(r.scene).read_text().split("\n", 1)[1]) for r in (look, kept))
    assert a == b  # the same frame named for the same phrase: the same scene
    assert eyes.find_kept(["the can", "the cube"]) == {"the can": [look.chosen], "the cube": eyes.find_kept(["the cube"])["the cube"]}
    from roplay.runtime.g2.freshlook import look_time

    assert abs(look_time(kept.scene) - eyes.kept["t0"]) < 1e-3  # its capture time is the frame's


def test_rehearsals_and_ready_plans_wait_for_the_head_to_come_back():
    """(12-11 head return) a look's head still turning back: the rehearsal waits before reading its start joints, and
    the background loop does no work (the head joints are part of every plan's start pose: mismatch holds them)."""
    from roplay.runtime.g2.rehearsed import RehearsedSkills
    from roplay.voice import table_live as TL

    calls = []
    gate = SimpleNamespace(head_busy=lambda: "capture_view.py pid 1, back in ~2 s",
                           wait_head=lambda gate=True: calls.append(gate) or 1.5)
    assert RehearsedSkills.head_settled(SimpleNamespace(r=SimpleNamespace(gate=gate))) is None and calls == [False]
    t = TL.TableLive.__new__(TL.TableLive)
    t.__dict__.update(_closed=False, down=None, brain=SimpleNamespace(tb=SimpleNamespace(world=SimpleNamespace(holding=None))),
                      skills=SimpleNamespace(held=None, activity=""), reflex=SimpleNamespace(paused_at=None), eyes=object(),
                      robot=SimpleNamespace(gate=gate))
    assert "head" in t.ready_idle()
    gate.head_busy = lambda: None
    assert t.ready_idle() is None


def test_an_aged_ready_look_keeps_its_plans_for_the_new_look_to_confirm():
    sess = SimpleNamespace(_moves=3, real=False, look_secs=[])
    pl = rp.ReadyPlanner(sess, relook_s=10.0)
    lk = {"moves": 3, "t": time.time() - 60, "paused": False, "scene": None}
    assert pl.stale(lk) and pl._only_old(lk)  # too old to keep using: look again, but confirm its plans
    assert not pl._only_old(dict(lk, moves=4)) and not pl._only_old(dict(lk, paused=True))


def test_d8_read_back_while_moving_is_off_by_default_and_needs_clear_words():
    from roplay.orchestrator import readback as R

    rb = R.ReadBack()
    assert rb.while_moving is False or R.WHILE_MOVING  # (off unless $ROPLAY_READBACK_WHILE_MOVING)
    rb.while_moving = False
    rb.start_while = lambda items: None
    assert "off" in rb.may_start(["can"])  # the flag off: ask first, as today
    rb.while_moving = True
    rb.start_while = None
    assert rb.may_start(["can"])  # no check of the words: ask first
    rb.start_while = lambda items: "'the cap' is none on the table"
    assert "cap" in rb.may_start(["cap"])
    rb.start_while = lambda items: None
    assert rb.may_start(["can"]) is None
    said = rb.announce(["can"])
    assert rb.pending is None and rb.confirmed == ["can"] and "can" in said and "?" not in said
    assert rb.block("fetch") is None  # nothing waits: the fetch may run
