"""voice/table_live.py is split into modules beside it (table_common, table_reflex, and TableLive's methods as mixins in
table_ready, table_guard, table_looks, table_drop, table_early, table_fetch). This pins what the split must keep, as it
was in the one-file table_live.py (0c7d7ad4): every module-level name still importable from table_live, every TableLive
method, one shared object per name, and the readers of the names tests set on table_live staying in table_live.py.
Plus characterization tests for moved pieces no other test names."""

from __future__ import annotations

import ast
import inspect
import threading
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from roplay.voice import (table_common, table_drop, table_early, table_fetch, table_guard, table_live, table_looks,
                          table_ready, table_reflex)
from roplay.voice.table_live import LiveReflex, StampedEvent, TableLive

VOICE = Path(table_live.__file__).resolve().parent
NEW = [table_common, table_reflex, table_ready, table_guard, table_looks, table_drop, table_early, table_fetch]
MIXINS = [table_ready.ReadyMixin, table_guard.GuardMixin, table_looks.LooksMixin, table_drop.DropCheckMixin,
          table_early.EarlyMixin, table_fetch.FetchMixin]

NAMES = [  # table_live.py's module-level names before the split (imports included)
    "Any", "BUMPED_SAY", "CLEAR_PHRASE", "CLEAR_WORD", "CONTACT_TRIP", "Callable", "DATA", "Dict", "EARLY_ENV",
    "EARLY_WAIT_S", "FRAME_WAIT_FIRST_S", "FRAME_WAIT_MAX_S", "FRAME_WAIT_MIN_S", "FRAME_WAIT_X", "FRESH_TOOLS",
    "LOOK_GRACE_S", "List", "LiveReflex", "MEASURED_MIN", "NEXT_AHEAD_ENV", "NO_RECOVER", "OPERATOR_STOPS",
    "Optional", "PRELOOK_MAX_AGE_S", "Path", "QUEUE_MAX", "READBACK", "SCENE_REFUSED", "SEEN_WAIT_MIN_S",
    "SETTLE_MAX_S", "SETTLE_POLL_S", "SLOW_LOOK_LINE", "SLOW_LOOK_X", "STAGE_LINES", "STALE_JOINTS", "STALE_S",
    "STILL_TOOLS", "StampedEvent", "TORSO", "TUBE_TRIP", "TUBE_TRIPS_RECOVER", "TWIN_ON_TABLE_TOL_M", "TWIN_TRUTH",
    "TableLive", "Tuple", "_GDK_KEEP", "_far_hit", "_real_robot", "_save_home", "_scene_items", "annotations",
    "early_rehearse_on", "json", "library_words", "log", "logging", "math", "next_ahead_on", "os", "p95",
    "real_frame", "sys", "threading", "time",
]
METHODS = [  # TableLive's own attributes before the split
    "__init__", "_adopt", "_arm_error", "_arm_joints", "_away_from_home", "_before_real", "_call_guarded",
    "_checked", "_claim_early", "_claim_prelook", "_clear_done", "_clear_pick", "_closer_look", "_drop_checker",
    "_early_look_start", "_early_next_word", "_early_watch", "_early_why_not", "_eyes_fetch", "_eyes_look",
    "_eyes_look_now", "_eyes_pick", "_fetch_one", "_gate_ok", "_go_home", "_grab", "_grab_after", "_guarded",
    "_hear_scene", "_holding", "_look_for", "_look_ok", "_looked_word", "_need_bin", "_next_ahead_claim",
    "_next_ahead_start", "_next_queued", "_no_recover", "_on_motion", "_one_mover", "_phrase",
    "_prebuild_drop_check", "_queue_stop", "_receipts", "_recover_home", "_refuse_gate", "_refuse_stale",
    "_rehearse_early", "_run_early", "_run_prelook", "_said_word", "_same_item", "_same_thing", "_save", "_say",
    "_scene_refused", "_set_scene", "_settle", "_skippable", "_slow_look", "_stage", "_stale", "_twin_truth",
    "_use_eyes", "_wait_before", "_wrap_labels", "_write_record", "attach_gestures", "call", "close",
    "early_running", "frame_wait_s", "gesture_busy", "gesture_scene", "grab_before", "item_words", "look_expect_s",
    "look_status", "on_system", "open", "pick_real", "pick_rehearsed", "preflight", "prelook", "readback_seen",
    "readback_wait_s", "ready_hold", "ready_idle", "ready_words", "start_ready", "twin_frame", "twin_table",
    "wrap_drop_check",
]
STATIC = ["_said_word", "_same_item", "_same_thing"]  # staticmethods before the split; `open` was the one classmethod
CONSTS = {  # the values, as they were (environment unset)
    "BUMPED_SAY": "'I bumped something and stopped.'",
    "CLEAR_PHRASE": "'the thing'",
    "CLEAR_WORD": "'everything'",
    "CONTACT_TRIP": "'ContactTrip'",
    "EARLY_ENV": "'ROPLAY_EARLY_REHEARSE'",
    "EARLY_WAIT_S": "120.0",
    "FRAME_WAIT_FIRST_S": "90.0",
    "FRAME_WAIT_MAX_S": "30.0",
    "FRAME_WAIT_MIN_S": "5.0",
    "FRAME_WAIT_X": "3.0",
    "FRESH_TOOLS": "('fetch', 'pick')",
    "LOOK_GRACE_S": "10.0",
    "MEASURED_MIN": "3",
    "NEXT_AHEAD_ENV": "'ROPLAY_NEXT_AHEAD'",
    "NO_RECOVER": "('MotionStopped', 'MotionOwned', 'SafetyViolation', 'ContactTrip', 'HalRefused', 'OutOfRange')",
    "OPERATOR_STOPS": "('MotionStopped', 'MotionOwned', 'SafetyViolation', 'ContactTrip')",
    "QUEUE_MAX": "12",
    "SCENE_REFUSED": "'SceneRejected'",
    "SEEN_WAIT_MIN_S": "3.0",
    "SETTLE_MAX_S": "5.0",
    "SETTLE_POLL_S": "0.05",
    "SLOW_LOOK_LINE": "'Still looking.'",
    "SLOW_LOOK_X": "2.0",
    "STAGE_LINES": "('Let me take a look.', 'Practising it first.', 'Here goes.')",
    "STALE_JOINTS": "'StaleJoints'",
    "STALE_S": "0.5",
    "STILL_TOOLS": "('order', 'say', 'look', 'fetch', 'recall')",
    "TUBE_TRIP": "'left the rehearsed path'",
    "TUBE_TRIPS_RECOVER": "1",
    "TWIN_ON_TABLE_TOL_M": "0.03",
    "TWIN_TRUTH": "'twin truth (drop check not exercised)'",
}
# names tests (monkeypatch.setattr(table_live, ...)) and three_twin (table_live.DATA = ...) set on table_live, and the
# ones read from the environment when table_live is imported: defined in table_live.py, read only there
HERE_ONLY = ["DATA", "PRELOOK_MAX_AGE_S", "TORSO", "READBACK", "_GDK_KEEP"]
SET_ON_TABLE_LIVE = {"DATA": ["_checked", "_write_record", "pick_rehearsed"], "PRELOOK_MAX_AGE_S": ["prelook", "_claim_prelook"],
                     "FRAME_WAIT_MIN_S": ["frame_wait_s"]}


def _names_read(tree) -> set:
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree)
                                                                       if isinstance(n, ast.Attribute)}


def test_every_old_name_is_still_importable_from_table_live():
    missing = [n for n in NAMES if not hasattr(table_live, n)]
    assert not missing, missing


def test_the_constants_kept_their_values(monkeypatch):
    for k, v in CONSTS.items():
        assert repr(getattr(table_live, k)) == v, k
    for env in ("ROPLAY_DATA", "ROPLAY_PRELOOK_MAX_AGE_S", "ROPLAY_TORSO", "ROPLAY_READBACK"):
        if env in __import__("os").environ:
            pytest.skip(f"${env} is set: the env-read defaults are not checked")
    assert table_live.DATA == Path("/data/roplay") and table_live.PRELOOK_MAX_AGE_S == 30.0
    assert table_live.TORSO is False and table_live.READBACK is True


def test_tablelive_has_every_method_it_had_and_each_once():
    missing = [m for m in METHODS if not callable(getattr(TableLive, m, None))]
    assert not missing, missing
    own = [set(vars(c)) - {"__dict__", "__weakref__", "__module__", "__doc__", "__qualname__",
                        "__firstlineno__", "__static_attributes__", "__annotations__"}
           for c in [TableLive] + MIXINS]
    assert sorted(n for s in own for n in s) == sorted(METHODS)  # nothing new, nothing twice (no shadowing in the MRO)
    assert all("__init__" not in vars(c) for c in MIXINS)  # the state is TableLive.__init__'s alone
    for m in STATIC:
        assert isinstance(inspect.getattr_static(TableLive, m), staticmethod), m
    assert isinstance(inspect.getattr_static(TableLive, "open"), classmethod)
    assert sorted(k for k in vars(LiveReflex) if callable(vars(LiveReflex)[k])) == ["__call__", "__init__", "system_cancel", "trip"]
    assert sorted(k for k in vars(StampedEvent) if callable(vars(StampedEvent)[k])) == ["__init__", "set"]
    assert issubclass(StampedEvent, threading.Event)


def test_each_name_is_one_shared_object():
    """table_live's names are the new modules' own objects (no second copy of a class, the log or a constant)."""
    assert table_live.log is table_common.log is table_drop.log is table_guard.log
    assert table_live.LiveReflex is table_reflex.LiveReflex and table_live.StampedEvent is table_reflex.StampedEvent
    assert table_live.real_frame is table_drop.real_frame
    for n in ("p95", "_far_hit", "early_rehearse_on", "library_words", "_scene_items"):
        assert getattr(table_live, n) is getattr(table_common, n), n
    from roplay.runtime.g2 import ready_plans

    assert table_live.next_ahead_on is ready_plans.next_ahead_on is table_early.next_ahead_on
    assert table_live.NEXT_AHEAD_ENV == ready_plans.NEXT_AHEAD_ENV
    for mod in NEW:
        for k, v in vars(mod).items():
            if k.isupper():
                assert getattr(table_live, k) is v, (mod.__name__, k)


def test_names_set_on_table_live_are_read_only_in_table_live():
    """A test that sets table_live.DATA (or three_twin doing so) must reach every reader: none moved out."""
    for mod in NEW:
        tree = ast.parse(Path(mod.__file__).read_text())
        read = _names_read(tree)
        for n in HERE_ONLY + ["FRAME_WAIT_MIN_S"]:
            if mod is table_common and n == "FRAME_WAIT_MIN_S":  # its one definition, beside the other frame waits
                assert sum(isinstance(x, ast.Name) and x.id == n for x in ast.walk(tree)) == 1
                continue
            assert n not in read, (mod.__name__, n)
    for n in HERE_ONLY:
        assert not any(hasattr(mod, n) for mod in NEW), n
    for name, readers in SET_ON_TABLE_LIVE.items():
        for m in readers:
            fn = vars(TableLive)[m]  # TableLive's own, not a mixin's
            assert fn.__globals__ is vars(table_live) and name in fn.__code__.co_names, (name, m)


def test_setting_the_names_on_table_live_still_takes_effect(monkeypatch):
    t = TableLive.__new__(TableLive)
    t.capture_secs = [0.01, 0.01, 0.01]
    assert t.frame_wait_s() == table_live.FRAME_WAIT_MIN_S == 5.0
    monkeypatch.setattr(table_live, "FRAME_WAIT_MIN_S", 0.2)
    assert t.frame_wait_s() == 0.2


def test_the_new_modules_do_not_import_table_live():
    """No way back (a second copy of the module, or a circle at import): table_live imports them, never the reverse."""
    for mod in NEW:
        for n in ast.walk(ast.parse(Path(mod.__file__).read_text())):
            if isinstance(n, ast.ImportFrom):
                assert not (n.module or "").endswith("table_live"), mod.__name__
                assert not ((n.module or "").endswith("voice") and any(a.name == "table_live" for a in n.names))
            elif isinstance(n, ast.Import):
                assert not any(a.name.endswith("table_live") for a in n.names), mod.__name__


def test_no_speed_governor_in_the_new_modules_either():
    """tests/test_speed_cap.py reads table_live.py's text for this (demo 1 carries no governor): the same for the
    modules its code moved to."""
    for mod in NEW:
        src = Path(mod.__file__).read_text()
        assert "SpeedGovernor" not in src and ".speed_cap =" not in src, mod.__name__


def test_new_modules_stay_small():
    for f in ["table_live.py"] + [Path(m.__file__).name for m in NEW]:
        assert len((VOICE / f).read_text().splitlines()) <= 800, f


# -- characterization: moved pieces no other test names ----------------------------------------------------------------
def _bare(**kw) -> TableLive:
    t = TableLive.__new__(TableLive)
    t.__dict__.update(kw)
    return t


def _brain(holding=None, served=False, items=(), missing=(), cancel=False, deliver="bin", menu=None, delivered=()):
    ev = threading.Event()
    if cancel:
        ev.set()
    tb = NS(world=NS(holding=holding, order=NS(served=served, items=list(items))), failed_picks={}, menu=menu,
            delivered=list(delivered), _missing=lambda: list(missing), _menu_word=lambda w: w)
    return NS(tb=tb, cancel=ev, role=NS(deliver=deliver))


def test_common_helpers(monkeypatch):
    assert table_common.p95([]) is None and table_common.p95([3, 1, 2]) == 3.0 and table_common.p95(range(1, 101)) == 95.0
    far = {"name": "can", "far": True}
    assert table_common._far_hit([{"name": "cup"}, far, "x"]) is far
    assert table_common._far_hit(None) is None and table_common._far_hit([{"far": False}]) is None
    monkeypatch.delenv(table_common.EARLY_ENV, raising=False)
    assert table_common.early_rehearse_on()
    for off in ("0", "off", " False ", "NO"):
        monkeypatch.setenv(table_common.EARLY_ENV, off)
        assert not table_common.early_rehearse_on()
    monkeypatch.setenv(table_common.EARLY_ENV, "1")
    assert table_common.early_rehearse_on()
    words = table_common.library_words()
    assert isinstance(words, list) and all(isinstance(w, str) and w == w.lower() for w in words)


def test_stamped_event_keeps_the_first_set_and_live_reflex_drops_old_trips():
    now = [10.0]
    ev = StampedEvent(clock=lambda: now[0])
    ev.set("stop word: stop")
    now[0] = 11.0
    ev.set("console: pause")
    assert ev.is_set() and ev.set_at == 10.0 and ev.why == "stop word: stop"

    r = LiveReflex(clock=lambda: now[0])
    assert r(0.0) is None and not r.system_cancel(None) and not r.system_cancel(5.0)
    r.paused_at = 11.0
    assert r.system_cancel(11.0) and r.system_cancel(12.0) and not r.system_cancel(10.9)
    tripped = []
    r.on_trip = lambda: tripped.append(1)
    r.trip("the person said stop")  # nothing moving: no on_trip
    assert not tripped and r.last_why == "the person said stop"
    assert r(1.25) == "the person said stop" and r.held == [{"why": "the person said stop", "t": 1.25}]
    assert r(1.3) is None  # taken once
    r.trip()
    now[0] += table_common.STALE_S + 0.1
    assert r(2.0) is None  # old news
    r.cancelled, r.cancel_why = (lambda: True), (lambda: "timeout: no words")
    assert r(3.0) == "the person cut in" and r.held[-1] == {"why": "the person cut in", "t": 3.0,
                                                            "cut": "timeout: no words", "wordless": True}
    r.moving = lambda: True
    r.trip("x")
    assert tripped == [1]


def test_fetch_queue_small_pieces():
    assert TableLive._said_word({"item": "white cube"}) == "the white cube"
    assert TableLive._said_word({"item": table_live.CLEAR_WORD}) == "the thing" and TableLive._said_word({}) == "the "
    t = _bare(brain=_brain(), down=None, _closed=False, _skip=set(), reflex=NS(paused_at=None), _paused_since_look=False)
    assert t._skippable(NS(status="failed")) and not t._skippable(NS(status="ok"))
    assert t._queue_stop() is None
    t._paused_since_look = True
    assert t._queue_stop() == "the system was paused"
    t._paused_since_look, t.reflex.paused_at = False, 3.0
    assert t._queue_stop() == "the system was paused"
    t.reflex.paused_at = None
    t.brain.cancel.set()
    assert t._queue_stop() == "the person spoke" and not t._skippable(NS(status="failed"))
    t.down = "ContactTrip"
    assert t._queue_stop() == "the arm is out of service (ContactTrip)"
    t._closed = True
    assert t._queue_stop() == "the session is ending"

    t = _bare(brain=_brain(missing=["can", "cup", "cube"]), _skip={"can"})
    assert t._next_queued() == "cup"
    t.brain.tb.failed_picks["cup"] = 99
    assert t._next_queued() == "cube"
    t.brain.tb.world.holding = "cube"
    assert t._next_queued() is None
    t.brain.tb.world.holding, t.brain.tb.world.order.served = None, True
    assert t._next_queued() is None


def test_look_small_pieces():
    assert TableLive._same_item("the can", "can") and not TableLive._same_item("", "") and not TableLive._same_item("can", "cup")
    t = _bare(brain=_brain(deliver="bin"), _want="the white cube")
    assert t._phrase("white cube") == "the white cube" and t._phrase(" the can ") == "the can"
    assert t._phrase("Everything") == table_live.CLEAR_PHRASE == "the thing"
    assert t._looked_word() == "white cube" and t._need_bin()
    t._want = table_live.CLEAR_WORD
    assert t._looked_word() is None
    t._want = None
    assert t._looked_word() is None
    t.brain.role.deliver = "hand"
    assert not t._need_bin()
    assert not _bare(brain=NS(role=NS()))._need_bin()

    t = _bare(_look_valid=False, _paused_since_look=False, real=False)
    assert t._look_ok() == "no look since the arm last moved"
    t._look_valid, t._paused_since_look = True, True
    assert t._look_ok().startswith("the system was paused after the look")
    t._paused_since_look = False
    assert t._look_ok() is None
    t.real, t.look_status = True, lambda: {"ok": False, "why": "the look is 200 s old"}
    assert t._look_ok() == "the look is 200 s old"

    t = _bare(look_secs=[1.0, 2.0])
    assert t.look_expect_s() is None
    t.look_secs = [1.0, 2.0, 4.0]
    assert t.look_expect_s() == table_live.SLOW_LOOK_X * 4.0

    clear = table_live.CLEAR_WORD
    t = _bare(brain=_brain(items=[clear], delivered=[clear, clear, "can"]))
    t._clear_done()
    assert t.brain.tb.world.order.items == [clear, clear] and t.brain.tb.world.order.served is True
    t = _bare(brain=_brain(items=[clear]))
    t._clear_done()
    assert t.brain.tb.world.order.items == [clear] and t.brain.tb.world.order.served is False
    t = _bare(brain=_brain(items=["can"], delivered=[clear]))
    t._clear_done()
    assert t.brain.tb.world.order.items == ["can"] and t.brain.tb.world.order.served is False  # not a clear order


def test_guard_small_pieces():
    t = _bare(real=False, robot=NS(gate=NS(state=lambda: ("stop", "operator"))), skills=NS(held=None))
    assert t._gate_ok() is None  # the twin arm has no gate to wait for
    t.real = True
    assert t._gate_ok() == "motion is stopped (operator): the operator has to RESET on the console, then START"
    t.robot.gate.state = lambda: ("start", "")
    assert t._gate_ok() == "the robot is waiting for START: the operator presses START on the console"
    t.robot.gate.state = lambda: ("pause", "console")
    assert t._gate_ok() is None
    t.robot.gate.state = lambda: None
    assert t._gate_ok() is None

    assert t._holding() is None
    t.robot.health = lambda: []
    assert t._no_recover({"ValueError"}, "ValueError: boom") is None
    assert t._no_recover({"MotionStopped"}, "MotionStopped: STOP") == "MotionStopped: the robot refused"
    assert t._no_recover({"HalRefused"}) == "error: the robot refused"
    t.robot.health = lambda: ["joint temp", "estop"]
    assert t._no_recover(set()) == "robot not healthy: joint temp; estop"

    def bad():
        raise RuntimeError("no link")

    t.robot.health = bad
    assert t._no_recover(set()) == "health unreadable (RuntimeError)"
    t.skills.held = NS(item="can")
    assert t._holding() == "the hand holds can" and t._no_recover(set()) == "the hand holds can"

    home = {"right_arm_j1": 0.0, "right_arm_j2": 1.0, "head_yaw": 0.0, "x_arm_y": 0.0}
    t = _bare(home=home, robot=NS(profile=NS(arms={"right": NS(joints=["right_arm_j1", "right_arm_j2", "right_arm_j3"])}),
                                  joint_positions=lambda names: [0.25, 0.5][:len(names)]))
    assert t._arm_joints() == ["right_arm_j1", "right_arm_j2"]
    assert t._away_from_home() == 0.5
    t.robot = NS()  # no profile: the old name pattern; no joint readings: 0
    assert t._arm_joints() == ["right_arm_j1", "right_arm_j2", "x_arm_y"] and t._away_from_home() == 0.0
    assert _bare(home=None, robot=NS())._arm_joints() == []


def test_ready_and_gesture_small_pieces():
    held = []
    t = _bare(ready=None, meas="the look", _closed=False, down=None, skills=NS(activity=""), _eyes_lock=threading.Lock(),
              heard_words=["cup", "can"], seen_words=["can", "cube", ""], brain=_brain(items=["can"], missing=["can", "everything"]))
    t.ready_hold()  # no background loop: nothing to do
    t.ready = NS(hold=held.append)
    t.ready_hold()
    t.ready_hold("a wave")
    assert held == ["the person is speaking", "a wave"]
    assert t.ready_words() == ["can", "cup", "cube"]
    t.brain.tb.world.order.items = []
    assert t.ready_words() == ["cup", "can", "cube"]

    assert t.gesture_scene() == "the look"
    assert not t.early_running() and not t.gesture_busy()
    done = threading.Event()
    t._early = {"done": done}
    assert t.early_running() and t.gesture_busy()
    done.set()
    assert not t.early_running() and not t.gesture_busy()
    t._tools_in = 1
    assert t.gesture_busy()
    t._tools_in = 0
    with t._eyes_lock:
        assert t.gesture_busy()
    t.skills.activity = "pick"
    assert t.gesture_busy()

    t = _bare(queue=True, _want="can", _skip={"cup"}, brain=_brain(missing=["can", "cup", "cube"]))
    assert t._early_next_word() == "cube"
    t.queue = False
    assert t._early_next_word() is None
