"""nav5: the person's word -> what find looks for (find_words.ItemWords), the immediate answer (Finder.plan / the find
tool's receipt), and every nav refusal / failure said in plain words (spoken.plain). Pure stubs, no twin."""

import time

import pytest

from roplay.runtime.navigation import spoken
from roplay.runtime.navigation.detect import ITEM_WORDS, LANDMARKS
from roplay.runtime.navigation.find import TRUST_S
from roplay.runtime.navigation.find_words import LIKE, NAMED, SAME, SOUNDS, UNKNOWN, ItemWords
from roplay.runtime.navigation.nav_tools import NavTools, follow_line, stopped_line
from roplay.runtime.navigation.object_memory import ObjectMemory
from roplay.runtime.navigation.real_nav import NAVI_SPEED_WHY, NOT_LOCALISED, NavResult

from tests.test_find import World, make, places

WORDS = ItemWords(lambda: LANDMARKS + ITEM_WORDS)


@pytest.mark.parametrize("said, target, how", [
    ("mug", "mug", SAME), ("the mugs", "mug", SAME), ("red coffee mug", "mug", SAME), ("tennis balls", "tennis ball", SAME),
    ("kitchen counter", "counter", SAME),
    ("coke", "soda can", NAMED), ("drink", "soda can", NAMED), ("notebook", "book", NAMED), ("ball", "tennis ball", NAMED),
    ("mog", "mug", SOUNDS),
    ("cup", "mug", LIKE), ("paper cup", "mug", LIKE),
    ("kettle", None, UNKNOWN), ("bottle", None, UNKNOWN), ("phone", None, UNKNOWN),
])
def test_the_persons_word_resolves_from_the_library_and_the_detectors_words(said, target, how):
    m = WORDS.resolve(said)
    assert (m.target, m.how) == (target, how), m.why


def test_resolving_adds_no_time_to_the_turn():
    words = ["cup", "coke", "mog", "kettle", "the red mug", "ball"] * 50
    t0 = time.perf_counter()
    for w in words:
        WORDS.resolve(w)
    per_ms = (time.perf_counter() - t0) * 1e3 / len(words)
    assert per_ms < 2.0  # (measured ~0.05-0.3 ms on the Mac)


def test_a_cup_with_a_mug_seen_answers_at_once_and_finds_the_mug_as_a_mug():
    w = World(item_at=(8.0, 0.4, 0.9), label="mug")
    mem = ObjectMemory()
    mem.record("mug", (8.0, 0.4, 0.9), 40.0, 0.9, "counter")  # a minute ago: fresh
    said = []
    tools = NavTools(places(), driver=None, on_done=said.append, finder=make(w, mem))
    rc = tools.call("find", {"object": "cup", "where": "anywhere"})
    assert rc.status == "done" and rc.say == "I haven't seen a cup, but I saw a mug at the counter; let me check there."
    tools.wait(5.0)
    r = tools.current().result
    assert r.status == "found" and r.target == "mug" and not r.exact and len(w.gone) == 1
    assert said[-1] == "I didn't see a cup, but there's a mug at the counter."


def test_an_unknown_word_is_refused_at_once_without_a_search():
    w = World(item_at=None)
    finder = make(w)
    tools = NavTools(places(), driver=None, finder=finder)
    rc = tools.call("find", {"object": "kettle", "where": "anywhere"})
    assert rc.status == "refused" and "don't know what the kettle looks like" in rc.say and "a mug" in rc.say
    assert tools.job() is None and w.looks == [] and w.gone == []
    assert finder.find("kettle").status == "refused" and w.looks == []


def test_pass_me_refuses_an_unknown_word_and_never_fetches_a_look_alike():
    w = World(item_at=(1.0, 0.0, 0.8), label="mug")
    calls = []
    tools = NavTools(places(), driver=None, finder=make(w), pick=lambda n, a: calls.append(n))
    assert tools.call("pass_me", {"object": "kettle"}).status == "refused" and w.looks == []
    said = []
    tools.on_done = said.append
    tools.call("pass_me", {"object": "cup"})
    tools.wait(5.0)
    assert calls == [] and said[-1].startswith("I didn't see a cup, but there's a mug") and "Should I bring" in said[-1]


def test_a_sighting_seconds_old_is_the_answer_without_a_job():
    w = World(item_at=None)
    mem = ObjectMemory()
    mem.record("mug", (8.0, 0.0, 0.9), w.t - TRUST_S / 2, 0.9, "counter")
    tools = NavTools(places(), driver=None, finder=make(w, mem))
    rc = tools.call("find", {"object": "mug", "where": "anywhere"})
    assert rc.say == "The mug is at the counter." and tools.job() is None


def test_a_stale_sighting_is_named_in_the_receipt():
    w = World(item_at=None)
    mem = ObjectMemory()
    mem.record("mug", (8.0, 0.0, 0.9), w.t - 7200.0, 0.9, "counter")
    assert make(w, mem).plan("mug").say == "Let me look for the mug; I last saw it at the counter."


# --- plain spoken lines (spoken.plain, nav_tools' say paths) ---------------------------------------------------------
TECH = [
    NavResult("refused", NAVI_SPEED_WHY),
    NavResult("refused", f"{NOT_LOCALISED} (loc_state 2, confidence 12)"),
    NavResult("refused", "robot not healthy: arm fault 0x31"),
    NavResult("refused", "base not ready: chassis_error 4; can't read the nav task state"),
    NavResult("refused", "no obstacle watch (no LiDAR on this driver): the base never moves without it"),
    NavResult("refused", "no LiDAR sweep: our obstacle watch can't run"),
    NavResult("refused", "arms not in the carry pose: left elbow 0.42 rad off"),
    NavResult("refused", "drive posture: no clear stand path: an arm comes within 1.2 cm of the body (< 3)"),
    NavResult("failed", "lost localisation while driving: loc_state 1"),
    NavResult("failed", "the base refused: No valid path"),
    NavResult("failed", "the vendor took no navigation task (nothing showed in the task state)"),
    NavResult("failed", "arrived 9.1 cm / 2.0 deg off"),
    NavResult("failed", "arrived, but the dock at the counter failed: table front not seen"),
    NavResult("failed", "not sent again: robot not healthy: e-stop"),
    NavResult("failed", "a fault: RuntimeError: boom"),
    NavResult("stopped", "stop: operator STOP (console)"),
    NavResult("failed", "the vendor cancelled the task (the Pad or the remote?)"),
    NavResult("failed", "something we never thought of (0.3 m/s, task 7)"),
]


@pytest.mark.parametrize("r", TECH, ids=[r.why[:30] for r in TECH])
def test_every_refusal_and_failure_is_said_short_and_plain(r):
    line = stopped_line("the shelf", r)
    assert r.why not in line or r.why in spoken.PLAIN
    for tech in ("vendor", "normal_navi", "m/s", "ROPLAY", "LiDAR", "loc_state", "rad", "cm", "N4", "(", "_"):
        assert tech not in line, line
    assert len(line.split()) <= 20, line


def test_each_driver_reason_gets_its_own_plain_line():
    assert spoken.plain(NavResult("failed", "the vendor cancelled the task (the Pad or the remote?)")) == \
        "the drive was cancelled from the remote"
    assert spoken.plain(NavResult("stopped", "cancelled")) == ""
    assert spoken.plain(NavResult("failed", "something new")) == spoken.FALLBACK["failed"]


def test_the_speed_rule_refusal_says_what_to_do():
    assert stopped_line("the shelf", NavResult("refused", NAVI_SPEED_WHY)) == \
        "I couldn't set off to the shelf: I may only drive there with someone at the stop button."


def test_the_blocked_ask_is_unchanged():
    r = NavResult("blocked", "something low stayed in the way (0.42 m ahead, 3 s)")
    assert stopped_line("the shelf", r) == ("I stopped on the way to the shelf: something low stayed in the way "
                                            "(0.42 m ahead, 3 s). Should I wait, or go around?")


def test_follow_lines_are_plain():
    from roplay.runtime.navigation.follow import LOST_LINE

    assert follow_line(NavResult("failed", LOST_LINE)) == LOST_LINE
    assert follow_line(NavResult("stopped", "cancelled")) == ""
    assert follow_line(NavResult("refused", "no LiDAR sweep: our obstacle watch can't run")) == \
        "I can't follow you: I can't watch for obstacles right now."


def test_remember_place_when_lost_is_plain_and_logged():
    class Lost:
        def pose(self):
            raise ValueError(NOT_LOCALISED)
    tools = NavTools(places(), Lost())
    rc = tools.remember_place("window")
    assert rc.status == "refused" and rc.say == "I'm not sure where I am." and any(NOT_LOCALISED in s for s in tools.log)


def test_a_place_it_couldnt_drive_to_is_not_said_as_looked_at():
    w = World(item_at=None)

    def goto(pose, cancel):  # the counter (x 8) has no route; the table does
        if pose[0] > 6.0:
            return "no route"
        return World.goto(w, pose, cancel)
    w.goto = goto
    r = make(w, ask=lambda q: None).find("mug")
    assert r.status == "not_found"
    assert "I looked at the table" in r.say and "couldn't get to the counter" in r.say
    assert "looked at the counter" not in r.say and "counter," not in r.say.split("couldn't")[0]


def test_an_unsupervised_go_to_on_the_fake_vendor_says_one_plain_line_and_logs_the_why(tmp_path):
    """The review's dogfood: real_nav + the fake vendor + NavTools, not supervised (the 0.3 m/s ceiling)."""
    from roplay.runtime.navigation import real_nav
    from roplay.runtime.navigation.fake_vendor import fake_driver

    d, w, g = fake_driver(supervised=False)
    try:
        said = []
        tools = NavTools(real_nav.robot_places("3", tmp_path), d, on_done=said.append)
        tools.places.teach("door", (1.0, 0.5, 0.0))
        tools.go_to("the door")
        tools.wait(20)
        assert said == ["I couldn't set off to the door: I may only drive there with someone at the stop button."]
        assert any(NAVI_SPEED_WHY in s for s in tools.log)  # the technical why stays in the job log
    finally:
        d.close()
        w.close()
