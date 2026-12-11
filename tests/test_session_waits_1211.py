"""The 12-11 profiling pass's voice-session waits (docs/research/profiling_1211.md #18-#20, #22-#24), fixed: quick."""

import threading
import time
from types import SimpleNamespace

from roplay.orchestrator.decider import Decision
from roplay.orchestrator.readback import ReadBack, Seen
from roplay.voice import table_live as TL
from tests.test_readback import brain, by_turn


def _bare(**kw):
    """A TableLive with only what the method under test reads."""
    t = TL.TableLive.__new__(TL.TableLive)
    t.out, t.t0, t.frame_why, t.capture_secs, t.look_secs = {}, time.time(), None, [], []
    t.__dict__.update(kw)
    return t


def test_18_the_early_look_keeps_30_s():
    assert TL.PRELOOK_MAX_AGE_S == 30.0  # (env unset) inside the profile's 120 s look-age limit


def test_20_the_frame_after_the_drop_is_bounded():
    def slow():
        time.sleep(3.0)
        return "frame"

    t = _bare(capture=slow, capture_async=True)
    t.frame_wait_s = lambda unmeasured=0.0: 0.3
    t0 = time.time()
    assert t._grab_after() is None and time.time() - t0 < 1.5
    assert "after the drop" in t.frame_why and t.out["slow_frames"][0]["after"]
    t = _bare(capture=lambda: "frame", capture_async=True)
    t.frame_wait_s = lambda unmeasured=0.0: 2.0
    assert t._grab_after() == "frame"


def test_22_the_drop_check_is_built_in_the_background():
    from roplay.embodiment.profile import load_profile

    t = _bare(capture=lambda: None, _dc=None, _dc_thread=None,
              robot=SimpleNamespace(profile=load_profile("agibot_g2_omnipicker")))
    t._prebuild_drop_check()
    assert t._dc_thread is not None
    dc = t._drop_checker()  # (waits for the one being built)
    assert dc is not None and t._dc is dc


def test_23_the_yes_waits_for_the_look_of_the_ordered_words():
    from roplay.orchestrator import readback as R

    def run(seen_wait):
        rb = ReadBack(seen=lambda words, cands: (time.sleep(0.8), {"cap": Seen(False, "cup")})[1])
        rb.seen_wait = seen_wait
        rb.ask(["cap"])
        return rb._unseen(rb.pending)

    old = R.SEEN_WAIT_S
    R.SEEN_WAIT_S = 0.2
    try:
        assert run(None) == []  # 0.2 s: the look isn't back, no question
        assert run(lambda: 2.0) == [("cap", "cup")]  # sized to the look: "did you mean the cup?"
    finally:
        R.SEEN_WAIT_S = old
    # the session's size: SEEN_WAIT_MIN_S with no early look running, the look's expected rest while one runs
    t = _bare(_pre=None, eyes=SimpleNamespace(timeout_s=150.0))
    assert t.readback_wait_s() == TL.SEEN_WAIT_MIN_S
    t = _bare(_pre={"t0": time.time() - 2.0, "done": threading.Event()}, eyes=SimpleNamespace(timeout_s=150.0),
              look_secs=[10.0, 11.0, 12.0])
    w = t.readback_wait_s()
    assert 20.0 <= w <= 2 * 12.0  # 2 x p95 (12 s) less the 2 s it has run


def test_24_an_empty_item_is_asked_about_not_looked_for():
    tb = SimpleNamespace(log=[], readback=None)
    t = _bare(down=None, brain=SimpleNamespace(tb=tb, role=SimpleNamespace(words={"who": "person"})), real=True,
              eyes=object())
    t._gate_ok = lambda: (_ for _ in ()).throw(AssertionError("no gate check, no look"))
    for name in ("fetch", "pick"):
        r = t._call_guarded(name, {"item": " "})
        assert r.status == "refused" and "no item" in r.say


def test_19_a_plain_yes_takes_the_prefetched_answer_over():
    b, sk = brain(by_turn([Decision("Sure.", "order", {"items": "can"})],
                          [Decision("", "fetch", {"item": "can"}), Decision("Done.")]))
    b.hear("The can.")
    assert b.tb.readback.pending is not None
    cancels, asked = [], []
    b.decider.prefetch = lambda window, tools: asked.append(window[-1]["content"])
    b.decider.cancel = lambda: cancels.append(1)
    b.stream_speech = True
    assert b.prepare("Yes.")
    assert b._prepared[2] == "after_yes" and "Read back to" not in asked[-1]  # asked as after the yes
    prepared = b._prepared[1]
    b.stream_speech = False
    b.hear("Yes.")
    assert cancels == [] and any(m is prepared for m in b.msgs)  # taken over, not asked again
    assert sk.calls[:1] == ["look"]
    # a correction is no yes: prefetched as before (the read-back line in its state) and asked again
    b2, _ = brain(by_turn([Decision("Sure.", "order", {"items": "can"})], [Decision("Got it.", "order", {"items": "cup"})]))
    b2.hear("The can.")
    b2.decider.prefetch = lambda window, tools: None
    b2.stream_speech = True
    b2.prepare("No, the cup.")
    assert len(b2._prepared) == 2
