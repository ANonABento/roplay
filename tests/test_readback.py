"""The order read-back (roplay.orchestrator.readback): nothing moves before the person's yes; corrections,
a plain no, silence / a late yes, and words the eyes don't see. Brain + toolbox + a scripted decider on a
skills stand-in that records every call that would reach the arm or the eyes (no twin, no robot)."""

from pathlib import Path
from typing import List

import pytest

from roplay.orchestrator.decider import Decision, ScriptedDecider
from roplay.orchestrator.readback import PERSONA_LINES, ReadBack, Seen, classify, line
from roplay.orchestrator.reflex import Ears
from roplay.orchestrator.table_job import table_brain
from roplay.persona import load_persona
from roplay.storage.schemas import Receipt

SCENE = Path(__file__).resolve().parents[1] / "data" / "robot" / "a4" / "demo_table.yaml"
MOVING = ("go_to", "look", "pick", "place", "discard", "hand_over")


class Skills:
    """The skills a toolbox calls; any of MOVING is recorded (look too: the fetch's first step)."""
    at = None

    def __init__(self):
        from roplay.skills import load_library

        self.lib = load_library()
        self.calls: List[str] = []
        self.said: List[str] = []

    def now(self):
        return 0.0

    def say(self, text):
        self.said.append(text.strip())
        return Receipt(tool="say", status="done", say="said")

    def __getattr__(self, name):
        if name in MOVING:
            def call(*a, **k):
                self.calls.append(name)
                r = Receipt(tool=name, status="failed", stage=name, say="stand-in: nothing here")
                return (r, []) if name == "look" else r
            return call
        raise AttributeError(name)


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def brain(script, persona="rookie", seen=None, clock=None):
    from roplay.sim.tabletop import load

    sk = Skills()
    b = table_brain(load(str(SCENE)).model_copy(update={"items": []}), persona, sk, ScriptedDecider(script), Ears(),
                    readback=True)
    b.tb.open_menu = True  # the live session's open menu (the eyes decide)
    if clock is not None:
        b.tb.readback.clock = clock
    if seen is not None:
        b.tb.readback.seen = seen
    return b, sk


def by_turn(*turns):
    """A decider that plays one list of decisions per person turn (the k-th hear() gets turns[k]; a turn the
    harness answered itself never asks the decider)."""
    state = {"turn": -1, "i": 0, "n": 0}

    def decide(msgs):
        n = sum(1 for m in msgs if m["role"] == "user" and not str(m["content"]).startswith("[harness]"))
        if n != state["n"]:
            state.update(n=n, turn=n - 1, i=0)
        ds = turns[min(state["turn"], len(turns) - 1)]
        d = ds[min(state["i"], len(ds) - 1)]
        state["i"] += 1
        return d
    return decide


# --- the words ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text,kind", [
    ("Yes.", "yes"), ("yeah, go ahead", "yes"), ("Yes please.", "yes"), ("That's right.", "yes"), ("okay", "yes"),
    ("Yep, the bottle and the cube.", "yes"), ("Sure, do it.", "yes"),
    ("No.", "no"), ("Nope, that's wrong.", "no"), ("no, not quite", "no"),
    ("No, the cup, not the cap.", "other"), ("Yes, but the cup instead.", "other"), ("The cup.", "other"),
    ("Not the can, the cup.", "other"), ("and the sock too", "other"),
    ("", "unclear"), ("um", "unclear"), ("Hmm...", "unclear"),
])
def test_answers_are_read_by_words_not_the_llm(text, kind):
    assert classify(text, ["bottle", "cube", "cap"]) == kind


def test_every_persona_reads_back_in_one_short_question():
    for pid in list(PERSONA_LINES) + ["rookie", "hothead", "burnout", "synthetic", "default"]:
        try:
            p = load_persona(pid)
        except Exception:  # noqa: BLE001 -- a key with no persona file: the default persona's id
            continue
        s = line(["bottle", "cube", "cup"], p)
        assert "bottle, then cube, then cup" in s.lower() and s.endswith(("?", ".")), s
        assert len(s.split()) <= 10 and s.count("?") <= 1, s
    assert line(["cup"], load_persona("rookie")) == "So that's the cup, right?"


# --- the flow ---------------------------------------------------------------------------------------------
def test_nothing_moves_before_the_yes_then_the_order_runs():
    b, sk = brain(by_turn([Decision("Sure.", "order", {"items": "bottle, cube, cup"}),
                           Decision("", "fetch", {"item": "bottle"})],  # (never asked for: the read-back ends the turn)
                          [Decision("", "fetch", {"item": "bottle"}), Decision("Done.")],  # "hmm": refused
                          [Decision("", "fetch", {"item": "bottle"}), Decision("Done.")]))  # "yes"
    t = b.hear("Put the bottle, the cube and the cup in the bin.")
    assert t.readback == "asked" and t.said == ["Sure.", "So that's bottle, then cube, then cup, right?"]
    assert t.calls == ["order(items=bottle, cube, cup)"] and sk.calls == []
    t = b.hear("Hmm, I wonder.")  # not an answer: the decider's; its fetch is refused, nothing moves
    fetches = [s.receipt for s in t.steps if s.decision.tool == "fetch"]
    assert fetches and all(r.status == "refused" and "hasn't said yes" in r.say for r in fetches)
    assert sk.calls == []
    assert b.tb.call("pick", {"item": "bottle"}).status == "refused" and sk.calls == []
    t = b.hear("Yes.")
    assert t.readback == "yes" and b.tb.readback.pending is None
    assert sk.calls[:1] == ["look"]  # the fetch ran (its look first): the order is confirmed


def test_a_correction_writes_the_order_again_and_reads_it_back():
    b, sk = brain(by_turn([Decision("Sure.", "order", {"items": "bottle, cube, cap"})],
                          [Decision("Got it.", "order", {"items": "bottle, cube, cup"})],
                          [Decision("", "fetch", {"item": "bottle"}), Decision("Done.")]))
    b.hear("Put the bottle, the cube and the cup in the bin.")
    t = b.hear("No, the cup, not the cap.")
    assert t.readback == "other" and t.said[-1] == "So that's bottle, then cube, then cup, right?"
    assert b.tb.world.order.items == ["bottle", "cube", "cup"] and sk.calls == []
    assert b.tb.readback.pending.rounds == 2
    b.hear("Yes, that's right.")
    assert sk.calls[:1] == ["look"]


def test_a_plain_no_drops_the_order_and_asks():
    b, sk = brain(by_turn([Decision("Sure.", "order", {"items": "can"})], [Decision("unused")]))
    b.hear("The can, please.")
    t = b.hear("No.")
    assert t.readback == "no" and t.said == ["Okay, nothing yet. What should go in the bin?"]
    assert b.tb.world.order.items == [] and b.tb.readback.pending is None and sk.calls == []
    assert t.calls == []  # the harness answered: no decider call


def test_silence_then_a_late_yes_reads_it_back_again_and_nothing_moves():
    clock = Clock()
    b, sk = brain(by_turn([Decision("Sure.", "order", {"items": "can, cube"})],
                          [Decision("unused")], [Decision("", "fetch", {"item": "can"}), Decision("Done.")]), clock=clock)
    b.hear("The can and the cube.")
    clock.t += 45  # nobody answered for 45 s (over the 30 s): a yes now gets the read-back again
    t = b.hear("Yes.")
    assert t.readback == "expired" and t.said == ["Just to check: can, then cube, okay?"] and sk.calls == []
    assert b.tb.readback.pending is not None
    clock.t += 2
    b.hear("Yes.")
    assert sk.calls[:1] == ["look"]


def test_a_late_yes_that_names_the_items_confirms_without_asking_twice():
    """12-15 robot log: "The cube, okay?", then "They have." (other) and 33 s of quiet, then "Yes, the cube." -- it got
    "Just to check: the cube, okay?" and no fetch. A yes naming what it confirms needs no second read-back."""
    clock = Clock()
    b, sk = brain(by_turn([Decision("Sure.", "order", {"items": "cube"})], [Decision("Hmm, I'm not sure.")],
                          [Decision("", "fetch", {"item": "cube"}), Decision("Done.")]), clock=clock)
    b.hear("You can try taking the cube.")
    clock.t += 2
    b.hear("They have.")  # not an answer: the decider's; the read-back still waits
    clock.t += 33  # 35 s after the read-back
    assert b.tb.readback.stale_yes("Yes.") and not b.tb.readback.stale_yes("Yes, the cube.")
    t = b.hear("Yes, the cube.")
    assert t.readback == "yes" and b.tb.readback.pending is None and "Just to check" not in " ".join(t.said)
    assert sk.calls[:1] == ["look"]  # the fetch ran
    # naming only part of a two-item read-back is no such yes; nor is a yes in time affected
    rb = ReadBack(clock=clock)
    rb.ask(["bottle", "cube"])
    clock.t += 45
    assert rb.stale_yes("Yes, the cube.") and not rb.stale_yes("Yes, the bottle and the cube.")


def test_a_plain_yes_in_time_still_confirms():
    clock = Clock()
    b, sk = brain(by_turn([Decision("Sure.", "order", {"items": "cube"})],
                          [Decision("", "fetch", {"item": "cube"}), Decision("Done.")]), clock=clock)
    b.hear("The cube, please.")
    clock.t += 10
    t = b.hear("Yes.")
    assert t.readback == "yes" and sk.calls[:1] == ["look"]


def test_unclear_answers_are_asked_once_then_waited_for():
    b, sk = brain(by_turn([Decision("Sure.", "order", {"items": "can"})], [Decision("Hm?")]))
    b.hear("The can.")
    t = b.hear("um")
    assert t.readback == "unclear" and t.said == ["Sorry, was that a yes? The can?"]
    t = b.hear("uh")  # asked once already: no more nagging; the decider may answer, nothing moves
    assert t.readback == "unclear" and sk.calls == [] and b.tb.readback.pending is not None


def test_a_word_the_eyes_dont_see_is_asked_about_and_yes_swaps_it():
    def seen(words, cands):
        return {w: (Seen(True) if w != "cap" else Seen(False, "cup")) for w in words}
    b, sk = brain(by_turn([Decision("Sure.", "order", {"items": "bottle, cap"})],
                          [Decision("", "fetch", {"item": "bottle"}), Decision("Done.")]), seen=seen)
    b.hear("The bottle and the cup.")
    t = b.hear("Yes.")
    assert t.readback == "unseen" and t.said == ["I don't see a cap on the table. Did you mean the cup?"]
    assert sk.calls == []
    t = b.hear("Yes.")
    assert t.readback == "fix" and b.tb.world.order.items == ["bottle", "cup"] and sk.calls[:1] == ["look"]


def test_a_word_not_seen_with_nothing_like_it_on_the_table_is_left_to_the_fetchs_look():
    def seen(words, cands):  # (the eyes miss a real item 1 look in 42: no question without a likely mishearing)
        return {w: Seen(False, None) for w in words}
    b, sk = brain(by_turn([Decision("Sure.", "order", {"items": "sock roll"})],
                          [Decision("", "fetch", {"item": "sock roll"}), Decision("Done.")]), seen=seen)
    b.hear("The sock roll.")
    t = b.hear("Yes.")
    assert t.readback == "yes" and sk.calls[:1] == ["look"]


def test_a_word_named_again_after_i_dont_see_it_is_taken_as_said():
    def seen(words, cands):
        return {w: Seen(False, None) for w in words}
    b, sk = brain(by_turn([Decision("Sure.", "order", {"items": "mushroom"})], [Decision("unused")],
                          [Decision("Okay.", "order", {"items": "mushroom"})],
                          [Decision("", "fetch", {"item": "mushroom"}), Decision("Done.")]), seen=seen)
    b.tb.readback.ask_unseen = True  # (off by default: asked only when a likely mishearing is on the table)
    b.hear("The mushroom.")
    t = b.hear("Yes.")
    assert t.said == ["I don't see a mushroom on the table. What should I take instead?"]
    t = b.hear("The mushroom, it's the toy one.")  # they insist: read back once more, then no more asking about it
    assert t.said[-1] == "So that's the mushroom, right?"
    b.hear("Yes.")
    assert sk.calls[:1] == ["look"]  # (the fetch's own look still looks for it)


def test_too_many_corrections_start_over():
    b, sk = brain(by_turn([Decision("Sure.", "order", {"items": "can"})],
                          [Decision("Ok.", "order", {"items": "cap"})], [Decision("Ok.", "order", {"items": "cab"})],
                          [Decision("unused")]))
    b.hear("The can.")
    b.hear("No, the can.")
    b.hear("No! The can.")
    t = b.hear("The CAN.")
    assert t.readback == "give_up" and t.said == ["Sorry, I keep mishearing. Could you say it again, slowly?"]
    assert b.tb.world.order.items == [] and sk.calls == []


def test_the_same_order_written_again_after_the_yes_is_not_read_back_twice():
    b, sk = brain(by_turn([Decision("Sure.", "order", {"items": "can, cube"})],
                          [Decision("Great.", "order", {"items": "can, cube"}), Decision("", "fetch", {"item": "can"}),
                           Decision("Done.")]))
    b.hear("The can and the cube.")
    t = b.hear("Yes, the can and the cube.")
    assert t.readback == "yes" and "fetch(item=can)" in t.calls and sk.calls[:1] == ["look"]


def test_an_added_item_mid_order_is_read_back_and_waits():
    rb = ReadBack()
    assert rb.needed(["can"])
    rb.confirmed = ["can", "cube"]
    assert not rb.needed(["cube"])  # less of what they said yes to: no new read-back
    assert rb.needed(["cube", "sock"])  # something new: read back


def test_the_live_session_refuses_before_any_look_and_its_eyes_check_the_words(monkeypatch, tmp_path):
    """TableLive (the twin, the twin eyes), read-back on by default: a fetch before the yes is refused by the
    session's guard before the eyes look; the read-back's look finds the can, not a 'cap' -- and offers the can
    only if no other ordered word is the can (here 'can' is ordered too: no suggestion, 'what instead?')."""
    from roplay.voice import table_live
    from roplay.voice.table_live import TableLive

    monkeypatch.setattr(table_live, "DATA", tmp_path)
    t = TableLive.open(str(SCENE), "rookie", ScriptedDecider(by_turn([Decision("Sure.", "order", {"items": "cap"})])),
                       arm="twin", eyes="twin")
    looks = []
    look0 = t.eyes.look
    t.eyes.look = lambda p: looks.append(p) or look0(p)
    turn = t.brain.hear("Put the can in the bin.")
    assert turn.readback == "asked" and turn.said[-1] == "So that's the cap, right?"
    r = t.call("fetch", {"item": "cap"})
    assert r.status == "refused" and "hasn't said yes" in r.say and looks == []
    seen = t.readback_seen(["can", "cap"], ["cup", "can", "sock roll"])
    assert seen["can"].seen is True and seen["cap"].seen is False and seen["cap"].suggest is None
    seen = t.readback_seen(["cap"], ["cup", "can", "sock roll"])
    assert seen["cap"].seen is False and seen["cap"].suggest == "can"
    t.close()


def test_cancel_clears_a_waiting_read_back():
    b, sk = brain(by_turn([Decision("Sure.", "order", {"items": "can"})],
                          [Decision("Okay, nothing then.", "order", {"items": "nothing"})]))
    b.hear("The can.")
    t = b.hear("Actually, forget it.")
    assert b.tb.readback.pending is None and b.tb.world.order.items == [] and sk.calls == []
    assert t.readback == "other"


# --- with B5's barge rules (12-08: speech during a job stops it only for a stop word / no / correction / item) ---
def test_a_cut_in_before_the_read_back_was_said_is_no_yes():
    """The person cut in while the order was being written (the brain's cancel): the read-back was never said,
    so their yes is no yes to it -- it is said now, and nothing moves before a yes to it."""
    b, sk = brain(by_turn([Decision("Sure.", "order", {"items": "can"})], [Decision("unused")],
                          [Decision("", "fetch", {"item": "can"}), Decision("Done.")]))
    call = b.tb.call

    def cut(name, args):
        r = call(name, args)
        if name == "order":
            b.cancel.set()
        return r

    b.tb.call = cut
    t = b.hear("The can.")
    rb = b.tb.readback
    assert t.readback == "" and rb.pending is not None and not rb.pending.said_out and sk.calls == []
    b.cancel.clear()
    b.tb.call = call
    t = b.hear("Yes.")
    assert t.readback == "unsaid" and t.said == ["Just to check: the can, okay?"] and sk.calls == []
    t = b.hear("Yes.")
    assert t.readback == "yes" and sk.calls[:1] == ["look"]


def test_a_prefetched_decision_from_before_the_yes_is_not_used():
    """The voice prefetches the decider on the words so far; on a yes that request still said "nothing moves
    before their yes". The yes changed the state: the decider is asked again with the state as it is now."""
    b, sk = brain(by_turn([Decision("Sure.", "order", {"items": "can"})],
                          [Decision("", "fetch", {"item": "can"}), Decision("Done.")]))
    b.hear("The can.")
    b._prepared = ("Yes.", {"role": "user", "content": "Customer: Yes.\n[state] STALE read-back waiting"})
    b.hear("Yes.")
    assert not any("STALE" in str(m.get("content")) for m in b.msgs)
    assert sk.calls[:1] == ["look"]


def test_no_answers_the_read_back_and_stops_a_job():
    """One "no", two places. During a job (the arm fetching) a "no" at the start of a sentence stops it
    (loop.job_interrupt). While the read-back is said no job runs: "No." still cuts the line (worth_cutting's
    short answer), and the brain hears it as the answer -- the order is dropped; "No, the cup" is a correction."""
    from roplay.voice.barge import BargeJudge
    from roplay.voice.loop import Interrupt, job_interrupt
    from tests.test_b5_voice_audit import ITEMS, final, quiet_audio

    assert job_interrupt("No.", ITEMS) == "no" and job_interrupt("No, the cup.", ITEMS) == "no"
    for text, verdict in (("No.", "no"), ("No, the cup.", "other")):
        i = Interrupt(max_pause_s=60)
        i.busy = True
        i.recent = lambda a, b_: "So that's the can, right?"
        i.job = lambda: None  # the read-back: the order tool is done, nothing reaches into the table
        j = BargeJudge(i, hot=lambda: set(), items=lambda: ITEMS)
        j.on_event("barge", 7, 100.0, "speech")
        final(j, text, 100.0, 100.8, quiet_audio())
        assert i.gen == 1 and 7 not in i.skip, text  # cut, and answered
        b, sk = brain(by_turn([Decision("Sure.", "order", {"items": "can"})],
                              [Decision("Got it.", "order", {"items": "cup"})]))
        b.hear("The can.")
        t = b.hear(text)
        assert t.readback == verdict and sk.calls == [], text
        if verdict == "no":
            assert b.tb.world.order.items == [] and b.tb.readback.pending is None
        else:
            assert b.tb.world.order.items == ["cup"] and b.tb.readback.pending is not None


def test_each_read_back_is_numbered_and_the_yes_says_which_one_it_confirmed():
    """Work done early for a read-back (the live session's early rehearsal) is used only for a yes to that very one:
    a correction, a no or an expired yes is another read-back (or none)."""
    clock = Clock()
    b, sk = brain(by_turn([Decision("Sure.", "order", {"items": "can, cube"})],
                          [Decision("Got it.", "order", {"items": "can, cup"})],
                          [Decision("", "fetch", {"item": "can"}), Decision("Done.")]), clock=clock)
    rb = b.tb.readback
    b.hear("The can and the cube.")
    assert rb.pending.n == 1 and rb.confirmed_n is None
    b.hear("No, the can and the cup.")
    assert rb.pending.n == 2 and rb.confirmed_n is None
    b.hear("Yes.")
    assert rb.confirmed_n == 2 and rb.confirmed == ["can", "cup"]

    b, sk = brain(by_turn([Decision("Sure.", "order", {"items": "can"})], [Decision("unused")],
                          [Decision("Sure.", "order", {"items": "can"})], [Decision("unused")]), clock=clock)
    rb = b.tb.readback
    b.hear("The can.")
    b.hear("No.")
    assert rb.confirmed_n is None and rb.pending is None
    b.hear("The can.")
    assert rb.pending.n == 2
    clock.t += 45
    b.hear("Yes.")  # expired: read back again (a new one), nothing confirmed
    assert rb.pending.n == 3 and rb.confirmed_n is None
