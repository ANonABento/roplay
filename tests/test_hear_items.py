"""roplay.voice.hear_items: a misheard item name -> the seen thing it sounds like (robot 12-15 turns)."""

import time

from roplay.voice.hear_items import ItemEars, phonetic, similar

LIB = ["can", "cup", "mug", "bottle", "cube", "box", "sock", "burger box", "fry", "tennis ball", "ping pong ball",
       "ball", "apple", "orange", "banana", "pen", "phone", "sponge", "tape", "toy", "book"]
KNOWN = ["stop", "wait", "hold on", "cancel", "never mind", "put it in the bin", "clear the table", "bin", "table",
         "relaxed idle", "easy shrug", "wave", "bow"]


def ears(scene=()):
    scene = list(scene)
    return ItemEars(lambda: scene + LIB, lambda: KNOWN, lambda: scene)


def test_robot_1215_misheard_names():
    e = ears(["yellow perforated ball"])
    assert e("The canon.") == "The can."
    assert e("The Ken") == "The can"
    assert e("The yellow bing.") == "The yellow ball."  # the only yellow thing the look saw
    assert e("Pick up the cannon.") == "Pick up the can."


def test_the_phrase_words_beat_a_sound_alike():
    assert ears(["white cube"])("Let's put the white tube into the bin.") == "Let's put the white cube into the bin."
    assert ears(["white cube", "white cup"])("the white tube") == "the white tape"  # two white things: by sound


def test_right_and_unrelated_turns_unchanged():
    e = ears(["yellow ball", "red can"])
    for t in ["Yes, can you do the can first?", "How do you say goat", "And Spanish.", "Can you give a bow?",
              "Uh pick up the yellow ball on the left side.", "Can you tell me about the menu?", "Put it in the bin.",
              "the bottom one", "Move your hand.", "adaptive.", "the cans", "Stop.", "the other side", ""]:
        assert e(t) == t, t


def test_ambiguous_or_far_is_left_alone():
    e = ItemEars(lambda: ["cap", "cup"], lambda: ())
    assert e("the cop") == "the cop"  # as much "cap" as "cup": the brain asks
    assert ears()("the dirt") == "the dirt"


def test_sound_key():
    assert phonetic("ken") == phonetic("can") == "KAN"
    assert phonetic("bing") == phonetic("ping")
    assert similar("canon", "can") >= 0.78 > similar("left", "lid")


def test_nothing_to_match_and_errors_keep_the_turn():
    assert ItemEars(lambda: [], lambda: ())("The canon.") == "The canon."

    def boom():
        raise RuntimeError("no scene")
    assert ItemEars(boom, lambda: ())("The canon.") == "The canon."


def test_fast():
    e = ears(["yellow perforated ball", "red can", "white cube"])
    t = time.perf_counter()
    for _ in range(200):
        e("Uh pick up the yellow bing on the left side, then the canon.")
    assert (time.perf_counter() - t) / 200 < 0.005  # well under a millisecond in practice


def test_brain_voice_hears_the_corrected_turn_and_the_prefetch_still_hits():
    """BrainVoice.hear_as (run.py: TableLive.hear_items) runs on the peek and the final alike, so the prefetch started
    on "The canon" is taken over by the final "The canon." and the brain reads "can" in both."""
    import time

    from test_brain_link import _prefetching

    inner, dec, bv = _prefetching([("The can.", ("order", '{"items": "can"}')), ("", None)])
    bv.hear_as = ItemEars(lambda: ["can", "cup"], lambda: ())
    bv.prepare("The canon")
    time.sleep(0.05)
    "".join(bv.stream("The canon."))
    assert dec.hits == 1 and "The can" in inner.opened[0] and "canon" not in inner.opened[0]


def test_table_live_keeps_the_latest_looks_names(monkeypatch):
    from types import SimpleNamespace

    from roplay.voice.table_live import TableLive

    t = TableLive.__new__(TableLive)  # only the word bookkeeping (no arm, no eyes)
    t.seen_words, t.scene_names, t.on_words, t._want = ["can", "cup"], [], None, "the ken"
    t._hear_scene(SimpleNamespace(labels=["yellow perforated ball", "obj"], scene=None))
    assert t.scene_names == ["yellow perforated ball"]
    assert t.seen_words == ["can", "cup", "yellow perforated ball", "ken"]
    t._hear_scene(SimpleNamespace(labels=["red can"], scene=None))
    assert t.scene_names == ["red can"]  # this look's, not every look's
