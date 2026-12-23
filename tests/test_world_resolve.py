"""Finding an item by its name among look-alikes (WorldState.resolve): the shelf drink's "a ginger
ale, please" next to the root beer, "sparkling water" next to tonic water, "coke" next to diet coke."""

from roplay.orchestrator.world import WorldState
from roplay.persona import load_persona
from roplay.skills import load_library
from roplay.storage.schemas import PerceivedObject


def _world(labels):
    w = WorldState(["shelf", "counter"], load_persona("rookie"), load_library())
    objs = [PerceivedObject(object_id=f"{lab.replace(' ', '_')}_{i}", label=lab, station="shelf",
                            pose=(0.1 * i, 0.0, 0.85, 0.0), extents=(0.066, 0.066, 0.122), shape="cylinder",
                            stamp=0.0, source="sim_truth")
            for i, lab in enumerate(labels)]
    w.see(objs, 0.0, "shelf")
    return w


def test_a_shared_word_doesnt_pick_the_look_alike():
    w = _world(["tonic water", "sparkling water", "coke", "diet coke", "ginger ale", "root beer"])
    o, why = w.resolve("sparkling water", 0.1)
    assert o.label == "sparkling water", why
    assert w.resolve("tonic water", 0.1)[0].label == "tonic water"
    assert w.resolve("coke", 0.1)[0].label == "coke"  # the exact label, not the diet one
    assert w.resolve("diet coke", 0.1)[0].label == "diet coke"
    assert w.resolve("a can of coke", 0.1)[0].label == "coke"  # fewest words beyond the name's
    assert w.resolve("ginger ale", 0.1)[0].label == "ginger ale"


def test_equally_good_different_labels_ask_instead_of_guessing():
    w = _world(["tonic water", "sparkling water", "coke"])
    o, why = w.resolve("water", 0.1)
    assert o is None and why.startswith("ambiguous") and "sparkling water" in why and "tonic water" in why
    # two of the same label are no question: the surest one
    w2 = _world(["coke", "coke", "diet coke"])
    assert w2.resolve("coke", 0.1)[0].label == "coke"


def test_skill_match_and_ids_still_work():
    w = _world(["fry carton", "soda cup"])
    assert w.resolve("fries", 0.1)[0].label == "fry carton"  # no shared word: the same pick skill
    assert w.resolve("soda", 0.1)[0].label == "soda cup"
    assert w.resolve("soda_cup_1", 0.1)[0].object_id == "soda_cup_1"
    assert w.resolve("burger", 0.1) == (None, "no burger known")
