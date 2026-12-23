"""Object memory (navigation 3): sightings merge, decay, misses, 'usually at', persistence, and the brain's
MemoryState fed from it."""

import pytest

from roplay.runtime.navigation.landmarks import Sighting
from roplay.runtime.navigation.object_memory import FRESH_CONF, HALF_LIFE_S, ObjectMemory
from roplay.storage.schemas import MemoryState


def _s(label, x, y, z=0.8, score=0.9):
    import numpy as np

    return Sighting(label, np.zeros((1, 2), int), z, score, 0.0, (0.0, 0.0), "item", (x, y, z))


def test_sightings_merge_and_decay():
    m = ObjectMemory()
    m.add_look([_s("soda can", 2.0, 1.0)], None, (0, 0, 0), 0.0)
    m.add_look([_s("soda can", 2.1, 1.0)], None, (0, 0, 0), 10.0)  # nudged: same can
    r = m.recall("soda can", 10.0)
    assert len(r) == 1 and r[0].pose[0] == pytest.approx(2.1) and r[0].fresh
    later = m.recall("soda can", 10.0 + 2 * HALF_LIFE_S)[0]
    assert later.conf == pytest.approx(0.9 / 4, rel=1e-3) and not later.fresh
    m.add_look([_s("soda can", 5.0, 1.0)], None, (0, 0, 0), 20.0)  # far away: a second can
    assert len(m.recall("soda can", 20.0)) == 2


def test_usually_at_counts_places_and_a_persons_answer():
    m = ObjectMemory()
    place = lambda x, y: "counter" if x > 8 else "table"  # noqa: E731
    m.add_look([_s("mug", 9.0, 0.0)], None, (0, 0, 0), 0.0, place)
    m.add_look([_s("mug", 9.05, 0.0)], None, (0, 0, 0), 5.0, place)  # same place: no new count
    m.add_look([_s("mug", 7.0, -1.0)], None, (0, 0, 0), 100.0, place)  # moved to the table (a second entry)
    assert dict(m.usually_at("mug")) == {"counter": 1, "table": 1}
    m.told("mug", "counter", 200.0)
    assert m.usually_at("mug")[0] == ("counter", 3)


def test_a_look_that_should_see_it_and_doesnt_lowers_confidence():
    class View:  # a camera at the base looking straight ahead (+x), the item 1.5 m ahead in plain view
        K = (300.0, 300.0, 320.0, 200.0)
        import numpy as np
        depth = np.full((400, 640), 5.0, np.float32)

        def cam_in_base(self):
            import numpy as np
            return np.array([0.0, 0.0, 0.8]), np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    m = ObjectMemory()
    m.record("book", (1.5, 0.0, 0.8), 0.0, 0.9)
    m.add_look([], View(), (0.0, 0.0, 0.0), 1.0)
    assert m.recall("book", 1.0)[0].conf < FRESH_CONF


def test_persisted_per_map_and_fed_to_memory_state(tmp_path):
    m = ObjectMemory("7", tmp_path)
    m.record("tennis ball", (1.0, 2.0, 0.76), 50.0, 0.8, "table")
    m.save()
    m2 = ObjectMemory("7", tmp_path)
    assert m2.recall("tennis ball", 50.0)[0].place == "table"
    ms = MemoryState()
    m2.to_memory_state(ms, 60.0)
    (oid, e), = ms.objects.items()
    assert e.semantic_label == "tennis ball" and e.last_known_pose == (1.0, 2.0, 0.76) and e.last_seen_ts == 50.0
    assert ObjectMemory("8", tmp_path).entries == []  # another map: its own memory
