"""Naming 12-13 (docs/research/eyes_naming_1213.md), on a real 12-05 look replayed without a model:

- the VLM's picture: numbers beside the objects (not over them) and, under the view in the same image, each
  numbered object on its own, close up;
- out of reach: every far match within TIE comes back (several cans out of reach: still "too far", never a pick),
  and a far match that fits the words clearly better than a weak near lookalike wins;
- the asking words ('pick that up', 'grab the ...') aren't sent to the text head as the thing's name.
"""

from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
from roplay.sim.g2_model import G2_SRC  # noqa: E402

pytestmark = pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")

from roplay.perception.eyes.record import replay_look  # noqa: E402

LOOK = Path(__file__).resolve().parents[1] / "data" / "robot" / "eyes" / "looks_1205" / "20261205_143820"


def _seg(*masks):
    from roplay.perception.eyes.segment import Mask

    class Seg:
        def text(self, enc, phrase, threshold=0.3):
            return [Mask(m.copy(), s, (0, 0, 0, 0), phrase) for m, s in masks]
    return Seg()


def test_the_vlm_sees_the_view_and_each_object_close_up_in_one_image():
    from roplay.perception.eyes import vlm as V

    ov, _ = replay_look(LOOK)
    objs = V.candidates(ov)
    view, shown = V.marked(ov, objs)
    img, shown2 = V.view_images(ov, objs)
    assert [o.oid for o in shown2] == [o.oid for o in shown]
    assert img.width == view.width and img.height > view.height  # the close-ups go under the view
    words = V._view_words(len(shown))
    assert "beside its object" in words and "close up" in words
    sheet = V.closeups(ov, shown)
    assert sheet.width >= V.TILE_PX and sheet.height >= V.TILE_PX


def test_the_numbers_sit_beside_the_objects_not_on_them():
    """The number's black tag covers none of the object's own pixels (it used to sit on its middle)."""
    from roplay.perception.eyes import vlm as V

    ov, _ = replay_look(LOOK)
    objs = V.candidates(ov)
    old = V.TAGS_BESIDE
    try:
        V.TAGS_BESIDE = False
        on = np.asarray(V.marked(ov, objs)[0])
        V.TAGS_BESIDE = True
        beside = np.asarray(V.marked(ov, objs)[0])
    finally:
        V.TAGS_BESIDE = old
    black = lambda a: (a.sum(axis=2) == 0)  # noqa: E731 -- the tag's fill
    assert black(on).sum() > 0 and black(beside).sum() > 0
    # the object of the biggest mask: its middle is black under an on-the-object tag, not with the tag beside it
    o = max(objs, key=lambda o: o.mask.sum())
    from roplay.perception.eyes.vlm import _crop_box

    u0, v0, u1, v1 = _crop_box(ov, objs)
    k = V.MARK_SIDE / max(u1 - u0, v1 - v0)
    vv, uu = np.nonzero(o.mask[v0:v1, u0:u1])
    # the object's own pixels in the picture (scaled like the view), and how many a tag blacks out: some under an
    # on-the-object tag, none with it beside (a centre-pixel check depended on the font's exact tag size)
    h, w = black(on).shape
    yy, xx = np.clip((vv * k).astype(int), 0, h - 1), np.clip((uu * k).astype(int), 0, w - 1)
    assert black(on)[yy, xx].sum() > 0 and black(beside)[yy, xx].sum() == 0


def test_a_vlm_answer_still_maps_to_the_objects_with_the_new_picture():
    import json

    from roplay.perception.eyes.vlm import candidates, choose, marked

    ov, _ = replay_look(LOOK)
    objs = marked(ov, candidates(ov))[1]

    class V:
        def ask(self, image, prompt, max_tokens=300):
            assert not isinstance(image, list) and "close up" in prompt
            if "The person said" not in prompt:
                return json.dumps({"seen": {str(i): "a thing" for i in range(1, len(objs) + 1)}})
            return json.dumps({"match": {"1": "same"}, "why": "test"})

    (h,) = choose(ov, V(), "the thing")
    assert h.oid == objs[0].oid


def test_every_far_match_within_the_tie_comes_back_and_none_is_a_pick():
    from roplay.perception.eyes.objects import TIE, find

    ov, _ = replay_look(LOOK)
    far = [o for o, why in ov.scenery if why == "out of reach" and o.mask is not None and o.mask.any()]
    if len(far) < 2:
        pytest.skip("this look has fewer than two things out of reach")
    a, b = far[:2]
    hits = find(ov, _seg((a.mask, 0.9), (b.mask, 0.9 - TIE / 2)), "the green thing")
    assert [h.far for h in hits] == [a.oid, b.oid] and not any(h.oid for h in hits)
    (h,) = find(ov, _seg((a.mask, 0.9), (b.mask, 0.9 - 2 * TIE)), "the green thing")  # clearly one
    assert h.far == a.oid


def test_a_clearly_better_far_match_beats_a_weak_near_lookalike():
    from roplay.perception.eyes.objects import TIE, find

    ov, _ = replay_look(LOOK)
    far = next(o for o, why in ov.scenery if why == "out of reach" and o.mask is not None and o.mask.any())
    near = next(o for o in ov.objects if o.label != "bin")
    (h,) = find(ov, _seg((near.mask, 0.4), (far.mask, 0.4 + 2 * TIE)), "the green thing")
    assert h.oid == "" and h.far == far.oid  # "I see it, it's too far", not the near lookalike
    (h,) = find(ov, _seg((near.mask, 0.8), (far.mask, 0.85)), "the green thing")  # as good: the near one, as before
    assert h.oid == near.oid and not h.far


def test_the_asking_words_are_not_the_things_name():
    from roplay.perception.eyes.objects import _noun, _words

    assert _noun(_words("pick that up")) == (None, "")
    assert _noun(_words("grab the red can")) == (None, "red can")
    assert _noun(_words("bring me the cup please")) == (None, "cup")
    assert _noun(_words("the can")) == (None, "can")  # a can is a thing, not a verb here


def test_the_text_head_also_reads_a_zoomed_crop_and_its_mask_comes_back_in_the_frame():
    """A model that finds the item only on the zoomed crop (as SAM 3 with the toy mushroom): find maps the crop's
    mask back into the frame and picks that object. One crop encoding per look, whatever the phrases."""
    from roplay.perception.eyes.objects import find
    from roplay.perception.eyes.segment import Mask

    ov, _ = replay_look(LOOK)
    ov.scenery = []  # (this look's clutter out of reach spans most of the frame: no zoom with it, ZOOM_GAIN)
    near = next(o for o in ov.objects if o.label != "bin")
    H, W = ov.scene.frames.color.shape[:2]

    class Zoomed:
        zoom_text = True
        encoded = []

        def encode(self, rgb):
            self.encoded.append(rgb.shape[:2])
            return {"shape": rgb.shape[:2]}

        def text(self, enc, phrase, threshold=0.3):
            if enc is ov.enc or enc["shape"] == (H, W):
                return []  # the whole frame: nothing
            (u0, v0, u1, v1) = ov.zoom[1]
            return [Mask(near.mask[v0:v1, u0:u1].copy(), 0.7, (0, 0, 0, 0), phrase)]

    seg = Zoomed()
    (h,) = find(ov, seg, "the toy")
    assert h.oid == near.oid
    (u0, v0, u1, v1) = ov.zoom[1]
    assert (u1 - u0) < W and (v1 - v0) < H
    assert abs((u1 - u0) / (v1 - v0) - W / H) < 0.05  # no more stretched than the frame
    find(ov, seg, "the other toy")
    assert len(seg.encoded) == 1


def test_a_stand_in_segmenter_is_never_asked_for_a_crop():
    from roplay.perception.eyes.objects import find

    ov, _ = replay_look(LOOK)

    class Plain:
        def encode(self, rgb):
            raise AssertionError("no crop for a stand-in")

        def text(self, enc, phrase, threshold=0.3):
            return []

    assert find(ov, Plain(), "the toy") == [] and ov.zoom is None
