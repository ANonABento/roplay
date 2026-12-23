"""roplay/vid2sim/rayban.py: the pure pieces (no clips needed)."""

import numpy as np

from roplay.vid2sim import rayban


def _rle(m):
    f = np.concatenate([[0], m.ravel().astype(np.int8), [0]])
    d = np.flatnonzero(np.diff(f))
    return np.c_[d[0::2], d[1::2] - d[0::2]].ravel().tolist()


def test_rle_round_trip_and_centroid():
    m = np.zeros((7, 9), bool)
    m[2:5, 3:8] = True
    m[6, 0:9] = True  # a full row, runs into the next row's start in flat order
    r = _rle(m)
    assert (rayban.rle_decode(r, m.shape) == m).all()
    v, u = np.nonzero(m)
    cu, cv, a = rayban.rle_stats(r, m.shape)
    assert a == m.sum() and abs(cu - u.mean()) < 1e-9 and abs(cv - v.mean()) < 1e-9


def test_items_from_words_only_confident_known_nouns():
    words = [{"w": "the", "t0": 0, "p": 0.9}, {"w": "Coke,", "t0": 1.0, "p": 0.9}, {"w": "cup", "t0": 2.0, "p": 0.2},
             {"w": "socks", "t0": 3.0, "p": 0.8}]
    got = rayban.items_from_words(words)
    assert [g["item"] for g in got] == ["can", "sock"]


def test_hand_tracks_split_same_label_by_image_side():
    a = {"mp_label": "Right", "uv": [[600, 500]] * 21}
    b = {"mp_label": "Right", "uv": [[100, 500]] * 21}
    tr = rayban.hand_tracks([[a, b], [a]], 768)
    assert tr["left"][0] is b and tr["right"][0] is a
    assert tr["right"][1] is a and tr["left"][1] is None


def test_from_words_headings():
    assert rayban._from_words(0).startswith("from the near side")
    assert rayban._from_words(90).startswith("from the left")
    assert rayban._from_words(-90).startswith("from the right")
    assert rayban._from_words(180).startswith("from the far side")


def test_score_matches_by_grasp_time():
    picks = [{"t_grasp": 2.4, "t_release": 4.2, "hand": "right", "item": "red can"},
             {"t_grasp": 5.4, "t_release": None, "hand": "left", "item": "cup"},
             {"t_grasp": 12.0, "t_release": 13.0, "hand": "left", "item": "x"}]
    gt = [{"item": "red can", "hand": "right", "grasp": 2.2, "release": 4.0},
          {"item": "cup", "hand": "right", "grasp": 5.5, "release": 7.2},
          {"item": "cube", "hand": "left", "grasp": 8.5, "release": 10.8}]
    s = rayban.score(picks, gt)
    assert (s["found"], s["missed"], s["false"], s["hand_ok"], s["release_ok"]) == (2, 1, 1, 1, 1)


def test_warp_and_local_scale():
    H = np.diag([2.0, 2.0, 1.0])
    assert np.allclose(rayban.warp(H, [(1, 2)]), [[2, 4]])
    assert abs(rayban.local_scale(H, (5, 5)) - 2.0) < 1e-9
