"""The VLM's "it isn't there" (docs/research/vlm_none_1211.md): a named thing that isn't on the table gets no pick.

12-11 capture: with the VLM as find()'s fallback, absent things got answers ("the can" with no can -> the black
sock: asked with the phrase, the VLM saw the sock as "a metal can"). Now `choose` asks what each object is without
the phrase (once per look), then one word per object against the phrase (same / broader / narrower / guess /
similar / different); the code picks. Nothing matched: a thing it would have named on sight isn't there; a soft or
very thin thing gets a loose look among the objects it couldn't name. Mock VLM answers only (no model): choose over
a numbered image, ChatVlm (the Thor's Edge-LLM path: a fake local endpoint, with and without images), find()'s
fallback on a real 12-05 look.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")  # objects.py pulls in the scene layer
import roplay.perception.eyes.vlm as V  # noqa: E402
from roplay.perception.eyes.objects import SeenObject  # noqa: E402
from roplay.perception.eyes.vlm import ChatVlm, _matched, choose, recognisable, said_absent  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _fresh_cache():
    V._RECOGNISABLE.clear()
    yield
    V._RECOGNISABLE.clear()


@pytest.mark.parametrize("js, absent", [
    ({"present": False, "ids": [2]}, True), ({"present": "no", "ids": []}, True), ({"present": "false"}, True),
    ({"present": 0}, True), ({"present": True, "ids": [2]}, False), ({"present": "yes"}, False),
    ({"ids": [2]}, False),  # an older answer without "present": the ids decide
    ({}, False)])
def test_said_absent(js, absent):
    assert said_absent(js) is absent


@pytest.mark.parametrize("match, want", [
    ({"1": "same", "2": "different", "3": "guess"}, ([1], "same")),
    ({"1": "Broader", "2": "same"}, ([1, 2], "broader/same")),  # two fit: both (the robot asks which)
    ({"1": "different", "2": "guess"}, ([2], "guess")),  # a guess only when nothing is same / broader
    ({"1": "narrower", "2": "similar", "3": "different"}, ([], "none")),  # a cup is no proof of a mug
    (["different", "same"], ([2], "same")),  # a list in number order
    ({"9": "same", "x": "same"}, ([], "none")),  # numbers not in the image
    ("garbage", ([], "none"))])
def test_matched(match, want):
    assert _matched(match, 3) == want


def _obj(oid, u0, colour=(200, 30, 30), ext=(0.066, 0.066, 0.12)):
    m = np.zeros((400, 640), bool)
    m[200:240, u0:u0 + 30] = True
    return SeenObject(oid, np.zeros((0, 3)), m, [], "cylinder", (0.8, 0.0, 0.8, 0.0), ext, 0.0, 0.9, 0.76, colour=colour)


def _ov(objs):
    return SimpleNamespace(scene=SimpleNamespace(frames=SimpleNamespace(color=np.zeros((400, 640, 3), np.uint8))),
                           objects=objs)


class _Vlm:
    """Answers each of choose's calls by what is asked: what each object is (no phrase), the match, whether the
    named thing is soft / thin (words only), the loose look."""

    def __init__(self, match, names=None, hard=None, loose=None):
        self.match = match
        self.names = names or {"seen": {"1": ["black and white cylinder", "fabric", 0.05, "solid"],
                                        "2": "clear bottle"}, "might_be": {"1": ["battery", "spool"]}}
        self.hard = hard or {"soft": False, "across_cm": 7}
        self.loose = loose or {"present": False, "ids": [], "why": "none could"}
        self.prompts, self.kinds = [], []

    def _answer(self, prompt):
        for kind, key, ans in (("names", "For each number, say what the object is", self.names),
                               ("match", "compare what the person named", {"match": self.match, "why": "test"}),
                               ("hard", "Think of a typical one", self.hard),
                               ("loose", "None of the objects is clearly that", self.loose)):
            if key in prompt:
                self.kinds.append(kind)
                return json.dumps(ans)
        raise AssertionError(prompt[:80])

    def ask(self, image, prompt, max_tokens=300):
        self.prompts.append(prompt)
        return self._answer(prompt)

    def ask_text(self, prompt, max_tokens=300):
        self.prompts.append(prompt)
        return self._answer(prompt)


def test_absent_and_recognisable_is_no_pick():
    """'the can' with a sock and a bottle on the table: nothing matches, a can would have been named on sight."""
    objs = [_obj("obj_1", 100), _obj("obj_2", 300)]
    v = _Vlm({"1": "different", "2": "different"})
    assert choose(_ov(objs), v, "the can", objs) == []
    assert v.kinds == ["names", "match", "hard"]
    assert "the can" not in v.prompts[0]  # what each object is: asked without the phrase
    assert "1. black and white cylinder (might be: battery, spool)" in v.prompts[1] and "the can" in v.prompts[1]
    assert objs[0].about["name"] == "black and white cylinder" and objs[0].about["material_class"] == "fabric"


def test_a_match_is_picked_without_more_calls():
    objs = [_obj("obj_1", 100), _obj("obj_2", 300)]
    v = _Vlm({"1": "different", "2": "same"})
    (h,) = choose(_ov(objs), v, "the bottle", objs)
    assert h.oid == "obj_2" and h.score == 0.8 and h.why.startswith("VLM (same)")
    assert v.kinds == ["names", "match"]


def test_a_mug_for_a_cup_is_not_a_pick():
    objs = [_obj("obj_1", 100), _obj("obj_2", 300)]
    v = _Vlm({"1": "narrower", "2": "similar"}, hard={"soft": False, "across_cm": 9})
    assert choose(_ov(objs), v, "the mug", objs) == []


@pytest.mark.parametrize("hard", [{"soft": True, "across_cm": 9}, {"soft": False, "across_cm": 1.0}])
def test_soft_or_thin_things_get_a_loose_look(hard):
    objs = [_obj("obj_1", 100), _obj("obj_2", 300, ext=(0.084, 0.05, 0.047))]
    v = _Vlm({"1": "different", "2": "different"}, hard=hard,
             loose={"present": True, "ids": [2], "why": "could be a rolled-up one"})
    (h,) = choose(_ov(objs), v, "the sock", objs)
    assert h.oid == "obj_2" and h.score == 0.5 and "hard to recognise" in h.why
    assert v.kinds == ["names", "match", "hard", "loose"]
    assert "measured 8 x 5 cm, 5 cm tall" in v.prompts[-1]  # the loose look weighs the measured size too
    v = _Vlm({"1": "different", "2": "different"}, hard=hard)  # the loose look finds nothing either: no pick
    assert choose(_ov(objs), v, "the sock", objs) == []


def test_names_asked_once_per_look_and_hard_once_per_phrase():
    objs = [_obj("obj_1", 100), _obj("obj_2", 300)]
    ov = _ov(objs)
    v = _Vlm({"1": "different", "2": "different"})
    choose(ov, v, "the can", objs)
    choose(ov, v, "the can", objs)
    choose(ov, v, "the apple", objs)
    assert v.kinds == ["names", "match", "hard", "match", "match", "hard"]
    choose(ov, v, "the can", objs[:1])  # another set of objects (the ones out of reach): named on its own
    assert v.kinds[-2:] == ["names", "match"]


@pytest.mark.parametrize("raw, want", [('{"soft": false, "across_cm": 7}', True), ('{"soft": true, "across_cm": 20}', False),
                                       ('{"soft": "no", "across_cm": "2"}', False), ("no idea", True),
                                       ('{"soft": false, "across_cm": "about seven"}', True)])
def test_recognisable(raw, want):
    class T:
        def ask_text(self, prompt, max_tokens=300):
            assert "the thing" in prompt
            return raw
    assert recognisable(T(), "the thing") is want


def test_recognisable_fails_safe():
    class T:
        def ask_text(self, prompt, max_tokens=300):
            raise OSError("down")
    assert recognisable(T(), "the thing") is True  # no answer: "not there", never a loose guess


def test_one_call_mode_still_reads_present(monkeypatch):
    monkeypatch.setattr(V, "CHOOSE_MODE", "one")
    objs = [_obj("obj_1", 100), _obj("obj_2", 300)]
    prompts = []

    class One:
        def ask(self, image, prompt, max_tokens=300):
            prompts.append(prompt)
            return '{"seen": {"1": ["black sock roll", "fabric", 0.05, "solid"]}, "present": false, "ids": [1]}'
    assert choose(_ov(objs), One(), "the can", objs) == [] and len(prompts) == 1
    assert objs[0].about["name"] == "black sock roll"


# --- the Thor's path: an OpenAI-style endpoint (Edge-LLM), with and without images --------------------------
def _serve(images: bool, v: _Vlm, text_answer: str):
    seen = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            content = body["messages"][0]["content"]
            has_img = isinstance(content, list) and any(c.get("type") == "image_url" for c in content)
            seen.append(content)
            if has_img and not images:
                self.send_response(400)
                self.end_headers()
                return
            text = content if isinstance(content, str) else content[-1]["text"]
            if "colour is this image" in text:
                ans = "Red" if images else "?"
            elif "person said" in text and "measured" in text and "x =" in text:  # choose_text's list
                ans = text_answer
            elif "Reply with the word OK" in text:
                ans = "OK"
            else:
                ans = v._answer(text)
            out = json.dumps({"choices": [{"message": {"content": ans}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(out)

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}/v1", seen


@pytest.mark.parametrize("match, want", [({"1": "different", "2": "different"}, []),
                                         ({"1": "different", "2": "same"}, ["obj_2"])])
def test_chat_vlm_with_images(match, want):
    """Edge-LLM takes images on the Thor: the same calls as on the Mac (names, match, hard in words)."""
    objs = [_obj("obj_1", 100, (20, 20, 20)), _obj("obj_2", 300)]
    v = _Vlm(match)
    srv, url, seen = _serve(True, v, "")
    try:
        c = ChatVlm(url, timeout=5)
        assert c.check() == "images"
        hits = choose(_ov(objs), c, "the can", objs)
    finally:
        srv.shutdown()
    assert [h.oid for h in hits] == want
    assert v.kinds == (["names", "match", "hard"] if not want else ["names", "match"])
    assert isinstance(seen[-1], str) or seen[-1][0]["type"] == "image_url"


@pytest.mark.parametrize("present, want", [("false", []), ("true", ["obj_2"])])
def test_chat_vlm_text_only_present(present, want):
    objs = [_obj("obj_1", 100, (20, 20, 20)), _obj("obj_2", 300)]
    srv, url, seen = _serve(False, _Vlm({}), f'{{"present": {present}, "ids": [2], "why": "test"}}')
    try:
        c = ChatVlm(url, timeout=5)
        assert c.check() == "text"
        hits = choose(_ov(objs), c, "the can", objs)
    finally:
        srv.shutdown()
    assert [h.oid for h in hits] == want
    assert '"present"' in seen[-1]


# --- find(): the fallback says "not there" -> nothing, and the robot asks ----------------------------------
LOOK = ROOT / "data" / "robot" / "eyes" / "looks_1205" / "20261205_143820"


@pytest.mark.skipif(not LOOK.exists(), reason="12-05 look not in data/")
def test_find_returns_nothing_when_the_vlm_says_absent():
    from roplay.perception.eyes.objects import find
    from roplay.perception.eyes.record import replay_look
    from roplay.sim.g2_model import G2_SRC

    if not G2_SRC.exists():
        pytest.skip("third_party/genie_sim_robot_model not cloned")
    ov, _ = replay_look(LOOK)

    class Seg:  # the text head finds nothing: find() falls back to the VLM
        def text(self, enc, phrase, threshold=0.3):
            return []

    v = _Vlm({str(i): "different" for i in range(1, 30)}, names={"seen": {"1": "a toy"}})
    assert find(ov, Seg(), "the mushroom", vlm=v) == []
    assert "match" in v.kinds  # asked about what is within reach (and, that being nothing, what is beyond it)
    v = _Vlm({"1": "same"}, names={"seen": {"1": "a toy mushroom"}})
    (h,) = find(ov, Seg(), "the mushroom", vlm=v)
    assert h.oid and h.why.startswith("VLM (same)")
