"""The eyes off the Mac: SAM 3 on torch (TorchSam3), the MLX -> transformers weight converter, and a
chat VLM that may not take images (Edge-LLM on the Thor).

- the VLM check and the words-only choice against a fake local endpoint (no model, always runs);
- NMS and the engine picker (no model);
- the converter's conv layouts (needs torch);
- TorchSam3 on a real look (needs torch + transformers 5 + loadable weights: $ROPLAY_SAM3 or
  facebook/sam3; skipped otherwise): the cup by name, a box prompt's mask, same semantics as MlxSam3.
"""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest

from roplay.perception.eyes.segment import Mask, _nms, make_segmenter

DATA = Path(__file__).resolve().parents[1] / "data" / "robot"


# --- a fake chat endpoint ---------------------------------------------------------------------------
def _serve(images: str):
    """images: "ok" (answers 'Red' about a picture), "refuse" (HTTP 400 on image content), "ignore"."""
    seen = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            content = body["messages"][0]["content"]
            has_img = isinstance(content, list) and any(c.get("type") == "image_url" for c in content)
            seen.append(content)
            if has_img and images == "refuse":
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b'{"error": "image input not supported"}')
                return
            text = content if isinstance(content, str) else content[-1]["text"]
            if "colour is this image" in text:
                ans = "Red" if images == "ok" else "I can't see an image."
            elif "The person said" in text:
                ans = '{"ids": [2], "why": "the only red cylinder"}'
            else:
                ans = "OK"
            out = json.dumps({"choices": [{"message": {"content": ans}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(out)

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}/v1", seen


@pytest.mark.parametrize("images, mode", [("ok", "images"), ("refuse", "text"), ("ignore", "text")])
def test_chat_vlm_check(images, mode):
    from roplay.perception.eyes.vlm import ChatVlm

    srv, url, _ = _serve(images)
    try:
        v = ChatVlm(url, model="local", timeout=5)
        assert v.url.endswith("/v1/chat/completions")
        assert v.check() == mode
        assert v.text_only == (mode != "images")
    finally:
        srv.shutdown()


def test_chat_vlm_down():
    from roplay.perception.eyes.vlm import ChatVlm

    v = ChatVlm("http://127.0.0.1:9/v1", timeout=2)  # discard port: nothing listens
    assert v.check(timeout=2) == "down" and v.text_only


def test_choose_text_without_images():
    pytest.importorskip("mujoco")  # objects.py pulls in the scene layer
    from roplay.perception.eyes.objects import SeenObject
    from roplay.perception.eyes.vlm import ChatVlm, choose

    def obj(oid, colour, shape, ext, xy):
        return SeenObject(oid, np.zeros((0, 3)), np.ones((4, 4), bool), [], shape, (*xy, 0.8, 0.0), ext, 0.0, 0.9,
                          0.76, colour=colour)

    objs = [obj("obj_0", (240, 240, 235), "cylinder", (0.08, 0.08, 0.1), (0.8, 0.1)),
            obj("obj_1", (200, 30, 30), "cylinder", (0.066, 0.066, 0.12), (0.85, -0.1))]
    srv, url, seen = _serve("refuse")
    try:
        v = ChatVlm(url, timeout=5)
        assert v.check() == "text"
        hits = choose(None, v, "the red can", objs)
    finally:
        srv.shutdown()
    assert [h.oid for h in hits] == ["obj_1"] and "text only" in hits[0].why
    prompt = seen[-1]
    assert isinstance(prompt, str) and "red" in prompt and "white" in prompt and "the red can" in prompt


# --- no model -------------------------------------------------------------------------------------
def test_nms_keeps_the_best_of_duplicates():
    m = np.zeros((4, 4), bool)
    a, b, c = Mask(m, 0.9, (0, 0, 10, 10)), Mask(m, 0.5, (1, 1, 10, 10)), Mask(m, 0.7, (20, 20, 30, 30))
    assert [x.score for x in _nms([b, a, c])] == [0.9, 0.7]


def test_make_segmenter_picks():
    assert type(make_segmenter("projection")).__name__ == "ProjectionSegmenter"
    with pytest.raises(ValueError):
        make_segmenter("tensorrt")


def test_converter_layouts():
    torch = pytest.importorskip("torch")
    import importlib.util

    spec = importlib.util.spec_from_file_location("conv", Path(__file__).resolve().parents[1] / "scripts" / "sam3_mlx_to_hf.py")
    conv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conv)
    # Conv2d: torch (out, in, kh, kw) -> mlx (out, kh, kw, in) and back
    w = torch.randn(8, 3, 5, 7)
    assert torch.equal(conv.to_torch_layout("x.proj2.weight", w.permute(0, 2, 3, 1)), w)
    # ConvTranspose2d: torch (in, out, kh, kw) -> mlx (out, kh, kw, in) and back
    w = torch.randn(16, 8, 2, 2)
    assert torch.equal(conv.to_torch_layout("neck.fpn_layers.0.scale_layers.0.weight", w.permute(1, 2, 3, 0)), w)
    p = torch.randn(7, 1, 1, 64)
    assert torch.equal(conv.to_torch_layout("tracker_model.memory_temporal_positional_encoding", p), p)


# --- the model ------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def torch_sam3():
    pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    if not hasattr(tf, "Sam3TrackerModel"):
        pytest.skip("transformers without SAM 3")
    from roplay.perception.eyes.segment import TorchSam3

    try:
        return TorchSam3(device=os.environ.get("ROPLAY_SAM3_DEVICE", "cpu"))
    except OSError as e:
        pytest.skip(f"SAM 3 weights not available: {e}")


def test_torch_sam3_on_a_real_look(torch_sam3):
    from PIL import Image

    p = DATA / "a1" / "live10" / "live10_color.jpg"
    if not p.exists():
        pytest.skip("live10 not here")
    rgb = np.asarray(Image.open(p).convert("RGB"))
    enc = torch_sam3.encode(rgb)
    cups = torch_sam3.text(enc, "cup")
    assert cups and cups[0].score > 0.8 and cups[0].mask.shape == rgb.shape[:2]
    u0, v0, u1, v1 = cups[0].box
    assert 150 < u0 < 175 and 180 < u1 < 210 and 140 < v0 < 165 and 180 < v1 < 200  # MlxSam3: (163, 153, 196, 190)
    assert torch_sam3.text(enc, "giraffe") == []
    (m,) = torch_sam3.boxes(enc, [(u0 - 3, v0 - 3, u1 + 3, v1 + 3)])
    inter = (m.mask & cups[0].mask).sum() / max(1, (m.mask | cups[0].mask).sum())
    assert m.score > 0.5 and inter > 0.7  # the box around the cup gives the cup
