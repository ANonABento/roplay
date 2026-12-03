"""The VLM side of the eyes (docs/vision_plan.md step 4): set-of-marks.

The objects the eyes already have (geometry + masks) are numbered on the head image; the VLM only
answers in those numbers, so every answer is an object with a measured place and size, never a
pixel guess. Two questions:

    vlm = MlxVlm()                               # Mac: Gemma 4 26B-A4B QAT 4-bit, with its vision tower
    choose(ov, vlm, "the thing left of the cup") # -> [Hit]: which number(s) the person means
    describe(ov, vlm)                            # one call: a name + physical guesses per number

Engines: `MlxVlm` (Mac, mlx-vlm) and `ChatVlm` (any OpenAI-style /v1/chat/completions that takes
images: Edge-LLM on the Thor). One method: `ask(image, prompt) -> str`. Calls go as their own
requests, never into the brain's conversation (its cached prefix stays warm).
"""

from __future__ import annotations

import base64
import io
import json
import re
import time
from typing import Dict, List, Optional, Protocol, Sequence

import numpy as np

from roplay.perception.eyes.objects import Hit, ObjectView, SeenObject

MARK_SIDE = 1280  # px: the crop around the items goes to the VLM scaled up to this (they're ~20-40 px in the
#                  640 x 400 head image; the VLM shrinks a full frame further and loses them)
CROP_MARGIN = 30  # px around the items in the head image
CROP_BIG_PX = 3000  # objects bigger than this (a laptop) don't decide the crop


class Vlm(Protocol):
    def ask(self, image, prompt: str, max_tokens: int = 300) -> str: ...


class MlxVlm:
    def __init__(self, repo: str = "lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit"):
        from mlx_vlm import load

        self.repo = repo
        self.model, self.proc = load(repo)
        self.last: Dict = {}

    def ask(self, image, prompt: str, max_tokens: int = 300) -> str:
        import tempfile

        from mlx_vlm import apply_chat_template, generate

        with tempfile.NamedTemporaryFile(suffix=".png") as f:
            image.save(f.name)
            p = apply_chat_template(self.proc, self.model.config, prompt, num_images=1)
            t0 = time.perf_counter()
            r = generate(self.model, self.proc, p, image=[f.name], max_tokens=max_tokens, temperature=0.0)
        self.last = dict(s=time.perf_counter() - t0, prompt_tokens=r.prompt_tokens, gen_tokens=r.generation_tokens,
                         peak_gb=r.peak_memory)
        return r.text


class ChatVlm:
    """OpenAI-style chat endpoint with image input (Edge-LLM on the Thor: http://127.0.0.1:18080)."""

    def __init__(self, url: str = "http://127.0.0.1:18080/v1/chat/completions", model: str = "", timeout: float = 30.0):
        self.url, self.model, self.timeout = url, model, timeout
        self.last: Dict = {}

    def ask(self, image, prompt: str, max_tokens: int = 300) -> str:
        import urllib.request

        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=90)
        b64 = base64.b64encode(buf.getvalue()).decode()
        body = {"model": self.model, "max_tokens": max_tokens, "temperature": 0.0,
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": prompt}]}]}
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            out = json.loads(r.read())
        self.last = dict(s=time.perf_counter() - t0, usage=out.get("usage"))
        return out["choices"][0]["message"]["content"]


# --- marks -----------------------------------------------------------------------------------------
def candidates(ov: ObjectView) -> List[SeenObject]:
    """What gets a number: every object except the bin and what's at someone's hand."""
    return [o for o in ov.objects if o.label != "bin" and not o.held and o.mask.any()]


def _crop_box(ov: ObjectView, objs: Sequence[SeenObject], margin: int = CROP_MARGIN):
    """The image region around the items (big things like a laptop don't stretch it), in pixels."""
    H, W = ov.scene.frames.color.shape[:2]
    small = [o for o in objs if o.mask.sum() < CROP_BIG_PX] or list(objs)
    us = np.concatenate([np.nonzero(o.mask)[1] for o in small])
    vs = np.concatenate([np.nonzero(o.mask)[0] for o in small])
    u0, u1 = max(0, int(us.min()) - margin), min(W, int(us.max()) + margin + 1)
    v0, v1 = max(0, int(vs.min()) - margin), min(H, int(vs.max()) + margin + 1)
    return u0, v0, u1, v1


def marked(ov: ObjectView, objs: Sequence[SeenObject]):
    """(image, objects numbered on it): the crop around the items, scaled up so the longer side is
    MARK_SIDE px, each object outlined and its number on it. Objects outside the crop aren't numbered."""
    from PIL import Image, ImageDraw, ImageFont
    from scipy import ndimage

    u0, v0, u1, v1 = _crop_box(ov, objs)
    k = MARK_SIDE / max(u1 - u0, v1 - v0)
    shown = []
    for o in objs:
        vv, uu = np.nonzero(o.mask)
        if u0 <= uu.mean() < u1 and v0 <= vv.mean() < v1:
            shown.append(o)
    img = Image.fromarray(ov.scene.frames.color[v0:v1, u0:u1]).resize((round((u1 - u0) * k), round((v1 - v0) * k)),
                                                                       Image.LANCZOS)
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    for n, o in enumerate(shown, 1):
        m = o.mask[v0:v1, u0:u1]
        edge = m & ~ndimage.binary_erosion(m, iterations=1)
        v, u = np.nonzero(edge)
        for x, y in zip(u, v):
            d.rectangle([x * k, y * k, x * k + max(1, k / 2), y * k + max(1, k / 2)], fill=(0, 255, 255))
        vv, uu = np.nonzero(m)
        cx, cy = uu.mean() * k, vv.mean() * k
        t = str(n)
        w, h = d.textbbox((0, 0), t, font=font)[2:]
        d.rectangle([cx - w / 2 - 4, cy - h / 2 - 4, cx + w / 2 + 4, cy + h / 2 + 4], fill=(0, 0, 0))
        d.text((cx - w / 2, cy - h / 2 - 2), t, fill=(255, 255, 255), font=font)
    return img, shown


def draw_marks(ov: ObjectView, objs: Sequence[SeenObject]):
    return marked(ov, objs)[0]


def _json(text: str) -> Optional[dict]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


CHOOSE = """You are the eyes of a robot arm at a table. This is the robot's view of the table; the \
objects on it are outlined in cyan and numbered 1 to {n} (each number is written on its object). \
"Left" and "right" are as seen in this image; "in front" means nearer the robot (lower in the image), \
"behind" means further away (higher in the image).

The person said: "{phrase}"

First look at each numbered object and say in a few words what it really is. Then answer which \
number(s) the person means. Rules:
- Only numbers written in the image.
- If two or more objects fit equally well, list them all (the robot will ask which).
- The person knows these objects better than the camera shows them: a toy, a rolled-up pair of \
socks, a part from a car can look like a plain blob or rod from here. Pick an object if it could \
plausibly be what they named (shape, size and colour fit).
- Only if no object could plausibly be it is the answer an empty list (they asked for a banana \
and there's nothing banana-like).

Reply with JSON only: {{"seen": {{"1": "...", "2": "..."}}, "ids": [<numbers>], "why": "<a few words>"}}"""


def choose(ov: ObjectView, vlm: Vlm, phrase: str, objs: Optional[Sequence[SeenObject]] = None) -> List[Hit]:
    """Which object(s) the phrase means, by the VLM over the numbered image."""
    objs = list(objs) if objs is not None else candidates(ov)
    if not objs:
        return []
    img, objs = marked(ov, objs)
    raw = vlm.ask(img, CHOOSE.format(n=len(objs), phrase=phrase), max_tokens=100 + 20 * len(objs))
    js = _json(raw) or {}
    ids = [int(i) for i in js.get("ids", []) if str(i).isdigit() and 1 <= int(i) <= len(objs)]
    why = str(js.get("why", raw[:80]))
    return [Hit(objs[i - 1].oid, 0.8, f"VLM: {why}") for i in dict.fromkeys(ids)]


DESCRIBE = """You are the eyes of a robot arm at a table. The objects it can see are outlined in cyan and \
numbered 1 to {n} in the image. For each number, say what it is, briefly, as a person would name it \
(e.g. "red soda can", "white paper cup", "black sock roll"), and guess its physical properties.

Reply with JSON only, one entry per number:
{{"objects": [{{"id": 1, "name": "...", "colour": "...", "material": "...", "mass_g": <number>, \
"rigid": true|false, "fragile": true|false, "holds_liquid": true|false}}, ...]}}"""


def describe(ov: ObjectView, vlm: Vlm, objs: Optional[Sequence[SeenObject]] = None) -> Dict[str, dict]:
    """One call: a name and physical guesses for every numbered object (priors: the hand's touch
    overrides them). Returns oid -> dict, also kept on each object as `about`."""
    objs = list(objs) if objs is not None else candidates(ov)
    if not objs:
        return {}
    img, objs = marked(ov, objs)
    raw = vlm.ask(img, DESCRIBE.format(n=len(objs)), max_tokens=80 + 70 * len(objs))
    js = _json(raw) or {}
    out = {}
    for e in js.get("objects", []):
        try:
            i = int(e.get("id"))
        except (TypeError, ValueError):
            continue
        if 1 <= i <= len(objs):
            out[objs[i - 1].oid] = e
            objs[i - 1].about = dict(e)
    return out
