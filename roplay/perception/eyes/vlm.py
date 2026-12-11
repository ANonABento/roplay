"""The VLM side of the eyes (docs/vision_plan.md step 4): set-of-marks.

The objects the eyes already have (geometry + masks) are numbered on the head image; the VLM only
answers in those numbers, so every answer is an object with a measured place and size, never a
pixel guess. Two questions:

    vlm = MlxVlm()                               # Mac: Gemma 4 26B-A4B QAT 4-bit, with its vision tower
    choose(ov, vlm, "the thing left of the cup") # -> [Hit]: which number(s) the person means
    describe(ov, vlm)                            # one call: a name + physical guesses per number

Engines: `MlxVlm` (Mac, mlx-vlm) and `ChatVlm` (any OpenAI-style /v1/chat/completions: Edge-LLM on
the Thor). One method: `ask(image, prompt) -> str`. An endpoint that won't take images
(`ChatVlm.check()` -> "text") still answers `choose` in words: `choose_text` lists the numbered
objects by what the eyes measured (name if any, colour, shape, size, where) instead of a picture. Calls go as their own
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

from roplay.models import spec as _spec
from roplay.perception.eyes.objects import Hit, ObjectView, SeenObject

MARK_SIDE = 1280  # px: the crop around the items goes to the VLM scaled up to this (they're ~20-40 px in the
#                  640 x 400 head image; the VLM shrinks a full frame further and loses them)
CROP_MARGIN = 30  # px around the items in the head image
CROP_BIG_PX = 3000  # objects bigger than this (a laptop) don't decide the crop


class Vlm(Protocol):
    def ask(self, image, prompt: str, max_tokens: int = 300) -> str: ...


class MlxVlm:
    def __init__(self, repo: Optional[str] = None):  # default: configs/models.yaml's vlm mlx
        from mlx_vlm import load

        from roplay.models import spec

        repo = repo or spec("vlm", "mlx")["hf"]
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


EDGE_URL = _spec("vlm", "edge").server + "/v1"  # Edge-LLM on the Thor (model id "local"): configs/models.yaml


class ChatVlm:
    """OpenAI-style chat endpoint (Edge-LLM on the Thor: http://127.0.0.1:18090/v1, model "local").
    `url` may be the base (.../v1) or the full .../chat/completions. Whether it takes images is
    unknown up front: `check()` says "images" (it saw a test picture), "text" (it answers but an image
    request fails, or the picture is ignored) or "down"; with "text" the eyes use `choose_text`."""

    def __init__(self, url: str = EDGE_URL, model: str = "local", timeout: float = 30.0):
        url = url.rstrip("/")
        self.url = url if url.endswith("/chat/completions") else url + "/chat/completions"
        self.model, self.timeout = model, timeout
        self.last: Dict = {}
        self.text_only = False  # set by check(): find() then asks in words, not over the numbered image
        self.mode = "unchecked"
        self.why = ""

    def _post(self, content, max_tokens: int, timeout: Optional[float] = None) -> str:
        import urllib.request

        body = {"model": self.model, "max_tokens": max_tokens, "temperature": 0.0,
                "messages": [{"role": "user", "content": content}]}
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
            out = json.loads(r.read())
        self.last = dict(s=time.perf_counter() - t0, usage=out.get("usage"))
        return out["choices"][0]["message"]["content"] or ""

    def ask(self, image, prompt: str, max_tokens: int = 300) -> str:
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=90)
        b64 = base64.b64encode(buf.getvalue()).decode()
        return self._post([{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                           {"type": "text", "text": prompt}], max_tokens)

    def ask_text(self, prompt: str, max_tokens: int = 300) -> str:
        return self._post(prompt, max_tokens)

    def check(self, timeout: float = 20.0) -> str:
        """One small image request (a plain red square: "what colour?"), then text alone if that
        fails. Sets `mode` ("images" | "text" | "down"), `text_only` and `why`; returns the mode."""
        from PIL import Image

        try:
            buf = io.BytesIO()
            Image.new("RGB", (64, 64), (220, 20, 20)).save(buf, format="JPEG", quality=90)
            b64 = base64.b64encode(buf.getvalue()).decode()
            ans = self._post([{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                              {"type": "text", "text": "What colour is this image? One word."}], 10, timeout)
            if "red" in ans.lower():
                self.mode, self.text_only, self.why = "images", False, f"saw the test image ({ans.strip()[:20]!r})"
                return self.mode
            why = f"image request answered {ans.strip()[:40]!r} for a red square: images ignored"
        except Exception as e:  # noqa: BLE001 -- any refusal (HTTP 4xx/5xx, bad JSON) means no images
            why = f"image request refused: {_err(e)}"
        try:
            self._post("Reply with the word OK.", 5, timeout)
        except Exception as e:  # noqa: BLE001
            self.mode, self.text_only, self.why = "down", True, f"{why}; text request failed too: {_err(e)}"
            return self.mode
        self.mode, self.text_only, self.why = "text", True, why
        return self.mode


def _err(e: Exception) -> str:
    body = ""
    if hasattr(e, "read"):
        try:
            body = e.read().decode(errors="replace")[:160]
        except Exception:  # noqa: BLE001
            pass
    return f"{type(e).__name__}: {e} {body}".strip()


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
    font = None
    for f in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            font = ImageFont.truetype(f, 22)
            break
        except OSError:
            pass
    font = font or ImageFont.load_default()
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

Reply with JSON only: {{"seen": {{"1": {seen_eg}, "2": {seen_eg}}}, "ids": [<numbers>], "why": "<a few words>"}}{seen_how}"""
SEEN_PLAIN = '"..."'
SEEN_PHYS = '["<what it is>", "<material>", <mass in kg>, "<solid|hollow|liquid>"]'
SEEN_PHYS_HOW = """
For each "seen" entry: what it is, its main material (metal, plastic, glass, ceramic, paper, wood, \
rubber, fabric, foam, food), a guess of its mass in kg, and whether it is solid, hollow (empty) or \
holds liquid."""
PHYS_KEYS = ("name", "material_class", "estimated_mass_kg", "hollow_or_liquid")


def _physics_on() -> bool:
    """Ask for material / mass / hollow-or-liquid in `choose`'s "seen" (the twin's item physics, no extra
    call). ROPLAY_VLM_PHYSICS=0 turns it off (fewer tokens on a slow engine)."""
    import os

    return os.environ.get("ROPLAY_VLM_PHYSICS", "1") not in ("0", "false", "no", "")


def _seen_entry(v) -> dict:
    """One "seen" value as {name, material_class, estimated_mass_kg, hollow_or_liquid}: a string (name
    only), a list in that order, or a dict with any of those (or describe's material / mass_g) keys.
    Missing or garbled parts are left out; the physics tiers cope."""
    if isinstance(v, str):
        return {"name": v} if v.strip() else {}
    if isinstance(v, (list, tuple)):
        return {k: x for k, x in zip(PHYS_KEYS, v) if x not in (None, "")}
    if isinstance(v, dict):
        out = {k: v[k] for k in v if v[k] not in (None, "")}
        if "material_class" not in out and "material" in out:
            out["material_class"] = out["material"]
        if "estimated_mass_kg" not in out and "mass_kg" in out:
            out["estimated_mass_kg"] = out["mass_kg"]
        return out
    return {}


def _keep_seen(js: dict, objs: Sequence[SeenObject]) -> None:
    """The VLM's "seen" words for each numbered object onto its `about` (to_tabletop reads them)."""
    seen = js.get("seen")
    if isinstance(seen, list):  # [{"id": 1, ...}] or plain entries in number order
        seen = {str(e.get("id", n)) if isinstance(e, dict) else str(n): e for n, e in enumerate(seen, 1)}
    if not isinstance(seen, dict):
        return
    for k, v in seen.items():
        try:
            i = int(str(k).strip())
        except ValueError:
            continue
        if 1 <= i <= len(objs):
            e = _seen_entry(v)
            if e:
                objs[i - 1].about = {**(objs[i - 1].about or {}), **e}


def choose(ov: ObjectView, vlm: Vlm, phrase: str, objs: Optional[Sequence[SeenObject]] = None) -> List[Hit]:
    """Which object(s) the phrase means, by the VLM over the numbered image."""
    objs = list(objs) if objs is not None else candidates(ov)
    if not objs:
        return []
    if getattr(vlm, "text_only", False):
        return choose_text(ov, vlm, phrase, objs)
    img, objs = marked(ov, objs)
    phys = _physics_on()
    prompt = CHOOSE.format(n=len(objs), phrase=phrase, seen_eg=SEEN_PHYS if phys else SEEN_PLAIN,
                           seen_how=SEEN_PHYS_HOW if phys else "")
    raw = vlm.ask(img, prompt, max_tokens=100 + (40 if phys else 20) * len(objs))
    js = _json(raw) or {}
    _keep_seen(js, objs)
    ids = [int(i) for i in js.get("ids", []) if str(i).isdigit() and 1 <= int(i) <= len(objs)]
    why = str(js.get("why", raw[:80]))
    return [Hit(objs[i - 1].oid, 0.8, f"VLM: {why}") for i in dict.fromkeys(ids)]


CHOOSE_TEXT = """You help a robot arm at a table pick the object a person means. The robot cannot show \
you a picture; these are the objects its eyes measured (x = metres ahead of the robot, y = metres to \
its left, so a bigger y is further left and a smaller x is nearer the robot; size in cm; colour is the \
measured average, names come from a detector and may be missing or rough):
{objects}

The person said: "{phrase}"

Which number(s) does the person mean? Rules:
- Only numbers from the list.
- If two or more objects fit equally well, list them all (the robot will ask which).
- If nothing could plausibly be it, the answer is an empty list.

Reply with JSON only: {{"ids": [<numbers>], "why": "<a few words>"}}"""


def _colour_word(rgb) -> str:
    r, g, b = (float(x) for x in rgb)
    hi, lo = max(r, g, b), min(r, g, b)
    if hi < 60:
        return "black"
    if hi - lo < 30:
        return "white" if hi > 190 else "grey"
    import colorsys

    h = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)[0] * 360
    for edge, name in ((15, "red"), (40, "orange"), (70, "yellow"), (160, "green"), (200, "cyan"), (255, "blue"),
                       (290, "purple"), (335, "pink"), (361, "red")):
        if h < edge:
            return name
    return "red"


def describe_objects_text(objs: Sequence[SeenObject]) -> str:
    """One line per object (numbered from 1): what the eyes measured, in words."""
    lines = []
    for n, o in enumerate(objs, 1):
        x, y = o.pose[:2]
        e = np.asarray(o.extents) * 100
        name = o.label or (o.about or {}).get("name", "") or "unnamed"
        lines.append(f"{n}. {name}; {_colour_word(o.colour)} (RGB {tuple(int(c) for c in o.colour)}); {o.shape}; "
                     f"{e[0]:.0f} x {e[1]:.0f} x {e[2]:.0f} cm (height {e[2]:.0f}); at x {x:.2f}, y {y:+.2f}")
    return "\n".join(lines)


def choose_text(ov: ObjectView, llm, phrase: str, objs: Optional[Sequence[SeenObject]] = None) -> List[Hit]:
    """`choose` without a picture, for an LLM that takes no images: the objects as measured, in words."""
    objs = list(objs) if objs is not None else candidates(ov)
    if not objs:
        return []
    raw = llm.ask_text(CHOOSE_TEXT.format(objects=describe_objects_text(objs), phrase=phrase),
                       max_tokens=60 + 10 * len(objs))
    js = _json(raw) or {}
    ids = [int(i) for i in js.get("ids", []) if str(i).isdigit() and 1 <= int(i) <= len(objs)]
    why = str(js.get("why", raw[:80]))
    return [Hit(objs[i - 1].oid, 0.6, f"LLM (text only): {why}") for i in dict.fromkeys(ids)]


DESCRIBE = """You are the eyes of a robot arm at a table. The objects it can see are outlined in cyan and \
numbered 1 to {n} in the image. For each number, say what it is, briefly, as a person would name it \
(e.g. "red soda can", "white paper cup", "black sock roll"), and guess its physical properties: \
main material (metal, plastic, glass, ceramic, paper, wood, rubber, fabric, foam, food), mass in kg, \
and whether it is solid, hollow (empty) or holds liquid.

Reply with JSON only, one entry per number:
{{"objects": [{{"id": 1, "name": "...", "colour": "...", "material_class": "...", "estimated_mass_kg": <number>, \
"hollow_or_liquid": "solid|hollow|liquid", "rigid": true|false, "fragile": true|false}}, ...]}}"""


def describe(ov: ObjectView, vlm: Vlm, objs: Optional[Sequence[SeenObject]] = None) -> Dict[str, dict]:
    """One call: a name and physical guesses for every numbered object (priors: the hand's touch
    overrides them). Returns oid -> dict, also kept on each object as `about`."""
    objs = list(objs) if objs is not None else candidates(ov)
    if not objs or getattr(vlm, "text_only", False):  # names from a picture: nothing to do without images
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
            objs[i - 1].about = {**(objs[i - 1].about or {}), **_seen_entry(e)}
    return out


PHYSICS_ONE = """You are the eyes of a robot arm at a table. The object outlined in cyan and numbered 1 is the \
one the robot is about to pick up{named}. Guess its physical properties: its main material (metal, \
plastic, glass, ceramic, paper, wood, rubber, fabric, foam, food), its mass in kg, and whether it is \
solid, hollow (empty) or holds liquid.

Reply with JSON only: {{"name": "<what it is>", "material_class": "...", "estimated_mass_kg": <number>, \
"hollow_or_liquid": "solid|hollow|liquid"}}"""


def physics_for_chosen(ov: ObjectView, vlm, oid: Optional[str], named: str = "") -> Dict:
    """One small VLM call about the chosen item only, when nothing else gave its physics: its name
    (`named`: the person's words, the detector's label, the VLM's earlier name) matches no catalogue
    kind and the earlier `choose` call left no material / mass on it. The answer goes on its `about`
    (to_tabletop's vlm tier). Returns {"asked": bool, "why": str, "secs": float, "said": {...}}.
    ROPLAY_VLM_PHYSICS=0, no VLM or a text-only one: not asked."""
    from roplay.perception.eyes.physics import match_kind

    o = next((x for x in ov.objects if x.oid == oid), None) if oid else None
    if o is None:
        return {"asked": False, "why": "nothing chosen", "secs": 0.0}
    about = o.about or {}
    if not _physics_on():
        return {"asked": False, "why": "off (ROPLAY_VLM_PHYSICS=0)", "secs": 0.0}
    if vlm is None or getattr(vlm, "text_only", False):
        return {"asked": False, "why": "no VLM that sees images", "secs": 0.0}
    shape = "cylinder" if o.shape == "cylinder" else "box"
    dims = [o.extents[0] / 2, o.extents[2]] if shape == "cylinder" else list(o.extents)
    for n in (o.label, named, about.get("name", "")):
        if n and match_kind(n, shape, dims) is not None:
            return {"asked": False, "why": f"catalogue knows {n!r}", "secs": 0.0}
    if about.get("material_class") or about.get("estimated_mass_kg") is not None:
        return {"asked": False, "why": "choose already said", "secs": 0.0}
    t0 = time.time()
    try:
        img, _ = marked(ov, [o])
        raw = vlm.ask(img, PHYSICS_ONE.format(named=f' (the person called it "{named}")' if named else ""), max_tokens=80)
    except Exception as e:  # noqa: BLE001 -- a failed call costs the prior, never the look
        return {"asked": True, "why": f"failed ({type(e).__name__}: {e})", "secs": round(time.time() - t0, 2)}
    secs = round(time.time() - t0, 2)
    e = _seen_entry(_json(raw) or {})
    if not e:
        return {"asked": True, "why": "no usable answer", "secs": secs, "raw": raw[:120]}
    o.about = {**about, **e}
    return {"asked": True, "why": "ok", "secs": secs, "said": e}
