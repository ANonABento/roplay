"""The VLM side of the eyes (docs/vision_plan.md step 4): set-of-marks.

The objects the eyes already have (geometry + masks) are numbered on the head image; the VLM only
answers in those numbers, so every answer is an object with a measured place and size, never a
pixel guess. Two questions:

    vlm = MlxVlm()                               # Mac: Gemma 4 26B-A4B QAT 4-bit, with its vision tower
    choose(ov, vlm, "the thing left of the cup") # -> [Hit]: which number(s) the person means; [] = it isn't there
    describe(ov, vlm)                            # one call: a name + physical guesses per number

`choose` names the objects first without the phrase (once per look), then matches the phrase against
those names, so a thing that isn't on the table gets no lookalike (docs/research/vlm_none_1211.md).

Engines: `MlxVlm` (Mac, mlx-vlm) and `ChatVlm` (any OpenAI-style /v1/chat/completions: Edge-LLM on
the Thor). Methods: `ask(image, prompt) -> str`, `ask_text(prompt) -> str`. An endpoint that won't take images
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
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from roplay.models import spec as _spec
from roplay.perception.eyes.objects import Hit, ObjectView, SeenObject

MARK_SIDE = 1280  # px: the crop around the items goes to the VLM scaled up to this (they're ~20-40 px in the
#                  640 x 400 head image; the VLM shrinks a full frame further and loses them)
CROP_MARGIN = 30  # px around the items in the head image
CROP_BIG_PX = 3000  # objects bigger than this (a laptop) don't decide the crop
# How the objects are shown (12-13, docs/research/eyes_naming_1213.md). The items are ~20-40 px in the head image, so
# a number written on an object hid much of it, and the VLM shrinks the whole crop again: a sock roll read as "a
# spool", a toy mushroom as "a red blob". Now the numbers go beside the objects (TAGS_BESIDE) and a second image shows
# each numbered object on its own, cut from the head image at its own size and scaled up (CLOSEUPS): the VLM sees
# every object with as many pixels as the camera has on it, whatever else is in the view.
TAGS_BESIDE = True
CLOSEUPS = True
TILE_PX = 224  # px: one object's close-up on the sheet
TILE_CONTEXT = 2.0  # the close-up's side: this x the object's longer side in the head image (a little of around it)
TILE_MIN = 40  # px of the head image, at least (a 15 px screw still gets some table around it)
TILE_COLS = 4
ONE_IMAGE = True  # the close-ups go under the view in the same picture (an endpoint may take one image per request)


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
        """`image`: one PIL image or a list of them (in the order the prompt names them)."""
        import tempfile

        from mlx_vlm import apply_chat_template, generate

        imgs = list(image) if isinstance(image, (list, tuple)) else [image]
        with tempfile.TemporaryDirectory() as tmp:
            names = []
            for i, im in enumerate(imgs):
                names.append(f"{tmp}/{i}.png")
                im.save(names[-1])
            p = apply_chat_template(self.proc, self.model.config, prompt, num_images=len(names))
            t0 = time.perf_counter()
            r = generate(self.model, self.proc, p, image=names, max_tokens=max_tokens, temperature=0.0)
        self.last = dict(s=time.perf_counter() - t0, prompt_tokens=r.prompt_tokens, gen_tokens=r.generation_tokens,
                         peak_gb=r.peak_memory)
        return r.text

    def ask_text(self, prompt: str, max_tokens: int = 300) -> str:
        """Words only (choose_text's path, to check it on the Mac as an imageless endpoint would answer)."""
        from mlx_vlm import apply_chat_template, generate

        p = apply_chat_template(self.proc, self.model.config, prompt, num_images=0)
        t0 = time.perf_counter()
        r = generate(self.model, self.proc, p, max_tokens=max_tokens, temperature=0.0)
        self.last = dict(s=time.perf_counter() - t0, prompt_tokens=r.prompt_tokens, gen_tokens=r.generation_tokens,
                         peak_gb=r.peak_memory)
        return r.text


EDGE_URL = _spec("vlm", "edge").server + "/v1"  # Edge-LLM on the Thor (model id "local"): configs/models.yaml


class ChatVlm:
    """OpenAI-style chat endpoint (Edge-LLM on the Thor: http://127.0.0.1:18090/v1, model "local").
    `url` may be the base (.../v1) or the full .../chat/completions. Whether it takes images is
    unknown up front: `check()` says "images" (it saw a test picture), "text" (it answers but an image
    request fails, or the picture is ignored) or "down"; with "text" the eyes use `choose_text`."""

    def __init__(self, url: str = EDGE_URL, model: str = "local", timeout: float = 30.0, extra: Optional[Dict] = None):
        url = url.rstrip("/")
        self.extra = dict(extra or {})  # more request fields, e.g. {"reasoning_effort": "none"} on a server that thinks
        self.url = url if url.endswith("/chat/completions") else url + "/chat/completions"
        self.model, self.timeout = model, timeout
        self.last: Dict = {}
        self.text_only = False  # set by check(): find() then asks in words, not over the numbered image
        self.mode = "unchecked"
        self.why = ""

    def _post(self, content, max_tokens: int, timeout: Optional[float] = None) -> str:
        import urllib.request

        body = {"model": self.model, "max_tokens": max_tokens, "temperature": 0.0,
                "messages": [{"role": "user", "content": content}], **self.extra}
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
            out = json.loads(r.read())
        self.last = dict(s=time.perf_counter() - t0, usage=out.get("usage"))
        return out["choices"][0]["message"]["content"] or ""

    def ask(self, image, prompt: str, max_tokens: int = 300) -> str:
        """`image`: one PIL image or a list of them (in the order the prompt names them)."""
        content = []
        for im in (list(image) if isinstance(image, (list, tuple)) else [image]):
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=90)
            b64 = base64.b64encode(buf.getvalue()).decode()
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        return self._post(content + [{"type": "text", "text": prompt}], max_tokens)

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
    boxes = []  # every object's box in the scaled crop: a tag beside one must not cover another
    for o in shown:
        vv, uu = np.nonzero(o.mask[v0:v1, u0:u1])
        boxes.append((uu.min() * k, vv.min() * k, (uu.max() + 1) * k, (vv.max() + 1) * k))
    tags: List[Tuple[float, float, float, float]] = []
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
        w, h = w + 8, h + 8
        if TAGS_BESIDE:  # beside its box, where it covers no object and no other tag (else on it, as before)
            x0, y0, x1, y1 = boxes[n - 1]
            spots = [(cx - w / 2, y0 - h - 3), (x1 + 3, cy - h / 2), (cx - w / 2, y1 + 3), (x0 - w - 3, cy - h / 2),
                     (x1 + 3, y0 - h - 3), (x0 - w - 3, y0 - h - 3), (x1 + 3, y1 + 3), (x0 - w - 3, y1 + 3)]

            def free(r):
                a0, b0, a1, b1 = r
                if a0 < 0 or b0 < 0 or a1 > img.width or b1 > img.height:
                    return False
                return not any(a0 < c1 and c0 < a1 and b0 < e1 and e0 < b1 for c0, e0, c1, e1 in boxes + tags)

            spot = next((sp for sp in spots if free((sp[0], sp[1], sp[0] + w, sp[1] + h))), None)
            if spot is None:
                spot = next((sp for sp in spots if 0 <= sp[0] <= img.width - w and 0 <= sp[1] <= img.height - h),
                            (cx - w / 2, cy - h / 2))
            tx, ty = spot
        else:
            tx, ty = cx - w / 2, cy - h / 2
        tags.append((tx, ty, tx + w, ty + h))
        d.rectangle([tx, ty, tx + w, ty + h], fill=(0, 0, 0))
        d.text((tx + 4, ty + 2), t, fill=(255, 255, 255), font=font)
    return img, shown


def closeups(ov: ObjectView, objs: Sequence[SeenObject]):
    """One image: each object on its own, numbered as in `marked` (the number above its picture), cut from the
    head image around its box (TILE_CONTEXT x its longer side, at least TILE_MIN px) and scaled to TILE_PX, its
    outline thin in cyan (so a neighbour in the same cut isn't taken for it)."""
    from PIL import Image, ImageDraw, ImageFont
    from scipy import ndimage

    color = ov.scene.frames.color
    H, W = color.shape[:2]
    font = None
    for f in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            font = ImageFont.truetype(f, 20)
            break
        except OSError:
            pass
    font = font or ImageFont.load_default()
    head = 28
    cols = min(TILE_COLS, max(1, len(objs)))
    rows = (len(objs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (TILE_PX + 8) + 8, rows * (TILE_PX + head + 8) + 8), (40, 40, 40))
    d = ImageDraw.Draw(sheet)
    for n, o in enumerate(objs, 1):
        vv, uu = np.nonzero(o.mask)
        side = max(TILE_MIN, TILE_CONTEXT * max(uu.max() - uu.min() + 1, vv.max() - vv.min() + 1))
        cu, cv = (uu.min() + uu.max() + 1) / 2, (vv.min() + vv.max() + 1) / 2
        side = min(side, W, H)
        u0 = int(round(min(max(cu - side / 2, 0), W - side)))
        v0 = int(round(min(max(cv - side / 2, 0), H - side)))
        s = int(round(side))
        k = TILE_PX / s
        tile = Image.fromarray(color[v0:v0 + s, u0:u0 + s]).resize((TILE_PX, TILE_PX), Image.LANCZOS)
        td = ImageDraw.Draw(tile)
        m = o.mask[v0:v0 + s, u0:u0 + s]
        edge = ndimage.binary_dilation(m, iterations=1) & ~m  # just outside the object: its own pixels stay clear
        ev, eu = np.nonzero(edge)
        for x, y in zip(eu, ev):
            td.rectangle([x * k, y * k, x * k + max(1, k / 3), y * k + max(1, k / 3)], fill=(0, 255, 255))
        c, r = (n - 1) % cols, (n - 1) // cols
        x, y = 8 + c * (TILE_PX + 8), 8 + r * (TILE_PX + head + 8)
        d.text((x + 4, y + 2), str(n), fill=(255, 255, 255), font=font)
        sheet.paste(tile, (x, y + head))
    return sheet


def view_images(ov: ObjectView, objs: Sequence[SeenObject]):
    """(what the VLM is shown: the numbered view, plus the close-up sheet when CLOSEUPS; the objects numbered)."""
    from PIL import Image

    img, shown = marked(ov, objs)
    if not (CLOSEUPS and shown):
        return img, shown
    sheet = closeups(ov, shown)
    if not ONE_IMAGE:
        return [img, sheet], shown
    if sheet.width > img.width:  # the sheet at most as wide as the view
        sheet = sheet.resize((img.width, round(sheet.height * img.width / sheet.width)), Image.LANCZOS)
    both = Image.new("RGB", (img.width, img.height + 12 + sheet.height), (40, 40, 40))
    both.paste(img, (0, 0))
    both.paste(sheet, (0, img.height + 12))
    return both, shown


def _view_words(n: int) -> str:
    """How the prompts say what the image(s) show."""
    tag = "beside" if TAGS_BESIDE else "on"
    words = (f"the objects on it are outlined in cyan and numbered 1 to {n} (each number is written {tag} its "
             f"object).")
    if CLOSEUPS:
        where = "The strip under the view" if ONE_IMAGE else "The second image"
        words += (f" {where} shows each numbered object again close up, on its own (its number above its "
                  "picture, its outline in cyan): use it to see what each object is.")
    return words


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


# How `choose` asks (docs/research/vlm_none_1211.md; CHOOSE_MODE "named"): NAMES once per look (what each numbered
# object is, without the phrase: asked together with it, "the can" made a black sock "a metal can"), DECIDE per
# phrase (one word per object; the code picks), and only when nothing matched: HARD (words only: is the named
# thing soft or very thin?) -> LOOSE (a plausible one among the objects it couldn't name) or nothing.
# CHOOSE is the single-call ask (CHOOSE_MODE "one"), kept for comparison.
CHOOSE = """You are the eyes of a robot arm at a table. This is the robot's view of the table; the \
objects on it are outlined in cyan and numbered 1 to {n} (each number is written next to its object; a strip under \
the view may show each numbered object again close up). \
"Left" and "right" are as seen in this image; "in front" means nearer the robot (lower in the image), \
"behind" means further away (higher in the image).

The person said: "{phrase}"

What they named may not be on the table at all. First look at each numbered object and say in a few \
words what it really is. Then say whether what the person named is one of them ("present": true or \
false) and, if it is, which number(s). Rules:
- Only numbers written in the image.
- An object counts only if it is the kind of thing the person named: what a person seeing it would \
call it. From the robot's camera a small or soft thing can look like a plain blob or rod; it still \
counts if nothing in the picture says it is something else.
- An object of another kind that only shares a shape, size or colour with what they named does not \
count. If no object is what they named, "present" is false and "ids" is empty: the robot then says \
it doesn't see it, which is far better than handing over the wrong thing.
- If two or more objects fit equally well, list them all (the robot will ask which).

Reply with JSON only: {{"seen": {{"1": {seen_eg}, "2": {seen_eg}}}, "present": <true|false>, "ids": [<numbers>], \
"why": "<a few words>"}}{seen_how}"""
NAMES = """You are the eyes of a robot arm at a table. This is the robot's view of the table; {view}

For each number, say what the object is, as a person seeing it would name it (a few words, with its \
colour). Name what you actually see. If you can't tell for sure what it is, describe how it looks \
(colour, shape) instead, and under "might_be" give up to three things it could be.

Reply with JSON only: {{"seen": {{"1": {seen_eg}, "2": {seen_eg}}}, "might_be": {{"<number>": ["...", "..."]}}}}{seen_how}"""

DECIDE = """You are the eyes of a robot arm at a table. This is the robot's view of the table; {view} \
"Left" and "right" are as seen in this image; "in front" means nearer the robot (lower in the image), \
"behind" means further away (higher in the image).

Before anyone asked for anything, you looked at each object and said what it is (and, where you \
weren't sure, what it might be):
{names}

The person said: "{phrase}"

What they named may not be on the table at all. For each object, compare what the person named with \
what you said it is:
- "same": it is the kind of thing they named, or another word for it (a synonym, a brand);
- "broader": the person used a more general word that covers what you said it is;
- "narrower": the person named a more particular kind than what you said it is (you can't tell it \
is that particular kind);
- "guess": you weren't sure what it is, and what they named is one of the things you said it might \
be (or another word for one of them);
- "similar": a related kind of thing that people call by its own word (they would correct you if \
you handed them one for the other), or one with the same shape, size or colour;
- "different": another kind of thing.
If they also said where it is (left of, behind, next to something), an object in the wrong place is \
"different".

Reply with JSON only: {{"match": {{"1": "<same|broader|narrower|guess|similar|different>", "2": "..."}}, \
"why": "<a few words>"}}"""
HARD = """A person asked a robot for: "{phrase}". Think of a typical one.
- Is it soft and without a shape of its own (made of cloth or the like), so that it can lie in any shape?
- How wide is it across, in cm, lying on a table seen from above (its second-longest side)?

Reply with JSON only: {{"soft": <true|false>, "across_cm": <number>}}"""
HARD_ACROSS_M = 0.03  # narrower than this is under ~10 px in the head camera (f ~305 px, the table 0.7-1.0 m
#                      away): too few to recognise it by its shape. Soft things have no shape of their own either.

LOOSE = """You are the eyes of a robot arm at a table. This is the robot's view of the table; {view}

Before anyone asked for anything, you looked at each object and said what it is (and the robot \
measured its size):
{names}

The person said: "{phrase}". None of the objects is clearly that, but it is a kind of thing that is \
hard to recognise from this camera: from here it can look like a plain blob, cylinder or rod, and \
the person knows their things better than the camera shows them. Could one of the objects you \
couldn't name for sure plausibly be it (its shape, measured size and colour fit)? An object you named as a \
definite, different kind of thing is not it. If none could, "present" is false and "ids" is empty.

Reply with JSON only: {{"present": <true|false>, "ids": [<numbers>], "why": "<a few words>"}}"""
MATCH_PICK = ("same", "broader")  # picked; "guess" only when no object is one of these; never narrower / similar /
#                                     different (12-11: the mug the VLM said was a paper cup's synonym got "same")
DECIDE_WITH_IMAGE = True  # the decision call sees the numbered image too (relations: left of, behind ...)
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


def said_absent(js: dict) -> bool:
    """The VLM said what the person named isn't among the objects ("present": false / "no"): no pick,
    whatever ids it also wrote. No "present" key (an older or cut-off answer): the ids decide."""
    p = js.get("present")
    if isinstance(p, bool):
        return not p
    if isinstance(p, (int, float)):
        return p == 0
    if isinstance(p, str):
        return p.strip().lower() in ("false", "no", "none", "0", "absent", "not present")
    return False


def _ids(js: dict, n: int) -> List[int]:
    if said_absent(js):
        return []
    ids = js.get("ids", [])
    if not isinstance(ids, list):
        ids = [ids]
    return [int(i) for i in ids if str(i).strip().isdigit() and 1 <= int(i) <= n]


def choose(ov: ObjectView, vlm: Vlm, phrase: str, objs: Optional[Sequence[SeenObject]] = None) -> List[Hit]:
    """Which object(s) the phrase means, by the VLM over the numbered image ([] when the named thing isn't
    there: find() then returns nothing and the robot says so, rather than pick a lookalike). Calls: NAMES
    (first phrase of a look), DECIDE; when nothing matched, HARD (words, once per phrase) and, for a soft or
    very thin thing, LOOSE. Hit scores: 0.8 a match, 0.6 a "might be" guess, 0.5 the loose look."""
    objs = list(objs) if objs is not None else candidates(ov)
    if not objs:
        return []
    if getattr(vlm, "text_only", False):
        return choose_text(ov, vlm, phrase, objs)
    img, objs = view_images(ov, objs)
    view = _view_words(len(objs))
    phys = _physics_on()
    if CHOOSE_MODE == "named":
        names = seen_names(ov, vlm, objs, img)
        names_txt = "\n".join(f"{i}. {names.get(i) or '(not said)'}" for i in range(1, len(objs) + 1))
        prompt = DECIDE.format(view=view, phrase=phrase, names=names_txt)
        if DECIDE_WITH_IMAGE or not hasattr(vlm, "ask_text"):
            raw = vlm.ask(img, prompt, max_tokens=60 + 8 * len(objs))
        else:
            raw = vlm.ask_text(prompt, max_tokens=60 + 8 * len(objs))
        js = _json(raw) or {}
        if "match" in js:  # one word per object: the code, not the VLM, turns them into a pick
            ids, how = _matched(js["match"], len(objs))
            why = str(js.get("why", raw[:80]))
            if ids:
                return [Hit(objs[i - 1].oid, 0.8 if how != "guess" else 0.6, f"VLM ({how}): {why}") for i in ids]
            if recognisable(vlm, phrase):  # a thing it would have named on sight: it isn't there
                return []
            # a thing that hides in plain sight from this camera: the objects it couldn't name, loosely
            sized = "\n".join(f"{i}. {names.get(i) or '(not said)'}, measured {_size_words(o)}"
                              for i, o in enumerate(objs, 1))
            raw = vlm.ask(img, LOOSE.format(view=view, phrase=phrase, names=sized), max_tokens=90)
            js = _json(raw) or {}
            ids = _ids(js, len(objs))
            why = str(js.get("why", raw[:80]))
            return [Hit(objs[i - 1].oid, 0.5, f"VLM (hard to recognise, plausible): {why}") for i in dict.fromkeys(ids)]
    else:
        prompt = CHOOSE.format(n=len(objs), phrase=phrase, seen_eg=SEEN_PHYS if phys else SEEN_PLAIN,
                               seen_how=SEEN_PHYS_HOW if phys else "")
        raw = vlm.ask(img, prompt, max_tokens=110 + (40 if phys else 20) * len(objs))
        js = _json(raw) or {}
        _keep_seen(js, objs)
    ids = _ids(js, len(objs))
    why = str(js.get("why", raw[:80]))
    return [Hit(objs[i - 1].oid, 0.8, f"VLM: {why}") for i in dict.fromkeys(ids)]


CHOOSE_MODE = "named"  # "named": what each object is, asked once per look without the phrase, then the phrase
#                        decided against those words; "one": a single call with the phrase (CHOOSE: it primed the
#                        names, "the can" made a black sock "a metal can"; docs/research/vlm_none_1211.md)


_RECOGNISABLE: Dict[str, bool] = {}  # phrase -> recognisable (facts about the words, not the look)


def recognisable(vlm, phrase: str) -> bool:
    """Would the VLM have named this thing on sight from the head camera? Facts about the words, not the
    look (words only, once per phrase): a typical one is soft (no shape of its own) or narrower than
    HARD_ACROSS_M -> False: worth a loose look among the objects it couldn't name; otherwise True: no
    object was named as it, so it isn't there. (Asked straight, "would you recognise it", the VLM said no
    to nearly everything, the can included.) No usable answer: True (say "not there" rather than guess)."""
    key = phrase.strip().lower()
    if key in _RECOGNISABLE:
        return _RECOGNISABLE[key]
    prompt = HARD.format(phrase=phrase)
    try:
        raw = vlm.ask_text(prompt, max_tokens=60) if hasattr(vlm, "ask_text") else vlm.ask(_blank(), prompt, max_tokens=60)
    except Exception:  # noqa: BLE001 -- no answer: the safe side
        return True
    js = _json(raw) or {}
    soft = js.get("soft") is True or str(js.get("soft", "")).strip().lower() in ("true", "yes")
    try:
        thin = float(js.get("across_cm")) / 100 < HARD_ACROSS_M
    except (TypeError, ValueError):
        thin = False
    out = not (soft or thin)
    _RECOGNISABLE[key] = out
    return out


def _size_words(o: SeenObject) -> str:
    e = sorted((float(x) * 100 for x in o.extents[:2]), reverse=True)
    return f"{e[0]:.0f} x {e[1]:.0f} cm, {float(o.extents[2]) * 100:.0f} cm tall"


def _blank():
    from PIL import Image

    return Image.new("RGB", (64, 64), (128, 128, 128))


def _matched(match, n: int) -> Tuple[List[int], str]:
    """(numbers picked, how) from DECIDE's per-object words: "same" / "broader" ones; only when there is
    none, the "guess" ones (a thing the VLM couldn't name that may be it); never "similar" or "narrower" (the person
    named a more particular kind than was seen: a cup is no proof of a mug) or "different"."""
    if isinstance(match, list):
        match = {str(e.get("id", k)) if isinstance(e, dict) else str(k): (e.get("match") if isinstance(e, dict) else e)
                 for k, e in enumerate(match, 1)}
    word: Dict[int, str] = {}
    for k, v in (match.items() if isinstance(match, dict) else []):
        try:
            i = int(str(k).strip())
        except ValueError:
            continue
        if 1 <= i <= n:
            word[i] = str(v).strip().lower()
    for how in (MATCH_PICK, ("guess",)):
        ids = [i for i in sorted(word) if word[i] in how]
        if ids:
            return ids, "/".join(dict.fromkeys(word[i] for i in ids))
    return [], "none"


def seen_names(ov: ObjectView, vlm: Vlm, objs: Sequence[SeenObject], img=None) -> Dict[int, str]:
    """{number: what the VLM says it is} for the numbered objects, asked without any phrase (nothing to
    prime it), once per look and set of objects (kept on `ov`; every later phrase reuses it). The
    physics words go on each object's `about`, as choose's "seen" did."""
    key = tuple(o.oid for o in objs)
    kept = getattr(ov, "_vlm_seen", None)
    if kept is None:
        kept = {}
        try:
            ov._vlm_seen = kept
        except AttributeError:
            pass
    if key in kept:
        return kept[key]
    if img is None:
        img, _ = view_images(ov, objs)
    phys = _physics_on()
    raw = vlm.ask(img, NAMES.format(view=_view_words(len(objs)), seen_eg=SEEN_PHYS if phys else SEEN_PLAIN,
                                    seen_how=SEEN_PHYS_HOW if phys else ""),
                  max_tokens=60 + (55 if phys else 35) * len(objs))
    js = _json(raw) or {}
    _keep_seen(js, objs)
    seen = js.get("seen")
    if isinstance(seen, list):
        seen = {str(e.get("id", n)) if isinstance(e, dict) else str(n): e for n, e in enumerate(seen, 1)}
    out: Dict[int, str] = {}
    for k, v in (seen.items() if isinstance(seen, dict) else []):
        try:
            i = int(str(k).strip())
        except ValueError:
            continue
        name = _seen_entry(v).get("name")
        if 1 <= i <= len(objs) and name:
            out[i] = str(name)
    might = js.get("might_be")
    for k, v in (might.items() if isinstance(might, dict) else []):
        try:
            i = int(str(k).strip())
        except ValueError:
            continue
        v = [str(x) for x in (v if isinstance(v, list) else [v]) if str(x).strip()][:3]
        if 1 <= i <= len(objs) and v:
            out[i] = f"{out.get(i) or 'not sure'} (might be: {', '.join(v)})"
    kept[key] = out
    return out


CHOOSE_TEXT = """You help a robot arm at a table pick the object a person means. The robot cannot show \
you a picture; these are the objects its eyes measured (x = metres ahead of the robot, y = metres to \
its left, so a bigger y is further left and a smaller x is nearer the robot; size in cm; colour is the \
measured average, names come from a detector and may be missing or rough):
{objects}

The person said: "{phrase}"

What they named may not be among these at all. Is it ("present": true or false), and if so which \
number(s)? Rules:
- Only numbers from the list.
- An object counts only if what was measured fits the kind of thing the person named. If no object \
fits, "present" is false and "ids" is empty: the robot then says it doesn't see it, which is far \
better than handing over the wrong thing.
- If two or more objects fit equally well, list them all (the robot will ask which).

Reply with JSON only: {{"present": <true|false>, "ids": [<numbers>], "why": "<a few words>"}}"""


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
                       max_tokens=70 + 10 * len(objs))
    js = _json(raw) or {}
    ids = _ids(js, len(objs))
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
