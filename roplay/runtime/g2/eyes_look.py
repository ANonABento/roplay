"""A fresh eyes look for a live session: the person's words -> a new scene.yaml with the item they meant.

The voice session's table job (roplay.voice.table_live) calls `look(phrase)` before each real pick.
It runs the eyes as they are run by hand on robot day -- `scripts/eyes_scene.py --local "<phrase>"`
in the eyes venv, a subprocess on the Thor -- and reads back what the eyes wrote:

    $ROPLAY_DATA/eyes/<stamp>/scene.yaml        the table as seen now (robot frame)
    $ROPLAY_DATA/eyes/<stamp>/<x>_look/look.json  hits (oid, score, why) and the chosen item
    exit 0: one item chosen; exit 2: nothing matches, or a tie -- the robot asks, never guesses

A subprocess per look, not a resident worker: the look is ~30 s of the ~37 s (SAM 3 loads in ~5-7 s;
on the Mac 4.9 s of a 42 s look), a fresh process can't leak GPU memory next to Gemma on Edge-LLM,
and a look that hangs is killed (`cancel()`, the timeout) without taking the voice with it.

    from roplay.runtime.g2.eyes_look import EyesProcess
    eyes = EyesProcess()                 # $ROPLAY_EYES_PY, $ROPLAY_EYES_SCRIPT, $ROPLAY_EYES_TIMEOUT_S
    r = eyes.look("the white cube")      # LookResult: kind chosen / ambiguous / none / error
    if r.kind == "chosen": ... r.scene, r.chosen

`TwinEyes` is the same contract from a render of a twin table (roplay.perception.eyes.twin's
TwinSegmenter: no SAM 3, no robot): the twin session's eyes mode and the tests.

While a look runs, $ROPLAY_DATA/eyes/looking.json says what is being looked for (the console's
Eyes view shows it); it is removed when the look ends.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shlex
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

log = logging.getLogger("roplay.voice")

REPO = Path(__file__).resolve().parents[3]
EYES_PY = os.environ.get("ROPLAY_EYES_PY", "/data/roplay/eyes-venv/bin/python")
EYES_SCRIPT = os.environ.get("ROPLAY_EYES_SCRIPT", str(REPO / "scripts" / "eyes_scene.py"))
EYES_TIMEOUT_S = float(os.environ.get("ROPLAY_EYES_TIMEOUT_S", "150"))
SAM3_THOR = "/data/roplay/models/sam3-hf"  # SAM 3 converted for torch on the Thor (robot day G2)
SIDE_M = 0.10  # candidates further apart than this sideways are told apart by side, else by distance


def data_dir() -> Path:
    return Path(os.environ.get("ROPLAY_DATA", "/data/roplay"))


@dataclass
class LookResult:
    """What one look found. kind: chosen (one item: `chosen`), ambiguous (several could be it:
    `hits`), none (nothing matches), error (the eyes failed: `why`)."""
    kind: str
    phrase: str
    scene: Optional[str] = None
    chosen: Optional[str] = None
    hits: List[Dict[str, Any]] = field(default_factory=list)
    why: str = ""
    secs: float = 0.0
    tail: str = ""  # the end of the eyes' output, for the log

    @property
    def ok(self) -> bool:
        return self.kind == "chosen" and bool(self.scene) and bool(self.chosen)

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "phrase": self.phrase, "scene": self.scene, "chosen": self.chosen,
                "hits": self.hits, "why": self.why, "secs": round(self.secs, 1)}


# -- reading what the eyes wrote -------------------------------------------------------------------
def read_look(scene_path: str) -> Dict[str, Any]:
    """{chosen, hits, phrase} from the look.json beside a scene.yaml (one folder down)."""
    d = Path(scene_path).parent
    for p in sorted(d.glob("*/look.json"), reverse=True) + [d / "look.json"]:
        if p.parent.name == "raw":  # the capture record, not the look
            continue
        try:
            x = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(x, dict) and ("hits" in x or "chosen" in x):
            return {"chosen": x.get("chosen"), "hits": list(x.get("hits") or []), "phrase": x.get("phrase")}
    return {"chosen": None, "hits": [], "phrase": None}


def where_words(scene_path: str, oids: Sequence[str]) -> List[str]:
    """How to tell candidates apart out loud, in the robot's frame (x ahead, y to its left): by side
    when they are apart sideways, else by distance. One phrase per oid ("on my left")."""
    try:
        import yaml

        items = {it["name"]: it for it in (yaml.safe_load(Path(scene_path).read_text()) or {}).get("items", [])}
    except Exception:  # noqa: BLE001 -- no words is fine: the person can still answer
        items = {}
    pts = [(o, items[o]["x"], items[o]["y"]) for o in oids if o in items]
    if len(pts) != len(oids) or len(pts) < 2:
        return ["" for _ in oids]
    ys = [p[2] for p in pts]
    xs = [p[1] for p in pts]
    out = []
    if max(ys) - min(ys) > SIDE_M:
        ordered = sorted(pts, key=lambda p: -p[2])  # leftmost first
        for o, x, y in pts:
            k = ordered.index((o, x, y))
            out.append("the one on my left" if k == 0 else "the one on my right" if k == len(pts) - 1
                       else "the one in the middle")
    else:
        ordered = sorted(pts, key=lambda p: p[1])
        for o, x, y in pts:
            k = ordered.index((o, x, y))
            out.append("the nearest one" if k == 0 else "the one furthest away" if k == len(pts) - 1
                       else f"the one {abs(x - xs[0]) * 100:.0f} cm further back")
    return out


def finish(phrase: str, scene: Optional[str], rc: Optional[int], t0: float, tail: str = "") -> LookResult:
    """A LookResult from what a look wrote (scene.yaml + look.json) and its exit code."""
    secs = time.time() - t0
    if not scene or not os.path.isfile(scene):
        return LookResult("error", phrase, why=f"the eyes wrote no scene (exit {rc})", secs=secs, tail=tail)
    lk = read_look(scene)
    hits = [h for h in lk["hits"] if isinstance(h, dict)]
    if rc == 0 and lk["chosen"]:
        return LookResult("chosen", phrase, scene=scene, chosen=lk["chosen"], hits=hits, secs=secs, tail=tail,
                          why=f"{lk['chosen']} is {phrase!r}")
    if rc in (0, 2):
        cands = [h.get("oid") for h in hits if h.get("oid")]
        if len(cands) >= 2:
            return LookResult("ambiguous", phrase, scene=scene, hits=hits, secs=secs, tail=tail,
                              why=f"{len(cands)} could be {phrase!r}: {', '.join(cands)}")
        return LookResult("none", phrase, scene=scene, hits=hits, secs=secs, tail=tail,
                          why=f"nothing on the table matches {phrase!r}")
    return LookResult("error", phrase, scene=scene, hits=hits, secs=secs, tail=tail, why=f"the eyes failed (exit {rc})")


class _Looking:
    """$ROPLAY_DATA/eyes/looking.json while a look runs (the console's Eyes view reads it)."""

    def __init__(self, phrase: str):
        self.p = data_dir() / "eyes" / "looking.json"
        self.phrase = phrase

    def __enter__(self):
        try:
            self.p.parent.mkdir(parents=True, exist_ok=True)
            self.p.write_text(json.dumps({"phrase": self.phrase, "since": time.time(), "pid": os.getpid()}))
        except OSError:
            pass
        return self

    def __exit__(self, *exc):
        try:
            self.p.unlink()
        except OSError:
            pass


class EyesProcess:
    """`look(phrase)` -> LookResult, by running scripts/eyes_scene.py --local in the eyes venv."""

    def __init__(self, python: str = EYES_PY, script: str = EYES_SCRIPT, timeout_s: float = EYES_TIMEOUT_S,
                 extra: Sequence[str] = (), out: Optional[str] = None, env: Optional[Dict[str, str]] = None):
        self.cmd = [python, script, "--local"] + list(extra) + (["--out", out] if out else [])
        self.timeout_s, self.env = timeout_s, env
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._cancelled = False

    def check(self) -> Optional[str]:
        """Why a look can't even start (None: it can): the eyes' python and script are there. Checked
        when the session starts (the console's Starting list), so a missing venv is named up front,
        not at the first pick."""
        import shutil

        exe = self.cmd[0]
        if not (os.path.isfile(exe) and os.access(exe, os.X_OK)) and shutil.which(exe) is None:
            return f"the eyes' python {exe} isn't there (ROPLAY_EYES_PY)"
        script = self.cmd[1] if len(self.cmd) > 1 else ""
        if script.endswith(".py") and not os.path.isfile(script):
            return f"the eyes' script {script} isn't there"
        return None

    def cancel(self) -> None:
        """Kill a look in flight (the session ends): look() returns kind error, 'cancelled'."""
        with self._lock:
            self._cancelled = True
            p = self._proc
        if p is not None and p.poll() is None:
            p.kill()

    def look(self, phrase: str) -> LookResult:
        t0 = time.time()
        cmd = self.cmd + [phrase]
        env = dict(os.environ if self.env is None else self.env)
        env.setdefault("PYTHONUNBUFFERED", "1")
        if "ROPLAY_SAM3" not in env and os.path.isdir(SAM3_THOR):  # the weights robot day used (G2)
            env["ROPLAY_SAM3"] = SAM3_THOR
        for k in ("VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH"):  # the eyes venv, not the voice's
            env.pop(k, None)
        log.info("[voice] eyes    looking for %r: %s", phrase, " ".join(shlex.quote(c) for c in cmd))
        with _Looking(phrase):
            with self._lock:
                if self._cancelled:
                    return LookResult("error", phrase, why="cancelled (the session is ending)")
                try:
                    self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                                  cwd=str(REPO), env=env)
                except OSError as e:
                    return LookResult("error", phrase, why=f"can't start the eyes ({e})", secs=time.time() - t0)
            p = self._proc
            try:
                out, _ = p.communicate(timeout=self.timeout_s)
            except subprocess.TimeoutExpired:
                p.kill()
                out, _ = p.communicate()
                return LookResult("error", phrase, why=f"the eyes took over {self.timeout_s:.0f} s", secs=time.time() - t0,
                                  tail=(out or "")[-1500:])
            finally:
                with self._lock:
                    self._proc = None
        rc = p.returncode
        tail = (out or "")[-1500:]
        if self._cancelled:
            return LookResult("error", phrase, why="cancelled (the session is ending)", secs=time.time() - t0, tail=tail)
        m = re.findall(r"^scene: (\S+)", out or "", re.M)
        r = finish(phrase, m[-1] if m else None, rc, t0, tail)
        log.info("[voice] eyes    %s in %.1f s: %s", r.kind, r.secs, r.why)
        if r.kind == "error":
            log.warning("[voice] eyes    output: %s", tail[-600:])
        return r


class TwinEyes:
    """The eyes on a twin table (no SAM 3, no robot): `look(phrase)` renders the head camera of the
    table `world()` returns now (a TabletopMeas), runs the eyes' own geometry + find on it with
    TwinSegmenter, and writes the look as eyes_scene.py does (<out>/<stamp>/scene.yaml, look.json,
    raw/look.json with the capture time). `names` (set by each look) maps the look's obj ids to the
    twin's own items (nearest centre within 5 cm)."""

    def __init__(self, world: Callable[[], Any], out: Optional[str] = None, delay_s: float = 0.0):
        self.world, self.out, self.delay_s = world, out, delay_s
        self.names: Dict[str, str] = {}
        self._cancelled = threading.Event()

    def cancel(self) -> None:
        self._cancelled.set()

    def look(self, phrase: str) -> LookResult:
        import yaml

        from roplay.perception.eyes.objects import RELATIONS, find, look_objects, to_tabletop
        from roplay.perception.eyes.record import add_result, save_look
        from roplay.perception.eyes.scene import build_scene
        from roplay.perception.eyes.twin import TwinSegmenter, look_pose, twin_look

        t0 = time.time()
        with _Looking(phrase):
            if self._cancelled.wait(self.delay_s):
                return LookResult("error", phrase, why="cancelled (the session is ending)")
            meas = self.world()
            try:
                r, frames = twin_look(meas, look_pose())
                view = build_scene(frames)
                seg = TwinSegmenter(r, meas)
                ov = look_objects(view, seg)
                hits = find(ov, seg, phrase)
            except Exception as e:  # noqa: BLE001 -- the eyes failing is a result, not a crash
                log.exception("[voice] eyes    twin look failed")
                return LookResult("error", phrase, why=f"{type(e).__name__}: {e}", secs=time.time() - t0)
            chosen = hits[0].oid if len(hits) == 1 and hits[0].oid else None
            named = {chosen: phrase} if chosen and not RELATIONS.search(phrase.lower()) else {}
            tm = to_tabletop(ov, named=named)
            root = Path(self.out) if self.out else data_dir() / "eyes"
            stamp = time.strftime("%Y%m%d_%H%M%S")
            while (root / stamp).exists():  # one look per second (the console's <stamp> is to the second)
                time.sleep(0.2)
                stamp = time.strftime("%Y%m%d_%H%M%S")
            d = root / stamp
            (d / "raw").mkdir(parents=True)
            (d / "raw" / "look.json").write_text(json.dumps({"label": "look", "note": "twin eyes", "t": t0,
                                                             "joints": frames.joints}, default=float))
            saved = save_look(ov, d, tag="look", phrase=phrase, hits=hits, chosen=chosen)
            (d / "scene.yaml").write_text(f"# eyes_scene.py {stamp}: {phrase!r} -> {chosen}. Robot frame, metres. (twin)\n"
                                          + yaml.safe_dump(tm.model_dump(), sort_keys=False))
            add_result(saved, scene=str(d / "scene.yaml"), chosen=chosen, secs=round(time.time() - t0, 1),
                       segmenter="TwinSegmenter", vlm="none (twin)")
            _mark(ov, chosen, d / "marked.png")
            self.names = {}
            for o in ov.objects:
                if o.label == "bin":
                    continue
                dd = sorted((math.hypot(o.pose[0] - t.x, o.pose[1] - t.y), t.name) for t in meas.items)
                if dd and dd[0][0] < 0.05:
                    self.names[o.oid] = dd[0][1]
        return finish(phrase, str(d / "scene.yaml"), 0 if chosen else 2, t0)


def _mark(ov, chosen, path: Path) -> None:
    """marked.png as eyes_scene.py draws it (every object tinted and numbered, the chosen one red)."""
    try:
        import numpy as np
        from PIL import Image, ImageDraw

        img = np.array(ov.scene.frames.color).copy()
        for o in ov.objects:
            c = np.array((255, 40, 40) if o.oid == chosen else ((90, 90, 255) if o.label == "bin" else (0, 220, 220)))
            img[o.mask] = (img[o.mask] * 0.5 + c * 0.5).astype(np.uint8)
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        for o in ov.objects:
            v, u = np.nonzero(o.mask)
            if len(u):
                dr.text((u.mean() - 10, v.mean() - 6), o.oid.replace("obj_", ""), fill=(255, 255, 255))
        im.save(path)
    except Exception:  # noqa: BLE001 -- a picture for the console only
        log.debug("marked.png not drawn", exc_info=True)


def make_eyes(kind: str, world: Optional[Callable[[], Any]] = None):
    """`--eyes` -> a looker: local (eyes_scene.py --local, the Thor), twin (TwinEyes on `world`), or a
    command line run with the phrase appended that prints `scene: <path>` (a stand-in)."""
    if kind == "local":
        return EyesProcess()
    if kind == "twin":
        if world is None:
            raise ValueError("twin eyes need the twin's table")
        return TwinEyes(world)
    if kind.startswith("cmd:"):
        args = shlex.split(kind[4:])
        p = EyesProcess(python=args[0], script=args[1] if len(args) > 1 else "")
        p.cmd = args  # no --local: the stand-in decides
        return p
    raise ValueError(f"eyes: local, twin or cmd:<command>, not {kind!r}")


if __name__ == "__main__":  # a quick look from the shell, as the session would take it
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    res = EyesProcess().look(" ".join(sys.argv[1:]) or "the things on the table")
    print(json.dumps(res.to_dict(), indent=1))
