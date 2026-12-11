"""Where a look's time goes: per-stage wall times, plus every segmenter / VLM call, for one look.

    st = Stages()
    with st("capture"):
        ...
    seg = TimedSegmenter(seg, st)          # each encode / box batch / text prompt timed, the answers untouched
    vlm = TimedVlm(vlm, st)                # each VLM call timed (set-of-marks, physics, text-only)
    st.update(view.timings, "scene_")      # the stages build_scene / look_objects time themselves
    print(st.summary())                    # one line: "timing: capture 0.0 | ... | total 4.8 s"
    add_result(d, stages=st.stages(), calls=st.calls())

Stages are the coarse steps of a look, in the order they ran (a stage run twice adds up); calls are the
model calls inside them (n, s), keyed "seg_encode", "seg_boxes" (n = prompts), "seg_text:<phrase>",
"vlm_ask", "vlm_ask_text". Observation only: nothing here changes what a look sees or writes.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional


class Stages:
    def __init__(self) -> None:
        self._t: Dict[str, float] = {}
        self._calls: Dict[str, Dict[str, float]] = {}
        self.t0 = time.perf_counter()

    @contextmanager
    def __call__(self, name: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, time.perf_counter() - t0)

    def add(self, name: str, secs: float) -> None:
        self._t[name] = self._t.get(name, 0.0) + float(secs)

    def update(self, timings: Optional[Dict[str, float]], prefix: str = "") -> None:
        """Stages timed elsewhere (SceneView.timings, ObjectView.timings, to_tabletop's)."""
        for k, v in (timings or {}).items():
            self.add(prefix + k, v)

    def call(self, name: str, secs: float, n: int = 1) -> None:
        c = self._calls.setdefault(name, {"n": 0, "s": 0.0})
        c["n"] += int(n)
        c["s"] += float(secs)

    def stages(self) -> Dict[str, float]:
        return {k: round(v, 4) for k, v in self._t.items()}

    def calls(self) -> Dict[str, Dict[str, float]]:
        return {k: {"n": int(c["n"]), "s": round(c["s"], 4)} for k, c in self._calls.items()}

    def total(self) -> float:
        return time.perf_counter() - self.t0

    def summary(self, min_s: float = 0.05) -> str:
        """One line, every stage of at least `min_s` (the rest summed as "other"), and the model calls."""
        big = [(k, v) for k, v in self._t.items() if v >= min_s]
        rest = sum(v for k, v in self._t.items() if v < min_s)
        parts = [f"{k} {v:.2f}" for k, v in big] + ([f"other {rest:.2f}"] if rest > 0 else [])
        calls = ", ".join(f"{k} {c['n']}x {c['s']:.2f}" for k, c in self._calls.items() if c["s"] >= min_s)
        return f"timing: {' | '.join(parts)} | total {self.total():.1f} s" + (f"  (calls: {calls})" if calls else "")


class TimedSegmenter:
    """A segmenter (segment.Segmenter) whose calls are timed into `stages`; everything else passes through."""

    def __init__(self, seg: Any, stages: Stages) -> None:
        self._seg, self._st = seg, stages

    def __getattr__(self, k: str) -> Any:
        return getattr(self._seg, k)

    def encode(self, rgb):
        t0 = time.perf_counter()
        try:
            return self._seg.encode(rgb)
        finally:
            self._st.call("seg_encode", time.perf_counter() - t0)

    def boxes(self, enc, boxes, points=None):
        t0 = time.perf_counter()
        try:
            return self._seg.boxes(enc, boxes, points)
        finally:
            self._st.call("seg_boxes", time.perf_counter() - t0, n=len(boxes))

    def text(self, enc, phrase, threshold=0.3):
        t0 = time.perf_counter()
        try:
            return self._seg.text(enc, phrase, threshold=threshold)
        finally:
            self._st.call(f"seg_text:{phrase}", time.perf_counter() - t0)


class TimedVlm:
    """A VLM (vlm.Vlm / ChatVlm) whose ask / ask_text calls are timed into `stages`."""

    def __init__(self, vlm: Any, stages: Stages) -> None:
        self._vlm, self._st = vlm, stages

    def __getattr__(self, k: str) -> Any:
        return getattr(self._vlm, k)

    def ask(self, *a, **kw):
        t0 = time.perf_counter()
        try:
            return self._vlm.ask(*a, **kw)
        finally:
            self._st.call("vlm_ask", time.perf_counter() - t0)

    def ask_text(self, *a, **kw):
        t0 = time.perf_counter()
        try:
            return self._vlm.ask_text(*a, **kw)
        finally:
            self._st.call("vlm_ask_text", time.perf_counter() - t0)


# -- a look's stages in the operator's words (the console's look timing, the voice loop's "stages" line) -----
LOOK_GROUPS = ("capture", "scene", "segment", "find", "fit", "write")
_GROUP_OF = {"capture": "capture", "frames": "scene", "side_looks": "scene", "seg_load": "segment",
             "objects_encode": "segment", "objects_masks": "segment", "vlm_check": "find", "find": "find",
             "vlm_physics": "find", "fail_safe": "fit"}


def group_of(stage: str) -> str:
    """Which operator-facing stage a Stages key belongs to: capture (the head frames), scene (depth, cloud,
    surfaces), segment (the segmenter: load, image encode, masks), find (the phrase: SAM text + VLM), fit
    (shapes, bin, tidy, the scene for the twin), write (the files); anything else is "other"."""
    if stage in _GROUP_OF:
        return _GROUP_OF[stage]
    if stage.startswith("scene_"):
        return "scene"
    if stage.startswith(("objects_", "tabletop_")):
        return "fit"
    if stage.startswith("write_"):
        return "write"
    return "other"


def look_times(stages: Optional[Dict[str, Any]], total: Optional[float] = None) -> Dict[str, Optional[float]]:
    """{capture, scene, segment, find, fit, write, other, total} in seconds (None: not logged) from a look's
    per-stage times (result.json `stages`, or the older look.json `timings`, which have only scene_* and
    objects_*). With `total` (the look's wall time), whatever the stages don't cover is "other"."""
    out: Dict[str, Optional[float]] = {k: None for k in (*LOOK_GROUPS, "other")}
    for k, v in (stages or {}).items():
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        g = group_of(str(k))
        out[g] = (out[g] or 0.0) + v
    known = sum(v for v in out.values() if v is not None)
    if total is not None and float(total) - known > 0.05:
        out["other"] = (out["other"] or 0.0) + float(total) - known
    res = {k: (round(v, 2) if v is not None else None) for k, v in out.items()}
    res["total"] = round(float(total), 2) if total is not None else (round(known, 2) if known else None)
    return res


def read_look_times(look_dir: str) -> Optional[Dict[str, Optional[float]]]:
    """look_times() of the look in `look_dir` ($ROPLAY_DATA/eyes/<stamp>: its <stamp>_look/ folder, or the folder
    itself): result.json's `stages` (and `stages_total` or `secs` as the total) when the look wrote them, else
    look.json's `timings`. None: nothing timed there. Reads two small files; changes nothing."""
    import glob
    import json
    import os

    subs = [p for p in sorted(glob.glob(os.path.join(look_dir, "*", ""))) if os.path.basename(p.rstrip("/")) != "raw"]
    for d in [*reversed(subs), look_dir]:
        res, lk = {}, {}
        for name, into in (("result.json", res), ("look.json", lk)):
            try:
                with open(os.path.join(d, name)) as f:
                    x = json.load(f)
                if isinstance(x, dict):
                    into.update(x)
            except (OSError, ValueError):
                pass
        if not res and not lk:
            continue
        total = res.get("stages_total") if isinstance(res.get("stages_total"), (int, float)) else res.get("secs")
        stages = res.get("stages") if isinstance(res.get("stages"), dict) else lk.get("timings")
        if not isinstance(stages, dict) and not isinstance(total, (int, float)):
            continue
        return look_times(stages if isinstance(stages, dict) else None,
                          float(total) if isinstance(total, (int, float)) else None)
    return None


def times_line(t: Dict[str, Any]) -> str:
    """look_times() (or any name -> seconds) as log fields: "capture=3.10 scene=2.04 ... total=46.50"; stages
    that weren't logged are left out."""
    return " ".join(f"{k}={float(v):.2f}" for k, v in t.items() if isinstance(v, (int, float)))
