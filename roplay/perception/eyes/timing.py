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
