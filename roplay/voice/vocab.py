"""Boosted word lists for speech recognition, stacked per session (configs/vocab/README.md).

    v = Vocab.for_session(load_role("fast_food_counter"), persona="rookie", task=["drinks"])
    v.words()                       # merged: core, role, persona, task
    v.on_change(stt.set_boost)      # re-boost the streaming STT when a layer changes
    v.set_layer("task", ["desserts"])
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

import yaml

VOCAB_DIR = Path(__file__).resolve().parents[2] / "configs" / "vocab"
LAYERS = ("core", "role", "persona", "task")
log = logging.getLogger("roplay.voice")


def load_list(name: str, folder: Path = VOCAB_DIR, _seen: Optional[set] = None) -> List[str]:
    """One list's words, with its ``include:`` lists first."""
    seen = set() if _seen is None else _seen
    if name in seen:
        return []
    seen.add(name)
    data = yaml.safe_load((Path(folder) / f"{name}.yaml").read_text()) or {}
    out: List[str] = []
    for inc in data.get("include") or ():
        out += load_list(inc, folder, seen)
    return out + [str(w) for w in data.get("words") or ()]


def merge(*groups: Iterable[str]) -> List[str]:
    """In order, dropping repeats (case-insensitive) and blanks."""
    seen, out = set(), []
    for g in groups:
        for w in g:
            k = w.strip().lower()
            if k and k not in seen:
                seen.add(k)
                out.append(w.strip())
    return out


class Vocab:
    def __init__(self, folder: Path = VOCAB_DIR):
        self.folder = Path(folder)
        self.names: Dict[str, List[str]] = {k: [] for k in LAYERS}  # layer -> list names
        self.inline: Dict[str, List[str]] = {k: [] for k in LAYERS}  # layer -> loose words
        self._cbs: List[Callable[[List[str]], None]] = []
        self._lock = threading.Lock()

    @classmethod
    def for_session(cls, role=None, persona: Optional[str] = None, task: Iterable[str] = (),
                    folder: Path = VOCAB_DIR) -> "Vocab":
        v = cls(folder)
        v.names["core"] = ["core"] if (v.folder / "core.yaml").exists() else []
        if role is not None:
            v.names["role"] = list(getattr(role, "vocab", []) or [])
            v.inline["role"] = list(getattr(role, "hotwords", []) or [])
        if persona and (v.folder / f"persona_{persona}.yaml").exists():
            v.names["persona"] = [f"persona_{persona}"]
        v.names["task"] = [t for t in task if t]
        return v

    def words(self) -> List[str]:
        with self._lock:
            return merge(*([w for n in self.names[k] for w in load_list(n, self.folder)] + self.inline[k]
                           for k in LAYERS))

    def describe(self) -> Dict[str, List[str]]:
        return {k: self.names[k] + self.inline[k] for k in LAYERS}

    def on_change(self, cb: Callable[[List[str]], None]) -> None:
        self._cbs.append(cb)

    def set_layer(self, layer: str, names: Iterable[str] = (), words: Iterable[str] = ()) -> List[str]:
        """Swap one layer (e.g. the task's lists); unknown list names raise before anything changes."""
        if layer not in LAYERS:
            raise ValueError(f"unknown vocab layer {layer!r} (one of {LAYERS})")
        names = [n for n in names if n]
        for n in names:
            load_list(n, self.folder)  # FileNotFoundError for a typo, nothing changed yet
        with self._lock:
            self.names[layer], self.inline[layer] = names, list(words)
        w = self.words()
        log.info("[voice] vocab   %s -> %s (%d words)", layer, names + list(words), len(w))
        for cb in self._cbs:
            try:
                cb(w)
            except Exception:  # noqa: BLE001 -- a failed re-boost keeps the old one, the loop goes on
                log.exception("[voice] vocab change hook failed")
        return w
