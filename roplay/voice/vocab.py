"""Boosted word lists for speech recognition, stacked per session (configs/vocab/README.md).

    v = Vocab.for_session(load_role("fast_food"), persona="rookie", task=["drinks"])
    v.words()                       # merged: core, role, persona, task
    v.on_change(stt.set_boost)      # re-boost the streaming STT when a layer changes
    v.set_layer("task", ["desserts"])

The operator's edits from the console's Setup screen ($ROPLAY_DATA/words.json, per scenario:
{"fast_food": {"add": [...], "remove": [...]}}; old role keys read as their scenario's) go on top: added words last, removed
ones dropped from every layer.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

import yaml

VOCAB_DIR = Path(__file__).resolve().parents[2] / "configs" / "vocab"
# "scene": what the eyes see on the table this session (each look's item names: roplay.voice.table_live S10)
LAYERS = ("core", "role", "persona", "task", "scene")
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


def load_edits(path) -> Dict[str, Dict[str, List[str]]]:
    """words.json -> {scenario: {"add": [...], "remove": [...]}} ({} when missing or unreadable). Keys
    written before 12-04 are role ids ("fast_food_counter"): read as their scenario's ("fast_food")."""
    from roplay.scenario import ROLE_ALIASES

    try:
        with open(path) as f:
            d = json.load(f)
    except (OSError, ValueError):
        return {}
    out = {}
    items = sorted(d.items(), key=lambda kv: kv[0] in ROLE_ALIASES) if isinstance(d, dict) else ()
    for key, e in items:  # a scenario's own key wins over an old role key for it
        key = ROLE_ALIASES.get(str(key), str(key)) if str(key) != "tidy_up" else "tidy_up"
        if isinstance(e, dict) and key not in out:
            out[key] = {k: [str(w) for w in e.get(k) or () if isinstance(w, str) and w.strip()]
                        for k in ("add", "remove")}
    return out


def edit_words(path, role: str, add: Iterable[str] = (), remove: Iterable[str] = ()) -> Dict[str, List[str]]:
    """Add / remove words for a scenario in words.json. Adding undoes a removal and the reverse."""
    all_ = load_edits(path)
    e = all_.setdefault(role, {"add": [], "remove": []})
    for w in add:
        w = w.strip()
        was_removed = w.lower() in {x.lower() for x in e["remove"]}
        e["remove"] = [x for x in e["remove"] if x.lower() != w.lower()]
        if w and not was_removed and w.lower() not in {x.lower() for x in e["add"]}:
            e["add"].append(w)
    for w in remove:
        w = w.strip()
        was_added = w.lower() in {x.lower() for x in e["add"]}
        e["add"] = [x for x in e["add"] if x.lower() != w.lower()]
        if w and not was_added and w.lower() not in {x.lower() for x in e["remove"]}:
            e["remove"].append(w)
    tmp = f"{path}.{os.getpid()}"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(tmp, "w") as f:
        json.dump(all_, f, indent=1)
    os.replace(tmp, path)
    return e


def job_words(role) -> List[str]:
    """The words the job itself names: its menu words (for the table job, what's on the table),
    and -- for a role with no curated word list of its own -- where things go and where it works
    (deliver, bin, home: "bin", "table"). 12-04: table_clear had no words boosted at all, and "put
    the can in the bin" was heard as "...on the table" / "...into the booth". A role with its own
    list (fast_food) keeps it and only gains its menu words: places like "tray" / "counter" there
    would only add near misses ("try" ~ "tray") that send good turns to the re-check."""
    out = [str(k) for k in (getattr(role, "menu", None) or {})]
    if not (getattr(role, "vocab", None) or []):
        out += [str(getattr(role, k, "") or "") for k in ("deliver", "bin_at", "home")]
    return merge(w.replace("_", " ") for w in out if w and w.lower() not in ("none", "tray"))


class Vocab:
    def __init__(self, folder: Path = VOCAB_DIR):
        self.folder = Path(folder)
        self.edits: Dict[str, List[str]] = {"add": [], "remove": []}
        self.names: Dict[str, List[str]] = {k: [] for k in LAYERS}  # layer -> list names
        self.inline: Dict[str, List[str]] = {k: [] for k in LAYERS}  # layer -> loose words
        self._cbs: List[Callable[[List[str]], None]] = []
        self._lock = threading.Lock()

    @classmethod
    def for_session(cls, role=None, persona: Optional[str] = None, task: Iterable[str] = (),
                    folder: Path = VOCAB_DIR, edits: Optional[Dict[str, List[str]]] = None) -> "Vocab":
        v = cls(folder)
        if edits:
            v.edits = {"add": list(edits.get("add") or ()), "remove": list(edits.get("remove") or ())}
        v.names["core"] = ["core"] if (v.folder / "core.yaml").exists() else []
        if role is not None:
            v.names["role"] = list(getattr(role, "vocab", []) or [])
            v.inline["role"] = merge(getattr(role, "hotwords", []) or [], job_words(role))
        if persona and (v.folder / f"persona_{persona}.yaml").exists():
            v.names["persona"] = [f"persona_{persona}"]
        v.names["task"] = [t for t in task if t]
        return v

    def add_words(self, layer: str, words: Iterable[str]) -> List[str]:
        """Add loose words to a layer (keeping what it has); the change hooks run only when something is new."""
        with self._lock:
            have = {w.lower() for w in self.inline[layer]}
            new = [w for w in words if w and w.strip() and w.strip().lower() not in have]
        if not new:
            return self.words()
        return self.set_layer(layer, self.names[layer], merge(self.inline[layer], new))

    def words(self) -> List[str]:
        with self._lock:
            gone = {w.strip().lower() for w in self.edits["remove"]}
            out = merge(*([w for n in self.names[k] for w in load_list(n, self.folder)] + self.inline[k]
                          for k in LAYERS), self.edits["add"])
            return [w for w in out if w.lower() not in gone]

    def describe(self) -> Dict[str, List[str]]:
        d = {k: self.names[k] + self.inline[k] for k in LAYERS}
        if self.edits["add"] or self.edits["remove"]:
            d["operator"] = [f"+{w}" for w in self.edits["add"]] + [f"-{w}" for w in self.edits["remove"]]
        return d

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
