"""configs/models.yaml: which model fills which slot (STT, TTS, the brain, the eyes ...).

    from roplay.models import spec
    s = spec("stt")                    # ModelSpec(slot='stt', name='nemotron', fallback='parakeet', ...)
    spec("tts", context="console")     # the console's choice (qwen3fast, fallback kokoro)
    spec("segmenter").name             # $ROPLAY_EYES_SEG, else mlx on macOS, torch elsewhere
    spec("decider").chat_url           # http://127.0.0.1:18090/v1/chat/completions

A slot resolves to one candidate: the caller's explicit name (a flag) > $ROPLAY_MODEL_<SLOT> > the
slot's old env vars (`env:`, e.g. ROPLAY_EYES_SEG) > the context's entry > `platform` > `active`.
$ROPLAY_MODELS points at another file (tests, a candidate's trial). Stdlib + PyYAML only: the eyes'
venv and the console import it too.
"""

from __future__ import annotations

import copy
import os
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "models.yaml"


def config_path() -> Path:
    return Path(os.environ.get("ROPLAY_MODELS") or CONFIG)


@lru_cache(maxsize=8)
def _read(path: str, mtime_ns: int) -> Dict[str, Any]:
    import yaml

    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg.get("slots"), dict):
        raise ValueError(f"{path}: no 'slots' mapping")
    for slot, s in cfg["slots"].items():
        cands = s.get("candidates") or {}
        for key in ("active", "fallback"):
            if s.get(key) is not None and str(s[key]) not in cands:
                raise ValueError(f"{path}: {slot}.{key} {s[key]!r} is not one of its candidates {sorted(cands)}")
        for plat, name in (s.get("platform") or {}).items():
            if str(name) not in cands:
                raise ValueError(f"{path}: {slot}.platform.{plat} {name!r} is not one of its candidates")
    return cfg


def load_config(path: Optional[os.PathLike] = None) -> Dict[str, Any]:
    """The parsed file (cached while it is unchanged on disk). A copy: callers may change it."""
    p = Path(path or config_path())
    return copy.deepcopy(_read(str(p), p.stat().st_mtime_ns))


def slots(path: Optional[os.PathLike] = None) -> List[str]:
    return list(load_config(path)["slots"])


@dataclass(frozen=True)
class ModelSpec:
    """One slot's resolved candidate: its name, what picked it (`source`), its fallback and the
    adapter's parameters (`params`: everything under the candidate in the file)."""

    slot: str
    name: str
    fallback: Optional[str] = None
    source: str = "active"  # "arg" | "env:<NAME>" | "context:<ctx>" | "platform:<plat>" | "active"
    params: Mapping[str, Any] = field(default_factory=dict)

    @property
    def kind(self) -> str:
        """The registry adapter (roplay.models.registry): the candidate's `kind`, else its name."""
        return str(self.params.get("kind") or self.name)

    @property
    def model(self) -> str:
        return str(self.params.get("model") or self.name)

    @property
    def server(self) -> Optional[str]:
        return self.params.get("server")

    @property
    def chat_url(self) -> Optional[str]:
        """An OpenAI-style server's chat endpoint (server + /v1/chat/completions)."""
        return self.server + "/v1/chat/completions" if self.server else None

    def get(self, key: str, default: Any = None) -> Any:
        return self.params.get(key, default)

    def __getitem__(self, key: str) -> Any:
        return self.params[key]


def _slot(cfg: Dict[str, Any], slot: str) -> Dict[str, Any]:
    try:
        return cfg["slots"][slot]
    except KeyError:
        raise KeyError(f"unknown model slot {slot!r}; have {sorted(cfg['slots'])}") from None


def choose(slot: str, name: Optional[str] = None, *, context: Optional[str] = None,
           env: Optional[Mapping[str, str]] = None, platform: Optional[str] = None,
           path: Optional[os.PathLike] = None) -> tuple:
    """(candidate name, source) for `slot`: see the module's precedence. `env`/`platform` default to
    this process's (tests pass their own). A name that isn't a candidate is returned as is: the
    caller's flag may name a backend the file doesn't list (a URL, a new class)."""
    cfg = load_config(path)
    s = _slot(cfg, slot)
    env = os.environ if env is None else env
    plat = sys.platform if platform is None else platform
    if name:
        return str(name), "arg"
    key = "ROPLAY_MODEL_" + slot.upper()
    if env.get(key):
        return env[key], f"env:{key}"
    for k in s.get("env") or ():
        if env.get(k):
            return env[k], f"env:{k}"
    ctx = ((cfg.get("contexts") or {}).get(context) or {}) if context else {}
    if ctx.get(slot) is not None:
        return str(ctx[slot]), f"context:{context}"
    pl = (s.get("platform") or {}).get(plat)
    if pl is not None:
        return str(pl), f"platform:{plat}"
    return str(s["active"]), "active"


def spec(slot: str, name: Optional[str] = None, *, context: Optional[str] = None,
         env: Optional[Mapping[str, str]] = None, platform: Optional[str] = None,
         path: Optional[os.PathLike] = None) -> ModelSpec:
    """The resolved candidate of `slot` (see `choose`), with its fallback and parameters."""
    cfg = load_config(path)
    s = _slot(cfg, slot)
    chosen, source = choose(slot, name, context=context, env=env, platform=platform, path=path)
    params = dict((s.get("candidates") or {}).get(chosen) or {})
    fb = params["fallback"] if "fallback" in params else s.get("fallback")
    return ModelSpec(slot=slot, name=chosen, fallback=None if fb is None else str(fb), source=source, params=params)


def default(slot: str, context: Optional[str] = None, **kw) -> str:
    """The name a flag defaults to (spec(slot).name)."""
    return spec(slot, context=context, **kw).name


def fallback_of(slot: str, name: str, **kw) -> Optional[str]:
    """The fallback of candidate `name` in `slot` (its own, else the slot's; None: none)."""
    return spec(slot, name, **kw).fallback


def expand(value: Optional[str], env: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """$ROPLAY_DATA (default /data/roplay) and ~ in a path from the file."""
    if not value:
        return value
    env = os.environ if env is None else env
    v = str(value).replace("$ROPLAY_DATA", env.get("ROPLAY_DATA", "/data/roplay"))
    return os.path.expanduser(v)
