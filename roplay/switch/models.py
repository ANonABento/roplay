"""Models a scenario needs, loaded and unloaded on a switch, inside the Thor's budget (docs/research/scenario_switch.md 4).

    pool = ModelPool(budget)
    report = pool.ensure(spec.models)       # load what is missing; evict cold ones not needed if over budget
    pool.leave(spec.models)                 # the scenario is left: unload the ones not kept warm

Rules:
- Resident models (the decider, ASR, TTS) are counted, never unloaded.
- `keep_warm` models stay loaded after their scenario is left (a switch back is then free); they are evicted, least
  recently used first, only when a new scenario needs the room.
- A scenario whose models do not fit even after eviction is refused before anything moved or unloaded.
- `owner: process` models are loaded by the scenario's own process (the rally stack's subprocess): counted while it
  runs, not loaded here.
- A model with a `loader` ("module:function") is really loaded (its time and the process's RSS change are measured);
  one without is declared only: its declared load time is reported as an estimate, nothing sleeps.
"""

from __future__ import annotations

import importlib
import logging
import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

log = logging.getLogger("roplay.voice")
TAG = "[voice] switch  models"


@dataclass
class Loaded:
    spec: Any
    handle: Any = None
    t_load_s: float = 0.0
    measured: bool = False
    rss_mb: float = 0.0
    last_used: float = field(default_factory=time.monotonic)


def rss_mb(pid: Optional[int] = None) -> float:
    """This process's resident memory now (MB), from ps (no psutil in the voice env)."""
    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid or os.getpid())], capture_output=True, text=True,
                             timeout=2).stdout.strip()
        return float(out) / 1024.0 if out else 0.0
    except Exception:  # noqa: BLE001
        return 0.0


class ModelPool:
    def __init__(self, budget, clock=time.monotonic, measure_rss: bool = True):
        self.budget, self.clock, self.measure_rss = budget, clock, measure_rss
        self.loaded: Dict[str, Loaded] = {}
        self._lock = threading.Lock()

    # --- totals -------------------------------------------------------------------------------------------------
    def resident_gb(self) -> float:
        return sum(m.mem_gb for m in self.budget.resident if m.device == "gpu")

    def used(self, extra=()) -> Dict[str, float]:
        specs = [x.spec for x in self.loaded.values()] + [m for m in extra if m.name not in self.loaded]
        return {"gpu_gb": round(sum(m.mem_gb for m in specs if m.device == "gpu"), 2),
                "cpu_cores": round(sum(m.cpu_cores for m in specs), 2),
                "ram_gb": round(sum(m.mem_gb for m in specs if m.device == "cpu"), 2)}

    def fits(self, specs) -> Optional[str]:
        need = self.used([m for m in specs])
        if need["gpu_gb"] > self.budget.gpu_mem_gb + 1e-9:
            return f"GPU {need['gpu_gb']:.1f} GB > the {self.budget.gpu_mem_gb:g} GB scenario budget"
        return None

    # --- a switch ---------------------------------------------------------------------------------------------
    def ensure(self, specs, process_specs=()) -> Dict[str, Any]:
        """Load what `specs` (pool-owned) need; evict cold models not needed when over budget. Refused (nothing
        changed) when they cannot fit. `process_specs`: the process-owned ones (counted for the budget only)."""
        t0 = self.clock()
        want = [m for m in specs if m.owner == "pool"]
        need_names = {m.name for m in want}
        rep: Dict[str, Any] = {"loaded": [], "kept": [], "evicted": [], "refused": None, "est_s": 0.0}
        with self._lock:
            all_needed = list(want) + [m for m in process_specs]
            evictable = sorted((x for n, x in self.loaded.items() if n not in need_names), key=lambda x: x.last_used)
            gone = []
            while self.fits(all_needed) and evictable:
                x = evictable.pop(0)
                gone.append(x)
                self.loaded.pop(x.spec.name, None)
            why = self.fits(all_needed)
            if why:
                for x in gone:  # put back: nothing changed
                    self.loaded[x.spec.name] = x
                rep["refused"] = why
                return rep
            for x in gone:
                self._unload(x)
                rep["evicted"].append(x.spec.name)
            for m in want:
                if m.name in self.loaded:
                    self.loaded[m.name].last_used = self.clock()
                    rep["kept"].append(m.name)
                    continue
                x = self._load(m)
                self.loaded[m.name] = x
                rep["loaded"].append({"name": m.name, "s": round(x.t_load_s, 3), "measured": x.measured,
                                      "rss_mb": round(x.rss_mb, 1)})
                if not x.measured:
                    rep["est_s"] += m.load_s
        rep["s"] = round(self.clock() - t0, 3)
        rep["used"] = self.used(process_specs)
        rep["used"]["gpu_gb_with_resident"] = round(rep["used"]["gpu_gb"] + self.resident_gb(), 2)
        return rep

    def leave(self, specs) -> List[str]:
        """The scenario is left: its pool models not kept warm are unloaded (keep_warm ones stay for a switch back)."""
        out = []
        with self._lock:
            for m in specs:
                x = self.loaded.get(m.name)
                if x is not None and not m.keep_warm:
                    self.loaded.pop(m.name)
                    self._unload(x)
                    out.append(m.name)
        return out

    def close(self) -> None:
        with self._lock:
            for x in list(self.loaded.values()):
                self._unload(x)
            self.loaded.clear()

    # --- one model ----------------------------------------------------------------------------------------------
    def _load(self, m) -> Loaded:
        if not m.loader:
            log.info("%s %s: declared only (est. load %.1f s on the Thor%s)", TAG, m.name, m.load_s,
                     f"; {m.note}" if m.note else "")
            return Loaded(m, None, m.load_s, False)
        r0 = rss_mb() if self.measure_rss else 0.0
        t0 = time.perf_counter()
        mod, fn = m.loader.split(":")
        handle = getattr(importlib.import_module(mod), fn)()
        dt = time.perf_counter() - t0
        d = (rss_mb() - r0) if self.measure_rss else 0.0
        log.info("%s %s loaded in %.2f s (RSS %+.0f MB)", TAG, m.name, dt, d)
        return Loaded(m, handle, dt, True, d)

    def _unload(self, x: Loaded) -> None:
        close = getattr(x.handle, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001
                log.exception("%s %s: close failed", TAG, x.spec.name)
        log.info("%s %s unloaded", TAG, x.spec.name)
