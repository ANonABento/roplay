"""CPU accounting for the ping pong play stages (12-16): what each process takes, on which cores, against named bars.

The Thor gives our processes cores 11-13 (vendor perfguard: user.slice AllowedCPUs=11-13), ~0.9 of one already taken
by vendor work (12-15). This module measures, over a window:

- per process we start (control, tracker, watch, planner pool): CPU in % of one core (100 = a whole core), from
  /proc/<pid>/stat on Linux (`ps` on the Mac, for the tests);
- per core (Linux): busy % of each core in a set (/proc/stat), e.g. 11-13;
- every process allowed on those cores (Linux): its CPU, so vendor work and ours show side by side (`others`).

`Window` takes a sample at start and end; nothing runs in between (no sampler thread on our cores).
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set

LINUX = sys.platform.startswith("linux")
TICK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100


def parse_cpus(s: str) -> Set[int]:
    """'11-13' / '0,2,9-10' -> {11, 12, 13}."""
    out: Set[int] = set()
    for part in s.strip().split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def proc_cpu_s(pid: int) -> Optional[float]:
    """User + system CPU seconds of a process (all its threads), or None if it is gone."""
    if LINUX:
        try:
            with open(f"/proc/{pid}/stat") as f:
                rest = f.read().rsplit(")", 1)[1].split()
            return (int(rest[11]) + int(rest[12])) / TICK  # utime, stime (fields 14, 15)
        except (OSError, IndexError, ValueError):
            return None
    try:  # the Mac (tests): cputime as [[dd-]hh:]mm:ss.cc
        t = subprocess.run(["ps", "-o", "time=", "-p", str(pid)], capture_output=True, text=True, timeout=2).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    if not t:
        return None
    days, _, t = t.rpartition("-")
    secs = 0.0
    for part in t.split(":"):
        secs = secs * 60 + float(part)
    return secs + (int(days) * 86400 if days else 0)


def allowed_cpus(pid: int) -> Optional[Set[int]]:
    if not LINUX:
        return None
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("Cpus_allowed_list:"):
                    return parse_cpus(line.split(":", 1)[1])
    except OSError:
        return None
    return None


def _comm(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            c = f.read().replace(b"\0", b" ").decode(errors="replace").strip()
        if c:
            return c[:120]
        with open(f"/proc/{pid}/comm") as f:
            return f.read().strip()
    except OSError:
        return "?"


def core_ticks() -> Dict[int, tuple]:
    """Linux: {core: (busy ticks, total ticks)} from /proc/stat."""
    out = {}
    if not LINUX:
        return out
    with open("/proc/stat") as f:
        for line in f:
            if line.startswith("cpu") and line[3].isdigit():
                p = line.split()
                v = [int(x) for x in p[1:]]
                idle = v[3] + (v[4] if len(v) > 4 else 0)
                out[int(p[0][3:])] = (sum(v) - idle, sum(v))
    return out


def all_pids() -> List[int]:
    return [int(p) for p in os.listdir("/proc") if p.isdigit()] if LINUX else []


@dataclass
class Window:
    """CPU over [start, end] for named pids, the given cores, and every process allowed on those cores."""

    pids: Dict[str, int]
    cores: Set[int] = field(default_factory=set)
    t0: float = 0.0
    a: Dict[int, Optional[float]] = field(default_factory=dict)
    ticks0: Dict[int, tuple] = field(default_factory=dict)
    others0: Dict[int, float] = field(default_factory=dict)

    def start(self) -> "Window":
        self.t0 = time.monotonic()
        self.a = {pid: proc_cpu_s(pid) for pid in self.pids.values()}
        self.ticks0 = core_ticks()
        if LINUX and self.cores:
            for pid in all_pids():
                al = allowed_cpus(pid)
                if al and al & self.cores:
                    c = proc_cpu_s(pid)
                    if c is not None:
                        self.others0[pid] = c
        return self

    def end(self, top: int = 25) -> Dict[str, object]:
        dt = max(time.monotonic() - self.t0, 1e-6)
        ours = {}
        for name, pid in self.pids.items():
            b, a = proc_cpu_s(pid), self.a.get(pid)
            ours[name] = None if a is None or b is None else round(100 * (b - a) / dt, 1)
        out: Dict[str, object] = {"secs": round(dt, 1), "ours_pct_core": ours,
                                  "ours_total_pct_core": round(sum(v for v in ours.values() if v is not None), 1)}
        if LINUX and self.cores:
            t1 = core_ticks()
            out["core_busy_pct"] = {c: round(100 * (t1[c][0] - self.ticks0[c][0]) / max(1, t1[c][1] - self.ticks0[c][1]), 1)
                                    for c in sorted(self.cores) if c in t1 and c in self.ticks0}
            mine = set(self.pids.values())
            rows = []
            for pid, c0 in self.others0.items():
                c1 = proc_cpu_s(pid)
                if c1 is None or pid in mine:
                    continue
                pct = 100 * (c1 - c0) / dt
                if pct >= 0.5:
                    rows.append({"pid": pid, "pct_core": round(pct, 1), "cpus": _fmt(allowed_cpus(pid)), "cmd": _comm(pid)})
            rows.sort(key=lambda r: -r["pct_core"])
            out["others_on_cores"] = rows[:top]
            out["others_total_pct_core"] = round(sum(r["pct_core"] for r in rows), 1)
        return out


def _fmt(s: Optional[Iterable[int]]) -> str:
    if not s:
        return "?"
    s = sorted(s)
    parts, a = [], s[0]
    for x, y in zip(s, s[1:] + [None]):
        if y != x + 1:
            parts.append(f"{a}-{x}" if x != a else f"{a}")
            a = y
    return ",".join(parts)


def own_cpus() -> Optional[Set[int]]:
    return allowed_cpus(os.getpid())


CGROUP_ROOT = "/sys/fs/cgroup"
WIDEN_ENV = "ROPLAY_WIDEN_CPUS"  # "0" keeps the inherited pin


def cgroup_cpus() -> Optional[Set[int]]:
    """The cores this process's cgroup (v2) allows: the nearest cpuset.cpus.effective up the tree (child cgroups without
    the cpuset controller have an empty one). None off Linux / without cgroup v2."""
    try:
        rel = next(l.split("::", 1)[1].strip() for l in open("/proc/self/cgroup") if l.startswith("0::"))
    except (OSError, StopIteration):
        return None
    d = os.path.join(CGROUP_ROOT, rel.lstrip("/"))
    while d.startswith(CGROUP_ROOT):
        try:
            eff = open(os.path.join(d, "cpuset.cpus.effective")).read().strip()
        except OSError:
            eff = ""
        if eff:
            return parse_cpus(eff)
        if d == CGROUP_ROOT:
            break
        d = os.path.dirname(d)
    return None


def widen_to_cgroup() -> Optional[tuple]:
    """Spread this process over every core its cgroup allows (12-16: the vendor pins processes to 11-13 by affinity even
    after user.slice AllowedCPUs is widened, and children inherit the pin). Call before starting threads or processes:
    they inherit the mask. Returns (before, after) or None when nothing changed / not possible."""
    if not LINUX or os.environ.get(WIDEN_ENV, "1") == "0":
        return None
    want, have = cgroup_cpus(), own_cpus()
    if not want or not have or want <= have:
        return None
    _PIN["before_widen"] = set(have)
    os.sched_setaffinity(0, want)
    return have, own_cpus()


_PIN: dict = {}


def default_cpus() -> Optional[Set[int]]:
    """pp9: the cores a user process here is pinned to by default (the vendor perfguard's pin, 12-16: 11-13 on the Thor,
    where its own ~160 processes live) when narrower than our cgroup's: our mask before widen_to_cgroup, else our
    parent's (a `taskset` start). None when nothing is pinned narrower (Mac, desktop, an unpinned shell)."""
    if not LINUX:
        return None
    want = cgroup_cpus() or set()
    pins = [s for s in (_PIN.get("before_widen"), allowed_cpus(os.getppid())) if s and s < want]
    return min(pins, key=len) if pins else None


def main(argv=None) -> int:
    """`python -m roplay.rally.cpu_budget [--secs 10] [--cores 11-13]`: every process allowed on those cores and its CPU
    over the window, the cores' busy %, and the total (Linux; the ping pong mode's before / after)."""
    import argparse
    import json

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--secs", type=float, default=10.0)
    ap.add_argument("--cores", default="11-13")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    w = Window({}, parse_cpus(a.cores)).start()
    time.sleep(a.secs)
    r = w.end(top=40)
    if a.json:
        print(json.dumps(r))
        return 0
    print(f"cores {a.cores} over {r['secs']} s: busy {r.get('core_busy_pct')}  processes allowed there: "
          f"{r.get('others_total_pct_core')} % of a core in all")
    for row in r.get("others_on_cores", []):
        print(f"  {row['pct_core']:>6} %  pid {row['pid']:<7} cpus {row['cpus']:<8} {row['cmd'][:90]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
