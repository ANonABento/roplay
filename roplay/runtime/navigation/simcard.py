"""Scorecard v2 for the nav sim bench (sim2-infra, 12-22): every metric per bucket, hard and soft bars, the noise from
repeats, and a compare mode that is the merge gate ("no bucket worse beyond noise").

    card = build(rows)                       # rows: scripts/nav_simbench.py's output rows (any number of repeats)
    rep = compare(base_card, card)           # per bucket x metric: base, new, delta, noise, worse
    print(markdown(card, rep))

**Buckets.** Every row lands in `all`, `task=<task>` and one bucket per value of each of its keys: `source` (the room
kind: proc / procthor / room1real / office ...), `task`, every key of `row["world"]["buckets"]` (sim2-world's
WorldKnobs.buckets(): kind, floor, severity, narrow, glass ...; a flat `row["world"]` dict as it is) and of `row["knobs"]` (the bench physics: noise, latency ...). Strings / bools bucket as they are;
numbers are binned by BINS when the key is known, else in terciles of the values seen (low / mid / high). New keys need
no code here: a dict of knobs on the row is enough. Each bucket is also split by task (`floor=carpet|task=goto`) where
it has more than one task, so a task with few runs can't hide in an average.

**Metrics** (per bucket; `None` where no row carries it):
- `success` (rate over rows with a success), `contacts` (whole-body contacts the robot caused: contacts_robot, plus
  body_contacts: sim2-realism's whole-body truth, simbench_contact), `runovers` (boxes >= 5 cm run over:
  runovers_5cm when the row has it, else box_runovers), `phantom_per_50m` (stops with nothing in the stop band, per
  50 m driven), `wiggles_per_m` (mean), `following` (follow's share of time in `following`, mean), `false_hold`
  (sum), `min_clear` (min), `path_m` (sum), `n`, `errors`.

**Bars** (the brief, 12-22). Hard: contacts == 0 and runovers == 0, in every bucket. Soft: goto success >= 0.90,
follow `following` >= 0.80, phantom stops <= 1 per 50 m, wiggles <= 0.3 per m.

**Noise.** Rows carry `repeat` (0, 1, 2: the same scene, the sensors' noise drawn from another seed). A bucket's
metric is computed per repeat; its 95 % CI half-width is t(0.975, k-1) * sd / sqrt(k) over the k repeats. One run
(k = 1) has no CI: the compare's floor (one episode's worth of a rate) is the noise then.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

BAR_GOTO = 0.90
BAR_FOLLOW = 0.80
BAR_PHANTOM_50M = 1.0
BAR_WIGGLE = 0.3
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
# known numeric knobs -> bin edges (value < edge[i] -> label[i]; else the last label)
BINS: Dict[str, Tuple[Tuple[float, ...], Tuple[str, ...]]] = {
    "noise": ((1.01, 1.51), ("x1", "x1-1.5", ">x1.5")),
    "latency": ((0.16, 0.26), ("<=0.15", "0.16-0.25", ">0.25")),
}
SKIP_KEYS = {"speedup", "lockstep", "gaze"}  # knobs that are run settings, not conditions
# metric -> (higher is better?, aggregate)
METRICS = {"success": (True, "rate"), "contacts": (False, "sum"), "runovers": (False, "sum"),
           "phantom_per_50m": (False, "per50"), "wiggles_per_m": (False, "mean"), "following": (True, "mean"),
           "false_hold": (False, "sum"), "min_clear": (True, "min"), "spl": (True, "mean")}
HARD = ("contacts", "runovers")


# --- row values ---------------------------------------------------------------------------------------------------------
def contacts_of(r: Dict) -> Optional[int]:
    """Whole-body contacts the robot caused: the chassis' (contacts_robot) + the body above it (sim2-realism's
    body_contacts, simbench_contact)."""
    if r.get("contacts_robot") is None and r.get("body_contacts") is None:
        return None
    return int(r.get("contacts_robot") or 0) + int(r.get("body_contacts") or 0)


def runovers_of(r: Dict) -> Optional[int]:
    v = r.get("runovers_5cm", r.get("box_runovers"))
    return None if v is None else int(v)


def clock_ok(r: Dict) -> bool:
    """A lock-step row whose clock stalled is not a valid run (sim_clock: sim time ran ahead of a detached thread)."""
    c = r.get("clock") or {}
    return not (c.get("clock") == "lockstep" and int(c.get("stalls") or 0) > 0)


def _ran(r: Dict) -> bool:
    return r.get("status") not in ("error", "skipped") and r.get("success") is not None


# --- buckets ------------------------------------------------------------------------------------------------------------
def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _terciles(vals: Sequence[float]) -> Tuple[float, float]:
    s = sorted(vals)
    return s[len(s) // 3], s[(2 * len(s)) // 3]


def _bin(key: str, v, cuts: Dict[str, Tuple[float, float]]) -> str:
    if v is None:
        return "none"
    if not _num(v):
        return str(v).lower() if isinstance(v, bool) else str(v)
    if key in BINS:
        edges, labels = BINS[key]
        for e, lab in zip(edges, labels):
            if v < e:
                return lab
        return labels[-1]
    lo, hi = cuts.get(key, (v, v))
    if lo == hi:
        return f"{v:g}"
    return "low" if v < lo else ("high" if v >= hi else "mid")


def _knob_items(r: Dict) -> Iterable[Tuple[str, Any]]:
    for grp in ("world", "knobs"):
        d = r.get(grp) or {}
        if grp == "world" and isinstance(d, dict) and isinstance(d.get("buckets"), dict):
            d = d["buckets"]  # (sim2-world's rows: {knobs, buckets, expect, ...} -- its own labels per knob family)
        if isinstance(d, dict):
            for k, v in d.items():
                if k in SKIP_KEYS or isinstance(v, (dict, list, tuple)):
                    continue
                yield k, v


def bucket_keys(rows: Sequence[Dict]) -> List[List[str]]:
    """The bucket labels of each row (same order as rows)."""
    nums: Dict[str, List[float]] = {}
    for r in rows:
        for k, v in _knob_items(r):
            if _num(v) and k not in BINS:
                nums.setdefault(k, []).append(float(v))
    cuts = {k: _terciles(v) for k, v in nums.items() if len(set(v)) > 1}
    out = []
    for r in rows:
        task = _task(r)
        ks = ["all", f"task={task}"]
        if r.get("source"):
            ks.append(f"source={r['source']}")
        for k, v in _knob_items(r):
            ks.append(f"{k}={_bin(k, v, cuts)}")
        ks += [f"{k}|task={task}" for k in ks[2:]]
        out.append(ks)
    return out


def _task(r: Dict) -> str:
    v = r.get("variant", "default")
    return r.get("task", "?") + ("" if v in (None, "default") else f"/{v}")


# --- metrics ------------------------------------------------------------------------------------------------------------
def metrics(rows: Sequence[Dict]) -> Dict[str, Any]:
    """One group's metrics (no repeats split)."""
    ran = [r for r in rows if _ran(r)]
    m: Dict[str, Any] = {"n": len(rows), "ran": len(ran), "errors": sum(r.get("status") == "error" for r in rows)}
    if not ran:
        return m
    m["success"] = sum(int(r["success"]) for r in ran) / len(ran)
    c = [contacts_of(r) for r in ran]
    c = [x for x in c if x is not None]
    m["contacts"] = sum(c) if c else None
    ro = [runovers_of(r) for r in ran]
    ro = [x for x in ro if x is not None]
    m["runovers"] = sum(ro) if ro else None
    path = sum(float(r.get("path_m") or 0.0) for r in ran)
    m["path_m"] = round(path, 2)
    ph = [r.get("phantom_stops") for r in ran if r.get("phantom_stops") is not None]
    m["phantom_stops"] = sum(ph) if ph else None
    m["phantom_per_50m"] = (sum(ph) * 50.0 / path) if ph and path > 1.0 else (0.0 if ph else None)
    for k, agg in (("wiggles_per_m", "mean"), ("following", "mean"), ("false_hold", "sum"), ("min_clear", "min"),
                   ("spl", "mean")):
        v = [float(r[k]) for r in ran if r.get(k) is not None]
        if v:
            m[k] = {"mean": sum(v) / len(v), "sum": sum(v), "min": min(v)}[agg]
    return m


def _ci(vals: Sequence[float]) -> Optional[float]:
    k = len(vals)
    if k < 2:
        return None
    mu = sum(vals) / k
    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / (k - 1))
    return T975.get(k - 1, 1.96) * sd / math.sqrt(k)


def bars(key: str, m: Dict) -> Dict[str, Optional[bool]]:
    """Hard / soft bar verdicts for one bucket (None: not applicable)."""
    out: Dict[str, Optional[bool]] = {}
    for h in HARD:
        out[h] = None if m.get(h) is None else m[h] == 0
    task = key.split("task=")[-1].split("|")[0] if "task=" in key else None
    if task == "goto" and m.get("success") is not None:
        out["goto_success"] = m["success"] >= BAR_GOTO
    if task == "follow" and m.get("following") is not None:
        out["follow_following"] = m["following"] >= BAR_FOLLOW
    if m.get("phantom_per_50m") is not None:
        out["phantom"] = m["phantom_per_50m"] <= BAR_PHANTOM_50M
    if m.get("wiggles_per_m") is not None:
        out["wiggle"] = m["wiggles_per_m"] <= BAR_WIGGLE
    return out


def build(rows: Sequence[Dict], min_n: int = 1) -> Dict[str, Any]:
    """The card: {"buckets": {key: {metrics, "ci": {metric: half-width}, "bars": {...}}}, "hard_pass", "soft_pass"}."""
    rows = [r for r in rows if r.get("task") != "look"]  # (look is goto's first step: graded by its gotos)
    bad = [r for r in rows if not clock_ok(r)]
    rows = [r for r in rows if clock_ok(r)]
    keys = bucket_keys(rows)
    groups: Dict[str, List[int]] = {}
    for i, ks in enumerate(keys):
        for k in ks:
            groups.setdefault(k, []).append(i)
    buckets: Dict[str, Dict] = {}
    for k in sorted(groups):
        rs = [rows[i] for i in groups[k]]
        if len(rs) < min_n:
            continue
        b = metrics(rs)
        reps = sorted({int(r.get("repeat", 0)) for r in rs})
        if len(reps) > 1:
            per = [metrics([r for r in rs if int(r.get("repeat", 0)) == p]) for p in reps]
            ci = {}
            for mk in METRICS:
                v = [p[mk] for p in per if p.get(mk) is not None]
                h = _ci(v)
                if h is not None:
                    ci[mk] = round(h, 4)
            b["ci"] = ci
            b["repeats"] = len(reps)
        b["bars"] = bars(k, b)
        buckets[k] = {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in b.items()}
    hard = all(v is not False for b in buckets.values() for kk, v in b["bars"].items() if kk in HARD)
    soft_fail = sorted({f"{k}:{kk}" for k, b in buckets.items() for kk, v in b["bars"].items()
                        if kk not in HARD and v is False and "|" not in k and k.startswith(("all", "task="))})
    return {"buckets": buckets, "hard_pass": hard, "soft_fail": soft_fail, "n_rows": len(rows),
            "clock_invalid": len(bad)}


# --- compare (the merge gate) -------------------------------------------------------------------------------------------
def _floor(metric: str, b: Dict) -> float:
    """The least change that counts when the CI says nothing (k = 1 or every repeat equal): one episode of a rate,
    0.05 m clearance, 0.05 wiggles/m, 0.25 phantom stops / 50 m, 0.05 following share."""
    n = max(1, int(b.get("ran") or 1))
    return {"success": 1.0 / n, "spl": 1.0 / n, "min_clear": 0.05, "wiggles_per_m": 0.05, "phantom_per_50m": 0.25,
            "following": 0.05, "false_hold": 1.0}.get(metric, 0.0)


def compare(base: Dict, new: Dict, min_ran: int = 3) -> Dict[str, Any]:
    """Each bucket in both cards x metric: worse = beyond noise in the bad direction. Noise = sqrt(ci_b^2 + ci_n^2)
    with the floor above as the least; hard metrics (contacts, runovers): any increase is worse. Buckets with fewer
    than `min_ran` runs on either side are listed but never gate (too small to say)."""
    rows = []
    for k, nb in new["buckets"].items():
        bb = base["buckets"].get(k)
        if bb is None:
            continue
        small = min(int(bb.get("ran") or 0), int(nb.get("ran") or 0)) < min_ran
        for mk, (up, _) in METRICS.items():
            vb, vn = bb.get(mk), nb.get(mk)
            if vb is None or vn is None:
                continue
            d = vn - vb
            if mk in HARD:
                noise, worse = 0.0, vn > vb
            else:
                cb, cn = (bb.get("ci") or {}).get(mk, 0.0), (nb.get("ci") or {}).get(mk, 0.0)
                noise = max(math.hypot(cb, cn), _floor(mk, nb))
                worse = (-d if up else d) > noise + 1e-9
            rows.append({"bucket": k, "metric": mk, "base": vb, "new": vn, "delta": round(d, 4),
                         "noise": round(noise, 4), "worse": bool(worse and (mk in HARD or not small)),
                         "small": small})
    worse = [f"{r['bucket']}:{r['metric']}" for r in rows if r["worse"]]
    # (the gate: nothing worse. The hard bars themselves are reported, not gated here: a base that already fails one
    # must still be able to take a fix; a hard metric that rises in any bucket is "worse" above)
    return {"rows": rows, "worse": worse, "gate_pass": not worse, "hard_pass": new.get("hard_pass")}


# --- printing -----------------------------------------------------------------------------------------------------------
def _f(v) -> str:
    if v is None:
        return "-"
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def markdown(card: Dict, rep: Optional[Dict] = None, top: bool = False) -> str:
    """The card as a markdown table (top: only `all`, `task=` and `source=` buckets)."""
    cols = ("ran", "success", "contacts", "runovers", "phantom_per_50m", "wiggles_per_m", "following", "false_hold",
            "min_clear", "path_m")
    worse = {}
    if rep:
        for r in rep["rows"]:
            if r["worse"]:
                worse.setdefault(r["bucket"], []).append(r["metric"])
    out = ["| bucket | " + " | ".join(cols) + " | bars failed | worse |", "|" + "---|" * (len(cols) + 3)]
    for k, b in card["buckets"].items():
        if top and not (k == "all" or (k.startswith(("task=", "source=")) and "|" not in k)):
            continue
        ci = b.get("ci") or {}
        cells = []
        for c in cols:
            s = _f(b.get(c))
            if c in ci and ci[c]:
                s += f" ±{ci[c]:.3f}"
            cells.append(s)
        failed = ",".join(kk for kk, v in b["bars"].items() if v is False)
        out.append(f"| {k} | " + " | ".join(cells) + f" | {failed} | {','.join(worse.get(k, []))} |")
    return "\n".join(out)


__all__ = ["BINS", "METRICS", "bars", "bucket_keys", "build", "compare", "contacts_of", "markdown", "metrics",
           "runovers_of"]
