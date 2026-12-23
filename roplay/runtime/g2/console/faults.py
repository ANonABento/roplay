"""FaultWatch: the robot's own faults as alarms (plan console_redesign_1213 M3, g7; user 12-13 Q16/Q18/Q19).

12-12: the vendor stopped both arms while idle (left j1/j2 drive faults 0xFF57/0xFF22) and the console said nothing
for 40 min. Now every fault the robot reports is an alarm with an ISA-18.2 state, on every page, until a person has
seen it -- including one that came and went:

    raised          -> UNACK       (red, flashing, chimes)
    UNACK  + ack    -> ACKED       (red, steady: the fault is still there)
    UNACK  + gone   -> RTN_UNACK   ("cleared, not seen": stays listed, amber, until acknowledged)
    ACKED  + gone   -> NORMAL      (into the history)
    RTN_UNACK + ack -> NORMAL
    RTN_UNACK / NORMAL + back -> UNACK again (count + 1)
    shelve (15 / 60 / 240 min, logged) -> no chime, no flash, until it expires or is unshelved; the state underneath
                                          goes on (a shelved fault still counts for Clear fault)

Where the faults come from:
- live: feed.py's health message (vendor_faults.read: motion control, whole-body *_error, joint and gripper codes, arm
  e-stops), every 0.5 s while a page is open. Pushed here as it arrives (FeedLink.on_health): no polling of our own.
- NoData (Grafana's rule: a silent feed is not OK): no health for NODATA_S -> the list says "no data", never "none".
- while no page was open (Q16 = read the vendor's log on page open): `scan_vendor_logs` reads the tail of the vendor's
  own glog files for fault lines since we last had data, and lists them as "seen in the vendor log" (RTN_UNACK).

The FaultWatch is pure (a clock passed in); the console sends its changes as `fault` events and a `faults` message.
"""

from __future__ import annotations

import glob
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

UNACK, ACKED, RTN_UNACK, NORMAL = "unack", "acked", "rtn_unack", "normal"
NODATA_S = 3.0  # no robot health for this long: the fault list has no data (feed health comes every 0.5 s)
SHELVE_MIN = (15, 60, 240)  # the shelve choices (minutes); anything else is refused
HISTORY_N = 50  # faults back to normal, kept for the list (the day file keeps them all)
PRIO = {"estop": "high", "mc": "high", "joint": "high", "gripper": "medium", "body": "medium", "log": "medium"}

# ---- the vendor's own logs (glog, Thor local time). Robot-day check: these names and line shapes.
VENDOR_LOG_DIR = os.environ.get("ROPLAY_VENDOR_LOG_DIR", "/data/logs/latest")
VENDOR_LOGS = ("fault_manager", "mc_hal_app", "hal_lowerlimb")  # <name>.log.INFO.* (the INFO file has every level)
VENDOR_TAIL_BYTES = 512 * 1024  # read at most this much of each file's end (mc_hal_app's grows by MBs a day)
VENDOR_MAX = 30  # distinct fault lines listed from one scan (a latched fault repeats ~10,000 times: counted, once)
GLOG_RX = re.compile(r"^([IWEF])(\d\d)(\d\d) (\d\d):(\d\d):(\d\d)\.(\d+)\s+\d+\s+([^\]]+)\]\s?(.*)$")
FAULT_RX = re.compile(r"fault code|error_code|err_code|e-?stop|collision|reject to exit STOP|WBC safety|clear .*error",
                      re.I)
NUM_RX = re.compile(r"0x[0-9a-fA-F]+|\d+(\.\d+)?")


class FaultWatch:
    def __init__(self, clock: Callable[[], float] = time.time):
        self.clock = clock
        self.recs: Dict[str, Dict[str, Any]] = {}
        self.history: List[Dict[str, Any]] = []
        self.data_at: Optional[float] = None  # when the robot last reported (None: never)
        self.nodata = True

    # ---- live faults (feed health)
    def update(self, faults: Optional[List[Dict[str, Any]]]) -> List[Tuple[str, Dict[str, Any]]]:
        """One health report's faults -> the changes [(what, rec)]: what = raised / cleared / data."""
        now, out = self.clock(), []
        if self.nodata:
            out.append(("data", {"data": True}))
        self.data_at, self.nodata = now, False
        seen = set()
        for f in faults or ():
            fid = str(f.get("id"))
            seen.add(fid)
            r = self.recs.get(fid)
            if r is None:  # (new, or back after it went to the history: its count goes on)
                r = self.recs[fid] = self._new(f, now, next((h for h in reversed(self.history) if h["id"] == fid), None))
                out.append(("raised", r))
            elif not r["present"]:
                r.update(present=True, state=UNACK if r["state"] == RTN_UNACK else r["state"], raised_at=now,
                         count=r["count"] + 1, cleared_at=None, code=int(f.get("code") or 0), text=f.get("text") or fid,
                         hex=f"{int(f.get('code') or 0):#x}")
                out.append(("raised", r))
            r["last_at"] = now
        for fid, r in list(self.recs.items()):
            if r["present"] and fid not in seen and r["source"] == "robot":
                r["present"], r["cleared_at"] = False, now
                if r["state"] == ACKED:
                    self._normal(r)
                else:
                    r["state"] = RTN_UNACK
                out.append(("cleared", r))
        return out

    def _new(self, f: Dict[str, Any], now: float, old: Optional[Dict[str, Any]], source: str = "robot") -> Dict[str, Any]:
        kind = f.get("kind") or "body"
        code = int(f.get("code") or 0)
        return {"id": str(f.get("id")), "kind": kind, "code": code, "hex": f"{code:#x}", "text": f.get("text") or f.get("id"),
                "prio": PRIO.get(kind, "medium"), "state": UNACK, "present": True, "source": source,
                "first_at": now, "raised_at": now, "last_at": now, "cleared_at": None, "count": (old or {}).get("count", 0) + 1,
                "acked_at": None, "acked_by": None, "shelved_until": None, "shelved_by": None}

    def _normal(self, r: Dict[str, Any]) -> None:
        r["state"] = NORMAL
        self.recs.pop(r["id"], None)
        self.history.append(dict(r))
        del self.history[:-HISTORY_N]

    def check_data(self) -> bool:
        """Once a second (the health loop): True when the robot's report just went missing (NoData)."""
        if not self.nodata and (self.data_at is None or self.clock() - self.data_at > NODATA_S):
            self.nodata = True
            return True
        return False

    # ---- what a person does
    def ack(self, fid: Optional[str], by: Optional[str]) -> List[Dict[str, Any]]:
        """Acknowledge one fault (or every unacknowledged one, fid None). The acked ones."""
        now, out = self.clock(), []
        for r in list(self.recs.values()):
            if (fid is None or r["id"] == fid) and r["state"] in (UNACK, RTN_UNACK):
                r.update(acked_at=now, acked_by=by)
                if r["state"] == RTN_UNACK:
                    self._normal(r)
                else:
                    r["state"] = ACKED
                out.append(r)
        return out

    def shelve(self, fid: str, minutes: float, by: Optional[str]) -> Optional[Dict[str, Any]]:
        r = self.recs.get(fid)
        if r is None:
            return None
        r.update(shelved_until=self.clock() + 60.0 * minutes, shelved_by=by)
        return r

    def unshelve(self, fid: str) -> Optional[Dict[str, Any]]:
        r = self.recs.get(fid)
        if r is None or r["shelved_until"] is None:
            return None
        r.update(shelved_until=None, shelved_by=None)
        return r

    def expire(self) -> List[Dict[str, Any]]:
        """Shelves whose time ran out (back to chiming, if still unacknowledged)."""
        now, out = self.clock(), []
        for r in self.recs.values():
            if r["shelved_until"] is not None and now >= r["shelved_until"]:
                r.update(shelved_until=None, shelved_by=None)
                out.append(r)
        return out

    # ---- faults seen in the vendor's log while no page was open
    def past(self, lines: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = []
        for ln in lines:
            fid = "log:" + ln["key"]
            if fid in self.recs:
                continue
            r = self._new({"id": fid, "kind": "log", "code": 0, "text": ln["text"]}, ln["first_at"], None, source="vendor log")
            r.update(present=False, state=RTN_UNACK, first_at=ln["first_at"], raised_at=ln["first_at"], last_at=ln["last_at"],
                     cleared_at=ln["last_at"], count=ln["count"], file=ln["file"], level=ln["level"])
            self.recs[fid] = r
            out.append(r)
        return out

    # ---- what the page draws
    def present(self, kinds: Optional[Tuple[str, ...]] = None) -> List[Dict[str, Any]]:
        return [r for r in self.recs.values() if r["present"] and (kinds is None or r["kind"] in kinds)]

    def msg(self) -> Dict[str, Any]:
        order = {UNACK: 0, ACKED: 1, RTN_UNACK: 2}
        rows = sorted(self.recs.values(), key=lambda r: (order.get(r["state"], 3), -r["raised_at"]))
        return {"t": "faults", "list": rows, "history": self.history[-HISTORY_N:][::-1], "nodata": self.nodata,
                "data_at": self.data_at, "nodata_s": NODATA_S, "shelve_min": list(SHELVE_MIN)}


# ---------------------------------------------------------------- the vendor's logs (read on page open)
def glog_time(mo: str, dd: str, hh: str, mi: str, ss: str, frac: str, now: float) -> float:
    """A glog stamp (no year; Thor local time) -> epoch s: this year, or last year if that would be in the future."""
    year = time.localtime(now).tm_year
    for y in (year, year - 1):
        t = time.mktime((y, int(mo), int(dd), int(hh), int(mi), int(ss), 0, 0, -1)) + float("0." + frac)
        if t <= now + 86400:
            return t
    return t


def read_tail(path: str, n: int) -> Tuple[str, bool]:
    """The last `n` bytes of a file as text (from its first whole line), and whether that was the whole file."""
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - n))
        b = f.read()
    whole = size <= n
    if not whole:
        b = b[b.find(b"\n") + 1:]
    return b.decode("utf-8", "replace"), whole


def scan_vendor_logs(since: float, until: Optional[float] = None, log_dir: str = VENDOR_LOG_DIR,
                     tail: int = VENDOR_TAIL_BYTES, most: int = VENDOR_MAX) -> Dict[str, Any]:
    """Fault lines in the vendor's logs between `since` and `until` (glog E/F lines, and any line that names a fault
    code, an e-stop or a collision), one row per distinct line (numbers folded: a repeat is counted). In an executor:
    a few file reads. {"lines": [{key, text, level, file, first_at, last_at, count}], "read": [files], "partial": bool,
    "err": str|None}. `partial`: a file's tail started after `since` (older lines were not read: said, not hidden)."""
    now = time.time() if until is None else until
    files = []
    for name in VENDOR_LOGS:
        files += sorted(glob.glob(os.path.join(log_dir, f"{name}.log.INFO.*")))[-1:]  # the newest of each
    rows: Dict[str, Dict[str, Any]] = {}
    partial, read, err = False, [], None
    for p in files:
        try:
            text, whole = read_tail(p, tail)
        except OSError as e:
            err = f"{os.path.basename(p)}: {e}"
            continue
        read.append(os.path.basename(p))
        first = None
        for line in text.splitlines():
            m = GLOG_RX.match(line)
            if not m:
                continue
            t = glog_time(*m.group(2, 3, 4, 5, 6, 7), now=now)
            first = t if first is None else first
            if t < since or t > now:
                continue
            lvl, src, msg = m.group(1), m.group(8).strip(), m.group(9).strip()
            if lvl not in "EF" and not FAULT_RX.search(msg):
                continue
            mod = os.path.basename(p).split(".log.")[0]
            key = mod + ":" + NUM_RX.sub("#", msg)[:120]
            r = rows.get(key)
            if r is None:
                if len(rows) >= most:
                    continue
                r = rows[key] = {"key": key, "text": f"{mod}: {msg}"[:240], "level": lvl, "file": os.path.basename(p),
                                 "src": src, "first_at": t, "last_at": t, "count": 0}
            r["count"] += 1
            r["last_at"] = t
        if not whole and first is not None and first > since:
            partial = True
    return {"lines": sorted(rows.values(), key=lambda r: r["first_at"]), "read": read, "partial": partial, "err": err,
            "dir": log_dir}
