"""The robot's own faults as one structured list (plan console_redesign_1213 M3/M4, g7). Stdlib only, no GDK import:
feed.py (system python, next to this file), fault_clear.py (the same) and the console server all use it.

    read(mc, whole_body, joint_rows, end_states) -> [{"id", "kind", "code", "text"}, ...]

`mc` is GDK `get_motion_control_status()` (error_code, error_msg), `whole_body` `get_whole_body_status()` (a dict: its
`*_error` fields and the arm e-stops), `joint_rows` `get_joint_states()["states"]` (name, error_code) and `end_states`
`get_end_state()` ({left,right}_end_state: end_states[].err_code). The ids are stable across reads (a fault that stays
is the same fault): mc, wb:<field>, joint:<name>, gripper:<side>, estop:<arm>. `text` is the line the health row has
always shown ("motion control 7 msg", "left_arm_error=5", "<joint> error 65367", "left gripper error 3").

Kinds and what clears them (fault_clear.py): "mc" -> clear_motion_control_error; "joint", "gripper", "body" ->
clear_hal_error; "estop" -> nothing in software: the e-stop is released by a person (the CAUSE, not a latch).

FakeVendor: the robot's faults on the Mac (no GDK). One small JSON file shared by feed.py --fake (which reports them)
and fault_clear.py --fake (which clears them), so the fake console injects a fault and clears it the way the robot
would: a fault starts at `at`, its cause lasts `dur` s (None: a trip, the cause is gone at once), and it stays latched
until a clear of its kind runs AFTER its cause is gone. An e-stop is never latched: it reads only while it is pressed.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
from typing import Any, Dict, Iterable, List, Optional

ESTOP_ARMS = ("left_arm", "right_arm")
END_SIDES = ("left_end_state", "right_end_state")
KINDS = ("mc", "joint", "gripper", "body", "estop")
HAL_KINDS = ("joint", "gripper", "body")  # what clear_hal_error() resets (head / waist / arm / chassis motors)
MC_KINDS = ("mc",)  # what clear_motion_control_error() resets (the arm force-control layer)
CAUSE_KINDS = ("estop",)  # not cleared by software: a person releases it


def fault(fid: str, kind: str, code: int, text: str) -> Dict[str, Any]:
    return {"id": fid, "kind": kind, "code": int(code or 0), "text": text}


def kind_of(fid: str) -> str:
    """The kind from an id (what a fake schedule names)."""
    head = fid.split(":", 1)[0]
    return {"mc": "mc", "wb": "body", "joint": "joint", "gripper": "gripper", "estop": "estop"}.get(head, "body")


def text_of(fid: str, code: int, msg: str = "") -> str:
    """The health row's words for a fault (the same words feed.py always sent)."""
    head, _, name = fid.partition(":")
    if head == "mc":  # (the vendor's fault table writes these in hex: 0x0103040000000002 = external collision)
        return f"motion control {int(code):#x} {msg}".strip()
    if head == "wb":
        return f"{name}={code}"
    if head == "joint":  # (decimal as the GDK gives it, hex as the vendor's tables and our notes write it: 0xFF57)
        return f"{name} error {int(code)} ({int(code):#X})".replace("0X", "0x")
    if head == "gripper":
        return f"{name} gripper error {code}"
    if head == "estop":
        return name.replace("_", " ") + " e-stop"
    return f"{fid} {code}"


def read(mc, whole_body: Optional[Dict[str, Any]], joint_rows: Iterable[Dict[str, Any]] = (),
         end_states: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    code = int(getattr(mc, "error_code", 0) or 0) if mc is not None else 0
    if code:
        msg = str(getattr(mc, "error_msg", "") or "")
        out.append(fault("mc", "mc", code, text_of("mc", code, msg)))
    wb = whole_body or {}
    for k, v in wb.items():
        if k.endswith("_error") and v:
            out.append(fault(f"wb:{k}", "body", int(v) if isinstance(v, (int, float)) else 1, text_of(f"wb:{k}", v)))
    for row in joint_rows or ():
        c = row.get("error_code")
        if c:
            out.append(fault(f"joint:{row['name']}", "joint", c, text_of(f"joint:{row['name']}", c)))
    for e in END_SIDES:
        side = e[:-len("_end_state")]
        for s in ((end_states or {}).get(e) or {}).get("end_states", ()):
            if s.get("err_code"):
                out.append(fault(f"gripper:{side}", "gripper", s["err_code"], text_of(f"gripper:{side}", s["err_code"])))
                break
    for arm in ESTOP_ARMS:
        if wb.get(f"{arm}_estop"):
            out.append(fault(f"estop:{arm}", "estop", 1, text_of(f"estop:{arm}", 1)))
    return out


def errors_of(faults: List[Dict[str, Any]]) -> List[str]:
    """The health message's old `errors` strings (every fault but the e-stops, which have their own field)."""
    return [f["text"] for f in faults if f["kind"] != "estop"]


def estops_of(faults: List[Dict[str, Any]]) -> Dict[str, bool]:
    ids = {f["id"] for f in faults}
    return {arm: f"estop:{arm}" in ids for arm in ESTOP_ARMS}


# ---------------------------------------------------------------- the fake robot's faults (the Mac, the UI check)
FAKE_FILE_ENV = "ROPLAY_FAKE_VENDOR"  # the shared state file; default: in the gate dir (one per fake console)
FAKE_SCHEDULE_ENV = "ROPLAY_FAKE_FAULT"
SPEC_RX = re.compile(r"^(?P<id>[a-z]+(?::[\w.-]+)?)(?:=(?P<code>0x[0-9a-fA-F]+|\d+))?@(?P<at>[\d.]+)(?:\+(?P<dur>[\d.]+))?$")


def fake_file() -> str:
    d = os.environ.get("ROPLAY_GATE_DIR") or tempfile.gettempdir()
    return os.environ.get(FAKE_FILE_ENV) or os.path.join(d, "fake_vendor.json")


def parse_schedule(spec: str, t0: float) -> List[Dict[str, Any]]:
    """"<id>[=<code>]@<start s>[+<cause s>]", comma separated, starts relative to t0. Example (the 12-12 idle trip):
    "estop:left_arm@2+6,joint:idx21_arm_l_joint1=0xFF57@2,mc=0x0103040000000002@2". A bad item raises ValueError."""
    out = []
    for item in (x.strip() for x in (spec or "").split(",")):
        if not item:
            continue
        m = SPEC_RX.match(item)
        if not m:
            raise ValueError(f"fake fault {item!r}: want <id>[=<code>]@<start s>[+<cause s>]")
        code = m["code"]
        out.append({"id": m["id"], "code": int(code, 0) if code else 1, "at": t0 + float(m["at"]),
                    "dur": float(m["dur"]) if m["dur"] else None})
    return out


class FakeVendor:
    """The fake robot's faults and its contact detection config, in one small JSON file (see the module doc)."""

    def __init__(self, path: Optional[str] = None):
        self.path = path or fake_file()

    def load(self) -> Dict[str, Any]:
        try:
            with open(self.path) as f:
                s = json.load(f)
            return s if isinstance(s, dict) else {}
        except (OSError, ValueError):
            return {}

    def save(self, s: Dict[str, Any]) -> None:
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(s, f)
        os.replace(tmp, self.path)

    def add(self, items: List[Dict[str, Any]]) -> None:
        s = self.load()
        s["faults"] = list(s.get("faults") or []) + list(items)
        self.save(s)

    def clear(self, kinds: Iterable[str], now: Optional[float] = None) -> None:
        """A clear request (fault_clear --fake): every latched fault of these kinds whose cause is gone ends."""
        s = self.load()
        cl = dict(s.get("cleared") or {})
        for k in kinds:
            cl[k] = time.time() if now is None else now
        s["cleared"] = cl
        self.save(s)

    def set_contact(self, cfg: Dict[str, Any]) -> None:
        s = self.load()
        s["contact"] = dict(cfg)
        self.save(s)

    def contact(self) -> Optional[Dict[str, Any]]:
        c = self.load().get("contact")
        return dict(c) if isinstance(c, dict) else None

    def active(self, now: Optional[float] = None) -> List[Dict[str, Any]]:
        now = time.time() if now is None else now
        s = self.load()
        cleared = s.get("cleared") or {}
        out = []
        for f in s.get("faults") or ():
            at, dur = float(f.get("at", 0)), f.get("dur")
            if now < at:
                continue
            kind = kind_of(f["id"])
            cause_end = at + float(dur) if dur is not None else at
            if now < cause_end:  # the cause is still there (an e-stop held, a joint still over its limit)
                pass
            elif kind in CAUSE_KINDS:
                continue  # an e-stop reads only while pressed
            elif cleared.get(kind) is not None and float(cleared[kind]) >= cause_end:
                continue  # latched, and cleared after its cause went
            code = int(f.get("code") or 1)
            out.append(fault(f["id"], kind, code, f.get("text") or text_of(f["id"], code, "fake fault")))
        return out


# the fake console's `vendor_safety on | off` (the console's contact control runs this with --fake-feed): the same
# words and JSON as vendor_safety prints, so the console reads both the same way
FAKE_CONTACT_ON = {"enabled": True, "sensitivity": 2, "checkout_timeout_ms": 10}  # = vendor_safety on (MEDIUM, 10)
FAKE_CONTACT_OFF = {"enabled": False, "sensitivity": 3, "checkout_timeout_ms": 5}  # = after a boot


def main(argv=None) -> int:
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 2 or argv[0] != "fake-contact" or argv[1] not in ("on", "off"):
        print("usage: python -m roplay.runtime.g2.vendor_faults fake-contact on|off")
        return 2
    v = FakeVendor()
    v.set_contact(FAKE_CONTACT_ON if argv[1] == "on" else FAKE_CONTACT_OFF)
    print(json.dumps({"rc": 0, "read_back": v.contact()}))
    print("ON and read back" if argv[1] == "on" else "OFF and read back (as after a boot)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
