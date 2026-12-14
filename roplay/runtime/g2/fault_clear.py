"""The guided Clear fault (plan console_redesign_1213 M4, g7; user 12-13 Q17): two clears, each read back. ON the Thor.

    source ~/app/env.sh ~/app && cd <repo> && python3 -m roplay.runtime.g2.fault_clear      # what the console runs
    python -m roplay.runtime.g2.fault_clear --fake                                          # the fake console (Mac)

12-12: the vendor stopped both arms while idle (left j1/j2 drive faults 0xFF57/0xFF22); what fixed it over ssh was
`clear_hal_error()` then `clear_motion_control_error()` (docs/roadmap.md; the order from agibot_self_answers_1208 A2:
the HAL clear is asynchronous, wait, read back). This runs exactly that, and NOTHING MOVES: the robot stays where the
fault left it, the gate stays at STOP, and RESET is still the operator's own next step.

Interlocks, checked here (the console checks them first too, and refuses with the fix -- this is the second wall):
1. our gate is at STOP (a clear while a task may move could let that task carry on the moment the error goes);
2. no process holds our one-mover lock (a stream could still be alive); this process then takes the lock for the
   clear, so nothing else can start moving meanwhile (the console's RESET / DRIVE / a session all need it);
3. the cause is gone: no arm e-stop reads pressed (a clear under a held e-stop clears nothing).
Between the steps the gate is read again: it must still be at STOP.

Steps (one `STEP {json}` line each; the last line is `RESULT {json}`):
    check     the interlocks, and what the robot reports before (vendor_faults.read)
    hal       clear_hal_error()                         (head / waist / arm / chassis motors: joint, gripper, *_error)
    hal_read  wait HAL_SETTLE_S, read back
    mc        clear_motion_control_error()              (the arm force-control layer: the motion control's error code)
              -- skipped when the read-back shows no motion-control error
    mc_read   wait MC_SETTLE_S, read back
    payload   the vendor payload back to 0 kg (only when ROPLAY_PICK_TRIP=payload, as `vendor_safety clear` does)
RESULT {ok, refused?, why, before, left, rc_hal, rc_mc}: ok = the robot reports no fault after the clear.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional

try:  # standalone on the Thor (run from this directory) or imported as roplay.runtime.g2.fault_clear
    import vendor_faults as VF
except ImportError:
    from roplay.runtime.g2 import vendor_faults as VF

HERE = os.path.dirname(os.path.abspath(__file__))
HAL_SETTLE_S = 1.0  # the HAL clear is asynchronous (GDK §33: "wait ~0.5 s"; the 12-08 recipe waits 1 s)
MC_SETTLE_S = 0.5  # as vendor_safety clear
STEP_LABELS = {"check": "Interlocks: gate at STOP, nothing holds the arm, e-stops released",
               "hal": "clear_hal_error()", "hal_read": "Read back after the HAL clear",
               "mc": "clear_motion_control_error()", "mc_read": "Read back after the motion-control clear",
               "payload": "Vendor payload back to 0 kg"}


def read_faults(robot) -> List[Dict[str, Any]]:
    """What the robot reports now (the same reader feed.py uses)."""
    js = robot.get_joint_states()
    return VF.read(robot.get_motion_control_status(), robot.get_whole_body_status(), (js or {}).get("states", ()),
                   robot.get_end_state())


def run_clear(robot, gate, say: Callable[[str], None] = print, sleep: Callable[[float], None] = time.sleep,
              reset_payload: Optional[Callable[[Any], Optional[str]]] = None) -> Dict[str, Any]:
    """The guided clear against `robot` (the GDK Robot, or a stub) and `gate` (motion_gate). Prints the steps."""

    def step(sid: str, state: str, detail: str = "", **kw) -> None:
        say("STEP " + json.dumps({"id": sid, "label": STEP_LABELS[sid], "state": state, "detail": detail,
                                  "at": round(time.time(), 3), **kw}))

    def refused(why: str, **kw) -> Dict[str, Any]:
        step("check", "fail", why)
        return {"ok": False, "refused": True, "why": why, **kw}

    def at_stop() -> bool:
        s = gate.state()
        return bool(s) and s[0] == "stop"

    step("check", "running")
    if not at_stop():
        return refused("the gate is not at STOP: press STOP first")
    if (who := gate.owner()) is not None:
        return refused(f"{who} holds the motion lock (a stream may still be alive): stop it first")
    try:
        gate.own_motion("fault_clear")
    except Exception as e:  # noqa: BLE001  (MotionOwned: someone took it between the probe and here)
        return refused(f"could not take the motion lock: {e}")
    try:
        before = read_faults(robot)
        held = [f["text"] for f in before if f["kind"] in VF.CAUSE_KINDS]
        if held:
            return refused(f"{', '.join(held)} pressed: release it first (the cause must be gone)", before=before)
        if not before:
            step("check", "ok", "the robot reports no fault: nothing to clear", read=before)
            return {"ok": True, "why": "nothing to clear", "before": [], "left": []}
        step("check", "ok", f"{len(before)} fault(s) to clear", read=before)

        step("hal", "running")
        rc_hal = robot.clear_hal_error()
        step("hal", "ok" if not rc_hal else "fail", f"rc {rc_hal}" + ("" if not rc_hal else ": the request was not sent"))
        sleep(HAL_SETTLE_S)
        mid = read_faults(robot)
        hal_left = [f for f in mid if f["kind"] in VF.HAL_KINDS]
        step("hal_read", "ok" if not hal_left else "fail",
             "no motor fault left" if not hal_left else "still set: " + "; ".join(f["text"] for f in hal_left), read=mid)
        if not at_stop():
            return {"ok": False, "why": "the gate left STOP during the clear: stopped here", "before": before, "left": mid}

        rc_mc = None
        if any(f["kind"] in VF.MC_KINDS for f in mid):
            step("mc", "running")
            rc_mc = robot.clear_motion_control_error()
            step("mc", "ok" if not rc_mc else "fail", f"rc {rc_mc}")
        else:
            step("mc", "skip", "the motion control reports no error")
        sleep(MC_SETTLE_S)
        after = read_faults(robot)
        mc_left = [f for f in after if f["kind"] in VF.MC_KINDS]
        step("mc_read", "ok" if not after else "fail",
             "the robot reports no fault" if not after else "still set: " + "; ".join(f["text"] for f in after), read=after)
        if mc_left:
            say(f"motion control still in error after its clear: {mc_left[0]['text']}")
        if reset_payload is not None:
            try:
                did = reset_payload(robot)
            except Exception as e:  # noqa: BLE001  (never a reason to call the clear failed)
                did = f"failed: {e!r}"
            step("payload", "skip" if did is None else "fail" if str(did).startswith("failed") else "ok",
                 "the payload trip is off (ROPLAY_PICK_TRIP)" if did is None else str(did))
        ok = not after
        return {"ok": ok, "why": "cleared: RESET (hold R) before anything moves" if ok
                else "NOT cleared: " + "; ".join(f["text"] for f in after) + " (is the cause still there?)",
                "before": before, "left": after, "rc_hal": rc_hal, "rc_mc": rc_mc}
    finally:
        gate.release_motion()


# ---------------------------------------------------------------- the fake robot (the Mac): vendor_faults.FakeVendor
class FakeRobot:
    """The vendor calls fault_clear makes, answered from the fake console's shared fault file."""

    def __init__(self, vendor: Optional[VF.FakeVendor] = None):
        self.v = vendor or VF.FakeVendor()

    def _by(self, kind: str) -> List[Dict[str, Any]]:
        return [f for f in self.v.active() if f["kind"] == kind]

    def get_motion_control_status(self):
        import types

        mc = self._by("mc")
        return types.SimpleNamespace(error_code=mc[0]["code"] if mc else 0, error_msg="fake fault" if mc else "")

    def get_whole_body_status(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {f"{arm}_estop": False for arm in VF.ESTOP_ARMS}
        for f in self.v.active():
            if f["kind"] == "estop":
                out[f["id"].split(":", 1)[1] + "_estop"] = True
            elif f["kind"] == "body":
                out[f["id"].split(":", 1)[1]] = f["code"]
        return out

    def get_joint_states(self) -> Dict[str, Any]:
        return {"states": [{"name": f["id"].split(":", 1)[1], "error_code": f["code"]} for f in self._by("joint")]}

    def get_end_state(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {e: {"end_states": []} for e in VF.END_SIDES}
        for f in self._by("gripper"):
            out[f["id"].split(":", 1)[1] + "_end_state"]["end_states"].append({"err_code": f["code"]})
        return out

    def clear_hal_error(self) -> int:
        self.v.clear(VF.HAL_KINDS)
        return 0

    def clear_motion_control_error(self) -> int:
        self.v.clear(VF.MC_KINDS)
        return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fake", action="store_true", help="no GDK: the fake console's injected faults (vendor_faults)")
    a = ap.parse_args(argv)
    say = lambda s: print(s, flush=True)  # noqa: E731  (each step reaches the console as it happens)
    if a.fake:
        from roplay.runtime.g2 import motion_gate

        res = run_clear(FakeRobot(), motion_gate, say=say, sleep=lambda s: time.sleep(min(s, 0.3)))
    else:
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        from g2common import gdk  # noqa: E402  (the vendor GDK: only on the Thor)
        import motion_gate  # noqa: E402

        with gdk() as g:
            from roplay.runtime.g2 import pick_guard

            res = run_clear(g.Robot(), motion_gate, say=say,
                            reset_payload=lambda robot: pick_guard.reset_payload(robot, log=print, gdk_module=g))
    print("RESULT " + json.dumps(res, default=str), flush=True)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
