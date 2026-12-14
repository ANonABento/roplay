"""Grip trials on the real robot: look -> pick -> lift and hold -> put it back where it was -> home, again and again.

Runs ON the Thor (brain venv, GDK env). Each try is an ordinary `pick_place --real` run (fresh eyes look,
rehearsal in the twin, the real run inside the rehearsed tube, every gate and the dead-man as always) with two
switches set for the child process only:

    ROPLAY_PICK_THEN=put_back   the item goes back down where it was picked from (roplay.sim.rehearse.pick_then),
                                so the table resets itself and the next try needs no one
    ROPLAY_STALL_MISS=log       a stall narrower than the model's expected reading is logged, not let go
                                (roplay.motion.grab.stall_miss_log_only): the lift says whether it held
    ROPLAY_HOLD_CHECK=log       after the lift, a reading at the close command is logged, not called empty
                                (roplay.motion.grab.hold_check_log_only): a held item isn't let go on that rule

Every try is one row in $ROPLAY_DATA/grip_trials/<stamp>/trials.jsonl: the phrase, the item and its fitted
size, the grip, the stall (expected vs got), the finger reading at the top of the lift (before and after a 1 s
hold), whether it was set down, and why it ended. These are the labels the twin's hold model and the miss check
are fitted to (docs/research/grip_trials_1213.md).

    B=/data/roplay/brain-venv/bin/python; source ~/app/env.sh ~/app; cd ~/roplay_git
    $B -u scripts/grip_trials.py --phrases "the can,the cube,the bottle" --n 30

The loop stops (and leaves the arm where it is) on: an operator STOP / the gate closed, a safety violation, a
contact trip, a run that didn't get home or still holds the item, 5 failed real runs in a row, or no phrase left
that the eyes can find. A missing dead-man (console closed) pauses it for up to --deadman-wait s, then stops.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "roplay" / "runtime" / "g2"))

DATA = Path(os.environ.get("ROPLAY_DATA", "/data/roplay"))
STOP_FILE = DATA / "grip_trials" / "STOP"
LOST_FRACTION = 0.5  # as SimSkills: a reading under half the item's width = closed past it, the hand is empty


def _newest_log(since: float):
    a1 = DATA / "a1"
    logs = [p for p in a1.glob("*.json") if not p.name.endswith((".gate.json", ".traj.json"))
            and p.name != "last_home.json" and p.stat().st_mtime >= since - 1]
    return max(logs, key=lambda p: p.stat().st_mtime) if logs else None


def _row(log: dict) -> dict:
    """One try's labels from its pick_place log."""
    reh, real = log.get("rehearsal") or {}, log.get("real") or {}
    pick = (real.get("pick") or {})
    pdata = pick.get("data") or {}
    item = next((i for i in (log.get("scene") or {}).get("items", []) if i.get("name") == log.get("item")), {})
    errs = pdata.get("tcp_err_m") or {}
    top = real.get("held_at_top")
    drop = real.get("drop") or {}
    held = None
    if top and "reading_m" in top:
        held = min(top["reading_m"], top["reading_after_m"]) >= LOST_FRACTION * top["width_m"]
    if pick.get("status") and pick.get("status") != "done":
        stage = "pick"
    elif drop and drop.get("status") != "done":
        stage = "put_back"
    else:
        stage = None
    safety = real.get("safety") or {}
    return {
        "item": log.get("item"), "kind": item.get("kind"), "shape": item.get("shape"), "dims": item.get("dims"),
        "rehearsal_ok": reh.get("ok"), "rehearsal_why": None if reh.get("ok") else str(reh.get("why"))[:200],
        "grip": real.get("grip") or (((reh.get("pick") or {}).get("data") or {}).get("grip")),
        "real": bool(real), "real_ok": real.get("ok"), "why": str(real.get("why") or log.get("error") or "")[:240],
        "failed_at": stage,
        "stall_expected_m": pdata.get("stall_expected_m"), "stall_off_m": errs.get("stall_off"),
        "stall_let_go": "stall_miss" in errs,  # (the miss check let go: ROPLAY_STALL_MISS=log wasn't in force)
        "held_at_top": top, "held": held, "set_down": drop.get("status") == "done" if drop else None,
        "home_ok": real.get("home_ok"), "wall_s": real.get("wall_s"),
        "violations": safety.get("violations"), "stops": safety.get("stops"),
        "trip": "ContactTrip" in json.dumps(real.get("why") or "") or "bumped" in json.dumps(real),
        "log": log.get("_path"),
    }


TUBE_ONLY = "left the rehearsed path"
MAX_RECOVERS = 3
GRIPPER_OPEN_RAD = -0.70  # the right gripper's reading at/past this (open is -0.785): the hand is empty


def _gripper_open(arm: str = "right") -> bool:
    """The gripper's own reading, in a child process (the GDK can abort on exit): open = nothing in the hand."""
    code = ("import sys; sys.path.insert(0, 'roplay/runtime/g2'); from g2common import gdk\n"
            "with gdk() as g:\n"
            f"    es = g.Robot().get_end_state()['{arm}_end_state']['end_states']\n"
            "    print('POS', es[0]['position'])\n")
    try:
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60).stdout
        pos = float(next(l for l in out.splitlines() if l.startswith("POS")).split()[1])
    except Exception:  # noqa: BLE001 -- unknown = not provably empty
        return False
    return pos <= GRIPPER_OPEN_RAD


AFTER_RELEASE = ("place:rise", "place:retreat", "at return", "discard:rise", "discard:retreat")


def _vendor_clear() -> bool:
    """The vendor's motion control out of STOP with no error (read in a child process)."""
    try:
        out = subprocess.run([sys.executable, "-m", "roplay.runtime.g2.vendor_safety", "show"], cwd=ROOT,
                             capture_output=True, text=True, timeout=60).stdout
        mc = json.loads(next(l for l in out.splitlines() if l.startswith("{")))["motion_control"]
        return mc["mode"] != 0 and not mc["error_code"]
    except Exception:  # noqa: BLE001 -- unknown = not clear
        return False


def _trip_after_release(row: dict) -> bool:
    """A contact trip once the item was let go (the empty hand rising or going home): the user's standing OK (12-14) to
    reset the gate and recover when the hand is empty and the vendor already out of STOP."""
    why = str(row.get("why") or "")
    return bool(row.get("trip")) and "ContactTrip" in why and any(a in why for a in AFTER_RELEASE)


def _recoverable(row: dict) -> bool:
    """A stop the loop may undo itself: only the tube (the real run went where the twin never did -- after a real slip
    the twin didn't have, the empty hand's way home), nothing else stopped or tripped, the robot healthy."""
    v = row.get("violations") or []
    return bool(v) and all(TUBE_ONLY in str(x) for x in v) and not row.get("stops") and not row.get("trip")


def _recover(scene: str, item: str, arm: str, fo) -> bool:
    """pick_place --recover: the way home rehearsed in a twin of the robot as it is now, then run (or nothing moves)."""
    cmd = [sys.executable, "-u", "-m", "roplay.runtime.g2.pick_place", scene, item, "--recover", "--arms", arm]
    try:
        rc = subprocess.run(cmd, cwd=ROOT, stdout=fo, stderr=subprocess.STDOUT, timeout=300).returncode
    except subprocess.TimeoutExpired:
        return False
    return rc == 0


BACK_TOL_M = 0.05  # the verify look finds the item within this of where it was picked: it came back down there


def _item_xy(scene: str, oid: str):
    import yaml

    try:
        items = yaml.safe_load(Path(scene).read_text()).get("items", [])
        it = next(i for i in items if i.get("name") == oid)
        return float(it["x"]), float(it["y"])
    except Exception:  # noqa: BLE001
        return None


def _verify(pending: dict, look) -> dict:
    """The label from the eyes: after the put-back, is the item back where it was picked (a held item comes back down
    there; a dropped one falls, tips or rolls; one pushed off the table isn't found)?"""
    v = {"verify_of": pending["k"], "phrase": pending["phrase"], "look": look.kind, "t": time.strftime("%H:%M:%S")}
    xy = _item_xy(look.scene, look.chosen) if look.ok else None
    if xy is None or pending.get("xy") is None:
        v.update(back=False if not look.ok else None, why=look.why or look.kind)
        return v
    d = ((xy[0] - pending["xy"][0]) ** 2 + (xy[1] - pending["xy"][1]) ** 2) ** 0.5
    v.update(back=d <= BACK_TOL_M, moved_m=round(d, 3), now_xy=[round(c, 3) for c in xy])
    return v


LIFT_BAND_M = 0.08  # the left-behind column's top over the table (the pick lifts PICK_LIFT_M; its bottom is above this)


def _left_behind(row: dict, scene: str, oid: str) -> dict | None:
    """The in-the-air label: at the top of the lift, does the head depth frame still show the item standing on its spot
    (roplay.perception.left_behind, in a child process: never in the run that held it)? None when there's no frame."""
    import yaml

    top = row.get("held_at_top") or {}
    jpg = top.get("head_jpg")
    if not jpg or not os.path.exists(jpg[:-4] + ".npz"):
        return None
    try:
        sc = yaml.safe_load(Path(scene).read_text())
        it = next(i for i in sc.get("items", []) if i.get("name") == oid)
        d = it["dims"]
        r = float(d[0]) if it.get("shape") == "cylinder" else 0.5 * max(float(d[0]), float(d[1]))
        tz = float(sc["table"]["height"])
        cmd = [sys.executable, "-m", "roplay.perception.left_behind", jpg[:-4] + ".npz", "--x", str(it["x"]), "--y",
               str(it["y"]), "--radius", str(r), "--table-z", str(tz), "--lift", str(LIFT_BAND_M)]
        out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120).stdout
        return json.loads(out.strip().splitlines()[-1])
    except Exception as e:  # noqa: BLE001 -- a label
        return {"error": f"{type(e).__name__}: {e}"}


def _stop_reason(row: dict, rc: int) -> str | None:
    if row.get("violations"):
        return f"safety violation: {row['violations']}"
    if row.get("stops"):
        return f"stopped: {row['stops']}"
    if row.get("trip"):
        return "contact trip"
    if row.get("real") and row.get("home_ok") is False:
        return "the arm didn't get home"
    if row.get("real") and row.get("failed_at") == "put_back" and row.get("held"):
        return "the put-back failed with the item still in the hand"
    if rc == 130:
        return "interrupted"
    return None


def pending_phrase_gone(live, pending) -> bool:
    return pending is not None and pending["phrase"] not in live


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phrases", required=True, help="comma-separated: what to ask the eyes for, in rotation")
    ap.add_argument("--n", type=int, default=20, help="tries (real runs and refusals both count)")
    ap.add_argument("--arms", default="right")
    ap.add_argument("--timeout", type=float, default=420.0, help="s per pick_place run")
    ap.add_argument("--deadman-wait", type=float, default=600.0)
    ap.add_argument("--dry", action="store_true", help="look + rehearse only (pick_place without --real)")
    ap.add_argument("--per-item", type=int, default=3, help="tries in a row on one item (each look checks the last)")
    ap.add_argument("--side-tilt-max", type=float, default=None,
                    help="ROPLAY_SIDE_TILT_MAX (deg): side grips steeper than this aren't sampled (a probe)")
    ap.add_argument("--stop-on-drop", action="store_true",
                    help="stop when the check look finds the item off its spot (an A/B on one item: reset it first)")
    ap.add_argument("--payload", action="store_true",
                    help="ROPLAY_PICK_TRIP=payload: the held item's estimated mass is bound as the GDK payload during the "
                         "carry (0 kg after), so the vendor's contact detection doesn't read a full can as a collision")
    ap.add_argument("--checks-on", action="store_true",
                    help="the miss and hold checks as a pick runs them (no ROPLAY_STALL_MISS / HOLD_CHECK=log): to try "
                         "the 12-14 refit (miss vs the item's own width, the effort squeeze's shut-or-not hold)")
    args = ap.parse_args(argv)

    import motion_gate
    from roplay.runtime.g2.eyes_look import EyesProcess

    phrases = [p.strip() for p in args.phrases.split(",") if p.strip()]
    misses = {p: 0 for p in phrases}
    out_dir = DATA / "grip_trials" / time.strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_f = out_dir / "trials.jsonl"
    env = dict(os.environ, ROPLAY_PICK_THEN="put_back")
    if not args.checks_on:
        env.update(ROPLAY_STALL_MISS="log", ROPLAY_HOLD_CHECK="log")
    if args.payload:
        env["ROPLAY_PICK_TRIP"] = "payload"
    if args.side_tilt_max is not None:
        env["ROPLAY_SIDE_TILT_MAX"] = str(args.side_tilt_max)
    eyes = EyesProcess()
    fails_in_row, k, stop, recovers, pending, block, in_block = 0, 0, None, 0, None, 0, 0

    def write(rec: dict) -> None:
        with open(rows_f, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def verify_with(look) -> None:
        nonlocal pending, stop
        if pending is not None:
            v = _verify(pending, look)
            write(v)
            print(f"[trials] verify {v['verify_of']} {v['phrase']!r}: back {v.get('back')} "
                  f"moved {v.get('moved_m')} ({v.get('why', '')})", flush=True)
            if args.stop_on_drop and v.get("back") is False:
                stop = stop or f"{v['phrase']} isn't back on its spot (try {v['verify_of']}): reset it"
            pending = None
    print(f"[trials] {args.n} tries of {phrases} -> {rows_f}", flush=True)
    while k < args.n and stop is None:
        live = [p for p in phrases if misses[p] < 2]
        if not live:
            stop = "no phrase left that the eyes find"
            break
        if in_block >= args.per_item or pending_phrase_gone(live, pending):
            block, in_block = block + 1, 0
        phrase = live[block % len(live)]
        if pending is not None and pending["phrase"] != phrase:  # the last try's item: its own check look first
            verify_with(eyes.look(pending["phrase"]))
        if STOP_FILE.exists():  # a clean stop between tries: `touch $ROPLAY_DATA/grip_trials/STOP`
            STOP_FILE.unlink()
            stop = "STOP file"
            break
        if (st := motion_gate.state()) is not None:
            stop = f"gate closed ({st[0]}: {st[1]})"
            break
        t_wait = time.time()
        while (why := motion_gate.deadman()) and not args.dry:
            if time.time() - t_wait > args.deadman_wait:
                stop = f"no dead-man for {args.deadman_wait:.0f} s: {why}"
                break
            print(f"[trials] waiting for the dead-man (console START): {why}", flush=True)
            time.sleep(15)
        if stop:
            break
        t0 = time.time()
        look = eyes.look(phrase)
        verify_with(look)  # (the same item: this look is also the last try's check)
        if stop:
            break
        in_block += 1
        row: dict = {"k": k, "t": time.strftime("%H:%M:%S"), "phrase": phrase, "look": look.kind,
                     "look_s": round(look.secs, 1)}
        if not look.ok:
            misses[phrase] += 1
            row["why"] = look.why or look.say or look.kind
            print(f"[trials] {k} {phrase!r}: look {look.kind} ({row['why']})", flush=True)
        else:
            misses[phrase] = 0
            cmd = [sys.executable, "-u", "-m", "roplay.runtime.g2.pick_place", look.scene, look.chosen,
                   "--arms", args.arms] + ([] if args.dry else ["--real"])
            t_run = time.time()
            with open(out_dir / f"{k:03d}_{look.chosen}.out", "w") as fo:
                try:
                    rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fo, stderr=subprocess.STDOUT,
                                        timeout=args.timeout).returncode
                except subprocess.TimeoutExpired:
                    rc = -9
            lp = _newest_log(t_run)
            log = json.loads(lp.read_text()) if lp else {}
            log["_path"] = str(lp) if lp else None
            row.update(_row(log), rc=rc)
            if rc == -9:
                stop = "pick_place timed out"
            stop = stop or _stop_reason(row, rc)
            if stop and _trip_after_release(row) and recovers < MAX_RECOVERS and not args.dry:
                empty, clear = _gripper_open(args.arms if args.arms in ("left", "right") else "right"), _vendor_clear()
                ok = False
                if empty and clear:
                    motion_gate.rearm()  # (our latch only: the vendor is already out of STOP)
                    with open(out_dir / f"{k:03d}_recover.out", "w") as fo:
                        ok = _recover(look.scene, look.chosen, args.arms, fo)
                row["recovered"] = bool(ok)
                print(f"[trials] {k}: {stop} after the release; hand empty {empty}, vendor clear {clear}: recover "
                      f"{'home' if ok else 'NOT DONE'}", flush=True)
                if ok:
                    recovers += 1
                    stop = None
            elif stop and _recoverable(row) and recovers < MAX_RECOVERS and not args.dry:
                empty = _gripper_open(args.arms if args.arms in ("left", "right") else "right")
                with open(out_dir / f"{k:03d}_recover.out", "w") as fo:
                    ok = empty and motion_gate.state() is None and _recover(look.scene, look.chosen, args.arms, fo)
                row["recovered"] = bool(ok)
                print(f"[trials] {k}: {stop}; hand empty {empty}: recover {'home' if ok else 'FAILED'}", flush=True)
                if ok:
                    recovers += 1
                    stop = None
            if row.get("held_at_top"):
                row["left_behind"] = _left_behind(row, look.scene, look.chosen)
            if row.get("real"):  # the next look of this item checks it (BACK_TOL_M)
                pending = {"k": k, "phrase": phrase, "xy": _item_xy(look.scene, look.chosen)}
            if row["real"] and not row.get("real_ok"):
                fails_in_row += 1
            elif row["real"]:
                fails_in_row = 0
            if fails_in_row >= 5:
                stop = stop or "5 failed real runs in a row"
            print(f"[trials] {k} {phrase!r} {row['item']} ({row['kind']}): rehearsal {row['rehearsal_ok']} "
                  f"real {row['real_ok']} held {row['held']} set_down {row['set_down']} stall_off "
                  f"{row['stall_off_m']} left_behind {(row.get('left_behind') or {}).get('points')} | "
                  f"{row['why'][:120]}", flush=True)
        row["try_s"] = round(time.time() - t0, 1)
        write(row)
        k += 1
    if pending is not None and (stop is None or "STOP" in stop or "phrase" in stop) and not args.dry:
        verify_with(eyes.look(pending["phrase"]))
    summary = {"tries": k, "stopped": stop, "rows": str(rows_f)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"[trials] done: {summary}", flush=True)
    return 0 if stop is None else 1


if __name__ == "__main__":
    sys.exit(main())
