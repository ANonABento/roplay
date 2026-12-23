"""A4: talk to the table job (typed lines, the real decider): what the robot says and does.

    # twin (anywhere; the decider on 127.0.0.1:18090, e.g. an ssh tunnel to the Thor)
    python -m roplay.runtime.g2.talk_table "Put the can in the bin please." "Now the sock too."
    # on the Thor, the real arm: every pick rehearsed in a fresh twin first; gate open (console START)
    python -m roplay.runtime.g2.talk_table --real --scene data/robot/a1/liveN/scene.yaml "Bin the sock."

Each plain line is said once the robot is done with the last one; "@pick:lift Actually, not that one!" is said the moment the
robot is at that point of a move (a change of mind). Prints each turn (heard, said, tool -> status),
how fast a change of mind held the arm, where things ended up (twin) and the safety receipt (robot).
The arm goes back to its start pose at the end. Logged to $ROPLAY_DATA/a4/<time>.json.

On the robot, as in A1: an operator stop (PAUSE/STOP) or a safety violation holds the arm for the
human (`pick_place ... --recover` brings it home); a software error retreats it up, then home.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

DATA = Path(os.environ.get("ROPLAY_DATA", "/data/roplay"))


def _script(lines):
    """-> (the first part of the script, the plain lines said later, each once the robot is done).
    "@trigger text" lines go with the plain line before them (said mid-move)."""
    groups = []
    for ln in lines:
        if ln.startswith("@") and groups:
            trig, text = ln[1:].split(" ", 1)
            groups[-1].append((trig, text))
        else:
            groups.append([(0.0, ln)])
    return groups[0] if groups else [], groups[1:]


def _run(s, later):
    s.run(timeout=400.0)
    for g in later:  # the next line once the robot is idle (a number would fire mid-move)
        now = s.skills.now()
        s.customer.script = list(s.customer.script) + [(now if t == 0.0 else t, x) for t, x in g]
        s.run(timeout=now + 400.0)
    return s.turns


def _turns(turns):
    out = []
    for tn in turns:
        out.append({"heard": tn.heard, "interruptions": tn.interruptions,
                    "steps": [{"say": st.decision.say, "tool": st.decision.tool, "args": st.decision.args,
                               **({"status": st.receipt.status, "result": st.receipt.say} if st.receipt else {})}
                              for st in tn.steps]})
    return out


def _print(turns, s):
    for tn in turns:
        print(f"\n> {tn['heard']}")
        for st in tn["steps"]:
            if st["say"]:
                print(f"  says: {st['say']}")
            if st.get("status"):
                args = ", ".join(f"{k}={v}" for k, v in st["args"].items())
                print(f"  does: {st['tool']}({args}) -> {st['status']}: {st['result'][:140]}")
        if tn["interruptions"]:
            print(f"  (heard mid-turn: {tn['interruptions']})")
    if s.reflex.held:
        print(f"\nheld for a change of mind: {[round(x, 3) for x in s.hold_latencies()]} s")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lines", nargs="+")
    ap.add_argument("--scene", default="data/robot/a4/demo_table.yaml")
    ap.add_argument("--persona", default="rookie")
    ap.add_argument("--url", default="http://127.0.0.1:18090/v1/chat/completions")
    ap.add_argument("--real", action="store_true", help="on the Thor: the real arm (each pick rehearsed first)")
    args = ap.parse_args(argv)

    from roplay.orchestrator.decider import OpenAIDecider
    from roplay.orchestrator.table_job import table_session
    from roplay.sim.rehearse import _home, recover
    from roplay.sim.tabletop import load, to_scene
    from roplay.voice.brain_link import EDGELLM_EXTRA

    from roplay.paths import repo_path

    meas = load(repo_path(args.scene))  # a relative --scene is the checkout's (roplay.paths), whatever the cwd
    dec = OpenAIDecider(url=args.url, model="local", extra=EDGELLM_EXTRA, timeout=60)
    script, later = _script(args.lines)
    log = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "scene": meas.model_dump(), "persona": args.persona,
           "lines": args.lines, "real": args.real}
    t0 = time.time()

    if not args.real:
        s = table_session(meas, args.persona, script, decider=dec)
        arms = [j for a in s.robot.profile.arms.values() for j in a.joints]
        home = dict(zip(arms, s.robot.joint_positions(arms), strict=True))
        turns = _turns(_run(s, later))
        _home(s.robot, s.skills, home, log)
        log["turns"] = turns
        _print(turns, s)
        b = meas.bin
        where = {}
        for it in meas.items:
            p = s.robot.d.body(it.name).xpos
            held = s.skills.held is not None and s.skills.held.item == it.name
            inside = abs(p[0] - b.x) < b.size[0] / 2 and abs(p[1] - b.y) < b.size[1] / 2 and p[2] < b.z + b.size[2]
            where[it.name] = "in the hand" if held else "in the bin" if inside else \
                "on the table" if p[2] > meas.table.height else "on the floor"
        log["where"] = where
        print(f"\nwall {time.time() - t0:.0f} s, twin {s.skills.now():.0f} s, home {log.get('home_ok')}")
        for k, v in where.items():
            print(f"  {k}: {v}")
        _save(log)
        return 0

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from g2common import gdk  # noqa: E402  (the vendor GDK: only on the Thor)
    from motion_gate import MotionStopped  # noqa: E402
    from real_g2 import RealG2  # noqa: E402

    from roplay.robot.safety import SafetyViolation
    from roplay.runtime.g2.pick_place import HOME_FILE, _receipt_line

    with gdk() as g:
        robot = RealG2(g.Robot(), to_scene(meas))
        if (st := robot.gate.state()) is not None:
            print(f"[real] the motion gate is closed ({st[0]}: {st[1]}): open it (console START) first", flush=True)
            return 1
        home = dict(zip(robot.arm_joints, robot.joint_positions(robot.arm_joints), strict=True))
        try:
            HOME_FILE.parent.mkdir(parents=True, exist_ok=True)
            HOME_FILE.write_text(json.dumps(home))  # for pick_place --recover
        except OSError:
            pass
        s = table_session(meas, args.persona, script, decider=dec, robot=robot)
        out: dict = {}
        try:
            _run(s, later)
            _home(robot, s.skills, home, out)
        except (MotionStopped, SafetyViolation) as e:
            out.update(why=f"{type(e).__name__}: {e}", held_for_operator=True)
            print("[real] stopped: the arm holds where it is; pick_place ... --recover brings it home", flush=True)
        except Exception as e:  # noqa: BLE001 -- a bug or a GDK error: retreat up, then home
            out["why"] = f"{type(e).__name__}: {e}"
            print(f"[real] error ({type(e).__name__}: {e}): retreating up, then home", flush=True)
            recover(robot, s.skills, home, out)
        turns = _turns(s.turns)
        out["safety"] = robot.receipt()
        log.update(turns=turns, rehearsals=s.skills.rehearsals, real_out=out, wall_s=round(time.time() - t0, 1),
                   robot_log=[dict(t=round(e.t, 2), kind=e.kind, **e.data) for e in robot.log
                              if e.kind in ("grasp_pose", "grasp_steps", "dropped", "end_effector", "interrupted",
                                            "safety_violation", "rehearsal")])  # what the gripper did, per try
        _print(turns, s)
        print(f"\n[real] {time.time() - t0:.0f} s, home {out.get('home_ok')}; {len(s.skills.rehearsals)} rehearsals "
              f"({sum(r['ok'] for r in s.skills.rehearsals)} passed)", flush=True)
        print(f"[safety] {_receipt_line(out['safety'])}", flush=True)
        _save(log)
        return 0 if out.get("home_ok") else 1


def _save(log) -> None:
    out = DATA / "a4"
    try:
        out.mkdir(parents=True, exist_ok=True)
        p = out / f"{time.strftime('%Y%m%d_%H%M%S')}_{'real' if log['real'] else 'twin'}.json"
        p.write_text(json.dumps(log, indent=1, default=str))
        print(f"[log] {p}", flush=True)
    except OSError as e:
        print(f"[log] not saved: {e}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
