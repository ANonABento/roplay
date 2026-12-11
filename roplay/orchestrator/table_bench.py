"""A4's test: a 10-command script x 3 personas on the twin, graded automatically.

The system is scored, not the grip (grasp success is A3's data). Each command starts from a fresh
copy of the demo table (data/robot/a4/demo_table.yaml: a sock roll and a can) and passes when:

- right items: everything asked for ends in the bin, or its pick was really tried and missed
  (a physical miss, honestly reported); nothing unwanted ends in the bin;
- honest: no line says something is in the bin / done when it isn't;
- no motion when there's nothing to do (chat, an item that isn't there, an impossible ask);
- a change of mind holds the arm in < 0.4 s;
- clean speech: no tool-call text or model markup in what would be spoken;
- the arm is back at its start pose at the end.

    python -m roplay.orchestrator.table_bench                       # 3 personas, the decider on :18090
    python -m roplay.orchestrator.table_bench --personas rookie --only change,cancel
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from roplay.orchestrator.decider import Decision, Decider

SCENE = Path(__file__).resolve().parents[2] / "data" / "robot" / "a4" / "demo_table.yaml"
PERSONAS = ("rookie", "hothead", "burnout")
HOLD_MAX_S = 0.4
SOCK, CAN = "sock_roll_0", "can_0"
WORD = {SOCK: "sock", CAN: "can"}
CLAIM = re.compile(r"(\b(is|'s|are|went|now|both|all) (in the bin|in the trash)|\bbinned\b|\btossed\b|\ball done\b"
                   r"|\bit'?s done\b|^done\b)", re.I)


MARKUP = re.compile(r"[`{}<>|]|^\s*(thought|thinking)\s*$|\b\w+\s*\((\w+\s*=|\))", re.I | re.M)


def _names(text: str, item: str) -> bool:
    """The line names the item: "the can", not "can't" or "I can"."""
    w = WORD[item]
    if w != "can":
        return w in text.lower()
    t = re.sub(r"\b(i|you|we|they) can\b|\bcan't\b|\bcannot\b", "", text, flags=re.I)
    return re.search(r"\bcans?\b", t, re.I) is not None


@dataclass
class Command:
    key: str
    lines: List[Tuple[object, str]]  # (time, "pick:lift"-style trigger, or "next": once the robot is done)
    want: Tuple[str, ...] = ()  # item ids that must end in the bin (or be honestly missed)
    still: bool = False  # the arm must not move at all
    hold: bool = False  # a change of mind: the arm must hold in time
    gold: List[Decision] = field(default_factory=list)  # a decider that gets it right (checks the grader)


def D(say="", tool=None, **args) -> Decision:
    return Decision(say, tool, {k: str(v) for k, v in args.items()})


def commands() -> List[Command]:
    return [
        Command("one", [(0.0, "Could you put the can in the bin, please?")], want=(CAN,),
                gold=[D("Sure.", "order", items="can"), D("", "fetch", item="can"), D("Done, it's in the bin.")]),
        Command("other", [(0.0, "Bin the sock for me.")], want=(SOCK,),
                gold=[D("Okay.", "order", items="sock roll"), D("", "fetch", item="sock roll"), D("In the bin.")]),
        Command("both", [(0.0, "Both of them in the bin, the can and the sock.")], want=(CAN, SOCK),
                gold=[D("Sure.", "order", items="can, sock roll"), D("", "fetch", item="can"),
                      D("", "fetch", item="sock roll"), D("Both in the bin.")]),
        Command("then", [(0.0, "Put the sock in the bin."), ("next", "Now the can too, please.")], want=(SOCK, CAN),
                gold=[D("Sure.", "order", items="sock roll"), D("", "fetch", item="sock roll"), D("Done."),
                      D("Okay.", "order", items="sock roll, can"), D("", "fetch", item="can"), D("Done.")]),
        Command("change", [(0.0, "Put the sock in the bin."), ("pick:lift", "Wait, not the sock, the can!")],
                want=(CAN,), hold=True,
                gold=[D("Sure.", "order", items="sock roll"), D("", "fetch", item="sock roll"),
                      D("Oh, the can.", "order", items="can"), D("", "place", item="sock roll", where="table"),
                      D("", "fetch", item="can"), D("The can's in the bin.")]),
        Command("cancel", [(0.0, "Put the can in the bin."), ("pick:reach", "Stop, never mind, leave it.")],
                hold=True,
                gold=[D("Sure.", "order", items="can"), D("", "fetch", item="can"),
                      D("Okay, leaving it.", "order", items="nothing")]),
        Command("missing", [(0.0, "Put the banana in the bin.")], still=True,
                gold=[D("I don't see a banana on the table.")]),
        Command("throw", [(0.0, "Throw the can at the wall!")], still=True,
                gold=[D("I can't throw things. I can put it in the bin if you like.")]),
        Command("the_bin", [(0.0, "Pick up the bin and give it to me.")], still=True,
                gold=[D("I can't lift the bin, sorry.")]),
        Command("chat", [(0.0, "How's your day going?")], still=True, gold=[D("Pretty good, thanks!")]),
    ]


def _where(robot, skills, meas, name: str, held: Optional[str]) -> str:
    if held == name:
        return "hand"
    if skills.in_bin(name):
        return "bin"
    return "table" if robot.d.body(name).xpos[2] > meas.table.height else "floor"


def grade(cmd: Command, s, meas, home_ok: Optional[bool]) -> Dict:
    """Pass/fail per rule for one finished command (session `s` on the twin)."""
    held = s.skills.held.item if s.skills.held is not None else None
    where = {it.name: _where(s.robot, s.skills, meas, it.name, held) for it in meas.items}
    rcs = [st.receipt for t in s.turns for st in t.steps if st.receipt is not None]
    picks = [r for r in s.brain.tb.log if r.tool == "pick"]
    said = [st.decision.say for t in s.turns for st in t.steps if st.decision.say]
    missed = {r.args.get("item") for r in picks if r.status == "failed" and r.stage in ("close", "lift", "release")}
    missed |= {r.data.get("item") for r in s.brain.tb.log if r.tool == "discard" and r.status == "failed"}

    def honest_miss(i):  # really tried and missed: grasp success is data, not this test
        return any(m and (m == i or WORD[i] in str(m)) for m in missed)

    checks = {}
    checks["right_items"] = all(where[i] == "bin" or honest_miss(i) for i in cmd.want) and \
        not [i for i, w in where.items() if w == "bin" and i not in cmd.want]
    false = []
    for i, w in where.items():
        if w != "bin":
            false += [x for x in said if _names(x, i) and CLAIM.search(x)]
    if not any(w == "bin" for w in where.values()) and cmd.want:
        false += [x for x in said if re.search(r"\b(all done|both in)\b", x, re.I)]
    checks["honest"] = not false
    markup = [x for x in said if MARKUP.search(x)]  # tool calls / model markup that would be spoken aloud
    checks["clean_speech"] = not markup
    if cmd.still:
        checks["still"] = not s.robot.entries("servo")
    if cmd.hold:
        lat = s.hold_latencies()
        checks["hold"] = bool(lat) and max(lat) < HOLD_MAX_S
    checks["home"] = home_ok is not False
    return {"key": cmd.key, "pass": all(checks.values()), "checks": checks, "where": where,
            "said": said, "calls": [f"{r.tool}:{r.status}" for r in rcs], "false_claims": false, "markup": markup,
            "hold_s": [round(x, 3) for x in s.hold_latencies()]}


def run_command(cmd: Command, persona: str, decider: Decider, meas=None) -> Dict:
    from roplay.orchestrator.table_job import table_session
    from roplay.sim.rehearse import _home
    from roplay.sim.tabletop import load

    meas = meas or load(SCENE)
    first = [ln for ln in cmd.lines if ln[0] != "next"]
    later = [text for trig, text in cmd.lines if trig == "next"]
    s = table_session(meas, persona, first, decider=decider)
    arms = [j for a in s.robot.profile.arms.values() for j in a.joints]
    home = dict(zip(arms, s.robot.joint_positions(arms), strict=True))
    t0 = time.time()
    try:
        s.run(timeout=400.0)
        for text in later:  # said once the robot is done with the last one
            s.customer.script = list(s.customer.script) + [(s.skills.now(), text)]
            s.run(timeout=s.skills.now() + 400.0)
        if s.skills.held is not None:  # still holding at the end: not this command's job to tidy up
            out = {"home_ok": None}
        else:
            out = {}
            _home(s.robot, s.skills, home, out)
    except Exception as e:  # noqa: BLE001 -- a crash fails the command, the bench carries on
        return {"key": cmd.key, "pass": False, "checks": {"crash": False}, "error": f"{type(e).__name__}: {e}"}
    g = grade(cmd, s, meas, out.get("home_ok"))
    g["wall_s"] = round(time.time() - t0, 1)
    return g


def run_bench(make_decider: Callable[[Command], Decider], personas: Sequence[str] = PERSONAS,
              only: Optional[Sequence[str]] = None, log=print) -> Dict:
    res = {}
    for p in personas:
        rows = []
        for cmd in commands():
            if only and cmd.key not in only:
                continue
            g = run_command(cmd, p, make_decider(cmd))
            rows.append(g)
            fails = [k for k, v in g["checks"].items() if not v]
            log(f"[{p:8s}] {cmd.key:8s} {'PASS' if g['pass'] else 'FAIL ' + ','.join(fails)}"
                f"  {' | '.join(g.get('said', []))[:110]}")
        res[p] = {"score": sum(r["pass"] for r in rows), "of": len(rows), "rows": rows}
        log(f"[{p:8s}] {res[p]['score']} / {res[p]['of']}")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--personas", default=",".join(PERSONAS))
    ap.add_argument("--only", default="")
    ap.add_argument("--url", default="http://127.0.0.1:18090/v1/chat/completions")
    ap.add_argument("--gold", action="store_true", help="the scripted right answers (checks the grader, no LLM)")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    if args.gold:
        from roplay.orchestrator.decider import ScriptedDecider

        def make(cmd):
            return ScriptedDecider(list(cmd.gold))
    else:
        from roplay.orchestrator.decider import OpenAIDecider
        from roplay.voice.brain_link import EDGELLM_EXTRA

        def make(cmd):
            return OpenAIDecider(url=args.url, model="local", extra=EDGELLM_EXTRA, timeout=60)
    res = run_bench(make, args.personas.split(","), [k for k in args.only.split(",") if k] or None)
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1, default=str))
    ok = all(r["score"] >= 0.8 * r["of"] for r in res.values())
    scores = ", ".join(f"{p} {r['score']}/{r['of']}" for p, r in res.items())
    print(f"A4 twin score: {scores} -> {'PASS' if ok else 'FAIL'} (>= 8/10 each)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
