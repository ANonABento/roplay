"""A4: talk to the table job in the twin (typed lines; the real decider) -- what the robot says and does.

    python scripts/table_job.py --persona rookie "Put the can in the bin please." "Now the sock too."
    python scripts/table_job.py --scene data/robot/a4/demo_table.yaml --url http://127.0.0.1:18090/v1/chat/completions ...

Each line is said once the robot is idle; a line written "@pick:lift Actually, not that one!" is said
the moment the robot is at that point of a move (a change of mind). Prints each turn: what it heard,
said and did (tool -> status), how long a change of mind took to hold the arm, and where every item ended up.
"""

import argparse
import time

from roplay.orchestrator.decider import OpenAIDecider
from roplay.orchestrator.table_job import table_session
from roplay.sim.tabletop import load
from roplay.voice.brain_link import EDGELLM_EXTRA

ap = argparse.ArgumentParser()
ap.add_argument("lines", nargs="+")
ap.add_argument("--scene", default="data/robot/a4/demo_table.yaml")
ap.add_argument("--persona", default="rookie")
ap.add_argument("--url", default="http://127.0.0.1:18090/v1/chat/completions")
args = ap.parse_args()


meas = load(args.scene)
script, t = [], 0.0
for ln in args.lines:
    if ln.startswith("@"):
        trig, text = ln[1:].split(" ", 1)
        script.append((trig, text))
    else:
        script.append((t, ln))
        t += 0.1
dec = OpenAIDecider(url=args.url, model="local", extra=EDGELLM_EXTRA, timeout=60)
s = table_session(meas, args.persona, script, decider=dec)
t0 = time.time()
turns = s.run()
for tn in turns:
    print(f"\n> {tn.heard}")
    for st in tn.steps:
        if st.decision.say:
            print(f"  says: {st.decision.say}")
        if st.receipt is not None:
            print(f"  does: {st.decision.tool}({', '.join(f'{k}={v}' for k, v in st.decision.args.items())}) -> "
                  f"{st.receipt.status}: {st.receipt.say[:140]}")
    if tn.interruptions:
        print(f"  (heard mid-turn: {tn.interruptions})")
print(f"\nheld for a change of mind: {[round(x, 3) for x in s.hold_latencies()]} s" if s.reflex.held else "")
print(f"wall {time.time() - t0:.0f} s, twin {s.skills.now():.0f} s")
r = s.robot
for it in meas.items:
    p = r.d.body(it.name).xpos
    b = meas.bin
    held = any(getattr(s.skills.held, "item", None) == it.name for _ in [0]) if s.skills.held else False
    inside = abs(p[0] - b.x) < b.size[0] / 2 and abs(p[1] - b.y) < b.size[1] / 2 and p[2] < b.z + b.size[2]
    where = "IN THE HAND" if held else "IN THE BIN" if inside else "on the table" if p[2] > meas.table.height else "on the floor"
    print(f"  {it.name}: {where}")
