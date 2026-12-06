"""Today's grip-choice notes for one look (why each shortlisted grip before the chosen one was refused)."""
import os
import sys

sys.path.insert(0, "scripts")
from curobo_rehearsal_e2e import _joints, looks_of  # noqa: E402

from roplay.motion.stance import GrabPlanner  # noqa: E402
from roplay.sim.rehearse import rehearse_grips  # noqa: E402
from roplay.sim.tabletop import load  # noqa: E402

s, n = sys.argv[1], sys.argv[2]
sf, item, jf, arm, probe = looks_of(s)[n]
os.environ["ROPLAY_LIFT_PROBE"] = "on" if probe else "off"
meas = load(sf)
notes = []
orig = GrabPlanner._verify


def spy(self, *a, **kw):
    out = orig(self, *a, **kw)
    notes.append((out.ok, out.option.name if out.option else None, list(out.notes)))
    return out


GrabPlanner._verify = spy
out = rehearse_grips(meas, item, _joints(meas, jf), arms=[arm], prior=False, split="on")
print("verdict", out.get("ok"), ((out.get("pick") or {}).get("data") or {}).get("grip"))
for ok, name, ns in notes:
    print(ok, name)
    for x in ns:
        print("    ", x[:200])
