"""cube_right_1641 flag-off golden: print the 'tries' field got vs gold in full."""
import json
from pathlib import Path

from roplay.sim.rehearse import rehearse_grips
from roplay.sim.tabletop import load
from tests.test_rehearsal_speed import GOLDEN, LOOKS

import os

look = "cube_right_1641/right"
a1 = Path("data/robot/a1")
sf, item, jf, arm, probe = LOOKS[look]
os.environ["ROPLAY_LIFT_PROBE"] = "on" if probe else "off"
meas = load(a1 / sf)
joints = json.loads((a1 / jf).read_text()) if jf else dict(meas.views[0].joints)
out = rehearse_grips(meas, item, joints, arms=[arm], record=True, prior=False)
got = json.loads(json.dumps(out.get("tries"), default=str))
gold = json.loads((Path("tests/fixtures") / GOLDEN).read_text())[look]["tries"]
print("GOT ", json.dumps(got))
print("GOLD", json.dumps(gold))
