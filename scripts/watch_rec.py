"""Read-only recorder for the person watch: head depth, both LiDARs and the joints, each frame with its sensor stamp and
arrival time, plus the table fit -- the watchrec format roplay.rally.watch_replay, scripts/watch_replay.py,
scripts/watch_gpu_bench.py and play_rally_robot.py budget --replay-watch read. Moves nothing (no arm, no motion).

    cd <roplay checkout on the Thor> && ROPLAY_TWIN_STALE_OK=1 /data/roplay/venv/bin/python scripts/watch_rec.py LABEL [SECS]

Writes /data/roplay/ping_pong/<YYYYmmdd_HHMMSS>_watchrec_<LABEL>/ (meta.json + head_depth_* / lidar_{front,rear}_*.npz).
The 12-15 recordings (data/robot/pp_1215/*_watchrec_*) were made with this script's scratchpad original.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
label = sys.argv[1] if len(sys.argv) > 1 else "rec"
secs = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
sys.argv = sys.argv[:1]
import play_rally_robot as P  # noqa: E402
from roplay.rally.robot_rig import calibrate_table  # noqa: E402

rig = P.Rig(False, arm=False)
fit, _ = calibrate_table(rig.sensors, wait=rig.wait)
out = Path(f"/data/roplay/ping_pong/{time.strftime('%Y%m%d_%H%M%S')}_watchrec_{label}")
out.mkdir(parents=True)
meta = {"joints": rig.sensors.joints(), "label": label, "table_R": None, "table_t": None, "corners": None}
if fit is not None:
    meta.update(table_R=fit.table.R.tolist(), table_t=fit.table.t.tolist(), corners=np.asarray(fit.corners).tolist())
else:
    print("table fit failed: recording without a table (replay with --table-from another run)", flush=True)
(out / "meta.json").write_text(json.dumps(meta))
last, n, t_end = {}, {"head_depth": 0, "lidar_front": 0, "lidar_rear": 0}, time.time() + secs
print(f"RECORDING {label} for {secs:.0f} s -> {out}", flush=True)
while time.time() < t_end:
    j = rig.sensors.joints()
    r = rig.sensors.head_depth()
    if r is not None and r[0] != last.get("head_depth"):
        last["head_depth"] = r[0]
        n["head_depth"] += 1
        np.savez(out / f"head_depth_{n['head_depth']:05d}.npz", stamp=r[0], arrival=rig.now(), depth=r[1],
                 joints=json.dumps(j))
    for name in ("lidar_front", "lidar_rear"):
        r = rig.sensors.lidar(name)
        if r is not None and r[0] != last.get(name):
            last[name] = r[0]
            n[name] += 1
            np.savez(out / f"{name}_{n[name]:05d}.npz", stamp=r[0], arrival=rig.now(),
                     points=np.asarray(r[1], np.float32), joints=json.dumps(j))
    time.sleep(0.01)
print("DONE", n, out, flush=True)
