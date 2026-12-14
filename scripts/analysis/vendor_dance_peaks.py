"""The robot maker's dances (8 on the Thor, ~/app/gdk/aim_master/resources_data/*/*; local copy
~/roplay_data/gestures/vendor_src/dances): what they ask of the arms, the waist and the head (12-12).

    python scripts/analysis/vendor_dance_peaks.py      # -> ~/roplay_data/gestures/vendor_envelope/dances_1212.json

The dance files are the gesture files' format (roplay.factory.gesture.vendor) with one difference: a row carries only
the column blocks its token names, and the token changes from row to row (927, 911, 543, 527, 0 ... besides the full
layouts), with the hand blocks 1 or 10 columns wide. Their meaning is not documented, so only the rows of a known full
layout are read (959, 575, 444, 60 for body + arms, 515 / 899 for the head; the hand blocks dropped, their width the
one that fits the row), in contiguous runs of the same blocks (a speed across a gap would be wrong), each run by the
gesture envelope's method (5-row moving average, central differences, ends trimmed; per file and joint the 99th
percentile). Not imported as library entries: that needs the per-row token semantics. Result (12-12): arm 4.16 rad/s,
25.3 rad/s^2; waist 1.10 / 2.43; head 1.27 / 12.2 (the profile's gesture_envelope.used.dances).
"""

import os, json, numpy as np
from scipy.ndimage import uniform_filter1d
d = os.path.expanduser("~/roplay_data/gestures/vendor_src/dances")
BODY = [f"idx0{i}_body_joint{i}" for i in range(1, 6)]
HEAD = [f"idx1{i}_head_joint{i}" for i in range(1, 4)]
AL = [f"idx2{i}_arm_l_joint{i}" for i in range(1, 8)]
AR = [f"idx6{i}_arm_r_joint{i}" for i in range(1, 8)]
LAY = {959: [BODY, HEAD, AL, "h", AR, "h"], 575: [BODY, HEAD, AL, AR], 444: [BODY, AL, "h", AR, "h"], 60: [BODY, AL, AR],
       515: [HEAD], 899: [HEAD, "h", "h"]}
out = {}
for sub in sorted(os.listdir(d)):
    for f in sorted(os.listdir(os.path.join(d, sub))):
        if f.endswith(".pbdat"):
            continue
        lines = open(os.path.join(d, sub, f)).read().split("\n")
        rows = [l.split() for l in lines[1:] if l.strip()]
        runs, cur = [], []
        for r in rows:
            t = int(r[0]); vals = [float(x) for x in r[1:]]
            lay = LAY.get(t)
            ok = False
            if lay:
                known = sum(len(b) for b in lay if b != "h"); nh = sum(1 for b in lay if b == "h")
                hw = (len(vals) - known) / nh if nh else 0
                if (nh == 0 and len(vals) == known) or (nh and hw in (1, 10)):
                    m, c = {}, 0
                    for b in lay:
                        if b == "h":
                            c += int(hw)
                        else:
                            m.update(zip(b, vals[c:c + len(b)])); c += len(b)
                    if cur and set(cur[-1]) != set(m):
                        runs.append(cur); cur = []
                    cur.append(m); ok = True
            if not ok and cur:
                runs.append(cur); cur = []
        if cur:
            runs.append(cur)
        V, A = {}, {}
        for run in runs:
            if len(run) < 30:
                continue
            for j in run[0]:
                q = np.array([x[j] for x in run])
                if np.ptp(q) < 1e-3:
                    continue
                qs = uniform_filter1d(q, 5, mode="nearest"); v = np.gradient(qs, 0.01); a = np.gradient(v, 0.01)
                V.setdefault(j, []).append(np.abs(v[5:-5])); A.setdefault(j, []).append(np.abs(a[5:-5]))
        for j in V:
            v, a = np.concatenate(V[j]), np.concatenate(A[j])
            out.setdefault(j, []).append((f"{sub}/{f}", float(np.percentile(v, 99)), float(np.percentile(a, 99)), float(v.max())))
res = {}
for part, js in (("arm", AL + AR), ("torso", BODY), ("head", HEAD)):
    rows = [(j, *x) for j in js for x in out.get(j, [])]
    if rows:
        tv = max(rows, key=lambda r: r[2]); ta = max(rows, key=lambda r: r[3])
        res[part] = {"vel_rad_s": round(tv[2], 3), "vel_from": f"{tv[1]} {tv[0]}", "acc_rad_s2": round(ta[3], 3),
                     "acc_from": f"{ta[1]} {ta[0]}", "n": len(rows)}
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.expanduser("~/roplay_data/gestures/vendor_envelope/dances_1212.json"), "w"), indent=1)
