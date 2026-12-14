"""Would the real robot's per-tick link-point check refuse the twin's strokes? (12-14, read-only)

At 1.5 rad/s the robot runs in the operator-only session (ROPLAY_OPERATOR_ONLY=1, roplay.robot.speed_policy): every
link point of the arm under speed_caps.operator_link_speed_m_s (profile: 1.0 m/s), checked by RealG2.servo with
roplay.robot.speed_cap.link_violation on its MIRROR model (build_scene of the scene + profile: links, flange, gripper,
fingers; no paddle body). The twin's raised-cap runs drop the link limit (RallyTwin(vel_override=)), so the planner
never saw it. This replays exactly that check on every command the twin arm is sent:

    MUJOCO_GL=egl PYTHONPATH=. python scripts/analysis/rally_link_probe.py OUT.json -- <rally_eval args>

It patches SimRobot.servo (in the parent, so forked workers inherit it) to measure each tick's largest link-point
step with LinkSpeed.for_profile on a mirror model built like RealG2's, and writes per-tick speed stats + how many
ticks / strokes the robot's check would have refused at the profile's operator link limit.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

SPEED_TOL = 0.01  # RealG2.SPEED_TOL: the robot's check allows 1 % over the limit
DUMP_EVERY = 1000  # ticks between the stats file's rewrites
GAP_TICKS = 20  # ticks without a fast command that end one "stroke" (0.2 s at 100 Hz)


def _mirror_link_speed(profile):
    """LinkSpeed on a model built as RealG2 builds its mirror (roplay.sim.scene.build_scene(generate(0), profile))."""
    from roplay.robot.speed_cap import LinkSpeed
    from roplay.sim.scene import build_scene, generate

    m, d = build_scene(generate(0), profile)
    return LinkSpeed.for_profile(m, profile), d


def install(out_dir: Path) -> None:
    import numpy as np

    from roplay.embodiment.profile import load_profile
    from roplay.sim.robot import SimRobot

    base = load_profile("agibot_g2_omnipicker")  # the real profile (the twin's copy drops the link limit)
    limit = float(base.speed_caps.operator_link_speed_m_s)
    orig = SimRobot.servo
    st = {"ls": None, "prev": {}, "speeds": [], "pid": None}

    def servo(self, names, positions):
        if st["pid"] != os.getpid():  # one mirror per worker process
            st.update(pid=os.getpid(), ls=_mirror_link_speed(base), prev={}, speeds=[])
        ls, d = st["ls"]
        arm = [n for n in names if n in ls_arm]
        prev = st["prev"]
        if arm and all(n in prev for n in arm):
            q = d.qpos.copy()
            step = ls.step(arm, [prev[n] for n in arm], [positions[list(names).index(n)] for n in arm], q)
            st["speeds"].append(step * base.control.joint_servo_rate_hz)
            if len(st["speeds"]) % DUMP_EVERY == 0:  # pool workers are terminated (no exit hooks): dump as it goes
                dump()
        for n, v in zip(names, positions):
            prev[n] = float(v)
        return orig(self, names, positions)

    ls_arm = {j for a in base.arms.values() for j in a.joints}

    def dump():
        if st["pid"] != os.getpid() or not st["speeds"]:
            return
        v = np.array(st["speeds"])
        over = v > limit * (1.0 + SPEED_TOL)
        strokes = bad = 0  # runs of fast ticks (> 0.3 m/s) separated by GAP_TICKS slow ones
        fast = np.flatnonzero(v > 0.3)
        if fast.size:
            starts = np.r_[0, np.flatnonzero(np.diff(fast) > GAP_TICKS) + 1]
            ends = np.r_[starts[1:], fast.size]
            for a, b in zip(starts, ends):
                strokes += 1
                bad += bool(over[fast[a]:fast[b - 1] + 1].any())
        (out_dir / f"link_{os.getpid()}.json").write_text(json.dumps({
            "ticks": int(v.size), "limit_m_s": limit, "max_m_s": float(v.max()),
            "p99_m_s": float(np.percentile(v, 99)), "p999_m_s": float(np.percentile(v, 99.9)),
            "ticks_over": int(over.sum()), "strokes": strokes, "strokes_over": bad}))

    SimRobot.servo = servo


def main() -> int:
    out = Path(sys.argv[1])
    rest = sys.argv[sys.argv.index("--") + 1:]
    tmp = out.with_suffix("")
    tmp.mkdir(parents=True, exist_ok=True)
    for f in tmp.glob("link_*.json"):
        f.unlink()
    install(tmp)
    import rally_eval

    sys.argv = ["rally_eval.py", *rest]
    rally_eval.main()
    import numpy as np

    rows = [json.loads(f.read_text()) for f in tmp.glob("link_*.json")]
    if not rows:
        print("no link stats (workers wrote none)")
        return 1
    tot = {"workers": len(rows), "ticks": sum(r["ticks"] for r in rows), "limit_m_s": rows[0]["limit_m_s"],
           "max_m_s": max(r["max_m_s"] for r in rows), "p99_m_s_worst": max(r["p99_m_s"] for r in rows),
           "ticks_over": sum(r["ticks_over"] for r in rows), "strokes": sum(r["strokes"] for r in rows),
           "strokes_over": sum(r["strokes_over"] for r in rows), "args": rest}
    tot["share_strokes_over"] = round(tot["strokes_over"] / max(1, tot["strokes"]), 3)
    out.write_text(json.dumps(tot, indent=1))
    print(json.dumps(tot, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
