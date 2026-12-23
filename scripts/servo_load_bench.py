"""The arm's 100 Hz servo stream under voice-like load, before and after servo_rt (docs/research/arm_loop_rt.md).

RealG2 streams a real-time move (real sleeps, wall clock) over a stand-in GDK arm (first-order lag, no
robot) while the same process runs what the voice process does beside it:
- STT-like CPU: pure-Python threads (token / VAD glue: holds the GIL) and a numpy thread (feature frames);
- GC churn: a big long-lived heap (the models' Python objects) and a stream of short- and mid-lived
  objects with reference cycles, so full collections come round during the move.

    .venv/bin/python scripts/servo_load_bench.py                 # off vs auto, 3 moves each, ~1 min
    .venv/bin/python scripts/servo_load_bench.py --moves 5 --heap 3000000 --json results/arm_loop_rt/bench.json
    python scripts/servo_load_bench.py --voice-nice 5 --cpu-threads 1 --duty 0.3   # on the Thor (no robot is touched)

Each mode runs in its own child process (one at a time: the Mac's CPU is shared). Prints per-move command
gaps (what the motor layer's 15 ms watchdog sees) and the worst over the moves. Nothing touches a robot.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
G2 = ROOT / "roplay" / "runtime" / "g2"


class LagArm:
    """The GDK Robot: joints that trail their command (tau 75 ms), healthy, never refusing."""

    def __init__(self, joints, tau=0.075):
        self.q, self.tau, self.t = dict(joints), tau, time.perf_counter()
        self.c = dict(joints)

    def _advance(self):
        now = time.perf_counter()
        a = min(1.0, (now - self.t) / self.tau)
        self.t = now
        for n in self.c:
            self.q[n] += (self.c[n] - self.q[n]) * a

    def get_joint_states(self):
        self._advance()
        return {"states": [{"name": n, "position": v, "velocity": 0.0, "error_code": 0} for n, v in self.q.items()]}

    def get_joint_limits(self):
        return {n: {"min": -3.0, "max": 3.0} for n in self.q}

    def joint_servo_control(self, req):
        self._advance()
        self.c.update(zip(req.joint_names, req.joint_positions))
        return 0

    def get_motion_control_status(self):
        return types.SimpleNamespace(error_code=0, error_msg="")

    def get_whole_body_status(self):
        return {}

    def get_end_state(self):
        e = {"end_states": [{"position": 0.0, "effort": 0.0, "err_code": 0}]}
        return {"left_end_state": e, "right_end_state": e}


def _load(stop: threading.Event, heap_n: int, cpu_threads: int, duty: float = 1.0):
    """STT-like CPU and GC churn until `stop`. `duty`: the share of time each pure-Python thread is busy."""
    import numpy as np

    heap = [{"k": i, "v": [i, str(i)]} for i in range(heap_n)]  # the models' long-lived Python objects

    def py_cpu():
        while not stop.is_set():
            t0 = time.perf_counter()
            s = 0
            for i in range(20000):  # token / VAD glue: pure Python, holds the GIL
                s += (i * i) % 7
            _ = [str(x) for x in range(500)]
            if duty < 1.0:
                time.sleep((time.perf_counter() - t0) * (1.0 - duty) / duty)

    def np_cpu():
        x = np.random.default_rng(0).standard_normal((400, 400))
        while not stop.is_set():
            x = np.tanh(x @ x.T / 400.0)  # feature frames (BLAS releases the GIL)

    def churn():
        keep = []
        while not stop.is_set():
            batch = []
            for i in range(20000):
                a, b = {"i": i}, {"j": i}
                a["b"], b["a"] = b, a  # a cycle: only the collector frees it
                batch.append(a)
            keep.append(batch)  # mid-lived (audio buffers, turn logs): survives a few rounds, then goes
            if len(keep) > 8:
                keep.pop(0)
            time.sleep(0.005)

    ts = [threading.Thread(target=py_cpu, daemon=True, name=f"stt-{k}") for k in range(cpu_threads)]
    ts += [threading.Thread(target=np_cpu, daemon=True, name="feat"), threading.Thread(target=churn, daemon=True, name="gc-churn")]
    for t in ts:
        t.start()
    return ts, heap


def child(mode: str, moves: int, heap_n: int, cpu_threads: int, load: bool, duty: float = 1.0,
          voice_nice=None) -> dict:
    os.environ["ROPLAY_SERVO_RT"] = mode
    if voice_nice is not None:  # as live.sh: before 12-06 the whole process at the voice nice; now only voice
        if mode == "off":
            os.setpriority(os.PRIO_PROCESS, 0, voice_nice)  # (Linux: this thread, and every thread it starts)
        else:
            os.environ["ROPLAY_VOICE_NICE"] = str(voice_nice)
    os.environ["ROPLAY_NO_DEADMAN"] = "1"
    tmp = tempfile.mkdtemp(prefix="servo_bench_")
    os.environ["ROPLAY_DATA"] = tmp
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(G2))
    fake = types.ModuleType("agibot_gdk")
    fake.JointServoControlReq = lambda: types.SimpleNamespace()
    sys.modules["agibot_gdk"] = fake
    import motion_gate
    import real_g2

    from roplay.embodiment.profile import load_profile
    from roplay.runtime.g2 import motion_gate as pkg_gate
    from roplay.runtime.g2 import servo_rt
    from roplay.sim.tabletop import load as load_scene, to_scene

    motion_gate.DIR = pkg_gate.DIR = tmp
    rt = servo_rt.boot()
    prof = load_profile("agibot_g2_omnipicker")
    snap = json.loads((ROOT / "data" / "robot" / "snap_1130" / "pose_tf.json").read_text())["joints"]
    arm = LagArm({n: float(snap.get(n, 0.0)) for n in prof.joints})
    stop = threading.Event()
    if load:
        kept = _load(stop, heap_n, cpu_threads, duty)  # noqa: F841  (the heap must live through the moves)
        time.sleep(1.0)
    lines: list = []
    robot = real_g2.RealG2(arm, to_scene(load_scene(str(ROOT / "data" / "robot" / "a4" / "demo_table.yaml"))),
                           log=lines.append)
    names = prof.arms["right"].joints
    q0 = robot.joint_positions(names)

    def run():
        for k in range(moves):
            d = 0.25 if k % 2 == 0 else -0.25
            robot.move_joints(names, [q + (d if i in (0, 3) else 0.0) for i, q in enumerate(q0)], 0.3)
            q0[0] += d
            q0[3] += d

    mt = servo_rt.motion_thread()
    (mt.run(run) if mt is not None else run())
    stop.set()
    rec = robot.receipt()
    motion_gate.release_motion()
    return {"mode": mode, "load": load, "duty": duty, "cpu_threads": cpu_threads, "heap": heap_n, "boot": rt,
            "moves": rec["moves"], "servo_gaps": rec["servo_gaps"], "ok": rec["ok"],
            "lines": [x for x in lines if x.startswith("[servo]")]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--moves", type=int, default=3)
    ap.add_argument("--heap", type=int, default=2_000_000, help="long-lived Python objects (the models)")
    ap.add_argument("--cpu-threads", type=int, default=2, help="pure-Python STT-like threads")
    ap.add_argument("--modes", default="off,auto")
    ap.add_argument("--duty", type=float, default=1.0, help="share of time each pure-Python thread is busy")
    ap.add_argument("--no-load", action="store_true")
    ap.add_argument("--voice-nice", type=int, help="as live.sh (the Thor: 5): off = whole process at it, "
                                                       "auto = voice threads only")
    ap.add_argument("--json", help="write the results here")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.child:
        print("RESULT " + json.dumps(child(a.child, a.moves, a.heap, a.cpu_threads, not a.no_load, a.duty,
                                                  a.voice_nice)))
        return 0
    out = []
    for mode in a.modes.split(","):
        cmd = [sys.executable, __file__, "--child", mode, "--moves", str(a.moves), "--heap", str(a.heap),
               "--cpu-threads", str(a.cpu_threads), "--duty", str(a.duty)] + (["--no-load"] if a.no_load else []) \
            + ([] if a.voice_nice is None else ["--voice-nice", str(a.voice_nice)])
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
        res = next((json.loads(x[7:]) for x in p.stdout.splitlines() if x.startswith("RESULT ")), None)
        if res is None:
            print(p.stdout[-2000:], p.stderr[-3000:])
            return 1
        out.append(res)
        g = res["servo_gaps"]
        print(f"{mode:5s} load={res['load']} duty={res['duty']} threads={res['cpu_threads']}: {g['ticks']} ticks, gap p99 (worst move) {g['gap_p99_ms_worst']:.1f} ms, "
              f"max {g['gap_max_ms']:.1f} ms, {g['gaps_over_11ms']} over 11 ms, {g['gaps_over_15ms']} over 15 ms")
        for line in res["lines"]:
            print("   ", line)
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({"argv": sys.argv[1:], "platform": sys.platform, "results": out}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
