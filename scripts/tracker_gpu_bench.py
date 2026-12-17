"""The ball tracker's per-pair cost, CPU path vs GPU path (pp7), on a real head-stereo recording: ms p50/p90/p99 and
CPU per stage, the two paths' sightings side by side, GPU memory, and optionally under GPU contention (an Edge-LLM
generation loop beside it, as when the robot talks).

    # on the Thor, a small copy of a recording (make it on the Mac / desktop, then copy the folder over):
    python scripts/tracker_gpu_bench.py --make-copy data/robot/pp_1215/20261216_154420_sensors <dir> --first 1200 --n 300
    taskset -c 3-7,11-13 /data/roplay/venv/bin/python scripts/tracker_gpu_bench.py /data/roplay/bench/pp_154420
    ... --contend          # + Edge-LLM generations (POST 127.0.0.1:18090/v1/chat/completions, model "local")

Stages: "pixels" = CPU path: the two views' decode times summed (they overlap in two threads, so pixels can exceed
total); GPU path: GpuColour.frame, decode + colour + copy-back), "rest" = everything else in StereoTracker.submit (labelling, pairing, track rules). CPU ms are
this process's CPU time (all threads) per pair; "cores" = CPU ms x pair rate / 1000 at the recording's pair rate.
Pairs are fed at the recording's rate (--no-pace: back to back), so the GPU sees the duty cycle it will on the robot.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

LLM_URL = "http://127.0.0.1:18090/v1/chat/completions"


def make_copy(src: Path, dst: Path, first: int, n: int, calib=None) -> None:
    """A small copy of a run, with the tracker's set-up (rig + head pose) resolved into tracker.json: the Thor's venv
    then needs neither the twin model nor the table fit to build the tracker."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import ball_replay_eval as bre

    (dst / "stereo").mkdir(parents=True, exist_ok=True)
    for f in ("table.json", "joints.json"):
        shutil.copy(src / f, dst / f)
    _, T = bre.make_tracker(src, calib, False, gpu=False)
    if calib is None:
        calib = {"intrinsics": {"left": bre.ASSUMED_K, "right": bre.ASSUMED_K},
                 "extrinsics": json.loads(bre.EXTRINSICS.read_text())}
    (dst / "tracker.json").write_text(json.dumps({"calib": calib, "T_head": np.asarray(T).tolist(), "source": str(src),
                                                  "first": first}))
    lines = (src / "stereo" / "index.jsonl").read_text().splitlines()[first:first + n]
    out = []
    for k, line in enumerate(lines):
        r = json.loads(line)
        for side in "lr":
            shutil.copy(src / "stereo" / f"{r['n']:06d}_{side}.jpg", dst / "stereo" / f"{k:06d}_{side}.jpg")
        r["n"] = k
        out.append(json.dumps(r))
    (dst / "stereo" / "index.jsonl").write_text("\n".join(out) + "\n")
    print(f"{len(out)} pairs -> {dst} ({sum(p.stat().st_size for p in (dst / 'stereo').iterdir()) / 2 ** 20:.0f} MB)")


class Contend:
    """Edge-LLM generations back to back in a thread (the GPU load of the robot talking)."""

    def __init__(self, url: str = LLM_URL):
        self.url, self.n, self.err, self.tok = url, 0, None, 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        import urllib.request

        body = json.dumps({"model": "local", "max_tokens": 200, "messages": [
            {"role": "user", "content": "Describe a game of table tennis, point by point, in detail."}]}).encode()
        while not self._stop.is_set():
            try:
                req = urllib.request.Request(self.url, body, {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    j = json.loads(r.read())
                self.n += 1
                self.tok += int(j.get("usage", {}).get("completion_tokens", 0))
            except Exception as e:  # noqa: BLE001
                self.err = f"{type(e).__name__}: {e}"
                time.sleep(1.0)

    def __enter__(self):
        self._t.start()
        time.sleep(2.0)  # the first generation under way
        return self

    def __exit__(self, *a):
        self._stop.set()


class MatmulLoad:
    """A synthetic GPU hog in a second process (no Edge-LLM here, e.g. the desktop): fp16 matmuls back to back."""

    def __enter__(self):
        import subprocess

        code = ("import torch, time\n"
                "a = torch.randn(4096, 4096, device='cuda', dtype=torch.half)\n"
                "n = 0\n"
                "while True:\n"
                "    b = a @ a\n"
                "    n += 1\n"
                "    if n % 50 == 0: torch.cuda.synchronize()\n")
        self.p = subprocess.Popen([sys.executable, "-c", code])
        time.sleep(5.0)
        self.n, self.tok, self.err = -1, 0, None
        return self

    def __exit__(self, *a):
        self.p.kill()


def _pct(a) -> dict:
    a = np.asarray(a, float)
    return {k: round(float(np.percentile(a, q)), 2) for k, q in (("p50", 50), ("p90", 90), ("p99", 99))} if len(a) else {}


def run_path(run: Path, pairs, gpu: bool, pace: bool, calib) -> dict:
    from roplay.rally import stereo as S

    if (run / "tracker.json").exists():  # a --make-copy folder: no twin model / table fit needed
        from roplay.rally.stereo import StereoRig, StereoTracker

        tj = json.loads((run / "tracker.json").read_text())
        c = calib or tj["calib"]
        tr = StereoTracker(StereoRig.from_robot(c["intrinsics"], c["extrinsics"]), np.asarray(tj["T_head"], float),
                           transport_s=0.0, gpu=gpu)
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import ball_replay_eval as bre

        tr, _ = bre.make_tracker(run, calib, False, gpu=gpu)
    if gpu and tr.gpu is None:
        raise SystemExit("GPU path asked for but not available (CUDA torch / torchvision?)")
    pix_ms, pix_cpu = [], []
    if gpu:
        inner = tr.gpu.frame

        def timed(*a, **k):
            t0, c0 = time.perf_counter(), time.process_time()
            r = inner(*a, **k)
            pix_ms.append((time.perf_counter() - t0) * 1e3)
            pix_cpu.append((time.process_time() - c0) * 1e3)
            return r

        tr.gpu.frame = timed
    else:
        inner_dec = S.decode
        acc = [0.0, 0.0]

        def timed_dec(img, scale):  # thread CPU: the right view decodes in a second thread beside the left
            t0, c0 = time.perf_counter(), time.thread_time()
            r = inner_dec(img, scale)
            acc[0] += (time.perf_counter() - t0) * 1e3
            acc[1] += (time.thread_time() - c0) * 1e3
            return r

        S.decode = timed_dec
    # warm-up (JIT / NVRTC / nvJPEG handles) on the first pairs, then a fresh tracker state
    for s, lb, rb in pairs[:5]:
        tr.submit(s, lb, rb)
    tr.proc_ms.clear(); tr.seen.clear(); tr.last = None; tr.frames = tr.found = 0
    if tr.static is not None:
        tr.static.m = None
    pix_ms.clear(); pix_cpu.clear()
    wall, cpu, dec_ms, dec_cpu = [], [], [], []
    stamps = [p[0] for p in pairs]
    t_start = time.perf_counter()
    for k, (s, lb, rb) in enumerate(pairs):
        if pace:
            due = t_start + (s - stamps[0])
            dt = due - time.perf_counter()
            if dt > 0:
                time.sleep(dt)
        if not gpu:
            acc[0] = acc[1] = 0.0
        c0 = time.process_time()
        t0 = time.perf_counter()
        tr.submit(s, lb, rb)
        wall.append((time.perf_counter() - t0) * 1e3)
        cpu.append((time.process_time() - c0) * 1e3)
        if not gpu:
            dec_ms.append(acc[0]); dec_cpu.append(acc[1])
    if not gpu:
        S.decode = inner_dec
        pix_ms, pix_cpu = dec_ms, dec_cpu
    rate = (len(stamps) - 1) / (stamps[-1] - stamps[0])
    rest_ms = np.asarray(wall) - np.asarray(pix_ms)
    rest_cpu = np.asarray(cpu) - np.asarray(pix_cpu)
    out = {"path": "gpu" if gpu else "cpu", "pairs": len(pairs), "pair_rate_hz": round(rate, 1),
           "total_ms": _pct(wall), "pixels_ms": _pct(pix_ms), "rest_ms": _pct(rest_ms),
           "cpu_ms_per_pair": {"total": round(float(np.mean(cpu)), 2), "pixels": round(float(np.mean(pix_cpu)), 2),
                               "rest": round(float(np.mean(rest_cpu)), 2)},
           "cores": round(float(np.mean(cpu)) * rate / 1e3, 3), "found": tr.found,
           "seen": [(round(s, 4), None if o is None else np.round(o.pos_table_m, 4).tolist()) for s, o in tr.seen]}
    import resource

    # peak resident memory so far (on the Thor the GPU's memory is this memory: the CUDA context and nvJPEG's buffers
    # show up here; Linux reports kB)
    out["max_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2 ** 20 if sys.platform == "darwin" else 2 ** 10), 1)
    if gpu:
        g = tr.gpu
        out.update(fused_kernel=g.fused, sleep_waits=g.sleep_waits, overflows=g.overflows, gpu_errors=g.errors, gpu_mem_mb=g.memory_mb())
    return out


def compare(a: dict, b: dict) -> dict:
    sa, sb = a["seen"], b["seen"]
    both = sum(1 for x, y in zip(sa, sb) if x[1] is not None and y[1] is not None)
    only_a = sum(1 for x, y in zip(sa, sb) if x[1] is not None and y[1] is None)
    only_b = sum(1 for x, y in zip(sa, sb) if x[1] is None and y[1] is not None)
    d = [float(np.linalg.norm(np.subtract(x[1], y[1]))) * 1e3 for x, y in zip(sa, sb) if x[1] is not None and y[1] is not None]
    return {"both": both, f"only_{a['path']}": only_a, f"only_{b['path']}": only_b,
            "pos_diff_mm": _pct(d) if d else {}, "identical": sum(1 for x in d if x < 1e-6)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", help="a sensors run (or a --make-copy folder): table.json, joints.json, stereo/")
    ap.add_argument("--make-copy", nargs=2, metavar=("SRC", "DST"))
    ap.add_argument("--first", type=int, default=1200)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--paths", default="cpu,gpu")
    ap.add_argument("--contend", nargs="?", const="llm", choices=("llm", "matmul"),
                    help="GPU load at the same time: llm (default: Edge-LLM generations, the robot talking) or matmul "
                         "(a synthetic fp16 matmul loop in a second process, where there's no Edge-LLM)")
    ap.add_argument("--no-pace", action="store_true")
    ap.add_argument("--calib")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.make_copy:
        make_copy(Path(a.make_copy[0]), Path(a.make_copy[1]), a.first, a.n,
                  json.loads(Path(a.calib).read_text()) if a.calib else None)
        return 0
    from roplay.rally.stereo_robot import recorded_pairs

    run = Path(a.run)
    pairs = list(recorded_pairs(str(run / "stereo")))[:a.n] if a.n else list(recorded_pairs(str(run / "stereo")))
    calib = json.loads(Path(a.calib).read_text()) if a.calib else None
    res = {}
    import contextlib

    ctx = {"llm": Contend, "matmul": MatmulLoad}[a.contend]() if a.contend else contextlib.nullcontext()
    with ctx as c:
        for p in a.paths.split(","):
            res[p] = run_path(run, pairs, p == "gpu", not a.no_pace, calib)
        if a.contend:
            res["contend"] = {"kind": a.contend, "generations": c.n, "tokens": c.tok, "error": c.err}
    for p, r in res.items():
        if p == "contend":
            print("contend:", r)
            continue
        extra = {k: r[k] for k in ("max_rss_mb", "fused_kernel", "sleep_waits", "overflows", "gpu_errors", "gpu_mem_mb") if k in r}
        print(f"[{p}] {r['pairs']} pairs @ {r['pair_rate_hz']} Hz: total ms {r['total_ms']} | pixels ms {r['pixels_ms']} | "
              f"rest ms {r['rest_ms']} | CPU ms/pair {r['cpu_ms_per_pair']} = {r['cores']} cores | found {r['found']} {extra}")
    if "cpu" in res and "gpu" in res:
        res["compare"] = compare(res["cpu"], res["gpu"])
        print("sightings cpu vs gpu:", res["compare"])
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
