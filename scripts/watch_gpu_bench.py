"""The person watch's numpy path vs its GPU path (roplay.rally.watch_gpu) on the real recordings: equivalence and cost.

    ROPLAY_TWIN_STALE_OK=1 python scripts/watch_gpu_bench.py [--data DIR] [--t-max S] [--backends numpy,gpu]
        [--contend] [--json OUT]

DIR holds the three 12-15 watch recordings (*_watchrec_empty, *_walk, *_approach: head depth + both LiDARs). The mask
is learned from the empty run's first --learn-s s by each backend (and the two masks compared); then every run is
replayed (watch_replay.replay: each frame at its arrival, points(now) every 10 ms) by each backend. Prints per source
the wall ms and the process CPU ms per update (p50 / p90 / p99), GPU memory (the CUDA context's cost: device free
memory before / after the first CUDA call; torch's own allocations), and the equivalence: same per-check verdict
(a point under 1.1 m or not), nearest distance within a voxel, same clumps per frame.

--contend: an Edge-LLM generation loop at the same time (POST http://127.0.0.1:18090/v1/chat/completions, model
"local", max_tokens 200), as voice + the LLM share the Thor's GPU. gpu = CUDA if torch sees one, else torch on the CPU.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import resource
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

NEAR_M = 1.1  # rally person_reach_m
VOXEL_TOL_M = 0.05  # head_depth.VOXEL: "nearest distances within a voxel"
LLM_URL = "http://127.0.0.1:18090/v1/chat/completions"
BURN = ("import torch\nx = torch.randn(4096, 4096, device='cuda', dtype=torch.float16)\n"
        "while True:\n    y = x @ x\n    torch.cuda.synchronize()\n")


def _pct(xs):
    if not len(xs):
        return None
    return [round(float(np.percentile(xs, q)), 2) for q in (50, 90, 99)]


def _avail_mb():
    """MemAvailable (MB) from /proc/meminfo: on the Thor the GPU shares the RAM, so a CUDA context shows here."""
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        return None
    return None


def _rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024.0 if sys.platform != "darwin" else r / 1024.0 / 1024.0


class Timed:
    """A PersonWatch whose update / update_points record wall and process CPU ms per source."""

    def __init__(self, watch):
        self.w = watch
        self.ms, self.cpu = {}, {}
        for name in ("update", "update_points"):
            setattr(self, name, self._wrap(getattr(watch, name), name))

    def _wrap(self, f, name):
        def g(*a, **k):
            src = "head_depth" if name == "update" else a[0]
            c0, t0 = time.process_time(), time.perf_counter()
            out = f(*a, **k)
            self.ms.setdefault(src, []).append((time.perf_counter() - t0) * 1e3)
            self.cpu.setdefault(src, []).append((time.process_time() - c0) * 1e3)
            return out
        return g

    def __getattr__(self, k):
        return getattr(self.w, k)


def contend_loop(stop: threading.Event, stats: dict) -> None:
    import urllib.request

    body = json.dumps({"model": "local", "max_tokens": 200,
                       "messages": [{"role": "user", "content": "Tell a long story about a robot playing ping pong."}]})
    while not stop.is_set():
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(LLM_URL, body.encode(), {"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=60).read()
            stats["done"] = stats.get("done", 0) + 1
            stats.setdefault("s", []).append(time.perf_counter() - t0)
        except Exception as e:  # noqa: BLE001
            stats["err"] = f"{type(e).__name__}: {e}"
            stop.wait(1.0)


def pack(data: str, out: str, t_max) -> int:
    """The recordings' unique frames (the getters' repeats dropped: load_recording dedupes them anyway) of the first
    t_max s, one compressed npz each, same names and fields: load_recording reads the copy as it reads the original."""
    import shutil

    from roplay.rally.watch_replay import load_recording

    for k in ("empty", "walk", "approach"):
        src = sorted(glob.glob(os.path.join(data, f"*_watchrec_{k}")))[-1]
        dst = os.path.join(out, os.path.basename(src))
        os.makedirs(dst, exist_ok=True)
        shutil.copy(os.path.join(src, "meta.json"), dst)
        _, frames = load_recording(src, t_max=t_max)
        n: dict = {}
        for fr in frames:
            i = n[fr.source] = n.get(fr.source, 0) + 1
            kw = {"depth": fr.data} if fr.source == "head_depth" else {"points": fr.data.astype(np.float32)}
            np.savez_compressed(os.path.join(dst, f"{fr.source}_{i:05d}.npz"), stamp=fr.stamp, arrival=fr.arrival,
                                joints=json.dumps(fr.joints), **kw)
        print(dst, n)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/robot/pp_1215"))
    ap.add_argument("--t-max", type=float, default=None, help="only the first S s of each run")
    ap.add_argument("--learn-s", type=float, default=5.0)
    ap.add_argument("--backends", default="numpy,gpu")
    ap.add_argument("--runs", default="empty,walk,approach", help="which recordings (*_watchrec_<name>)")
    ap.add_argument("--mask-run", default="empty", help="the recording whose first --learn-s s learn the mask")
    ap.add_argument("--contend", action="store_true")
    ap.add_argument("--burn", action="store_true", help="a GPU matmul loop in another process (contention without "
                    "an Edge-LLM server: the desktop)")
    ap.add_argument("--json", default=None)
    ap.add_argument("--pack", default=None, help="write a slim copy of the three runs here (unique frames of the "
                    "first --t-max s, compressed) for /data/roplay/bench, and exit")
    a = ap.parse_args(argv)
    if a.pack:
        return pack(a.data, a.pack, a.t_max)
    burner = None
    if a.burn:
        import subprocess

        burner = subprocess.Popen([sys.executable, "-c", BURN])
        time.sleep(3.0)

    import watch_replay as WR

    from roplay.rally import watch_gpu
    from roplay.rally.scene_mask import learn_from_frames
    from roplay.rally.watch_replay import load_recording, replay

    runs = {k: sorted(glob.glob(os.path.join(a.data, f"*_watchrec_{k}")))[-1] for k in a.runs.split(",")}
    empty = sorted(glob.glob(os.path.join(a.data, f"*_watchrec_{a.mask_run}")))[-1]
    meta, learn = load_recording(empty, t_max=a.learn_s)
    loaded = {k: load_recording(v, t_max=a.t_max)[1] for k, v in runs.items()}
    t0e = learn[0].arrival if learn else 0.0
    if a.mask_run in loaded:
        loaded[a.mask_run] = [f for f in loaded[a.mask_run] if f.arrival - t0e > a.learn_s]  # after the learning
    report = {"runs": runs, "frames": {k: len(v) for k, v in loaded.items()}, "backends": {}}

    stop, cstats = threading.Event(), {}
    if a.contend:
        th = threading.Thread(target=contend_loop, args=(stop, cstats), daemon=True)
        th.start()
    results = {}
    for be in a.backends.split(","):
        mode = "0" if be == "numpy" else os.environ.get("ROPLAY_BENCH_GPU_MODE", "auto")
        if be != "numpy":
            try:
                import torch

                mode = mode if torch.cuda.is_available() else "torch-cpu"
            except ImportError:
                print("gpu backend: torch not installed", file=sys.stderr)
                continue
        os.environ[watch_gpu.ENV] = mode
        mem = {}
        if be != "numpy" and mode != "torch-cpu":
            import torch

            rss0, av0 = _rss_mb(), _avail_mb()
            torch.zeros(1, device="cuda")  # the context (lazy module loading: kernels load as first used)
            free0, tot = torch.cuda.mem_get_info()
            mem = {"rss_before_cuda_mb": round(rss0, 1), "rss_after_context_mb": round(_rss_mb(), 1),
                   "context_mb_meminfo": None if av0 is None else round(av0 - _avail_mb(), 1),
                   "after_init_free_mb": round(free0 / 2**20, 1), "total_mb": round(tot / 2**20, 1)}
        watch, paddle = WR.build_watch(meta)
        tw = time.perf_counter()
        backend = watch.warm()
        warm_s = time.perf_counter() - tw
        tl = time.perf_counter()
        mask, why = learn_from_frames(watch, learn, paddle)
        learn_s = time.perf_counter() - tl
        if mask is None:
            print(f"{be}: mask refused: {why}", file=sys.stderr)
            return 1
        watch.scene_mask = mask
        per = {}
        timed = Timed(watch)
        for k, frames in loaded.items():
            for s in watch.latest:
                watch.latest[s] = (-np.inf, [])
            per[k] = replay(timed, frames, paddle=paddle)
        eng = watch._engine()
        out = {"backend": backend, "backend_after": watch.backend,  # a GPU error mid-run -> numpy (see stderr)
               "overflow_reruns": getattr(eng, "overflows", None), "warm_s": round(warm_s, 2), "learn_s": round(learn_s, 2), "mask": why,
               "wall_ms_p50_p90_p99": {s: _pct(v) for s, v in timed.ms.items()},
               "cpu_ms_p50_p90_p99": {s: _pct(v) for s, v in timed.cpu.items()},
               "false_person_frac": {k: round(r.false_person_frac(NEAR_M), 4) for k, r in per.items()},
               "frame_frac_near": {k: {s: round(x, 4) for s, x in r.frame_frac_near(NEAR_M).items()}
                                   for k, r in per.items()}}
        if mem:
            import torch

            free1, _ = torch.cuda.mem_get_info()
            try:
                import subprocess

                q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                                   capture_output=True, text=True, timeout=10).stdout
                mem["nvidia_smi_this_process"] = [ln for ln in q.splitlines() if ln.startswith(f"{os.getpid()},")]
            except (OSError, subprocess.SubprocessError):
                pass
            mem.update({"rss_after_mb": round(_rss_mb(), 1),
                        "context_plus_run_mb_meminfo": None if av0 is None else round(av0 - _avail_mb(), 1),
                        "torch_max_allocated_mb":
                        round(torch.cuda.max_memory_allocated() / 2**20, 1),
                        "torch_reserved_mb": round(torch.cuda.memory_reserved() / 2**20, 1),
                        "free_after_run_mb": round(free1 / 2**20, 1)})
            out["gpu_mem"] = mem
        report["backends"][be] = out
        results[be] = (per, mask)
        print(json.dumps({be: out}, default=str), flush=True)
    stop.set()
    if burner is not None:
        burner.kill()
    if a.contend:
        report["contend"] = {"generations": cstats.get("done", 0), "err": cstats.get("err"),
                             "gen_s_p50": _pct(cstats.get("s", []))}

    if "numpy" in results and len(results) > 1:
        other = next(b for b in results if b != "numpy")
        (pa, ma), (pb, mb) = results["numpy"], results[other]
        eq = {"mask_equal": all(np.array_equal(ma.keys.get(s, []), mb.keys.get(s, [])) for s in
                                set(ma.keys) | set(mb.keys))}
        for k in pa:
            ca, cb = pa[k].checks, pb[k].checks
            n = min(len(ca), len(cb))
            va = np.array([d < NEAR_M for _, d, _ in ca[:n]])
            vb = np.array([d < NEAR_M for _, d, _ in cb[:n]])
            da = np.array([d for _, d, _ in ca[:n]])
            db = np.array([d for _, d, _ in cb[:n]])
            fin = np.isfinite(da) & np.isfinite(db)
            same_inf = np.array_equal(np.isfinite(da), np.isfinite(db))
            fa, fb = pa[k].frames, pb[k].frames
            same_frames = len(fa) == len(fb) and all(
                len(x.points) == len(y.points) and all(np.array_equal(p.pos_table_m, q.pos_table_m)
                                                       for p, q in zip(x.points, y.points)) for x, y in zip(fa, fb))
            diff_frames = sum(1 for x, y in zip(fa, fb) if len(x.points) != len(y.points) or not all(
                np.allclose(p.pos_table_m, q.pos_table_m, atol=1e-9) for p, q in zip(x.points, y.points)))
            eq[k] = {"checks": [len(ca), len(cb)], "verdict_diffs": int((va != vb).sum()),
                     "nearest_max_diff_m": float(np.max(np.abs(da[fin] - db[fin]))) if fin.any() else 0.0,
                     "within_voxel": bool((np.abs(da[fin] - db[fin]) <= VOXEL_TOL_M).all()) and same_inf,
                     "frames_identical": bool(same_frames), "frames_differing": int(diff_frames)}
        report["equivalence"] = eq
        print(json.dumps({"equivalence": eq}), flush=True)
    if a.contend:
        print(json.dumps({"contend": report["contend"]}), flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
