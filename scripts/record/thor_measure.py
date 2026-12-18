"""Measure the session recorder's cost on this machine (written for the Thor; runs on the Mac too). Read-only on the
robot: nothing moves; the speaker is used only with --loopback.

    cd ~/roplay_src && source ~/app/env.sh ~/app     # (the voice process's environment)
    python3 scripts/record/thor_measure.py --seconds 60 --out /tmp/rec_measure.json [--gdk] [--loopback]

What it measures (one JSON, printed and written to --out):
  encoders   which video encoders work here (nvv4l2 / nvenc / videotoolbox / x264 / jpeg), and for each one that does:
             the encoder process's CPU (% of one core) and ours for 640x400 RGB at 15 Hz for 15 s
  recorder   a synthetic live load through the real recorder and taps for --seconds: 6-channel 16 kHz mic in 20 ms
             chunks + the beamformed mono, TTS chunks, robot state at 30 Hz (GDK reads with --gdk, else a fake robot),
             the head camera at 15 Hz (640x400) through the picked encoder, 2 model requests a second, 20 log lines a
             second. Reported: writer / sampler thread CPU, the whole process's CPU and RSS delta vs. the same run
             with the recorder off, MB per minute, queue peak, drops
  turn       the brain's turn time with the recorder on vs off (stub brain, scripted decider: the hook cost alone)
  gdk        (--gdk) one joint-state + end-state read: p50 / p99 ms (what the 30 Hz sampler pays per sample)
  loopback   (--loopback, the voice process must be stopped) a click through the HAL speaker, found on the raw mic's
             reference channel: the HAL's speaker-to-capture latency, the one offset the recorder can't see itself
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def proc_cpu() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def rss_mb() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024.0 * 1024.0) if sys.platform == "darwin" else r / 1024.0


def encoders(folder: Path, seconds: float = 15.0) -> dict:
    from roplay.recording import video

    out = {}
    for enc in video.ORDER:
        ok = video._trial(enc, folder)
        d = {"works": ok}
        if ok:
            vs = video.VideoStream(folder / f"enc_{enc}", "cam", enc)
            frame = (np.random.default_rng(0).integers(0, 255, (400, 640, 3))).astype(np.uint8)
            t_end, c0 = time.time() + seconds, time.thread_time()
            n = 0
            while time.time() < t_end:
                vs.write(time.time(), frame if n % 2 else frame[::-1].copy())
                n += 1
                time.sleep(1 / 15.0)
            ours = time.thread_time() - c0
            pid = vs.proc.pid if vs.proc is not None else None
            if vs.proc is not None:
                vs.proc.stdin.close()
                _, _, ru = os.wait4(pid, 0)
                vs.proc.returncode = 0
                enc_cpu = ru.ru_utime + ru.ru_stime
            else:
                enc_cpu = 0.0
            vs.proc = None
            info = vs.close()
            size = sum(p.stat().st_size for p in (folder / f"enc_{enc}").rglob("*") if p.is_file())
            d.update(frames=n, encoder_cpu_pct=round(100 * enc_cpu / seconds, 2), our_cpu_pct=round(100 * ours / seconds, 2),
                     mb_per_min=round(size / 1e6 * 60 / seconds, 2), cpu_encode=info["cpu_encode"])
        out[enc] = d
    return out


def load(rec_on: bool, seconds: float, folder: Path, gdk_robot=None, encoder=None) -> dict:
    from roplay.embodiment.profile import load_profile
    from roplay.orchestrator.decider import Decision, ScriptedDecider
    from roplay.recording import taps
    from roplay.recording.fake_session import FakeHalSpeaker, FakeSegmenter
    from roplay.recording.session import SessionRecorder
    from roplay.robot.fake import FakeRobot
    import logging

    rec = SessionRecorder(folder, "measure", period_s=0.2, encoder=encoder) if rec_on else None
    seg, spk = FakeSegmenter(), FakeHalSpeaker()
    robot = gdk_robot or FakeRobot(load_profile("agibot_g2_omnipicker"))
    dec = ScriptedDecider(lambda m: Decision("Sure, getting it now.", "fetch", {"item": "can"}))
    lane = type("Lane", (), {})()
    frame = (np.random.default_rng(1).integers(0, 255, (400, 640, 3))).astype(np.uint8)
    lane.frames = lambda: (time.monotonic(), frame)
    lg = logging.getLogger("roplay.voice")
    lg.setLevel(logging.INFO)
    if rec is not None:
        taps.tap_segmenter(seg, rec)
        taps.tap_speaker(spk, rec)
        taps.tap_lane(lane, rec)
        taps.tap_decider(dec, rec)
        h = taps.LogTap(rec)
        logging.getLogger("roplay").addHandler(h)
        taps.StateSampler(rec, robot, hz=30.0)
    stop = threading.Event()
    msgs = [{"role": "system", "content": "x" * 6000}] + [{"role": "user", "content": "Customer: a can please\n[state]" + "y" * 400}] * 12
    tools = [{"type": "function", "function": {"name": f"t{i}", "parameters": {"type": "object"}}} for i in range(20)]

    def mic():
        n = 320
        t0 = time.time()
        k = 0
        while not stop.is_set():
            seg.feed(16000, 6, time.time(), np.zeros((n, 6), "<i2").tobytes())
            k += 1
            d = t0 + k * n / 16000 - time.time()
            if d > 0:
                time.sleep(d)

    def speaker():
        while not stop.is_set():
            spk._publish(np.zeros(1600, "<i2").tobytes())
            time.sleep(0.1)

    def cam():
        while not stop.is_set():
            lane.frames()
            time.sleep(1 / 15.0)

    def brain():
        while not stop.is_set():
            for _ in dec.open_chunks(msgs, tools)[0]:
                pass
            time.sleep(0.5)

    def logs():
        while not stop.is_set():
            lg.info("[voice] tool    fetch(item=can) done in 3.1 s")
            time.sleep(0.05)

    c0, r0 = proc_cpu(), rss_mb()
    th = [threading.Thread(target=f, daemon=True) for f in (mic, speaker, cam, brain, logs)]
    for x in th:
        x.start()
    time.sleep(seconds)
    stop.set()
    for x in th:
        x.join(timeout=2)
    out = {"process_cpu_pct": round(100 * (proc_cpu() - c0) / seconds, 2), "rss_mb_delta": round(rss_mb() - r0, 1)}
    if rec is not None:
        s = rec.close()
        logging.getLogger("roplay").removeHandler(h)
        out.update(writer_cpu_pct=s["writer_cpu_pct_of_core"], mb_per_min=s["mb_per_min"], max_queue=s["max_queue"],
                   max_queued_mb=s["max_queued_mb"], dropped=s["dropped"], sampler=s.get("sampler"),
                   files={k: {kk: v.get(kk) for kk in ("seconds", "frames", "rows", "encoder", "cpu_encode")}
                          for k, v in s["files"].items()})
    return out


def turn_cost(n: int = 30) -> dict:
    from roplay.orchestrator.decider import Decision, ScriptedDecider
    from roplay.recording import taps
    from roplay.recording.session import SessionRecorder
    from roplay.voice.brain_link import stub_brain

    def run(on: bool):
        dec = ScriptedDecider(lambda m: Decision("Here you go."))
        brain = stub_brain("fast_food_counter", "hothead", decider=dec)
        rec = None
        if on:
            rec = SessionRecorder(tempfile.mkdtemp(), "turn", period_s=0.2)
            taps.tap_decider(brain.decider, rec)
            taps.tap_brain(brain, rec)
        ts = []
        for i in range(n):
            t0 = time.perf_counter()
            brain.hear(f"a burger please {i}")
            ts.append(1e3 * (time.perf_counter() - t0))
        if rec is not None:
            rec.close()
            shutil.rmtree(rec.dir, ignore_errors=True)
        return float(np.median(ts))
    off, on = run(False), run(True)
    off2 = run(False)
    return {"turn_ms_off": round(min(off, off2), 3), "turn_ms_on": round(on, 3),
            "added_ms_per_turn": round(on - min(off, off2), 3)}


def gdk_reads(n: int = 300):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "roplay/runtime/g2"))
    from g2common import gdk, joints  # noqa: E402

    with gdk() as g:
        robot = g.Robot()
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            joints(robot)
            robot.get_end_state()
            ts.append(1e3 * (time.perf_counter() - t0))
            time.sleep(1 / 30.0)
    return {"read_ms_p50": round(float(np.percentile(ts, 50)), 3), "read_ms_p99": round(float(np.percentile(ts, 99)), 3)}


def loopback() -> dict:
    """A 10 ms click through the HAL speaker; its first sample on the raw capture's reference channel (ch 4)."""
    from roplay.runtime.g2.voice.hal_audio import HalMic, HalSpeaker
    from roplay.voice.types import Audio

    got = []

    class Seg:
        def feed(self, rate, ch, t, pcm):
            x = np.frombuffer(pcm, "<i2").reshape(-1, ch)
            got.append((t, len(x), int(np.argmax(np.abs(x[:, min(4, ch - 1)]))), int(np.max(np.abs(x[:, min(4, ch - 1)])))))
    HalMic(Seg())
    spk = HalSpeaker(volume=None)
    time.sleep(1.0)
    out = []
    for _ in range(5):
        got.clear()
        click = np.zeros(1600, np.float32)
        click[:160] = 0.5
        spk.play(Audio(click, 16000))
        time.sleep(1.0)
        t_play = spk.played[0][0] if spk.played else None
        spk.mark()
        hits = [(t - n / 16000 + i / 16000) for t, n, i, peak in got if peak > 3000]
        if t_play and hits:
            out.append(hits[0] - t_play)
    return {"speaker_to_ref_ms": [round(1e3 * x, 1) for x in out],
            "median_ms": round(1e3 * float(np.median(out)), 1) if out else None}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--out", default="/tmp/rec_measure.json")
    ap.add_argument("--gdk", action="store_true", help="read the robot's joints through the GDK (read-only)")
    ap.add_argument("--loopback", action="store_true", help="play a click through the HAL speaker (voice process off)")
    ap.add_argument("--skip-encoders", action="store_true")
    a = ap.parse_args()
    folder = Path(tempfile.mkdtemp(prefix="rec_measure_"))
    res = {"host": os.uname().nodename, "cpus": os.cpu_count(), "affinity": sorted(os.sched_getaffinity(0))
           if hasattr(os, "sched_getaffinity") else None}
    if not a.skip_encoders:
        res["encoders"] = encoders(folder)
        print(json.dumps(res["encoders"], indent=1))
    from roplay.recording import video

    enc = video.pick(folder)
    res["encoder_picked"] = enc
    robot = None  # (the synthetic load samples a fake robot; --gdk times the real read the sampler would make)
    if a.gdk:
        res["gdk"] = gdk_reads()
    res["recorder_off"] = load(False, a.seconds, folder)
    res["recorder_on"] = load(True, a.seconds, folder, robot, enc)
    res["added"] = {"process_cpu_pct": round(res["recorder_on"]["process_cpu_pct"] - res["recorder_off"]["process_cpu_pct"], 2),
                    "rss_mb": round(res["recorder_on"]["rss_mb_delta"] - res["recorder_off"]["rss_mb_delta"], 1)}
    res["turn"] = turn_cost()
    if a.loopback:
        res["loopback"] = loopback()
    print(json.dumps(res, indent=1, default=str))
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    shutil.rmtree(folder, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
