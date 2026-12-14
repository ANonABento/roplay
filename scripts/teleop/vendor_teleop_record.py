"""Record episodes while someone drives robot 1 with the vendor's Pico teleop (GenieLink). Runs ON the Thor.

Read-only: it reads joints, grippers and cameras through the GDK and never sends a command. One episode per vendor
takeover: it starts when teleop_main_node logs "Takeover start detected" and ends when it logs
"enable_takeover -> false" / "disabling takeover" (the app releasing control, a reset, a stale-data cut). The
second before the start is kept too, so the still pose before the motion is in the episode.

    source ~/app/env.sh ~/app && python3 scripts/teleop/vendor_teleop_record.py [--out DIR] [--cam-hz 10]
    touch $OUT/STOP   # ends the recorder cleanly (an open episode is closed first)

Episode layout ($OUT/ep_NNN_<time>/):
    joints.npz   t_ns, names, position, velocity, effort (all joints, --joint-hz)
                 grip_t_ns, grip_left/right_position, grip_left/right_effort (the OmniPicker end states)
    cams/<cam>/<t_ns>.jpg   head colour + both wrist colours (--cam-hz, shrunk to --cam-width)
    meta.json    start/end, why it ended, counts, the log lines that cut it
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import threading
import time
from pathlib import Path

import numpy as np

TELEOP_LOG = "/data/logs/latest/teleop_main_node.INFO"
START_RE = re.compile(r"Takeover start detected")
STOP_RE = re.compile(r"enable_takeover -> false|disabling takeover")
PREROLL_S = 1.0
# The vendor's own cuts (a tracked pose jumped > 0.15 m, or stale/NaN headset data): control comes back by itself,
# so they don't end the attempt. "reset in progress" (the arm sent home) and a release do.
CUT_RE = re.compile(r"jump detected|raw hard-error|hard error|disabling takeover")
CUT_GRACE_S = 5.0


class LogFollower:
    """New lines of the vendor teleop log (follows the INFO symlink through rotations)."""

    def __init__(self, path: str):
        self.path, self.f, self.ino = path, None, None

    def _open(self) -> None:
        real = os.path.realpath(self.path)
        ino = os.stat(real).st_ino
        if ino != self.ino:
            if self.f:
                self.f.close()
            self.f, self.ino = open(real, "r", errors="replace"), ino
            self.f.seek(0, os.SEEK_END)

    def lines(self) -> list[str]:
        try:
            self._open()
        except OSError:
            return []
        return [ln.rstrip("\n") for ln in self.f.readlines()]


def _jpeg(img, width: int):
    import cv2

    raw = np.frombuffer(bytes(img.data), np.uint8)
    if raw.size == img.height * img.width * 3:
        bgr = cv2.cvtColor(raw.reshape(img.height, img.width, 3), cv2.COLOR_RGB2BGR)
    else:
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if bgr is None:
            return None
    if width and bgr.shape[1] > width:
        h = int(round(bgr.shape[0] * width / bgr.shape[1]))
        bgr = cv2.resize(bgr, (width, h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes() if ok else None


class Recorder:
    def __init__(self, g, out: Path, joint_hz: float, cam_hz: float, cam_width: int):
        self.g, self.out = g, out
        self.robot = g.Robot()
        self.cam_types = {"head_color": g.CameraType.kHeadColor, "hand_left_color": g.CameraType.kHandLeftColor,
                          "hand_right_color": g.CameraType.kHandRightColor}
        self.cam = g.Camera(list(self.cam_types.values()))  # never closed (close_camera can stop it for all)
        self.joint_dt, self.cam_dt, self.cam_width = 1.0 / joint_hz, 1.0 / cam_hz, cam_width
        self.lock = threading.Lock()
        self.ep = None  # the open episode: dict of lists + its dir
        self.pre_j = collections.deque()
        self.pre_c = collections.deque()
        self.n_eps = len(list(out.glob("ep_*")))
        self.quit = False

    # --- reading ---------------------------------------------------------------------
    def read_joints(self):
        t = time.time_ns()
        st = self.robot.get_joint_states()["states"]
        ends = self.robot.get_end_state()
        grip = {}
        for side in ("left", "right"):
            try:
                e = ends[f"{side}_end_state"]["end_states"][0]
                grip[side] = (float(e["position"]), float(e["effort"]))
            except Exception:  # noqa: BLE001 -- a missing end state is a gap, not a stop
                grip[side] = (float("nan"), float("nan"))
        return t, [s["name"] for s in st], [s["position"] for s in st], [s.get("velocity", np.nan) for s in st], \
            [np.nan if s.get("effort") is None else s["effort"] for s in st], grip

    def joint_loop(self) -> None:
        nxt = time.monotonic()
        while not self.quit:
            try:
                row = self.read_joints()
            except Exception as e:  # noqa: BLE001
                print(f"[rec] joint read failed: {e}", flush=True)
                time.sleep(0.2)
                continue
            with self.lock:
                if self.ep is not None:
                    self.ep["joints"].append(row)
                else:
                    self.pre_j.append(row)
                    while self.pre_j and row[0] - self.pre_j[0][0] > PREROLL_S * 1e9:
                        self.pre_j.popleft()
            nxt += self.joint_dt
            time.sleep(max(0.0, nxt - time.monotonic()))
            if time.monotonic() - nxt > 1.0:
                nxt = time.monotonic()

    def cam_loop(self) -> None:
        nxt = time.monotonic()
        while not self.quit:
            for name, ct in self.cam_types.items():
                try:
                    img = self.cam.get_latest_image(ct, 200)
                    jpg = _jpeg(img, self.cam_width) if img is not None else None
                    t = int(getattr(img, "timestamp_ns", 0)) or time.time_ns()
                except Exception as e:  # noqa: BLE001
                    print(f"[rec] {name} read failed: {e}", flush=True)
                    continue
                if jpg is None:
                    continue
                with self.lock:
                    if self.ep is not None:
                        self._save_frame(self.ep, name, t, jpg)
                    else:
                        self.pre_c.append((name, t, jpg))
                        while self.pre_c and time.time_ns() - self.pre_c[0][1] > PREROLL_S * 1e9:
                            self.pre_c.popleft()
            nxt += self.cam_dt
            time.sleep(max(0.0, nxt - time.monotonic()))
            if time.monotonic() - nxt > 1.0:
                nxt = time.monotonic()

    @staticmethod
    def _save_frame(ep, name: str, t: int, jpg: bytes) -> None:
        d = ep["dir"] / "cams" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{t}.jpg").write_bytes(jpg)
        ep["frames"][name] = ep["frames"].get(name, 0) + 1

    # --- episodes ----------------------------------------------------------------------
    def start(self, line: str) -> None:
        with self.lock:
            if self.ep is not None:
                return
            self.n_eps += 1
            d = self.out / f"ep_{self.n_eps:03d}_{time.strftime('%H%M%S')}"
            d.mkdir(parents=True)
            self.ep = {"dir": d, "joints": list(self.pre_j), "frames": {}, "start_ns": time.time_ns(),
                       "start_line": line}
            for name, t, jpg in self.pre_c:
                self._save_frame(self.ep, name, t, jpg)
            self.pre_j.clear()
            self.pre_c.clear()
        print(f"[rec] episode {d.name} started", flush=True)

    def mark(self, what: str) -> None:
        """A note on the open episode's timeline (vendor cuts and resumes), kept in meta.json."""
        with self.lock:
            if self.ep is not None:
                self.ep.setdefault("marks", []).append({"t_ns": time.time_ns(), "what": what})
        print(f"[rec] {what}", flush=True)

    def stop(self, why: str, line: str = "") -> None:
        with self.lock:
            ep, self.ep = self.ep, None
        if ep is None:
            return
        rows = ep["joints"]
        meta = {"start_ns": ep["start_ns"], "end_ns": time.time_ns(), "ended_by": why, "start_line": ep["start_line"],
                "end_line": line, "marks": ep.get("marks", []), "joint_rows": len(rows), "frames": ep["frames"], "source": "vendor GenieLink teleop",
                "robot": "robot 1 (G2, OmniPicker)", "recorder": "scripts/teleop/vendor_teleop_record.py"}
        if rows:
            names = rows[0][1]
            same = [r for r in rows if r[1] == names]
            np.savez_compressed(
                ep["dir"] / "joints.npz", t_ns=np.array([r[0] for r in same], np.int64), names=np.array(names),
                position=np.array([r[2] for r in same], float), velocity=np.array([r[3] for r in same], float),
                effort=np.array([r[4] for r in same], float),
                grip_left_position=np.array([r[5]["left"][0] for r in same]),
                grip_left_effort=np.array([r[5]["left"][1] for r in same]),
                grip_right_position=np.array([r[5]["right"][0] for r in same]),
                grip_right_effort=np.array([r[5]["right"][1] for r in same]))
            meta["seconds"] = round((same[-1][0] - same[0][0]) / 1e9, 2)
        (ep["dir"] / "meta.json").write_text(json.dumps(meta, indent=1))
        print(f"[rec] episode {ep['dir'].name} saved: {meta.get('seconds')} s, {len(rows)} joint rows, "
              f"frames {ep['frames']} ({why})", flush=True)


class Cutter:
    """Where attempts start and end, from the vendor teleop log's lines. A takeover start opens one; the arm sent
    home ("reset in progress") or a release ends it. A vendor cut (a tracked pose jumped > 0.15 m, stale or NaN
    headset data) does not: the vendor hands control back by itself ~2 s later, so the attempt goes on unless nothing
    comes back within CUT_GRACE_S (12-14: 11 of 41 recorded "episodes" were pieces split by such cuts)."""

    def __init__(self, rec, grace_s: float = CUT_GRACE_S):
        self.rec, self.grace_s = rec, grace_s
        self.pending = None  # (when, line) of a cut that may still resume

    def line(self, ln: str, now: float) -> None:
        if START_RE.search(ln):
            if self.pending is not None:
                self.rec.mark(f"resumed after {now - self.pending[0]:.1f} s")
                self.pending = None
            else:
                self.rec.start(ln[-160:])
        elif STOP_RE.search(ln):
            if CUT_RE.search(ln) and self.rec.ep is not None:
                if self.pending is None:
                    self.pending = (now, ln[-160:])
                    self.rec.mark("vendor cut: " + ln[-120:])
            else:
                self.pending = None
                self.rec.stop("takeover ended", ln[-160:])

    def tick(self, now: float) -> None:
        if self.pending is not None and now - self.pending[0] > self.grace_s:
            self.rec.stop("vendor cut, no resume", self.pending[1])
            self.pending = None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=f"/data/roplay/teleop_vendor/{time.strftime('%Y%m%d_%H%M%S')}")
    ap.add_argument("--joint-hz", type=float, default=50.0)
    ap.add_argument("--cam-hz", type=float, default=10.0)
    ap.add_argument("--cam-width", type=int, default=640)
    ap.add_argument("--test-s", type=float, default=0.0, help="record one episode of this length now, then exit")
    a = ap.parse_args(argv)

    import agibot_gdk as g

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if g.gdk_init() != g.GDKRes.kSuccess:
        raise SystemExit("gdk_init failed")
    time.sleep(1.5)  # DDS discovery
    rec = Recorder(g, out, a.joint_hz, a.cam_hz, a.cam_width)
    threads = [threading.Thread(target=rec.joint_loop, daemon=True), threading.Thread(target=rec.cam_loop, daemon=True)]
    for t in threads:
        t.start()
    print(f"[rec] recording to {out} (episodes follow the vendor takeover)", flush=True)
    log = LogFollower(TELEOP_LOG)
    cutter = Cutter(rec)
    t_end = time.monotonic() + a.test_s if a.test_s else None
    if t_end:
        time.sleep(PREROLL_S)
        rec.start("test")
    try:
        while True:
            if t_end and time.monotonic() > t_end:
                rec.stop("test done")
                break
            if (out / "STOP").exists():
                rec.stop("STOP file")
                break
            for ln in log.lines():
                cutter.line(ln, time.monotonic())
            cutter.tick(time.monotonic())
            time.sleep(0.1)
    except KeyboardInterrupt:
        rec.stop("interrupted")
    rec.quit = True
    time.sleep(0.3)
    print("[rec] done", flush=True)
    os._exit(0)  # skip gdk_release (GDK 4.1.5 can abort inside it; harmless, but noisy)


if __name__ == "__main__":
    raise SystemExit(main())
