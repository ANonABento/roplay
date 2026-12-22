"""The recorder's taps: today's objects, wrapped from the outside (instance attributes; no edit in their files).

| what                    | tapped at                                                | on whose thread           | cost per call |
|-------------------------|----------------------------------------------------------|---------------------------|---------------|
| mic, raw (4 mics + 2 ref)| `Segmenter.feed(rate, ch, t, pcm)` (the HAL callback)    | the mic's rclpy callback  | 1 append      |
| mic, beamformed/cleaned | `Segmenter._window(w, t, ...)` (what the VAD hears)      | same                      | 1 append      |
| TTS as played (echo ref)| `HalSpeaker._publish(chunk)`, its play time from `played`| the speaker worker        | 1 append      |
| TTS (other AudioOut)    | `out.play(audio)` (queue time, not play time: noted)     | the reply                 | 1 append      |
| STT partial / final     | `listener.on_partial` / `on_final` (chained)             | the STT worker            | 1 append      |
| brain turns             | `brain.hear` / `brain.see` (start, end, what it did)     | the brain's turn          | 2 appends     |
| model requests/replies  | the innermost decider's `open_chunks` / `decide`         | the turn / the prefetch   | a shallow copy of the messages list + 1 append; 1 list append per streamed chunk |
| tool calls + receipts   | `brain.tb.call`                                          | the turn                  | 2 appends     |
| robot state 30-50 Hz    | its own sampler thread (reads only: GDK joint states / the twin's arrays) | "rec-state", nice 10 | ~0.1 ms per sample (Mac twin) |
| head camera (+ depth)   | the sight lane's `frames` / `depth` (frames it reads anyway) | the lane              | 1 append      |
| twin cameras            | `robot.camera_frame` (frames anyone renders anyway), or a poll at a set rate ($ROPLAY_RECORD_CAMS, twin only) | caller / "rec-cams" | 1 append |
| log lines               | a logging.Handler on "roplay" (gate verdicts, receipts, barge, system, process lines) | the logger's caller | ~2 us |
| system mode, barge cuts | polled by the writer (attribute reads: `system.mode/why/changed_at`, `interrupt.cuts`) | the writer | 0 on any session thread |

Nothing on a 100 Hz control path is wrapped (servo ticks, gesture streams, the glance tick); no stop path is wrapped
(the reflex, the gate, the dead-man, GestureRunner.stop, the Interrupt's hooks, SystemState's hooks). Every wrapper
calls the original first-class: the original's result and exceptions pass through unchanged, and a failure inside the
tap itself is swallowed (counted in the recorder's `hook_errors`).
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

log = logging.getLogger("roplay.voice")
_local = threading.local()


def _rec(get) -> Any:
    """The recorder to hand a sample to: `get` is a recorder or a function returning the current one (or None)."""
    return get() if callable(get) and not hasattr(get, "event") else get


def _set(obj, name: str, fn) -> None:
    object.__setattr__(obj, name, fn)


# --- audio -----------------------------------------------------------------------------------------------------------
def tap_segmenter(seg, get) -> None:
    """Raw HAL capture (all channels: 4 mics + 2 speaker references on the G2) and the processed mono the VAD hears."""
    feed = seg.feed

    def fed(rate, channels, t, pcm, *a, **k):
        try:
            r = _rec(get)
            if r is not None:
                n = len(pcm) // (2 * max(1, int(channels)))
                r.audio("mic_raw", r.from_wall(t) - n / float(rate), int(rate), int(channels), pcm,
                        "HAL raw capture: channels 0-3 mics, 4+ speaker reference; t = arrival - chunk length "
                        "(the HAL's own capture latency is not in it: measure it with thor_measure.py)")
        except Exception:  # noqa: BLE001
            pass
        return feed(rate, channels, t, pcm, *a, **k)
    _set(seg, "feed", fed)
    window = getattr(seg, "_window", None)
    if window is None:
        return

    def win(w, t, *a, **k):
        try:
            r = _rec(get)
            if r is not None:
                r.audio("mic", r.from_wall(t) - len(w) / 16000.0, 16000, 1,
                        w,  # (float32 [-1, 1]: the writer converts it)
                        "beamformed / cleaned mono the VAD hears; t = arrival of its chunk - window length")
        except Exception:  # noqa: BLE001
            pass
        return window(w, t, *a, **k)
    _set(seg, "_window", win)


def tap_speaker(out, get) -> str:
    """The robot's own voice as played: the echo reference for a speech model. Returns how it was tapped."""
    publish = getattr(out, "_publish", None)
    if publish is not None and isinstance(getattr(out, "played", None), list):
        rate = int(getattr(out, "RATE", 16000) or 16000)

        def published(chunk, *a, **k):
            res = publish(chunk, *a, **k)
            try:
                r = _rec(get)
                if r is not None and out.played:
                    t_play = out.played[-1][0]
                    r.audio("tts", r.from_wall(t_play), rate, 1, chunk,
                            "speaker PCM as published to the HAL; t = its scheduled play time (before HAL latency)")
            except Exception:  # noqa: BLE001
                pass
            return res
        _set(out, "_publish", published)
        return "publish"
    play = getattr(out, "play", None)
    if play is None:
        return "none"

    def played(audio, *a, **k):
        try:
            r = _rec(get)
            if r is not None:
                r.audio("tts", r.now(), int(audio.rate), 1, audio.samples,
                        "TTS audio as queued for playback; t = queue time (this AudioOut has no play times)")
        except Exception:  # noqa: BLE001
            pass
        return play(audio, *a, **k)
    _set(out, "play", played)
    return "play"


def tap_listener(listener, get) -> None:
    """STT partials and finals (with the backend that made the final), chained in front of the existing hooks."""
    part, fin = listener.on_partial, listener.on_final

    def on_partial(text, *a, **k):
        try:
            r = _rec(get)
            if r is not None:
                r.event("stt.partial", text=text)
        except Exception:  # noqa: BLE001
            pass
        if part is not None:
            return part(text, *a, **k)

    def on_final(utt, tr, *a, **k):
        try:
            r = _rec(get)
            if r is not None:
                r.event("stt.final", text=tr.text, backend=getattr(tr, "backend", ""), language=getattr(tr, "language", None),
                        latency_s=round(float(getattr(tr, "latency_s", 0.0) or 0.0), 4), turn=getattr(utt, "stream_id", None),
                        t_begin=round(r.from_wall(utt.t_begin), 6), t_end=round(r.from_wall(utt.t_end), 6),
                        audio_s=round(utt.audio.seconds, 3), silence_ms=getattr(utt, "silence_ms", None),
                        end_reason=getattr(utt, "end_reason", ""))
        except Exception:  # noqa: BLE001
            pass
        if fin is not None:
            return fin(utt, tr, *a, **k)
    listener.on_partial, listener.on_final = on_partial, on_final


# --- the brain -------------------------------------------------------------------------------------------------------
def innermost(decider) -> Any:
    """The decider that talks to the model: down the wrappers' `inner` / `_inner` (PrefetchDecider, SeeingDecider)."""
    d, seen = decider, set()
    while id(d) not in seen:
        seen.add(id(d))
        try:
            v = object.__getattribute__(d, "__dict__")
        except AttributeError:
            break
        nxt = v.get("inner", v.get("_inner"))
        if nxt is None:
            break
        d = nxt
    return d


PARAMS = ("model", "url", "temperature", "max_tokens", "timeout")


def _params(d) -> Dict[str, Any]:
    v = getattr(d, "__dict__", {})
    p = {k: v[k] for k in PARAMS if k in v}
    if "extra" in v:
        p["extra"] = dict(v["extra"] or {})
    if isinstance(v.get("stop"), list):
        p["stop"] = list(v["stop"])
    dia = v.get("dialect")
    if dia is not None:
        p["dialect"] = getattr(dia, "name", type(dia).__name__)
    p["decider"] = type(d).__name__
    return p


def _snapshot(messages) -> List[dict]:
    return [dict(m) if isinstance(m, dict) else m for m in messages]


def tap_decider(decider, get) -> Any:
    """Every model request (messages, tools, sampling params) and its reply, at the innermost decider: what the model
    was really sent, frames included. Returns the decider tapped."""
    d = innermost(decider)
    oc = getattr(d, "open_chunks", None)
    dec = getattr(d, "decide", None)

    def opened(messages, tools, *a, **k):
        if getattr(_local, "inside", False):
            return oc(messages, tools, *a, **k)
        r, rid = None, None
        try:
            r = _rec(get)
            if r is not None:
                rid = r.llm_request("stream", _snapshot(messages), tools, _params(d))
        except Exception:  # noqa: BLE001
            r = None
        _local.inside = True
        try:
            chunks, close = oc(messages, tools, *a, **k)
        finally:
            _local.inside = False
        if r is None or rid is None:
            return chunks, close
        return _replied(chunks, r, rid), close

    def decided(messages, tools, *a, **k):
        if getattr(_local, "inside", False):
            return dec(messages, tools, *a, **k)
        r, rid = None, None
        try:
            r = _rec(get)
            if r is not None:
                rid = r.llm_request("decide", _snapshot(messages), tools, _params(d))
        except Exception:  # noqa: BLE001
            r = None
        _local.inside = True
        try:
            out = dec(messages, tools, *a, **k)
        finally:
            _local.inside = False
        if r is not None and rid is not None:
            try:
                r.llm_reply(rid, None, {"content": getattr(out, "say", ""), "calls": list(getattr(out, "calls", []) or []),
                                        "tool": getattr(out, "tool", None), "args": dict(getattr(out, "args", {}) or {}),
                                        "latency_s": getattr(out, "latency_s", None), "usage": getattr(out, "raw", None),
                                        "complete": True})
            except Exception:  # noqa: BLE001
                pass
        return out

    if oc is not None:
        _set(d, "open_chunks", opened)
    if dec is not None:
        _set(d, "decide", decided)
    return d


def _replied(chunks, r, rid):
    got: List[dict] = []
    t_first = None
    complete = False
    try:
        for c in chunks:
            if t_first is None:
                t_first = r.now()
            got.append(c)
            yield c
        complete = True
    finally:
        try:
            r.llm_reply(rid, t_first, {"chunks": got, "complete": complete})
        except Exception:  # noqa: BLE001
            pass


def _receipt(res) -> Dict[str, Any]:
    out = {"status": getattr(res, "status", None), "say": getattr(res, "say", None)}
    data = getattr(res, "data", None)
    if isinstance(data, dict):
        out["data"] = data  # (serialised by the writer: numbers, strings, small lists; anything else as text)
    return out


def tap_brain(brain, get) -> None:
    """A brain's turns (hear / see: start, end, what was said and called) and its tool calls with their receipts."""
    for name in ("hear", "see"):
        fn = getattr(brain, name, None)
        if fn is None:
            continue

        def turned(arg, *a, _fn=fn, _name=name, **k):
            r, tid = None, None
            try:
                r = _rec(get)
                if r is not None:
                    tid = next(r._ids)
                    r.turn = tid
                    r.event("brain.turn", turn=tid, via=_name, text=arg if isinstance(arg, str) else None,
                            phase="start")
            except Exception:  # noqa: BLE001
                r = None
            res = None
            try:
                res = _fn(arg, *a, **k)
                return res
            finally:
                if r is not None:
                    try:
                        steps = [{"say": s.decision.say, "tool": s.decision.tool, "args": s.decision.args,
                                  "status": getattr(s.receipt, "status", None)} for s in getattr(res, "steps", []) or []]
                        r.event("brain.turn", turn=tid, via=_name, phase="end", steps=steps,
                                ok=res is not None)
                        if r.turn == tid:
                            r.turn = None
                    except Exception:  # noqa: BLE001
                        pass
        _set(brain, name, turned)
    tb = getattr(brain, "tb", None)
    call = getattr(tb, "call", None)
    if call is None:
        return

    def called(*a, **k):
        r = None
        try:
            r = _rec(get)
            if r is not None:
                name = a[0] if a else k.get("name")
                args = a[1] if len(a) > 1 else k.get("args")
                r.event("tool.call", tool=name, args=dict(args or {}), turn=r.turn)
        except Exception:  # noqa: BLE001
            r = None
        res = call(*a, **k)
        if r is not None:
            try:
                r.event("tool.result", tool=a[0] if a else k.get("name"), turn=r.turn, **_receipt(res))
            except Exception:  # noqa: BLE001
                pass
        return res
    _set(tb, "call", called)


# --- logs ------------------------------------------------------------------------------------------------------------
SKIP_LOG = ("[voice] level", "[voice] partial", "[voice] record")  # the mic meter (the audio has it), partials (tapped)


class LogTap(logging.Handler):
    """Every INFO+ line under the "roplay" logger, raw (formatted by the writer): the gate's and rehearsal's verdicts,
    pick receipts, barge-ins, system mode lines, process lines. The emit is one append."""

    def __init__(self, get):
        super().__init__(logging.INFO)
        self.get = get

    def handle(self, record):  # (no handler lock: one deque append)
        if record.levelno < self.level:
            return False
        try:
            r = _rec(self.get)
            if r is not None:
                r.event("log", t=record.created and r.from_wall(record.created), _rec=record)
        except Exception:  # noqa: BLE001
            pass
        return True

    def emit(self, record):  # pragma: no cover (handle() does it)
        self.handle(record)


def format_log(fields: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The writer's side of LogTap: the record -> {logger, level, msg}; None for the lines skipped."""
    rec = fields.pop("_rec", None)
    if rec is None:
        return fields
    try:
        msg = rec.getMessage()
    except Exception:  # noqa: BLE001
        msg = str(rec.msg)
    if msg.startswith(SKIP_LOG):
        return None
    return {"logger": rec.name, "level": rec.levelname, "msg": msg}


# --- operator / barge: read by the writer ----------------------------------------------------------------------------
def poll_system(rec, system) -> None:
    """The console's PAUSE / RESUME / STOP / Go as the voice follows them (SystemState: mode, why, changed_at)."""
    last = {"mode": None, "at": None}

    def read():
        mode, why, at = system.mode, system.why, system.changed_at
        if mode != last["mode"] or at != last["at"]:
            last["mode"], last["at"] = mode, at
            rec.event("operator.system", t=rec.from_wall(at), mode=mode, why=why)
    rec.poll(read)


def poll_interrupt(rec, interrupt) -> None:
    """Every barge-in cancel (Interrupt.cuts: time, why, source, the words, the job it cut)."""
    seen = {"n": id(interrupt.cuts[-1]) if interrupt.cuts else None}

    def read():
        cuts = list(interrupt.cuts)
        if not cuts:
            return
        k = len(cuts)
        for i in range(len(cuts) - 1, -1, -1):
            if id(cuts[i]) == seen["n"]:
                k = i + 1
                break
        else:
            k = 0
        for c in cuts[k:]:
            rec.event("barge.cut", t=rec.from_wall(c.get("t", 0.0)), why=c.get("why"), source=c.get("source"),
                      text=c.get("text"), job=c.get("job"))
        seen["n"] = id(cuts[-1])
    rec.poll(read)


# --- robot state -----------------------------------------------------------------------------------------------------
def state_reader(robot):
    """(columns, read() -> float32 row) for this robot: the 21-d G2 vector (factory/episodes/adapter.py), the gripper
    efforts, head joints, the base pose, and (real G2: one GDK read) every joint's effort. Reads only."""
    from roplay.factory.episodes.adapter import GRIPPERS, G2_NAMES, G2Adapter

    prof = robot.profile
    ad = G2Adapter(prof)
    head = list(prof.groups.get("head", [])) if hasattr(prof, "groups") else []
    cols = [f"state.{n}" for n in G2_NAMES] + [f"effort.{g}" for g in GRIPPERS] + [f"head.{n}" for n in head] \
        + ["base.x", "base.y", "base.yaw"]
    real = hasattr(robot, "g2") and hasattr(robot, "robot") and hasattr(robot.g2, "joints")
    if real:
        cols += [f"joint_effort.{n}" for n in ad.joints]
        drive = getattr(robot, "drive", None)

        def read():
            js = robot.g2.joints(robot.robot)  # one GDK read: positions + efforts
            ends = robot.robot.get_end_state()
            j = {n: float(js[n]["position"]) for n in ad.joints}
            g, e = {}, []
            for name in GRIPPERS:
                st = ends[f"{name.split('_')[0]}_end_state"]["end_states"][0]
                g[name] = float(st["position"])
                e.append(float(st["effort"]))
            hq = [float(js[n]["position"]) for n in head]
            base = list(drive.pose()) if drive is not None else [0.0, 0.0, 0.0]
            eff = [float(js[n].get("effort") or 0.0) for n in ad.joints]
            return np.concatenate([ad.to_vector(j, g), e, hq, base, eff]).astype(np.float32)
        return cols, read

    def read():
        v = ad.read_state(robot)
        e = [float((robot.end_effector_state(n).effort or [0.0])[0]) for n in GRIPPERS]
        hq = robot.joint_positions(head) if head else []
        try:
            base = list(robot.base_pose())
        except Exception:  # noqa: BLE001
            base = [0.0, 0.0, 0.0]
        return np.concatenate([v, e, hq, base]).astype(np.float32)
    return cols, read


class StateSampler:
    """The robot's state at `hz` on its own thread (nice 10 on Linux), stamped at the read's midpoint."""

    def __init__(self, rec, robot, hz: float = 30.0, nice: Optional[int] = 10):
        self.rec, self.hz, self.nice = rec, float(hz), nice
        self.cols, self.read = state_reader(robot)
        rec.state_columns(self.cols, {"hz": self.hz, "vector": "G2 21-d (roplay.factory.episodes.adapter)",
                                      "robot": type(robot).__name__})
        self.n = self.errors = 0
        self.cpu_s = 0.0
        self.read_ms: List[float] = []
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True, name="rec-state")
        self.thread.start()
        rec.on_close(self.close)

    def _run(self) -> None:
        import os
        import sys

        if self.nice is not None and sys.platform.startswith("linux"):
            try:
                os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), int(self.nice))
            except (AttributeError, OSError):
                pass
        period = 1.0 / self.hz
        nxt = time.monotonic()
        c0 = time.thread_time()
        while not self._stop.is_set():
            t0 = self.rec.now()
            try:
                row = self.read()
                t1 = self.rec.now()
                self.rec.state(0.5 * (t0 + t1), row)
                self.n += 1
                if len(self.read_ms) < 2000:
                    self.read_ms.append(1e3 * (t1 - t0))
            except Exception:  # noqa: BLE001 -- a missed sample, never a stop
                self.errors += 1
            nxt += period
            delay = nxt - time.monotonic()
            if delay < -period:  # fell behind (a stall): skip ahead, don't burst
                nxt = time.monotonic()
                delay = 0.0
            self._stop.wait(max(0.0, delay))
        self.cpu_s = time.thread_time() - c0

    def close(self) -> Dict[str, Any]:
        self._stop.set()
        self.thread.join(timeout=2.0)
        ms = sorted(self.read_ms)
        return {"sampler": {"rows": self.n, "errors": self.errors, "cpu_s": round(self.cpu_s, 4), "hz": self.hz,
                            "read_ms_p50": round(ms[len(ms) // 2], 3) if ms else None,
                            "read_ms_p99": round(ms[min(len(ms) - 1, int(0.99 * len(ms)))], 3) if ms else None}}


# --- cameras ---------------------------------------------------------------------------------------------------------
def tap_lane(lane, get) -> None:
    """The sight lane's head frames (colour, and depth read right after it): frames it reads anyway."""
    frames = getattr(lane, "frames", None)
    if callable(frames):
        def framed(*a, **k):
            fr = frames(*a, **k)
            try:
                r = _rec(get)
                if r is not None and fr is not None:
                    r.frame("head", r.now(), fr[1])
            except Exception:  # noqa: BLE001
                pass
            return fr
        _set(lane, "frames", framed)
    depth = getattr(lane, "depth", None)
    if callable(depth):
        def depthed(*a, **k):
            d = depth(*a, **k)
            try:
                r = _rec(get)
                if r is not None and d is not None:
                    img = getattr(d, "raw", None)
                    if img is None and getattr(d, "z", None) is not None:  # metres -> mm (0 = no reading)
                        img = np.clip(np.asarray(d.z) * 1000.0, 0, 65535).astype(np.uint16)
                    if img is not None:
                        r.frame("head_depth", r.now(), img, depth=True)
            except Exception:  # noqa: BLE001
                pass
            return d
        _set(lane, "depth", depthed)


CAM_KEYS = {"head_color": "head", "left_wrist_color": "wrist_left", "right_wrist_color": "wrist_right",
            "head_depth": "head_depth"}


def tap_camera_frame(robot, get, skip: Sequence[str] = ()) -> None:
    """The twin's `camera_frame`: every frame anyone renders, recorded once (by its stamp). `skip`: cameras recorded
    elsewhere (the head, when the sight lane's reads are tapped: one stream per camera)."""
    cf = robot.camera_frame
    last: Dict[str, Any] = {}

    def framed(name, *a, **k):
        f = cf(name, *a, **k)
        try:
            r = _rec(get)
            if r is not None and name not in skip and last.get(name) != f.stamp:
                last[name] = f.stamp
                cam = CAM_KEYS.get(name, name)
                r.frame(cam, r.now(), f.image, depth=f.is_depth)
        except Exception:  # noqa: BLE001
            pass
        return f
    _set(robot, "camera_frame", framed)


class CameraPoller:
    """Twin only: render the named cameras at their own rates on a thread ($ROPLAY_RECORD_CAMS="head_color:10,...")."""

    def __init__(self, rec, robot, spec: Dict[str, float]):
        self.rec, self.robot, self.spec = rec, robot, spec
        self._stop = threading.Event()
        self.n = 0
        self.thread = threading.Thread(target=self._run, daemon=True, name="rec-cams")
        self.thread.start()
        rec.on_close(self.close)

    def _run(self) -> None:
        nxt = {k: time.monotonic() for k in self.spec}
        while not self._stop.is_set():
            now = time.monotonic()
            for name, hz in self.spec.items():
                if now >= nxt[name]:
                    nxt[name] = now + 1.0 / max(0.1, hz)
                    try:
                        self.robot.camera_frame(name)  # (tapped: the tap records it)
                        self.n += 1
                    except Exception:  # noqa: BLE001
                        pass
            self._stop.wait(max(0.001, min(nxt.values()) - time.monotonic()))

    def close(self) -> Dict[str, Any]:
        self._stop.set()
        self.thread.join(timeout=2.0)
        return {"camera_poll": {"renders": self.n, "spec": self.spec}}


def parse_cams(spec: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for part in (spec or "").split(","):
        if not part.strip():
            continue
        name, _, hz = part.strip().partition(":")
        out[name] = float(hz or 10)
    return out
