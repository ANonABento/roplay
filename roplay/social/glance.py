"""The glance: a vision-language model looks at a short strip of head-camera frames and says whether anything calls
for a reaction. No list of events: the question is open, the answer is one line.

    frames (FrameTap, the eyes' own) -> ring buffer
      -> gate: someone in view, or the picture changed, or it has been a while         (MotionGate, cheap)
      -> policy: not while the conversation has the GPU (listening / deciding / speaking), one at a time  (GlancePolicy)
      -> K frames over the last span_s, small JPEGs -> the VLM in its own short call (never the brain's history)
      -> one line: nothing | gesture: <registered name> | say: <short line> | note: <for the brain>   (parse_answer)

Everything tunable is in configs/social/glance.yaml (strip, prompt, gate, models) and glance_policy.yaml (scheduling).
Backends (one method, `ask(jpegs, system, prompt, max_tokens) -> VlmReply`): `MlxGlanceWorker` (Mac, mlx-vlm in its
own process and environment, scripts/social/glance_worker.py), `OllamaVlm` (Mac, the local ollama server),
`OpenAIVlm` (the Thor's Edge-LLM, the decider's server). All local: no frame leaves the machine the model runs on.
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "social" / "glance.yaml"
POLICY = REPO / "configs" / "social" / "glance_policy.yaml"
# the pose-gated policy of 12-10 (period + pose triggers + whole-frame skip), kept for the archived bench
# (roplay.social.trigger_bench) and the pose gate's tests; the live lane uses POLICY (roplay.social.near_gate)
POLICY_POSE = REPO / "configs" / "social" / "archive" / "glance_policy_pose_1210.yaml"
WORKER = REPO / "scripts" / "social" / "glance_worker.py"
NOTHING, GESTURE, SAY, NOTE, INVALID = "nothing", "gesture", "say", "note", "invalid"
KINDS = (NOTHING, GESTURE, SAY, NOTE)
WORKER_START_S = 300.0  # loading a 26B model from disk, worst case
WORKER_CALL_S = 300.0  # one glance on a busy Mac, worst case
HTTP_TIMEOUT_S = 120.0
BUFFER_S = 5.0  # frames kept for strips (longer than any span)


def load_config(path: Path | str = CONFIG) -> Dict:
    return yaml.safe_load(Path(path).read_text())


def load_policy(path: Path | str = POLICY) -> "GlancePolicy":
    return GlancePolicy(**yaml.safe_load(Path(path).read_text()))


def gesture_menu(folder: Optional[Path | str] = None, cfg: Optional[Dict] = None) -> Dict[str, str]:
    """name -> summary of every registered gesture (the registry's *.yaml manifests): what the glance may ask for."""
    cfg = cfg or load_config()
    folder = Path(os.path.expanduser(str(folder or os.environ.get("ROPLAY_GLANCE_GESTURES") or cfg["gesture_registry"])))
    out = {}
    for f in sorted(folder.glob("*.yaml")):
        d = yaml.safe_load(f.read_text()) or {}
        if d.get("name"):
            out[str(d["name"])] = str(d.get("summary", "")).strip()
    return out


# --- the question and the answer --------------------------------------------------------------------------------
def variant_text(cfg: Dict, variant: Optional[str] = None) -> str:
    """The prompt variant's added words (configs/social/glance.yaml `variants`; "" for base or none)."""
    name = variant or cfg.get("variant") or "base"
    return str((cfg.get("variants") or {}).get(name, "") or "") if name != "base" else ""


def build_prompt(cfg: Dict, gestures: Dict[str, str], k: int, span_s: float,
                 variant: Optional[str] = None) -> Tuple[str, str]:
    """(system, user prompt) for a strip of k frames over span_s seconds. `variant`: a name in `variants` (None: the
    config's `variant`)."""
    k_text = cfg["k_text_one"] if k == 1 else cfg["k_text_many"].format(k=k, span=span_s)
    menu = "\n".join(f"- {n}: {s}" for n, s in gestures.items())
    system = cfg["system"].replace("{k_text}", k_text).replace("{gestures}", menu)
    system = system.replace("{extra}", variant_text(cfg, variant))
    return system.strip(), cfg["prompt"]


@dataclass
class GlanceAnswer:
    kind: str  # nothing / gesture / say / note / invalid (an answer we can't act on: treated as nothing)
    gesture: str = ""
    say: str = ""
    note: str = ""
    raw: str = ""
    why: str = ""

    @property
    def acts(self) -> bool:
        """It moves the body or speaks (a note only informs the brain)."""
        return self.kind in (GESTURE, SAY)

    def text(self) -> str:
        """What the brain's state block may get (never the frames)."""
        if self.kind == GESTURE:
            return f"you played {self.gesture} on your own (you saw something that called for it)"
        if self.kind == SAY:
            return f'you said on your own: "{self.say}"'
        if self.kind == NOTE:
            return f"you noticed: {self.note}"
        return ""


_PREFIX = re.compile(r"^\s*(?:answer\s*:\s*)?[`*\"']*\s*(nothing|gesture|say|note)\b\s*[:\-]?\s*(.*)$", re.I)


def _norm_name(s: str) -> str:
    return re.sub(r"[^a-z0-9_]", "", s.strip().strip("`*\"'.").lower().replace(" ", "_").replace("-", "_"))


def parse_answer(text: str, gestures: Sequence[str]) -> GlanceAnswer:
    """The first line that starts with one of the four forms. A gesture not in the registry, or no form at all, is
    `invalid` (acted on as nothing, logged with why)."""
    raw = text or ""
    for line in raw.replace("\r", "").split("\n"):
        m = _PREFIX.match(line)
        if not m:
            continue
        kind, rest = m.group(1).lower(), m.group(2).strip().strip("`*").strip()
        if kind == NOTHING:
            return GlanceAnswer(NOTHING, raw=raw)
        if kind == GESTURE:
            name = _norm_name(rest.split()[0] if rest.split() else "")
            if name in gestures:
                return GlanceAnswer(GESTURE, gesture=name, raw=raw)
            return GlanceAnswer(INVALID, raw=raw, why=f"gesture {rest!r} is not registered")
        rest = rest.strip("\"'").strip()
        if not rest:
            return GlanceAnswer(INVALID, raw=raw, why=f"empty {kind}")
        return GlanceAnswer(kind, raw=raw, **{kind: rest})
    return GlanceAnswer(INVALID, raw=raw, why="no answer form")


# --- frames -------------------------------------------------------------------------------------------------------
def encode_jpeg(rgb: np.ndarray, long_side: int, quality: int) -> bytes:
    import cv2

    h, w = rgb.shape[:2]
    k = long_side / max(h, w)
    img = cv2.resize(rgb, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA) if abs(k - 1) > 1e-3 else rgb
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


def pick_strip(frames: Sequence[Tuple[float, np.ndarray]], now: float, k: int, span_s: float) -> List[Tuple[float, np.ndarray]]:
    """K frames, oldest first, the newest at or before `now`, spread evenly over span_s (the nearest frame to each
    target time; a frame is used once)."""
    past = [(t, f) for t, f in frames if t <= now + 1e-9]
    if not past:
        return []
    if k <= 1:
        return [past[-1]]
    t_new = past[-1][0]
    targets = [t_new - span_s * (1 - i / (k - 1)) for i in range(k)]
    out, used = [], set()
    for tt in targets:
        j = min(range(len(past)), key=lambda i: abs(past[i][0] - tt))
        if j not in used:
            used.add(j)
            out.append(past[j])
    return out


class MotionGate:
    """Is a glance worth it? Someone in view, or the picture changed since the last glance, or it has been idle_every_s.
    The change is the mean absolute grey difference of two thumbnails (0-255)."""

    def __init__(self, gate: Dict):
        self.g = gate
        self.ref: Optional[np.ndarray] = None
        self.last_t: Optional[float] = None

    def _thumb(self, rgb: np.ndarray) -> np.ndarray:
        import cv2

        h, w = rgb.shape[:2]
        k = self.g["motion_side_px"] / max(h, w)
        g = cv2.cvtColor(cv2.resize(rgb, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_RGB2GRAY)
        return g.astype(np.float32)

    def check(self, rgb: np.ndarray, t: float, person_seen: Optional[bool] = None) -> Tuple[bool, str]:
        th = self._thumb(rgb)
        change = float(np.mean(np.abs(th - self.ref))) if self.ref is not None and self.ref.shape == th.shape else np.inf
        if person_seen and self.g["person_seen"]:
            return True, "person in view"
        if change >= self.g["motion_px"]:
            return True, f"changed {change:.1f}"
        if self.last_t is None or t - self.last_t >= self.g["idle_every_s"]:
            return True, "idle check"
        return False, f"still ({change:.1f})"

    def glanced(self, rgb: np.ndarray, t: float) -> None:
        self.ref, self.last_t = self._thumb(rgb), t


# --- scheduling -----------------------------------------------------------------------------------------------------
@dataclass
class GlancePolicy:
    """configs/social/glance_policy.yaml. `may_start(now, states)`: conversation first. `gap_s` (the near gate's "at
    most once per") and `period_s` (the archived pose-era clock) stand in for each other when only one is given."""

    skip_when: List[str]
    quiet_after_s: float
    blind_when_arms_move: bool
    max_in_flight: int
    stale_after_s: float
    cooldown_s: float
    on_conversation: str
    period_s: Optional[float] = None
    gap_s: Optional[float] = None
    near: Dict = field(default_factory=dict)
    skip_no_change: bool = False
    change: Dict = field(default_factory=dict)
    refresh_s: Optional[float] = None
    triggers: Dict = field(default_factory=dict)
    trigger_gap_s: float = 0.0
    trigger_hold_s: float = 0.0
    last_start: Optional[float] = None
    last_busy: Optional[float] = None  # when a skip_when state was last on
    in_flight: int = 0
    last_act: Optional[float] = None

    def __post_init__(self) -> None:
        if self.period_s is None and self.gap_s is None:
            raise ValueError("a glance policy needs gap_s (or the archived period_s)")
        if self.period_s is None:
            self.period_s = self.gap_s
        if self.gap_s is None:
            self.gap_s = self.period_s

    def may_start(self, now: float, states: Sequence[str] = (), arms_moving: bool = False) -> Tuple[bool, str]:
        busy = [s for s in states if s in self.skip_when]
        if busy:
            self.last_busy = now
            return False, f"conversation: {busy[0]}"
        if self.last_busy is not None and now - self.last_busy < self.quiet_after_s:
            return False, "just after the conversation"
        if self.blind_when_arms_move and arms_moving:
            return False, "own arms in view"
        if self.in_flight >= self.max_in_flight:
            return False, "a glance is running"
        if self.last_start is not None and now - self.last_start < self.period_s - 1e-9:
            return False, "period"
        return True, "ok"

    def may_act(self, now: float, newest_frame_t: float, answer: GlanceAnswer) -> Tuple[bool, str]:
        if now - newest_frame_t > self.stale_after_s:
            return False, f"stale ({now - newest_frame_t:.1f} s)"
        if answer.acts and self.last_act is not None and now - self.last_act < self.cooldown_s:
            return False, "cooldown"
        return True, "ok"


def thumb(rgb: np.ndarray, side_px: int) -> np.ndarray:
    """A small grey picture (uint8) with its long side `side_px`: what the change test compares."""
    import cv2

    h, w = rgb.shape[:2]
    k = side_px / max(h, w)
    small = rgb if abs(k - 1) < 1e-3 else cv2.resize(np.ascontiguousarray(rgb), (max(1, round(w * k)), max(1, round(h * k))),
                                                     interpolation=cv2.INTER_AREA)
    return small if small.ndim == 2 else cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)


class ChangeGate:
    """Did anything change since the last glance? The share of thumbnail pixels that moved by more than
    `pixel_delta` grey levels, the most of any strip frame against the last glance's newest frame
    (configs/social/glance_policy.yaml `change`). No reference yet: everything changed."""

    def __init__(self, cfg: Dict):
        self.side = int(cfg.get("thumb_px", 96))
        self.delta = float(cfg.get("pixel_delta", 20))
        self.min_share = float(cfg.get("min_share", 0.0))
        self.ref: Optional[np.ndarray] = None
        self._rebase = False

    def share(self, thumbs: Sequence[np.ndarray]) -> float:
        if self.ref is None or not thumbs:
            return float("inf")
        out = 0.0
        for th in thumbs:
            if th.shape != self.ref.shape:
                return float("inf")
            d = np.abs(th.astype(np.int16) - self.ref.astype(np.int16))
            out = max(out, float(np.mean(d > self.delta)))
        return out

    def changed(self, thumbs: Sequence[np.ndarray]) -> Tuple[bool, float]:
        """(changed, share). Right after the robot's own arms moved (`arms_moved`) the newest view becomes the
        reference and counts as unchanged: the arms' new place is not something the person did."""
        if self._rebase and thumbs:
            self.ref, self._rebase = thumbs[-1], False
            return False, 0.0
        s = self.share(thumbs)
        return s >= self.min_share, s

    def glanced(self, thumbs: Sequence[np.ndarray]) -> None:
        if thumbs:
            self.ref = thumbs[-1]

    def arms_moved(self) -> None:
        self._rebase = self.ref is not None


@dataclass
class Slot:
    """A moment a glance was due (the period came round, or a pose-gate trigger): `go`, or why it was skipped."""

    t: float
    go: bool
    why: str  # "period" / "trigger: <kind>" when it goes; the skip reason otherwise
    trigger: str = ""
    change: Optional[float] = None
    near: Optional[float] = None  # the near gate's share of the view within R (roplay.social.near_gate)


class Scheduler:
    """ARCHIVED (the pose-gated lane of 12-10; the live lane uses roplay.social.near_gate.NearScheduler). Kept for the
    clip bench's comparison (roplay.social.trigger_bench) with configs/social/archive/glance_policy_pose_1210.yaml.
    When to glance (that policy), shared by the then sight lane and the bench replay (same rules, same order):
    a slot comes every period (a fixed clock from the first step, or `phase`) or when a pose-gate trigger arrives (at
    most one per `trigger_gap_s`, kept `trigger_hold_s` while blocked; a triggered glance is an extra one: the
    period's clock goes on). A slot is skipped while the conversation has the GPU (or
    within `quiet_after_s` of it), while the robot's own arms move, while a glance runs, with nobody in view, or
    (period slots only, `skip_no_change`) when nothing changed since the last glance; else it goes. The caller says
    when the glance it started is over (`done`)."""

    def __init__(self, policy: GlancePolicy, phase: Optional[float] = None):
        self.p = policy
        self.change = ChangeGate(policy.change or {})
        self.next_due: Optional[float] = phase
        self.in_flight = 0
        self.pending: Optional[Tuple[str, float]] = None  # (trigger kind, when)
        self.last_trigger: Optional[float] = None
        self.last_glance: Optional[float] = None
        self.last_busy: Optional[float] = None
        self.last_act: Optional[float] = None  # the last glance that led to a line or a gesture (`acted`)

    def trigger(self, kind: str, now: float) -> bool:
        """A pose-gate event: glance at once (rules allowing). False when within trigger_gap_s of the last one."""
        if self.last_trigger is not None and now - self.last_trigger < self.p.trigger_gap_s - 1e-9:
            return False
        self.last_trigger, self.pending = now, (kind, now)
        return True

    def step(self, now: float, person: bool, states: Sequence[str] = (), arms_moving: bool = False,
             thumbs: Optional[Callable[[], Sequence[np.ndarray]]] = None) -> Optional[Slot]:
        """`thumbs()`: the strip's thumbnails now (asked only when the change test runs). None: nothing was due."""
        p = self.p
        if self.pending is not None and now - self.pending[1] > p.trigger_hold_s + 1e-9:
            self.pending = None
        if self.next_due is None:
            self.next_due = now
        period_due = now >= self.next_due - 1e-9
        if period_due:  # the clock's next tick after now (a slot missed while stepping slowly is not made up)
            while self.next_due <= now + 1e-9:
                self.next_due += p.period_s
        if not period_due and self.pending is None:
            return None
        busy = [s for s in states if s in p.skip_when]
        why = ""
        if busy:
            self.last_busy = now
            why = f"busy: {busy[0]}"
        elif self.last_busy is not None and now - self.last_busy < p.quiet_after_s:
            why = "quiet gap after the conversation"
        elif p.blind_when_arms_move and arms_moving:
            self.change.arms_moved()
            why = "own arms moving"
        elif self.in_flight >= p.max_in_flight:
            why = "a glance is running"
        elif self.last_act is not None and now - self.last_act < p.cooldown_s:
            why = "cooldown after a reaction"
        elif not person:
            why = "no person"
        if why:
            if period_due:
                return Slot(now, False, why)
            return None  # a trigger waiting out the block (its hold lapses on its own)
        trig = self.pending[0] if self.pending is not None else ""
        share = None
        if not trig and p.skip_no_change and thumbs is not None:
            changed, share = self.change.changed(thumbs())
            refresh = p.refresh_s is not None and self.last_glance is not None and now - self.last_glance >= p.refresh_s
            if not changed and not refresh:
                return Slot(now, False, "no change", change=share)
        self.pending = None
        self.last_glance = now
        self.in_flight += 1
        return Slot(now, True, f"trigger: {trig}" if trig else "period", trig,
                    None if share is None or not np.isfinite(share) else share)

    def done(self, thumbs: Sequence[np.ndarray] = ()) -> None:
        """The glance started by the last go-slot is over; `thumbs`: its strip (the next change test's reference)."""
        self.in_flight = max(0, self.in_flight - 1)
        self.change.glanced(thumbs)

    def acted(self, now: float) -> None:
        """The glance just over led to a line or a gesture: none for cooldown_s (glance_policy.yaml)."""
        self.last_act = now

    def busy(self, now: float) -> None:
        """The conversation had the GPU at `now` (a turn that just ended): the quiet gap starts from here."""
        self.last_busy = now


# --- the model -------------------------------------------------------------------------------------------------------
@dataclass
class VlmReply:
    text: str
    s: float  # wall time of the call, seen by the caller
    prompt_tokens: int = 0
    gen_tokens: int = 0
    model_s: float = 0.0  # the backend's own time (excludes the pipe / HTTP)
    extra: Dict = field(default_factory=dict)


class GlanceModel(Protocol):
    name: str

    def ask(self, jpegs: Sequence[bytes], system: str, prompt: str, max_tokens: int) -> VlmReply: ...

    def close(self) -> None: ...


class MlxGlanceWorker:
    """mlx-vlm in its own process (scripts/social/glance_worker.py), the eyes' environment. Offline: the model must be
    in the local HF cache already (HF_HUB_OFFLINE; no token is read)."""

    def __init__(self, repo: str, python: str, name: str = "mlx"):
        self.name = name
        py = Path(os.path.expanduser(python))
        if not py.is_file():
            raise RuntimeError(f"no mlx-vlm environment at {py}")
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        env.pop("HF_TOKEN", None)
        env.pop("HUGGING_FACE_HUB_TOKEN", None)
        self.tmp = Path(tempfile.mkdtemp(prefix="glance_"))
        self.err = self.tmp / "worker.log"
        with self.err.open("w") as err:
            self.proc = subprocess.Popen([str(py), str(WORKER), "--repo", repo], stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=err, env=env, text=True)
        ready = self._read(WORKER_START_S)
        if not ready.get("ready"):
            raise RuntimeError(f"the glance worker did not start: {ready}")
        self.load_s = float(ready.get("load_s", 0.0))

    def _read(self, timeout_s: float) -> Dict:
        import select

        r, _, _ = select.select([self.proc.stdout], [], [], timeout_s)
        if not r:
            raise TimeoutError(f"the glance worker gave nothing in {timeout_s:g} s")
        line = self.proc.stdout.readline()
        if not line:
            tail = self.err.read_text()[-600:] if self.err.exists() else ""
            raise RuntimeError(f"the glance worker ended: {tail}")
        return json.loads(line)

    def ask(self, jpegs: Sequence[bytes], system: str, prompt: str, max_tokens: int) -> VlmReply:
        paths = []
        for i, b in enumerate(jpegs):
            p = self.tmp / f"f{i}.jpg"
            p.write_bytes(b)
            paths.append(str(p))
        t0 = time.perf_counter()
        self.proc.stdin.write(json.dumps({"system": system, "prompt": prompt, "images": paths,
                                          "max_tokens": max_tokens}) + "\n")
        self.proc.stdin.flush()
        r = self._read(WORKER_CALL_S)
        return VlmReply(r["text"], time.perf_counter() - t0, int(r["prompt_tokens"]), int(r["gen_tokens"]), float(r["s"]),
                        {k: r[k] for k in ("prompt_tps", "gen_tps", "peak_gb") if k in r})

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write(json.dumps({"quit": True}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=10)
            except Exception:  # noqa: BLE001 -- closing: make sure it is gone
                self.proc.kill()


def _post(url: str, body: Dict, timeout: float = HTTP_TIMEOUT_S) -> Dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


class OllamaVlm:
    """The local ollama server (/api/chat, images as base64). Thinking off (a one-line answer)."""

    def __init__(self, model: str, url: str, name: str = "ollama"):
        self.name, self.model, self.url = name, model, url.rstrip("/") + "/api/chat"

    def ask(self, jpegs: Sequence[bytes], system: str, prompt: str, max_tokens: int) -> VlmReply:
        body = {"model": self.model, "stream": False, "think": False, "keep_alive": "30m",
                "options": {"temperature": 0.0, "num_predict": max_tokens},
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": prompt,
                              "images": [base64.b64encode(b).decode() for b in jpegs]}]}
        t0 = time.perf_counter()
        r = _post(self.url, body)
        return VlmReply(r["message"]["content"], time.perf_counter() - t0, int(r.get("prompt_eval_count", 0)),
                        int(r.get("eval_count", 0)), float(r.get("total_duration", 0)) / 1e9,
                        {"load_s": float(r.get("load_duration", 0)) / 1e9,
                         "prompt_s": float(r.get("prompt_eval_duration", 0)) / 1e9,
                         "gen_s": float(r.get("eval_duration", 0)) / 1e9})

    def close(self) -> None:
        """Unload the model from the server (keep_alive 0): this Mac is shared."""
        try:
            _post(self.url.replace("/api/chat", "/api/generate"), {"model": self.model, "keep_alive": 0}, 30.0)
        except Exception:  # noqa: BLE001 -- the server may be gone: nothing to free then
            pass


class OpenAIVlm:
    """An OpenAI-style chat endpoint: the Thor's Edge-LLM (the decider's server, model "local"). A separate request:
    the system text first (a fixed prefix the server can reuse), the frames, then the question."""

    def __init__(self, url: str, model: str = "local", name: str = "edge"):
        url = url.rstrip("/")
        self.name, self.model = name, model
        self.url = url if url.endswith("/chat/completions") else url + "/chat/completions"

    def ask(self, jpegs: Sequence[bytes], system: str, prompt: str, max_tokens: int) -> VlmReply:
        content = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode()}}
                   for b in jpegs] + [{"type": "text", "text": prompt}]
        body = {"model": self.model, "max_tokens": max_tokens, "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]}
        t0 = time.perf_counter()
        r = _post(self.url, body)
        u = r.get("usage") or {}
        return VlmReply(r["choices"][0]["message"]["content"] or "", time.perf_counter() - t0,
                        int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0)), 0.0, {"usage": u})

    def close(self) -> None:
        pass


def make_model(name: str, cfg: Optional[Dict] = None) -> GlanceModel:
    cfg = cfg or load_config()
    m = cfg["models"][name]
    if m["kind"] == "mlx":
        return MlxGlanceWorker(m["repo"], m["python"], name)
    if m["kind"] == "ollama":
        return OllamaVlm(m["model"], m["url"], name)
    if m["kind"] == "openai":
        return OpenAIVlm(m["url"], m.get("model", "local"), name)
    raise ValueError(f"unknown model kind {m['kind']!r}")


# --- the glance ------------------------------------------------------------------------------------------------------
@dataclass
class Glance:
    t: float  # when the answer arrived (the frames' clock + the call's time)
    frames_t: List[float]  # the strip's frame times
    answer: GlanceAnswer
    reply: VlmReply
    gate: str
    acted: bool = False
    why: str = ""


class Glancer:
    """Feed it the head camera's frames (`see`); `tick` decides whether to glance now and, if so, asks the model (a
    blocking call: on the robot it runs in its own thread, the policy keeping one in flight). `clock_offset`: added
    to the answer's time when the frames' clock is not the wall clock (the bench replays clips)."""

    def __init__(self, model: GlanceModel, cfg: Optional[Dict] = None, policy: Optional[GlancePolicy] = None,
                 gestures: Optional[Dict[str, str]] = None, k: Optional[int] = None, span_s: Optional[float] = None):
        self.cfg = cfg or load_config()
        self.model = model
        self.policy = policy or load_policy()
        self.gestures = gestures if gestures is not None else gesture_menu(cfg=self.cfg)
        st = self.cfg["strip"]
        self.k = int(k or st["frames"])
        self.span = float(span_s if span_s is not None else st["span_s"])
        self.gate = MotionGate(self.cfg["gate"])
        self.buf: Deque[Tuple[float, np.ndarray]] = deque()
        self.log: List[Glance] = []

    def see(self, rgb: np.ndarray, t: float) -> None:
        self.buf.append((float(t), rgb))
        while self.buf and self.buf[0][0] < t - BUFFER_S:
            self.buf.popleft()

    def ask(self, now: float) -> Optional[Tuple[List[float], GlanceAnswer, VlmReply]]:
        """The model call alone (no gate, no policy): the strip ending at `now`."""
        strip = pick_strip(self.buf, now, self.k, self.span)
        if not strip:
            return None
        st = self.cfg["strip"]
        jpegs = [encode_jpeg(f, st["long_side_px"], st["jpeg_quality"]) for _, f in strip]
        system, prompt = build_prompt(self.cfg, self.gestures, len(strip), self.span)
        reply = self.model.ask(jpegs, system, prompt, int(self.cfg["max_tokens"]))
        return [t for t, _ in strip], parse_answer(reply.text, list(self.gestures)), reply

    def tick(self, now: float, states: Sequence[str] = (), arms_moving: bool = False,
             person_seen: Optional[bool] = None) -> Optional[Glance]:
        ok, why = self.policy.may_start(now, states, arms_moving)
        if not ok or not self.buf:
            return None
        newest = self.buf[-1][1]
        go, gate_why = self.gate.check(newest, now, person_seen)
        if not go:
            return None
        self.policy.last_start = now
        self.policy.in_flight += 1
        try:
            out = self.ask(now)
        finally:
            self.policy.in_flight -= 1
        if out is None:
            return None
        frames_t, ans, reply = out
        self.gate.glanced(newest, now)
        done = now + reply.s
        g = Glance(done, frames_t, ans, reply, gate_why)
        g.acted, g.why = self.policy.may_act(done, frames_t[-1], ans)
        if g.acted and ans.acts:
            self.policy.last_act = done
        self.log.append(g)
        return g

    def close(self) -> None:
        self.model.close()
