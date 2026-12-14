"""Sight turns: the glance is the brain (user decision 2026-12-10).

A glance is a brain turn triggered by sight instead of speech: the same decider, system prompt and history, the same
answer (a spoken line and/or at most one tool call -- an `act` gesture -- or nothing). The frames go with that one
request only; afterwards the history keeps one short text line of what was seen and what the robot did, never the
images; "nothing" leaves the history untouched. Text and switches: configs/social/sight.yaml; when to look:
configs/social/glance_policy.yaml (roplay.social.near_gate.NearScheduler); the strip and the prompt variant:
configs/social/glance.yaml.

    head camera colour + depth -> SightLane.tick(now)              (the twin's idle hook, or the live thread)
        HeadArbiter:   the head is the glance's only when nobody else holds it and it is still (user decision
                       2026-12-10; roplay.social.head_owner, configs/social/head.yaml): else "head in use: <who>" /
                       "head moving" / "head settling", no frame read, the frames kept dropped, the gate rebased
        NearScheduler: one rule -- something changed within R of the robot since the last glance (depth < R, grey
                       and depth moved, the robot's own body cut out), at most once per gap; skipped while busy
                       (listening / deciding / speaking / looking / just after / own arms moving / a glance running),
                       in the cooldown after a reaction, or "nothing changed nearby"
        Strip (K JPEGs) -> Brain.see(strip) -> see(): one decision -> say + act, or nothing
        -> a log line "[voice] sight ..." (the console's Sight panel and the conversation's marker) + small copies
           of the strip under $ROPLAY_DATA/sight/<session>/ (served by the console itself: nothing leaves the network)

No pose model (the pose-gated lane of 12-10 is archived: roplay.social.pose_gate, glance.Scheduler,
configs/social/archive/glance_policy_pose_1210.yaml); who arrived or left is the brain's to read from the frames.

Gestures: `GestureActs` wraps a twin session's skills so `act(clip)` plays a registered gesture through the body lane
(roplay.orchestrator.next.body_lane: from the current pose, ways in and out, shrink-to-fit); any other clip goes to the
skills' own `act` as before. On the real robot `attach_twin` adds nothing: a session there attaches the robot's
gesture player itself (roplay.runtime.g2.real_gestures.attach_real_gestures: cleared gestures only, rehearsed in the
twin from where the robot is, played through the guarded path).
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "social" / "sight.yaml"
NOTHING, ACTED = "nothing", "acted"
_log = logging.getLogger("roplay.voice")  # the voice log's logger: the console reads "[voice] sight ..." lines


def load_sight_config(path: Path | str = CONFIG) -> Dict:
    return yaml.safe_load(Path(path).read_text())


def switch(kind: str, default: bool, cfg: Optional[Dict] = None) -> bool:
    """Is `kind` ("sight" / "gestures") on? Its environment variable (sight.yaml env_<kind>: 1 / 0) wins over
    `default` (the caller's path: on in twin sessions, off on the real robot's voice path)."""
    cfg = cfg or load_sight_config()
    v = os.environ.get(cfg.get(f"env_{kind}", ""), "").strip().lower()
    if v in ("1", "true", "on", "yes"):
        return True
    if v in ("0", "false", "off", "no"):
        return False
    return default


# --- one sight turn ----------------------------------------------------------------------------------------------
@dataclass
class Strip:
    """What a sight turn sees: K JPEG frames, oldest first."""

    jpegs: List[bytes]
    frames_t: List[float]
    t: float  # when the glance started (the lane's clock)
    span_s: float
    why: str = "period"  # "period" / "trigger: <kind>"
    gate: str = ""  # the pose gate's view, for the log
    files: List[str] = field(default_factory=list)  # saved copies (console), relative to the sight folder


@dataclass
class SightResult:
    t: float
    kind: str  # nothing / acted
    said: str = ""
    calls: List[str] = field(default_factory=list)
    seen: str = ""
    raw: str = ""
    latency_s: float = 0.0  # the decision's own time (wall)
    dropped: List[str] = field(default_factory=list)  # calls a sight turn may not make
    receipts: List[Any] = field(default_factory=list)


_FORM = re.compile(r"^\s*[`*\"']*\s*(nothing|gesture|say)\b\s*[:\-]?\s*(.*)$", re.I)


def parse_reply(text: str, clips: Sequence[str], cfg: Dict) -> Tuple[str, str, str, str]:
    """(line to say, gesture, what was seen, why not usable) from a sight reply in the one-line forms of the request
    (`nothing` | `gesture: <name>` | `say: <line>`, each optionally followed by "| saw: <what>"; a line and a gesture
    may come on two lines). A gesture not among act's clips, or no form at all, is not acted on (why says so)."""
    say = gesture = seen = why = ""
    found = False
    marker = cfg.get("saw_marker", "| saw:")
    for line in (text or "").replace("\r", "").split("\n"):
        if marker in line:
            line, s_ = line.split(marker, 1)
            seen = seen or s_.strip().strip(" .\"'")
        m = _FORM.match(line)
        if not m:
            continue
        found = True
        kind, rest = m.group(1).lower(), m.group(2).strip().strip("`*").strip()
        if kind == "nothing":
            break
        if kind == "gesture" and not gesture:
            name = re.sub(r"[^a-z0-9_]", "", (rest.split() or [""])[0].lower().replace("-", "_"))
            if name in clips:
                gesture = name
            else:
                why = f"gesture {rest!r} is not one of act's clips"
        elif kind == "say" and not say:
            say = rest.strip("\"'").strip()
    if not found and (text or "").strip():
        why = "no answer form"
    return say, gesture, seen, why


def k_text(k: int, span_s: float) -> str:
    from roplay.social.glance import load_config

    g = load_config()
    return g["k_text_one"] if k == 1 else g["k_text_many"].format(k=k, span=span_s)


def request_text(strip: Strip, cfg: Dict, clips: Sequence[str] = (), variant: Optional[str] = None) -> str:
    """The sight question: {k_text} the strip, {extra} the prompt variant, {gestures} the registered gestures among
    act's clips as "- name: summary" lines (the glance prompt's menu)."""
    from roplay.social.glance import gesture_menu, load_config, variant_text

    g = load_config()
    try:
        menu = gesture_menu(gesture_registry_dir(cfg), g)
    except OSError:
        menu = {}
    lines = "\n".join(f"- {n}: {menu[n]}" for n in clips if n in menu) or "(none)"
    return cfg["request"].replace("{k_text}", k_text(len(strip.jpegs), strip.span_s)) \
        .replace("{extra}", variant_text(g, variant)).replace("{gestures}", lines)


def image_parts(jpegs: Sequence[bytes]) -> List[Dict]:
    import base64

    return [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode()}}
            for b in jpegs]


def see(brain, strip: Strip, cfg: Optional[Dict] = None) -> SightResult:
    """One sight turn on `brain` (roplay.orchestrator.brain.Brain): module doc."""
    cfg = cfg or load_sight_config()
    text = brain._state() + "\n" + request_text(strip, cfg, brain.tb.clips)  # the question last, as the glance
    user = {"role": "user", "content": image_parts(strip.jpegs) + [{"type": "text", "text": text}]}
    allowed = [n for n in cfg.get("tools", []) if n in brain.tb.specs]
    tools = brain.tb.schemas(exclude=[n for n in brain.tb.specs if n not in allowed])
    t0 = time.time()
    d = brain.decider.decide(brain.messages() + [user], tools)
    lat = time.time() - t0
    from roplay.models.dialects import settle

    d = settle(d, tools)  # the speech rule: a call written into the line is run or dropped, never said
    raw = d.say or ""
    say, gesture, seen, why = parse_reply(brain._own_words(raw), list(brain.tb.clips), cfg)
    shows, real, args = brain._split_calls(d)  # a tool call written natively counts as well
    native = shows + ([(real, args)] if real else [])
    calls = ([("act", {"clip": gesture})] if gesture and "act" in allowed else []) + [(n, a) for n, a in native if n in allowed]
    dropped = [n for n, _ in native if n not in allowed]
    calls = calls[:int(cfg.get("max_calls", 1))]
    out = SightResult(strip.t, NOTHING, raw=raw, latency_s=lat, dropped=dropped + ([why] if why else []))
    if not say and not calls:
        return out  # nothing: the history stays as it was
    out.kind, out.said = ACTED, say
    out.seen = (seen or cfg.get("seen_fallback", ""))[:int(cfg.get("seen_max_chars", 80))].rstrip(" .")
    out.calls = [f"{n}({', '.join(f'{k}={v}' for k, v in a.items())})" for n, a in calls]
    if say:
        (brain.speech or brain.tb.skills.say)((" " if brain.speech is not None else "") + say)
    brain.msgs.append({"role": "user", "content": cfg["history"].format(k=len(strip.jpegs), span=strip.span_s,
                                                                       seen=out.seen)})
    cid = f"sight_{len(brain.msgs)}"
    msg: Dict[str, Any] = {"role": "assistant", "content": say}
    if calls:
        msg["tool_calls"] = [{"id": f"{cid}_{k}", "type": "function",
                              "function": {"name": n, "arguments": json.dumps(a)}} for k, (n, a) in enumerate(calls)]
    brain.msgs.append(msg)
    for k, (n, a) in enumerate(calls):
        r = brain.tb.call(n, a)
        out.receipts.append(r)
        brain._tell(r)
        brain.msgs.append({"role": "tool", "tool_call_id": f"{cid}_{k}", "content": f"[{r.status}] {r.say}"})
    return out


# --- notes for the brain (the pose watcher's approached / left) -----------------------------------------------------
class SightNotes:
    """The last few things seen without the brain, rendered into its state block (Brain._state: an empty list adds
    nothing, so the prompt is byte for byte as before)."""

    def __init__(self, clock: Callable[[], float], cfg: Optional[Dict] = None):
        self.cfg = cfg or load_sight_config()
        self.clock = clock
        self.items: Deque[Tuple[float, str]] = deque(maxlen=int(self.cfg.get("notes_kept", 3)))

    def add(self, t: float, what: str) -> None:
        self.items.append((t, what))

    def line(self) -> str:
        now = self.clock()
        keep = [(t, w) for t, w in self.items if now - t <= float(self.cfg.get("notes_max_age_s", 60.0))]
        if not keep:
            return ""
        return self.cfg["notes_line"].format(notes="; ".join(f"{max(0.0, now - t):.0f} s ago {w}" for t, w in keep))


# --- gestures through act --------------------------------------------------------------------------------------------
class GestureActs:
    """A twin session's skills with `act(clip)` played by the body lane when `clip` is a registered gesture (any other
    clip: the skills' own act). Everything else is the wrapped skills' (attributes read and set through)."""

    def __init__(self, skills, body):
        object.__setattr__(self, "_sk", skills)
        object.__setattr__(self, "body", body)

    def act(self, clip: str):
        if clip in self.body.gestures:
            return self.body.from_brain(clip, self._sk.now())
        return self._sk.act(clip)

    def __getattr__(self, name: str):
        return getattr(self._sk, name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self._sk, name, value)


def gesture_registry_dir(cfg: Optional[Dict] = None) -> Path:
    cfg = cfg or load_sight_config()
    return Path(os.path.expanduser(os.environ.get("ROPLAY_GESTURE_REGISTRY") or cfg["gesture_registry"]))


def attach_gestures(brain, robot, scene, cfg: Optional[Dict] = None):
    """`act` plays the registry's gestures in this twin (module doc); returns the body lane, or None (no registry, no
    gesture in it). The gestures join act's clip list and are named once in the system prompt."""
    from roplay.skills.registry import SkillRegistry

    from roplay.orchestrator.next.body_lane import BodyLane, StepHub, load_body_policy

    d = gesture_registry_dir(cfg)
    if not d.is_dir():
        _log.info("[voice] sight   no gesture registry at %s: act stays as it is", d)
        return None
    body = BodyLane(SkillRegistry.load(d), robot, brain.tb.skills, scene, load_body_policy())
    if not body.gestures:
        return None
    tb = brain.tb
    tb.skills = GestureActs(tb.skills, body)
    names = list(body.gestures)
    tb.clips = list(dict.fromkeys(list(tb.clips) + names))
    brain.system += f"\nGestures you can play with `act` (with your line, e.g. a wave back to a wave): {', '.join(names)}."
    StepHub(robot, body.step)  # a head gesture layered on a running action (twin only)
    return body


# --- the lane --------------------------------------------------------------------------------------------------------
def sight_dir() -> Optional[Path]:
    """Where the strips' small copies go: $ROPLAY_SIGHT_DIR, else $ROPLAY_DATA/sight (None if neither is set or
    writable: the log lines still go out, without pictures)."""
    d = os.environ.get("ROPLAY_SIGHT_DIR") or (os.path.join(os.environ["ROPLAY_DATA"], "sight")
                                                if os.environ.get("ROPLAY_DATA") else "")
    if not d:
        return None
    try:
        Path(d).mkdir(parents=True, exist_ok=True)
        return Path(d)
    except OSError:
        return None


@dataclass
class LaneRecord:
    t: float
    kind: str  # glance / skip
    why: str
    data: Dict = field(default_factory=dict)


class SightLane:
    """Frames in, sight turns out (module doc). Clock-agnostic: `tick(now)` from the twin's idle / step hooks or a
    live thread.

    frames():      the newest head-camera colour frame as (t, rgb), or None
    depth():       the newest head depth frame (roplay.social.near_gate.DepthFrame: metres on the colour grid, and
                   for the own-body mask the raw image and the joints), or None (no depth: no glance, "no depth frame")
    states():      the conversation's states now (listening / deciding / speaking / looking)
    arms_moving(): the robot's own arms (or head) are moving (a pick, a gesture): no glance, the view after is the
                   new reference
    own:           the own-body mask (near_gate.OwnBodyMask: (raw depth, joints) -> bool pixels), or None
    head:          who owns the head and is it still (roplay.social.head_owner.HeadArbiter), or None (not checked).
                   The glance takes a frame only when the head is free: nobody holds it ("head in use: <who>"), it is
                   still and has settled ("head moving" / "head moved" / "head settling")

    The robot's own motion (the head not free, or the arms moving with blind_when_arms_move): the frames kept so far
    are dropped and none is read, and the near gate's next view becomes its reference -- a view seen before or while
    the robot moved never counts as a change."""

    def __init__(self, brain, frames: Callable[[], Optional[Tuple[float, np.ndarray]]],
                 depth: Optional[Callable[[], Any]] = None,
                 states: Callable[[], Sequence[str]] = lambda: (), arms_moving: Callable[[], bool] = lambda: False,
                 out: Optional[Path] = None, cfg: Optional[Dict] = None, policy=None,
                 glance_cfg: Optional[Dict] = None, wall: Callable[[], float] = time.time, near=None, own=None,
                 head=None):
        from roplay.social.glance import BUFFER_S, load_config, load_policy
        from roplay.social.near_gate import NearConfig, NearScheduler

        self.brain, self.frames, self.depth = brain, frames, depth
        self.states, self.arms_moving, self.wall, self.own = states, arms_moving, wall, own
        self.head = head
        self.cfg = cfg or load_sight_config()
        self.g = glance_cfg or load_config()
        self.policy = policy or load_policy()
        self.near_cfg = near or NearConfig.from_policy(self.policy.near)
        self.sched = NearScheduler(self.policy, self.near_cfg)
        st = self.g["strip"]
        self.k, self.span = int(st["frames"]), float(st["span_s"])
        self.rate = float(self.policy.near["rate_hz"])
        self.buf: Deque[Tuple[float, np.ndarray, Any]] = deque()  # (t, rgb, DepthFrame | None)
        self._views: Dict[float, Any] = {}  # t -> NearView (made once, when a check first needs it)
        self.buffer_s = BUFFER_S
        self.next_frame = -1e9
        self.near = 0.0  # the share of the view within R at the last check (the log's "near")
        self.log: List[LaneRecord] = []
        self.results: List[SightResult] = []
        stamp = time.strftime("%Y%m%d_%H%M%S")
        root = out if out is not None else sight_dir()
        self.dir = (Path(root) / stamp) if root is not None else None
        self.n = 0
        self._skip: Dict[str, Any] = {}  # the run of skips being coalesced: why, n, first t, last logged

    # -- frames and their near views ---------------------------------------------------------------------------------------
    def _frame(self, now: float) -> bool:
        if now + 1e-9 < self.next_frame:
            return False
        fr = self.frames()
        if fr is None:
            return False
        self.next_frame = now + 1.0 / self.rate
        t, rgb = fr
        if self.buf and t <= self.buf[-1][0] + 1e-9:
            return False  # the same frame again
        self.buf.append((t, rgb, self.depth() if self.depth is not None else None))
        while self.buf and self.buf[0][0] < t - self.buffer_s:
            self._views.pop(self.buf.popleft()[0], None)
        return True

    def _own_motion(self) -> None:
        """The robot itself moved (or is moving): no frame kept so far counts, and the near gate starts again from
        the next view (its reference)."""
        self.buf.clear()
        self._views.clear()
        self.sched.gate.rebase()

    def _strip(self, now: float) -> List[Tuple[float, np.ndarray]]:
        from roplay.social.glance import pick_strip

        return pick_strip([(t, f) for t, f, _ in self.buf], now, self.k, self.span)

    def _view(self, t: float):
        from roplay.social.near_gate import distance_m, make_view

        v = self._views.get(t)
        if v is None:
            _, rgb, d = next(x for x in self.buf if x[0] == t)
            own = None
            if d is not None and self.own is not None and d.raw is not None and d.joints is not None:
                own = self.own(d.raw, d.joints)
            v = make_view(t, rgb, distance_m(d.z, self.near_cfg) if d is not None else None, self.near_cfg.grid_px, own)
            self._views[t] = v
        return v

    def _near_views(self, now: float) -> List[Any]:
        return [self._view(t) for t, _ in self._strip(now)]

    # -- the log ---------------------------------------------------------------------------------------------------------
    def _emit(self, rec: Dict) -> None:
        rec = {"wall": round(self.wall(), 3), **rec}
        _log.info("[voice] sight   %s", json.dumps(rec, separators=(",", ":")))

    def _skipped(self, now: float, why: str, share: Optional[float], near: Optional[float],
                 extra: Optional[Dict] = None) -> None:
        extra = extra or {}
        last = self.log[-1] if self.log else None
        if last is not None and last.kind == "skip" and last.why == why:  # a run of the same reason: one record
            last.data["n"] = last.data.get("n", 1) + 1
            last.data.update(change=share, near=near, until=now, **extra)
        else:
            self.log.append(LaneRecord(now, "skip", why, {"change": share, "near": near, "n": 1, **extra}))
        s = self._skip
        every = float(self.cfg.get("skip_log_every_s", 30.0))
        if s.get("why") == why:
            s["n"] += 1
            if now - s["logged"] < every:
                return
        else:
            s.clear()
            s.update(why=why, n=1, since=now)
        rec = {"kind": "skip", "t": round(now, 2), "why": why, "n": s["n"], "since": round(s["since"], 2)}
        if near is not None:
            rec["near"] = round(near, 4)
        if share is not None and np.isfinite(share):
            rec["change"] = round(share, 4)
        rec.update(extra)
        self._emit(rec)
        s["logged"], s["n"] = now, 0

    def _save(self, strip: List[Tuple[float, np.ndarray]]) -> List[str]:
        if self.dir is None or self.n >= int(self.cfg.get("max_saved", 3000)):
            return []
        from roplay.social.glance import encode_jpeg

        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            names = []
            for i, (_, f) in enumerate(strip):
                name = f"{self.n:05d}_{i}.jpg"
                (self.dir / name).write_bytes(encode_jpeg(f, int(self.cfg["console_thumb_px"]), 80))
                names.append(f"{self.dir.name}/{name}")
            self.n += 1
            return names
        except OSError:
            return []

    # -- the tick --------------------------------------------------------------------------------------------------------
    def tick(self, now: float) -> Optional[SightResult]:
        from roplay.social.glance import encode_jpeg

        if self.head is not None and not self._head_free(now):
            return None
        arms = self.arms_moving()
        if self.policy.blind_when_arms_move and arms:
            self._own_motion()  # (the scheduler says why: busy / own arms moving; no frame is read meanwhile)
        else:
            self._frame(now)
            if not self.buf or self.buf[-1][0] - self.buf[0][0] < float(self.cfg.get("min_strip_s", 0.0)) - 1e-9:
                return None  # not enough of a strip yet
        slot = self.sched.step(now, lambda: self._near_views(now), self.states(), arms)
        if slot is None:
            return None
        if slot.near is not None:
            self.near = slot.near
        if not slot.go:
            self._skipped(now, slot.why, slot.change, slot.near)
            return None
        self._skip.clear()
        frames = self._strip(now)
        st = self.g["strip"]
        strip = Strip([encode_jpeg(f, st["long_side_px"], st["jpeg_quality"]) for _, f in frames],
                      [round(t, 3) for t, _ in frames], now, self.span, why=slot.why,
                      gate=f"near {self.near:.1%}", files=self._save(frames))
        try:
            res = self.brain.see(strip)
        finally:
            self.sched.done(self._view(frames[-1][0]) if frames else None)
        if res.kind == ACTED:
            self.sched.acted(now)
        self.results.append(res)
        self.log.append(LaneRecord(now, "glance", slot.why, {"result": res, "change": slot.change, "near": slot.near}))
        rec = {"kind": "glance", "t": round(now, 2), "why": slot.why, "near": round(self.near, 4),
               "frames": strip.files, "frames_t": strip.frames_t, "latency_ms": round(res.latency_s * 1000),
               "answer": res.kind, "said": res.said, "calls": res.calls, "seen": res.seen}
        est = getattr(self.brain.decider, "last_estimate_s", None)  # a twin's stand-in time for this glance (if any)
        if est is not None:
            rec["est_ms"] = round(est * 1000)
            self.brain.decider.last_estimate_s = None
        if slot.change is not None:
            rec["change"] = round(slot.change, 4)
        if res.dropped:
            rec["dropped"] = res.dropped
        if res.kind == NOTHING and res.raw.strip():
            rec["raw"] = res.raw.strip()[:80]
        self._emit(rec)
        return res

    def _head_free(self, now: float) -> bool:
        """May the glance use the head now (head_owner.HeadArbiter)? If not: the robot's own motion (above), the
        skip logged with its reason -- "head in use: <who>" carries the holder and how long it has held the head."""
        hs = self.head.step(now)
        if hs.free:
            return True
        self._own_motion()
        if any(s in self.policy.skip_when for s in self.states()):
            self.sched.busy(now)  # the quiet gap after the conversation still runs from its end
        extra: Dict[str, Any] = {}
        if hs.hold is not None:
            extra = {"holder": hs.hold.who, "held_s": round(now - hs.hold.since, 1)}
        elif hs.speed is not None:
            extra = {"speed": round(hs.speed, 4)}
        self._skipped(now, hs.why, None, None, extra)
        return False

    def wants_head(self, now: float) -> bool:
        """Does the glance need a still head now (the idle layer gives it up, character controller M4)? Yes once the
        conversation is quiet: no `skip_when` state and its `quiet_after_s` gap over -- the moments the lane watches the
        view for a change (user decision 2026-12-10: idle, the glance owns the head). While the conversation runs, the
        lane takes no glance anyway (NearScheduler: busy / quiet), so the head is free for the idle."""
        if any(s in self.policy.skip_when for s in self.states()):
            return False
        last = self.sched.last_busy
        return last is None or now - last >= self.policy.quiet_after_s

    def turn_over(self, now: float) -> None:
        """A speech turn just ended: the quiet gap after the conversation starts now."""
        self.sched.busy(now)

    def watch_turns(self, clock: Callable[[], float]) -> None:
        """Wrap the brain's `hear` so the end of every speech turn starts the quiet gap (no glance right after)."""
        hear = self.brain.hear

        def heard(text, *a, **k):
            try:
                return hear(text, *a, **k)
            finally:
                self.turn_over(clock())
        self.brain.hear = heard

    def close(self) -> None:
        """Nothing held (the pose-gated lane closed its pose model here)."""


# --- the twin -------------------------------------------------------------------------------------------------------
PERSON_PREFIX = "person_"  # roplay.social.twin_person.PREFIX: the bodies of a twin person


def twin_has_person(robot) -> bool:
    """Is there a person in this twin's scene at all? (No person: no glance, and no frame is rendered for one.)"""
    import mujoco

    m = robot.m
    return any((mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or "").startswith(PERSON_PREFIX) for i in range(m.nbody))


def twin_states(robot, ears, word_s: Optional[float] = None) -> Callable[[], List[str]]:
    """The conversation's states on the twin's clock: listening while a heard line is still being spoken (its onset
    to its transcript), speaking while the robot's last line is being said (its words at the speech model's rate)."""
    from roplay.orchestrator.reflex import WORD_S

    per_word = WORD_S if word_s is None else word_s

    def states() -> List[str]:
        now, out = robot.now(), []
        if any(ln.onset <= now < ln.ready for ln in ears.lines):
            out.append("listening")
        says = robot.entries("say")
        if says and now < says[-1].t + per_word * len(str(says[-1].data.get("text", "")).split()):
            out.append("speaking")
        return out
    return states


def twin_arms_moving(skills, body=None, prefixes: Sequence[str] = ("pick:", "discard:", "place:")) -> Callable[[], bool]:
    """The robot's own arms are in front of its camera: a pick / place / discard, or a gesture playing."""
    def moving() -> bool:
        act = getattr(skills, "activity", "") or ""
        return act.startswith(tuple(prefixes)) or bool(body is not None and body.playing)
    return moving


def twin_frames(robot, camera: str = "head_color") -> Callable[[], Optional[Tuple[float, np.ndarray]]]:
    from roplay.social.responses import FrameTap

    tap = FrameTap(robot, camera)

    def latest() -> Optional[Tuple[float, np.ndarray]]:
        f, _ = tap.latest()
        return float(f.stamp), np.asarray(f.image)
    return latest


def twin_depth(robot, camera: str = "head_depth"):
    """The twin's head depth frames (registered to the colour camera, the robot's driver's way: sim.sensors) as
    near_gate.DepthFrame: metres, the raw image and the joints at that frame (for the own-body mask)."""
    from roplay.social.near_gate import DepthFrame
    from roplay.social.responses import FrameTap

    tap = FrameTap(robot, camera)

    def latest():
        f, _ = tap.latest()
        raw = np.asarray(f.image)
        return DepthFrame(float(f.stamp), raw.astype(np.float32) * float(f.depth_scale_m), raw, dict(f.joints or {}))
    return latest


def head_arbiter(robot, clock: Callable[[], float], sources: Sequence[Callable[[], Optional[str]]] = (), policy=None):
    """Who owns `robot`'s head and is it still (roplay.social.head_owner; configs/social/head.yaml): its joints from
    the robot (twin or RealG2), holders from `sources`. The owner is `.owner` (a task claims the head there)."""
    from roplay.social.glance import load_policy
    from roplay.social.head_owner import HeadOwner, load_head_config, make_arbiter, profile_joints, robot_joints

    cfg = load_head_config()
    pol = policy or load_policy()
    names = profile_joints(robot.profile.groups, cfg["joints"])
    return make_arbiter(HeadOwner(clock, sources), robot.profile.groups, robot_joints(robot, names), pol.near, cfg)


def own_body_mask(policy=None):
    """The own-body mask for a lane (glance_policy.yaml near.own_body), or None when off."""
    from roplay.social.glance import load_policy
    from roplay.social.near_gate import NearConfig, OwnBodyMask

    pol = policy or load_policy()
    cfg = NearConfig.from_policy(pol.near)
    return OwnBodyMask(cfg.radius_m) if cfg.own_body else None


def twin_pose_source(robot, choreography=None, name: str = "truth"):
    """ARCHIVED with the pose-gated lane (the sight lane no longer uses a pose model). The pose source for a twin:
    "truth" (the twin person's own joints projected: needs its choreography) or a model ("mediapipe:heavy", ... :
    roplay.social.event_bench.make_source)."""
    if name == "truth":
        from roplay.social.pose_source import TwinTruth, mujoco_camera

        if choreography is None:
            raise ValueError("the truth pose source needs the person's choreography")
        return TwinTruth(choreography.at, mujoco_camera(robot.m, robot.d, "head_color"))
    from roplay.social.event_bench import make_source

    return make_source(name)


def attach_twin(session, robot, scene, *, sight: Optional[bool] = None, gestures: Optional[bool] = None,
                cfg: Optional[Dict] = None) -> Dict[str, Any]:
    """The session builders' one call (switches default ON in the twin): gestures through act, and a sight lane when a
    person is in the scene (a plain twin table has nobody to look at: no lane, no frame rendered, nothing changes
    there). The lane looks at the twin's head colour and depth (near gate) with the robot's own body cut out.
    Returns {"body": BodyLane|None, "sight": SightLane|None}."""
    cfg = cfg or load_sight_config()
    out: Dict[str, Any] = {"body": None, "sight": None}
    if not getattr(robot, "sees_truth", True):
        return out  # the real robot: no gesture player, no twin frames
    brain = session.brain
    if switch("gestures", True if gestures is None else gestures, cfg):
        out["body"] = attach_gestures(brain, robot, scene, cfg)
        body = out["body"]
        if body is not None and hasattr(session, "idle_hooks"):
            session.idle_hooks.append(lambda now: body.play_pending(now) if body.pending else None)
    if switch("sight", True if sight is None else sight, cfg) and twin_has_person(robot):
        lane = SightLane(brain, twin_frames(robot), twin_depth(robot), twin_states(robot, session.customer.ears),
                         twin_arms_moving(session.skills, out["body"]), cfg=cfg, own=own_body_mask(),
                         head=head_arbiter(robot, robot.now))
        lane.watch_turns(robot.now)
        session.idle_hooks.append(lane.tick)
        out["sight"] = lane
    return out
