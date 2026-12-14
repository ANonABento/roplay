"""The body-language lane: registered gestures played from whatever pose the robot is in, chosen by the brain
(`act`) or by the watcher's events (roplay.social), and kept out of the way of the running action by rules that are
data (configs/social/body_language.yaml), twin prototype 2026-12-10.

- What a gesture moves: its manifest (`params.parts`). What the running activity occupies: the `busy` table, by
  activity prefix (hand-written skills have no manifest).
- Free parts: it plays. While idle, as a registry skill (roplay.factory.gesture.skill: a way in from the current
  pose, the clip, a way out; queued gestures chain with no rest pose between them, `sequence`). During an action
  and only on `layer_parts` (the head): layered on the action's stream, twin only (`Overlay`).
- Taken parts: `on_conflict` in order: substitute (the first substitute whose parts are free), defer (played when
  the body is free, unless too old by then), drop.
- A gesture the skill refuses (no room here: the bow at the table) falls through to its substitutes too.
- A reflex hold stops a layered gesture (`Overlay.stop`); the brain is told what was played (`on_note`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

from roplay.storage.schemas import Receipt

POLICY = Path(__file__).resolve().parents[3] / "configs" / "social" / "body_language.yaml"
ALL_PARTS = ("torso", "head", "l_arm", "r_arm")
PLAY, LAYER, SUBSTITUTE, DEFER, DROP = "play", "layer", "substitute", "defer", "drop"


@dataclass(frozen=True)
class BodyPolicy:
    busy: Tuple[Tuple[str, Tuple[str, ...]], ...]
    on_conflict: Tuple[str, ...]
    substitutes: Dict[str, Tuple[str, ...]]
    defer_max_s: float
    layer_parts: Tuple[str, ...]
    repeat_gap_s: float = 0.0  # the same gesture asked again within this (playing, waiting, or just played): dropped

    def busy_parts(self, activity: str) -> Tuple[str, ...]:
        for prefix, parts in self.busy:
            if (activity.startswith(prefix) if prefix else not activity):  # "": idle only
                return parts
        return ALL_PARTS  # an activity the table does not know: the whole body


def load_body_policy(path: Path | str = POLICY) -> BodyPolicy:
    d = yaml.safe_load(Path(path).read_text())
    return BodyPolicy(tuple((b["activity"], tuple(b["parts"])) for b in d["busy"]), tuple(d["on_conflict"]),
                      {k: tuple(v) for k, v in (d.get("substitutes") or {}).items()}, float(d["defer_max_s"]),
                      tuple(d.get("layer_parts") or ()), float(d.get("repeat_gap_s", 0.0)))


@dataclass
class BodyDecision:
    asked: str
    verdict: str  # play / layer / substitute / defer / drop
    gesture: str = ""  # what will play ("" for defer / drop)
    why: str = ""


def decide(policy: BodyPolicy, gestures: Dict[str, Tuple[str, ...]], asked: str, busy: Sequence[str],
           can_layer: bool) -> BodyDecision:
    """The rule (module doc), pure: what happens to `asked` with `busy` parts taken. `can_layer`: something is
    running that a gesture may be layered on (else free parts mean idle: play)."""
    def fits(g: str) -> Optional[str]:
        parts = set(gestures.get(g, ALL_PARTS))
        if parts & set(busy):
            return None
        if not busy:
            return PLAY
        if can_layer and parts <= set(policy.layer_parts):
            return LAYER
        return None

    if asked not in gestures:
        return BodyDecision(asked, DROP, "", f"no registered gesture {asked!r}")
    v = fits(asked)
    if v:
        return BodyDecision(asked, v, asked, "free" if v == PLAY else f"layered on {', '.join(policy.layer_parts)}")
    taken = sorted(set(gestures[asked]) & set(busy)) or sorted(busy)
    for rule in policy.on_conflict:
        if rule == SUBSTITUTE:
            for s in policy.substitutes.get(asked, ()):
                if s in gestures and fits(s):
                    return BodyDecision(asked, SUBSTITUTE, s, f"{', '.join(taken)} busy: {s} instead")
        elif rule == DEFER:
            return BodyDecision(asked, DEFER, "", f"{', '.join(taken)} busy: later")
        elif rule == DROP:
            break
    return BodyDecision(asked, DROP, "", f"{', '.join(taken)} busy")


class Overlay:
    """A head gesture layered on whatever else is commanded (twin only): one servo target per control period,
    written each physics step into the gesture's own joints (and the robot's commanded targets, so a hold or a
    servo check sees them). Chained into `SimRobot.step_watch`."""

    def __init__(self, robot, names: Sequence[str], rows: np.ndarray, t0: float, label: str):
        self.r, self.names, self.rows, self.t0, self.label = robot, list(names), rows, t0, label
        self.dt = 1.0 / robot.profile.control.joint_servo_rate_hz
        self.act = [robot._act[n] for n in self.names]
        self.stopped = False

    @property
    def t_end(self) -> float:
        return self.t0 + len(self.rows) * self.dt

    def done(self, now: float) -> bool:
        return self.stopped or now >= self.t_end

    def tick(self) -> None:
        if self.stopped:
            return
        k = int((self.r.now() - self.t0) / self.dt)
        if k < 0 or k >= len(self.rows):
            return
        for a, n, v in zip(self.act, self.names, self.rows[k]):
            self.r._target[n] = float(v)
            self.r.d.ctrl[a] = float(v)

    def stop(self) -> None:
        self.stopped = True


class BodyLane:
    """The lane (module doc). `registry`: a SkillRegistry holding gesture skills; `skills`: the SimSkills (its
    `activity`, `held`, `_doing`); `scene`: what a gesture fits itself to (the table's TabletopMeas)."""

    def __init__(self, registry, robot, skills, scene, policy: Optional[BodyPolicy] = None):
        from roplay.factory.gesture.skill import GestureParams

        self.reg, self.r, self.sk, self.scene = registry, robot, skills, scene
        self.policy = policy or load_body_policy()
        self.gestures: Dict[str, Tuple[str, ...]] = {}
        for name in registry.names():
            p = registry.manifest(name).params or {}
            if "gesture" in p:
                self.gestures[name] = tuple(GestureParams.model_validate(p).parts)
        self.pending: List[Tuple[float, BodyDecision, str]] = []  # (asked at, decision, why) waiting for a free body
        self.log: List[Dict] = []  # every request and play, for the timeline
        self.overlay: Optional[Overlay] = None
        self.on_note: Optional[Callable[[float, str], None]] = None
        self.playing = False

    # --- state -------------------------------------------------------------------------------------------------
    def busy(self) -> Tuple[str, ...]:
        parts = set(self.policy.busy_parts(getattr(self.sk, "activity", "") or ""))
        if self.overlay is not None and not self.overlay.done(self.r.now()):
            parts |= set(self.gestures.get(self.overlay.label, ()))
        if self.playing:
            parts |= set(ALL_PARTS)
        return tuple(sorted(parts))

    def moving(self) -> bool:
        return bool(getattr(self.sk, "activity", "")) or self.playing

    def allowed_now(self) -> List[str]:
        """Gestures that would play or layer now (what the side talk may offer the decider)."""
        busy, lay = self.busy(), self.moving()
        return [g for g in self.gestures if decide(self.policy, self.gestures, g, busy, lay).verdict in (PLAY, LAYER)]

    def _note(self, now: float, what: str) -> None:
        if self.on_note is not None:
            self.on_note(now, what)

    # --- requests ----------------------------------------------------------------------------------------------
    def request(self, name: str, now: float, why: str = "") -> BodyDecision:
        """Ask for a gesture (the watcher's response, the side talk's `act`). Plays when the session is idle next
        (`play_pending`), or now on the head if it may layer."""
        d = decide(self.policy, self.gestures, name, self.busy(), self.moving())
        if self._repeat(name, now):  # the brain's act and the watcher's response for one greeting: once
            d = BodyDecision(name, DROP, "", f"{name} already under way")
        self.log.append({"t": round(now, 3), "what": "request", "asked": name, "verdict": d.verdict,
                         "gesture": d.gesture, "why": d.why, "for": why})
        if d.verdict == LAYER or (d.verdict == SUBSTITUTE and self.moving()):
            if not self._layer(d.gesture, now, why):
                self.pending.append((now, BodyDecision(name, DEFER, "", "layering refused"), why))
        elif d.verdict in (PLAY, SUBSTITUTE, DEFER):
            self.pending.append((now, d, why))
        else:
            self._note(now, f"did not {name} ({d.why})")
        return d

    def _repeat(self, name: str, now: float) -> bool:
        same = {name, *self.policy.substitutes.get(name, ())}
        if any(d.asked in same or d.gesture in same for _, d, _ in self.pending):
            return True
        if self.overlay is not None and not self.overlay.done(now) and self.overlay.label in same:
            return True
        return any(x["what"] in ("start", "layer_start") and (x.get("gesture") in same or x.get("asked") in same)
                   and (self.playing or now - x["t"] <= self.policy.repeat_gap_s + self._last_len(x)) for x in self.log)

    def _last_len(self, start: Dict) -> float:
        """How long the gesture begun at `start` ran (its end entry), 0 if it has not ended."""
        end = next((x for x in self.log if x["what"] == "end" and x.get("t_start") == start["t"]), None)
        return (end["t"] - start["t"]) if end else 0.0

    def from_brain(self, clip: str, now: float) -> Receipt:
        """`act(clip)` from the brain: it speaks between tool calls, so the body is usually free: play it now."""
        d = self.request(clip, now, why="brain act")
        if d.verdict in (PLAY, SUBSTITUTE) and not self.moving():
            rs = self.play_pending(now)
            r = rs[-1] if rs else None
            if r is not None:
                return r.model_copy(update={"tool": "act", "args": {"clip": clip}})
        return Receipt(tool="act", args={"clip": clip}, status="done" if d.verdict != DROP else "refused",
                       say=f"{clip}: {d.verdict} ({d.why})")

    # --- playing -----------------------------------------------------------------------------------------------
    def play_pending(self, now: float) -> List[Receipt]:
        """Play what is waiting, in order, chained (no rest pose between two). Too old: dropped."""
        from roplay.factory.gesture.skill import RETURN_ARG, GestureParams

        todo = []
        for asked_at, d, why in self.pending:
            if now - asked_at > self.policy.defer_max_s:
                self.log.append({"t": round(now, 3), "what": "dropped", "asked": d.asked, "why": "too late"})
                self._note(now, f"did not {d.asked} (too late)")
                continue
            todo.append((d.gesture or d.asked, d.asked, why))
        self.pending = []
        out: List[Receipt] = []
        every = list(self.r.profile.joints)
        origin = dict(zip(every, self.r.commanded_positions(every), strict=True))
        k = 0
        while k < len(todo):
            name, asked, why = todo[k]
            tries = [name] + [s for s in self.policy.substitutes.get(name, ()) if s in self.gestures and s != name]
            nxt = set()
            if k + 1 < len(todo):
                nxt = set(GestureParams.model_validate(self.reg.manifest(todo[k + 1][0]).params).joints)
            rc = None
            for g in tries:
                mine = GestureParams.model_validate(self.reg.manifest(g).params).joints
                target = {j: (None if j in nxt else origin[j]) for j in mine}
                t0 = self.r.now()
                self.log.append({"t": round(t0, 3), "what": "start", "gesture": g, "asked": asked, "for": why})
                self.playing = True
                try:
                    rc = self.reg.run(g, self.r, {}, {RETURN_ARG: __import__("json").dumps(target)}, scene=self.scene,
                                      holding=getattr(getattr(self.sk, "held", None), "item", None), doing=self.sk._doing)
                finally:
                    self.playing = False
                    self.sk.activity = ""
                d = rc.data or {}
                self.log.append({"t": round(self.r.now(), 3), "what": "end", "gesture": g, "status": rc.status,
                                 "say": rc.say[:160], "lead_in_s": d.get("lead_in_s"), "clip_s": d.get("clip_s"),
                                 "lead_out_s": d.get("lead_out_s"), "scale": d.get("scale"), "t_start": round(t0, 3)})
                out.append(rc)
                if rc.status == "done":
                    self._note(t0, f"you did {g}" + (f" (for {why})" if why else ""))
                    break
                if rc.status == "stopped":
                    break
            k += 1
        return out

    def _layer(self, name: str, now: float, why: str) -> bool:
        """Start `name` on the head over the running action (twin only): the gesture skill's own fit (way in, clip,
        way out back to where the head is), checked in a private twin at the robot's joints, then streamed."""
        from roplay.factory.gesture.skill import GestureSkill, _twin

        sk = GestureSkill(self.reg.manifest(name))
        every = list(self.r.profile.joints)
        try:
            twin = _twin(self.scene, dict(zip(every, self.r.joint_positions(every), strict=True)), self.r.profile)
        except Exception as e:  # noqa: BLE001 -- no twin here: nothing layered
            self.log.append({"t": round(now, 3), "what": "layer_refused", "gesture": name, "why": str(e)[:120]})
            return False
        cur = np.array(self.r.commanded_positions(sk.names), float)
        run, _ = sk.fit(twin, cur, cur.copy())
        if run is None:
            self.log.append({"t": round(now, 3), "what": "layer_refused", "gesture": name, "why": "no fit"})
            return False
        rows = np.vstack([run["lead"], run["Q"], run["out"]])
        self.overlay = Overlay(self.r, sk.names, rows, self.r.now(), name)
        self.log.append({"t": round(now, 3), "what": "layer_start", "gesture": name, "for": why,
                         "s": round(len(rows) * self.overlay.dt, 2), "scale": run["scale"]})
        self._note(now, f"you did {name} while working" + (f" (for {why})" if why else ""))
        return True

    def step(self) -> None:
        """Per physics step (chained into step_watch): the layered gesture's next target."""
        if self.overlay is not None:
            self.overlay.tick()
            if self.overlay.done(self.r.now()):
                self.log.append({"t": round(self.r.now(), 3), "what": "layer_end", "gesture": self.overlay.label,
                                 "stopped": self.overlay.stopped})
                self.overlay = None


class StepHub:
    """Several per-step watchers on one `SimRobot.step_watch` (it holds one)."""

    def __init__(self, robot, *watchers: Callable[[], None]):
        self.watchers = [w for w in watchers if w is not None]
        prev = getattr(robot, "step_watch", None)
        if prev is not None:
            self.watchers.insert(0, prev)
        robot.step_watch = self

    def add(self, w: Callable[[], None]) -> None:
        self.watchers.append(w)

    def __call__(self) -> None:
        for w in self.watchers:
            w()
