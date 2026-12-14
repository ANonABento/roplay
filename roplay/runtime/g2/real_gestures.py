"""`act(clip)` on the real robot in a talk session: a registered gesture, rehearsed in the twin from where the robot
is, then played on the robot by the same player the console's Play on robot uses (roplay/runtime/g2/gesture_player.py).

The one call that attaches it (the session builder's, after the session and its RealG2 exist):

    from roplay.runtime.g2.real_gestures import attach_real_gestures
    rg = attach_real_gestures(session, robot, scene=lambda: latest_look_meas, head_owner=lane_head_owner)

- `session`: a session with `brain.tb` (its ToolBox: `tb.skills` is wrapped so `act(clip)` comes here; the cleared
  gestures join `tb.clips` and are named once in the system prompt), or a skills object (then the wrapper is returned
  as `rg.acts` and the caller puts it where tools.py's `skills.act` is called).
- `robot`: the session's RealG2 (it holds the motion lock already; its gate, dead-man and speed are the session's).
- `scene`: the space around the robot the rehearsal is built in: a TabletopMeas, or a function returning the latest
  one. None: the skills' fresh eyes look (`skills.look_meas`, RehearsedSkills); with none of these a gesture is refused
  (never rehearsed in a made-up empty space next to a real table).
- `head_owner`: roplay.social.head_owner.HeadOwner of the session's sight lane, if any: a head gesture claims the head
  for as long as it plays (the glance takes no frame meanwhile) and is refused while someone else holds it.
- `registry_dir`: the gestures (default: sight.yaml `gesture_registry` / $ROPLAY_GESTURE_REGISTRY, registry_modular).

What `act(clip)` does for a registered gesture (any other clip: the skills' own `act`, as before):
1. Cleared? Only a gesture whose manifest says real_ok for this robot (a person cleared it in the console's Library,
   logged with who, when and at what speed) plays; otherwise the brain gets a refusal it can talk about ("I haven't
   been cleared to wave on this robot yet").
2. Free? The body-language rules (configs/social/body_language.yaml, roplay.orchestrator.next.body_lane.decide) with
   the skills' activity: parts taken -> the first cleared substitute whose parts are free (a nod instead of a wave
   while the arms work), else refused ("my arms are busy"). Nothing is layered or deferred on the robot (one mover).
3. Rehearsed: the gesture skill runs in a fresh twin of `scene` at the robot's joints now, at the speed class of the
   speed the play will run under (gesture_player.use_for_play, its interlock read now: near -> near; the operator-only
   session -> envelope, under the operator link limit, or vendor_limits when the vendor's contact detection reads back
   on; the ways in and out at the same class since 12-12), its
   commanded ticks recorded (roplay.factory.bench.run.run_gesture). A passing rehearsal from the same joints (within
   start_tol_rad), scene, speed and manifest is reused (session_cache). Right after another gesture moved the robot
   (one queued behind it), the joints are first let settle (`settle`, bounded: SETTLE_TIMEOUT_WINDOWS) so the
   rehearsal does not start from a head still trailing its last command (12-12 17:10).
4. Played: gesture_player.play on the session's RealG2 -- every check of a console play (the plan against the limits
   and the speed in use, the start, the gate / PAUSE / STOP / dead-man, the tube); the skills' activity says
   "gesture:<name>" meanwhile. The record goes to $ROPLAY_DATA/gesture_play/ and the receipt says what happened.
   Refused at the start check (the robot not where the rehearsal began): rehearsed again from the live pose and
   played, once (START_RETRIES); every check still runs on the second plan.
5. `rest` (robot_play.yaml `rest`, a start pose saved): the same rehearse -> check -> play with a manifest made for
   the console's start pose (roplay.runtime.g2.start_pose; roplay.factory.gesture.skill.rest_manifest / RestSkill):
   a way from wherever the robot is -- a gesture held mid-way by a stop too -- to that pose at the gesture speed class,
   and no way out. No Library clearance: it is no clip (RESET drives there unrehearsed). Already there: nothing moves.
6. Phased gestures (character controller M1; configs/gestures/character.yaml): a vendor clip (the base library, under
   the session name when it is cleared itself) or a clip the config names is cut into phases
   (roplay.factory.gesture.clip_phases) and played as rehearsed pieces chained at run time (roplay.runtime.g2.chain):
   a way in from the live pose (rehearsed live, cached), the stroke, a hold (a still pose; held while character.yaml
   `holds` says, read from the voice's events: `events`, roplay.social.voice_events) and a way out to the rest pose,
   each rehearsed from its join pose (pre-rehearsed by `warm` at the session's pre-rehearsal) and checked by
   check_rehearsal; the chain refuses pieces that do not join, and the joined plan goes through play's checks whole.
   Phase-less clips play as in 3-4, unchanged.
7. Interruption (character controller M2, plan §2.2 / §2.4). A person's stop BRAKES the gesture to a full stop along
   its own rehearsed rows within the vendor's acceleration (gesture_player.play, roplay.runtime.g2.brake) and it STAYS
   there (`stopped`): nothing returns by itself. The next `act` -- `rest` or any gesture -- first leaves the stop by
   rewinding along the path already played back to the last join pose (`_leave_stop`: the same rows reversed, from
   rest, within the same acceleration, through every check of a play), then plays as usual from there (rest's way to
   the start pose, a gesture's own way in). A rewind that cannot be used (too old for its rehearsal, the space looked
   different, refused by the checks, the robot moved since) is not played: the act is rehearsed from where the robot
   is, as before M2. Pre-emption: a gesture asked while a phased one plays takes over at the playing one's next join
   pose (character.yaml `preempt_on`; gesture_player.play's `cut`), not after its whole way out.
8. Head layers (character controller M3; roplay.runtime.g2.head_layer). A head clip listed for a held gesture
   (character.yaml `layers`, e.g. nod over thinking) is pre-checked once per (head clip x hold pose) pair in the twin
   (`precheck_layers`, at the pre-rehearsal: never on a play's path) -- the head moving while the arms hold -- and a
   passing layer's rows are carried in the held gesture's plan (head_layer.with_layers: checked whole by check_plan,
   in the tube, every row through RealG2's per-tick checks). Asked while that gesture plays and before its hold ends
   (`layer`, from the gesture runner), it plays over the hold and the hold goes on. An unchecked or failed pair, or one
   asked too late, plays after the hold, as before M3 (`requeue`).
9. The body-share fit (12-15: a bow in front of a real table bows less, not refused). A phased gesture a piece of which
   finds no room at full size (the fit refused it, or the twin touched or came too close: `_no_room`) and that moves
   the torso or head is made again with the torso's and head's excursion from the rest pose at a smaller share, the
   arms' part as it is (clip_phases.body_share: the torso's pitch is what carries the arms toward what is in front),
   and rehearsed and chained whole again -- every piece through check_rehearsal, the chain through its join check,
   the plan through play's checks, nothing loosened. The largest share that passes is played (found as the gesture
   skill finds its own: full size, then skill.MIN_SCALE, then halving to SCALE_STEP; the share found last for that
   gesture, scene and class is tried first), so it grows back to full size in the open. None passes: refused as
   before. The receipt says the share ("with its torso and head at 60%").

Numbers: configs/gestures/robot_play.yaml, configs/gestures/character.yaml.
"""

from __future__ import annotations

import json
import logging
import time

import numpy as np
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from roplay.factory.gesture.skill import REST, REST_PARTS
from roplay.runtime.g2 import gesture_player as GP
from roplay.storage.schemas import Receipt

_log = logging.getLogger("roplay.voice")
ACT = "act"
SESSION_SOURCE = "session"  # the RunSpec's skill / scene label for a session's rehearsal (its scene is handed in)

# --- a gesture right after another (fix 12-12 17:10: `rest` queued behind a nod was rehearsed from a pose read the
# moment the nod ended, while the streamed head still trailed its command; at play the head was 26 mrad off) ---------
# How long to wait at most for the joints to settle, in head tracking windows (robot_play.yaml head_track_window_s,
# 0.25 s = ~2x the head's measured ~110 ms trail): 4 -> 1.0 s. Robot 12-12: the head was still 26 mrad off ~0.6 s
# after the nod's end (rehearsal time included), so the bound must exceed 0.6 s; past it the pose is read anyway and
# the play's own start check (plus the one retry below) decides. The gesture is off the turn: no reply waits for this.
# (A joint counts as settled when it moves slower than start_tol_rad per head_track_window_s, 0.01 / 0.25 = 0.04 rad/s:
# slower than that it cannot leave the start tolerance within one tracking window. Sampled every profile
# lookahead.lead_s, the arm's measured lag, 78 ms, 12-08 fit: a joint still catching up moves within one lag.
# Velocity, not "at the last command": the streamed head's commands are not kept by RealG2 (commanded_positions
# falls back to the measured head, which would always look settled).)
SETTLE_TIMEOUT_WINDOWS = 4.0
# The start check refuses a play that does not start where its rehearsal did: re-rehearse from the live pose and play
# this many times more (one; the brief of 12-12: a second miss means something else moves the robot -- refuse).
START_RETRIES = 1
START_ABORT = "start"  # gesture_player.play's abort kind when check_start refused before moving


class RealGestures:
    """The session's gesture player (module doc). `play(clip)` -> a Receipt for the brain."""

    def __init__(self, robot, skills, registry_dir: Path, *, scene=None, head_owner=None,
                 cfg: Optional[Dict[str, Any]] = None, policy=None,
                 rehearse: Optional[Callable[..., Tuple[Dict[str, Any], Optional[Dict[str, Any]]]]] = None,
                 rest_pose: Optional[Callable[[], Optional[Dict[str, float]]]] = None,
                 char_cfg: Optional[Dict[str, Any]] = None):
        from roplay.orchestrator.next.body_lane import load_body_policy
        from roplay.runtime.g2.start_pose import start_pose_joints

        self.r, self.sk, self.dir = robot, skills, Path(registry_dir)
        # `rest` (module doc, 5): where it goes -- the console's start pose (start_pose.py) -- or None: not offered
        self.rest_pose = rest_pose or start_pose_joints
        self.scene, self.head_owner = scene, head_owner
        self.cfg = cfg or GP.load_config()
        self.policy = policy or load_body_policy()
        self._rehearse = rehearse or self.rehearse_in_twin
        self._reg_key: Optional[Tuple] = None
        self._manifests: Dict[str, Any] = {}
        self._files: Dict[str, Path] = {}
        self.cache: "OrderedDict[Tuple, Tuple[Dict[str, Any], Dict[str, Any]]]" = OrderedDict()
        # --- character controller M1 (configs/gestures/character.yaml; module doc, 6) ---
        self.char = char_cfg if char_cfg is not None else load_character_config()
        self.pieces: "OrderedDict[Tuple, Tuple[Dict[str, Any], Dict[str, Any]]]" = OrderedDict()  # piece rehearsals
        self._piece_manifests: Dict[str, Any] = {}  # piece name -> its manifest (made from the clip and the rest pose)
        self._phased: Dict[Tuple, Any] = {}  # (gesture, file, rest pose, share) -> Phased, or None for a phase-less clip
        self._body_share: Dict[Tuple, float] = {}  # (gesture, scene, class) -> the body share that fit last (module doc, 9)
        self.events = None  # roplay.social.voice_events.VoiceEvents (SocialLive sets it): what a hold waits on
        self.log: List[Dict[str, Any]] = []
        self._moved_end: Optional[float] = None  # robot clock when the last play that moved ended (settle)
        self.last_class: Optional[str] = None  # the class the last play rehearsed at (`class_now`)
        self.stopped: Optional[Stopped] = None  # where a person's stop left the robot (M2; module doc, 7)
        # --- head layers (M3; module doc, 8) ---
        self.layer_checks: Dict[Tuple, Dict[str, Any]] = {}  # the pairs' verdicts: (hold gesture, head clip, class) ->
        self._layer_refused: Dict[Tuple, Tuple[Dict[str, Any], float]] = {}  # a refused pair's rehearsal, by its key
        self._layer_share: Dict[Tuple[str, str], float] = {}  # (held gesture, head clip) -> the share of it that fits
        self._layer_made: Dict[str, Tuple[Any, List]] = {}  # held gesture -> (its hold piece, layer_manifests' answer)
        self.layering = None  # head_layer.LayerQueue of the play under way (offers land there), else None
        self.requeue: Optional[Callable[[str], Any]] = None  # the gesture runner's submit: a layer not played goes there
        self.acts = RealGestureActs(skills, self)
        self._load()

    # --- the registry (read again when a file changes: a clearance in the console counts at once) -------------------
    def _load(self) -> None:
        from roplay.factory.gesture.skill import GestureParams
        from roplay.skills.manifest import parse_manifest

        import yaml

        files = sorted(p for p in self.dir.glob("*.yaml") if not p.name.startswith("_")) if self.dir.is_dir() else []
        lib, vdir = library_files(self.char)
        key = tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in files + [f for f in lib.values() if f.exists()])
        if key == self._reg_key:
            return

        def read(p: Path):
            try:
                m = parse_manifest(yaml.safe_load(p.read_text()), str(p))
                if "gesture" in (m.params or {}):
                    GestureParams.model_validate(m.params)
                    return m
            except Exception as e:  # noqa: BLE001 -- one bad file hides nothing else
                _log.info("[voice] gesture %s does not load: %s", p.name, e)
            return None
        out, where = {}, {}
        for p in files:
            if (m := read(p)) is not None:
                out[m.name], where[m.name] = m, p
        # the vendor clips are the base library (character.yaml `library`, plan 12-12 decision 3): one replaces the
        # factory clip of its session name only when it is cleared for this robot itself (a clip never plays on the
        # clearance of another)
        eid = self.r.profile.embodiment_id
        for name, p in lib.items():
            m = read(p) if p.exists() else None
            if m is None:
                continue
            if self.is_cleared(m):
                out[name], where[name] = m, p
                _log.info("[voice] gesture %s: the vendor's %s (%s)", name, m.name, p)
            else:
                _log.info("[voice] gesture %s: the vendor's %s is not cleared for this robot (%s): the factory clip "
                          "plays", name, m.name, vdir)
        self._manifests, self._files, self._reg_key = out, where, key

    @property
    def gestures(self) -> Dict[str, Tuple[str, ...]]:
        """{name: its body parts} of every registered gesture, and `rest` when it is on (rest_on)."""
        self._load()
        out = {n: tuple(m.params.get("parts") or ()) for n, m in self._manifests.items()}
        if self.rest_on():
            out[REST] = REST_PARTS
        return out

    def rest_on(self) -> bool:
        """`rest` is offered: robot_play.yaml `rest` on and the console's start pose saved (else, like RESET, it
        never drives to a guessed pose)."""
        if not self.cfg.get("rest", False) or REST in self._manifests:  # (a registry clip of that name: its own)
            return False
        try:
            return self.rest_pose() is not None
        except Exception:  # noqa: BLE001 -- an unreadable pose file: no rest, never no session
            _log.exception("[voice] gesture the start pose could not be read")
            return False

    def manifest_of(self, name: str, joints: Optional[Dict[str, float]] = None):
        """The manifest `name` rehearses: the registry's, a phased gesture's piece (made by `phased`), or for `rest`
        one made for the start pose now."""
        if name in self._piece_manifests:
            return self._piece_manifests[name]
        if name == REST and name not in self._manifests:
            from roplay.factory.gesture.skill import rest_manifest

            pose = self.rest_pose()
            if pose is None:
                raise ValueError("no start pose saved")
            return rest_manifest(pose)
        return self._manifests[name]

    def cleared(self) -> List[str]:
        """The gestures cleared for this robot (real_ok for its embodiment)."""
        self._load()
        eid = self.r.profile.embodiment_id
        return [n for n, m in self._manifests.items() if self.is_cleared(m, eid)]

    def is_cleared(self, m, eid: Optional[str] = None) -> bool:
        """May `m` play on this robot: cleared by a person (real_ok for this embodiment), or any gesture when
        robot_play.yaml `require_clearance` is false (user 12-12: the clear step removed; the twin rehearsal must still
        pass, and every per-tick check and the vendor's contact detection still apply)."""
        if not self.cfg.get("require_clearance", True):
            return True
        v = m.verified_on(eid or self.r.profile.embodiment_id)
        return v is not None and bool(v.real_ok)

    def class_now(self) -> str:
        """The speed class a play would rehearse at, without asking the vendor anything (for a pre-rehearsal from a
        background thread: no GDK service call there, GDK_LOCK_NOTE): in the operator mode the last play's, and before
        the first play vendor_limits when nothing but the contact detection's reading (made at play) stands in its way
        (GP.vendor_offered) -- the class the play uses with the interlock on (fix 12-12 19:09: the pre-rehearsal ran at
        envelope while every play rehearsed at vendor_limits); else the mode's. A wrong guess costs only a rehearsal:
        the play reads the interlock itself and rehearses at the class it plays under (`_play_one`)."""
        from roplay.factory.gesture.speeds import VENDOR_LIMITS

        mode = GP.speed_in_use(self.r)["mode"]
        if mode == "operator" and self.last_class is not None:
            return self.last_class
        if mode == "operator" and not GP.vendor_offered(self.r, self.cfg):
            return VENDOR_LIMITS
        return GP.class_for_mode(mode)

    # --- the scene ------------------------------------------------------------------------------------------------
    def scene_now(self):
        s = self.scene() if callable(self.scene) else self.scene
        if s is None:
            s = getattr(self.sk, "look_meas", None)
        return s if hasattr(s, "table") else None

    # --- act ------------------------------------------------------------------------------------------------------
    def play(self, clip: str) -> Receipt:
        """`act(clip)` for a registered gesture (module doc): played, a substitute played, or refused with why."""
        from roplay.orchestrator.next.body_lane import DROP, LAYER, PLAY, SUBSTITUTE, decide

        t0 = self.r.now()

        def answer(status: str, say: str, **data: Any) -> Receipt:
            self.log.append({"t": round(t0, 3), "asked": clip, "status": status, "say": say[:200]})
            _log.info("[voice] gesture %s: %s (%s)", clip, status, say[:160])
            return Receipt(tool=ACT, args={"clip": clip}, status=status, say=say[:300], data=data, t_start=t0,
                           t_end=self.r.now())

        gestures = self.gestures
        if clip not in gestures:
            return self.sk.act(clip)
        # (`rest` needs no clearance in the Library: it is no clip but the way to the console's start pose, rehearsed
        # and checked like every gesture before it moves -- RESET drives there with no rehearsal at all)
        ok = set(self.cleared()) | ({REST} if REST in gestures else set())
        if clip not in ok:
            return answer("refused", f"I can't {clip} on this robot yet: that gesture hasn't been cleared for the real "
                                     f"robot (a person clears it in the console after watching it in the twin).",
                          why="not cleared")
        busy = self.policy.busy_parts(getattr(self.sk, "activity", "") or "")
        # (busy parts: something else runs; only a gesture on the layer parts (the head) may go beside it)
        d = decide(self.policy, {g: p for g, p in gestures.items() if g in ok}, clip, busy, bool(busy))
        if d.verdict not in (PLAY, SUBSTITUTE, LAYER):
            return answer("refused", f"I can't {clip} right now: {d.why}." if d.verdict == DROP or d.why else
                          f"I can't {clip} right now.", why=d.why, verdict=d.verdict)
        name = d.gesture
        parts = set(gestures[name])
        if busy and not parts <= set(self.policy.layer_parts):
            return answer("refused", f"I can't {clip} right now: {', '.join(busy)} busy.", why="busy")
        hold = None
        if "head" in parts and self.head_owner is not None:
            h = self.head_owner.holder()
            if h is not None:
                return answer("refused", f"I can't {clip} right now: my head is in use ({h.who}).", why="head in use")
            hold = self.head_owner.claim(f"gesture {name}")
        try:
            rc = self._play_one(name, answer, beside=bool(busy))
        finally:
            if hold is not None:
                self.head_owner.release(hold)
        if name != clip and rc.status == "done":
            return rc.model_copy(update={"say": f"{d.why}: did {name} instead of {clip}."[:300]})
        return rc

    def _play_one(self, name: str, answer, beside: bool = False) -> Receipt:
        """Rehearse `name` from where the robot is and play it. `beside`: another task holds the arms / torso (a head
        gesture goes beside it): only the gesture's own joints must be at the rehearsal's start, and the skills'
        activity stays the task's."""
        meas = self.scene_now()
        if meas is None:
            return answer("refused", f"I can't {name} safely here: I have no look at the space around me yet to "
                                     f"rehearse it in.", why="no scene")
        P = self.r.profile
        use = GP.use_for_play(self.r, self.cfg)  # (the interlock, read now: the vendor's limits or the session's caps)
        klass = GP.class_for_use(use)
        self.last_class = klass
        if (vn := use.get("vendor")) and vn.get("why"):
            _log.info("[voice] gesture %s at the session's caps: the vendor's limits are not in use (%s)", name, vn["why"])
        every = list(P.joints)
        if self.stopped is not None and (rc := self._leave_stop(name, meas, use, beside, answer)) is not None:
            return rc
        self._settle_after_last()
        for attempt in range(1 + START_RETRIES):
            joints = {j: float(v) for j, v in zip(every, self.r.joint_positions(every))}
            if name == REST and (there := self._at_rest(joints)) is not None:
                return answer("done", there, why="already there")
            ph = self.phased(name)
            try:
                if ph is not None:  # character controller M1: rehearsed pieces, chained (roplay.runtime.g2.chain)
                    res, plan, bad = self._chained(name, ph, meas, joints, klass, reuse=attempt == 0)
                else:
                    res, plan_msg = self._cached(name, meas, joints, klass, reuse=attempt == 0)
                    plan = self._plan_of(name, plan_msg, klass)
                    bad = GP.check_rehearsal(res, res.get("_at"), plan, self.cfg)
            except Exception as e:  # noqa: BLE001 -- no rehearsal: nothing moves
                return answer("failed", f"I couldn't rehearse {name}: {type(e).__name__}: {e}"[:300],
                              stage="rehearse")
            if bad:
                return answer("refused", f"I won't {name} here: {bad[0]}.", why=bad[0], stage="rehearse",
                              rehearsal={k: res.get(k) for k in ("verdict", "say", "scale", "unsafe", "contacts")})
            rec = self._stream(name, plan, use, beside, hold=self.hold_for(name) if ph is not None else None,
                               cut=self.preempt_for() if ph is not None else None, layered=True)
            if rec.get("moved") or (rec.get("abort") or {}).get("kind") != START_ABORT or attempt == START_RETRIES:
                break
            _log.info("[voice] gesture %s: the robot was not at the rehearsal's start (%s): rehearsing again from "
                      "where it is (retry %d of %d)", name, rec.get("why"), attempt + 1, START_RETRIES)
            self.log.append({"t": round(self.r.now(), 3), "asked": name, "status": "retry", "say": str(rec.get("why"))})
        if rec.get("moved"):
            self._moved_end = self.r.now()
        self._note_stop(plan, rec, res.get("_at"), meas)
        path = GP.write_record({**rec, "skill": f"{SESSION_SOURCE}/{name}", "rehearsal": {
            k: res.get(k) for k in ("verdict", "scale", "form", "times", "clearance", "body_share")}}, self.cfg)
        small = {"record": path, "speed": rec.get("speed"), "tracking": rec.get("tracking"), "abort": rec.get("abort"),
                 "start": rec.get("start")}
        if rec.get("ok"):
            scale = res.get("scale")
            smaller = "" if scale is None or float(scale) >= 1.0 else (
                f" with its torso and head at {float(scale):.0%} (the space in front is tight)"
                if res.get("body_share") else f" at {float(scale):.0%} of its size")
            if rec.get("preempted"):
                small["preempted"] = rec["preempted"]
            return answer("done", f"Did {name}{smaller}.", **small)
        kind = (rec.get("abort") or {}).get("kind")
        if not rec.get("moved"):
            return answer("refused", f"I didn't {name}: {rec.get('why')}", **small)
        return answer("stopped" if kind in ("stop", "deadman", "interrupted") else "failed",
                      f"{name} was cut short: {rec.get('why')}", stage=kind, **small)

    def _plan_of(self, name: str, plan_msg: Optional[Dict[str, Any]], klass: str):
        """A rehearsal's plan dict as the player's Plan (None: it commanded nothing)."""
        return GP.Plan.of(plan_msg, gesture=name, rehearsed=GP.rehearsed_speed(self.r.profile, klass, None),
                          source={"skill": f"{SESSION_SOURCE}/{name}", "file": str(self._files.get(name))}) \
            if plan_msg else None

    def _stream(self, name: str, plan, use: Dict[str, Any], beside: bool,
                hold: Optional[Callable[[], bool]] = None, cut: Optional[Callable[[], bool]] = None,
                layered: bool = False) -> Dict[str, Any]:
        """GP.play `plan` on the robot, the skills' activity saying "gesture:<name>" meanwhile (unless `beside`).
        `hold`: what keeps a phased gesture in its hold (hold_for); `cut`: what hands it over at a join
        (preempt_for); `layered`: head clips offered meanwhile (`layer`) play over its hold when the plan carries
        them (module doc, 8)."""
        from roplay.runtime.g2.head_layer import LayerQueue

        carried = getattr(plan, "layers", None)  # (a plan made before M3, or a stand-in: none)
        lq = LayerQueue(carried, on_left=self._requeue) if layered and carried else None
        self.layering = lq
        rec: Dict[str, Any] = {}
        prev = getattr(self.sk, "activity", "")
        if not beside:
            try:
                self.sk.activity = f"gesture:{name}"
            except AttributeError:
                pass
        try:
            rec = GP.play(self.r, plan, self.cfg, use=use, log=lambda s: _log.info("[voice] arm     %s", s),
                          start_names=plan.names if beside else None, **({"hold": hold} if hold is not None else {}),
                          **({"cut": cut} if cut is not None else {}), **({"layer": lq} if lq is not None else {}))
            return rec
        finally:
            if lq is not None:
                self.layering = None
                # (not played: queued after this gesture, as before M3 -- unless a person stopped it: dropped, as the
                # runner drops its queue on a stop)
                kind = (rec.get("abort") or {}).get("kind")
                lq.close(hand_back=kind not in ("stop", "deadman", "interrupted", "contact"))
            if not beside:
                try:
                    self.sk.activity = prev or ""
                except AttributeError:
                    pass

    # --- phased gestures: rehearsed pieces, chained (character controller M1; roplay.runtime.g2.chain) --------------
    def phased(self, name: str, share: float = 1.0) -> Optional["Phased"]:
        """The pieces `name` plays as (module doc, 6), or None: a phase-less clip (one stroke with its ways, as before
        M1), `rest`, or no rest pose saved to anchor the pieces at (the clip then plays as before M1). share < 1: its
        torso and head at that share of their excursion (module doc, 9)."""
        from roplay.factory.gesture.clip_phases import NONE, phases_of
        from roplay.factory.gesture.skill import GestureParams

        self._load()
        if name == REST or name not in self._manifests:
            return None
        m = self._manifests[name]
        try:
            rest = self.rest_pose()
        except Exception:  # noqa: BLE001 -- an unreadable pose file: no anchor, the clip plays as before
            _log.exception("[voice] gesture the start pose could not be read")
            rest = None
        f = self._files.get(name)
        st = f.stat() if f is not None and f.exists() else None
        share = round(float(share), 3)
        key = (name, m.name, None if st is None else (st.st_mtime_ns, st.st_size), json.dumps(rest, sort_keys=True),
               share)
        if key in self._phased:
            return self._phased[key]
        p = GestureParams.model_validate(m.params)
        cut = phases_of(m.name, p, self.char)
        if cut.source != NONE and (n := (self.char.get("cycles") or {}).get(name)) is not None:
            from roplay.factory.gesture.clip_phases import with_cycles
            from roplay.factory.gesture.timing import decode

            cut = with_cycles(cut, decode(p.knots), float(p.tape_hz), int(n))  # character.yaml `cycles`
        ph = None if cut.source == NONE or not rest else make_phased(name, m, cut, rest, self.r.profile,
                                                                      (self.char.get("holds") or {}).get(name), share)
        if ph is not None:
            for pm in ph.manifests():
                self._piece_manifests[pm.name] = pm
            _log.info("[voice] gesture %s plays as pieces (%s cut: ready %d, relax %d of %d knots%s)", name, cut.source,
                      cut.ready, cut.relax, cut.last, "" if share >= 1.0 else f"; torso and head at {share:.0%}")
        self._phased[key] = ph
        return ph

    def hold_for(self, name: str) -> Optional[Callable[[], bool]]:
        """What keeps `name` in its hold: character.yaml `holds` read against the session's voice events (`events`,
        roplay.social.voice_events), never shorter than its `min_hold_s` on the robot's clock unless a `release_on`
        event comes (fix 12-12 19:11: a short reply let 'thinking' drop ~1 s into its hold, which read as a glitch). A
        stop still ends it at once (the player's gate and reflex, every tick). None: it does not hold. No events
        source: the hold ends after min_hold_s (at once without one)."""
        h = (self.char.get("holds") or {}).get(name)
        if not h:
            return None
        ev, hold_while, release_on = self.events, h.get("hold_while") or (), h.get("release_on") or ()
        least = float(h.get("min_hold_s") or 0.0)
        began: List[float] = []  # (the robot clock at the hold's first tick: one hold per callable, per play)

        def keep() -> bool:
            if not began:
                began.append(self.r.now())
            if least > 0.0 and self.r.now() - began[0] < least:  # (min_hold_s: the pose reads, unless an act waits)
                released = getattr(ev, "released", None)
                return not (callable(released) and released(release_on))
            return ev is not None and ev.keep_holding(hold_while, release_on)
        return keep

    def preempt_for(self) -> Optional[Callable[[], bool]]:
        """What hands a phased gesture over at its next join (module doc, 7): character.yaml `preempt_on` read against
        the voice's events (next_act: another gesture waits). None: no events source or nothing listed."""
        on = tuple(self.char.get("preempt_on") or ())
        released = getattr(self.events, "released", None)
        if not on or not callable(released):
            return None
        return lambda: bool(released(on))

    # --- leaving a stop (M2; module doc, 7) ------------------------------------------------------------------------
    def _note_stop(self, plan, rec: Dict[str, Any], rehearsed_at: Optional[float], meas) -> None:
        """After a play: where a person's stop left the robot on `plan` (the brake's end, or the last row sent when it
        held at once), kept as `stopped` until the next act leaves it. Any other end: nothing kept."""
        ab = rec.get("abort") or {}
        if plan is None or not rec.get("moved") or ab.get("kind") != "interrupted":
            return
        b = rec.get("brake") or {}
        s = float(b["s_end"]) if b.get("made") else float(ab.get("at_tick") or 0)
        self.stopped = Stopped(plan, s, float(rehearsed_at or 0.0), self._scene_key(meas))
        _log.info("[voice] gesture %s stopped at %.2f s of its plan: held there until the next act", plan.gesture,
                  s * plan.dt)

    def rewind_plan(self, st: "Stopped"):
        """The plan that leaves the stop `st` (brake.exit_rows from rest: back to the last join, or on along a
        stopped rewind), or None: no vendor acceleration to time it under, or nothing to rewind (at a join)."""
        from roplay.runtime.g2 import brake as BR

        p, P = st.plan, self.r.profile
        acc = BR.accel_caps(P, p.names)
        if acc is None:
            return None
        acc = BR.bound(acc, p.q, p.dt)
        start = np.array([p.start.get(n, float(p.q[0][i])) for i, n in enumerate(p.names)], float)
        path = BR.exit_rows(p.q, st.s, p.joins, start, p.rewind)
        rows = BR.from_rest(path, p.dt, acc, BR.max_brake_ticks(P, p.names, p.dt))
        if rows is None or not len(rows) or float(np.abs(path - path[0]).max()) <= 0.0:
            return None
        base = p.gesture[:-len(REWIND_SUFFIX)] if p.rewind else p.gesture
        return GP.Plan(list(p.names), p.dt, rows, [[0, "rewind"]], {**p.start, **BR.row_dict(p.names, path[0])},
                       gesture=f"{base}{REWIND_SUFFIX}", rehearsed=p.rehearsed,
                       source={**p.source, "rewind_from_s": round(st.s, 4)}, rewind=True)

    def _rewind_refused(self, st: "Stopped", meas) -> Optional[str]:
        """Why the stop's rewind may not be used (its rows' rehearsal too old, or the space looks different now)."""
        age = time.time() - st.rehearsed_at
        if age > float(self.cfg["rehearsal_max_age_s"]):
            return f"its rehearsal is {age / 60:.0f} min old"
        if self._scene_key(meas) != st.scene:
            return "the space around the robot looks different since"
        return None

    def _leave_stop(self, name: str, meas, use: Dict[str, Any], beside: bool, answer) -> Optional[Receipt]:
        """Before `name` plays from a stop: rewind to the last join pose (module doc, 7). None: go on with `name` (the
        rewind played, or it could not be used: `name` is then rehearsed from where the robot is). A Receipt: `name`
        does not play (stopped again on the way back, or the rewind was cut short)."""
        st, self.stopped = self.stopped, None
        if why := self._rewind_refused(st, meas):
            _log.info("[voice] gesture %s: no rewind out of the stop (%s): rehearsed from where it is", name, why)
            return None
        plan = self.rewind_plan(st)
        if plan is None:
            _log.info("[voice] gesture %s: nothing to rewind out of the stop (at a join, or no acceleration to time "
                      "it): rehearsed from where it is", name)
            return None
        rec = self._stream(plan.gesture, plan, use, beside)
        GP.write_record({**rec, "skill": f"{SESSION_SOURCE}/{plan.gesture}"}, self.cfg)
        self.log.append({"t": round(self.r.now(), 3), "asked": name, "status": "rewind", "say": str(rec.get("why"))})
        if rec.get("moved"):
            self._moved_end = self.r.now()
        if rec.get("ok"):
            return None
        if not rec.get("moved"):  # refused before moving (the checks, the start): the old way, from where it is
            _log.info("[voice] gesture %s: the rewind was refused (%s): rehearsed from where it is", name, rec.get("why"))
            return None
        self.stopped = None
        self._note_stop(plan, rec, st.rehearsed_at, meas)
        kind = (rec.get("abort") or {}).get("kind")
        return answer("stopped" if kind in ("stop", "deadman", "interrupted") else "failed",
                      f"{name} didn't start: the way back from the stop was cut short: {rec.get('why')}",
                      stage=f"rewind:{kind}", abort=rec.get("abort"))

    def warm(self, name: str, meas, joints: Dict[str, float], klass: str) -> Dict[str, Any]:
        """The pre-rehearsal of a phased gesture (gesture_seam.PreRehearse): every piece from `joints` (the way in from
        there, the others from their join poses), into the piece cache. The summary of `_chained`."""
        ph = self.phased(name)
        if ph is None:
            return self._cached(name, meas, joints, klass)[0]
        res, _plan, bad = self._chained(name, ph, meas, joints, klass, check_layers=True)
        return {**res, "verdict": res.get("verdict") if not bad else "refused", "why": bad[0] if bad else None}

    def _chained(self, name: str, ph: "Phased", meas, joints: Dict[str, float], klass: str, reuse: bool = True,
                 check_layers: bool = False):
        """`_chain_once` of `ph`; when a piece found no room (a fit refusal, a touch, too close: `_no_room`) and the clip
        moves the torso or head, the body-share fit (module doc, 9): the largest share of the torso's and head's
        excursion, the arms' kept, whose pieces all pass and join -- found as the gesture skill finds its share
        (skill.GestureSkill.fit: full size, then MIN_SCALE, then halving to SCALE_STEP), the share found last for this
        gesture, scene and class tried first. None fits: the full-size refusal, saying so."""
        from roplay.factory.gesture.skill import MIN_SCALE, SCALE_STEP

        got = self._chain_once(name, ph, meas, joints, klass, reuse, check_layers)
        if not got[2] or ph.share < 1.0 or ph.body_rad <= 0.0 or not _no_room(got[0]):
            return got
        key = (name, self._scene_key(meas), klass)

        def at(s: float):
            ps = self.phased(name, s)
            return None if ps is None else self._chain_once(name, ps, meas, joints, klass, reuse, check_layers)

        def ok(r) -> bool:
            return r is not None and not r[2]

        best, tried = None, []
        if (last := self._body_share.get(key)) is not None:
            r = at(last)
            tried.append(last)
            if ok(r):
                best = (last, r)
        if best is None:
            lo, hi = float(MIN_SCALE), 1.0
            r = at(lo)
            tried.append(round(lo, 3))
            if ok(r):
                best = (lo, r)
                while hi - lo > SCALE_STEP:
                    mid = 0.5 * (lo + hi)
                    r = at(mid)
                    tried.append(round(mid, 3))
                    if ok(r):
                        lo, best = mid, (mid, r)
                    else:
                        hi = mid
        if best is None:
            res, plan, bad = got
            res["body_share"] = {"tried": tried, "found": None}
            return res, plan, [f"{bad[0]} (and with its torso and head at {MIN_SCALE:.0%})"]
        s, (res, plan, bad) = best
        self._body_share[key] = round(s, 3)
        res.update(scale=round(s, 3), body_share={"tried": tried, "found": round(s, 3)})
        _log.info("[voice] gesture %s: no room at full size here; its torso and head at %.0f%% (arms as they are)",
                  name, 100 * s)
        return res, plan, bad

    def _chain_once(self, name: str, ph: "Phased", meas, joints: Dict[str, float], klass: str, reuse: bool = True,
                    check_layers: bool = False):
        """(summary, the chained Plan or None, what is wrong: [] when it may be played). Each piece rehearsed (or
        found rehearsed, the piece cache) from where the pieces before it leave the robot -- the way in from `joints`
        (afresh unless `reuse`) -- and checked by check_rehearsal like a whole gesture; then chain.chain, which refuses
        pieces that do not join. A held gesture then carries its head layers that passed their pre-check (module doc,
        8): rehearsed now only with `check_layers` (the pre-rehearsal), else only those already checked."""
        from roplay.runtime.g2 import chain as CH

        P = self.r.profile
        state = dict(joints)
        held: Optional[Dict[str, float]] = None  # every joint at the hold (the pose a head layer is checked over)
        parts: List[Tuple[str, Dict[str, Any]]] = []
        times: Dict[str, float] = {}
        info: Dict[str, Any] = {}
        ats: List[float] = []
        summary: Dict[str, Any] = {"verdict": "pass", "ran": True, "scale": 1.0, "form": "pieces", "times": times,
                                   "pieces": info, "cut": ph.cut.to_json()}
        for label, m in ph.sequence():
            res, plan_msg = self._cached(m.name, meas, state, klass, reuse=reuse or label != CH.WAY_IN)
            plan = self._plan_of(m.name, plan_msg, klass)
            info[label] = {k: res.get(k) for k in ("verdict", "scale", "say")} | {
                "factor": (res.get("timing") or {}).get("factor"), "binds": (res.get("timing") or {}).get("binds")}
            if bad := GP.check_rehearsal(res, res.get("_at"), plan, self.cfg):
                summary.update(verdict=res.get("verdict"), say=res.get("say"), unsafe=res.get("unsafe"),
                               contacts=res.get("contacts"))
                return summary, None, [f"its {label.replace('_', ' ')}: {bad[0]}"]
            times[label] = round(plan.duration_s, 2)
            ats.append(float(res.get("_at") or 0.0))
            parts.append((label, plan_msg))
            state = CH.end_state(state, plan_msg)
            if label == HOLD_PIECE:
                held = dict(state)
        try:
            plan = CH.chain(parts, P, float(self.cfg["start_tol_rad"]), ph.hold_rows(parts[0][1]["dt"]), gesture=name,
                            rehearsed=GP.rehearsed_speed(P, klass, None),
                            source={"skill": f"{SESSION_SOURCE}/{name}", "file": str(self._files.get(name)),
                                    "pieces": [m.name for _, m in ph.sequence()]})
        except CH.ChainRefused as e:
            return summary, None, [str(e)]
        if plan.holds:
            times[HOLD_PIECE] = f"up to {ph.hold_s:g}"
        if held is not None and plan.holds and (self.char.get("layers") or {}).get(name):
            from roplay.runtime.g2.head_layer import with_layers

            passed = self.precheck_layers(name, ph, meas, held, klass, rehearse=check_layers)
            plan, left = with_layers(plan, [(c, lp) for c, lp, _ in passed], float(self.cfg["start_tol_rad"]))
            for c, why in left:
                self.layer_checks[(name, c, klass)] = {"ok": False, "why": why}
            ats += [float(r.get("_at") or 0.0) for c, _, r in passed if c in plan.layers]
            summary["layers"] = {c: v for (g, c, k), v in self.layer_checks.items() if g == name and k == klass}
            if plan.layers:
                times["layers"] = {c: round((b - a) * plan.dt, 2) for c, (a, b) in plan.layers.items()}
        summary["_at"] = min(ats) if ats else None  # (the oldest piece's: what a rewind of this plan is as old as)
        return summary, plan, []

    # --- head layers (M3; module doc, 8; roplay.runtime.g2.head_layer) ----------------------------------------------
    def layer(self, clip: str) -> bool:
        """`clip` taken to play over the hold of the gesture under way (the gesture runner asks before queueing it):
        a cleared head-only gesture whose layer the playing plan carries, offered before its hold ended. False: queue
        it (it plays after, as before M3)."""
        lq = self.layering
        if lq is None or clip not in lq.carried:
            return False
        m = self._manifests.get(clip)
        if m is None or not self.is_cleared(m) or set(m.params.get("parts") or ()) - set(LAYER_PARTS):
            return False
        ok = lq.offer(clip)
        if ok:
            self.log.append({"t": round(self.r.now(), 3), "asked": clip, "status": "layered", "say": "over the hold"})
            _log.info("[voice] gesture %s: over the hold of the gesture under way (pre-checked pair)", clip)
        return ok

    def _requeue(self, clips: List[str]) -> None:
        """Head clips offered as layers and not played (the hold ended first): after the gesture, as before M3."""
        for c in clips:
            _log.info("[voice] gesture %s: the hold ended before it could play over it: queued after", c)
            if self.requeue is not None:
                try:
                    self.requeue(c)
                except Exception:  # noqa: BLE001 -- a lost nod is never the session's end
                    _log.exception("[voice] gesture %s could not be queued", c)

    def layer_manifests(self, name: str, ph: "Phased") -> List[Tuple[str, Any, Optional[str]]]:
        """[(head clip, its layer manifest over `name`'s hold, or None, why not)] for character.yaml `layers[name]`:
        the head clip's played knots (a phased clip's stroke piece, else its whole tape) as head_layer.layer_deltas
        over the hold piece's pose (skill.layer_manifest)."""
        from roplay.factory.gesture.skill import LAYER_SEP, GestureParams, layer_manifest
        from roplay.factory.gesture.timing import decode
        from roplay.factory.gesture.retarget import RANGE_EDGE
        from roplay.runtime.g2.head_layer import LayerRefused, fit_share, layer_deltas

        made = self._layer_made.get(name)
        if made is not None and made[0] is ph.hold:  # (made once per hold piece: nothing rebuilt on a play's path)
            return made[1]
        P = self.r.profile
        heads = list(P.groups.get("head", []))
        hold_pose = dict(zip(*_pose_of(ph.hold))) if ph.hold is not None else {}
        out: List[Tuple[str, Any, Optional[str]]] = []
        for clip in (self.char.get("layers") or {}).get(name) or []:
            if ph.hold is None or clip not in self._manifests:
                out.append((clip, None, "no hold to lay it over" if ph.hold is None else "no such gesture"))
                continue
            hp = self.phased(clip)
            src = hp.stroke if hp is not None else self._manifests[clip]
            p = GestureParams.model_validate(src.params)
            least = float(GestureParams.model_validate(self._manifests[clip].params).min_scale)  # (the clip's own:
            # a piece is made at full size only, skill.piece_manifest)
            if set(p.parts) - set(LAYER_PARTS):
                out.append((clip, None, f"it moves {', '.join(sorted(set(p.parts) - set(LAYER_PARTS)))}, not only "
                                        f"the head"))
                continue
            try:  # (a phase-less clip: its whole tape, which starts and ends on its neutral pose, GestureParams)
                D = layer_deltas(decode(p.knots), p.joints, heads, p.tape_hz)
                # (smaller when the full clip leaves a head joint's safe range over this hold, as the gesture skill
                # plays any clip smaller; never under the clip's own min_scale)
                cols = [i for i, j in enumerate(p.joints) if j in heads]
                base = np.array([float(hold_pose[p.joints[i]]) for i in cols])
                share = fit_share(D[:, cols], base, [(lo + RANGE_EDGE, hi - RANGE_EDGE) for lo, hi in
                                                     (P.safe_range(p.joints[i]) for i in cols)], least)
                m = layer_manifest(f"{clip}{LAYER_SEP}{name}", src, D * share, ph.hold)
            except (LayerRefused, ValueError, KeyError) as e:
                out.append((clip, None, str(e)))
                continue
            self._piece_manifests[m.name] = m
            self._layer_share[(name, clip)] = round(share, 3)
            out.append((clip, m, None))
        self._layer_made[name] = (ph.hold, out)
        return out

    def precheck_layers(self, name: str, ph: "Phased", meas, held: Dict[str, float], klass: str,
                        rehearse: bool = True) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
        """Each (head clip x `name`'s hold pose) pair checked in the twin, once (module doc, 8): the layer rehearsed
        from `held` (every joint at the hold) at `klass` and judged by check_rehearsal; passes kept in the piece
        cache, refusals here, both until rehearsal_max_age_s or the pose, scene or class changes. Not `rehearse`
        (a play's path): only pairs already checked. -> [(head clip, its rehearsed plan dict, its result)] that
        pass; every verdict in `layer_checks`."""
        out = []
        for clip, m, why in self.layer_manifests(name, ph):
            key3 = (name, clip, klass)
            if m is None:
                self.layer_checks[key3] = {"ok": False, "why": why}
                continue
            key = self._key(m.name, meas, held, klass)
            old = self._layer_refused.get(key)
            if old is not None and time.time() - old[1] <= float(self.cfg["rehearsal_max_age_s"]):
                continue  # (refused already: never layered, not rehearsed again)
            hit = self._cache_hit(m.name, meas, held, klass)
            if hit is None and not rehearse:
                continue  # (not checked yet: plays after the hold)
            try:
                res, plan_msg = hit if hit is not None else self._cached(m.name, meas, held, klass)
            except Exception as e:  # noqa: BLE001 -- no rehearsal: no layer
                res, plan_msg = {"verdict": "error", "say": f"{type(e).__name__}: {e}", "_at": time.time()}, None
            bad = GP.check_rehearsal(res, res.get("_at"), self._plan_of(m.name, plan_msg, klass), self.cfg)
            self.layer_checks[key3] = {"ok": not bad, "why": bad[0] if bad else None, "at": res.get("_at"),
                                       "share": self._layer_share.get((name, clip)), "contacts": res.get("contacts"),
                                       "clearance_violations": res.get("clearance_violations"),
                                       "min_gap_mm": (res.get("clearance") or {}).get("min_gap_mm"),
                                       "s": round(len(plan_msg["q"]) * float(plan_msg["dt"]), 2)
                                       if plan_msg and plan_msg.get("q") else None}
            if bad:
                self._layer_refused[key] = (res, float(res.get("_at") or time.time()))
                _log.info("[voice] gesture %s over %s's hold refused in the twin: %s", clip, name, bad[0])
                continue
            out.append((clip, plan_msg, res))
        return out

    # --- the idle layer (M4; roplay.runtime.g2.idle, roplay.social.idle_layer) --------------------------------------
    def idle_plan(self, home: Dict[str, float], meas, klass: str, rehearse: bool = True):
        """The idle's breath around `home` (every arm, torso and head joint where the robot rests), cleared in the twin
        (idle module doc): the box tour and the breath each rehearsed from `home` at `klass` (or found rehearsed: the
        piece cache) and judged by check_rehearsal; the tour must reach every corner and the breath stay inside the
        box. -> idle.IdlePlan; raises idle.IdleRefused with why. Not `rehearse`: only what is cached (None if not)."""
        from roplay.factory.gesture.timing import TAPE_HZ
        from roplay.runtime.g2 import idle as ID

        spec = ID.IdleSpec.from_config(self.char)
        names = ID.names_for(home, self.r.profile)
        tol = float(self.cfg["start_tol_rad"])
        made = {}
        for name, knots, what in ((ID.BOX, ID.box_knots(home, names, spec, TAPE_HZ), "the idle's cleared box"),
                                  (ID.BREATH, ID.breath_knots(home, names, spec, TAPE_HZ), "the idle's breath")):
            m = ID.manifest(name, home, names, knots, TAPE_HZ, what)
            self._piece_manifests[name] = m  # (keyed by its knots: a new home is a new piece, _key)
            hit = self._cache_hit(name, meas, home, klass)
            if hit is None and not rehearse:
                return None
            res, plan_msg = hit if hit is not None else self._cached(name, meas, home, klass)
            plan = self._plan_of(name, plan_msg, klass)
            if bad := GP.check_rehearsal(res, res.get("_at"), plan, self.cfg):
                raise ID.IdleRefused(f"{what}: {bad[0]}")
            made[name] = (res, plan)
        (bres, bplan), (res, fast) = made[ID.BOX], made[ID.BREATH]
        if not ID.corners_reached(bplan.names, bplan.q, home, spec, tol):
            raise ID.IdleRefused("the idle's cleared box: the twin's tour did not reach every corner")
        if bad := ID.out_of_box(fast.names, fast.q, home, spec, tol):
            raise ID.IdleRefused(f"the idle's breath leaves its cleared box: {bad[0]}")
        stretch = spec.period_s / max(fast.duration_s, fast.dt)
        played = ID.slowed(fast, max(1.0, stretch))
        return ID.IdlePlan(played, fast, max(1.0, stretch), min(float(bres.get("_at") or 0), float(res.get("_at") or 0)),
                           dict(home), ID.box(home, spec),
                           {"box_s": round(bplan.duration_s, 2), "breath_rehearsed_s": round(fast.duration_s, 2),
                            "breath_played_s": round(played.duration_s, 2),
                            "min_gap_mm": [(r.get("clearance") or {}).get("min_gap_mm") for r in (bres, res)]})

    # --- settling after the last gesture (SETTLE_TIMEOUT_WINDOWS) -------------------------------------------------
    def settle_timeout_s(self) -> float:
        return SETTLE_TIMEOUT_WINDOWS * float(self.cfg["head_track_window_s"])

    def settle_speed_rad_s(self) -> float:
        return float(self.cfg["start_tol_rad"]) / float(self.cfg["head_track_window_s"])

    def _settle_after_last(self) -> Optional[Dict[str, Any]]:
        """When a gesture moved the robot less than the settle timeout ago (one queued behind another): wait until
        the arm, torso and head joints (those check_start compares) settle, or the timeout. None: nothing waited."""
        if self._moved_end is None or self.r.now() - self._moved_end >= self.settle_timeout_s():
            return None
        P = self.r.profile
        names = [j for a in P.arms.values() for j in a.joints] + list(P.groups.get("body", [])) \
            + list(P.groups.get("head", []))
        got = settle(self.r, names, self.settle_speed_rad_s(), float(P.lookahead.lead_s), self.settle_timeout_s())
        _log.info("[voice] gesture settle after the last gesture: %s", got)
        return got

    # --- the rehearsal --------------------------------------------------------------------------------------------
    def _at_rest(self, joints: Dict[str, float]) -> Optional[str]:
        """`rest` with every joint of the start pose within start_tol_rad already: what to say (nothing moves)."""
        pose = self.rest_pose() or {}
        tol = float(self.cfg["start_tol_rad"])
        if pose and all(abs(float(joints.get(j, v)) - float(v)) <= tol for j, v in pose.items()):
            return "Already at the start pose."
        return None

    def _key(self, name: str, meas, joints: Dict[str, float], klass: str) -> Tuple:
        f = self._files.get(name)
        st = f.stat() if f is not None and f.exists() else None
        # (`rest` has no file: its start pose is its manifest)
        made = json.dumps(self.rest_pose(), sort_keys=True) if name == REST and f is None else None
        if name in self._piece_manifests:  # (a piece: what it is made of -- the clip's phase, the rest pose)
            made = json.dumps(self._piece_manifests[name].params.get("knots"), sort_keys=True)
        return (name, klass, None if st is None else (st.st_mtime_ns, st.st_size), made, self._scene_key(meas))

    @staticmethod
    def _scene_key(meas) -> str:
        return json.dumps(meas.model_dump(mode="json"), sort_keys=True, default=str)

    def _cached(self, name: str, meas, joints: Dict[str, float], klass: str, reuse: bool = True):
        """A passing rehearsal of `name` from `joints` (the cache's within start_tol_rad, unless not `reuse`: the
        retry after a start miss rehearses from the live pose afresh)."""
        hit = self._cache_hit(name, meas, joints, klass) if reuse else None
        if hit is not None:
            return hit
        key = self._key(name, meas, joints, klass)
        cache, size = self._cache_for(name)
        res, plan = self._rehearse(self.manifest_of(name), meas, joints, klass)
        res["_at"] = time.time()
        if res.get("verdict") == "pass":
            cache[key] = (res, plan)
            while len(cache) > size:
                cache.popitem(last=False)
        return res, plan

    def _cache_for(self, name: str):
        """(the cache `name`'s rehearsals go in, its size): the piece cache for a piece or a layer, else the session's."""
        if name in self._piece_manifests:
            return self.pieces, int(self.char["piece_cache"])
        return self.cache, int(self.cfg["session_cache"])

    def _cache_hit(self, name: str, meas, joints: Dict[str, float], klass: str):
        """A cached passing rehearsal of `name` from within start_tol_rad of `joints`, fresh enough; else None."""
        key = self._key(name, meas, joints, klass)
        cache, _ = self._cache_for(name)
        hit = cache.get(key)
        if hit is None:
            return None
        res, plan = hit
        tol = float(self.cfg["start_tol_rad"])
        start = (plan or {}).get("start") or {}
        near = all(abs(float(start.get(j, v)) - v) <= tol for j, v in joints.items() if j in start)
        fresh = time.time() - float(res.get("_at") or 0) <= float(self.cfg["rehearsal_max_age_s"])
        if not (near and fresh):
            return None
        cache.move_to_end(key)
        return hit

    @staticmethod
    def rehearse_in_twin(manifest, meas, joints: Dict[str, float], klass: str) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
        """(the rehearsal's result, its plan): the gesture in a fresh twin of `meas` from `joints` at speed class
        `klass`, as the console's bench runs it (roplay.factory.bench.run.run_gesture)."""
        from roplay.factory.bench.run import run_gesture
        from roplay.factory.bench.spec import LIVE, RunSpec

        got: Dict[str, Any] = {}
        spec = RunSpec(skill=f"{SESSION_SOURCE}/{manifest.name}", scene=SESSION_SOURCE, start=LIVE,
                       joints={k: round(v, 6) for k, v in joints.items()}, speed_class=klass)
        res = run_gesture(spec, manifest, {}, lambda m: got.__setitem__("plan", m) if m.get("t") == "plan" else None,
                          False, scene_meas=meas)
        plan = got.get("plan")
        if plan is not None:
            plan = {k: v for k, v in plan.items() if k != "t"}
        return res, plan


# --- character controller M1 -------------------------------------------------------------------------------------------
HOLD_PIECE = "hold"
SHARE_SEP = "_at"  # a phased clip at a body share: <clip>_at<percent> (its pieces <clip>_at<percent>__<phase>)
NO_ROOM = "no room for"  # skill.GestureSkill._run's fit refusal ("no room for <name> here even at ...")


def _no_room(res: Dict[str, Any]) -> bool:
    """Did a rehearsal fail for want of space (the fit found no clear run, or the twin touched or came too close)? Only
    then is a smaller body share tried (module doc, 9); any other refusal stands as it is."""
    return NO_ROOM in str(res.get("say") or "") or bool(res.get("contacts")) or bool(res.get("clearance_violations"))
# What a head layer may move (M3): the head only (the arms and torso hold). = the body lane's layer parts
# (configs/social/body_language.yaml layer_parts: the head is the one part a gesture may go beside another on).
LAYER_PARTS = ("head",)
REWIND_SUFFIX = ":rewind"  # a rewind's plan is named after the gesture it leaves (M2)


@dataclass
class Stopped:
    """Where a person's stop left the robot (M2): on `plan` at path parameter `s` (rows, a brake's end may fall
    between two); the oldest rehearsal its rows come from (time.time()) and the scene it was rehearsed in."""
    plan: Any  # gesture_player.Plan
    s: float
    rehearsed_at: float
    scene: str


def load_character_config() -> Dict[str, Any]:
    from roplay.factory.gesture.clip_phases import load_config

    return load_config()


def _pose_of(m) -> Tuple[List[str], List[float]]:
    """(joints, values) of a pose manifest's pose (its first knot: skill.pose_manifest holds one pose)."""
    from roplay.factory.gesture.skill import GestureParams
    from roplay.factory.gesture.timing import decode

    p = GestureParams.model_validate(m.params)
    return list(p.joints), [float(x) for x in decode(p.knots)[0]]


def library_files(char: Dict[str, Any]) -> Tuple[Dict[str, Path], Path]:
    """({session gesture name: the vendor clip's manifest file}, the vendor registry) from character.yaml `library`
    ($ROPLAY_VENDOR_REGISTRY wins over `vendor_registry`)."""
    import os

    d = Path(os.path.expanduser(os.environ.get("ROPLAY_VENDOR_REGISTRY") or str(char.get("vendor_registry") or "")))
    lib = char.get("library") or {}
    return ({str(k): d / f"{v}.yaml" for k, v in lib.items()} if str(d) not in ("", ".") else {}), d


@dataclass
class Phased:
    """A phased gesture's pieces (module doc, 6; roplay.runtime.g2.chain), made from its clip, its cut and the rest pose."""
    gesture: str
    cut: Any  # clip_phases.PhaseCut
    way_in: Any  # the manifests (SkillManifest)
    stroke: Any
    hold: Any  # None: it does not hold
    way_out: Any
    hold_s: float = 0.0
    share: float = 1.0  # the share of the clip's torso and head excursion the pieces play (module doc, 9)
    body_rad: float = 0.0  # the clip's largest torso / head joint excursion (rad): 0 -> a smaller share changes nothing

    def sequence(self) -> List[Tuple[str, Any]]:
        from roplay.runtime.g2 import chain as CH

        out = [(CH.WAY_IN, self.way_in), (CH.STROKE, self.stroke)]
        if self.hold is not None:
            out.append((HOLD_PIECE, self.hold))
        return out + [(CH.WAY_OUT, self.way_out)]

    def manifests(self) -> List[Any]:
        return [m for _, m in self.sequence()]

    def hold_rows(self, dt: float) -> int:
        return int(round(self.hold_s / float(dt))) if self.hold is not None else 0


def make_phased(name: str, m, cut, rest: Dict[str, float], profile, hold: Optional[Dict[str, Any]] = None,
                share: float = 1.0) -> Phased:
    """The pieces of manifest `m` cut at `cut` (module doc, 6): its torso, head and idle arm anchored at the rest pose
    (clip_phases.anchored, relative_joints), the stroke rest to rest (clip_phases.piece_knots), the ways in and out and the hold as
    poses (skill.pose_manifest; their poses read back from the stroke manifest's own knots, so every join is the
    exact pose the pieces hold). hold: character.yaml `holds` for this gesture, or None. share < 1: the torso's and
    the head's excursion from the rest pose times `share`, the arms' as they are (clip_phases.body_share; module doc,
    9); the pieces are then named <clip>_at<percent>__<phase>, apart from the full-size ones in every cache."""
    from roplay.factory.gesture import clip_phases as C
    from roplay.factory.gesture.skill import GestureParams, PIECE_SEP, piece_manifest, pose_manifest
    from roplay.factory.gesture.timing import decode

    p = GestureParams.model_validate(m.params)
    K0 = decode(p.knots)
    share = float(share)
    # (the share of the clip's own torso / head motion, about its first knot; then anchored at the rest pose as the
    # full clip is, so the smaller excursion is one from the rest pose, kept in range the same way)
    Ks = C.body_share(K0, p.joints, profile, share) if share < 1.0 else K0
    K = C.anchored(Ks, p.joints, rest, C.relative_joints(K0, p.joints, profile), profile)
    if share < 1.0:
        m = m.model_copy(update={"name": f"{m.name}{SHARE_SEP}{int(round(share * 100))}"})
    stroke = piece_manifest(m, C.STROKE, C.piece_knots(K, p.tape_hz, cut, C.STROKE))
    S = decode(stroke.params["knots"])
    first, last = dict(zip(p.joints, S[0])), dict(zip(p.joints, S[-1]))

    def pose(label: str, q: Dict[str, float]):
        return pose_manifest(f"{m.name}{PIECE_SEP}{label}", q, summary=f"{label} of {m.name}", parts=list(p.parts),
                             kind=label, speed=p.speed)
    held = pose(C.HOLD, last) if hold else None
    return Phased(name, cut, pose("way_in", first), stroke, held,
                  pose("way_out", {j: float(rest[j]) for j in p.joints if j in rest}),
                  float((hold or {}).get("max_hold_s") or 0.0), share,
                  float(np.ptp(K0[:, C.body_cols(p.joints, profile)], axis=0).max(initial=0.0)))


def settle(robot, names: List[str], speed_rad_s: float, sample_s: float, timeout_s: float) -> Dict[str, Any]:
    """Wait until every joint in `names` moves slower than `speed_rad_s` (measured over `sample_s` on the robot's
    own clock) or `timeout_s` has passed. {"settled": bool, "waited_s", "joint": the fastest, "speed_rad_s"}."""
    t0 = robot.now()
    q = robot.joint_positions(names)
    while True:
        robot.wait(sample_s)
        q2 = robot.joint_positions(names)
        j, v = max(((n, abs(float(b) - float(a)) / sample_s) for n, a, b in zip(names, q, q2)), key=lambda x: x[1],
                   default=("", 0.0))
        waited = robot.now() - t0
        if v < speed_rad_s or waited >= timeout_s:
            return {"settled": v < speed_rad_s, "waited_s": round(waited, 3), "joint": j, "speed_rad_s": round(v, 4)}
        q = q2


class RealGestureActs:
    """The session's skills with `act(clip)` played on the robot when `clip` is a registered gesture (any other clip:
    the skills' own act). Everything else is the wrapped skills' (read and set through), as sight.GestureActs."""

    def __init__(self, skills, gestures: "RealGestures"):
        object.__setattr__(self, "_sk", skills)
        object.__setattr__(self, "gestures", gestures)

    def act(self, clip: str):
        if clip in self.gestures.gestures:
            return self.gestures.play(clip)
        return self._sk.act(clip)

    def layer(self, clip: str) -> bool:
        """The gesture runner's offer of a head clip over the hold under way (RealGestures.layer, M3)."""
        return self.gestures.layer(clip)

    def __getattr__(self, name: str):
        return getattr(self._sk, name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self._sk, name, value)


def main(argv=None) -> int:
    """One cleared gesture, played once on the robot as a talk session's act would (robot day, ON the Thor):

        ROPLAY_OPERATOR_ONLY=1 python -m roplay.runtime.g2.real_gestures <registry dir> <gesture> --open

    Rehearsed from the robot's live joints in the twin's "open" world (nothing within the arms' reach: `--open` says
    the operator has checked that the real space is open too), at the class the play runs under
    (gesture_player.use_for_play: the vendor's limits when its interlock passes, else the session's caps, said), then
    played by gesture_player.play with every check. Needs the console's dead-man and an open gate (START), no other
    mover (END SESSION first), and the gesture cleared for the robot (real_ok). Prints one RESULT line."""
    import argparse
    import os
    import sys

    ap = argparse.ArgumentParser(description=main.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("registry")
    ap.add_argument("gesture")
    ap.add_argument("--open", action="store_true", help="the operator checked: nothing within the arms' reach")
    a = ap.parse_args(argv)
    if not a.open:
        print("refused: rehearsing in the open world needs --open (the real space checked open by the operator)")
        return 2
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    from g2common import gdk  # noqa: E402  (the vendor GDK: only on the Thor)
    from real_g2 import RealG2  # noqa: E402

    from roplay.factory.gesture import worlds as W
    from roplay.sim.tabletop import to_scene

    cfg = GP.load_config()
    meas = W.table_meas("open", 0)
    with gdk() as g:
        robot = RealG2(g.Robot(), to_scene(meas), torso=bool(cfg.get("torso")), log=print)
        try:
            rg = RealGestures(robot, None, Path(a.registry).expanduser(), scene=meas, cfg=cfg)
            if a.gesture not in rg.gestures:
                print(f"RESULT {json.dumps({'ok': False, 'why': f'no gesture {a.gesture} in {a.registry}'})}")
                return 1
            if a.gesture not in rg.cleared():
                print(f"RESULT {json.dumps({'ok': False, 'why': f'{a.gesture} is not cleared for this robot (real_ok)'})}")
                return 1

            def answer(status: str, say: str, **data: Any) -> Dict[str, Any]:
                return {"status": status, "say": say, **data}

            rc = rg._play_one(a.gesture, answer)
        finally:
            robot.release()
    print("RESULT " + json.dumps(rc, default=str))
    return 0 if rc.get("status") == "done" else 1


def attach_real_gestures(session_or_skills, robot, *, scene=None, head_owner=None, registry_dir=None,
                         cfg: Optional[Dict[str, Any]] = None, **kw: Any) -> RealGestures:
    """Attach the real robot's gesture player to a talk session (module doc). Returns the RealGestures (its `acts` is
    the wrapped skills; its `log` every request)."""
    from roplay.orchestrator.sight import gesture_registry_dir

    brain = getattr(session_or_skills, "brain", None)
    tb = getattr(brain, "tb", None)
    skills = tb.skills if tb is not None else session_or_skills
    rg = RealGestures(robot, skills, Path(registry_dir) if registry_dir else gesture_registry_dir(), scene=scene,
                      head_owner=head_owner, cfg=cfg, **kw)
    if tb is not None:
        tb.skills = rg.acts
        names = list(rg.gestures)
        tb.clips = list(dict.fromkeys(list(getattr(tb, "clips", []) or []) + names))
        cleared = rg.cleared()
        brain.system += (f"\nGestures you can play with `act` on this robot: {', '.join(cleared) or 'none cleared yet'}"
                         + (f" (not cleared for the robot yet: {', '.join(n for n in names if n not in cleared)})"
                            if len(cleared) < len(names) else "") + ".")
    return rg


if __name__ == "__main__":
    raise SystemExit(main())
