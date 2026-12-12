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
   speed the robot runs at (gesture_player.class_for_mode: near -> near; the operator-only session -> the vendor
   envelope, under the operator link limit; the ways in and out at the same class since 12-12), its
   commanded ticks recorded (roplay.factory.bench.run.run_gesture). A passing rehearsal from the same joints (within
   start_tol_rad), scene, speed and manifest is reused (session_cache).
4. Played: gesture_player.play on the session's RealG2 -- every check of a console play (the plan against the limits
   and the speed in use, the start, the gate / PAUSE / STOP / dead-man, the tube); the skills' activity says
   "gesture:<name>" meanwhile. The record goes to $ROPLAY_DATA/gesture_play/ and the receipt says what happened.
5. `rest` (robot_play.yaml `rest`, a start pose saved): the same rehearse -> check -> play with a manifest made for
   the console's start pose (roplay.runtime.g2.start_pose; roplay.factory.gesture.skill.rest_manifest / RestSkill):
   a way from wherever the robot is -- a gesture held mid-way by a stop too -- to that pose at the gesture speed class,
   and no way out. No Library clearance: it is no clip (RESET drives there unrehearsed). Already there: nothing moves.

Numbers: configs/gestures/robot_play.yaml.
"""

from __future__ import annotations

import json
import logging
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from roplay.factory.gesture.skill import REST, REST_PARTS
from roplay.runtime.g2 import gesture_player as GP
from roplay.storage.schemas import Receipt

_log = logging.getLogger("roplay.voice")
ACT = "act"
SESSION_SOURCE = "session"  # the RunSpec's skill / scene label for a session's rehearsal (its scene is handed in)


class RealGestures:
    """The session's gesture player (module doc). `play(clip)` -> a Receipt for the brain."""

    def __init__(self, robot, skills, registry_dir: Path, *, scene=None, head_owner=None,
                 cfg: Optional[Dict[str, Any]] = None, policy=None,
                 rehearse: Optional[Callable[..., Tuple[Dict[str, Any], Optional[Dict[str, Any]]]]] = None,
                 rest_pose: Optional[Callable[[], Optional[Dict[str, float]]]] = None):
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
        self.log: List[Dict[str, Any]] = []
        self.acts = RealGestureActs(skills, self)
        self._load()

    # --- the registry (read again when a file changes: a clearance in the console counts at once) -------------------
    def _load(self) -> None:
        from roplay.factory.gesture.skill import GestureParams
        from roplay.skills.manifest import parse_manifest

        import yaml

        files = sorted(p for p in self.dir.glob("*.yaml") if not p.name.startswith("_")) if self.dir.is_dir() else []
        key = tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in files)
        if key == self._reg_key:
            return
        out, where = {}, {}
        for p in files:
            try:
                m = parse_manifest(yaml.safe_load(p.read_text()), str(p))
                if "gesture" in (m.params or {}):
                    GestureParams.model_validate(m.params)
                    out[m.name], where[m.name] = m, p
            except Exception as e:  # noqa: BLE001 -- one bad file hides nothing else
                _log.info("[voice] gesture %s does not load: %s", p.name, e)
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
        """The manifest `name` rehearses: the registry's, or for `rest` one made for the start pose now."""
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
        return [n for n, m in self._manifests.items() if (v := m.verified_on(eid)) is not None and v.real_ok]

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
        use = GP.speed_in_use(self.r)
        klass = GP.class_for_mode(use["mode"])
        every = list(P.joints)
        joints = {j: float(v) for j, v in zip(every, self.r.joint_positions(every))}
        if name == REST and (there := self._at_rest(joints)) is not None:
            return answer("done", there, why="already there")
        try:
            res, plan_msg = self._cached(name, meas, joints, klass)
        except Exception as e:  # noqa: BLE001 -- no rehearsal: nothing moves
            return answer("failed", f"I couldn't rehearse {name}: {type(e).__name__}: {e}"[:300], stage="rehearse")
        plan = GP.Plan.of(plan_msg, gesture=name, rehearsed=GP.rehearsed_speed(P, klass, None),
                          source={"skill": f"{SESSION_SOURCE}/{name}", "file": str(self._files.get(name))}) \
            if plan_msg else None
        if bad := GP.check_rehearsal(res, res.get("_at"), plan, self.cfg):
            return answer("refused", f"I won't {name} here: {bad[0]}.", why=bad[0], stage="rehearse",
                          rehearsal={k: res.get(k) for k in ("verdict", "say", "scale", "unsafe", "contacts")})
        prev = getattr(self.sk, "activity", "")
        if not beside:
            try:
                self.sk.activity = f"gesture:{name}"
            except AttributeError:
                pass
        try:
            rec = GP.play(self.r, plan, self.cfg, use=use, log=lambda s: _log.info("[voice] arm     %s", s),
                          start_names=plan.names if beside else None)
        finally:
            if not beside:
                try:
                    self.sk.activity = prev or ""
                except AttributeError:
                    pass
        path = GP.write_record({**rec, "skill": f"{SESSION_SOURCE}/{name}", "rehearsal": {
            k: res.get(k) for k in ("verdict", "scale", "form", "times", "clearance")}}, self.cfg)
        small = {"record": path, "speed": rec.get("speed"), "tracking": rec.get("tracking"), "abort": rec.get("abort"),
                 "start": rec.get("start")}
        if rec.get("ok"):
            scale = res.get("scale")
            smaller = "" if scale is None or float(scale) >= 1.0 else f" at {float(scale):.0%} of its size"
            return answer("done", f"Did {name}{smaller}.", **small)
        kind = (rec.get("abort") or {}).get("kind")
        if not rec.get("moved"):
            return answer("refused", f"I didn't {name}: {rec.get('why')}", **small)
        return answer("stopped" if kind in ("stop", "deadman", "interrupted") else "failed",
                      f"{name} was cut short: {rec.get('why')}", stage=kind, **small)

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
        return (name, klass, None if st is None else (st.st_mtime_ns, st.st_size), made,
                json.dumps(meas.model_dump(mode="json"), sort_keys=True, default=str))

    def _cached(self, name: str, meas, joints: Dict[str, float], klass: str):
        key = self._key(name, meas, joints, klass)
        tol = float(self.cfg["start_tol_rad"])
        hit = self.cache.get(key)
        if hit is not None:
            res, plan = hit
            start = (plan or {}).get("start") or {}
            near = all(abs(float(start.get(j, v)) - v) <= tol for j, v in joints.items() if j in start)
            fresh = time.time() - float(res.get("_at") or 0) <= float(self.cfg["rehearsal_max_age_s"])
            if near and fresh:
                self.cache.move_to_end(key)
                return hit
        res, plan = self._rehearse(self.manifest_of(name), meas, joints, klass)
        res["_at"] = time.time()
        if res.get("verdict") == "pass":
            self.cache[key] = (res, plan)
            while len(self.cache) > int(self.cfg["session_cache"]):
                self.cache.popitem(last=False)
        return res, plan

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

    def __getattr__(self, name: str):
        return getattr(self._sk, name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self._sk, name, value)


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
