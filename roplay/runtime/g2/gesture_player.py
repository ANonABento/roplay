"""Play a rehearsed gesture on the real robot: exactly the trajectory a passing twin rehearsal commanded (runs ON the Thor).

    # what the console's Play on robot runs ($ROPLAY_SKILL_CMD, roplay/runtime/g2/gesture_play.sh):
    python -m roplay.runtime.g2.gesture_player <manifest.yaml> <skill name> <rehearsal record.json>
    # last line: RESULT {"ok", "why", "fatal", "record", ...}

The rehearsal (roplay.factory.bench.run, the console's bench) ran the gesture skill in a fresh twin from a start pose
-- for a play, the robot's own joints ("robot" start) -- at a speed at or under what the robot runs at, and wrote down
every servo tick the skill commanded (its `plan`: the way in from the start, the gesture, the way out). The player:

1. **Re-checks the rehearsal** (`check_rehearsal`): it passed whole (done, no refusal, no contact, no clearance
   violation, no guard refusal, no safety stop), it is at most `rehearsal_max_age_s` old, its plan is there and whole.
2. **Re-checks the plan against what this robot enforces now** (`check_plan`): every tick inside the profile's safe
   ranges and coupled limits (roplay.robot.safety.position_violations); no tick asks a joint for more than the speed
   the robot runs at now (roplay.robot.speed_cap.current_cap: the NEAR cap, or the operator-only session's class
   speeds), nor a link point for more than its link limit (current_link_limit; measured over every commanded joint by
   the one measure the timing used, roplay.robot.speed_cap.LinkSpeed); the rehearsal itself made at or under
   that speed and link limit; a torso that moves only when torso streaming is on (config `torso`).
3. **Checks the start** (`check_start`): every arm, torso and head joint within `start_tol_rad` of the rehearsal's start
   (else: refused, "rehearse again from where it is", with the joint and how far).
4. **Streams it** (`play`) through the guarded path every motion takes:
   - the arms (and the torso when on): RealG2.servo, one tick per planned row -- every check RealG2 runs on any task
     (safe ranges, the speed and link rules on the requested step, the rehearsal tube set around this plan, the motion
     gate: PAUSE holds and RESUME rejoins the path, STOP and a lost dead-man (the gate latches STOP) end it with
     MotionStopped; one mover: RealG2 holds the motion lock);
   - the head (config `head_mode`):
     `stream` (the default since robot 12-12): the vendor's head servo stream (Robot.move_head_joint_servo), one
     planned row per tick in the same loop as the arm ticks (one thread: the GDK is not thread-safe, GDK_LOCK_NOTE),
     each step checked against the speed in use, the vendor's return code checked, the measured head kept within
     `head_track_stop_rad` of what was commanded over the last `head_track_window_s` (it trails by ~110 ms: probe
     12-12, head_servo_probe.py); alone (a nod) it runs on the plan's own clock with the gate and dead-man every tick.
     `oneshot` (before 12-12): the vendor's one-shot head moves (move_head_joint) the way the eyes' sweep moves it
     (capture_view.py): waypoints of the rehearsed head track within `head_path_tol_rad`, each at the rehearsed
     segment's own peak speed (never over the robot's cap), sent at peak / the profile's
     head_motion.command_peak_ratio; the gate checked before each move, a long move cut to `head_move_max_s`. Each
     call blocks for its whole move (>= ~1.4 s however short: the 12-12 nod took 42 s for 13 s planned, in chunks), and
     with an arm (`head_with_arms: thread`) from a second thread it holds the arm stream for that time.
     Either way the motion gate's head-moving record is held meanwhile.
5. **Writes a record** ($ROPLAY_DATA/gesture_play/<time>_<gesture>.json): the speed in use and the rehearsal's, the
   start check, commanded vs measured joints at `record_hz`, the tracking error (arm: commanded vs measured at the
   same tick, the arm's ~78 ms lag included; head: distance of the measured head from the rehearsed head path), why it
   stopped if it did, and RealG2's safety receipt. The console shows it (bench.py) and replays it.

A talk session's `act(clip)` uses the same `play` on the session's own RealG2 (roplay/runtime/g2/real_gestures.py).

**The vendor's limits (user 12-12: "the vendor's numbers are way more valid than ours").** In operator mode a gesture
plays under the robot maker's per-joint limits only (profile.vendor_joint_limits; rehearsed at speed class
vendor_limits) -- no operator link-point limit, no operator joint cap, no HARD_CEILING -- with the maker's own safety
layer as the guard: its contact (collision) detection. The interlock (`vendor_use`, `use_for_play`), checked by a getter
at the start of EACH play: the session is operator mode AND the vendor's contact detection reads back ON at MEDIUM or
more (roplay.runtime.g2.vendor_safety.read_contact; robot_play.yaml vendor_limits). Otherwise the play is held to the
session's own caps (operator: the envelope class) and the record says why (`speed.in_use.vendor.why`). Under the
vendor's limits: check 2 is per joint against its vendor limit; RealG2.use_vendor_limits streams the arms the same
way (no link-point check) and the head stream steps per joint; and every tick the vendor motion control's state is
read (vendor_safety.TripWatch): a contact trip (or any motion-control error, mode switch or STOP) latches the gate to
STOP, ends the play with abort kind "contact" (fatal: a person looks; the vendor's error is cleared with
`python -m roplay.runtime.g2.vendor_safety clear`, then RESET), and nothing restarts by itself. NEAR is never affected.

Numbers: configs/gestures/robot_play.yaml (each with its source). No speed is a constant here.
"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml
from roplay.runtime.g2.swallowed import swallowed

REPO = Path(__file__).resolve().parents[3]
CONFIG = REPO / "configs" / "gestures" / "robot_play.yaml"
HERE = os.path.dirname(os.path.abspath(__file__))
PROGRESS_FILE = "roplay_gesture_play.json"  # in the gate's directory (tmpfs), read by the console
TORSO_STILL_RAD = 0.002  # = real_g2.TORSO_HOLD_TOL (class A): a torso joint moving less than this does not move
WHO = "gesture_player"


def load_config(path: Path | str = CONFIG) -> Dict[str, Any]:
    return yaml.safe_load(Path(path).read_text())


class PlayRefused(RuntimeError):
    """The play was refused before anything moved; `why` says what to do."""


# The vendor's contact detection (or its motion control) stopped the arm during a play under the vendor's limits
# (vendor_safety.TripWatch): the gate is latched to STOP; `trip` says what was read. One class, shared with the picks
# (vendor_safety.ContactTrip, roplay.runtime.g2.pick_guard; 12-13), a SafetyViolation since then -- caught below
# before the SafetyViolation handler, so a play's record says "contact" as before.
from roplay.runtime.g2.vendor_safety import ContactTrip  # noqa: E402


class HeadNotThere(RuntimeError):
    """A vendor head move did not reach its waypoint in its time, or the streamed head left its commanded path: the
    head's real pose is not what was planned."""


# --- the speed ------------------------------------------------------------------------------------------------------
def rehearsed_speed(profile, speed_class: Optional[str], speed_rad_s: Optional[float]) -> Tuple[Optional[float], Optional[float]]:
    """(the joint speed, the link-point limit) a bench rehearsal was made under (roplay.factory.bench.run.retimed):
    one joint speed -> it and the speed rule's link limit there (speeds.limits_at); the class near -> the NEAR cap and
    link; a profile speed class -> its speed and the operator-only link limit; the vendor envelope class (operator-
    mode gestures) -> its top joint speed (speeds.envelope_top) and the operator-only link limit; anything else
    (vendor) -> (None, None): unlimited, never played."""
    from roplay.embodiment.profile import SPEED_CLASSES
    from roplay.factory.gesture.speeds import ENVELOPE, VENDOR_LIMITS, envelope_top, vendor_limits_top
    from roplay.robot.speed_policy import near_cap

    if speed_rad_s is not None:
        from roplay.factory.gesture.speeds import limits_at

        return float(speed_rad_s), limits_at(profile, float(speed_rad_s))["link"]
    if speed_class in (None, "near"):
        return float(near_cap(profile)), profile.speed_caps.near_link_speed_m_s
    if speed_class in SPEED_CLASSES and profile.speed_classes is not None:
        return float(profile.speed_classes.get(speed_class).vel_rad_s), profile.speed_caps.operator_link_speed_m_s
    if speed_class == ENVELOPE and profile.gesture_envelope is not None:
        return float(envelope_top(profile)), profile.speed_caps.operator_link_speed_m_s
    if speed_class == VENDOR_LIMITS and profile.gesture_envelope is not None:  # (per joint; no link-point limit)
        return float(vendor_limits_top(profile)), None
    return None, None


def speed_for_mode(profile, mode: str) -> Dict[str, Any]:
    """What a robot enforces in a speed mode ("near" | "operator"), from the profile (roplay.robot.speed_policy): the
    joint cap and the link-point limit -- what a rehearsal must be at or under to be played."""
    from roplay.robot.speed_policy import near_cap, session_top

    if mode == "operator":
        return {"mode": "operator", "cap_rad_s": float(session_top(profile)),
                "link_m_s": profile.speed_caps.operator_link_speed_m_s}
    return {"mode": "near", "cap_rad_s": float(near_cap(profile)), "link_m_s": profile.speed_caps.near_link_speed_m_s}


def speed_in_use(robot) -> Dict[str, Any]:
    """The speed `robot` runs at now (roplay.robot.speed_policy.mode, speed_cap.current_cap / current_link_limit)."""
    from roplay.robot.speed_cap import current_cap, current_link_limit
    from roplay.robot.speed_policy import mode

    return {"mode": mode(robot), "cap_rad_s": float(current_cap(robot)), "link_m_s": current_link_limit(robot)}


def class_for_mode(mode: str) -> str:
    """The speed class a gesture is rehearsed at for a robot in `mode`: operator -> the vendor envelope (the profile's
    gesture_envelope per joint, under the operator mode's joint cap and link limit: roplay.factory.gesture.speeds),
    else near (unchanged)."""
    from roplay.factory.gesture.speeds import ENVELOPE, NEAR

    return ENVELOPE if mode == "operator" else NEAR


def vendor_offered(robot, cfg: Dict[str, Any]) -> str:
    """Why the vendor's limits cannot be in use for `robot` whatever its contact detection reads ("": they may be,
    if the vendor's contact detection reads back on at play: `vendor_use`). No vendor call: safe from any thread."""
    from roplay.embodiment.profile import vendor_joint_limits

    if not cfg.get("vendor_limits"):
        return "the vendor's limits are switched off (robot_play.yaml vendor_limits: false)"
    mode = speed_in_use(robot)["mode"]
    if mode != "operator":
        return f"the session runs {mode} mode, not operator"
    if not vendor_joint_limits(robot.profile):
        return "the profile has no vendor limits (gesture_envelope)"
    g = getattr(robot, "robot", None)
    if g is None or not hasattr(g, "get_collision_detection_config") or not hasattr(robot, "use_vendor_limits"):
        return "this robot cannot read the vendor's contact detection or stream under its limits"
    return ""


def vendor_use(robot, cfg: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], str, Dict[str, Any]]:
    """The interlock (module doc): (the speed in use under the vendor's limits, "", what was read) when this play may
    use them, else (None, why not, what was read). Read now, by getters: the session's mode and the vendor's contact
    detection (vendor_safety.read_contact)."""
    from roplay.runtime.g2 import vendor_safety as VS

    if why := vendor_offered(robot, cfg):
        return None, why, {}
    g = robot.robot
    try:
        cd = VS.read_contact(g)
    except Exception as e:  # noqa: BLE001 -- unread is not on
        return None, f"the vendor's contact detection could not be read ({type(e).__name__}: {e})"[:200], {}
    if why := VS.contact_ok(cd):
        return None, why, {"contact_detection": cd}
    from roplay.factory.gesture.speeds import vendor_limits_joint_caps

    caps = vendor_limits_joint_caps(robot.profile)  # (the same caps a vendor_limits rehearsal's twin enforces)
    return ({"mode": "operator", "limits": "vendor", "cap_rad_s": max(caps.values()), "joint_caps": caps,
             "link_m_s": None, "contact_detection": cd}, "", {"contact_detection": cd})


def use_for_play(robot, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """The speed a play runs under (module doc): the vendor's limits when the interlock passes (`vendor_use`), else
    the speed the robot runs at now (`speed_in_use`), in operator mode with `vendor` saying why not."""
    use, why, info = vendor_use(robot, cfg)
    if use is not None:
        return use
    base = speed_in_use(robot)
    if base["mode"] == "operator":  # (NEAR: unchanged, nothing added)
        base["vendor"] = {"on": False, "why": why, **info}
    return base


def class_for_use(use: Dict[str, Any]) -> str:
    """The speed class to rehearse at for a play under `use` (`use_for_play`): vendor_limits under the vendor's
    limits, else `class_for_mode`."""
    from roplay.factory.gesture.speeds import VENDOR_LIMITS

    return VENDOR_LIMITS if use.get("limits") == "vendor" else class_for_mode(use["mode"])


def speed_fits(rehearsed: Tuple[Optional[float], Optional[float]], use: Dict[str, Any]) -> Optional[str]:
    """Why a rehearsal at `rehearsed` (joint rad/s, link m/s) may not play at the speed in `use` (None: it may)."""
    v, link = rehearsed
    if v is None:
        return "rehearsed with no speed limit (the vendor's rated speeds): twin only"
    if v > float(use["cap_rad_s"]) + 1e-9:
        return (f"rehearsed at {v:g} rad/s; the robot runs at most {float(use['cap_rad_s']):g} rad/s now "
                f"({use['mode']}): rehearse at {float(use['cap_rad_s']):g} or slower")
    lim = use.get("link_m_s")
    if lim and (link is None or float(link) > float(lim) + 1e-9):
        return (f"rehearsed with hand speeds up to {'unlimited' if link is None else f'{float(link):g} m/s'}; the robot "
                f"allows {float(lim):g} m/s now ({use['mode']})")
    return None


# --- the plan -------------------------------------------------------------------------------------------------------
@dataclass
class Plan:
    """A rehearsal's commanded trajectory (roplay.factory.bench.run.plan_of) and where it came from."""
    names: List[str]
    dt: float
    q: np.ndarray  # (ticks, joints)
    stages: List[List[Any]]
    start: Dict[str, float]  # every joint at the rehearsal's start
    gesture: str = ""
    rehearsed: Tuple[Optional[float], Optional[float]] = (None, None)  # (joint rad/s, link m/s) it was made under
    source: Dict[str, Any] = field(default_factory=dict)
    # [first, end) rows of each hold (roplay.runtime.g2.chain: a cleared still pose repeated up to its longest). play()
    # may leave a span early when its `hold` says so: every row of a span is one pose (check_plan), so that streams a
    # shorter hold of the same pose. Empty: a plan played row by row (every plan before M1)
    holds: List[Tuple[int, int]] = field(default_factory=list)
    # The rows each rehearsed piece begins at (roplay.runtime.g2.chain: the join poses, where pieces meet at rest). A
    # stop's way out rewinds to the last one (roplay.runtime.g2.brake.exit_rows); a new gesture takes over at the next
    # one (play's `cut`). Empty: a whole plan, joined only at its start
    joins: List[int] = field(default_factory=list)
    # A rewind out of a stop (RealGestures): stopped again part-way, its own way out goes on along it, not back
    rewind: bool = False
    # Head layers (character controller M3, roplay.runtime.g2.head_layer): {head clip: [first, end) rows} of a head
    # clip played over a hold's still pose, each rehearsed in the twin from that pose. They sit in the plan's rows
    # right after their hold span, each followed by one row of the hold pose, so every step into and out of a layer
    # is a step between two adjacent rows (check_plan checks it; `layer_problems` checks the layout). They are
    # streamed only when asked during the hold (`ticks`' `layer`), then the hold goes on; otherwise skipped.
    layers: Dict[str, Tuple[int, int]] = field(default_factory=dict)

    @classmethod
    def of(cls, plan: Dict[str, Any], **kw: Any) -> "Plan":
        return cls(list(plan["names"]), float(plan["dt"]), np.asarray(plan["q"], float), list(plan.get("stages") or []),
                   {k: float(v) for k, v in (plan.get("start") or {}).items()}, **kw)

    @property
    def duration_s(self) -> float:
        return len(self.q) * self.dt


def plan_from_record(rec: Dict[str, Any], profile) -> Plan:
    """The plan of a bench rehearsal record (console/bench.py `record`); PlayRefused when it has none."""
    p = rec.get("plan")
    if not p or not p.get("q"):
        raise PlayRefused("the rehearsal has no commanded plan (made before plans were recorded): rehearse again")
    spec, res = rec.get("spec") or {}, rec.get("result") or {}
    return Plan.of(p, gesture=str(res.get("name") or str(spec.get("skill") or "").rpartition("/")[2]),
                   rehearsed=rehearsed_speed(profile, spec.get("speed_class"), spec.get("speed_rad_s")),
                   source={k: rec.get(k) for k in ("key", "digest", "manifest", "rehearsed_at")} | {"skill": spec.get("skill")})


def check_rehearsal(res: Dict[str, Any], rehearsed_at: Optional[float], plan: Optional[Plan], cfg: Dict[str, Any],
                    now: Optional[float] = None) -> List[str]:
    """What is wrong with the twin rehearsal (module doc, 1); [] when it may be played."""
    out: List[str] = []
    if res.get("verdict") != "pass" or not res.get("ran"):
        out.append(f"the rehearsal did not pass ({res.get('verdict') or 'no verdict'}: {str(res.get('say') or '')[:160]})")
    if res.get("unsafe"):
        out.append(f"the rehearsal was unsafe: {res['unsafe'][0]}")
    if res.get("contacts"):
        out.append(f"the rehearsal touched something: {res['contacts'][0]}")
    if res.get("clearance_violations"):
        out.append(f"the rehearsal came too close {res['clearance_violations']}x")
    if (res.get("guard") or {}).get("refused"):
        out.append(f"the rehearsal's guard refused: {res['guard']['refused']}")
    age = (time.time() if now is None else now) - float(rehearsed_at or 0.0)
    if age > float(cfg["rehearsal_max_age_s"]):
        out.append(f"the rehearsal is {age / 60:.0f} min old (at most {float(cfg['rehearsal_max_age_s']) / 60:.0f}): "
                   f"rehearse again")
    if plan is None or not len(plan.q):
        out.append("the rehearsal commanded nothing")
    elif not np.all(np.isfinite(plan.q)):
        out.append("the plan has a target that is not a number")
    elif res.get("plan_ticks") is not None and int(res["plan_ticks"]) != len(plan.q):
        out.append(f"the plan has {len(plan.q)} ticks, the rehearsal says {res['plan_ticks']}")
    return out


def _parts(profile, names: Sequence[str]) -> Dict[str, List[int]]:
    """The plan's columns by kind: arm (any arm), torso (the profile's body group), head, other."""
    arm = {j for a in profile.arms.values() for j in a.joints}
    torso, head = set(profile.groups.get("body", [])), set(profile.groups.get("head", []))
    out: Dict[str, List[int]] = {"arm": [], "torso": [], "head": [], "other": []}
    for k, n in enumerate(names):
        out["arm" if n in arm else "torso" if n in torso else "head" if n in head else "other"].append(k)
    return out


def _moves(q: np.ndarray, cols: Sequence[int], tol: float) -> bool:
    return bool(len(cols)) and float(np.ptp(q[:, list(cols)], axis=0).max()) > tol


def check_plan(plan: Plan, robot, cfg: Dict[str, Any], use: Optional[Dict[str, Any]] = None) -> List[str]:
    """What in the plan this robot may not do now (module doc, 2); [] when it may play it."""
    from roplay.robot.safety import position_violations

    P = robot.profile
    use = use or speed_in_use(robot)
    out: List[str] = []
    if why := speed_fits(plan.rehearsed, use):
        if (vn := use.get("vendor")) and vn.get("why"):
            why += f"; the vendor's limits are not in use: {vn['why']}"
        out.append(why)
    parts = _parts(P, plan.names)
    if parts["other"]:
        out.append("the plan commands joints that are not arm, torso or head: "
                   + ", ".join(plan.names[k] for k in parts["other"]))
        return out
    if _moves(plan.q, parts["torso"], TORSO_STILL_RAD):
        if not cfg.get("torso"):
            out.append("it moves the torso, and torso motion is not cleared on the robot (robot_play.yaml torso: false)")
        elif not hasattr(robot, "torso"):
            out.append("it moves the torso, and this robot has no torso streaming")
    if (_moves(plan.q, parts["head"], float(cfg["head_path_tol_rad"])) and _moves(plan.q, parts["arm"], 0.0)
            and cfg.get("head_mode") != "stream" and cfg.get("head_with_arms") != "thread"):
        out.append("it moves the head and an arm together, and neither head_mode is 'stream' nor head_with_arms "
                   "'thread' (robot_play.yaml)")
    out += hold_problems(plan)
    out += layer_problems(plan)
    seen: set = set()
    for k, row in enumerate(plan.q):
        key = row.tobytes()
        if key in seen:  # (a row already checked: a hold repeats one pose many times)
            continue
        seen.add(key)
        if bad := position_violations(P, {**plan.start, **dict(zip(plan.names, row.tolist()))}):
            out.append(f"tick {k} ({k * plan.dt:.2f} s) is outside the robot's limits: {bad[0]}")
            break
    full = np.vstack([[plan.start.get(n, plan.q[0][i]) for i, n in enumerate(plan.names)], plan.q])
    step = np.abs(np.diff(full, axis=0)).max(axis=0) / plan.dt
    cap = float(use["cap_rad_s"])
    if (jc := use.get("joint_caps")) is not None:  # (the vendor's limits: each joint against its own)
        caps = np.array([float(jc.get(n, 0.0)) for n in plan.names])
        over = step - caps * (1.0 + 1e-6) - 1e-9
        if float(over.max()) > 0.0:
            j = int(np.argmax(over))
            out.append(f"{plan.names[j]} is asked {float(step[j]):.3f} rad/s; its vendor limit is {float(caps[j]):g} "
                       f"rad/s")
    elif float(step.max()) > cap * (1.0 + 1e-6) + 1e-9:
        j = int(np.argmax(step))
        out.append(f"{plan.names[j]} is asked {float(step[j]):.3f} rad/s; the robot runs at most {cap:g} rad/s now "
                   f"({use['mode']})")
    lim = use.get("link_m_s")
    body = parts["arm"] + parts["torso"] + parts["head"]
    if lim and body:
        from roplay.robot.speed_cap import link_speed_for

        # (every commanded joint, the torso's too: the one measure the timing used, speed_cap.LinkSpeed -- each hand in
        # the world and relative to the torso; a bow's torso alone carries the hands, so it is checked too)
        ls = link_speed_for(robot)
        if ls is not None:
            names = [plan.names[k] for k in body]
            qpos = np.array(robot.d.qpos)
            top = float(np.max(ls.path_steps(names, full[:, body], qpos))) / plan.dt
            if top > float(lim) * (1.0 + 1e-6):
                out.append(f"a link point is asked {top:.3f} m/s; the robot allows {float(lim):g} m/s now ({use['mode']})")
    return out


def hold_problems(plan: Plan) -> List[str]:
    """What is wrong with the plan's hold spans (Plan.holds): each inside the plan, after its first row, in order, and
    one still pose (every row the same: leaving it early then only shortens a still hold)."""
    out: List[str] = []
    last = 0
    for a, b in plan.holds:
        if not (0 < a < b <= len(plan.q)) or a < last:
            out.append(f"hold span [{a}, {b}) is not inside the plan's {len(plan.q)} ticks in order")
            continue
        last = b
        if float(np.ptp(plan.q[a:b], axis=0).max()) > 0.0:
            out.append(f"hold span [{a}, {b}) is not one still pose")
    return out


def layer_problems(plan: Plan) -> List[str]:
    """What is wrong with the plan's head layers (Plan.layers): they lie back to back right after one hold span (the
    first starts on the row after the span), each followed by one row of exactly the span's pose, the next layer
    starting on the row after that. Then a jump from any row of the span into a layer, and from a layer's end back
    into the span, is a step between two adjacent rows of the plan, which check_plan checked like every other step."""
    if not plan.layers:
        return []
    spans = sorted(plan.layers.items(), key=lambda kv: kv[1][0])
    n = len(plan.q)
    first = spans[0][1][0]
    hold = next(((h0, h1) for h0, h1 in plan.holds if h1 == first), None)
    if hold is None:
        return [f"the head layers do not start right after a hold span (row {first})"]
    pose = plan.q[hold[1] - 1]
    out: List[str] = []
    at = first
    for name, (a, b) in spans:
        if a != at or not (a < b < n):
            out.append(f"layer {name} [{a}, {b}) is not where the layers before it end (row {at})")
            break
        if not np.array_equal(plan.q[b], pose):
            out.append(f"layer {name} [{a}, {b}) is not followed by its hold's pose")
        at = b + 1
    return out


def layer_region(plan: Plan) -> Optional[Tuple[int, int]]:
    """[first, end) rows of the head layers (their closing rows included), or None: the stream skips it unless a
    layer is asked."""
    if not plan.layers:
        return None
    return min(a for a, _ in plan.layers.values()), max(b for _, b in plan.layers.values()) + 1


def layer_of(plan: Plan, k: int) -> Optional[Tuple[int, int]]:
    """The layer span row k is in, else None."""
    return next(((a, b) for a, b in plan.layers.values() if a <= k < b), None)


def hold_end(plan: Plan, k: int) -> Optional[int]:
    """The end row of the hold span row `k` is in, else None."""
    for a, b in plan.holds:
        if a <= k < b:
            return b
    return None


def tube_rows(rows: np.ndarray) -> np.ndarray:
    """The rows of a plan as the tube RealG2 checks against (set_tube: within its radius of SOME row): the same set of
    poses with each run of repeated rows (a hold) kept once."""
    if len(rows) < 2:
        return rows
    keep = np.concatenate([[True], np.any(rows[1:] != rows[:-1], axis=1)])
    return rows[keep]


def check_start(plan: Plan, robot, tol: float, only: Optional[Sequence[str]] = None) -> Tuple[Optional[str], Dict[str, Any]]:
    """(why the robot is not at the rehearsal's start, or None; {joint, off_rad}): every arm, torso and head joint
    the rehearsal started from (`only`: these alone -- a head gesture beside a task that holds the arms), against the
    robot's own joints now."""
    P = robot.profile
    mine = [j for a in P.arms.values() for j in a.joints] + list(P.groups.get("body", [])) + list(P.groups.get("head", []))
    names = [j for j in mine if j in plan.start and (only is None or j in only)]
    if not names:
        return "the rehearsal recorded no start joints: rehearse again", {}
    now = dict(zip(names, robot.joint_positions(names), strict=True))
    j, off = max(((n, abs(float(now[n]) - plan.start[n])) for n in names), key=lambda x: x[1])
    info = {"joint": j, "off_rad": round(off, 4), "tol_rad": tol}
    if off > tol:
        return (f"the robot is not where the rehearsal started: {j} is {off * 1e3:.0f} mrad off (at most "
                f"{tol * 1e3:.0f}): rehearse again from where it is"), info
    return None, info


# --- the head: the vendor's one-shot moves ----------------------------------------------------------------------------
def head_waypoints(Q: np.ndarray, tol: float) -> List[int]:
    """The rows of a head track (K, 3) to send as waypoints: the fewest (Douglas-Peucker, per joint, worst joint) whose
    straight lines stay within `tol` of every row; first and last always."""
    n = len(Q)
    if n < 2:
        return list(range(n))
    keep = {0, n - 1}
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        s = np.linspace(0.0, 1.0, b - a + 1)[1:-1, None]
        line = Q[a] + s * (Q[b] - Q[a])
        dev = np.abs(Q[a + 1:b] - line).max(axis=1)
        k = int(np.argmax(dev))
        if float(dev[k]) > tol:
            m = a + 1 + k
            keep.add(m)
            stack += [(a, m), (m, b)]
    return sorted(keep)


@dataclass
class HeadMove:
    """One vendor head move: from plan row `k0` to row `k1` (the target), at `peak` rad/s real peak."""
    k0: int
    k1: int
    target: List[float]
    peak: float
    est_s: float


def head_moves(plan: Plan, cols: Sequence[int], cap: float, ratio: float, cfg: Dict[str, Any]) -> List[HeadMove]:
    """The head part of the plan as vendor moves (module doc, 4): waypoints, each segment at its own rehearsed peak
    (at most `cap`), a segment longer than head_move_max_s cut into equal pieces."""
    Q = plan.q[:, list(cols)]
    idx = head_waypoints(Q, float(cfg["head_path_tol_rad"]))
    out: List[HeadMove] = []
    max_s = float(cfg["head_move_max_s"])
    for a, b in zip(idx, idx[1:]):
        seg = Q[a:b + 1]
        dist = float(np.abs(Q[b] - Q[a]).max())
        if dist <= 0.0:
            continue
        peak = min(float(cap), float(np.abs(np.diff(seg, axis=0)).max()) / plan.dt) if len(seg) > 1 else float(cap)
        peak = max(peak, 1e-6)
        est = ratio * dist / peak  # the vendor's speed is about a mean: peak / ratio
        pieces = max(1, math.ceil(est / max_s - 1e-9))
        for i in range(1, pieces + 1):
            f = i / pieces
            out.append(HeadMove(a, b, (Q[a] + f * (Q[b] - Q[a])).tolist(), peak, est / pieces))
    return out


# GDK_LOCK_NOTE: the vendor's GDK is not safe for calls from two threads at once. Robot 12-12: the wave's head thread
# sent its first move_head_joint (which fetches the vendor's config) 4 ms before the arm stream's first
# joint_servo_control; the config reply came back "response uuid mismatch", the head move failed, and the next try
# crashed the player (SIGSEGV) at the same point. The nod (head alone, one thread) fetched it fine. So the head's
# vendor call and each arm tick share one lock: a head send holds the arm stream for its duration (recorded).
class VendorHead:
    """The vendor's head move on a RealG2's GDK handle (capture_view.py _head_to): checked by the gate and the dead-man
    before it is sent (it runs to its end once sent), then waited out until the head is within head_at_tol_rad."""

    def __init__(self, robot, names: Sequence[str], ratio: float, cfg: Dict[str, Any], gate,
                 gdk_lock: Optional[threading.Lock] = None):
        self.r, self.names, self.ratio, self.cfg, self.gate = robot, list(names), float(ratio), cfg, gate
        self.gdk_lock = gdk_lock or threading.Lock()  # shared with the arm stream (GDK_LOCK_NOTE)
        self.send_s: List[float] = []  # each move_head_joint call's time (it holds the arm stream meanwhile)

    def read(self) -> List[float]:
        return [float(x) for x in self.r.joint_positions(self.names)]

    def move(self, target: Sequence[float], peak: float, est_s: float) -> None:
        while (s := self.gate.state()) is not None:  # (the last word before the one-shot: a PAUSE waits, else it ends)
            if s[0] != "pause":
                raise self.gate.MotionStopped(f"{s[0]}: {s[1]}")
            time.sleep(0.02)
        if why := self.gate.deadman():
            raise self.gate.MotionStopped(why)
        with self.gdk_lock:
            t0 = time.monotonic()
            self.r.robot.move_head_joint([float(x) for x in target], [float(peak) / self.ratio] * len(self.names))
            self.send_s.append(time.monotonic() - t0)
        t_end = time.monotonic() + float(self.cfg["head_move_lead_s"]) + est_s
        tol = float(self.cfg["head_at_tol_rad"])
        while True:
            now = self.read()
            if max(abs(a - b) for a, b in zip(now, target)) < tol:
                return
            if time.monotonic() > t_end:
                raise HeadNotThere(f"the head did not reach {[round(x, 3) for x in target]} in {est_s + float(self.cfg['head_move_lead_s']):.1f} s "
                                   f"(at {[round(x, 3) for x in now]})")
            time.sleep(0.01)


class HeadStream:
    """The head as the vendor's servo stream (module doc, 4: head_mode stream): `send(k)` commands the plan's head row
    k (move_head_joint_servo, one call per tick, from the caller's thread only), after checking its step against the
    speed in use; then the measured head must lie within head_track_stop_rad of a command sent in the last
    head_track_window_s (it trails its command), else HeadNotThere."""

    def __init__(self, robot, plan: "Plan", cols: Sequence[int], cap_rad_s, cfg: Dict[str, Any]):
        """`cap_rad_s`: one speed for every head joint, or one per head joint (the vendor's limits)."""
        self.r, self.plan, self.cols = robot, plan, list(cols)
        self.names = [plan.names[c] for c in self.cols]
        self.step_max = np.asarray(cap_rad_s, float) * plan.dt * (1.0 + float(cfg["head_step_tol"]))
        self.track_stop = float(cfg["head_track_stop_rad"])
        self.window = max(1, int(round(float(cfg["head_track_window_s"]) / plan.dt)))
        self.prev = np.asarray(robot.joint_positions(self.names), float)
        self.sent: List[np.ndarray] = []
        self.call_s: List[float] = []
        self.track_max = 0.0

    def send(self, k: int, row: Optional[np.ndarray] = None) -> None:
        """Command the plan's head row k, or `row` (a full plan row between rehearsed rows: a brake, brake.py)."""
        q = np.asarray((self.plan.q[k] if row is None else row)[self.cols], float)
        d = np.abs(q - self.prev)
        if bool(np.any(d > self.step_max)):
            j = int(np.argmax(d - self.step_max))
            raise HeadNotThere(f"head step {float(d[j]) * 1e3:.1f} mrad at tick {k} is over the speed in use "
                               f"({float(np.broadcast_to(self.step_max, d.shape)[j]) * 1e3:.1f} mrad a tick)")
        t0 = time.monotonic()
        rc = self.r.robot.move_head_joint_servo([float(x) for x in q], float(self.plan.dt))
        self.call_s.append(time.monotonic() - t0)
        if rc not in (0, None):
            raise HeadNotThere(f"the vendor's head stream refused tick {k} (returned {rc})")
        self.prev = q
        self.sent = (self.sent + [q])[-self.window:]
        meas = np.asarray(self.r.joint_positions(self.names), float)
        off = min(float(np.abs(meas - c).max()) for c in self.sent)
        self.track_max = max(self.track_max, off)
        if off > self.track_stop:
            raise HeadNotThere(f"the head is {off * 1e3:.0f} mrad from its commanded path at tick {k} "
                               f"(at most {self.track_stop * 1e3:.0f})")

    def summary(self) -> Dict[str, Any]:
        c = sorted(self.call_s)
        return {"mode": "stream", "ticks": len(c), "track_max_mrad": round(self.track_max * 1e3, 2),
                "call_ms": {"p50": round(1e3 * c[len(c) // 2], 3), "max": round(1e3 * c[-1], 3)} if c else None}


# --- the record ---------------------------------------------------------------------------------------------------------
class Recorder:
    """Commanded vs measured joints at record_hz (module doc, 5)."""

    def __init__(self, robot, plan: Plan, hz: float):
        self.r, self.plan, self.every = robot, plan, 1.0 / float(hz)
        self.t0 = time.monotonic()
        self.last = -1e9
        self.rows: List[Tuple[float, int, List[float], List[float]]] = []  # (t, plan tick, commanded, measured)
        self.lock = threading.Lock()

    def sample(self, k: int, force: bool = False) -> None:
        t = time.monotonic() - self.t0
        if not force and t - self.last < self.every:
            return
        self.last = t
        try:
            meas = [float(x) for x in self.r.joint_positions(self.plan.names)]
        except Exception:  # noqa: BLE001 -- a record is never a reason to stop
            return
        k = int(min(max(k, 0), len(self.plan.q) - 1))
        with self.lock:
            self.rows.append((round(t, 3), k, self.plan.q[k].tolist(), meas))

    def summary(self, parts: Dict[str, List[int]]) -> Dict[str, Any]:
        with self.lock:
            rows = list(self.rows)
        out: Dict[str, Any] = {"samples": len(rows)}
        if not rows:
            return out
        C = np.array([r[2] for r in rows])
        M = np.array([r[3] for r in rows])
        arm = parts["arm"] + parts["torso"]
        if arm:
            E = np.abs(M[:, arm] - C[:, arm])
            j = int(np.argmax(E.max(axis=0)))
            out["arm"] = {"max_mrad": round(float(E.max()) * 1e3, 1), "p95_mrad": round(float(np.percentile(E.max(axis=1), 95)) * 1e3, 1),
                          "worst_joint": self.plan.names[arm[j]],
                          "note": "commanded vs measured at the same tick: includes the arm's lag behind its command"}
        if parts["head"]:
            H = self.plan.q[:, parts["head"]]
            d = np.abs(M[:, parts["head"]][:, None, :] - H[None, :, :]).max(axis=2).min(axis=1)
            out["head"] = {"path_max_mrad": round(float(d.max()) * 1e3, 1),
                           "note": "the measured head's distance from the rehearsed head path (any time)"}
        return out

    def frames(self) -> Dict[str, Any]:
        with self.lock:
            rows = list(self.rows)
        return {"names": self.plan.names, "t": [r[0] for r in rows], "k": [r[1] for r in rows],
                "cmd": [[round(x, 5) for x in r[2]] for r in rows], "meas": [[round(x, 5) for x in r[3]] for r in rows]}


def records_dir(cfg: Dict[str, Any]) -> Path:
    return Path(os.environ.get("ROPLAY_DATA", "/data/roplay")) / str(cfg["record_dir"])


def write_record(rec: Dict[str, Any], cfg: Dict[str, Any]) -> Optional[str]:
    d = records_dir(cfg)
    try:
        d.mkdir(parents=True, exist_ok=True)
        import re

        stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(rec.get("gesture") or "gesture"))[:60]
        path = d / f"{time.strftime('%Y%m%d_%H%M%S')}_{stem}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, default=str))
        os.replace(tmp, path)
        return str(path)
    except (OSError, ValueError, TypeError) as e:  # (the record is a log: never the reason a play fails)
        print(f"[gesture] record not written: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return None


# --- the play -----------------------------------------------------------------------------------------------------------
class Progress:
    """Where the play is (plan tick, state) for the console: handed to `on_progress` at most every progress_every_s."""

    def __init__(self, plan: Plan, every: float, sink: Optional[Callable[[Dict[str, Any]], None]]):
        self.plan, self.every, self.sink = plan, float(every), sink
        self.k = 0
        self.state = "starting"
        self.last = -1e9

    def tell(self, force: bool = False) -> None:
        if self.sink is None:
            return
        t = time.monotonic()
        if force or t - self.last >= self.every:
            self.last = t
            try:
                self.sink({"gesture": self.plan.gesture, "k": int(self.k), "n": len(self.plan.q),
                           "t_plan": round(self.k * self.plan.dt, 3), "duration_s": round(self.plan.duration_s, 2),
                           "state": self.state, "at": time.time()})
            except Exception as swx:  # noqa: BLE001 -- the console's view is never a reason to stop
                swallowed("gesture: progress to the console", swx)


def _gate_of(robot):
    g = getattr(robot, "gate", None)
    if g is None:
        from roplay.runtime.g2 import motion_gate as g
    return g


def reflex_hold(robot, part: str = "head") -> None:
    """Raise Interrupted when the session's reflex hook asks to hold now (a person's stop word, "no" or correction:
    roplay.voice.table_live.LiveReflex, set as `robot.reflex`), as RealG2.servo does on every arm tick (real_g2.py, "arm
    STOPPED by the reflex hook"). The head's own loops never call servo, so before 12-12 a nod ignored a stop: the
    head now stops on the same tick rule -- no further command is sent, the vendor head servo holds its last one, as
    the arm holds where end_servo leaves it. No hook (the console's player): nothing to ask."""
    from roplay.robot.interface import Interrupted

    hook = getattr(robot, "reflex", None)
    if hook is None:
        return
    now = robot.now() if hasattr(robot, "now") else time.monotonic()
    why = hook(now)
    if why:
        say = getattr(robot, "say_log", None)
        if callable(say):
            say(f"[real] {part} STOPPED by the reflex hook: {why}")  # S8: who/what stopped it (as the arm's line)
        raise Interrupted(why, now)


def ticks(plan: Plan, hold: Optional[Callable[[], bool]], rec: Dict[str, Any],
          cut: Optional[Callable[[], bool]] = None, layer=None):
    """The plan's rows to stream, in order: every row, except that inside a hold span (Plan.holds) `hold()` is read
    each tick and False jumps to the row after the span (recorded in rec["holds"]: rows held, the tick it ended); and
    at each join after the first (Plan.joins: where the next piece begins, the last one ended at rest) `cut()` is read
    and True ends the stream there (pre-emption, M2: another gesture takes over from this join pose; rec["preempted"]).
    Head layers (Plan.layers, M3): `layer.take()` is read on each hold tick; a head clip the plan carries jumps to its
    rows, then back into the hold as far on as the layer took (the hold's clock runs meanwhile), recorded in
    rec["layers"]. Rows of layers not asked are skipped. Once the stream is past its last hold, `layer.close()`."""
    k, n = 0, len(plan.q)
    joins = set(plan.joins) if cut is not None else set()
    region = layer_region(plan)
    last_hold = max((b for _, b in plan.holds), default=0)
    playing: Optional[Tuple[int, int, int]] = None  # (first, end, the hold row to go back to): a layer streams
    while k < n:
        if playing is not None and k >= playing[1]:  # the layer's end: back into the hold, its pose again
            k, playing = playing[2], None
        if playing is None and region is not None and k == region[0]:
            k = region[1]  # (no layer asked: past them; the row after has the hold's pose behind it, checked)
            if k >= n:
                break
        if layer is not None and playing is None and k >= last_hold:
            layer.close()
        if k in joins and k > 0 and playing is None:
            try:
                leave = bool(cut())
            except Exception:  # noqa: BLE001 -- an event read never moves anything: the gesture goes on
                leave = False
            if leave:
                rec["preempted"] = {"at_row": k, "t_plan": round(k * plan.dt, 3)}
                return
        yield k
        end = hold_end(plan, k) if plan.holds and playing is None else None
        if end is not None and layer is not None and plan.layers:
            try:
                name = layer.take()
            except Exception:  # noqa: BLE001 -- an event read never moves anything: the hold goes on
                name = None
            if name in plan.layers:
                a, b = plan.layers[name]
                playing = (a, b, min(k + 1 + (b - a), end))  # (the hold row as far on as the layer's ticks)
                rec.setdefault("layers", []).append({"layer": name, "at_row": k, "rows": b - a})
                k = a
                continue
        if end is not None and hold is not None and end > k + 1:
            try:
                keep = bool(hold())
            except Exception:  # noqa: BLE001 -- an event read never moves anything: the hold ends
                keep = False
            if not keep:
                rec.setdefault("holds", []).append({"released_at": k, "span_end": end})
                k = end
                continue
        k += 1
    if layer is not None:
        layer.close()


def _wait_open(gate, prog: Progress, stop: threading.Event) -> None:
    """Before a head move: a PAUSE waits (the arm holds too), a STOP / START / lost dead-man raises MotionStopped."""
    while True:
        s = gate.state()
        if s is None:
            return
        if s[0] != "pause" or stop.is_set():
            raise gate.MotionStopped(f"{s[0]}: {s[1]}")
        prog.state = "paused"
        prog.tell()
        time.sleep(0.02)


def play(robot, plan: Plan, cfg: Dict[str, Any], *, on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
         head=None, log: Callable[[str], None] = print, use: Optional[Dict[str, Any]] = None,
         start_names: Optional[Sequence[str]] = None, hold: Optional[Callable[[], bool]] = None,
         cut: Optional[Callable[[], bool]] = None, layer=None,
         leave: Optional[Callable[[], Optional[str]]] = None) -> Dict[str, Any]:
    """Play `plan` on `robot` (a RealG2, or anything with its interface: servo / end_servo / set_tube /
    joint_positions / profile / gate) -- checks 2 and 3 first, then the stream (module doc, 4). Returns the record
    (module doc, 5): {"ok", "why", "fatal", "moved", ...}. Never raises for a stop or a refusal: it says so.
    `hold()`: read on every tick inside one of the plan's hold spans (Plan.holds); False leaves the span at once (the
    next row streamed is the one after it). None: every row is streamed (a hold to its longest).
    `cut()`: read at each join pose after the first (Plan.joins); True ends the play there, ok (pre-emption, M2).
    `layer`: a head_layer.LayerQueue -- a head clip asked during a hold plays its pre-checked rows (Plan.layers, M3).
    `leave()`: read before every row; a reason ends the play the way a stop does (it brakes along the rows, then
    holds), recorded as rec["left"] -- the idle layer giving the body up to a gesture or the glance (M4,
    roplay.social.idle_layer). None (every play before M4): never read.
    A stop asked by the session's reflex hook (a person's stop word) BRAKES (`brake_now`, roplay.runtime.g2.brake):
    the rows go on along the plan, slowing to a stop within each joint's vendor acceleration, then hold; the record's
    `brake` says where it stopped (its path parameter: the way out rewinds from there). The gate's STOP, a lost
    dead-man and every safety refusal still end the stream on the tick (the e-stop path, unchanged)."""
    from roplay.robot.interface import Interrupted
    from roplay.runtime.g2 import brake as BR
    from roplay.robot.safety import SafetyViolation

    gate = _gate_of(robot)
    use = use or speed_in_use(robot)
    t_start = time.time()
    rec: Dict[str, Any] = {"gesture": plan.gesture, "source": plan.source, "started": t_start,
                           "speed": {"in_use": use, "rehearsed": {"joint_rad_s": plan.rehearsed[0], "link_m_s": plan.rehearsed[1]}},
                           "plan": {"ticks": len(plan.q), "dt": plan.dt, "duration_s": round(plan.duration_s, 2),
                                    "names": plan.names}, "moved": False}

    def done(ok: bool, why: str, fatal: bool = False, kind: str = "") -> Dict[str, Any]:
        rec.update(ok=ok, why=why, fatal=fatal, ended=time.time())
        if sends := getattr(head, "send_s", None):  # how long each head send held the arm stream (GDK_LOCK_NOTE)
            rec.setdefault("head", {})["send_ms"] = {"n": len(sends), "max": round(1e3 * max(sends), 2),
                                                     "mean": round(1e3 * sum(sends) / len(sends), 2)}
        if hs is not None:
            rec["head"] = hs.summary()
        if not ok:
            rec["abort"] = {"kind": kind or "refused", "why": why, "at_tick": prog.k if prog else None}
        if watch is not None:
            rec["vendor_safety"] = watch.summary()
        return rec

    prog: Optional[Progress] = None
    hs: Optional[HeadStream] = None
    watch = None  # vendor_safety.TripWatch: only under the vendor's limits
    vendor = use.get("limits") == "vendor"
    problems = check_plan(plan, robot, cfg, use)
    if problems:
        rec["checks"] = problems
        return done(False, "refused before moving: " + problems[0], kind="refused")
    why, info = check_start(plan, robot, float(cfg["start_tol_rad"]), start_names)
    rec["start"] = info
    if why:
        return done(False, "refused before moving: " + why, kind="start")
    if dm := gate.deadman():
        return done(False, "refused before moving: " + dm, kind="deadman")
    if (s := gate.state()) is not None:
        return done(False, f"refused before moving: the gate is closed ({s[0]}: {s[1]})", kind="gate")
    if vendor:  # (module doc: the vendor's limits, its motion control watched every tick)
        from roplay.runtime.g2 import vendor_safety as VS

        try:
            watch = VS.TripWatch(robot.robot)
        except Exception as e:  # noqa: BLE001 -- unwatched is not played
            return done(False, f"refused before moving: the vendor's motion control could not be read "
                               f"({type(e).__name__}: {e})"[:300], kind="vendor")
        if why := watch.refused():
            return done(False, "refused before moving: " + why, kind="vendor")
        try:
            robot.use_vendor_limits(dict(use["joint_caps"]))
        except (ValueError, AttributeError) as e:
            return done(False, f"refused before moving: the vendor's limits: {e}"[:300], kind="vendor")

    parts = _parts(robot.profile, plan.names)
    # TORSO_LEND: torso streaming is cleared for gestures (robot_play.yaml torso) whoever made the RealG2 (a talk
    # session's comes from table_live with ROPLAY_TORSO, off by default: 12-12 the bow was refused there). A gesture that
    # moves the torso turns the RealG2's torso streaming on for its own play and back as it was after (finally below).
    lend_torso = bool(cfg.get("torso")) and _moves(plan.q, parts["torso"], TORSO_STILL_RAD) \
        and getattr(robot, "torso", None) is False
    torso_was = getattr(robot, "torso", None)
    torso_on = bool(cfg.get("torso")) and (lend_torso or getattr(robot, "torso", False))
    stream = parts["arm"] + (parts["torso"] if torso_on else [])
    arm_moves = _moves(plan.q, parts["arm"], 0.0) or (torso_on and _moves(plan.q, parts["torso"], TORSO_STILL_RAD))
    head_cols = parts["head"] if _moves(plan.q, parts["head"], float(cfg["head_path_tol_rad"])) else []
    from roplay.runtime.g2 import profile_extra

    ratio = float(profile_extra.section(robot.profile, "head_motion")[0]["command_peak_ratio"])
    streamed = cfg.get("head_mode") == "stream"
    jc = use.get("joint_caps")  # (the vendor's limits: the head's per joint)
    head_cap = [float(jc.get(plan.names[k], 0.0)) for k in head_cols] if jc is not None else float(use["cap_rad_s"])
    one_cap = min(head_cap) if isinstance(head_cap, list) and head_cap else float(use["cap_rad_s"])
    moves = head_moves(plan, head_cols, one_cap, ratio, cfg) if head_cols and not streamed else []
    hs = HeadStream(robot, plan, head_cols, head_cap, cfg) if head_cols and streamed else None
    rec["head"] = ({"mode": "stream"} if hs else
                   {"mode": "oneshot", "moves": len(moves), "command_peak_ratio": ratio,
                    "peaks_rad_s": sorted({round(m.peak, 3) for m in moves})[-3:]})
    gdk_lock = getattr(head, "gdk_lock", None) or threading.Lock()
    head = head or (VendorHead(robot, [plan.names[k] for k in head_cols], ratio, cfg, gate, gdk_lock) if moves else None)
    prog = Progress(plan, float(cfg["progress_every_s"]), on_progress)
    recorder = Recorder(robot, plan, float(cfg["record_hz"]))
    stop = threading.Event()
    head_err: List[BaseException] = []
    head_bound = sum(m.est_s + float(cfg["head_move_lead_s"]) for m in moves)
    who = f"{WHO} {plan.gesture}"
    # the brake (M2): each joint's vendor acceleration; none (no envelope) or one-shot head moves (they run to their end
    # once sent): a stop holds at once, as before
    acc = BR.accel_caps(robot.profile, plan.names) if not moves else None
    acc = BR.bound(acc, plan.q, plan.dt) if acc is not None else None
    brake_max = BR.max_brake_ticks(robot.profile, plan.names, plan.dt) if acc is not None else 0
    start_row = np.array([plan.start.get(n, float(plan.q[0][i])) for i, n in enumerate(plan.names)], float)
    sent: Dict[str, Any] = {"k": -1, "before": start_row, "last": start_row}  # the plan rows streamed last

    def streamed(k: int) -> None:
        sent["before"], sent["last"], sent["k"] = sent["last"], plan.q[k], k

    def asked_to_stop() -> Optional[str]:
        """The session's reflex hook read before a row is sent (the hook RealG2.servo reads too: a stop it sees first
        still holds at once). No hook, or no brake possible: None (servo's own reading stands)."""
        hook = getattr(robot, "reflex", None)
        if hook is None or acc is None:
            return None
        return hook(robot.now() if hasattr(robot, "now") else time.monotonic())

    def asked_to_leave() -> Optional[str]:
        """`leave()` (M4): why the play gives the body up now, else None. A read that fails: None (it goes on).
        With no brake possible it holds at once (as a stop does then)."""
        if leave is None:
            return None
        try:
            why = leave()
        except Exception:  # noqa: BLE001 -- an event read never moves anything
            return None
        if not why:
            return None
        rec["left"] = str(why)
        if acc is None:
            raise Interrupted(str(why), robot.now() if hasattr(robot, "now") else time.monotonic())
        return str(why)

    def brake_now(why: str, pace: Optional[Callable[[], None]] = None) -> None:
        """Brake along the plan to a stop (module roplay.runtime.g2.brake), then hold: raises Interrupted. The rows go
        through RealG2.servo (every per-tick check, the gate's STOP included) and the head stream's step check; only the
        reflex hook is not read again meanwhile (it asked for this very stop). No brake within its bound: hold at once."""
        # (inside a head layer: along its rows only, to its closing row of the hold pose at most -- never on into the
        # next layer's rows, which were not asked)
        lay = layer_of(plan, sent["k"])
        Q = plan.q[:lay[1] + 1] if lay is not None else plan.q
        got = BR.brake(Q, sent["k"] + 1, sent["before"], plan.dt, acc, brake_max)
        now = robot.now() if hasattr(robot, "now") else time.monotonic()
        if got is None:
            rec["brake"] = {"made": False, "why": why, "at_row": sent["k"]}
            raise Interrupted(why, now)
        rows, s_end = got
        say = getattr(robot, "say_log", None)
        if callable(say):
            say(f"[real] {plan.gesture}: braking to a stop over {len(rows)} ticks: {why}")
        hook = getattr(robot, "reflex", None)
        robot.reflex = None
        try:
            for row in rows:
                if pace is not None:
                    pace()
                with gdk_lock:
                    if arm_moves and stream:
                        robot.servo([plan.names[c] for c in stream], row[stream].tolist())
                    if hs is not None:
                        hs.send(sent["k"], row)
                    tripped()
                recorder.sample(sent["k"])
        finally:
            robot.reflex = hook
        rec["brake"] = {"made": True, "why": why, "from_row": sent["k"], "s_end": round(float(s_end), 4),
                        "ticks": len(rows), "acc_max_rad_s2": [round(float(x), 3) for x in BR.accel_over(
                            np.vstack([sent["before"][None], sent["last"][None], rows, rows[-1:]])
                            if len(rows) else sent["last"][None], plan.dt)]}
        raise Interrupted(why, robot.now() if hasattr(robot, "now") else time.monotonic())

    if not gate.owns_motion():
        gate.own_motion(who)

    def tripped() -> None:
        """Under the vendor's limits: the vendor's motion control read once (a cached topic), ContactTrip if it
        stopped the arm (vendor_safety.TripWatch). Call with the GDK lock held."""
        if watch is not None and (t := watch.check()) is not None:
            raise ContactTrip(t)

    def head_run(sync: bool) -> None:
        """The head's moves in order; `sync`: each starts when the arm stream reaches its segment's first tick."""
        try:
            for mv in moves:
                while sync and prog.k < mv.k0 and not stop.is_set():
                    stop.wait(plan.dt)
                if stop.is_set():
                    return
                _wait_open(gate, prog, stop)
                if not sync:  # the head alone: the hold is asked here (with an arm, the arm's servo asks it)
                    reflex_hold(robot)
                    prog.k = mv.k0
                    prog.state = "moving"
                    prog.tell()
                head.move(mv.target, mv.peak, mv.est_s)
                rec["moved"] = True
                if watch is not None:
                    with gdk_lock:
                        tripped()
                if not sync:
                    prog.k = mv.k1
                    recorder.sample(mv.k1, force=True)
        except BaseException as e:  # noqa: BLE001 -- handed to the main thread, which ends the play
            head_err.append(e)

    try:
        try:  # (under the vendor's limits: whatever ends the stream, a trip read after it is the reason: ContactTrip)
            if lend_torso:  # TORSO_LEND
                robot.torso = True
                log(f"[gesture] {plan.gesture}: torso streaming on for this gesture (robot_play.yaml torso: true)")
            if moves or hs:
                gate.head_moving(who, time.time() + head_bound + plan.duration_s)
            prog.state = "moving"
            prog.tell(force=True)
            if arm_moves and stream:
                names = [plan.names[k] for k in stream]
                rows = plan.q[:, stream]
                if hasattr(robot, "set_tube"):
                    tube = {"names": names, "q": tube_rows(rows).tolist(), "const": {}}
                    robot.set_tube(tube, **({"rad": float(cfg["tube_rad"])} if cfg.get("tube_rad") else {}))
                th = threading.Thread(target=head_run, args=(True,), daemon=True, name="gesture-head") if moves else None
                if th is not None:
                    th.start()
                try:
                    for k in ticks(plan, hold, rec, cut, layer):  # (a hold streams its still row: the trip is read every tick)
                        if head_err:
                            raise head_err[0]
                        if why := asked_to_stop() or asked_to_leave():
                            brake_now(why)
                        with gdk_lock:  # GDK_LOCK_NOTE
                            robot.servo(names, rows[k].tolist())
                            if hs is not None:  # the head's row of the same tick, from this same thread
                                hs.send(k)
                            tripped()
                        rec["moved"] = True
                        streamed(k)
                        prog.k = k
                        prog.state = "moving"
                        recorder.sample(k)
                        prog.tell()
                    with gdk_lock:
                        robot.end_servo()
                    if th is not None:  # the head's last moves (it may trail the arm: its vendor moves are slower)
                        th.join(timeout=head_bound + float(cfg["head_move_lead_s"]))
                        if th.is_alive():
                            raise HeadNotThere("the head's moves did not end in their time")
                    if head_err:
                        raise head_err[0]
                finally:
                    stop.set()
                    if hasattr(robot, "set_tube"):
                        robot.set_tube(None)
            elif hs is not None:  # the head alone, streamed on the plan's clock: the gate and the dead-man every tick
                clock = {"next": time.monotonic()}

                def pace() -> None:
                    """The plan's clock, with the gate and the dead-man every tick (as the arm's servo has them)."""
                    _wait_open(gate, prog, stop)
                    if dm := gate.deadman():
                        raise gate.MotionStopped(dm)
                    now = time.monotonic()
                    if now < clock["next"]:
                        time.sleep(clock["next"] - now)
                    clock["next"] = max(clock["next"] + plan.dt, time.monotonic() - plan.dt)  # after a PAUSE: no catch up

                for k in ticks(plan, hold, rec, cut, layer):
                    if why := asked_to_stop() or asked_to_leave():  # a stop word brakes a nod as it brakes an arm
                        brake_now(why, pace)
                    pace()
                    if acc is None:
                        reflex_hold(robot)  # (no brake possible: holds at once, as the arm's servo does)
                    hs.send(k)
                    tripped()
                    rec["moved"] = True
                    streamed(k)
                    prog.k = k
                    prog.state = "moving"
                    recorder.sample(k)
                    prog.tell()
            elif moves:  # the head alone: its moves in this thread, a sampler beside them
                alive = threading.Event()

                def sampler() -> None:
                    while not alive.is_set():
                        recorder.sample(prog.k)
                        time.sleep(recorder.every)

                st = threading.Thread(target=sampler, daemon=True, name="gesture-sampler")
                st.start()
                try:
                    head_run(False)
                finally:
                    alive.set()
                    st.join(timeout=1.0)
                if head_err:
                    raise head_err[0]
        except ContactTrip:
            raise
        except BaseException as e:
            if watch is not None:
                try:
                    tripped()
                except ContactTrip as ct:
                    raise ct from e
                except Exception as swx:  # noqa: BLE001 -- unread: the original reason stands
                    swallowed("gesture: contact-trip read after a failed play", swx)
            raise
        prog.k = len(plan.q) - 1
        if (pre := rec.get("preempted")) is not None:
            prog.k = max(0, int(pre["at_row"]) - 1)
        recorder.sample(prog.k, force=True)
        prog.state = "done"
        prog.tell(force=True)
        out = done(True, f"played {plan.gesture} ({plan.duration_s:.1f} s planned, {time.time() - t_start:.1f} s)"
                   + (f"; handed over at the join at {pre['t_plan']:.2f} s" if pre is not None else ""))
    except ContactTrip as e:  # the vendor's contact detection stopped the arm: our gate to STOP (latched), a person looks
        try:
            gate.stop(f"contact: {e}"[:200])
        except Exception as swx:  # noqa: BLE001 -- the record still says it
            swallowed("gesture: latch STOP after a contact trip", swx, every_s=0, error=True)
        rec["contact"] = e.trip
        prog.state = "stopped"
        prog.tell(force=True)
        out = done(False, str(e), fatal=True, kind="contact")
        try:
            with gdk_lock:
                if hasattr(robot, "release"):
                    robot.release()  # (as RealG2 on a STOP: the stream ends, the mover lock goes; nothing restarts)
                else:
                    robot.end_servo()
        except Exception as swx:  # noqa: BLE001
            swallowed("gesture: release the arm after a contact trip", swx, every_s=0)
    except gate.MotionStopped as e:  # STOP, a lost dead-man (the gate latches STOP), another mover
        prog.state = "stopped"
        prog.tell(force=True)
        kind = "deadman" if "heartbeat" in str(e) or "dead-man" in str(e) else "stop"
        out = done(False, f"stopped: {e}", fatal=False, kind=kind)
    except Interrupted as e:  # the session's reflex hook held the arm (a change of mind): it holds where it is
        prog.state = "stopped"
        prog.tell(force=True)
        out = done(False, f"interrupted: {e}", fatal=False, kind="interrupted")
    except SafetyViolation as e:  # a check refused a tick: the arm holds; a person looks
        prog.state = "refused"
        prog.tell(force=True)
        out = done(False, f"refused by the robot's safety check: {e}", fatal=True, kind="safety")
    except HeadNotThere as e:
        prog.state = "refused"
        prog.tell(force=True)
        out = done(False, str(e), fatal=True, kind="head")
    except Exception as e:  # noqa: BLE001 -- anything else: we do not understand it, the gate stays STOPPED
        prog.state = "error"
        prog.tell(force=True)
        out = done(False, f"{type(e).__name__}: {e}"[:300], fatal=True, kind="error")
    finally:
        stop.set()
        if lend_torso:  # TORSO_LEND: back as the RealG2's maker set it
            robot.torso = torso_was
        if moves or hs:
            gate.head_still()
        try:
            with gdk_lock:
                robot.end_servo()
        except Exception as swx:  # noqa: BLE001
            swallowed("gesture: end_servo", swx)
        if vendor:
            try:
                robot.use_vendor_limits(None)  # (the session's own caps again for whatever moves next)
            except Exception as swx:  # noqa: BLE001
                swallowed("gesture: back to the session caps (use_vendor_limits)", swx, every_s=0)
    out["tracking"] = recorder.summary(parts)
    out["frames"] = recorder.frames()
    if hasattr(robot, "receipt_now"):
        try:
            out["receipt"] = robot.receipt_now()
        except Exception as e:  # noqa: BLE001
            out["receipt"] = {"error": f"{type(e).__name__}: {e}"}
    log(f"[gesture] {plan.gesture}: {out['why']}")
    return out


# --- the console's player ($ROPLAY_SKILL_CMD) -----------------------------------------------------------------------------
def progress_file() -> str:
    from roplay.runtime.g2 import motion_gate

    return os.path.join(motion_gate.DIR, PROGRESS_FILE)  # (the gate's directory, as every process resolves it)


def _write_progress(d: Dict[str, Any]) -> None:
    p = progress_file()
    tmp = f"{p}.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(d, f)
    os.replace(tmp, p)


def _scene_of(rec: Dict[str, Any]):
    """The scene the rehearsal ran in, for RealG2's mirror (its link-point check and the arm's model)."""
    from roplay.factory.bench import catalog
    from roplay.factory.bench.run import with_obstacles
    from roplay.factory.bench.spec import DETECTED, RunSpec
    from roplay.factory.gesture import worlds as W
    from roplay.sim.tabletop import to_scene

    spec = RunSpec.model_validate(rec["spec"])
    meas = catalog.load_look(rec.get("data"), spec.look)[0] if spec.scene == DETECTED else W.table_meas(spec.scene, spec.seed)
    return to_scene(with_obstacles(meas, spec))


def file_digest_of(path: str) -> Optional[str]:
    """A manifest file's bytes, hashed as the bench's catalog does (roplay.factory.bench.catalog._row)."""
    import hashlib

    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
    except OSError:
        return None


def result(**kw: Any) -> None:
    print("RESULT " + json.dumps(kw, default=str), flush=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 3:
        print(__doc__)
        return 2
    manifest, skill, record = argv
    cfg = load_config()
    try:
        rec = json.loads(Path(record).read_text())
    except (OSError, ValueError) as e:
        result(ok=False, why=f"no rehearsal record: {e}", fatal=False)
        return 1
    from roplay.embodiment.profile import load_profile
    from roplay.factory.planner.skill import PROFILE

    P = load_profile(PROFILE)
    try:
        plan = plan_from_record(rec, P)
    except PlayRefused as e:
        result(ok=False, why=str(e), fatal=False)
        return 1
    if file_digest_of(manifest) != rec.get("digest"):
        result(ok=False, why="the skill's manifest changed since the rehearsal: rehearse again", fatal=False)
        return 1
    if bad := check_rehearsal(rec.get("result") or {}, rec.get("rehearsed_at"), plan, cfg):
        result(ok=False, why="refused before moving: " + bad[0], fatal=False)
        return 1
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    from g2common import gdk  # noqa: E402  (the vendor GDK: only on the Thor)
    from real_g2 import RealG2  # noqa: E402

    out: Dict[str, Any] = {}
    with gdk() as g:
        try:
            robot = RealG2(g.Robot(), _scene_of(rec), torso=bool(cfg.get("torso")), log=print)
        except Exception as e:  # noqa: BLE001 -- no dead-man, another mover, unhealthy: nothing moved
            result(ok=False, why=f"the robot could not be readied: {type(e).__name__}: {e}"[:300], fatal=False)
            return 1
        try:
            out = play(robot, plan, cfg, on_progress=_write_progress, use=use_for_play(robot, cfg))
            try:
                out["receipt"] = robot.receipt()
            except Exception as e:  # noqa: BLE001
                out["receipt_error"] = f"{type(e).__name__}: {e}"
        finally:
            robot.release()
        out.update(skill=skill, spec=rec.get("spec"), key=rec.get("key"))
        path = write_record(out, cfg)
        result(ok=out["ok"], why=out["why"], fatal=out.get("fatal", False), record=path, speed=out["speed"],
               tracking=out.get("tracking"), abort=out.get("abort"), start=out.get("start"))
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
