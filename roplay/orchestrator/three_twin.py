"""Demo 1's bar in the twin: three different items in a row into the bin, from one voice request.

The voice session's real-arm code runs on twin hardware, as on robot day but without the robot:
`TableLive` + `RealG2` (over a GDK whose calls a `SimRobot` answers: the physics is the world, as in
tests/test_voice_real_on_twin.py) + `RehearsedSkills` (every pick rehearsed in a fresh twin of the
look first) + `TwinEyes` (the eyes' own geometry and find on a render of the hardware twin's table).
The brain gets the request "put the cube, the can and the sock roll in the bin"; its decider is an ideal
one (writes the order down, then fetches each item, a failed one after the others, `--fetches`: no LLM here).

Per item, the stages a person waits through:
    look      the fresh eyes look (wall s: TwinEyes here; SAM 3 on the Thor takes longer)
    rehearse  the twin rehearsal of the pick and the drop (wall s, this machine)
    motion    the arm moving: the servo ticks RealG2 streamed (100 Hz): what the real arm takes, tick for tick
    check     the drop check (wall s: here a render; on the Thor a capture_view frame)
and whether it really went in (the hardware twin's truth), and what the robot said about it.

    python -m roplay.orchestrator.three_twin --mode after --seeds 0 1 2 --out results/demo1_three
    python -m roplay.orchestrator.three_twin --mode before ...   # the 12-06 g2-runtime behaviour:
        # one fetch per brain call, back to the start pose after each drop, no drop check

Scenes: the real table and bin of a robot-day look (`--table`: demo_table = live15 12-01, cube_right =
12-05 16:41) with the robot's own start pose, three items from the catalogue (cube, can, sock roll at
their measured sizes) placed in the right arm's reach by the seed.

    python -m roplay.orchestrator.three_twin ... --twin-cap 0.75   # TWIN-ONLY joint-speed cap (rad/s)

`--twin-cap` is a what-if for the twin, never a robot setting: this process (the bench) swaps the cap in
the profiles it loads and in the g2common.Servo it imported (`twin_cap`), so the rehearsal, the RealG2
mirror and the hardware twin all run at it; configs/robots/*.yaml keep 0.3 and nothing on the robot's path
reads this flag. The acceleration/jerk limits (configs/motion_timing.yaml), gates, tube and checks are
unchanged. Results carry `twin_cap_rad_s` and the per-tick commanded/measured speed and acceleration
(`speed`), so what bound the arm's time can be read off.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
G2 = ROOT / "roplay" / "runtime" / "g2"
TABLES = {  # a robot-day table + bin, and the start pose the robot had there
    "demo_table": (ROOT / "data/robot/a4/demo_table.yaml", ROOT / "data/robot/a4/voice_1533/start_joints.json"),
    "cube_right": (ROOT / "data/robot/a1/cube_right_1641/scene.yaml",
                   ROOT / "data/robot/a1/cube_right_1641/start_joints.json"),
}
ITEMS = ("cube", "can", "sock roll")
# the optimistic bench's tables (cube_right / demo_table seeds 0-4) as drawn on 12-06: the cap sweep, the refusals
# and reach-anywhere results are on these. Drawn again today, demo_table 1 comes out another table (the 12-07
# rehearsal-speed run's "7/10" was that table, not a regression: docs/research/dress_rehearsal_1208.md)
KEPT_SCENES = ROOT / "data" / "bench" / "three_twin_scenes_1206"
REACH = ((0.58, 0.80), (-0.26, 0.16))  # x, y (m, robot frame): where the right arm picks from at these tables
GAP = 0.10  # m between the items' sides (room for the fingers and the arm: the demo's items stand apart)


STREAM_GAP_S = 0.05  # s (wall): GDK motion calls closer than this are one stream (the robot's time, not this Mac's)


class SimGDK:
    """The vendor GDK's calls answered by a SimRobot (tests/test_a1._SimGDK, kept here for the bench).

    The robot's clock (`robot_t`): this bench's wall time, except while the arm streams -- there the twin's time.
    Consecutive motion calls (servo ticks, gripper commands, waits) less than STREAM_GAP_S of wall apart count their
    simulated time instead of the wall time between them (the hardware twin runs faster or slower than the robot would);
    a longer gap is work before the motion (planning, a look, a rehearsal) and counts as the wall time it took. `armed`:
    a label whose first motion (servo tick or gripper command) is stamped in `first` as (wall, robot_t)."""

    def __init__(self, sim, record: bool = False):
        self.sim = sim
        self.ticks: Optional[List] = [] if record else None  # (t, names, commanded, measured) per servo tick
        self.slept = 0.0  # s of sleeps (waits with no servo stream: gripper close, settling)
        self.t0 = time.time()
        self.r_off = 0.0
        self._last_w: Optional[float] = None
        self.armed: Optional[str] = None
        self.first: Dict[str, tuple] = {}
        # the phase budget's raw record (phase_budget): per servo tick its robot time, per wait (robot time, s),
        # per gripper command its robot time; `word()` names the item being fetched (the bench sets it)
        self.tick_rt: List[tuple] = []  # (robot_t, word)
        self.waits: List[tuple] = []  # (robot_t at start, s, word)
        self.grips: List[tuple] = []  # (robot_t, word)
        self.word = lambda: None

    def robot_t(self, w: Optional[float] = None) -> float:
        """The robot's time (s since t0) at wall time `w` (now): wall, with the arm's streams at the twin's time."""
        return (time.time() if w is None else w) - self.t0 + self.r_off

    def _motion(self, sim_dt: float, moving: bool) -> None:
        w = time.time()
        if self._last_w is not None and w - self._last_w < STREAM_GAP_S:
            self.r_off += sim_dt - (w - self._last_w)
        else:
            self.r_off += sim_dt
        self._last_w = w
        if moving and self.armed is not None:
            self.first[self.armed] = (w, self.robot_t(w))
            self.armed = None

    def sleep(self, dt):
        if dt > 0:
            self.slept += dt
            self.waits.append((self.robot_t(), float(dt), self.word()))
            s0 = self.sim.now()
            if self.sim._last_servo_t is not None:
                self.sim.end_servo()
            self.sim.advance(dt)
            self._motion(self.sim.now() - s0, False)

    def get_joint_states(self):
        names = list(self.sim.profile.joints)
        return {"states": [{"name": n, "position": v, "error_code": 0}
                           for n, v in zip(names, self.sim.joint_positions(names))]}

    def get_joint_limits(self):
        from g2math import LIMIT_MARGIN

        return {n: {"min": self.sim.profile.safe_range(n)[0] - LIMIT_MARGIN,
                    "max": self.sim.profile.safe_range(n)[1] + LIMIT_MARGIN} for n in self.sim.profile.joints}

    def joint_servo_control(self, req):
        gap = self.sim.profile.control.watchdog_gap_s
        s0 = self.sim.now()
        if self.sim._last_servo_t is not None and self.sim.now() - self.sim._last_servo_t > gap:
            self.sim.end_servo()
        self.sim.servo(list(req.joint_names), list(req.joint_positions))
        last = self.__dict__.setdefault("_last_cmd", {})
        cmd = dict(zip(req.joint_names, (float(v) for v in req.joint_positions)))
        if last:  # a tick that commands a new position (not a hold where the arm stands)
            moving = any(abs(v - last.get(n, v)) > 1e-6 for n, v in cmd.items())
        else:
            names = list(cmd)
            moving = any(abs(v - m) > 1e-3 for v, m in zip(cmd.values(), self.sim.joint_positions(names)))
        last.update(cmd)
        self._motion(self.sim.now() - s0, moving)
        if self.ticks is not None:
            names = tuple(req.joint_names)
            self.ticks.append((self.sim.now(), names, list(req.joint_positions), self.sim.joint_positions(names)))
            self.tick_rt.append((self.robot_t(), self.word()))
        return 0

    def get_motion_control_status(self):
        return types.SimpleNamespace(error_code=0, error_msg="")

    def get_whole_body_status(self):
        return {}

    def move_end_effector_joint(self, pos, vel, group):
        self.sim.command_end_effector(group, list(pos))
        self.grips.append((self.robot_t(), self.word()))
        self._motion(0.0, True)

    def get_end_state(self):
        return {f"{n.split('_')[0]}_end_state": {"end_states": [
            {"position": self.sim.end_effector_state(n).position[0], "effort": 0.0, "err_code": 0}]}
            for n in self.sim.profile.end_effectors}


def _firm():
    from roplay.sim import g2_model

    return g2_model.GripContact(pad_mu=1.5, pad_torsion=0.02, grip_torque_nm=6.0, item_pairs=False)


FIRM = _firm()  # the pre-12-05 firm grip contact (plumbing, not grip realism: tests/test_a1 uses it)
_REACH_CACHE: Dict = {}


def _reaches(base, it, joints, others=()) -> bool:
    """Can the right arm pick `it` (with `others` on the table) and drop it in the bin from the start pose? A
    twin rehearsal with the firm contact (reach and clearance, not grip realism), stopped at its first violation."""
    from roplay.sim import g2_model
    from roplay.sim.rehearse import rehearse

    key = (base.table.near_x,) + tuple((o.kind, round(o.x, 3), round(o.y, 3), round(o.yaw, 2)) for o in (it,) + tuple(others))
    if key not in _REACH_CACHE:
        old = g2_model._grip
        g2_model._grip = FIRM
        try:
            out = rehearse(base.model_copy(update={"items": [it] + list(others)}), it.name, joints, arms=["right"],
                           draws=(), merge_lift=False, prior=False, stop_early=True)
            _REACH_CACHE[key] = bool(out.get("ok"))
        except Exception:  # noqa: BLE001
            _REACH_CACHE[key] = False
        finally:
            g2_model._grip = old
    return _REACH_CACHE[key]


def _first_pick_seen(meas, joints) -> bool:
    """With all three on the table, does each one's rehearsal pass on the eyes' own look (TwinEyes: what the
    camera sees, the space behind things unseen and kept out), firm contact? A table a person would set up."""
    import tempfile

    from roplay.runtime.g2.eyes_look import TwinEyes
    from roplay.sim import g2_model
    from roplay.sim.rehearse import rehearse
    from roplay.sim.tabletop import load

    eyes = TwinEyes(lambda: meas, out=tempfile.mkdtemp(prefix="three_scene_"))
    old = g2_model._grip
    g2_model._grip = FIRM
    try:
        for kind in ITEMS:
            res = eyes.look(f"the {kind}")
            if not res.ok:
                return False
            out = rehearse(load(res.scene), res.chosen, joints, arms=["right"], draws=(), merge_lift=False,
                           prior=False, stop_early=True)
            if not out.get("ok"):
                return False
    except Exception:  # noqa: BLE001
        return False
    finally:
        g2_model._grip = old
    return True


def scene(table: str, seed: int, tries: int = 40, layouts: int = 20):
    """(TabletopMeas, start joints): the table's real table + bin, three catalogue items placed by `seed`,
    each one where the arm reaches it alone from the start pose (`_reaches`), apart from the others by GAP, and
    the layout kept only if each one also rehearses on the eyes' look with the other two there
    (`_first_pick_seen`): a table a person would set up for the demo."""
    from roplay.sim.tabletop import KINDS, ItemMeas, _radius, load

    path, jpath = TABLES[table]
    base = load(path).model_copy(update={"items": [], "obstacles": [], "views": []})
    joints = json.loads(Path(jpath).read_text())
    rng = np.random.default_rng(1000 + seed)
    colours = {"cube": [0.95, 0.95, 0.95, 1], "can": [0.85, 0.1, 0.1, 1], "sock roll": [0.2, 0.6, 0.6, 1]}
    items: List = []
    for _ in range(layouts):  # until each one can be picked with the other two still there (the first pick's table)
        items = []
        for kind in ITEMS:
            shape, dims, mass = KINDS[kind]
            for _ in range(tries):
                x, y = float(rng.uniform(*REACH[0])), float(rng.uniform(*REACH[1]))
                it = ItemMeas(name=f"{kind.replace(' ', '_')}_0", kind=kind, shape=shape, dims=list(dims), x=x, y=y,
                              yaw=float(rng.uniform(-0.6, 0.6)) if shape == "box" else 0.0, mass=mass, rgba=colours[kind])
                if any(math.hypot(x - o.x, y - o.y) < _radius(it) + _radius(o) + GAP for o in items):
                    continue
                if _reaches(base, it, joints):
                    items.append(it)
                    break
        if len(items) == len(ITEMS) and _first_pick_seen(base.model_copy(update={"items": items}), joints):
            break
    return base.model_copy(update={"items": items}), joints


def _modules(tmp: str):
    """real_g2 & co. over a stand-in vendor GDK module (as the tests load them)."""
    fake = types.ModuleType("agibot_gdk")
    fake.JointServoControlReq = lambda: types.SimpleNamespace()
    sys.modules["agibot_gdk"] = fake
    if str(G2) not in sys.path:
        sys.path.insert(0, str(G2))
    os.environ.setdefault("ROPLAY_NO_DEADMAN", "1")
    import g2common
    import motion_gate
    import real_g2

    # Keep motion records and freshness checks on this twin's private gate.
    motion_gate.DIR = tmp
    os.environ["ROPLAY_GATE_DIR"] = tmp
    return g2common, motion_gate, real_g2


_TWIN_CAP0: Dict = {}


KEEP = "keep"  # twin_cap's link: leave NEAR's link-point limit as the cap rule has it


def twin_cap(cap: Optional[float], accel: Optional[float] = None, link=KEEP) -> None:
    """TWIN-ONLY what-if: every profile this process loads from now on gets `cap` (rad/s) as its joint-speed
    cap, and the g2common.Servo this process imported clamps to it; None puts the files' cap back. The
    rehearsal, the RealG2 mirror and the hardware twin of this bench then all run at it (the robot profile
    files are not touched, and the robot's own processes never call this). Timing's accel/jerk limits,
    the gates and the tube stay as configured. A cap above the file's also drops NEAR's link-point limit
    (speed_caps.near_link_speed_m_s): the what-if is a faster arm, as RallyTwin's vel_override.
    `accel` (rad/s^2, twin-only, cycle-time what-if 12-21): NEAR's acceleration (speed_classes.near_accel_rad_s2)
    and every class's at least that, so the NEAR timing runs at it. `link`: NEAR's link-point limit (m/s; None:
    off) in place of the cap rule's. Both None / KEEP: as before."""
    from roplay.embodiment import profile as P

    orig = _TWIN_CAP0.setdefault("load", P.load_profile)
    now = P.load_profile

    def load_capped(name_or_path, _cap=cap, _acc=accel, _link=link):
        p = orig(name_or_path)
        up = {}
        if _cap is not None:
            _cap = float(_cap)
            up["control"] = p.control.model_copy(update={"max_joint_vel_rad_s": _cap})
            if _cap > p.control.max_joint_vel_rad_s:  # a faster-arm what-if: without NEAR's link-point limit
                up["speed_caps"] = p.speed_caps.model_copy(update={"near_link_speed_m_s": None})  # (as vel_override)
        if _link != KEEP:
            up["speed_caps"] = up.get("speed_caps", p.speed_caps).model_copy(update={"near_link_speed_m_s": _link})
        if _acc is not None and p.speed_classes is not None:
            sc = p.speed_classes
            cls = {n: sc.get(n).model_copy(update={"accel_rad_s2": max(sc.get(n).accel_rad_s2, float(_acc))})
                   for n in ("transit", "approach", "contact")}
            up["speed_classes"] = sc.model_copy(update={"near_accel_rad_s2": float(_acc), **cls})
        return p.model_copy(update=up)

    new = orig if (cap is None and accel is None and link == KEEP) else load_capped
    for m in list(sys.modules.values()):
        try:
            if getattr(m, "load_profile", None) in (orig, now):
                m.load_profile = new
        except Exception:  # noqa: BLE001 -- odd lazy modules: not ours
            continue
    for name, m in list(sys.modules.items()):
        if name.split(".")[-1] == "g2common" and hasattr(m, "Servo"):
            v0 = _TWIN_CAP0.setdefault(("maxvel", name), m.Servo.MAX_VEL)
            m.Servo.MAX_VEL = v0 if cap is None else float(cap)


# the phase budget (cycle time 12-21): an activity name's phase (SimSkills._doing: "<tool>:<phase>:<item>")
PHASES = ("reach", "pre", "grasp", "close", "lift", "carry", "lower", "release", "rise", "retreat", "home")


def _phase_of(what: Optional[str]) -> str:
    if not what:
        return "other"
    parts = str(what).split(":")
    if parts[0] == "go_to":
        return "home"
    p = parts[1] if len(parts) > 1 else parts[0]
    return p if p in PHASES else ("home" if "home" in p else p)


def phase_budget(gdk, acts, spans, timeline, limits, rate: float) -> Dict:
    """Where each item's seconds went, from the request's words to the item in the bin (the robot's time,
    SimGDK.robot_t). Per item word:
    - `motion` per phase (reach, pre, grasp, close, lift, carry, lower, release, rise, retreat, home): servo-tick
      seconds split by what bound the lead joint (`cls`: cap = within 6 % of a class's planned top speed;
      accel = |a| >= 0.25 x the lowest class acceleration; slow = moving below every cap without ramping: the
      callers' TCP / link-point caps; still = a hold inside a stream);
    - `waits` per phase: RealG2's waits with no stream (gripper close / open, settles, holds), s;
    - `compute`: look / rehearse / check spans on the request's critical path (wall s on this Mac), and `gap`:
      the rest of the robot's time not moving or waiting (brain, read-back, hand-offs);
    `acts` = [(robot_t, activity, word)], `spans` = [(kind, word, t0, t1, thread)], `limits` = {class: (vel, acc)}."""
    dt = 1.0 / rate
    tops = [0.95 * v for v, _ in limits.values()]  # (timing.vel_margin: the plans run each class at 0.95 x)
    a_min = min(a for _, a in limits.values())
    # per tick: lead-joint speed and acceleration, the activity in force, the word
    out: Dict[str, Dict] = {}

    def rec(word):
        return out.setdefault(word or "?", {"motion": {}, "waits": {}, "compute": {}, "gripper_cmds": 0})

    ai = 0
    act_now = None
    prev = None
    v_prev = None
    for (t_sim, names, cmd, _meas), (rt, word) in zip(gdk.ticks, gdk.tick_rt):
        while ai < len(acts) and acts[ai][0] <= rt:
            act_now = acts[ai][1]
            ai += 1
        c = np.asarray(cmd, float)
        if prev is not None and prev[0] == names and abs(t_sim - prev[1] - dt) < 0.5 * dt:
            v = np.abs(c - prev[2]) / dt
            a = 0.0 if v_prev is None else float(np.max(np.abs(v - v_prev)) / dt)
        else:
            v, a = np.zeros_like(c), 0.0
        lv = float(v.max()) if v.size else 0.0
        k = "still" if lv < 0.01 else "cap" if any(abs(lv - tp) <= 0.06 * tp for tp in tops) else \
            "accel" if a >= 0.25 * a_min else "slow"
        m = rec(word)["motion"].setdefault(_phase_of(act_now), {"s": 0.0, "cap": 0.0, "accel": 0.0, "slow": 0.0, "still": 0.0})
        m["s"] += dt
        m[k] += dt
        v_prev = v if (prev is not None and prev[0] == names) else None
        prev = (names, t_sim, c)
    ai, act_now = 0, None
    for rt, s, word in gdk.waits:
        while ai < len(acts) and acts[ai][0] <= rt:
            act_now = acts[ai][1]
            ai += 1
        w = rec(word)["waits"]
        w[_phase_of(act_now)] = w.get(_phase_of(act_now), 0.0) + s
    for _, word in gdk.grips:
        rec(word)["gripper_cmds"] += 1
    for kind, word, t0, t1, thread in spans:
        c = rec(word)["compute"]
        key = kind if thread in ("MainThread", None) else f"{kind}_bg"
        c[key] = c.get(key, 0.0) + (t1 - t0)
    for word, r in out.items():
        tl = timeline.get(word) or {}
        r["motion_s"] = sum(m["s"] for m in r["motion"].values())
        r["waits_s"] = sum(r["waits"].values())
        r["compute_s"] = sum(v for k, v in r["compute"].items() if not k.endswith("_bg"))
        for k in ("words_to_first_motion_s", "words_to_in_bin_s", "fetch_to_first_motion_s", "yes_to_first_motion_s"):
            if tl.get(k) is not None:
                r[k] = tl[k]
        if tl.get("in_bin_t") is not None and tl.get("fetch_t") is not None:
            r["fetch_to_in_bin_s"] = round(tl["in_bin_t"] - tl["fetch_t"], 2)
        # round
        r["motion"] = {p: {k: round(v, 2) for k, v in m.items()} for p, m in r["motion"].items()}
        r["waits"] = {p: round(v, 2) for p, v in r["waits"].items()}
        r["compute"] = {p: round(v, 2) for p, v in r["compute"].items()}
        for k in ("motion_s", "waits_s", "compute_s"):
            r[k] = round(r[k], 2)
    return out


def speed_stats(ticks, rate: float, vel_lim: float, acc_lim: float) -> Dict:
    """What the arm's servo ticks were spent on, and the peaks reached. A stream = consecutive ticks on the
    same joints one period apart. Per tick, from the commanded positions: lead-joint speed v (max |dq/dt|)
    and acceleration a (max |d2q/dt2|). Classes: still (v < 0.01 rad/s: holds, settling, waits streamed),
    cruise (v >= 0.9 x the plan's velocity limit), ramp (|a| >= 0.25 x the accel limit: speeding up / slowing
    down), slow (moving below the cap without ramping: callers' TCP / turn caps near the item)."""
    dt = 1.0 / rate
    streams: List[List] = []
    for t in ticks:
        if streams and streams[-1][-1][1] == t[1] and abs(t[0] - streams[-1][-1][0] - dt) < 0.5 * dt:
            streams[-1].append(t)
        else:
            streams.append([t])
    cls = {"still": 0, "cruise": 0, "ramp": 0, "slow": 0}
    vmax = amax = mvmax = 0.0
    a_all: List[float] = []
    for s in streams:
        C = np.array([t[2] for t in s], float)
        M = np.array([t[3] for t in s], float)
        v = np.vstack([np.zeros((1, C.shape[1])), np.diff(C, axis=0) / dt])  # first tick: from rest
        a = np.vstack([np.zeros((1, C.shape[1])), np.diff(v, axis=0) / dt])
        if len(a) > 1:
            a[1] = 0.0  # (the first step's jump from the 'rest' row is not an acceleration)
        lv, la = np.abs(v).max(axis=1), np.abs(a).max(axis=1)
        if len(M) > 1:
            mvmax = max(mvmax, float((np.abs(np.diff(M, axis=0)) / dt).max()))
        vmax, amax = max(vmax, float(lv.max())), max(amax, float(la.max()))
        a_all.extend(la.tolist())
        for vi, ai in zip(lv, la):
            k = "still" if vi < 0.01 else "cruise" if vi >= 0.9 * vel_lim else "ramp" if ai >= 0.25 * acc_lim else "slow"
            cls[k] += 1
    return {"streams": len(streams), "ticks": len(ticks), "secs": {k: round(n * dt, 2) for k, n in cls.items()},
            "peak_cmd_speed_rad_s": round(vmax, 3), "peak_meas_speed_rad_s": round(mvmax, 3),
            "peak_cmd_acc_rad_s2": round(amax, 2),
            "p99_cmd_acc_rad_s2": round(float(np.percentile(a_all, 99)), 2) if a_all else 0.0,
            "vel_limit_rad_s": round(vel_lim, 3), "acc_limit_rad_s2": round(acc_lim, 3)}


def sim_clocks(hw, gdk):
    """`time` stand-ins for g2common and real_g2 that only they see. Patching `g2common.time.sleep` /
    `real_g2.time.sleep` patched the process-wide `time` module: every thread's sleep (the session's 50 ms
    polls, the Servo's pacing) then stepped the hardware twin, which ran ~35x slower than its servo stream
    (0.35 s of physics between 10 ms ticks, measured 12-06) and was stepped from several threads. Here the
    Servo's pacing sleep is a no-op (each servo tick already steps one period), RealG2's own waits (gripper,
    settle, wait()) step the twin, and RealG2's clock is the twin's; everyone else sleeps for real."""
    import time as _t

    def clock(**over):
        m = types.ModuleType("sim_time")
        m.__dict__.update({k: getattr(_t, k) for k in dir(_t) if not k.startswith("__")})
        m.__dict__.update(over)
        return m

    return clock(sleep=lambda s: None), clock(sleep=gdk.sleep, monotonic=hw.now)


def run(table: str, seed: int, mode: str, out_dir: Path, firm: bool = False, log=print,
        cap: Optional[float] = None, legacy_clock: bool = False, fetches: int = 1, realism=None,
        torso: bool = False, readback: bool = False, ready: bool = False, requests: str = "order",
        ready_wait_s: float = 300.0, prelook: bool = False, answer_s: float = 0.0, look_extra_s: float = 0.0,
        accel: Optional[float] = None, link=KEEP) -> Dict:
    """One request of three items on one scene. Returns the per-item stage times and the outcome. `cap`: a
    TWIN-ONLY joint-speed cap (rad/s, `twin_cap`); None = the profile file's. `legacy_clock`: the pre-fix
    clock (`sim_clocks`), to reproduce older results. `fetches`: tries per item (`decide`); 0 = the pre-12-06
    scripted decider (one fetch per item, "Done." at the first one that fails). `realism`: None (this bench, as
    it always was) or a roplay.orchestrator.realistic_twin.Realism: its scene, sensors, eyes and decider in
    place of the ideal ones (the realistic bench; everything else is this run, unchanged). `torso`: the rehearsals
    may lean / turn the torso and RealG2 streams it (RealG2(torso=True)); off = the robot's setting today.
    `readback`: the order is read back and the person answers before anything moves (the live session's
    default; roplay.orchestrator.readback): the realistic bench's simulated person (`realism.answer`), else a
    person who always says "Yes." (this bench's ideal).
    `ready`: ready plans on (roplay.runtime.g2.ready_plans: a look kept fresh and every item rehearsed in the background
    while the session is idle); the person speaks once the loop says every item has a plan (at most `ready_wait_s`:
    an idle robot). `requests`: "order" (one request for all three, as always) or "single" (one request per item, in
    turn, each after the session went idle again -- the background re-plans what is left after each pick).
    `prelook`: the early look for the request's first item starts at its words, as the live voice's prefetch starts it
    (TableLive.prelook; with the read-back on, the pick then rehearses on it while the read-back waits). `answer_s`:
    the person says yes this long after the read-back was asked (the live read-back is said and answered in ~3-5 s;
    0: at once, after its look, as before). `look_extra_s`: every eyes look takes this much longer (a stand-in for the
    Thor's looks, 8-24 s, against TwinEyes' ~1 s). Per item, `yes_to_first_motion_s`: from the yes to its first arm
    motion command (the robot's time).
    Per item (`timeline`): the robot's time (SimGDK.robot_t: this Mac's wall time, the arm's streams at the twin's
    time) from the words of its request to its first motion and to the moment it is in the bin."""
    tmp = tempfile.mkdtemp(prefix="three_twin_")
    os.environ["ROPLAY_DATA"] = tmp
    from roplay.voice import table_live

    table_live.DATA = Path(tmp)
    from roplay.runtime.g2 import pick_place

    pick_place.HOME_FILE = Path(tmp) / "a1" / "last_home.json"
    from roplay.motion import grip_log

    grip_log.robot_log_path = lambda: Path(tmp) / "grips.jsonl"
    kept = out_dir / "scenes" / f"{table}_{seed}{'_realistic' if realism is not None else ''}.json"  # one scene per (table, seed): before and after on the same
    if kept.exists():
        from roplay.sim.tabletop import TabletopMeas

        k = json.loads(kept.read_text())
        meas, start = TabletopMeas.model_validate(k["meas"]), k["start"]
        if realism is not None:
            # the realistic bench's error draws (mishearing, looks, masks) come from the rng its scene draw left
            # behind: draw the scene again (the same one) so a kept scene gets the same draws as a fresh one. Without
            # it every kept scene drew from one default seed: the same word misheard in all 20 runs
            realism.scene(table, seed)
    else:
        meas, start = scene(table, seed) if realism is None else realism.scene(table, seed)
        kept.parent.mkdir(parents=True, exist_ok=True)
        kept.write_text(json.dumps({"meas": meas.model_dump(), "start": start}))
    if firm:  # the firm contact for the whole run (else the default, grip-realism contact)
        from roplay.sim import g2_model

        g2_model._grip = FIRM
    g2common, motion_gate, real_g2 = _modules(tmp)
    twin_cap(cap, accel=accel, link=link)  # (before any profile below is loaded; None restores the file's cap)
    from roplay.orchestrator.decider import Decision, ScriptedDecider
    from roplay.orchestrator.reflex import Ears
    from roplay.orchestrator.table_job import table_brain
    from roplay.runtime.g2.eyes_look import TwinEyes
    from roplay.runtime.g2.rehearsed import RehearsedSkills
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import pose_stds, to_scene
    from roplay.voice.table_live import LiveReflex, TableLive

    hw = SimRobot(scene=to_scene(meas), start_joints=start, sensor_noise=False if realism is None else realism.hw_noise)
    if realism is not None:
        realism.setup_hw(hw, meas, seed)
    words = ITEMS if realism is None else realism.words(meas)
    gdk = SimGDK(hw, record=True)
    if legacy_clock:  # (before 12-06 evening: the process-wide time.sleep advanced the hardware twin)
        g2common.time.sleep = lambda s: None
        real_g2.time.sleep = gdk.sleep
    else:
        g2common.time, real_g2.time = sim_clocks(hw, gdk)
    robot = real_g2.RealG2(gdk, to_scene(meas.model_copy(update={"items": []})), log=lambda s: None, torso=torso)
    sk = RehearsedSkills(robot, stationary=True, allow_torso=torso, arms=["right"])
    sk.pose_std = pose_stds(meas)
    names = robot.arm_joints
    home = dict(zip(names, robot.joint_positions(names), strict=True))
    sk.rest = dict(home)
    after = mode == "after"
    sk.home_pose = dict(home) if after else None
    sk.use_ready = after

    stats: Dict[str, Dict] = {}
    cur: Dict = {}
    gdk.word = lambda: cur.get("word")
    acts: List[tuple] = []  # (robot_t, activity, word): SimSkills._doing's records (the phase budget)
    spans: List[tuple] = []  # (kind, word, robot_t0, robot_t1, thread): look / rehearse / check
    _rec0 = robot._record

    def _rec(kind, **data):
        if kind == "activity":
            acts.append((gdk.robot_t(), str(data.get("what")), cur.get("word")))
        return _rec0(kind, **data)

    robot._record = _rec

    def _span(kind, word, t0):
        import threading as _th

        spans.append((kind, word, t0, gdk.robot_t(), _th.current_thread().name))

    def item_rec():
        return stats.setdefault(cur.get("word", "?"), {"look_s": 0.0, "rehearse_s": 0.0, "motion_s": 0.0, "check_s": 0.0,
                                                       "looks": 0, "rehearsals": 0, "picks": 0, "drops": 0})

    reh0 = sk.rehearse_pick

    def rehearse_pick(item, avoid=()):
        t0 = time.time()
        r0, w0 = gdk.robot_t(), cur.get("word")
        got = None
        try:
            got = reh0(item, avoid)
            return got
        finally:
            _span("rehearse", w0, r0)
            rr = item_rec()
            rr["rehearse_s"] += time.time() - t0
            rr["rehearsals"] += 1
            if got is not None and isinstance(got[2], dict) and got[2].get("ready_plan"):
                rr["ready_used"] = rr.get("ready_used", 0) + 1

    sk.rehearse_pick = rehearse_pick

    def truth_world():
        """The hardware twin's table as it is (items standing on it), for the twin eyes."""
        items = []
        h = meas.table.height
        for it in meas.items:
            p = hw.d.body(it.name).xpos
            hz = it.dims[1] if it.shape == "cylinder" else it.dims[2]
            if abs(float(p[2]) - (h + hz / 2)) > 0.03:
                continue
            yaw = it.yaw
            if it.shape == "box":
                R = hw.d.body(it.name).xmat.reshape(3, 3)
                yaw = float(math.atan2(R[1, 0], R[0, 0]))
            items.append(it.model_copy(update={"x": float(p[0]), "y": float(p[1]), "yaw": yaw}))
        return meas.model_copy(update={"items": items})

    eyes = TwinEyes(truth_world, out=str(Path(tmp) / "eyes")) if realism is None else \
        realism.eyes(truth_world, str(Path(tmp) / "eyes"))
    look0 = eyes.look

    def look(phrase, **kw):  # (kw: a closer look's aim / frames / bound, roplay.runtime.g2.closer_look)
        t0 = time.time()
        r0, w0 = gdk.robot_t(), cur.get("word")
        try:
            if look_extra_s > 0:
                time.sleep(look_extra_s)
            return look0(phrase, **kw)
        finally:
            import threading as _th

            _span("look", w0, r0)
            if _th.current_thread().name != "ready-plans":  # (the background's own: in the ready summary)
                rr = item_rec()
                rr["look_s"] += time.time() - t0
                rr["looks"] += 1

    eyes.look = look
    said: List[str] = []
    fetched: Dict[str, int] = {}
    tries: List[str] = []  # the words fetched, in order
    tbref: Dict = {}

    def decide(msgs):
        # as a person (or the LLM) would: each item of the order, in order; one that didn't come goes after the
        # others (not "Done." at the first failure). An item counts as tried once a fetch of it ran (the brain's
        # own, or the voice queue's: the queue already skips a failed item and goes on), and gets `fetches` in all
        tb = tbref["tb"]
        if not tb.world.order.items:
            return Decision("Sure.", "order", {"items": ", ".join(words)})
        if fetches <= 0:  # (the old decider: stops at the first fetch that fails)
            todo = tb.todo()
            word = todo[len("fetch "):].split(" (then")[0].strip() if todo.startswith("fetch ") else None
            if word and fetched.get(word, 0) < 1:
                fetched[word] = 1
                tries.append(word)
                return Decision("", "fetch", {"item": word})
            return Decision("Done.")
        if tb.todo().startswith("fetch "):
            ran: Dict[str, int] = {}
            for rc in tb.log:
                if rc.tool == "fetch" and rc.status != "refused":
                    w = tb._menu_word(str((rc.args or {}).get("item", ""))) or ""
                    ran[w] = ran.get(w, 0) + 1
            for rnd in range(fetches):
                word = next((w for w in tb._missing() if ran.get(w, 0) <= rnd), None)
                if word is not None:
                    tries.append(word)
                    return Decision("", "fetch", {"item": word})
        return Decision("Done.")

    single = {"word": None, "ordered": False, "fetched": 0}  # requests="single": the request being served

    def decide_single(msgs):
        # one request per item: write that item down, then fetch it (`fetches` tries at most), then "Done."
        tb = tbref["tb"]
        w = single["word"]
        if w is not None and not single["ordered"]:
            single["ordered"] = True
            return Decision("Sure.", "order", {"items": w})
        if w is not None and w in tb._missing() and single["fetched"] < max(1, fetches):
            single["fetched"] += 1
            tries.append(w)
            return Decision("", "fetch", {"item": w})
        return Decision("Done.")

    dec = decide_single if requests == "single" else decide
    brain = table_brain(meas.model_copy(update={"items": []}), "rookie", sk, ScriptedDecider(dec if realism is None else realism.decider(dec, words)), Ears(),
                        readback=readback)
    tbref["tb"] = brain.tb
    reflex = LiveReflex()
    robot.reflex = reflex
    t = TableLive(brain, sk, robot, reflex, meas, True, home, str(Path(tmp) / "start_scene.yaml"))
    if after:
        def frame():
            from roplay.perception.drop_check import Frame

            js = list(hw.profile.joints)
            try:
                img = np.asarray(hw.camera_frame("head_depth").image).copy()
                if realism is not None:
                    img = realism.drop_check_depth(hw, img)
                return Frame(img,
                             dict(zip(js, hw.joint_positions(js), strict=True)), time.time())
            finally:
                hw.cameras.close()  # (in this thread: see TableLive.twin_frame)

        t.capture = frame
        _chk0 = t._checked

        def _checked(*a, **k):
            r0, w0 = gdk.robot_t(), cur.get("word")
            try:
                return _chk0(*a, **k)
            finally:
                _span("check", w0, r0)

        t._checked = _checked
        t.wrap_drop_check()
    t.queue = after
    t._use_eyes(eyes)
    brain.progress = lambda line: said.append(line)
    # per-item motion time: the hardware twin's clock across the arm's pick and drop
    for name in ("pick", "discard"):
        f0 = getattr(sk, name)

        def timed(obj, *a, _f0=f0, _name=name, **k):
            n0 = len(robot.late)  # servo ticks streamed (100 Hz): the time the real arm moves
            try:
                return _f0(obj, *a, **k)
            finally:
                rr = item_rec()
                rr["motion_s"] += (len(robot.late) - n0) / hw.profile.control.joint_servo_rate_hz
                rr["picks" if _name == "pick" else "drops"] += 1
                if _name == "discard":  # what is in the bin now, by the hardware twin's truth: when each went in
                    for it in meas.items:
                        if it.name not in in_bin_at and it.name not in in_bin0 and _in_bin(hw, meas, it):
                            in_bin_at[it.name] = round(gdk.robot_t(), 2)

        setattr(sk, name, timed)
    one = "_fetch_one" if hasattr(t, "_fetch_one") else "_eyes_fetch"  # (the 12-06 code: one fetch per brain call)
    want0 = getattr(t, one)
    timeline: Dict[str, Dict] = {}  # per item word: the robot's times (SimGDK.robot_t) of its request, fetch, motion

    def fetch_one(args):
        cur["word"] = str(args.get("item", ""))
        tl = timeline.setdefault(cur["word"], {"request_t": req_at.get("t")})
        if "fetch_t" not in tl:  # (its first fetch: a retry's motion isn't its first)
            tl["fetch_t"] = round(gdk.robot_t(), 2)
            gdk.armed = cur["word"]
        return want0(args)

    setattr(t, one, fetch_one)
    in_bin0 = {it.name for it in meas.items if _in_bin(hw, meas, it)}
    in_bin_at: Dict[str, float] = {}
    req_at: Dict[str, float] = {}
    idle_waits: List[Dict] = []
    if ready:
        why_not = t.start_ready()
        if why_not:
            raise RuntimeError(f"ready plans can't run here: {why_not}")

    def idle_until_ready(label: str) -> None:
        """An idle robot until the background loop has a plan for every item (or ready_wait_s)."""
        if t.ready is None:
            return
        w0 = time.time()
        time.sleep(0.5)  # (the loop notices what the last request changed)
        # (a request of one item ends at the start pose: those plans are all it can use; an order: every ending)
        got = t.ready.wait_ready(ready_wait_s, endings=(False,) if requests == "single" else None)
        idle_waits.append({"before": label, "waited_s": round(time.time() - w0, 1), "ready": bool(got),
                           "plans": {k: v.get("ok") for k, v in t.ready.summary()["plans"].items()}})

    def answer_readback(turn, request):
        rb = brain.tb.readback
        for _ in range(8):  # the person answers the read-back (8 answers at most), then the confirmed order runs
            if rb is None:
                break
            if rb.pending is not None:
                p = rb.pending
                if answer_s > 0:  # the person answers this long after the read-back (the yes waits for its look itself)
                    time.sleep(max(0.0, answer_s - (rb.clock() - p.t)))
                elif p.check is not None:  # the read-back's look runs while the line is said and answered (~3-5 s
                    p.check.join(60)  # on the robot); this bench's person answers at once: let it finish first
                ans = realism.answer(p.said, p) if realism is not None and hasattr(realism, "answer") else "Yes."
                dialogue.append({"robot": p.said, "person": ans})
                answers.append(round(gdk.robot_t(), 2))
                turn = brain.hear(ans)
                dialogue[-1]["verdict"] = turn.readback
            elif turn.readback in ("give_up", "no") and realism is not None and hasattr(realism, "again"):
                dialogue.append({"robot": "", "person": request, "verdict": "again"})
                realism.again()
                turn = brain.hear(request)
            else:
                break
        return turn

    err = None
    dialogue: List[Dict] = []
    answers: List[float] = []  # the robot's time of each answer to a read-back
    request = "Put the cube, the can and the sock roll in the bin, please." if realism is None else realism.request(words)
    idle_until_ready("the request" if requests != "single" else f"the {words[0]}")
    t0, s0 = time.time(), len(robot.late)
    gdk.t0, gdk.r_off, gdk._last_w = t0, 0.0, None  # the robot's clock starts at the (first) words
    try:
        if requests == "single":
            turn = None
            for k, w in enumerate(words):
                if k:
                    idle_until_ready(f"the {w}")
                single.update(word=w, ordered=False, fetched=0)
                req_at["t"] = round(gdk.robot_t(), 2)
                if prelook:
                    t.prelook(w)
                r = f"Put the {w} in the bin, please."
                turn = answer_readback(brain.hear(r), r)
        else:
            req_at["t"] = 0.0
            if prelook:
                t.prelook(words[0])
            turn = answer_readback(brain.hear(request), request)
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
        turn = None
    wall, sim = time.time() - t0, (len(robot.late) - s0) / hw.profile.control.joint_servo_rate_hz
    names_of = {it.name: it.kind for it in meas.items}
    for word, tl in timeline.items():  # words -> first motion, -> in the bin (the robot's time)
        fm = gdk.first.get(word)
        if fm is not None:
            tl["first_motion_t"] = round(fm[1], 2)
            tl["words_to_first_motion_s"] = round(fm[1] - (tl.get("request_t") or 0.0), 2)
            tl["fetch_to_first_motion_s"] = round(fm[1] - tl["fetch_t"], 2)
            yes = [a for a in answers if (tl.get("request_t") or 0.0) <= a <= tl["fetch_t"]]
            if yes:
                tl["yes_t"] = yes[-1]
                tl["yes_to_first_motion_s"] = round(fm[1] - yes[-1], 2)
        ib = next((v for n, v in in_bin_at.items() if names_of.get(n) == word), None)
        if ib is not None:
            tl["in_bin_t"] = ib
            tl["words_to_in_bin_s"] = round(ib - (tl.get("request_t") or 0.0), 2)
        tl["ready_used"] = bool((stats.get(word) or {}).get("ready_used"))
    from roplay.motion.timing import limits

    lim = limits(robot.profile)
    speed = speed_stats(gdk.ticks, hw.profile.control.joint_servo_rate_hz, lim.vel, lim.acc)
    speed["slept_s"] = round(gdk.slept, 2)
    from roplay.robot import speed_cap as _sc
    from roplay.robot import speed_policy as _sp

    cls_lim = _sp.class_limits(robot.profile, _sc.current_cap(robot))
    budget = phase_budget(gdk, acts, spans, timeline, cls_lim, hw.profile.control.joint_servo_rate_hz)
    for d in getattr(t, "drops", []):
        rr = stats.get(d.get("word"), None)
        if rr is not None:
            rr["check_s"] += float(d.get("secs") or 0.0)
    in_bin = {it.name for it in meas.items if _in_bin(hw, meas, it)} - in_bin0
    closing = t.close()
    speed["with_closing_home"] = {k: v for k, v in speed_stats(gdk.ticks, hw.profile.control.joint_servo_rate_hz, lim.vel,
                                                               lim.acc).items() if k.startswith(("peak", "p99"))}
    receipts = [{"tool": r.tool, "status": r.status, "say": r.say[:240]} for r in brain.tb.log]
    out = {"table": table, "seed": seed, "mode": mode, "firm": firm, "torso": torso, "twin_cap_rad_s": cap, "legacy_clock": legacy_clock,
           "fetches": fetches, "fetch_order": tries, "readback": readback, "dialogue": dialogue,
           "ordered": list(brain.tb.world.order.items),
           "readback_log": list(getattr(brain.tb.readback, "log", None) or []),
           **({} if realism is None else {"realism": realism.describe(), "words": list(words),
                                          "names": {it.name: it.kind for it in meas.items}}),
           "cap_used_rad_s": robot.profile.control.max_joint_vel_rad_s, "speed": speed,
           "twin_accel_rad_s2": accel, "twin_link_m_s": None if link == KEEP else link,
           "speed_mode": _sp.mode(robot), "class_limits": {k: list(v) for k, v in cls_lim.items()},
           "link_limit_m_s": _sc.current_link_limit(robot), "budget": budget, "items": [it.kind for it in meas.items],
           "positions": [[round(it.x, 3), round(it.y, 3)] for it in meas.items],
           "in_bin": sorted(in_bin), "final": {it.name: [round(float(v), 3) for v in hw.d.body(it.name).xpos]
                                               for it in meas.items}, "three": len(in_bin) == 3, "wall_s": round(wall, 1), "motion_total_s": round(sim, 1),
           "stats": {k: {kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in stats.items()},
           "drops": getattr(t, "drops", []), "said": said, "reply": turn.said if turn else None, "error": err,
           "receipts": receipts, "home_ok": closing.get("home_ok"), "closer_looks": t.out.get("closer_looks", []),
           "ready": [r.get("ends") for r in sk.rehearsals], "rehearsals": [{k: r.get(k) for k in ("item", "ok", "summary", "violations", "ends", "grip", "arms", "plans", "swing", "ready_plan", "ready_plan_not_used") if k in r} for r in sk.rehearsals],
           "safety": {k: v for k, v in robot.receipt().items() if k != "entries"},
           "ready_plans": ready, "requests": requests, "timeline": timeline, "idle_waits": idle_waits,
           "ready_summary": (closing.get("ready_plans") or {}),
           "prelook": prelook, "answer_s": answer_s, "look_extra_s": look_extra_s,
           "early_rehearsals": closing.get("early_rehearsals") or [], "early_looks": closing.get("early_looks") or [],
           # the cycle-time cuts of 12-21 (each default off; docs/research/cycle_time_1221.md "Cuts, 12-21")
           "cuts": {k: os.environ.get(k) for k in ("ROPLAY_NEAR_ACCEL", "ROPLAY_APPROACH_ACCEL", "ROPLAY_NEXT_AHEAD",
                                                   "ROPLAY_FAST_WAITS", "ROPLAY_EARLY_LOOK") if os.environ.get(k)},
           "next_ahead": t.out.get("next_ahead") or [], "early_look_watch": t.out.get("early_look_watch") or [],
           "early_look_p6": t.out.get("early_look_p6") or []}
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{'_prelook' if prelook else ''}{f'_ans{answer_s:g}' if answer_s else ''}{f'_lookx{look_extra_s:g}' if look_extra_s else ''}{'' if table_live.early_rehearse_on() else '_noearly'}{'_ready' if ready else ''}{'_single' if requests == 'single' else ''}{'_readback' if readback else ''}{'_torso' if torso else ''}{'_firm' if firm else ''}{f'_twincap{cap:g}' if cap else ''}{f'_acc{accel:g}' if accel else ''}{'' if link == KEEP else f'_link{link or 0:g}'}{'_op' if _sp.mode(robot) == 'operator' else ''}{'_legacyclock' if legacy_clock else ''}{'_realistic' if realism is not None else ''}"
    (out_dir / f"{table}_{seed}_{mode}{tag}.json").write_text(json.dumps(out, indent=1, default=str))
    log(f"{table} seed {seed} {mode}: {len(in_bin)}/3 in the bin, wall {wall:.0f} s, motion {sim:.0f} s; said {said}; "
        f"reply {out['reply']}")
    motion_gate.release_motion()
    twin_cap(None)
    return out


def _in_bin(hw, meas, it) -> bool:
    b = meas.bin
    p = hw.d.body(it.name).xpos
    c, s = math.cos(b.yaw), math.sin(b.yaw)
    u, v = c * (p[0] - b.x) + s * (p[1] - b.y), -s * (p[0] - b.x) + c * (p[1] - b.y)
    # (as SimSkills.in_bin: inside the footprint with its lowest point below the rim -- a can lying on a cube in
    # an 11 cm bin has its centre above the rim)
    low = 0.5 * min([2 * it.dims[0], it.dims[1]] if it.shape == "cylinder" else it.dims[:3])
    return abs(u) < b.size[0] / 2 and abs(v) < b.size[1] / 2 and p[2] - low < b.z + b.size[2]


def seed_kept(out_dir: Path, table: str, seeds, src: Path = KEPT_SCENES) -> List[str]:
    """Copy the kept scene of each (table, seed) from `src` into <out_dir>/scenes where <out_dir> has none yet (a
    seed drawn fresh today isn't always the kept table). Returns the files copied."""
    import shutil

    done = []
    for s in seeds:
        f, dst = src / f"{table}_{s}.json", out_dir / "scenes" / f"{table}_{s}.json"
        if f.exists() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, dst)
            done.append(dst.name)
    return done


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=("before", "after", "both"), default="after")
    ap.add_argument("--table", choices=sorted(TABLES), default="demo_table")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--firm", action="store_true", help="the pre-12-05 firm grip contact (plumbing, not grip realism)")
    ap.add_argument("--out", default=str(ROOT / "results" / "demo1_three"))
    ap.add_argument("--legacy-clock", action="store_true",
                    help="the pre-fix clock (every thread's sleep stepped the hardware twin): older results")
    ap.add_argument("--fetches", type=int, default=1,
                    help="fetches per item (a failed one goes after the others; each fetch has its own look-again "
                         "retry); 0: the old decider (stops at the first failure)")
    ap.add_argument("--torso", action="store_true", help="the rehearsals may lean / turn the torso (RealG2 torso on)")
    ap.add_argument("--readback", action="store_true", help="read the order back first (the person says yes)")
    ap.add_argument("--ready", action="store_true",
                    help="ready plans: a look kept fresh and every item rehearsed in the background while idle")
    ap.add_argument("--requests", choices=("order", "single"), default="order",
                    help="one request for the three items (order) or one request per item in turn (single)")
    ap.add_argument("--prelook", action="store_true",
                    help="the early look for the request's first item starts at its words (as the voice's prefetch)")
    ap.add_argument("--answer-s", type=float, default=0.0,
                    help="the person says yes this long after the read-back (live: ~3-5 s); 0: at once")
    ap.add_argument("--look-extra-s", type=float, default=0.0,
                    help="every eyes look takes this much longer (a stand-in for the Thor's slower looks)")
    ap.add_argument("--twin-cap", type=float, default=None,
                    help="TWIN-ONLY joint-speed cap, rad/s (a what-if; the robot profile keeps its 0.3)")
    ap.add_argument("--twin-accel", type=float, default=None,
                    help="TWIN-ONLY NEAR acceleration, rad/s^2 (a what-if; every class at least this; the profile keeps its own)")
    ap.add_argument("--twin-link", default=None,
                    help="TWIN-ONLY NEAR link-point limit, m/s, or 'off' (a what-if; default: the cap rule's)")
    ap.add_argument("--scenes", default=str(KEPT_SCENES),
                    help="kept scene files copied into <out>/scenes where it has none for a (table, seed); 'none': draw "
                         "fresh ones. Default: the 12-06 set every optimistic result since then is on")
    a = ap.parse_args(argv)
    import logging

    if a.scenes != "none":
        seed_kept(Path(a.out), a.table, a.seeds, Path(a.scenes))

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    modes = ("before", "after") if a.mode == "both" else (a.mode,)
    res = [run(a.table, s, m, Path(a.out), firm=a.firm, cap=a.twin_cap, legacy_clock=a.legacy_clock,
               fetches=a.fetches, torso=a.torso, readback=a.readback, ready=a.ready, requests=a.requests,
               prelook=a.prelook, answer_s=a.answer_s, look_extra_s=a.look_extra_s, accel=a.twin_accel,
               link=KEEP if a.twin_link is None else (None if a.twin_link == "off" else float(a.twin_link)))
           for s in a.seeds for m in modes]
    print(json.dumps([{k: r[k] for k in ("seed", "mode", "in_bin", "three", "wall_s", "motion_total_s")} for r in res]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
