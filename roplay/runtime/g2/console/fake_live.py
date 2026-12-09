"""Fake live data for the console on the Mac (no robot): the real arm's live status, voice log lines and a live
session's real pick with its rehearsal ghost, so every view the robot fills can be seen and checked.

    python -m roplay.runtime.g2.console.server --port 8799 --fake-feed --log /tmp/fl/live.log --data /tmp/fl/data &
    python -m roplay.runtime.g2.console.fake_live --log /tmp/fl/live.log --data /tmp/fl/data [--mode operator]

- arm status (roplay/runtime/g2/arm_status.py: the same snapshot() over a stand-in for RealG2, to the same file the
  console reads, $ROPLAY_ARM_STATUS or the tmpfs default) at 4 Hz, a scripted ~24 s cycle: idle, a transit reach,
  approach, contact (the fingers close: holding), the carry with a contact-watch alarm, the drop, home;
- the voice log (`--log`): a turn with llm1st / tts1st, a fetch that ends `failed ... : <its words>`, one `stopped`,
  a refused call, the mic level at 2 Hz;
- `--data`: an eyes look (eyes/<stamp>/scene.yaml) and a live session's real pick made from it (a4/picks/, with its
  .traj.json / .gate.json: 3D Sim -> Plan view replays the ghost), and the session log with its safety so far.
- `--v3` (the 3D world's data, scripts/console_fake.sh does it all): also a real saved look (colour, depth, masks, scene) and the
  real pick made from it (twin scene, grips tried, rehearsal, real run, .traj/.gate) from a copy of a robot day; a look
  in flight for 2 s of each cycle; it prints ROPLAY_FAKE_SNAP / ROPLAY_FAKE_TRAJ for the server, so the fake feed plays
  that look's frames and depth and the run's measured arm.
ROPLAY_FAKE_PEDAL=1 / ROPLAY_FAKE_PEDAL_FAULT=2 on the server: the e-stop pedal pressed / faulted (feed.py --fake).
Nothing here touches the motion gate.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from roplay.runtime.g2 import arm_status

ROOT = Path(__file__).resolve().parents[4]
SNAP = ROOT / "data" / "robot" / "snap_1130" / "pose_tf.json"
STAMP = "20261208_101500"
CYCLE_S = 24.0
# (start s, phase, speed class, peak fraction of the class speed)
PHASES = [(0.0, "idle", None, 0.0), (2.0, "reach", "transit", 0.9), (7.0, "approach", "approach", 0.85),
          (9.0, "close", "contact", 0.6), (11.0, "lift", "approach", 0.8), (13.0, "carry", "transit", 0.85),
          (17.0, "lower", "approach", 0.7), (19.0, "home", "transit", 0.8), (23.0, "idle", None, 0.0)]


class _Servo:
    def __init__(self, cap: float):
        self.held, self.clipped, self.stops, self.rate, self.max_step, self._cap = None, 0, [], 100.0, cap / 100.0, cap

    def ceiling(self) -> float:
        return self._cap


class _Lead:
    def __init__(self, names: List[str]):
        self.base = {n: 0.06 + 0.004 * i for i, n in enumerate(names)}
        self.frozen, self.source = False, "learned (fake)"


class _Contact:
    def __init__(self):
        self.cur: Optional[Dict[str, Any]] = None
        self.moves: List[Dict[str, Any]] = []


class _Entry:
    def __init__(self, t: float, kind: str, data: Dict[str, Any]):
        self.t, self.kind, self.data = t, kind, data


class FakeRobot:
    """What arm_status.snapshot reads off RealG2, scripted."""

    def __init__(self, mode: str = "near", item: str = "can_0"):
        from roplay.embodiment.profile import load_profile

        self.item = item
        P = load_profile("agibot_g2_omnipicker")
        if mode == "operator":  # (the user sets operator_link_speed_m_s on robot day; 0.5 here, a fake)
            P = P.model_copy(update={"speed_caps": P.speed_caps.model_copy(update={"operator_link_speed_m_s": 0.5})})
        self.profile, self.operator_only, self.speed_cap = P, mode == "operator", None
        self.who = "RealG2 run.py (fake_live)"
        self.arm_joints = [j for a in P.arms.values() for j in a.joints]
        self.lookahead = "uniform" if self.operator_only else None
        self.lead = _Lead([j for j in self.arm_joints if "_r_" in j]) if self.lookahead else None
        self.lead_now = self.lead_max = 0.0
        self.lead_ticks = 0
        self.tube: Optional[Dict[str, Any]] = None
        self.tube_now = self.tube_max = self.plan_gap_now = self.plan_gap = 0.0
        self.speed_now = self.top_speed = self.req_top_speed = 0.0
        self.cap_top = arm_status_cap(self)
        self.clipped = self.checked = 0
        self.violations: List[str] = []
        self.stops: List[Dict[str, Any]] = []
        self.rejoins: List[Dict[str, Any]] = []
        self.log: List[_Entry] = []
        self.contact = _Contact()
        self._servo: Optional[_Servo] = None
        self._class_tag = None
        self.holding: Optional[str] = None
        self.last_grip: Optional[Dict[str, Any]] = None
        self.activity = ""
        self.status_extra = lambda: {"holding": self.holding, "holding_arm": "right" if self.holding else None,
                                     "activity": self.activity, "last_grip": self.last_grip}
        self.t0 = time.monotonic()

    def now(self) -> float:
        return time.monotonic() - self.t0

    def step(self, tc: float) -> bool:
        """The script at `tc` s into the cycle. Returns moving."""
        ph = max((p for p in PHASES if p[0] <= tc), key=lambda p: p[0])
        i = PHASES.index(ph)
        end = PHASES[i + 1][0] if i + 1 < len(PHASES) else CYCLE_S
        cls, frac = ph[2], ph[3]
        if cls is None:
            self._servo, self.activity = None, ""
            self.speed_now = 0.0
            if tc < 1.0:  # a new cycle: the run's maxima start again, the hand empty
                self.tube_max = self.plan_gap = self.top_speed = self.lead_max = 0.0
                self.holding, self.tube, self.contact.cur = None, None, None
            return False
        cap = arm_status_cap(self)
        vmax = min(cap, (self.profile.speed_classes.get(cls).vel_rad_s if self.profile.speed_classes else cap))
        s = (tc - ph[0]) / max(1e-6, end - ph[0])
        bell = 30 * s * s * (1 - s) * (1 - s) / 1.875  # min-jerk's speed shape, peak 1
        self._servo = self._servo or _Servo(cap)
        self._class_tag = (0, [(0, cls)], 10 ** 9)
        self.checked += 25
        self.speed_now = vmax * frac * bell
        self.top_speed = max(self.top_speed, self.speed_now)
        self.req_top_speed = max(self.req_top_speed, self.speed_now)
        self.tube = {"rad": 0.10}  # (RealG2's default tube: ROPLAY_TUBE_RAD)
        self.tube_now = 0.004 + 0.028 * bell * frac + (0.035 if ph[1] == "carry" and 0.4 < s < 0.6 else 0.0)
        self.tube_max = max(self.tube_max, self.tube_now)
        self.plan_gap_now = 0.0
        if self.lookahead:
            self.lead_now = self.speed_now * 0.065
            self.lead_max = max(self.lead_max, self.lead_now)
            self.lead_ticks += 25
        self.activity = f"{'pick' if ph[1] in ('reach', 'approach', 'close', 'lift') else 'discard'}:{ph[1]}:{self.item}"
        if ph[1] == "close" and s > 0.5 and self.holding is None:
            self.holding = self.item
            self.last_grip = {"item": self.item, "grip": "r:side50", "result": "held", "gap_m": 0.0641,
                              "item_width_m": 0.066, "in_hand_seen": None, "stall_warning": None, "t": round(self.now(), 2)}
        if ph[1] == "carry":  # the contact watch (logging only) flags the carry for a moment
            cur = self.contact.cur or {"what": "right", "ticks": 0, "track_max_mrad": 0.0, "would_stop_ticks": 0, "first_would_stop": None}
            cur["ticks"] += 25
            cur["track_max_mrad"] = max(cur["track_max_mrad"], round(self.tube_now * 1e3 * 0.8, 1))
            if 0.45 < s < 0.6:
                cur["would_stop_ticks"] += 3
                cur["first_would_stop"] = cur["first_would_stop"] or {"t": round(self.now(), 2), "why": "track 31.2 mrad over 3 ticks (idx64_arm_r_joint4)"}
            self.contact.cur = cur
        elif self.contact.cur is not None and ph[1] == "lower":
            self.contact.moves.append(self.contact.cur)
            self.contact.cur = None
        if ph[1] == "lower" and s > 0.8:
            self.holding = None
        return True


def arm_status_cap(robot) -> float:
    from roplay.robot import speed_policy

    return speed_policy.session_top(robot.profile) if robot.operator_only else speed_policy.near_cap(robot.profile)


# ---- the voice log ------------------------------------------------------------------------------------------
SCRIPT = [  # (s into the cycle, line)
    (0.5, "[voice] speech  turn 7 started"),
    (1.6, "[voice] stt        184 ms backend='nemotron' audio_s=1.10 wall_s=0.62 lag_s=0.215 text='Grab me the red can.'"),
    (1.8, "[voice] brain   heard 'Grab me the red can.' -> calls ['fetch(item=red can)']"),
    (2.0, "[voice] tool    fetch(item=red can) started; said 'On it!'"),
    (12.0, "[voice] tool    fetch(item=red can) still running (10 s): saying 'Still on it.'"),
    (21.5, "[voice] tool    fetch(item=red can) done in 19.5 s"),
    (21.7, "[voice] llm1st     312 ms piece='There'"),
    (21.9, "[voice] tts1st     205 ms seconds=0.84"),
    (22.0, "[voice] turn    end-of-speech -> first reply audio 0.62 s"),
    (22.4, "[voice] respond  20410 ms reply='There you go, the red can is in the bin.'"),
    (23.4, "[voice] turn    end-of-speech -> reply finished 3.60 s"),
]
ONCE = [  # written once at the start: a failed fetch with its words, a stop, a refusal
    "[voice] tool    fetch(item=sock roll) started; said 'Sure.'",
    "[voice] tool    fetch(item=sock roll) failed in 41.3 s: Missed sock_roll_0 at lift: it slipped out. Gripper open, arm above the table.",
    "[voice] tool    pick(item=can_0) started",
    "[voice] tool    pick(item=can_0) stopped in 3.1 s: Stopped at lift: holding can_0, holding still. (console PAUSE)",
    "[voice] tool    fetch(item=cup) refused: system PAUSE (console)",
]


def _stamp_line(msg: str, t: Optional[float] = None) -> str:
    t = time.time() if t is None else t
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t)) + f",{int(t % 1 * 1e3):03d} {msg}\n"


# ---- the files a live session leaves: a look, a real pick with its ghost, the session log ------------------
def _joints() -> Dict[str, float]:
    return {k: float(v) for k, v in json.loads(SNAP.read_text())["joints"].items()}


def write_session(data: Path) -> Dict[str, str]:
    """An eyes look, a real pick made from it (a4/picks + sidecars, as table_live.pick_rehearsed writes them), and
    the live session's log with its safety so far. Returns the file names."""
    import yaml

    eyes = data / "eyes" / STAMP
    eyes.mkdir(parents=True, exist_ok=True)
    scene = {"table": {"near_x": 0.481, "height": 0.776, "depth": 0.80, "length": 1.60, "y": 0.0},
             "bin": {"x": 0.992, "y": -0.282, "size": [0.26, 0.34, 0.11], "z": 0.776},
             "items": [{"name": "can_0", "kind": "can", "shape": "cylinder", "dims": [0.033, 0.122], "x": 0.62, "y": -0.17,
                        "rgba": [0.85, 0.1, 0.1, 1]},
                       {"name": "sock_roll_0", "kind": "sock roll", "shape": "cylinder", "dims": [0.028, 0.079], "x": 0.62,
                        "y": 0.09, "rgba": [0.2, 0.6, 0.6, 1]}],
             "obstacles": [{"name": "seen_0", "x": 0.75, "y": 0.45, "z": 0.95, "size": [0.12, 0.10, 0.30]}]}
    (eyes / "scene.yaml").write_text(f"# eyes_scene.py {STAMP}: 'the red can' -> can_0. Robot frame, metres.\n"
                                     + yaml.safe_dump(scene))
    q0 = _joints()
    names = [n for n in q0 if "_arm_r_" in n]
    dq = {"idx61_arm_r_joint1": 0.45, "idx62_arm_r_joint2": -0.25, "idx64_arm_r_joint4": 0.55, "idx66_arm_r_joint6": -0.3}
    carry = {"idx61_arm_r_joint1": 0.15, "idx62_arm_r_joint2": -0.55, "idx64_arm_r_joint4": 0.35, "idx66_arm_r_joint6": 0.1}
    hz, T = 25.0, 16.0
    ts, qs, stages = [], [], [[0.5, "pick:reach:can_0"], [4.5, "pick:grasp:can_0"], [6.0, "pick:lift:can_0"],
                              [7.5, "discard:carry:can_0"], [11.5, "discard:lower:can_0"], [12.5, "discard:retreat:can_0"],
                              [15.5, ""]]

    def mj(s):
        s = min(1.0, max(0.0, s))
        return s * s * s * (10 - 15 * s + 6 * s * s)
    for k in range(int(T * hz) + 1):
        t = 0.5 + k / hz
        a, b, c = mj((t - 0.5) / 4.0), mj((t - 7.5) / 4.0), mj((t - 12.5) / 3.0)
        row = []
        for n in names:
            v = q0[n] + dq.get(n, 0.0) * a * (1 - c) + (carry.get(n, 0.0) - dq.get(n, 0.0)) * b * (1 - c)
            row.append(round(v, 4))
        ts.append(round(t, 3))
        qs.append(row)
    const = {n: round(v, 4) for n, v in q0.items() if n not in names}
    traj = {"hz": hz, "names": names, "t": ts, "q": qs, "const": const, "stages": stages}
    picks = data / "a4" / "picks"
    picks.mkdir(parents=True, exist_ok=True)
    base = f"{STAMP[:-2]}40_can_0"
    (picks / f"{base}.traj.json").write_text(json.dumps({"item": "can_0", "rehearsal": traj}, separators=(",", ":")))
    (picks / f"{base}.gate.json").write_text(json.dumps({"item": "can_0", "frame": "floor", "obstacles": scene["obstacles"],
                                                         "keepout": None}))
    log = {"t": "2026-12-08 10:15:40", "kind": "a4_pick", "item": "can_0", "label": "red can", "session": f"{STAMP}_live_real.json",
           "scene_file": str((eyes / "scene.yaml").resolve()), "scene": scene,
           "rehearsal": {"ok": True, "why": "done", "hits": [], "summary": "pick r:side50 -> bin, home", "grip": "r:side50",
                         "timing": {"plan_s": 2.4, "rehearse_s": 6.1, "total_s": 8.5, "tries": 1}},
           "real": {"ok": True, "verdict": "done", "why": "Holding can_0.", "drop": {"ok": True, "verdict": "done", "why": "In the bin."}},
           "traj_file": f"{base}.traj.json", "gate_file": f"{base}.gate.json", "log_file": f"{base}.json"}
    (picks / f"{base}.json").write_text(json.dumps(log, indent=1))
    sess = {"t": "2026-12-08 10:15:00", "live": True, "real": True, "scene": scene, "scene_file": str(eyes / "scene.yaml"),
            "persona": "rookie", "turns": [{"heard": "Grab me the red can.", "steps": [
                {"say": "On it!", "tool": "fetch", "args": {"item": "red can"}, "status": "done", "result": "Put can_0 in the bin."}]}],
            "out": {}, "closed": False, "wall_s": 95.0,
            "rehearsals": [{"item": "can_0", "ok": True, "why": "done", "hits": []}],
            "safety_now": {"commands_checked": 2140, "violations": [], "requested_top_speed_rad_s": 0.27, "top_speed_rad_s": 0.27,
                           "speed_cap_rad_s": 0.3, "clipped_ticks": 0, "plan_gap_max_mrad": 0.0, "rejoins": [], "tube_max_mrad": 31.6,
                           "ticks": 2140, "ticks_near_watchdog": 0, "tick_late_max_ms": 1.9, "stops": []}}
    (data / "a4" / f"{STAMP}_live_real.json").write_text(json.dumps(sess, indent=1))
    return {"look": STAMP, "pick": f"a4/picks/{base}.json"}


# ---- console v3: a real saved look and the real pick made from it --------------------------------------------------
V3_SRC = Path(os.path.expanduser("~/roplay_data/thor_1205/roplay"))  # a copy of the robot's $ROPLAY_DATA (12-05)
V3_LOOK, V3_PICK = "20261205_124507", "a1/20261205_125019_obj_3.json"  # 'the white cube' -> obj_3: rehearsed, real, held
V3_STAMP = "20261208_101600"  # newer than STAMP: the v3 world's newest look


def write_v3(data: Path, src: Path = V3_SRC, look: str = V3_LOOK, pick: str = V3_PICK) -> Optional[Dict[str, str]]:
    """Console v3's fake world from a real robot day: the look (colour, depth, masks, look.json, scene.yaml, the wrist
    frames) copied to eyes/<V3_STAMP>, and the pick made from it (its log with the twin scene, grips tried, rehearsal
    and real run; its .traj.json and .gate.json) as a live session's a4/picks record of that look. Returns the paths the
    fake feed plays (ROPLAY_FAKE_SNAP: the look's frames and joints, ROPLAY_FAKE_TRAJ: the real run's arm), or None
    when the source isn't on this Mac."""
    import shutil

    sd, sp = src / "eyes" / look, src / pick
    if not (sd / "scene.yaml").is_file() or not sp.is_file():
        return None
    dd = data / "eyes" / V3_STAMP
    if dd.exists():
        shutil.rmtree(dd)
    shutil.copytree(sd, dd)
    x = json.loads(sp.read_text())
    picks = data / "a4" / "picks"
    picks.mkdir(parents=True, exist_ok=True)
    base = f"{V3_STAMP[:-2]}50_{x.get('item') or 'item'}"
    for k, suf in (("traj_file", ".traj.json"), ("gate_file", ".gate.json")):
        if x.get(k) and (sp.parent / x[k]).is_file():
            shutil.copy(sp.parent / x[k], picks / f"{base}{suf}")
            x[k] = f"{base}{suf}"
    x.update(scene_file=str((dd / "scene.yaml").resolve()), kind="a4_pick", label="white cube", log_file=f"{base}.json",
             t=time.strftime("%Y-%m-%d %H:%M:%S"), session=f"{STAMP}_live_real.json")
    (picks / f"{base}.json").write_text(json.dumps(x, indent=1))
    snap = next(iter(sorted(dd.glob("*_look"))), None)
    return {"look": V3_STAMP, "pick": f"a4/picks/{base}.json", "snap": str(snap) if snap else "",
            "traj": str(picks / f"{base}.traj.json") if x.get("traj_file") else ""}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--log", help="the console's --log: voice lines are appended to it")
    ap.add_argument("--data", help="the console's --data: a look, a real pick with its ghost, a session log")
    ap.add_argument("--mode", choices=("near", "operator"), default="near", help="the arm's speed mode")
    ap.add_argument("--once", action="store_true", help="write the files and one status, then exit")
    ap.add_argument("--hold", type=float, help="the arm stays at this many s into its cycle (screenshots: 16 = the carry, "
                    "the contact watch flagging)")
    ap.add_argument("--v3", action="store_true", help="console v3: also a real saved look and the real pick made from it "
                    f"(from {V3_SRC}); start the console with the printed ROPLAY_FAKE_SNAP / ROPLAY_FAKE_TRAJ so the fake "
                    "feed plays that look's frames, depth and arm; a look is 'in flight' for 2 s of each cycle")
    ap.add_argument("--v3-src", default=str(V3_SRC), help="the robot-day copy the v3 look and pick come from")
    a = ap.parse_args(argv)
    p = arm_status.path()
    if p is None:
        raise SystemExit(f"{arm_status.ENV}=0: no arm status to write")
    w = arm_status.Writer(p)
    item = "can_0"
    if a.data:
        print(f"[fake_live] {write_session(Path(a.data))}", flush=True)
        if a.v3:
            v = write_v3(Path(a.data), Path(os.path.expanduser(a.v3_src)))
            if v is None:
                print(f"[fake_live] v3: no saved look under {a.v3_src} (eyes/{V3_LOOK}, {V3_PICK}): the synthetic look only", flush=True)
            else:
                item = json.loads((Path(a.data) / v["pick"]).read_text()).get("item") or item
                print(f"[fake_live] v3 {json.dumps(v)}", flush=True)
                print(f"[fake_live] v3: start the console with ROPLAY_FAKE_SNAP={v['snap']} ROPLAY_FAKE_TRAJ={v['traj']}", flush=True)
    robot = FakeRobot(a.mode, item)
    looking = Path(a.data) / "eyes" / "looking.json" if a.data and a.v3 else None
    logf = open(a.log, "a") if a.log else None
    if logf:
        for m in ONCE:
            logf.write(_stamp_line(m))
        logf.flush()
    print(f"[fake_live] arm status -> {p} ({a.mode}); log -> {a.log or '-'}", flush=True)
    t0, said, lvl_t = time.time(), set(), 0.0
    if a.hold is not None:  # the cycle up to there first (the grip, the hand, the maxima)
        for k in range(int(a.hold / 0.25)):
            robot.step(k * 0.25)
    while True:
        now = time.time()
        cyc = int((now - t0) // CYCLE_S)
        tc = (now - t0) % CYCLE_S
        moving = robot.step(a.hold if a.hold is not None else tc)
        w.write_now(arm_status.snapshot(robot, moving=moving))
        if looking is not None:  # a look in flight for the first 2 s of each cycle (the v3 pipeline's capture runs)
            if tc < 2.0 and not looking.exists():
                looking.write_text(json.dumps({"phrase": "the white cube", "since": now - tc, "pid": os.getpid()}))
            elif tc >= 2.0 and looking.exists():
                looking.unlink()
        if logf:
            for at, m in SCRIPT:
                if tc >= at and (cyc, at) not in said:
                    said.add((cyc, at))
                    logf.write(_stamp_line(m))
            if now - lvl_t >= 0.5:  # the mic: louder while the person talks (0.5-1.6 s)
                lvl_t = now
                talk = 0.5 <= tc <= 1.6
                rms = 0.02 + 0.03 * abs(math.sin(now * 7)) if talk else 0.002 + 0.001 * abs(math.sin(now))
                logf.write(_stamp_line(f"[board] [voice] level   mic_rms={rms:.4f} speech_p={0.93 if talk else 0.04:.2f}"))
            logf.flush()
        if a.once:
            return
        time.sleep(0.25)


if __name__ == "__main__":
    main()
