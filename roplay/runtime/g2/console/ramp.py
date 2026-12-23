"""Robot day, read from the logs: the speed cap now and the ramp checklist. Read-only, except the operator's
notes ($ROPLAY_DATA/ramp_notes.json). Nothing here can move the robot or touch the motion gate.

Speed.status(): the joint-speed cap in force, for the console's speed pill (in the 1 Hz health message).
- What the arm runs, from the arm's own process: RealG2 publishes its live status (roplay/runtime/g2/arm_status.py,
  a tmpfs file; ArmStatus here reads it): the mode (near / operator / clear / between), the cap now, each speed
  class's limit under it, the link-point limit, the person watch (or that none runs: always people-near), the
  lookahead. The console's own environment says nothing about the arm's (12-08: ROPLAY_OPERATOR_ONLY was read
  here and the pill showed 0.3 while the arm could run 1.0).
- No arm process publishing (no real-arm session, or it ended): the profile's NEAR cap, `control.max_joint_vel_rad_s`,
  which is where a new one starts unless it is started with the operator-only flag; the page says so.
- The plans' share of the cap (configs/motion_timing.yaml `vel_margin` x `speed_scale`, env ROPLAY_* overrides, as
  roplay/motion/timing.py reads them; re-read here without importing it: numpy / toppra stay out of the console).
- The last real run's receipt (RealG2.receipt: speed_cap_rad_s, top_speed_rad_s, tube_max_mrad), from
  $ROPLAY_DATA/a1 (pick_place --real) and a4 (*_real.json, the voice sessions), newest first.

ramp(): the runbook's robot-day ramp, one row per step, each with what the logs say (`auto`) and the
operator's note:
- deploy: the console's own checkout (git HEAD, uncommitted edits under roplay/ configs/ scripts/) and the
  twin model built for it (data/twin/g2/mj*/g2.xml.source). Not available in replay (the copy has no checkout).
- speed <cap>: per joint-speed step (robot 1: 0.3 -> 0.5 -> 0.75 -> 1.0 rad/s, docs/robot_day_runbook.md section M;
  robot 2's 1.5 / 2.0 and any other cap the logs show are added): braking from
  stop_test.py (a1/stop_test_*.json: every stop under its limit_ms) and tracking lag from the real runs'
  receipts at that cap (tube_max_mrad, clipped ticks, violations, stops). A stop test writes the cap it ran at
  (`speed_cap_rad_s`: 0.3, or the ramp step's with `stop_test.py --ramp --cap`); an older one without it
  counts at STOP_TEST_CAP.
- drops: the drop check's frames (a4 session logs' out.drops: where it says the item went, frames saved).
- grips: the real grips (a3/grips.jsonl, source robot): held / slipped / missed.
Everything is for one robot day (?day=YYYYMMDD; default the newest day any of these logs has).
"""

from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from roplay.runtime.g2.swallowed import swallowed

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
PROFILE = os.path.join(ROOT, "configs", "robots", "agibot_g2_omnipicker.yaml")
TIMING = os.path.join(ROOT, "configs", "motion_timing.yaml")
NOTES_FILE = "ramp_notes.json"
STALE_S = 2.0  # a moving arm's status older than this: the page says so (it publishes at 4 Hz while it streams)
SPEED_STEPS = (0.3, 0.5, 0.75, 1.0)  # rad/s, robot 1's ramp (runbook section M); caps seen in the logs are added
STOP_TEST_CAP = 0.3  # a stop test from before 12-06 names no cap: it ran under 0.3 rad/s
LAG_WARN_MRAD = 50.0  # half the 100 mrad tube: a run past it passes the receipt but is worth a look
VERDICTS = ("pass", "fail", "skip")
STAMP = re.compile(r"(\d{8})_(\d{6})")


def _stamp(name: str) -> Optional[str]:
    m = STAMP.search(name or "")
    return f"{m.group(1)}_{m.group(2)}" if m else None


def _t_stamp(t: Any) -> Optional[str]:
    """"2026-12-05 12:45:59" -> 20261205_124559."""
    m = re.match(r"^(\d{4})-(\d\d)-(\d\d)[ T](\d\d):(\d\d):(\d\d)", str(t or ""))
    return "".join(m.groups()[:3]) + "_" + "".join(m.groups()[3:]) if m else None


class _Files:
    """JSON files read once per (path, mtime): the page polls, the logs rarely change."""

    def __init__(self) -> None:
        self._c: Dict[str, Tuple[float, Any]] = {}

    def json(self, p: str) -> Any:
        try:
            mt = os.path.getmtime(p)
        except OSError:
            return None
        hit = self._c.get(p)
        if hit is not None and hit[0] == mt:
            return hit[1]
        try:
            with open(p) as f:
                x = json.load(f)
        except (OSError, ValueError):
            x = None
        self._c[p] = (mt, x)
        return x

    def jsonl(self, p: str) -> List[Dict[str, Any]]:
        try:
            mt = os.path.getmtime(p)
        except OSError:
            return []
        hit = self._c.get(p)
        if hit is not None and hit[0] == mt:
            return hit[1]
        rows = []
        try:
            with open(p) as f:
                for ln in f:
                    try:
                        r = json.loads(ln)
                    except ValueError:
                        continue
                    if isinstance(r, dict):
                        rows.append(r)
        except OSError:
            pass
        self._c[p] = (mt, rows)
        return rows


def _yaml(p: str) -> Dict[str, Any]:
    import yaml

    try:
        with open(p) as f:
            x = yaml.safe_load(f)
        return x if isinstance(x, dict) else {}
    except (OSError, yaml.YAMLError):
        return {}


def _f(x: Any) -> Optional[float]:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def _ago(s: Any) -> str:
    s = _f(s)
    return "a while ago" if s is None else f"{s:.0f} s ago" if s < 120 else f"{s / 60:.0f} min ago"


# ---- the arm's live status ---------------------------------------------------------------------------------
def _pid_alive(pid: Any) -> Optional[bool]:
    if not isinstance(pid, int) or pid <= 0:
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return None
    return True


class ArmStatus:
    """The arm process's live status file (arm_status.py), read when it changed (a tmpfs file: cheap enough to stat
    at a few Hz). read() -> the status + `age_s` (since it was written), `alive` (its process still runs; None: can't
    tell), `moving_stale` (it said moving and hasn't written for STALE_S: between moves, or stuck), or None (no file)."""

    def __init__(self, path: Optional[str] = None, clock: Callable[[], float] = time.time,
                 alive: Callable[[Any], Optional[bool]] = _pid_alive):
        if path is None:
            from roplay.runtime.g2.arm_status import path as status_path

            path = status_path()
        self.path, self.clock, self.alive = path, clock, alive
        self._c: Optional[Tuple[float, Optional[Dict[str, Any]]]] = None

    def read(self) -> Optional[Dict[str, Any]]:
        if not self.path:
            return None
        try:
            mt = os.path.getmtime(self.path)
        except OSError:
            return None
        if self._c is None or self._c[0] != mt:
            try:
                with open(self.path) as f:
                    x = json.load(f)
            except (OSError, ValueError):
                x = None  # (mid-replace: the next read has it)
            self._c = (mt, x if isinstance(x, dict) else None)
        x = self._c[1]
        if x is None:
            return None
        out = dict(x)
        t = _f(x.get("t"))
        out["age_s"] = round(max(0.0, self.clock() - t), 2) if t is not None else None
        out["alive"] = self.alive(x.get("pid"))
        moving = bool((x.get("tracking") or {}).get("moving"))
        out["moving_stale"] = bool(moving and out["age_s"] is not None and out["age_s"] > STALE_S)
        return out


# ---- the speed cap -----------------------------------------------------------------------------------------
class Speed:
    """The speed pill's status, its config cached (re-read when the files change, checked every 5 s)."""

    def __init__(self, data: str, profile: str = PROFILE, timing: str = TIMING, env: Optional[Dict[str, str]] = None,
                 clock: Callable[[], float] = time.time, arm: Optional[ArmStatus] = None):
        self.data, self.profile, self.timing = data, profile, timing
        self.env = os.environ if env is None else env
        self.clock = clock
        self.arm = arm if arm is not None else ArmStatus(path="", clock=clock)  # "" : none (tests); the console passes its own
        self.files = _Files()
        self._cfg: Optional[Tuple[float, Tuple, Dict[str, Any]]] = None
        self._last: Optional[Tuple[float, Optional[Dict[str, Any]]]] = None

    def config(self) -> Dict[str, Any]:
        now = self.clock()
        if self._cfg is not None and now - self._cfg[0] < 5.0:
            return self._cfg[2]
        key = tuple(os.path.getmtime(p) if os.path.exists(p) else None for p in (self.profile, self.timing))
        if self._cfg is not None and self._cfg[1] == key:
            self._cfg = (now, key, self._cfg[2])
            return self._cfg[2]
        prof = _yaml(self.profile)
        cap = _f((prof.get("control") or {}).get("max_joint_vel_rad_s"))
        cfg = _yaml(self.timing)
        for k in ("speed_scale", "vel_margin"):
            e = self.env.get("ROPLAY_" + k.upper())
            if e:
                try:
                    cfg[k] = float(e)
                except ValueError as swx:
                    swallowed("ramp: speed setting in the environment is not a number", swx, logger="roplay.console")
        scale = _f(cfg.get("speed_scale"))
        scale = 1.0 if scale is None else scale
        margin = min(_f(cfg.get("vel_margin")) or 0.95, 0.97)  # as roplay.motion.timing.limits
        sc = prof.get("speed_classes") or {}  # (the profile's phase speeds; NEAR caps them at `cap`)
        classes = {n: {"vel_rad_s": _f((sc.get(n) or {}).get("vel_rad_s")),
                       "accel_rad_s2": _f((sc.get(n) or {}).get("accel_rad_s2"))}
                   for n in ("transit", "approach", "contact") if isinstance(sc.get(n), dict)}
        # (no ROPLAY_OPERATOR_ONLY here: the console's environment is not the arm's; the arm says its own mode)
        out = {"profile_cap_rad_s": cap, "speed_scale": scale, "vel_margin": margin,
               "accel_rad_s2": _f(sc.get("near_accel_rad_s2")),  # (at NEAR; each class's own: speed_classes)
               "plan_vel_rad_s": round(cap * margin * scale, 3) if cap is not None else None,
               "speed_classes": classes,
               "operator_link_speed_m_s": _f((prof.get("speed_caps") or {}).get("operator_link_speed_m_s"))}
        self._cfg = (now, key, out)
        return out

    def last_run(self) -> Optional[Dict[str, Any]]:
        """The newest real run's receipt (a1 pick_place --real, a4 *_real.json), re-listed every 10 s."""
        now = self.clock()
        if self._last is not None and now - self._last[0] < 10.0:
            return self._last[1]
        best: Optional[Dict[str, Any]] = None
        for p in last_files(self.data, 6):
            x = self.files.json(p)
            r = receipt_of(x, os.path.basename(p))
            if r is not None:
                best = r
                break
        self._last = (now, best)
        return best

    def status(self) -> Dict[str, Any]:
        """The cap in force: the arm process's own (source "arm") while one publishes and runs, else the profile's
        NEAR cap (source "profile": where a new arm process starts), with why (`arm_note`)."""
        out: Dict[str, Any] = dict(self.config())
        out.update(cap_rad_s=out["profile_cap_rad_s"], source="profile", mode=None, classes_now=None, link_limit_m_s=None,
                   person=None, person_watch=None, person_why=None, operator_only=None, lookahead=None,
                   updated_age_s=None, stale=None, arm_note=None)
        a = self.arm.read()
        if a is not None and a.get("alive") is False:
            out["arm_note"] = f"the arm process (pid {a.get('pid')}) ended {_ago(a.get('age_s'))}: a new one starts at NEAR"
        elif a is not None and isinstance(a.get("speed"), dict):
            sp = a["speed"]
            per = sp.get("person") or {}
            out.update(source="arm", cap_rad_s=_f(sp.get("cap_rad_s")), mode=sp.get("mode"),
                       classes_now=sp.get("classes") or {}, link_limit_m_s=_f(sp.get("link_limit_m_s")),
                       person=per.get("state"), person_watch=bool(per.get("watch")), person_why=per.get("why"),
                       operator_only=bool(sp.get("operator_only")), lookahead=a.get("lookahead"),
                       servo_ceiling_rad_s=_f(sp.get("servo_ceiling_rad_s")), who=a.get("who"), pid=a.get("pid"),
                       updated_age_s=a.get("age_s"), stale=bool(a.get("moving_stale")))
            if out["cap_rad_s"] is None:
                out["cap_rad_s"] = out["profile_cap_rad_s"]
        elif a is not None and a.get("error"):
            out["arm_note"] = f"the arm's status failed: {a['error']}"
        else:
            out["arm_note"] = "no arm process publishing (no real-arm session): a new one starts at NEAR"
        out["last_run"] = self.last_run()
        return out


def last_files(data: str, n: int) -> List[str]:
    """The newest `n` run logs in a1 / a4 (no trajectories, gate files or stop tests), newest first."""
    ps = []
    for kind in ("a1", "a4"):
        for p in glob.glob(os.path.join(data, kind, "2*.json")):
            b = os.path.basename(p)
            if b.endswith((".traj.json", ".gate.json")):
                continue
            ps.append((_stamp(b) or "", p))
    ps.sort(reverse=True)
    return [p for _, p in ps[:n]]


def receipt_of(x: Any, name: str) -> Optional[Dict[str, Any]]:
    """The real run's safety receipt in one run log (a1: real.safety; a4: safety_now), or None (twin only)."""
    if not isinstance(x, dict):
        return None
    if isinstance(x.get("real"), dict) and isinstance(x["real"].get("safety"), dict):
        s, t, kind = x["real"]["safety"], x.get("t"), "a1"
        ok = x["real"].get("ok")
    elif x.get("real") is True and isinstance(x.get("safety_now"), dict):
        s, t, kind, ok = x["safety_now"], x.get("t"), "a4", None
    else:
        return None
    return {"file": f"{kind}/{name}", "t": t if isinstance(t, str) else None, "stamp": _stamp(name),
            "speed_cap_rad_s": _f(s.get("speed_cap_rad_s")), "top_speed_rad_s": _f(s.get("top_speed_rad_s")),
            "requested_top_speed_rad_s": _f(s.get("requested_top_speed_rad_s")),
            "tube_max_mrad": _f(s.get("tube_max_mrad")), "clipped_ticks": int(s.get("clipped_ticks") or 0),
            "violations": [str(v) for v in (s.get("violations") or [])][:5], "stops": len(s.get("stops") or []),
            "safety_ok": s.get("ok") if isinstance(s.get("ok"), bool) else None, "run_ok": ok}


# ---- the ramp checklist ------------------------------------------------------------------------------------
STEP_TITLES = {
    "deploy": "Deploy check",
    "drops": "Drop-check frames",
    "grips": "Grip tries",
}


def _speed_id(cap: float) -> str:
    return f"speed_{cap:.2f}".rstrip("0").rstrip(".")


def _worst(vs: List[str]) -> str:
    for v in ("fail", "warn", "partial", "pass"):
        if v in vs:
            return v
    return "none"


class Ramp:
    def __init__(self, data: str, repo: Optional[str] = ROOT, local_path: Callable[[Optional[str]], Optional[str]] = lambda p: p,
                 writable: bool = True):
        self.data, self.repo, self.local_path, self.writable = data, repo, local_path, writable
        self.files = _Files()
        self._git: Optional[Tuple[float, Dict[str, Any]]] = None

    # -- sources
    def _run_logs(self) -> List[Tuple[str, str, Any]]:
        """(stamp, path, json) of every a1 / a4 run log."""
        out = []
        for kind in ("a1", "a4"):
            for p in glob.glob(os.path.join(self.data, kind, "2*.json")):
                b = os.path.basename(p)
                if b.endswith((".traj.json", ".gate.json")):
                    continue
                out.append((_stamp(b) or "", p, self.files.json(p)))
        out.sort(key=lambda r: r[0])
        return out

    def _stop_tests(self) -> List[Tuple[str, str, Any]]:
        out = []
        for p in glob.glob(os.path.join(self.data, "a1", "stop_test_*.json")):
            out.append((_stamp(os.path.basename(p)) or "", p, self.files.json(p)))
        out.sort(key=lambda r: r[0])
        return out

    def _grips(self) -> List[Dict[str, Any]]:
        return [r for r in self.files.jsonl(os.path.join(self.data, "a3", "grips.jsonl")) if r.get("source") == "robot"]

    def days(self) -> List[str]:
        ds = {s[:8] for s, _, _ in self._run_logs() + self._stop_tests() if s}
        ds |= {s[:8] for r in self._grips() if (s := _t_stamp(r.get("t")))}
        return sorted(ds, reverse=True)

    # -- steps
    def git(self) -> Dict[str, Any]:
        """The console's checkout (cached 30 s): HEAD, its subject, uncommitted edits in roplay/ configs/ scripts/."""
        if self.repo is None:
            return {"available": False, "why": "replay: the copy has no checkout"}
        now = time.time()
        if self._git is not None and now - self._git[0] < 30:
            return self._git[1]

        def run(*a: str) -> Optional[str]:
            try:
                r = subprocess.run(["git", "-C", self.repo, *a], capture_output=True, text=True, timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                return None
            return r.stdout.strip() if r.returncode == 0 else None

        head = run("log", "-1", "--format=%h %cI %s")
        if head is None:
            out = {"available": False, "why": f"{self.repo} is not a git checkout"}
        else:
            dirty = run("status", "--porcelain", "--", "roplay", "configs", "scripts")
            sha, when, subject = (head.split(" ", 2) + ["", ""])[:3]
            out = {"available": True, "head": sha, "when": when, "subject": subject, "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
                   "dirty": [ln[3:] for ln in (dirty or "").splitlines() if ln.strip()][:20]}
        self._git = (now, out)
        return out

    def deploy(self) -> Dict[str, Any]:
        g = self.git()
        if not g.get("available"):
            return {"verdict": "none", "why": g.get("why"), "rows": []}
        twins = sorted(glob.glob(os.path.join(self.repo or "", "data", "twin", "g2", "mj*", "g2.xml.source")))
        rows = [{"what": "code", "value": f"{g['head']} ({g.get('branch') or '?'}) {g['subject']}", "verdict": "pass"},
                {"what": "uncommitted edits", "value": ", ".join(g["dirty"]) or "none",
                 "verdict": "fail" if g["dirty"] else "pass"},
                {"what": "twin model", "value": ", ".join(os.path.relpath(p, self.repo) for p in twins) or "not built here",
                 "verdict": "pass" if twins else "fail"}]
        bad = [r["what"] for r in rows if r["verdict"] == "fail"]
        return {"verdict": "fail" if bad else "pass", "why": ("not ready: " + ", ".join(bad)) if bad else
                f"{g['head']}, clean, twin model present (run robot_day_twin_check.py for the stamp)", "rows": rows}

    def speeds(self, day: str) -> List[Dict[str, Any]]:
        caps: Dict[float, Dict[str, list]] = {c: {"stops": [], "runs": []} for c in SPEED_STEPS}
        for s, p, x in self._stop_tests():
            if not s.startswith(day) or not isinstance(x, dict):
                continue
            cap = round(_f(x.get("speed_cap_rad_s")) or _f(x.get("cap_rad_s")) or STOP_TEST_CAP, 2)
            stops = [st for st in (x.get("stops") or []) if isinstance(st, dict)]
            halt = max((_f(st.get("halt_ms")) or 0.0 for st in stops), default=None)
            travel = max((_f(st.get("travel_mrad")) or 0.0 for st in stops), default=None)
            lag = max((_f(st.get("lag")) or 0.0 for st in stops), default=None)
            limit = _f(x.get("limit_ms")) or 400.0
            ok = bool(x.get("ok")) and halt is not None and halt < limit
            caps.setdefault(cap, {"stops": [], "runs": []})["stops"].append({
                "file": f"a1/{os.path.basename(p)}", "t": x.get("t"), "n": len(stops), "halt_ms_max": halt,
                "limit_ms": limit, "travel_mrad_max": travel, "lag_rad_max": lag, "health_after": x.get("health_after") or [],
                "verdict": "pass" if ok else "fail"})
        for s, p, x in self._run_logs():
            if not s.startswith(day):
                continue
            r = receipt_of(x, os.path.basename(p))
            if r is None or r["speed_cap_rad_s"] is None:
                continue
            tube = r["tube_max_mrad"]
            v = "fail" if (r["safety_ok"] is False or r["violations"]) else \
                "warn" if (tube is not None and tube >= LAG_WARN_MRAD) or r["clipped_ticks"] else "pass"
            caps.setdefault(round(r["speed_cap_rad_s"], 2), {"stops": [], "runs": []})["runs"].append(dict(r, verdict=v))
        out = []
        for cap in sorted(caps):
            st, runs = caps[cap]["stops"], caps[cap]["runs"]
            brake = "none" if not st else _worst([x["verdict"] for x in st])
            lag = "none" if not runs else _worst([x["verdict"] for x in runs])
            if "fail" in (brake, lag):
                v = "fail"
            elif brake == "pass" and lag in ("pass", "warn"):
                v = "warn" if lag == "warn" else "pass"
            elif brake == "none" and lag == "none":
                v = "none"
            else:
                v = "partial"
            tubes = [x["tube_max_mrad"] for x in runs if x["tube_max_mrad"] is not None]
            why = (f"braking: {len(st)} stop test{'s' * (len(st) != 1)}"
                   + (f", worst halt {max(x['halt_ms_max'] or 0 for x in st):.0f} ms" if st else " (none yet)")
                   + f"; lag: {len(runs)} real run{'s' * (len(runs) != 1)}"
                   + (f", worst tube {max(tubes):.1f} mrad" if tubes else " (none yet)"))
            out.append({"id": _speed_id(cap), "title": f"Speed {cap:.2f} rad/s: braking + lag", "cap_rad_s": cap,
                        "verdict": v, "braking": brake, "lag": lag, "why": why, "stops": st, "runs": runs[-20:]})
        return out

    def drops(self, day: str) -> Dict[str, Any]:
        rows = []
        for s, p, x in self._run_logs():
            if not s.startswith(day) or not isinstance(x, dict) or not os.path.basename(p).endswith("_real.json"):
                continue
            for d in ((x.get("out") or {}).get("drops") or []):
                if not isinstance(d, dict):
                    continue
                fp = self.local_path(d.get("frames")) if isinstance(d.get("frames"), str) else None
                rows.append({"session": f"a4/{os.path.basename(p)}", "item": d.get("item"), "word": d.get("word"),
                             "where": d.get("where"), "why": d.get("why"), "secs": _f(d.get("secs")),
                             "frames": os.path.basename(fp) if fp else None, "frames_here": bool(fp and os.path.isfile(fp)),
                             "verdict": "pass" if fp and d.get("where") not in (None, "unchecked") else "fail"})
        npz = sorted(os.path.basename(p) for p in glob.glob(os.path.join(self.data, "a4", "drops", f"{day}_*.npz")))
        if not rows:
            v, why = "none", ("no drop checked in a real session yet" + (f" ({len(npz)} frame pairs saved)" if npz else ""))
        else:
            good = sum(r["verdict"] == "pass" for r in rows)
            v = "pass" if good == len(rows) else "fail" if good == 0 else "partial"
            why = f"{good} of {len(rows)} drops checked with both frames saved; " + ", ".join(
                f"{r['item']}: {r['where']}" for r in rows[-6:])
        return {"verdict": v, "why": why, "rows": rows[-30:], "frames": npz[-30:]}

    def grips(self, day: str) -> Dict[str, Any]:
        rows = []
        for r in self._grips():
            s = _t_stamp(r.get("t"))
            if not s or not s.startswith(day):
                continue
            res = r.get("result")
            rows.append({"t": r.get("t"), "item": r.get("item"), "kind": r.get("kind"), "grip": r.get("grip"),
                         "result": res, "gap_m": _f(r.get("gap_m")), "item_width_m": _f(r.get("item_width_m")),
                         "verdict": "pass" if res == "held" else "fail"})
        if not rows:
            return {"verdict": "none", "why": "no real grip logged yet (a3/grips.jsonl)", "rows": []}
        held = sum(r["verdict"] == "pass" for r in rows)
        v = "pass" if rows[-1]["verdict"] == "pass" and held == len(rows) else "fail" if held == 0 else "partial"
        return {"verdict": v, "why": f"{held} of {len(rows)} held; last: {rows[-1]['grip']} {rows[-1]['result']}",
                "rows": rows[-30:]}

    # -- notes
    def notes(self) -> Dict[str, Any]:
        x = self.files.json(os.path.join(self.data, NOTES_FILE))
        return x if isinstance(x, dict) else {}

    def add_note(self, day: str, step: str, verdict: Optional[str], text: str, now: Optional[float] = None) -> Dict[str, Any]:
        """The operator's result for one step on one day (verdict pass / fail / skip / none, a line of text).
        Kept with every earlier note for that step (history). Writes $ROPLAY_DATA/ramp_notes.json only."""
        if not self.writable:
            raise PermissionError("read-only (replay)")
        if not re.match(r"^\d{8}$", day or "") or not re.match(r"^[\w.]{1,40}$", step or ""):
            raise ValueError("bad day or step")
        if verdict not in (*VERDICTS, None):
            raise ValueError(f"verdict must be one of {VERDICTS} or none")
        text = str(text or "")[:1000]
        allx = dict(self.notes())
        days = dict(allx.get(day) or {})
        old = dict(days.get(step) or {})
        hist = list(old.get("history") or [])
        if old.get("t"):
            hist.append({k: old.get(k) for k in ("verdict", "text", "t")})
        days[step] = {"verdict": verdict, "text": text, "t": now if now is not None else time.time(), "history": hist[-20:]}
        allx[day] = days
        p = os.path.join(self.data, NOTES_FILE)
        tmp = p + ".tmp"
        with open(tmp, "w") as f:
            json.dump(allx, f, indent=1)
        os.replace(tmp, p)
        return days[step]

    # -- the page
    def status(self, day: Optional[str] = None) -> Dict[str, Any]:
        days = self.days()
        today = time.strftime("%Y%m%d")
        if day is None or not re.match(r"^\d{8}$", day):
            day = days[0] if days else today
        notes = (self.notes().get(day) or {})
        steps = [{"id": "deploy", "title": STEP_TITLES["deploy"], **self.deploy()}]
        steps += self.speeds(day)
        steps.append({"id": "drops", "title": STEP_TITLES["drops"], **self.drops(day)})
        steps.append({"id": "grips", "title": STEP_TITLES["grips"], **self.grips(day)})
        for s in steps:
            s["auto"] = s.pop("verdict")
            s["note"] = notes.get(s["id"])
            nv = (s["note"] or {}).get("verdict")
            s["verdict"] = nv if nv in VERDICTS else s["auto"]
        return {"day": day, "days": sorted(set(days) | {today}, reverse=True), "writable": self.writable,
                "steps": steps, "lag_warn_mrad": LAG_WARN_MRAD}
