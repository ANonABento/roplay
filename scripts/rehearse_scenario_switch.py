"""Rehearse scenario switching on the Mac: the real live sessions (twin arm, twin / fake nav, the rally twin), the real
BrainVoice and switcher, a rule-based stand-in for the LLM (so the run measures the switching, not the model), text in
place of the mic. No robot. docs/research/scenario_switch.md section 6 quotes its output.

    .venv/bin/python scripts/rehearse_scenario_switch.py --out results/scenario_switch/rehearsal_1217.json
    #   --rally dry|twin   the rally stack's stages: timed stand-ins (default) or each stage's --twin subprocess
    #   --nav fake|twin    the follow's driver: real_nav on the fake vendor GDK (default) or the twin's walker
    #   --picks twin|stand-in   demo 1's picks: the twin's own (slow, CPU) or stand-ins that move the item to the bin

Script (what the person says, in order):
    (auto start in social)
    "Hey, let's play ping pong"                              -> switch_scenario(ping_pong): the rally stack starts
    "stop"                                                   -> no LLM: the rally stops; on_stop back -> social
    "Can you clean up the table?"                            -> switch_scenario(demo1_tabletop)
    "Finish cleaning up the table, and then follow me"       -> order(everything), switch_scenario(follow, after),
                                                                fetch: the table's routine runs; follow starts after it
    "stop"                                                   -> no LLM: the follow stops; back to the table
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import resource
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def rule_decider():
    """A stand-in for the LLM: the calls a good model makes for each line (one decision per step)."""
    from roplay.orchestrator.decider import Decision, ScriptedDecider

    def decide(msgs):
        i = max(k for k, m in enumerate(msgs) if m["role"] == "user")
        text = str(msgs[i]["content"]).lower()
        step = sum(1 for m in msgs[i + 1:] if m["role"] == "assistant")
        tools_seen = " ".join(str(m.get("content", "")) for m in msgs[i + 1:] if m["role"] == "tool")
        if "ping pong" in text:
            return [Decision("Yes! Let's play.", "switch_scenario", {"to": "ping_pong", "when": "now"}),
                    Decision("")][min(step, 1)]
        if "then follow" in text:
            seq = [Decision("Sure.", "order", {"items": "everything"}),
                   Decision("", "switch_scenario", {"to": "follow", "when": "after"}),
                   Decision("", "fetch", {"item": "everything"}),
                   Decision("The table's clear; I'll follow you now.")]
            return seq[min(step, 3)]
        if "clean up the table" in text:
            return [Decision("Okay, to the table.", "switch_scenario", {"to": "demo1_tabletop", "when": "now"}),
                    Decision("")][min(step, 1)]
        return Decision("Okay." if not tools_seen else "")
    return ScriptedDecider(decide)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--rally", choices=["dry", "twin"], default="dry")
    ap.add_argument("--nav", choices=["fake", "twin"], default="fake")
    ap.add_argument("--picks", choices=["twin", "stand-in"], default="twin")
    ap.add_argument("--play-s", type=float, default=3.0, help="how long ping pong plays before the stop word")
    ap.add_argument("--follow-s", type=float, default=4.0, help="how long the follow runs before the stop word")
    a = ap.parse_args(argv)
    data = Path(tempfile.mkdtemp(prefix="switch_rehearsal_"))
    os.environ.update({"ROPLAY_DATA": str(data), "ROPLAY_NAV": "1", "ROPLAY_SIGHT": "0", "ROPLAY_SPEECH_SIGHT": "0",
                       "ROPLAY_READBACK": "0", "ROPLAY_IDLE": "0"})
    if a.nav == "fake":
        os.environ["ROPLAY_NAV_DRIVER"] = "fake"
    logging.basicConfig(level=logging.INFO, format="%(relativeCreated)8.0f %(message)s",
                        handlers=[logging.FileHandler(data / "rehearsal.log"), logging.StreamHandler(sys.stderr)])
    for noisy in ("roplay.voice",):
        logging.getLogger(noisy).setLevel(logging.INFO)

    from roplay.storage.schemas import Receipt
    from roplay.switch import live as L
    from roplay.switch.models import rss_mb
    from roplay.switch.registry import registry
    from roplay.switch.switcher import ScenarioSwitcher

    dec = rule_decider()
    scene = data / "scene.yaml"
    scene.write_text((ROOT / "data/robot/a4/demo_table.yaml").read_text())  # (data/ read only: a copy)

    if a.picks == "stand-in":
        from roplay.sim.skills import SimSkills

        def pick(self, obj, _again=True):
            self.held = type("H", (), {"item": obj.object_id, "arm": "right", "extents": (0.05, 0.05, 0.05),
                                       "picked_from": None})()
            self.r.advance(1.0)
            return self._rc("pick", "done", f"Holding {obj.object_id}.", self.r.now())

        def discard(self, obj):
            b = self.r.venue.bin
            j = next(k for k in range(self.r.m.njnt) if self.r.m.jnt_bodyid[k] == self.r.m.body(obj.object_id).id)
            q = int(self.r.m.jnt_qposadr[j])
            self.r.d.qpos[q:q + 3] = [b.pose.x, b.pose.y, b.z + 0.08]
            self.r.d.qpos[q + 3:q + 7] = [1, 0, 0, 0]
            self.r.advance(0.8)
            self.held = None
            return self._rc("discard", "done", f"{obj.object_id} in the bin.", self.r.now())
        SimSkills.pick, SimSkills.discard = pick, discard  # (this process only: the rehearsal's stand-ins)

    build = make_build(dec, scene)
    reg = registry()
    sw = ScenarioSwitcher(reg, build, proc_kw={"rally_stack": {"mode": a.rally}})
    return run(a, data, sw, L, rss_mb)


def make_build(dec, scene):
    """build(spec) -> (respond, session): the live sessions the pinned starts build (twin arm, fake gesture player)."""
    from roplay.storage.schemas import Receipt
    from roplay.voice.brain_link import BrainVoice

    def player(brain, robot, skills):
        brain.tb.skills.act = lambda clip: Receipt(tool="act", args={"clip": clip}, status="done", say="ok")
        return ["wave", "nod"]

    def build(spec):
        if spec.kind == "table":
            from roplay.voice.table_live import TableLive

            t = TableLive.open(str(scene), "default", dec, arm="twin", eyes="twin")
            r = BrainVoice(t.brain)
            r.job_items = t.item_words
            return r, t
        if spec.kind == "social":
            from roplay.social.session_live import SocialLive

            s = SocialLive.open("default", dec, arm="twin", player=player, frames=None)
            d = getattr(s.nav, "driver", None)
            if d is not None and hasattr(d, "walker") and d.walker is None:  # (--nav twin: a person to follow)
                import math

                from roplay.runtime.navigation.twin_drive import Walker

                x, y, yaw = d.base.pose
                ahead = [(x + r * math.cos(yaw), y + r * math.sin(yaw)) for r in (1.0, 2.0, 3.0, 4.0)]
                d.walker = Walker(points=ahead, speed=0.5, start_s=0.5)
            return BrainVoice(s.brain), s
        from roplay.rally.live import RallyLive

        rl = RallyLive.open("default", dec)
        return rl.voice, rl
    return build


def run(a, data, sw, L, rss_mb):
    voice, table = L.wire_voice(sw, auto=True)
    said = []
    from roplay.voice.brain_link import set_off_turn_speaker

    set_off_turn_speaker(lambda line: said.append(("off-turn", line)))
    timeline = []
    t_run = time.perf_counter()
    ru0 = resource.getrusage(resource.RUSAGE_SELF)

    def mark(what, **kw):
        e = {"t": round(time.perf_counter() - t_run, 3), "what": what, "active": sw.active.id if sw.active else None,
             "rss_mb": round(rss_mb(), 1), **kw}
        timeline.append(e)
        print(json.dumps(e), file=sys.stderr)
        return e

    def say(text, wait_s=60.0):
        t0 = time.perf_counter()
        pieces = list(voice.stream(text))
        r = voice._target()
        w = getattr(r, "_worker", None)
        if w is not None:
            w.join(wait_s)
        said.append((text, "".join(pieces)))
        return mark(f"said {text!r}", reply="".join(pieces).strip(), turn_s=round(time.perf_counter() - t0, 3))

    def until(cond, timeout, what):
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            if cond():
                return mark(what, waited_s=round(time.perf_counter() - t0, 3))
            time.sleep(0.01)
        return mark(what + " (TIMED OUT)", waited_s=timeout, failed=True)

    try:
        rep = sw.enter("social")
        mark("auto start", total_s=round(rep.total_s, 3))
        # 1. ping pong
        e = say("Hey, let's play ping pong")
        until(lambda: sw.active.id == "ping_pong" and "rally" in sw.manager.managed, 60, "ping pong running")
        time.sleep(a.play_s)
        rally = sw.manager.managed.get("rally")
        mark("rally status", status=rally.status() if rally else None)
        t0 = time.perf_counter()
        voice.stop_heard("stop")  # (what the loop does with a bare "stop": no LLM)
        stop_call_ms = 1e3 * (time.perf_counter() - t0)
        until(lambda: "rally" not in sw.manager.managed, 5, "rally stopped")
        until(lambda: sw.active.id == "social" and not sw.switching.is_set(), 30, "back to social")
        mark("stop word", stop_call_ms=round(stop_call_ms, 2))
        # 2. demo 1, then follow
        say("Can you clean up the table?")
        until(lambda: sw.active.id == "demo1_tabletop" and not sw.switching.is_set(), 120, "at the table")
        e = say("Finish cleaning up the table, and then follow me", wait_s=900)
        tb = table.brain.tb
        mark("table after the turn", missing=list(tb._missing()), delivered=list(getattr(tb, "delivered", [])))
        until(lambda: sw.active.id == "follow" and not sw.switching.is_set(), 120, "follow scenario active")
        until(lambda: "follow" in sw.manager.managed or sw.reports[-1].started, 10, "follow process started")
        mark("follow start receipt", started=sw.reports[-1].started)
        time.sleep(a.follow_s)
        f = sw.manager.managed.get("follow")
        mark("follow status", status=f.status() if f else None)
        t0 = time.perf_counter()
        voice.stop_heard("stop")
        stop_call_ms = 1e3 * (time.perf_counter() - t0)
        until(lambda: "follow" not in sw.manager.managed, 5, "follow stopped")
        until(lambda: sw.active.id == "demo1_tabletop" and not sw.switching.is_set(), 30, "back to the table")
        mark("stop word", stop_call_ms=round(stop_call_ms, 2))
    finally:
        ru1 = resource.getrusage(resource.RUSAGE_SELF)
        reports = [r.as_dict() for r in sw.reports]
        out = {"args": vars(a), "timeline": timeline, "switches": reports, "said": said,
               "cpu_s": round((ru1.ru_utime + ru1.ru_stime) - (ru0.ru_utime + ru0.ru_stime), 2),
               "max_rss_mb": round(ru1.ru_maxrss / (1024 * 1024 if sys.platform == "darwin" else 1024), 1),
               "manager_ended": list(sw.manager.ended_runs), "log": str(data / "rehearsal.log")}
        sw.close()
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(out, indent=1, default=str))
        print(json.dumps({"switches": [{k: r[k] for k in ("from", "to", "ok", "total_s", "built", "steps_s")}
                                       for r in reports], "cpu_s": out["cpu_s"], "max_rss_mb": out["max_rss_mb"]},
                         indent=1))
    return 0 if not any(e.get("failed") for e in timeline) else 1


if __name__ == "__main__":
    sys.exit(main())
