"""The greeting demo with the glance as the robot's social sense (2026-12-10, "the glance is the brain"):

    a person walks up to the table and waves      -> a sight turn: the brain sees the strip, answers with a line
                                                     and/or act(<gesture>) -> the modular gesture plays
    they ask for the can in the bin               -> speech turns as before (order, fetch)
    while it picks they ask about the weather     -> the arm slows, chat, answered beside the task (as before)
    they say thank you and bow                    -> a sight turn sees the bow (the near gate: the bow changes the
                                                     view within R at once) -> a bow back, or what has room
    (--walker X) someone walks back and forth behind the counter X m away the whole time -> no glance from them

When to glance: the near gate (roplay.social.near_gate, configs/social/glance_policy.yaml): something changed within R
of the robot since the last glance (the twin's head depth, registered; the robot's own body cut out), at most once per
gap. No pose model. Sight turns go to Gemma 4 26B-A4B
(the decider's model) on this Mac (mlx-vlm's local OpenAI-style server; offline; nothing leaves the Mac); speech turns
to the stand-in decider (roplay.orchestrator.next.gold), as in the first greeting run.

Time: the twin's clock does not see the Mac's model time (a 3-frame sight turn takes ~5-10 s here). Each sight turn
takes the ESTIMATED Thor time on the twin's clock (`thor_sight_s`: the published Edge-LLM ViT and prefill for this
model, our measured decode steps; data/social/thor_published.yaml); each speech decision the Thor's measured median
(0.46 s), as before. Gestures from ~/roplay_data/gestures/registry_modular at the `near` caps.

Scene "working" (`--scene working`, 2026-12-10b): the robot is already at work (a job given before the person comes:
`WORKING_ORDER`) when the person walks up and says hi; then asks what it is doing; then says thank you and bows. Every
line lands while the arm works, so the chat-while-working lanes answer it (the soft pause, the side talk) and the body
lane plays, layers or substitutes the gesture; the glance is blind while the arms or head move. `--speech gemma`: the
speech turns and the side talk are Gemma too (the sight turns' server, the robot decider's own request settings), not
the stand-in, so the words and gestures are the model's own.

    ~/.venvs/roplay-eyes/bin/python -m mlx_vlm.server --host 127.0.0.1 --port 8097 --model <repo>   (offline)
    python -m roplay.social.greeting --sense glance --out ~/roplay_data/social/greeting_glance_1210
    python -m roplay.social.greeting --sense glance --scene working --speech gemma --walker 3.5 --out <dir>
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml

from roplay.orchestrator.reflex import WORD_S, Ears
from roplay.social.greeting import (ARM_ACTIVITIES, BOW, BOW_AFTER_S, DECIDER_S, GAZE_PITCH, SPOT, WALK, DemoCustomer,
                                    Recorder, TimedDecider)

REPO = Path(__file__).resolve().parents[2]
THOR = REPO / "data" / "social" / "thor_published.yaml"
WAVE = ("111", "111_37", 120.0)  # CMU 111_37 "Wave"
WAVE_AFTER_S = 1.0  # the person starts waving this long after they stop walking
ASK_AFTER_S = 1.5  # ... and asks for the can this long after the robot's greeting gesture ends
ASK_ANYWAY_S = 90.0  # ... or this long after they stopped, if the robot did not react (the demo goes on)
REGISTRY_MODULAR = Path(os.environ.get("ROPLAY_GESTURE_DATA", Path.home() / "roplay_data" / "gestures")) / "registry_modular"
SIGHT_URL = "http://127.0.0.1:8097/v1/chat/completions"
SIGHT_MODEL = "lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit"
CHARS_PER_TOKEN = 4.0  # the request's text, in tokens (an estimate for the prefill share only)
WALKER_DEMO_S = 120.0  # the walker's choreography covers this much twin time (the demo runs ~60 s)
SCENES = ("wave", "working")
SPEECH = ("gold", "gemma")
# scene "working": the job the robot is doing when the person comes (given before the scene: the person did not say it)
WORKING_ORDER = "Please put the can in the bin."
WORKING_WALK_AT_S = 4.0  # the person starts walking up this long after the job was given (the first pick is under way)
HI_AFTER_S = 0.8  # they say hi this long after they stop (greeting.py's first run)
WORKING_LINES = ("Hi there!", "What are you working on?", "Thank you so much!")
WORKING_TAIL_S = 12.0  # after the last line and the job: the robot idle, the person standing, the walker walking


class WholeReply:
    """A decider whose replies are taken whole, then said (its `stream` is the whole decision as one stream).
    Streamed replies leaked the call's name into the speech ("...today!\\n\\nact": seen on this Mac, 12-10); that was our
    stream parser on any server, Edge-LLM included (the name went out before the "(" arrived), fixed 12-11 by the speech
    rule (roplay.models.dialects.written_calls). The twin's clock gets the decision time from TimedDecider either way.
    Logs every call (wall seconds, what was said and called)."""

    def __init__(self, inner, clock):
        self.inner, self.clock = inner, clock
        self.stop: List[str] = []
        self.calls: List[Dict] = []

    def decide(self, messages, tools):
        t0 = time.time()
        d = self.inner.decide(messages, tools)
        last = messages[-1].get("content") if messages else ""
        self.calls.append({"t_twin": round(self.clock(), 3), "mac_s": round(time.time() - t0, 2),
                           "asked": (last if isinstance(last, str) else "")[:160], "say": d.say,
                           "calls": [list(c) for c in (d.calls or ([(d.tool, d.args)] if d.tool else []))]})
        return d

    def open_chunks(self, messages, tools):
        from roplay.orchestrator.decider import ScriptedDecider

        return ScriptedDecider(lambda m: self.decide(m, tools)).open_chunks(messages, tools)

    def stream(self, messages, tools, max_sentences: int = 3, soft_chars: int = 160):
        from roplay.orchestrator.decider import ScriptedDecider

        return ScriptedDecider(lambda m: self.decide(m, tools)).stream(messages, tools, max_sentences, soft_chars)


def thor_sight_s(k: int, gen_tokens: int, text_chars: int, path: Path = THOR) -> float:
    """ESTIMATED time of one sight turn on the Thor (s): the published ViT per image and batch-1 prefill rate for this
    model on Edge-LLM (the images, the request text and the state block are new tokens; the system prompt and the
    history are a cached prefix), our measured decode steps (data/social/thor_published.yaml)."""
    d = yaml.safe_load(path.read_text())
    p, m = d["published"], d["measured"]
    new = k * p["vit_tokens_per_image"] + text_chars / CHARS_PER_TOKEN
    steps = math.ceil((max(1, gen_tokens) + 1) / m["tokens_per_step"])
    return (k * p["vit_ms_per_image"] + new * p["prefill_ms"] / p["prefill_tokens"] + steps * m["decode_step_ms"]
            + m["overhead_ms"]) / 1000.0


def _is_sight(messages) -> bool:
    c = messages[-1].get("content") if messages else None
    return isinstance(c, list) and any(isinstance(x, dict) and x.get("type") == "image_url" for x in c)


class SightRouter:
    """Speech turns -> `text` (the stand-in, timed as before); sight turns (a request carrying frames) -> `sight` (the
    VLM), whose answer then takes its estimated Thor time on the twin's clock. Logs every sight call (wall time,
    tokens, the estimate)."""

    def __init__(self, text, sight, skills):
        self.text, self.sight, self.sk = text, sight, skills
        self.stop: List[str] = []
        self.calls: List[Dict] = []
        self.last_estimate_s: Optional[float] = None  # the sight lane logs it as the glance's est_ms

    def decide(self, messages, tools):
        if not _is_sight(messages):
            return self.text.decide(messages, tools)
        t0 = time.time()
        d = self.sight.decide(messages, tools)
        u = d.raw or {}
        parts = messages[-1]["content"]
        k = sum(1 for x in parts if x.get("type") == "image_url")
        chars = sum(len(x.get("text", "")) for x in parts if x.get("type") == "text")
        est = thor_sight_s(k, int(u.get("completion_tokens") or 2), chars)
        self.sk.wait(est)
        self.last_estimate_s = est
        self.calls.append({"t_twin": round(self.sk.now(), 3), "mac_s": round(time.time() - t0, 2), "thor_est_s": round(est, 3),
                           "prompt_tokens": u.get("prompt_tokens"), "gen_tokens": u.get("completion_tokens"),
                           "content": d.say, "calls": [list(c) for c in (d.calls or [])]})
        return d

    def open_chunks(self, messages, tools):
        return self.text.open_chunks(messages, tools)

    def stream(self, messages, tools, max_sentences: int = 3, soft_chars: int = 160):
        return self.text.stream(messages, tools, max_sentences, soft_chars)


def build(persona: str = "rookie", out: Optional[Path] = None, bow: str = "with_thanks",
          sight_url: str = SIGHT_URL, sight_model: str = SIGHT_MODEL, registry: Path = REGISTRY_MODULAR,
          walker_m: Optional[float] = None, scene: str = "wave", speech: str = "gold"):
    from roplay.orchestrator.decider import OpenAIDecider
    from roplay.orchestrator.next.body_lane import StepHub
    from roplay.orchestrator.next.gold import GoldDecider
    from roplay.orchestrator.next.live_session import live_table_session
    from roplay.orchestrator.reflex import WORD_S
    from roplay.orchestrator.sight import (SightLane, head_arbiter, own_body_mask, twin_depth, twin_frames,
                                           twin_states)
    from roplay.orchestrator.table_bench import SCENE
    from roplay.sim.tabletop import load
    from roplay.skills.registry import SkillRegistry
    from roplay.social.near_twin import WALKER_PREFIX, walker_choreography
    from roplay.social.twin_person import ClipRef, Choreography, TwinPerson, load_clip, place

    meas = load(SCENE)
    walk, fps_w = load_clip(ClipRef(*WALK))
    ch = Choreography(absent_before=False)
    ch.add("walk", WORKING_WALK_AT_S if scene == "working" else 0.0, place(walk, SPOT, np.pi, walk=True), fps_w)
    t_arrive = ch.segments[0].t1
    if scene == "wave":
        wave, fps_v = load_clip(ClipRef(*WAVE))
        ch.add("wave", t_arrive + WAVE_AFTER_S, place(wave, SPOT, np.pi), fps_v)
    person = TwinPerson(ch)
    walker = None
    if walker_m is not None:  # back and forth behind the counter for the whole demo (long enough for any run)
        walker = TwinPerson(walker_choreography(walker_m, WALKER_DEMO_S), prefix=WALKER_PREFIX)
    reg = SkillRegistry.load(registry)
    state: Dict = {}

    def greeted(now: float) -> bool:  # the wave is over, the robot answered it (a sight turn acted after it began) and
        # its gesture is over; or, if it never did, ASK_ANYWAY_S after they stopped
        t_wave, t_wave_end = ch.segments[1].t0, ch.segments[1].t1
        if now < t_wave_end + ASK_AFTER_S:
            return False
        lane = state.get("lane")
        acted = lane is not None and any(r.kind == "acted" and r.t >= t_wave for r in lane.results)
        b = state["s"].body
        playing = b.playing or bool(b.pending)
        last_end = max([x["t"] for x in b.log if x["what"] == "end"] or [0.0])
        return (acted and not playing and now >= last_end + ASK_AFTER_S) or now >= t_arrive + ASK_ANYWAY_S

    def after_fetch(now: float) -> bool:
        done = next((r for r in state["s"].brain.tb.log if r.tool == "fetch" and r.status == "done"), None)
        return done is not None and now >= done.t_end + 2.0

    def answered(text: str):  # the robot answered `text` (said something after it was heard), finished saying it and
        # any gesture it is playing now (a deferred one is not waited for), ASK_AFTER_S ago; or ASK_ANYWAY_S after it
        def hit(now: float) -> bool:
            ln = next((x for x in state["s"].customer.ears.lines if x.text == text), None)
            if ln is None:
                return False
            if now >= ln.onset + ASK_ANYWAY_S:
                return True
            said = [e for e in state["s"].robot.entries("say") if e.t >= ln.ready]
            if not said:
                return False
            end = said[-1].t + WORD_S * len(str(said[-1].data.get("text", "")).split())
            b = state["s"].body
            moving = b.playing or (b.overlay is not None and not b.overlay.done(now))
            return not moving and now >= end + ASK_AFTER_S
        return hit

    if scene == "working":
        hi, ask, thanks = WORKING_LINES
        script = [(0.0, WORKING_ORDER), (t_arrive + HI_AFTER_S, hi), (answered(hi), ask), (answered(ask), thanks)]
    else:
        script = [(greeted, "Could you put the can in the bin, please?"), ("pick:reach", "How was the weather today?"),
                  (after_fetch, "Thank you so much!")]
    gold = GoldDecider(["can", "sock roll"], aliases={"sock": "sock roll"})
    vlm = OpenAIDecider(url=sight_url, model=sight_model, temperature=0.0, max_tokens=60, timeout=600.0,
                        extra={"cache_prompt": None, "chat_template_kwargs": {"enable_thinking": False}})

    def decider_for(sk):
        talk = gold
        if speech == "gemma":  # the robot decider's own request settings (OpenAIDecider defaults, as on the Thor)
            talk = WholeReply(OpenAIDecider(url=sight_url, model=sight_model, timeout=600.0,
                                            extra={"cache_prompt": None, "chat_template_kwargs": {"enable_thinking": False}}),
                              sk.now)
        state["talk"] = talk
        r = SightRouter(TimedDecider(talk, sk, DECIDER_S), vlm, sk)
        state["router"] = r
        return r

    s = live_table_session(meas, persona, [], None, mode="pause_rules", registry=reg,
                           scene_extras=[person.add_to] + ([walker.add_to] if walker is not None else []),
                           customer=DemoCustomer(list(script), Ears()), decider_for=decider_for)
    state["s"] = s
    state["scene"] = scene
    if s.lane.side is not None:
        s.lane.side.decider = state["talk"]
    r = s.robot
    r.d.ctrl[r._act["idx13_head_joint3"]] = GAZE_PITCH
    r._target["idx13_head_joint3"] = GAZE_PITCH
    bow_clip, fps_b = load_clip(ClipRef(*BOW))
    bow_placed = place(bow_clip, SPOT, np.pi)
    posed = {"t": -1.0}

    def direct(now: float) -> None:
        if now - posed["t"] < 1.0 / 60.0:
            return
        posed["t"] = now
        for ln in s.customer.ears.lines:
            if ln.text.startswith("Thank you") and "bow" not in [g.name for g in ch.segments]:
                if bow == "with_thanks":  # bows while saying it (the first run's choreography)
                    ch.add("bow", ln.onset + BOW_AFTER_S, bow_placed, fps_b)
                else:  # "after_reply": bows in silence once the robot's answer to the thanks has been said
                    said = [e for e in r.entries("say") if e.t > ln.onset]
                    if said:
                        end = said[-1].t + WORD_S * len(str(said[-1].data.get("text", "")).split())
                        if now >= end:
                            ch.add("bow", now + BOW_AFTER_S, bow_placed, fps_b)
        person.pose(r.m, r.d, now)
        if walker is not None:
            walker.pose(r.m, r.d, now)

    def arms_moving() -> bool:
        act = s.skills.activity or ""
        arms = any(p in ("l_arm", "r_arm") for p in s.body.busy()) and s.body.playing
        return arms or act.startswith(ARM_ACTIVITIES)

    frames = twin_frames(r)
    lane = SightLane(s.brain, frames, twin_depth(r), twin_states(r, s.customer.ears), arms_moving,
                     out=(out / "sight") if out is not None else None, wall=r.now, own=own_body_mask(),
                     head=head_arbiter(r, r.now))
    state["lane"] = lane
    lane.watch_turns(r.now)
    s.idle_hooks.append(lambda now: (direct(now), lane.tick(now)))
    hub = r.step_watch if isinstance(r.step_watch, StepHub) else StepHub(r)
    hub.add(lambda: direct(r.now()))
    rec = None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        rec = Recorder(r, out / "greeting_glance.mp4", captions=lambda t: captions(s, lane, ch, t),
                       head=lambda: frames()[1])
        hub.add(lambda: rec.tick(r.now()))
    state["walker"] = walker
    return s, person, ch, lane, rec, state


def captions(s, lane, ch, t: float) -> List[str]:
    said = [(e.t, e.data.get("text", "")) for e in s.robot.entries("say") if e.t <= t]
    heard = [ln for ln in s.customer.ears.lines if ln.onset <= t]
    gl = [x for x in lane.log if x.t <= t]
    body = [x for x in s.body.log if x["t"] <= t and x["what"] in ("start", "end", "request", "layer_start", "layer_end")]
    work = (s.skills.activity or "idle").split(":")
    out = [f"twin clock {t:6.1f} s   (video 3x; sight turns: Thor ESTIMATE; gestures at near 0.3 rad/s)"
           f"   person: {ch.doing(t) or 'standing'}   robot: {' '.join(work[:3:2] if len(work) > 2 else work)}"]
    t_walk = ch.segments[0].t0 if ch.segments else 0.0
    who = "person" if not heard or heard[-1].onset >= t_walk or t_walk <= 0.0 else "the job (given before)"
    out.append(f"{who}: " + (f"\"{heard[-1].text}\" ({heard[-1].onset:.1f} s)" if heard else "-"))
    out.append("robot:  " + (" ".join(x for _, x in said[-3:]) if said else "-"))
    if gl:
        x = gl[-1]
        if x.kind == "glance":
            res = x.data["result"]
            what = f"saw: {res.seen} -> {res.said!r} {' '.join(res.calls)}" if res.kind == "acted" else "nothing"
            out.append(f"sight: glance at {x.t:.1f} s ({x.why}): {what}"[:118])
        else:
            out.append(f"sight: skipped at {x.t:.1f} s: {x.why}")
    else:
        out.append("sight: -")
    def body_text(x: Dict) -> str:
        if x["what"] == "request":
            return f"asked {x['asked']}: {x['verdict']}" + (f" -> {x['gesture']}" if x.get("gesture") not in (None, "", x["asked"]) else "")
        return f"{x['what'].replace('layer_', 'on the head while working: ')} {x.get('gesture') or x.get('asked')}"
    out.append("body: " + (f"{body_text(body[-1])} ({body[-1]['t']:.1f} s)" if body else "-") + f"   arm speed x{s.warp.s:.2f}")
    return out


def timeline(s, lane, ch, router) -> Dict:
    from roplay.social.event_bench import motion_start

    rows: List[Dict] = []
    for ln in s.customer.ears.lines:
        rows.append({"t": round(ln.onset, 3), "who": "person", "what": "says", "text": ln.text})
    for e in s.robot.entries("say"):
        rows.append({"t": round(e.t, 3), "who": "robot", "what": "says", "text": e.data.get("text", "")})
    for x in lane.log:
        if x.kind == "glance":
            r = x.data["result"]
            rows.append({"t": round(x.t, 3), "who": "sight", "what": "glance", "why": x.why, "answer": r.kind,
                         "seen": r.seen, "said": r.said, "calls": r.calls, "raw": r.raw[:120],
                         "change": x.data.get("change"), "near": x.data.get("near"), "person": ch.doing(x.t) or "standing"})
        else:
            rows.append({"t": round(x.t, 3), "who": "sight", "what": "skip", "why": x.why, "n": x.data.get("n", 1),
                         "until": x.data.get("until")})
    for x in s.body.log:
        rows.append({"who": "body lane", **x})
    for r in s.brain.tb.log:
        rows.append({"t": round(r.t_start or 0, 3), "who": "brain tool", "what": r.tool, "status": r.status,
                     "args": r.args, "end": round(r.t_end or 0, 3)})
    for seg in ch.segments:
        rows.append({"t": round(seg.t0, 3), "who": "person", "what": f"starts {seg.name}", "end": round(seg.t1, 3)})
    rows.sort(key=lambda x: x["t"])
    glances = [x for x in lane.log if x.kind == "glance"]
    lat: Dict = {"glances": len(glances), "acted": sum(1 for x in glances if x.data["result"].kind == "acted"),
                 "skipped": {}}
    for x in lane.log:
        if x.kind == "skip":
            lat["skipped"][x.why] = lat["skipped"].get(x.why, 0) + x.data.get("n", 1)
    for name, label in (("wave", "wave"), ("bow", "bow")):
        seg = next((g for g in ch.segments if g.name == name), None)
        if seg is None:
            continue
        m0 = motion_start(seg.frames, seg.fps, label)
        t0 = seg.t0 + (m0 or 0.0)
        g = next((x for x in glances if x.t >= t0 - 0.5 and x.data["result"].kind == "acted"), None)
        lat[f"{name}: motion starts at"] = round(t0, 2)
        lat[f"{name}: motion start -> first sight turn that acted (answer in, Thor est.)"] = \
            None if g is None else round(g.t - t0 + next((c["thor_est_s"] for c in router.calls if c["t_twin"] >= g.t), 0.0), 2)
        if g is not None:
            res = g.data["result"]
            lat[f"{name}: answered with"] = {"seen": res.seen, "said": res.said, "calls": res.calls, "started_by": g.why}
            played = [x for x in s.body.log if x["what"] == "end" and x["t"] >= g.t]
            lat[f"{name}: body lane"] = [f"{x['gesture']}: {x['status']}" for x in played[:3]]
    lat["sight calls (Mac wall s, Thor est. s)"] = [(c["mac_s"], c["thor_est_s"]) for c in router.calls]
    for e in s.lane.events:
        rows.append({"t": e.t, "who": "speech lane", "what": e.what, "text": e.line, "detail": e.detail})
    rows.sort(key=lambda x: x["t"])
    return {"rows": rows, "latencies": lat, "sight_calls": router.calls, "cues": cues(s, lane, ch),
            "work": work_summary(s)}


def cues(s, lane, ch) -> List[Dict]:
    """Per person line: what the robot said and did in answer, timed from the line's onset (twin clock)."""
    from roplay.orchestrator.reflex import WORD_S

    lines = list(s.customer.ears.lines)
    said = [(e.t, e.data.get("text", "")) for e in s.robot.entries("say")]
    out = []
    for k, ln in enumerate(lines):
        t1 = lines[k + 1].onset if k + 1 < len(lines) else float("inf")
        mine = [(t, x) for t, x in said if ln.onset <= t < t1]
        body = [x for x in s.body.log if ln.onset <= x["t"] < t1]
        side = next((x for x in (s.lane.side.done if s.lane.side else []) if x.heard == ln.text), None)
        verdict = s.lane.first("verdict", ln.text)
        seg = next((g for g in ch.segments if g.name == "bow" and ln.onset <= g.t0 < t1), None)
        glances = [x for x in lane.log if x.kind == "glance" and ln.onset <= x.t < t1]
        out.append({
            "line": ln.text, "onset": round(ln.onset, 2), "transcript_ready": round(ln.ready, 2),
            "answered_by": "side talk (beside the task)" if side is not None else ("brain" if mine else "-"),
            "sorted_as": None if verdict is None else verdict.detail,
            "said": [{"t": round(t, 2), "from_onset_s": round(t - ln.onset, 2), "text": x,
                      "ends_s": round(t - ln.onset + WORD_S * len(x.split()), 2)} for t, x in mine],
            "gestures": [{k2: v for k2, v in x.items() if k2 in ("t", "what", "asked", "verdict", "gesture", "why", "status", "s")}
                         | {"from_onset_s": round(x["t"] - ln.onset, 2)} for x in body],
            "person_bow_starts_s": None if seg is None else round(seg.t0 - ln.onset, 2),
            "glances": [{"t": x.t, "why": x.why, "answer": x.data["result"].kind, "seen": x.data["result"].seen,
                         "said": x.data["result"].said, "calls": x.data["result"].calls} for x in glances]})
    return out


def work_summary(s) -> Dict:
    """Did the job keep going while the person talked, and how much did the talk cost it (twin clock)."""
    log = s.brain.tb.log
    fetch = [r for r in log if r.tool == "fetch"]
    picks = [r for r in log if r.tool == "pick"]
    halts = [e for e in s.lane.events if e.what == "halt"]
    pauses = [e for e in s.lane.events if e.what == "voice"]
    return {"fetches": [{"item": r.args.get("item"), "status": r.status, "t": round(r.t_start or 0, 2),
                         "end": round(r.t_end or 0, 2)} for r in fetch],
            "picks_run": len(picks), "pick_restarts": max(0, len(picks) - len(fetch)),
            "halts": [{"t": e.t, "line": e.line, "detail": e.detail} for e in halts],
            "soft_pauses": [{"t": e.t, "line": e.line} for e in pauses],
            "arm_time_added_by_slowdowns_s": round(s.warp.paused_s, 2),
            "order": s.brain.tb.world.order.items if hasattr(s.brain.tb.world.order, "items") else None}


def main(out: Path, persona: str = "rookie", timeout: float = 600.0, bow: str = "with_thanks",
         walker_m: Optional[float] = None, scene: str = "wave", speech: str = "gold") -> int:
    import logging

    os.environ.setdefault("ROPLAY_FAILURE_LOG", "0")
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(out / "voice.log", mode="w")  # the lane's "[voice] sight ..." lines (twin times inside)
    fh.setFormatter(logging.Formatter("%(message)s"))
    vlog = logging.getLogger("roplay.voice")
    vlog.addHandler(fh)
    vlog.setLevel(logging.INFO)
    s, person, ch, lane, rec, state = build(persona, out, bow, walker_m=walker_m, scene=scene, speech=speech)
    tail = WORKING_TAIL_S if scene == "working" else (6.0 if bow == "with_thanks" else 14.0)
    try:
        s.run(timeout=timeout)
        s.run(timeout=timeout, until=s.skills.now() + tail)
    finally:
        lane.close()
        if rec is not None:
            rec.close()
    tl = timeline(s, lane, ch, state["router"])
    talk = state.get("talk")
    tl.update(wall_s=round(time.time() - t0, 1), twin_s=round(s.skills.now(), 2), gate="near (configs/social/glance_policy.yaml)",
              walker_m=walker_m, scene=scene, persona=persona,
              video=str(rec.path) if rec else None, video_frames=rec.frames if rec else 0,
              timing="sight turns: Thor ESTIMATE on the twin clock (thor_sight_s); speech decisions 0.46 s (measured median)",
              sight_model=SIGHT_MODEL + " (MLX, this Mac)", gestures=str(REGISTRY_MODULAR),
              speech=("Gemma (" + SIGHT_MODEL + ", MLX, this Mac; the decider's request settings)") if speech == "gemma"
              else "stand-in (roplay.orchestrator.next.gold)",
              speech_calls=getattr(talk, "calls", None))
    (out / "timeline.json").write_text(json.dumps(tl, indent=1, default=str))
    print(json.dumps(tl["latencies"], indent=1, default=str))
    print("wall", tl["wall_s"], "twin", tl["twin_s"], "video", tl["video"], tl["video_frames"])
    return 0
