"""End-to-end twin dry run of the social session (checkpoint 1.5), scripted, Gemma on this Mac.

The twin: the demo counter, a person who walks up to it, a passer-by walking back and forth 3.5 m away the whole time.
The robot is the social session's own: SocialBrain (only `act`, the modular gestures through the body lane), speech
turns that see the newest head frame (roplay.social.speech_sight), the sight lane on the near gate (roplay.orchestrator
.sight.SightLane on the twin's head colour + depth, the head arbiter, the own-body mask). Every decision, speech or
sight, is Gemma 4 26B-A4B on this Mac (mlx-vlm's local OpenAI-style server, offline, 127.0.0.1: no frame leaves the
Mac), the robot decider's own request settings.

    the person walks up, then "Hi!"                                   -> a reply (and a gesture if the model picks one)
    "How's your day going?"                                           -> chat
    "How many fingers am I holding up?"                               -> the speech turn's frame is a STILL (the twin
                                                                         person has no fingers: --still, a Shadow Hand
                                                                         render or a clip frame)
    "Can you dance?"                                                  -> there is no dance: it should say so
    the person bows (silently, after the robot's answer)              -> a sight turn: a bow or nod back, or words
    the passer-by at 3.5 m the whole time                             -> no glance from them (outside R = 2.5 m)

Time: the twin's clock does not see the Mac's model time. Each speech decision takes the Thor's measured median (0.46
s, bake-off) plus, with a picture, the ESTIMATED image cost (published ViT + prefill: speech_sight_bench.thor_image_s);
each sight turn its estimated Thor time (greeting_glance.thor_sight_s). Video: one frame per 0.1 twin s, played 3x.

    .venv/bin/python -m roplay.social.session_dryrun --out ~/roplay_data/social/session_1211
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from roplay.social.greeting import BOW, DECIDER_S, GAZE_PITCH, SPOT, WALK, DemoCustomer, Recorder
from roplay.social.greeting_glance import SIGHT_MODEL, SIGHT_URL, thor_sight_s

REPO = Path(__file__).resolve().parents[2]
STILL = Path.home() / "roplay_data" / "social" / "speech_sight_stills" / "shadow_wood_2_n2.jpg"  # 2 fingers up
WALKER_M = 3.5  # the passer-by's line, m in front of the robot (the near gate's R is 2.5: configs/social/glance_policy.yaml)
HI_AFTER_S = 0.8  # the person says hi this long after they stop (greeting.py's first run)
NEXT_AFTER_S = 1.5  # ... and says the next line this long after the robot finished answering (and any gesture)
NEXT_ANYWAY_S = 60.0  # ... or this long after their line, if the robot never answered (the run goes on)
BOW_AFTER_S = 1.0  # they bow this long after the robot finished answering "can you dance?"
TAIL_S = 14.0  # after the bow: the person stands, the passer-by walks
LINES = ("Hi!", "How's your day going?", "How many fingers am I holding up?", "Can you dance?")
FINGERS = LINES[2]
# offered by default: the four the robot is to play on 12-12 (registry_modular; a twin-only dance, gangnam_full, appeared
# there at 04:39 from a factory job: not cleared for the robot, so the robot would not offer it either)
OFFERED = ("wave", "nod", "shake_head", "bow")


class Router:
    """Every decision to Gemma (whole replies), timed on the twin's clock: a speech decision 0.46 s (+ the image
    estimate when it carries the frame), a sight turn its estimated Thor time. Logs every call."""

    def __init__(self, inner, skills, caption: str):
        self.inner, self.sk, self.caption = inner, skills, caption
        self.stop: List[str] = []
        self.calls: List[Dict] = []
        self.last_estimate_s: Optional[float] = None

    def decide(self, messages, tools):
        from roplay.social.speech_sight_bench import thor_image_s

        c = messages[-1].get("content") if messages else ""
        images = sum(1 for x in c if isinstance(x, dict) and x.get("type") == "image_url") if isinstance(c, list) else 0
        speech = not isinstance(c, list) or (c and c[0].get("type") == "text" and c[0].get("text") == self.caption)
        t0 = time.time()
        if speech:  # streamed, as the live voice asks (BrainVoice -> Brain._decide_speaking -> decider.stream)
            ds = self.inner.stream(messages, tools)
            for _ in ds:
                pass
            d = ds.decision
            u = (d.raw or {}).get("usage") or {}
        else:  # a sight turn is decided whole (Brain.see), as live
            d = self.inner.decide(messages, tools)
            u = d.raw or {}
        if speech:
            est = DECIDER_S + (thor_image_s(k=images) if images else 0.0)
            kind = "speech" + (" + frame" if images else "")
        else:
            chars = sum(len(x.get("text", "")) for x in c if x.get("type") == "text")
            est = thor_sight_s(images, int(u.get("completion_tokens") or 2), chars)
            self.last_estimate_s = est
            kind = "sight"
        self.sk.wait(est)
        last_text = c if isinstance(c, str) else next((x["text"] for x in reversed(c) if x.get("type") == "text"), "")
        self.calls.append({"t_twin": round(self.sk.now(), 3), "kind": kind, "images": images, "mac_s": round(time.time() - t0, 2),
                           "thor_est_s": round(est, 3), "prompt_tokens": u.get("prompt_tokens"),
                           "asked": last_text.split("\n")[0][:100], "say": d.say,
                           "calls": [list(x) for x in (d.calls or ([(d.tool, d.args)] if d.tool else []))]})
        return d

    def open_chunks(self, messages, tools):
        from roplay.orchestrator.decider import ScriptedDecider

        return ScriptedDecider(lambda m: self.decide(m, tools)).open_chunks(messages, tools)

    def stream(self, messages, tools, max_sentences: int = 3, soft_chars: int = 160):
        from roplay.orchestrator.decider import ScriptedDecider

        return ScriptedDecider(lambda m: self.decide(m, tools)).stream(messages, tools, max_sentences, soft_chars)


def build(out: Path, persona: str = "default", still: Path = STILL, walker_m: float = WALKER_M,
          gestures: Optional[List[str]] = None):
    import cv2

    from roplay.orchestrator.decider import OpenAIDecider
    from roplay.orchestrator.next.body_lane import StepHub
    from roplay.orchestrator.reflex import Ears, Reflex
    from roplay.orchestrator.session import Session
    from roplay.orchestrator.sight import (SightLane, head_arbiter, own_body_mask, twin_arms_moving, twin_depth,
                                           twin_frames, twin_states)
    from roplay.runtime.g2.pick_place import SNAPSHOT, _snapshot_joints
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import load, to_scene
    from roplay.social import gesture_seam
    from roplay.social.near_twin import WALKER_PREFIX, walker_choreography
    from roplay.social.session_live import defer_gestures, offer_gestures, social_brain
    from roplay.social.speech_sight import SeeingDecider, load_session_config
    from roplay.social.twin_person import ClipRef, Choreography, TwinPerson, load_clip, place
    from roplay.orchestrator.table_bench import SCENE

    cfg = load_session_config()
    meas = load(SCENE)
    walk, fps_w = load_clip(ClipRef(*WALK))
    ch = Choreography(absent_before=False)
    ch.add("walk", 0.0, place(walk, SPOT, np.pi, walk=True), fps_w)
    t_arrive = ch.segments[0].t1
    person = TwinPerson(ch)
    walker = TwinPerson(walker_choreography(walker_m, 600.0), prefix=WALKER_PREFIX)
    robot = SimRobot(seed=0, scene=to_scene(meas, 0), sensor_noise=False, start_joints=_snapshot_joints(SNAPSHOT),
                     scene_extras=[person.add_to, walker.add_to])
    robot.d.ctrl[robot._act["idx13_head_joint3"]] = GAZE_PITCH
    robot._target["idx13_head_joint3"] = GAZE_PITCH
    sk = SimSkills(robot, stationary=True, allow_torso=False, arms=list(cfg["arms"]))
    gemma = OpenAIDecider(url=SIGHT_URL, model=SIGHT_MODEL, timeout=900.0,
                          extra={"cache_prompt": None, "chat_template_kwargs": {"enable_thinking": False}})
    router = Router(gemma, sk, cfg["speech_sight"]["caption"])
    state: Dict = {}
    script = []

    def answered(text: str):  # the robot answered `text`, finished saying it and any gesture, NEXT_AFTER_S ago
        def hit(now: float) -> bool:
            from roplay.orchestrator.reflex import WORD_S

            s = state["s"]
            ln = next((x for x in s.customer.ears.lines if x.text == text), None)
            if ln is None:
                return False
            if now >= ln.onset + NEXT_ANYWAY_S:
                return True
            said = [e for e in s.robot.entries("say") if e.t >= ln.ready]
            if not said:
                return False
            end = said[-1].t + WORD_S * len(str(said[-1].data.get("text", "")).split())
            b = state["body"]
            moving = b is not None and (b.playing or bool(b.pending))
            last_end = max([x["t"] for x in (b.log if b is not None else []) if x["what"] == "end"] or [0.0])
            return not moving and now >= max(end, last_end) + NEXT_AFTER_S
        return hit

    script.append((t_arrive + HI_AFTER_S, LINES[0]))
    for k in range(1, len(LINES)):
        script.append((answered(LINES[k - 1]), LINES[k]))
    customer = DemoCustomer(script, Ears())
    brain = social_brain(persona, sk, router, customer.ears, cfg)
    g = gesture_seam.attach(brain, robot, sk, meas, cfg, real=False)
    # the gestures offered: as on the robot, a chosen set (the robot offers only those cleared for it); None: the registry's
    offer_gestures(brain, [n for n in g.names if gestures is None or n in gestures], cfg)
    defer_gestures(brain, cfg)
    body = g.handle
    state["body"] = body
    brain.body_moving = g.playing
    head_now = twin_frames(robot)
    still_rgb = cv2.cvtColor(cv2.imread(str(still)), cv2.COLOR_BGR2RGB) if still.exists() else None

    def speech_frame():  # the twin's head camera; for the finger question the still (the twin person has no fingers)
        lines = customer.ears.lines
        if still_rgb is not None and lines and lines[-1].text == FINGERS:
            return robot.now(), still_rgb
        return head_now()
    seeing = SeeingDecider(brain.decider, speech_frame, robot.now, "Person", cfg)
    brain.decider = seeing
    brain.system += "\n" + cfg["speech_sight"]["system_line"]
    reflex = Reflex(customer, activity=lambda: sk.activity, on_hold=lambda line: None)
    robot.reflex = reflex
    s = Session(brain, customer, reflex, sk, robot)
    state["s"] = s
    if body is not None:
        s.idle_hooks.append(lambda now: body.play_pending(now) if body.pending else None)
    lane = SightLane(brain, twin_frames(robot), twin_depth(robot), twin_states(robot, customer.ears),
                     twin_arms_moving(sk, body), out=out / "sight", wall=robot.now, own=own_body_mask(),
                     head=head_arbiter(robot, robot.now))
    lane.watch_turns(robot.now)
    bow_clip, fps_b = load_clip(ClipRef(*BOW))
    bow_placed = place(bow_clip, SPOT, np.pi)
    posed = {"t": -1.0}

    def direct(now: float) -> None:
        if now - posed["t"] < 1.0 / 60.0:
            return
        posed["t"] = now
        if "bow" not in [x.name for x in ch.segments] and answered(LINES[-1])(now) and customer.done():
            ch.add("bow", now + BOW_AFTER_S - NEXT_AFTER_S, bow_placed, fps_b)
            state["bow_t"] = now + BOW_AFTER_S - NEXT_AFTER_S
        person.pose(robot.m, robot.d, now)
        walker.pose(robot.m, robot.d, now)

    s.idle_hooks.append(lambda now: (direct(now), lane.tick(now)))
    hub = robot.step_watch if isinstance(robot.step_watch, StepHub) else StepHub(robot)
    hub.add(lambda: direct(robot.now()))
    out.mkdir(parents=True, exist_ok=True)
    rec = Recorder(robot, out / "session_1211.mp4", captions=lambda t: captions(s, lane, ch, body, t), head=lambda: head_now()[1])
    hub.add(lambda: rec.tick(robot.now()))
    return s, lane, ch, body, rec, router, seeing, state


def captions(s, lane, ch, body, t: float) -> List[str]:
    said = [(e.t, e.data.get("text", "")) for e in s.robot.entries("say") if e.t <= t]
    heard = [ln for ln in s.customer.ears.lines if ln.onset <= t]
    out = [f"twin clock {t:6.1f} s (video 3x; Gemma on the Mac, Thor-ESTIMATED time; passer-by at {WALKER_M} m)"
           f"   person: {ch.doing(t) or 'standing'}"]
    out.append("person: " + (f"\"{heard[-1].text}\" ({heard[-1].onset:.1f} s)" if heard else "-"))
    out.append("robot:  " + (" ".join(x for _, x in said[-2:]) if said else "-"))
    gl = [x for x in lane.log if x.t <= t]
    if gl:
        x = gl[-1]
        if x.kind == "glance":
            r = x.data["result"]
            out.append(f"sight: glance at {x.t:.1f} s: " + (f"saw {r.seen} -> {r.said!r} {' '.join(r.calls)}" if r.kind == "acted" else "nothing"))
        else:
            out.append(f"sight: skipped at {x.t:.1f} s: {x.why}")
    bl = [x for x in (body.log if body is not None else []) if x["t"] <= t and x["what"] in ("start", "end")]
    out.append("body: " + (f"{bl[-1]['what']} {bl[-1].get('gesture')} ({bl[-1]['t']:.1f} s)" if bl else "-"))
    return out


def table(s, lane, body, router, seeing, state) -> Dict:
    """Per person line: what the robot said and did, from the line's onset (twin s); the bow; the glances."""
    lines = list(s.customer.ears.lines)
    said = [(e.t, e.data.get("text", "")) for e in s.robot.entries("say")]
    blog = body.log if body is not None else []
    rows = []
    for k, ln in enumerate(lines):
        t1 = lines[k + 1].onset if k + 1 < len(lines) else state.get("bow_t", float("inf"))
        turn = next((t for t in s.brain.turns if t.heard == ln.text), None)
        rows.append({"person": ln.text, "onset_s": round(ln.onset, 2),
                     "said": [{"from_onset_s": round(t - ln.onset, 2), "text": x} for t, x in said if ln.onset <= t < t1],
                     "calls": turn.calls if turn else [],
                     "gestures_played": [f"{x.get('gesture')} {x.get('status', '')}".strip() for x in blog
                                         if x["what"] == "end" and ln.onset <= x["t"] < t1],
                     "frame": next((x for x in seeing.seen if x["line"].endswith(ln.text)), None),
                     "glances_meanwhile": [{"t": x.t, "answer": x.data["result"].kind, "said": x.data["result"].said,
                                            "calls": x.data["result"].calls} for x in lane.log
                                           if x.kind == "glance" and ln.onset <= x.t < t1]})
    bow_t = state.get("bow_t")
    glances = [{"t": x.t, "why": x.why, "answer": x.data["result"].kind, "seen": x.data["result"].seen,
                "said": x.data["result"].said, "calls": x.data["result"].calls, "raw": x.data["result"].raw[:100]}
               for x in lane.log if x.kind == "glance"]
    skips: Dict[str, int] = {}
    for x in lane.log:
        if x.kind == "skip":
            skips[x.why] = skips.get(x.why, 0) + x.data.get("n", 1)
    after_bow = [g for g in glances if bow_t is not None and g["t"] >= bow_t]
    acted = next((g for g in after_bow if g["answer"] == "acted"), None)
    return {"lines": rows, "bow_starts_s": bow_t,
            "bow_answer": None if acted is None else {**acted, "from_bow_s": round(acted["t"] - bow_t, 2),
                                                      "gestures_played": [f"{x.get('gesture')} {x.get('status', '')}".strip()
                                                                          for x in blog if x["what"] == "end" and x["t"] >= acted["t"]][:2]},
            "glances": glances, "skipped": skips,
            "glances_before_the_person_arrived_or_from_the_walker": [g for g in glances if g["t"] < 4.0],
            "decisions": router.calls}


def run(s, done, timeout: float) -> None:
    """Session.run's loop, but it never stops for want of a timed line (the script waits on the robot's answers and
    the bow is the person's, not a line): the person's lines, the idle hooks (lane, body, the person), one step."""
    from roplay.orchestrator.session import IDLE_STEP_S

    sk, ears = s.skills, s.customer.ears
    while sk.now() < timeout and not done(sk.now()):
        s.customer.poll(sk.now(), getattr(sk, "activity", ""))
        for h in s.idle_hooks:
            h(sk.now())
        lines = ears.take(sk.now())
        if lines:
            s.reflex.mark_heard_while_idle()
            s.turns.append(s.brain.hear(" ".join(lines)))
            continue
        sk.wait(IDLE_STEP_S)


def main(argv: Optional[List[str]] = None) -> int:
    import logging

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path.home() / "roplay_data" / "social" / "session_1211"))
    ap.add_argument("--persona", default="default")
    ap.add_argument("--still", default=str(STILL))
    ap.add_argument("--gestures", default=",".join(OFFERED),
                    help="the gestures offered to the brain (comma-separated; '' = every registered one)")
    ap.add_argument("--timeout", type=float, default=400.0, help="twin seconds")
    a = ap.parse_args(argv)
    os.environ.setdefault("ROPLAY_FAILURE_LOG", "0")
    out = Path(os.path.expanduser(a.out))
    out.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(out / "voice.log", mode="w")
    fh.setFormatter(logging.Formatter("%(message)s"))
    vlog = logging.getLogger("roplay.voice")
    vlog.addHandler(fh)
    vlog.setLevel(logging.INFO)
    t0 = time.time()
    s, lane, ch, body, rec, router, seeing, state = build(out, a.persona, Path(a.still), gestures=[x for x in a.gestures.split(",") if x] or None)
    try:
        run(s, lambda now: state.get("bow_t") is not None and now >= state["bow_t"] + TAIL_S, a.timeout)
    finally:
        lane.close()
        rec.close()
    res = table(s, lane, body, router, seeing, state)
    res.update(wall_s=round(time.time() - t0, 1), twin_s=round(s.skills.now(), 2), video=str(rec.path),
               video_frames=rec.frames, still=str(a.still), model=SIGHT_MODEL + " (MLX, this Mac)",
               timing="Thor ESTIMATE on the twin clock: speech 0.46 s (+ image est.), sight turns thor_sight_s")
    (out / "timeline.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("lines", "bow_answer", "skipped", "wall_s", "twin_s", "video")}, indent=1,
                     default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
