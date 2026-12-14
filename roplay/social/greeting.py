"""The greeting demo, end to end in the twin (2026-12-10):

    a person walks up to the table and says hi  -> the robot says hi and waves (the brain: a line + act(wave))
    they ask for the can in the bin              -> the robot picks it (the brain: order, fetch)
    while it picks they ask about the weather    -> the arm slows, the words are sorted as chat, the arm carries on
                                                    on the same plan, the answer is spoken beside the task
    they say thank you and bow                   -> the watcher sees the bow on the head camera's own frames and
                                                    the body lane bows back (or what has room at the table);
                                                    the brain is told in its state block

Speech is scripted text (no audio). The decider is the stand-in (roplay.orchestrator.next.gold), each decision
taking the Thor's measured median time on the twin's clock (`TimedDecider`). The person is CMU mocap on a capsule
body (roplay.social.twin_person); the watcher sees only the rendered head-camera frames. Gestures at the `near` caps
(the registry under ~/roplay_data/gestures/registry: 0.3 rad/s, 0.5 rad/s^2, 0.25 m/s).

    python -m roplay.social.greeting --out ~/roplay_data/social/greeting_1210 [--pose mediapipe:heavy]
    python -m roplay.social.greeting --sense glance --out ~/roplay_data/social/greeting_glance_1210   (sight turns)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from roplay.orchestrator.reflex import Ears, Line, ScriptedCustomer

REGISTRY = Path(os.environ.get("ROPLAY_GESTURE_DATA", Path.home() / "roplay_data" / "gestures")) / "registry"
SPOT = (1.9, 0.0)  # where the person stops (robot frame, m): across the demo table, facing the robot
GAZE_PITCH = -0.1  # rad, idx13_head_joint3: the head looks ahead at a standing person (social gaze)
DECIDER_S = 0.46  # one decision, Gemma on the Thor, bake-off median (docs/decider_review_brief.md)
VIEW, VIEW_AT = (60.0, -15.0, 3.8), (0.95, 0.0, 0.9)  # the recording's camera: from the side, robot and person in view
VIDEO_FPS = 10.0  # frames per second of the twin's clock in the recording
PLAY_FPS = 30.0  # the recording's own playback rate (so it plays 3x faster than the twin's clock)
WALK = ("141", "141_27", 120.0)  # CMU 141_27 "Mope": a slow walk that comes to a stop (2.3 m)
BOW = ("111", "111_02", 120.0)  # CMU 111_02 "Bow"
ARM_ACTIVITIES = ("pick:", "discard:", "place:")  # the arm moves through the head camera's view
POSE_HZ = 60.0  # the person's pose is updated this often (twin clock)
BOW_AFTER_S = 0.6  # the person starts bowing this long after they start saying thank you
Trigger = Union[float, str, Callable[[float], bool]]


class TimedDecider:
    """A decider whose decisions take `seconds` on the twin's clock (the robot waits, as it would on the Thor)."""

    def __init__(self, inner, skills, seconds: float = DECIDER_S):
        self.inner, self.sk, self.seconds = inner, skills, seconds
        self.stop: List[str] = []

    def decide(self, messages, tools):
        self.sk.wait(self.seconds)
        return self.inner.decide(messages, tools)

    def open_chunks(self, messages, tools):
        self.sk.wait(self.seconds)
        return self.inner.open_chunks(messages, tools)

    def stream(self, messages, tools, max_sentences: int = 3, soft_chars: int = 160):
        self.sk.wait(self.seconds)
        return self.inner.stream(messages, tools, max_sentences, soft_chars)


class DemoCustomer(ScriptedCustomer):
    """The scripted person: lines whose trigger is a time, an activity prefix, or a test of the scene (callable)."""

    def poll(self, now: float, activity: str = "") -> None:
        while self.said < len(self.script):
            trig, text = self.script[self.said]
            if callable(trig):
                hit = bool(trig(now))
            elif isinstance(trig, (int, float)):
                hit = now >= trig
            else:
                hit = activity.startswith(trig)
            if not hit:
                return
            self.ears.hear(text, now)
            self.said += 1

    def next_time(self) -> Optional[float]:
        if self.done():
            return None
        trig = self.script[self.said][0]
        return float(trig) if isinstance(trig, (int, float)) else None


@dataclass
class Recorder:
    """The video: a view from beside the table (the robot, the table, the person) with the head camera inset and
    what is happening written under it, one frame per 1/VIDEO_FPS of the twin's clock."""
    robot: object
    path: Path
    size: Tuple[int, int] = (960, 540)
    captions: Callable[[float], List[str]] = lambda t: []
    head: Optional[Callable[[], np.ndarray]] = None
    next_t: float = 0.0
    frames: int = 0
    writer: object = None
    renderer: object = None

    def tick(self, now: float) -> None:
        if now + 1e-9 < self.next_t:
            return
        import cv2
        import mujoco

        self.next_t = now + 1.0 / VIDEO_FPS
        r = self.robot
        w, h = self.size
        if self.renderer is None:
            from roplay.sim import gl

            r.m.vis.global_.offwidth = max(int(r.m.vis.global_.offwidth), w)  # (the model's framebuffer is 640 wide)
            r.m.vis.global_.offheight = max(int(r.m.vis.global_.offheight), h)
            self.renderer = gl.renderer(r.m, h, w)
            self.cam = mujoco.MjvCamera()
            self.cam.azimuth, self.cam.elevation, self.cam.distance = VIEW
            self.cam.lookat[:] = VIEW_AT
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), PLAY_FPS, (w, h + 120))
        self.renderer.update_scene(r.d, self.cam)
        img = cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR)
        if self.head is not None:
            hd = self.head()
            if hd is not None:
                ins = cv2.resize(cv2.cvtColor(hd, cv2.COLOR_RGB2BGR), (320, 200))
                img[10:210, w - 330:w - 10] = ins
                cv2.rectangle(img, (w - 331, 9), (w - 9, 211), (255, 255, 255), 1)
                cv2.putText(img, "head camera (what the watcher sees)", (w - 328, 226), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                            (255, 255, 255), 1, cv2.LINE_AA)
        band = np.zeros((120, w, 3), np.uint8)
        for k, line in enumerate(self.captions(now)[:5]):
            cv2.putText(band, line[:120], (10, 22 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
        self.writer.write(np.vstack([img, band]))
        self.frames += 1

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()


def build(pose: str = "mediapipe:heavy", persona: str = "rookie", out: Optional[Path] = None):
    """The session, the person, the watcher loop, the recorder (not run)."""
    from roplay.orchestrator.next.gold import GoldDecider
    from roplay.orchestrator.next.live_session import live_table_session
    from roplay.orchestrator.table_bench import SCENE
    from roplay.sim.tabletop import load
    from roplay.skills.registry import SkillRegistry
    from roplay.social.event_bench import make_source
    from roplay.social.responses import FrameTap, SocialLoop
    from roplay.social.twin_person import ClipRef, Choreography, TwinPerson, load_clip, place

    meas = load(SCENE)
    walk, fps_w = load_clip(ClipRef(*WALK))
    ch = Choreography(absent_before=False)
    ch.add("walk", 0.0, place(walk, SPOT, np.pi, walk=True), fps_w)
    person = TwinPerson(ch)
    t_arrive = ch.segments[0].t1
    reg = SkillRegistry.load(REGISTRY)
    state: Dict = {}

    def after_wave(now: float) -> bool:  # the person asks for the can once the robot's wave is over
        b = state["s"].body
        end = next((x for x in b.log if x["what"] == "end" and x.get("gesture") == "wave"), None)
        return end is not None and now >= end["t"] + 1.5

    def after_fetch(now: float) -> bool:  # ... and thanks it once the can is in the bin
        done = next((r for r in state["s"].brain.tb.log if r.tool == "fetch" and r.status == "done"), None)
        return done is not None and now >= done.t_end + 2.0

    script = [(t_arrive + 0.8, "Hi there!"), (after_wave, "Could you put the can in the bin, please?"),
              ("pick:reach", "How was the weather today?"), (after_fetch, "Thank you so much!")]
    gold = GoldDecider(["can", "sock roll"], aliases={"sock": "sock roll"})
    s = live_table_session(meas, persona, [], None, mode="pause_rules", registry=reg, scene_extras=[person.add_to],
                           customer=DemoCustomer(list(script), Ears()), decider_for=lambda sk: TimedDecider(gold, sk))
    state["s"] = s
    if s.lane.side is not None:
        s.lane.side.decider = gold  # (the side talk adds its own decision time, SideTalk.decider_s)
    r = s.robot
    r.d.ctrl[r._act["idx13_head_joint3"]] = GAZE_PITCH
    r._target["idx13_head_joint3"] = GAZE_PITCH
    # the person bows when they say thank you
    bow, fps_b = load_clip(ClipRef(*BOW))
    bow_placed = place(bow, SPOT, np.pi)

    posed = {"t": -1.0}

    def direct(now: float) -> None:
        if now - posed["t"] < 1.0 / POSE_HZ:
            return
        posed["t"] = now
        for ln in s.customer.ears.lines:
            if ln.text.startswith("Thank you") and "bow" not in [g.name for g in ch.segments]:
                ch.add("bow", ln.onset + BOW_AFTER_S, bow_placed, fps_b)
        person.pose(r.m, r.d, now)

    src = make_source(pose)
    tap = FrameTap(r)
    def blind() -> bool:  # the robot's own arms move in front of its camera (a gesture with an arm, a pick)
        act = s.skills.activity or ""
        arms = any(p in ("l_arm", "r_arm") for p in s.body.busy()) and (s.body.playing or act.startswith(ARM_ACTIVITIES))
        return arms or act.startswith(ARM_ACTIVITIES)

    loop = SocialLoop(tap, src, persona, body=s.body, tell=lambda t, what: s.brain.notes.append((t, what)),
                      before_frame=direct, blind=blind)
    s.idle_hooks.append(loop.tick)
    from roplay.orchestrator.next.body_lane import StepHub

    hub = r.step_watch if isinstance(r.step_watch, StepHub) else StepHub(r)
    hub.add(lambda: direct(r.now()))
    hub.add(lambda: loop.tick(r.now()))
    rec = None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        rec = Recorder(r, out / "greeting.mp4", captions=lambda t: captions(s, loop, ch, t),
                       head=lambda: tap.latest()[0].image)
        hub.add(lambda: rec.tick(r.now()))
    return s, person, ch, loop, src, rec


def captions(s, loop, ch, t: float) -> List[str]:
    said = [(e.t, e.data.get("text", "")) for e in s.robot.entries("say") if e.t <= t]
    heard = [ln for ln in s.customer.ears.lines if ln.onset <= t]
    ev = [x for x in loop.log if x.kind == "event" and x.t <= t]
    body = [x for x in s.body.log if x["t"] <= t and x["what"] in ("start", "end", "request", "layer_start")]
    lane = [e for e in s.lane.events if e.t <= t and e.what in ("voice", "verdict", "resume", "halt", "continue")]
    out = [f"twin clock {t:6.1f} s   (video plays 3x the twin's clock; gestures at the near caps)   person: {ch.doing(t) or 'standing'}"]
    out.append("person: " + (f"\"{heard[-1].text}\" ({heard[-1].onset:.1f} s)" if heard else "-"))
    out.append("robot:  " + (" ".join(x for _, x in said[-3:]) if said else "-"))
    out.append("watcher: " + (f"{ev[-1].detail['kind']} at {ev[-1].t:.1f} s, conf {ev[-1].detail['confidence']}"
                              f"{'' if ev[-1].detail['accepted'] else ' (not acted on: ' + ev[-1].detail['why'] + ')'}" if ev else "-")
               + "   body: " + (f"{body[-1]['what']} {body[-1].get('gesture') or body[-1].get('asked')} ({body[-1]['t']:.1f} s)" if body else "-"))
    out.append("speech lane: " + (f"{lane[-1].what} {lane[-1].detail} ({lane[-1].t:.1f} s)" if lane else "-")
               + f"   arm speed x{s.warp.s:.2f}")
    return out


def timeline(s, loop, ch) -> Dict:
    """Event -> decision -> motion start, with the latencies (twin clock)."""
    from roplay.social.event_bench import motion_start
    from roplay.social.twin_person import CLIPS

    rows: List[Dict] = []
    for ln in s.customer.ears.lines:
        rows.append({"t": round(ln.onset, 3), "who": "person", "what": "says", "text": ln.text,
                     "transcript_ready": round(ln.ready, 3)})
    for e in s.robot.entries("say"):
        rows.append({"t": round(e.t, 3), "who": "robot", "what": "says", "text": e.data.get("text", "")})
    for e in s.lane.events:
        rows.append({"t": e.t, "who": "speech lane", "what": e.what, "text": e.line, "detail": e.detail})
    for x in loop.log:
        if x.kind in ("event", "response"):
            rows.append({"t": x.t, "who": "watcher" if x.kind == "event" else "responses", "what": x.kind, **x.detail})
    for x in s.body.log:
        rows.append({"who": "body lane", **x})
    for r in s.brain.tb.log:
        rows.append({"t": round(r.t_start or 0, 3), "who": "brain tool", "what": r.tool, "status": r.status,
                     "args": r.args, "end": round(r.t_end or 0, 3)})
    for seg in ch.segments:
        rows.append({"t": round(seg.t0, 3), "who": "person", "what": f"starts {seg.name}", "end": round(seg.t1, 3)})
    rows.sort(key=lambda x: x["t"])
    lat: Dict[str, Optional[float]] = {}
    lines = {ln.text: ln for ln in s.customer.ears.lines}
    said = [(e.t, e.data.get("text", "")) for e in s.robot.entries("say")]
    hi = lines.get("Hi there!")
    if hi:
        first = next((t for t, x in said if t >= hi.onset), None)
        wave = next((x for x in s.body.log if x["what"] == "start" and x.get("gesture") == "wave"), None)
        lat["hi: onset -> robot's first word"] = None if first is None else round(first - hi.onset, 2)
        lat["hi: onset -> wave starts (way in)"] = None if wave is None else round(wave["t"] - hi.onset, 2)
        end = next((x for x in s.body.log if x["what"] == "end" and x.get("gesture") == "wave"), None)
        if end:
            lat["wave: way in / clip / way out (s)"] = [end.get("lead_in_s"), end.get("clip_s"), end.get("lead_out_s")]
            lat["wave: scale at the table"] = end.get("scale")
    w = lines.get("How was the weather today?")
    if w:
        v = s.lane.first("verdict", w.text)
        lat["weather: onset -> sorted as chat"] = None if v is None else round(v.t - w.onset, 2)
        reply = next((x for x in (s.lane.side.done if s.lane.side else []) if x.heard == w.text), None)
        lat["weather: onset -> answer spoken"] = None if reply is None else round(reply.t_said - w.onset, 2)
        lat["weather: arm time added by the slow-down (s)"] = round(s.warp.paused_s, 2)
        lat["weather: picks run (1 = no restart)"] = sum(1 for r in s.brain.tb.log if r.tool == "pick")
    bow = next((g for g in ch.segments if g.name == "bow"), None)
    if bow:
        bow_frames, fps = bow.frames, bow.fps
        m0 = motion_start(bow_frames, fps, "bow")
        t_bow = bow.t0 + (m0 or 0.0)
        ev = next((x for x in loop.log if x.kind == "event" and x.detail["kind"] == "bowed" and x.t >= t_bow
                   and x.detail["accepted"]), None)
        done = next((x for x in s.body.log if x["what"] == "end" and x["status"] == "done" and x["t"] >= t_bow), None)
        lat["bow: motion starts (torso 15 deg) at"] = round(t_bow, 2)
        lat["bow: motion start -> watcher event"] = None if ev is None else round(ev.t - t_bow, 2)
        if ev is not None and done is not None:
            lat["bow: watcher event -> answering gesture starts moving (way in)"] = round(done["t_start"] - ev.t, 2)
            lat["bow: watcher event -> its clip starts"] = round(done["t_start"] + (done.get("lead_in_s") or 0) - ev.t, 2)
        lat["bow: robot answered with"] = None if done is None else done["gesture"]
        tried = [x for x in s.body.log if x["what"] == "end" and x["t"] >= t_bow]
        lat["bow: tried (gesture: status)"] = [f"{x['gesture']}: {x['status']}" for x in tried]
    false = [x for x in loop.log if x.kind == "event" and x.detail["accepted"]
             and x.detail["kind"] in ("bowed", "waved") and (bow is None or x.t < bow.t0)]
    lat["watcher: bows/waves acted on with none done"] = len(false)
    return {"rows": rows, "latencies": lat}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path.home() / "roplay_data" / "social" / "greeting_1210")
    ap.add_argument("--pose", default="mediapipe:heavy")
    ap.add_argument("--persona", default="rookie")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--sense", choices=("pose", "glance"), default="pose",
                    help="pose: the pose watcher answers waves and bows (the first run); glance: sight turns of the brain "
                         "(roplay.social.greeting_glance) on the near gate (no pose model)")
    ap.add_argument("--walker", type=float, default=None,
                    help="glance demo: someone walks back and forth behind the counter this many metres away")
    ap.add_argument("--bow", choices=("with_thanks", "after_reply"), default="with_thanks",
                    help="glance demo: the person bows while saying thank you, or in silence after the robot's answer")
    ap.add_argument("--scene", choices=("wave", "working"), default="wave",
                    help="glance demo: wave = they walk up and wave, then ask for the can; working = the robot is at work "
                         "when they walk up and say hi, chat, thank it and bow (roplay.social.greeting_glance)")
    ap.add_argument("--speech", choices=("gold", "gemma"), default="gold",
                    help="glance demo: who decides the speech turns and the side talk: the stand-in, or Gemma (the "
                         "sight turns' local server)")
    a = ap.parse_args(argv)
    if a.sense == "glance":
        from roplay.social import greeting_glance

        return greeting_glance.main(a.out, a.persona, a.timeout, a.bow, a.walker, a.scene, a.speech)
    os.environ.setdefault("ROPLAY_FAILURE_LOG", "0")
    t0 = time.time()
    s, person, ch, loop, src, rec = build(a.pose, a.persona, a.out)
    try:
        s.run(timeout=a.timeout)
        s.run(timeout=a.timeout, until=s.skills.now() + 4.0)  # the last gesture and a moment after
    finally:
        src.close()
        if rec is not None:
            rec.close()
    tl = timeline(s, loop, ch)
    frames = [x for x in loop.log if x.kind == "frame"]
    tl["watcher_frames"] = {"n": len(frames), "model_ms_median": float(np.median([x.detail["model_ms"] for x in frames])),
                            "with_person": sum(1 for x in frames if x.detail["people"])}
    tl["wall_s"] = round(time.time() - t0, 1)
    tl["twin_s"] = round(s.skills.now(), 2)
    tl["pose"] = a.pose
    tl["video"] = str(rec.path) if rec else None
    tl["video_frames"] = rec.frames if rec else 0
    (a.out / "timeline.json").write_text(json.dumps(tl, indent=1, default=str))
    (a.out / "social_log.json").write_text(json.dumps([x.__dict__ for x in loop.log], default=str))
    print(json.dumps(tl["latencies"], indent=1))
    print("wall", tl["wall_s"], "twin", tl["twin_s"], "video", tl["video"], tl["video_frames"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
