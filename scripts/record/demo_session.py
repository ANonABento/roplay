"""Record a twin social session end to end with the recorder on, then inspect it and export it as LeRobot v3.

    ROPLAY_RECORD_DIR=/tmp/sessions python scripts/record/demo_session.py --out /tmp/rec_demo [--cams head_color:10]

The session: the twin arm (real time), a scripted brain (three turns: a greeting with a small arm move as `act`, a
question, a goodbye with another move), a stand-in speaker that publishes 0.3 s of tone per spoken piece the way
HalSpeaker does (play times), the head camera rendered by the twin at the --cams rate. Nothing touches a robot.
Prints the sync report (scripts/record/session.py inspect), exports the session to <out>/lerobot (v3.0; parquet
staged when this Python has no pyarrow) and reads it back.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cams", default="head_color:10")
    ap.add_argument("--hz", default="30")
    a = ap.parse_args()
    os.environ["ROPLAY_RECORD"] = "1"
    os.environ.setdefault("ROPLAY_RECORD_DIR", str(Path(a.out) / "sessions"))
    os.environ["ROPLAY_RECORD_CAMS"] = a.cams
    os.environ["ROPLAY_RECORD_HZ"] = a.hz
    os.environ.setdefault("ROPLAY_SIGHT", "0")
    os.environ.setdefault("ROPLAY_SPEECH_SIGHT", "0")
    import logging

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    import roplay.social.session_live as sl
    from roplay import recording
    from roplay.factory.episodes.adapter import G2Adapter
    from roplay.orchestrator.decider import Decision, ScriptedDecider
    from roplay.recording import lerobot3, sync
    from roplay.recording.fake_session import FakeHalSpeaker
    from roplay.storage.schemas import Receipt

    sl.DATA = Path(a.out) / "social_records"

    def player(brain, robot, skills):
        def act(clip):  # a small arm move at the speed cap, in real time (the twin refuses the clips' 1.5 rad/s)
            j = G2Adapter(robot.profile).arm_joints[3]
            q = robot.joint_positions([j])[0]
            robot.move_joints([j], [q - 0.2], 0.25)
            robot.move_joints([j], [q], 0.25)
            return Receipt(tool="act", args={"clip": clip}, status="done", say="ok")
        brain.tb.skills.act = act
        return ["wave", "nod"]
    script = {"hi": Decision("Hello there! Nice to meet you.", "act", {"clip": "wave"}),
              "what can you do": Decision("I can wave, nod and chat with you."),
              "bye": Decision("Goodbye, see you soon!", "act", {"clip": "nod"})}

    def decide(msgs):
        last = next(m["content"] for m in reversed(msgs) if m["role"] == "user")
        line = last.split("\n", 1)[0].split(":", 1)[-1].strip().lower()
        return script.get(line, Decision("Okay."))
    s = sl.SocialLive.open("default", ScriptedDecider(decide), arm="twin", player=player, frames=None)
    s.robot.realtime = True
    spk = FakeHalSpeaker()
    rec = recording.record_session(s, "social", models=["decider=scripted@demo", "tts=tone@demo"], persona="default")
    recording.attach_voice(out=spk)

    def speech(piece):
        n = max(1, len(piece.split()))
        for _ in range(n):  # ~0.2 s of tone per word, in 100 ms chunks, paced like the HAL speaker
            spk._publish((np.sin(np.arange(1600) / 4.0) * 8000).astype("<i2").tobytes())
            time.sleep(0.09)
    s.brain.speech = speech
    t0 = time.time()
    for line in ("hi", "what can you do", "bye"):
        rec.event("stt.final", text=line, backend="scripted", t_begin=rec.now() - 0.8, t_end=rec.now())  # (no mic here)
        s.brain.hear(line)
        s.brain.runner.wait_idle(60.0)
        time.sleep(1.0)
    print(f"session ran {time.time() - t0:.1f} s")
    s.close()
    rep = sync.report(rec.dir)
    print("\n".join(sync.lines(rep)))
    out = lerobot3.export(rec.dir, Path(a.out) / "lerobot", fps=30)
    print(json.dumps(out, indent=1, default=str))
    ep = lerobot3.read_episode(Path(a.out) / "lerobot")
    print("read back:", {k: getattr(v, "shape", None) for k, v in ep["table"].items()}, "videos:",
          {k: str(v) for k, v in ep["videos"].items()}, "sidecar lines:", len(ep["sidecar"]), "task:", ep["task"])
    (Path(a.out) / "report.json").write_text(json.dumps({"sync": rep, "export": out}, indent=1, default=str))
    print("session:", rec.dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
