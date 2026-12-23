"""The console's constants and small free helpers (split out of server.py, which re-exports every name here)."""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

from roplay.models import default as _model, spec as _model_spec
from roplay.runtime.g2 import g2math, motion_gate
from roplay.runtime.g2.console import setup_tools as st
from roplay.runtime.navigation.base_limits import CEILING as NAV_DEFAULT, SPEEDS as NAV_SPEEDS, Limits as NavLimits
from roplay.runtime.g2.swallowed import swallowed

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
CPUS = (11, 12, 13)  # where our processes and gdk_service run (isolcpus elsewhere)
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
log = logging.getLogger("roplay.console")


def origin_ok(origin: Optional[str], host: Optional[str]) -> bool:
    """Same-origin and local: the page the tunnel serves, nothing else. A missing Origin is a
    non-browser client (curl, a script) on the laptop, which could use the tunnel anyway."""
    if origin is None:
        return True
    o = urlsplit(origin)
    return bool(host) and o.netloc == host and (o.hostname or "") in LOCAL_HOSTS


# The Mac's heartbeat helper (scripts/console_beater.py, user 12-15): browsers throttle a hidden tab's timers (Firefox,
# Safari, macOS Low Power Mode: 3.2 s gaps stopped two grip-trial runs), so a plain process on the laptop beats the
# dead-man on its own socket (/hb). The gate's 0.5 s rule is unchanged: the link to the laptop still stops the robot
# within 0.5 s. Its beats count only while a console page was heard within PAGE_QUIET_S: a page that froze, closed or
# crashed stops the robot within PAGE_QUIET_S (+0.5 s), not 0.5 s (user 12-15: "3 sec for now").
PAGE_QUIET_S = 3.0


def helper_may_beat(page_beats: Dict[str, float], now: float) -> bool:
    """The helper's beat counts: some open page sent a heartbeat within PAGE_QUIET_S (monotonic times)."""
    return bool(page_beats) and now - max(page_beats.values()) <= PAGE_QUIET_S


START_TIMEOUT_S = 300.0  # Starting: the voice process's "ready" must come within this of its start
HOME_CHECK_TIMEOUT_S = 30.0  # home.py check (reads the joints): as RESET's way-home check
HOME_GO_TIMEOUT_S = 300.0  # home.py go (moves the arms; a PAUSE mid-way counts against it)


def file_tail(path: str, n: int, block: int = 4096) -> str:
    """The last `n` characters of a text file, reading only its last `block` bytes (at least n); "" if unreadable."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - max(block, 4 * n)))
            return f.read().decode("utf-8", errors="replace")[-n:]
    except OSError:
        return ""


def hold_path() -> str:
    """The voice's mute while the session is Ready (run.py --hold-file): the console writes it before
    the voice process starts and removes it on Go (and whenever the session ends)."""
    return os.path.join(motion_gate.DIR, "roplay_voice_hold")


def gate_msg() -> Dict[str, Any]:
    s = motion_gate.state()
    return {"t": "gate", "state": list(s) if s else None, "since": motion_gate.closed_at() if s else None,
            "by": motion_gate.closed_by() if s else None, "active": motion_gate.activity(), "now": time.time(),
            "dir": motion_gate.DIR}


LIVE_SH = os.environ.get("ROPLAY_LIVE_SH") or os.path.join(HERE, "..", "voice", "live.sh")  # env: tests
G2 = os.path.dirname(HERE)
# home.py runs with the vendor GDK, which the console's venv doesn't load: a shell with env.sh
HOME_CMD = os.environ.get("ROPLAY_HOME_CMD") or \
    f"source ~/app/env.sh ~/app >/dev/null 2>&1; exec python3 {os.path.join(G2, 'home.py')}"
DRIVE_CMD = os.environ.get("ROPLAY_DRIVE_CMD") or \
    f"source ~/app/env.sh ~/app >/dev/null 2>&1; exec python3 {os.path.join(G2, 'drive.py')}"
ARM_SCENARIOS = ("cleanup", "ping_pong", "social")  # the scenarios that move an arm: Setup picks twin / real
# ... and those whose real arm runs at Setup's speed (--speed; the loud FAST SPEED note at Start session): the social
# session's gestures run at the same setting as the table job's picks (12-11, safety review D1)
SPEED_SCENARIOS = ("cleanup", "social")
# what a session runs besides persona / scenario; the TTS is models.yaml's console choice (qwen3fast)
VOICE_ARGS = f"--brain llm --tts {_model('tts', context='console')} --front board"
# The brains Setup offers. "local" is the console's --llm (llama.cpp; Go live starts it); "edge" is
# TensorRT Edge-LLM, started by hand (edgellm_llm.sh: its engines take long to build); "echo" has no LLM.
EDGE_LLM = os.environ.get("ROPLAY_EDGE_LLM", _model_spec("decider").server)
BRAIN_NAMES = {"local": "Local Qwen3-4B (llama.cpp)", "edge": "TensorRT Edge-LLM", "echo": "Echo (no LLM)"}
HOME_SCENE_MAX_AGE_S = 3600.0  # s: RESET's way home is checked against a look this recent (the base doesn't move in demo 1)
# LOOK NOW (the pipeline strip's button): a vision check without a session
LOOK_NOW_PHRASE = "the items"  # no words given: every item on the table (the eyes ask which one: nothing is picked)
LOOK_NOW_TIMEOUT_S = 120.0  # s: a one-shot look loads SAM 3 (~10 s) and takes ~20-30 s on the Thor

# the real arm's speed in a session (12-10 safety review D1, user: yes): "operator" = the class speeds (reaching up to
# 1.5 rad/s, arm points under 1.0 m/s) with only the operator, at the console with the e-stop, near the robot -- the
# supervised default until a live obstacle watch sets the speed from separation; "near" = the old NEAR caps
SPEEDS = ("operator", "near")
ARM_SETS = ("right", "both")  # the arms a real cleanup session picks with (voice run --arms; user 12-15: cleanup with both)
READY_PLANS = ("off", "on")  # ready plans (roplay.runtime.g2.ready_plans): off until the robot's eyes can name a kept frame
NAV_SPEED_ENV = "ROPLAY_NAV_SPEED"  # the base speed a session's nav lane drives at (roplay.social.nav_lane.nav_limits)
NAV_MODES = ("off", "on")  # the social session's base tools (go_to / follow / remember_place; session.yaml nav, $ROPLAY_NAV)
SETTINGS = {"speed": "operator", "arms": "right", "ready_plans": "off", "nav": "off", "nav_speed": NAV_DEFAULT, "start_pose": None, "brain": "local", "volume": 50, "endpoint": _model("turn"),
            "local_model": None, "edge_model": None}  # $ROPLAY_DATA/console.json; None: the CLI's / the script's
EDGE_DIR = os.environ.get("EDGELLM_DIR", "/data/roplay/edgellm")
ENDPOINTS = {"smart": "Smart Turn (answers ~250 ms after a finished sentence)", "silence": "700 ms of silence"}
# Robot -> Settings (plan M2): every setting the robot runs with, what it is and WHEN it applies, so the page never
# guesses. "choices" come from the same tuples the server checks against.
NEXT_SESSION, NEXT_PLAY, NOW = "next session", "next skill play", "now"
SETTING_INFO = {
    "speed": {"label": "Arm speed mode", "applies": [NEXT_SESSION, NEXT_PLAY], "choices": list(SPEEDS),
              "help": "operator: the class speeds (reaching up to 1.5 rad/s) with only the operator near the robot, at the "
                      "console with the e-stop; near: the slow NEAR caps"},
    "arms": {"label": "Arms (cleanup)", "applies": [NEXT_SESSION], "choices": list(ARM_SETS),
             "help": "right: the right arm first, the left only when the right's rehearsal is refused (as before 12-15); "
                     "both: each pick is planned with both arms and the better one moves (an item on the left, the left)"},
    "ready_plans": {"label": "Ready plans", "applies": [NEXT_SESSION], "choices": list(READY_PLANS),
                    "help": "pre-planned picks (cleanup, real arm): off until the eyes can name a kept frame"},
    "nav": {"label": "Navigation (base tools in the session)", "applies": [NEXT_SESSION], "choices": list(NAV_MODES),
            "help": "on: a social session offers go_to / follow / remember_place and Places can send the base "
                    "(twin base; the real robot has no base driver yet: robot-day N3 / N7)"},
    "nav_speed": {"label": "Base speed (navigation)", "applies": [NEXT_SESSION], "choices": list(NAV_SPEEDS),
                  "help": f"ceiling: our base ceiling; vendor: the vendor's navigation speed (${NAV_SPEED_ENV})",
                  # each setting's top speed in plain units, so the page never shows a bare name (polish 12-14 #6)
                  "values": {n: f"{NavLimits.named(n).vx:g} m/s" for n in NAV_SPEEDS}},
    "start_pose": {"label": "Start pose", "applies": [NOW], "help": "START checks the arms are there; RESET drives them there"},
    "brain": {"label": "Chat brain", "applies": [NEXT_SESSION], "choices": list(BRAIN_NAMES)},
    "volume": {"label": "Speaker volume", "applies": [NEXT_SESSION], "help": "0-100"},
    "endpoint": {"label": "End of turn", "applies": [NEXT_SESSION], "choices": list(ENDPOINTS)},
    "local_model": {"label": "Local LLM model", "applies": [NEXT_SESSION]},
    "edge_model": {"label": "Edge-LLM model", "applies": [NEXT_SESSION]},
}
CONTACT_INFO = {"need": g2math.VENDOR_CONTACT_SENSITIVITY_MIN, "checkout_ms": g2math.VENDOR_CONTACT_CHECKOUT_MS,
                "names": {v: k for k, v in g2math.CONTACT_SENSITIVITY.items()}}  # the read-back's judge (Robot -> Settings)
ID = __import__("re").compile(r"^[a-z0-9_]{1,40}$")


def scenarios() -> List[Dict[str, Any]]:
    """configs/scenarios/*.yaml for the Setup screen: what the robot does -- the job (prompt, items,
    rules, boosted word lists), venue, tables, run options, scripted tests ({id, name, error} when a
    file doesn't load)."""
    from roplay.scenario import SCENARIO_DIR, load_scenario

    out = []
    order = {"default": 0, "fast_food": 1, "cleanup": 2, "ping_pong": 3}
    for p in sorted(SCENARIO_DIR.glob("*.yaml"), key=lambda p: (order.get(p.stem, 9), p.stem)):
        try:
            sc = load_scenario(p)
            r = sc.job
            out.append({"id": sc.scenario_id, "name": sc.display_name, "summary": sc.summary,
                        "venue": sc.venue or "demo_booth", "scene": sc.scene, "options": sc.options.model_dump(),
                        "persona_overrides": sc.persona_overrides,
                        "tests": [t.model_dump() for t in sc.tests],
                        "job": {"prompt": r.system_prompt, "greeting": r.greeting, "menu": r.menu, "deliver": r.deliver,
                                "finish": r.finish, "words": r.words, "rules": r.rules, "stations": r.station_items(),
                                "home": r.home, "bin_at": r.bin_at, "actions": r.actions, "vocab": r.vocab}})
        except Exception as e:  # noqa: BLE001 -- a broken file shows as broken
            out.append({"id": p.stem, "name": p.stem, "error": f"{type(e).__name__}: {e}"[:300]})
    return out


# ---------------------------------------------------------------- personas (Setup screen)
def personas(scenario_ids=("fast_food",), data: Optional[str] = None) -> List[Dict[str, Any]]:
    """What the Setup screen lists: every voice persona (built-in, configs/voices.yaml, the operator's
    copies) with its edits, behaviour profile and boosted words per scenario."""
    out = st.roster(ROOT, data)
    from roplay.voice.vocab import Vocab, load_edits

    edits = load_edits(os.path.join(data, "words.json")) if data else {}
    loaded = {}
    for r in scenario_ids:
        try:
            from roplay.scenario import load_job

            loaded[r] = load_job(r)
        except Exception as swx:  # noqa: BLE001 -- the list still shows without word counts
            swallowed("console personas: load a scenario job", swx, logger="roplay.console")
    for p in out:
        p["words_by_scenario"] = {}
        for sid, job in loaded.items():
            try:
                p["words_by_scenario"][sid] = Vocab.for_session(job, p["base"] or p["id"], (), edits=edits.get(sid)).words()
            except Exception as swx:  # noqa: BLE001
                swallowed("console personas: boosted words", swx, logger="roplay.console")
        p["words"] = p["words_by_scenario"].get("fast_food") or next(iter(p["words_by_scenario"].values()), [])
    return out
