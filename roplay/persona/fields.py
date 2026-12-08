"""Every persona setting the console can edit: path, label, kind, limits, help and where it acts.

The console's persona editor is drawn from this list (``FIELDS``), so a new setting is one entry here
plus the schema field (tests check they match). ``uses`` says what reads it today
(docs/persona_role_scenario.md): live = the voice loop and face; brain = the tool brain's prompt and
tools (Go live with the tools brain); motion = the motion lane (not read on the robot yet); twin =
the sim / bench only.
"""

from __future__ import annotations

from typing import Any, Dict, List

from roplay.storage.schemas import EMOTIONS, FACE_EVENTS, ON_CHANGE

GROUPS = ("Character", "Behaviour", "Memory", "Voice", "Body")


def F(path: str, label: str, kind: str, group: str, uses: str, help: str = "", **kw) -> Dict[str, Any]:
    return {"path": path, "label": label, "kind": kind, "group": group, "uses": uses, "help": help, **kw}


FIELDS: List[Dict[str, Any]] = [
    # -- Character: how it talks
    F("display_name", "Name", "text", "Character", "live", "On the roster card.", max=60),
    F("summary", "Summary", "text", "Character", "live", "One line under the name.", max=200),
    F("character.prompt", "Personality prompt", "longtext", "Character", "live",
      "How it talks and behaves; added after the role's prompt. Don't name the job here.", max=4000),
    F("character.mood", "Mood", "text", "Character", "brain", "One word: the card's tag.", max=30),
    F("character.verbosity", "Reply length", "choice", "Character", "live",
      "short ~80 characters a reply, normal ~160, chatty ~280.", choices=["short", "normal", "chatty"]),
    F("character.lines.greet", "Greeting", "lines", "Character", "live",
      "Examples for the opening line the session's LLM writes for the scenario in this voice; said as-is "
      "(one at random) only when there is no LLM line and the scenario has no greeting of its own."),
    F("character.lines.interrupted", "When the order changes", "lines", "Character", "off",
      "Not given to the brain: as examples the model copied them instead of acting (bake-off 2026-12-02)."),
    F("character.lines.interrupted_escalated", "When it changes again", "lines", "Character", "off",
      "Not given to the brain: as examples the model copied them instead of acting (bake-off 2026-12-02)."),
    F("character.lines.error", "When something fails", "lines", "Character", "off",
      "Not given to the brain: as examples the model copied them instead of acting (bake-off 2026-12-02)."),
    F("character.lines.handover", "At the hand-over", "lines", "Character", "off",
      "Not given to the brain: as examples the model copied them instead of acting (bake-off 2026-12-02)."),
    # -- Behaviour: how it does the job
    F("behaviour.on_change", "When the order changes mid-task", "choice", "Behaviour", "brain",
      "finish_current_first: puts the item in hand where it was going, then switches. stash_and_confirm: "
      "repeats the change, sets the item down neatly. discard_in_bin: bins it.", choices=list(ON_CHANGE)),
    F("behaviour.argues_back", "Argues back", "bool", "Behaviour", "brain", "Pushes back on changes (still does them)."),
    F("behaviour.confirms_changes", "Confirms changes", "bool", "Behaviour", "brain", "Repeats the new order back first."),
    F("behaviour.double_checks", "Double-checks", "bool", "Behaviour", "brain", "Talks through a retry (the robot always looks again and retries a failed pick once: robot policy)."),
    F("behaviour.takes_shortcuts", "Takes shortcuts", "bool", "Behaviour", "brain",
      "Trusts its memory (skips the look), nearest item. Never skips safety."),
    F("behaviour.escalation_threshold", "Changes before it escalates", "int", "Behaviour", "twin",
      "The sim's reflex gesture switches to the escalated one after this many changes.", min=1, max=10),
    F("behaviour.greets_first", "Greets first", "bool", "Behaviour", "live", "Says its greeting when the session starts."),
    # -- Memory
    F("memory.half_life_s", "Memory half-life (s)", "number", "Memory", "brain",
      "How fast it stops trusting where it saw things.", min=1, max=3600, step=1),
    F("memory.forget_threshold", "Look again below", "number", "Memory", "brain",
      "Confidence under which it looks again instead of trusting its memory.", min=0, max=1, step=0.05),
    F("memory.track_grudge", "Holds a grudge", "bool", "Memory", "off", "Brings up earlier changes. Not used yet."),
    # -- Voice
    F("voice.qwen3.design", "Voice description", "longtext", "Voice", "live",
      "Who the voice is (Qwen3 VoiceDesign). Changing it needs a new voice lock to stay stable.", max=1000),
    F("voice.qwen3.instruct", "Speaking style", "longtext", "Voice", "live",
      "Style for the built-in speaker when there is no description.", max=1000),
    F("voice.kokoro.voice", "Fallback voice", "text", "Voice", "live", "Kokoro voice id (am_michael, af_bella, ...).", max=40),
    F("voice.kokoro.speed", "Fallback speed", "number", "Voice", "live", min=0.5, max=1.5, step=0.05),
    F("voice.fillers", "Fillers", "lines", "Voice", "live",
      "Said when a reply is slow to start. Non-committal (never \"Sure!\"): the reply may be a no."),
    F("voice.barge_in", "When talked over", "choice", "Voice", "live",
      "yield: stops at once. finish_clause: finishes the words already playing.", choices=["yield", "finish_clause"]),
    # -- Body
    F("body.speed", "Speed", "number", "Body", "motion", "x the skill's speed; the motion gate caps it.", min=0.3, max=1.2, step=0.05),
    F("body.accel", "Acceleration", "number", "Body", "motion", min=0.3, max=1.5, step=0.05),
    F("body.pause_before_move_s", "Pause before moving (s)", "number", "Body", "motion", min=0, max=3, step=0.1),
    F("body.place_style", "Places items", "choice", "Body", "brain", "neat: set down. firm: a short drop.",
      choices=["neat", "firm"]),
    F("body.handover_style", "Hand-over", "choice", "Body", "brain", choices=["slide", "assertive"]),
    *[F(f"body.face.{e}", f"Face: {e}", "choice", "Body", "live", "The eyes' emotion" +
        (" at rest." if e == "idle" else f" at {e}."), choices=[""] + list(EMOTIONS)) for e in FACE_EVENTS],
    F("body.led_rgb", "Head light", "rgb", "Body", "off",
      "Not used yet: while we hold the LEDs the robot can't show its own fault / e-stop warnings on them."),
    *[F(f"body.clips.{c}", f"Gesture: {c}", "text", "Body", "twin", "A body clip (no gesture player on the G2 yet).", max=40)
      for c in ("idle", "interrupted", "escalated", "error", "handover")],
]


def get_path(d: Dict[str, Any], path: str) -> Any:
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def set_path(d: Dict[str, Any], path: str, value: Any) -> None:
    *head, last = path.split(".")
    for k in head:
        d = d.setdefault(k, {})
    d[last] = value


def del_path(d: Dict[str, Any], path: str) -> None:
    """Remove a leaf and any dicts it leaves empty."""
    keys = path.split(".")
    trail = [d]
    for k in keys[:-1]:
        if not isinstance(trail[-1].get(k), dict):
            return
        trail.append(trail[-1][k])
    trail[-1].pop(keys[-1], None)
    for i in range(len(keys) - 1, 0, -1):
        if not trail[i]:
            trail[i - 1].pop(keys[i - 1], None)


def leaf_paths(d: Dict[str, Any], prefix: str = "") -> List[str]:
    out = []
    for k, v in (d or {}).items():
        p = f"{prefix}{k}"
        out += leaf_paths(v, p + ".") if isinstance(v, dict) and v else [p]
    return out


def clean(field: Dict[str, Any], value: Any) -> Any:
    """A value from the console, checked against its field (the schema checks the rest)."""
    k = field["kind"]
    if k in ("text", "longtext"):
        if not isinstance(value, str) or len(value) > field.get("max", 4000):
            raise ValueError(f"{field['label']}: text, up to {field.get('max', 4000)} characters")
        return value.strip()
    if k == "lines":
        if isinstance(value, str):
            value = [x for x in value.splitlines()]
        if not isinstance(value, list) or len(value) > 20 or not all(isinstance(x, str) and len(x) <= 200 for x in value):
            raise ValueError(f"{field['label']}: up to 20 lines of 200 characters")
        return [x.strip() for x in value if x.strip()]
    if k == "bool":
        if not isinstance(value, bool):
            raise ValueError(f"{field['label']}: true or false")
        return value
    if k in ("number", "int"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{field['label']}: a number")
        if not field.get("min", -1e9) <= value <= field.get("max", 1e9):
            raise ValueError(f"{field['label']}: {field.get('min')} to {field.get('max')}")
        return int(value) if k == "int" else float(value)
    if k == "choice":
        if value not in field["choices"]:
            raise ValueError(f"{field['label']}: one of {field['choices']}")
        return value
    if k == "rgb":
        if value is None or value == "":
            return None
        if not (isinstance(value, list) and len(value) == 3 and all(isinstance(c, int) and 0 <= c <= 255 for c in value)):
            raise ValueError(f"{field['label']}: three 0-255 values")
        return value
    raise ValueError(f"unknown kind {k!r}")


BY_PATH = {f["path"]: f for f in FIELDS}
