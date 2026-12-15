from roplay.embodiment import load_profile
from roplay.persona import load_all
from roplay.skills import load_library


def test_three_personas_differ_where_it_matters():
    p = load_all()
    assert {"default", "hothead", "rookie", "burnout", "synthetic"} <= set(p)
    strategies = {n: x.behaviour.on_change for n, x in p.items()}
    assert len(set(strategies.values())) == 3
    assert p["hothead"].behaviour.argues_back
    assert not p["rookie"].behaviour.argues_back and p["rookie"].behaviour.confirms_changes
    assert p["rookie"].behaviour.double_checks
    assert p["burnout"].behaviour.takes_shortcuts
    assert p["burnout"].body.speed < p["rookie"].body.speed


def test_persona_skills_exist():
    lib = load_library()
    from roplay.orchestrator.tools import HANDOVER_STYLES, PLACE_STYLES

    for persona in load_all().values():
        assert PLACE_STYLES[persona.body.place_style] in lib
        assert HANDOVER_STYLES[persona.body.handover_style] in lib


def test_old_persona_format_still_loads_and_slacker_is_burnout():
    from roplay.persona import load_persona
    from roplay.storage.schemas import PersonaProfile

    old = {"persona_id": "x", "display_name": "X",
           "orchestrator": {"interruption_strategy": "discard_in_bin", "takes_shortcuts": True, "system_prompt_addon": "Hi."},
           "memory": {"spatial_decay_half_life_sec": 12.0},
           "execution": {"velocity_scale": 0.6, "preferred_place_skill": "firm_drop_on_tray"},
           "character": {"default_mood": "tired", "idle_clip": "slump", "interruption_clip": "sigh", "escalated_clip": "",
                         "error_clip": "", "handover_clip": "", "face_theme": "droopy", "led_rgb": [1, 2, 3]}}
    p = PersonaProfile.model_validate(old)
    assert p.behaviour.on_change == "discard_in_bin" and p.behaviour.takes_shortcuts and p.character.prompt == "Hi."
    assert p.memory.half_life_s == 12.0 and p.body.speed == 0.6 and p.body.place_style == "firm"
    assert p.body.clips.interrupted == "sigh" and p.body.led_rgb == (1, 2, 3)
    assert load_persona("slacker").persona_id == "burnout"


def test_overrides_go_on_top_and_are_checked():
    import pytest
    from roplay.persona import load_persona

    p = load_persona("hothead", {"body": {"speed": 0.5}, "voice": {"fillers": ["Ugh."]}})
    assert p.body.speed == 0.5 and p.voice.fillers == ["Ugh."] and p.body.place_style == "firm"
    with pytest.raises(Exception):
        load_persona("hothead", {"body": {"speed": 5}})
    with pytest.raises(Exception):
        load_persona("hothead", {"body": {"face": {"greet": "furious"}}})


def test_personas_never_name_the_job():
    for p in load_all().values():
        text = (p.character.prompt + " " + p.summary).lower()
        assert not any(w in text for w in ("fast-food", "fast food", "counter", "burger")), p.persona_id


def test_handwritten_skills_fit_the_g2_gripper():
    lib = load_library()
    grip = load_profile("agibot_g2_omnipicker").end_effectors["right_tool"]
    assert {"pick_soda_cup", "pick_burger_box", "quick_place", "firm_drop_on_tray",
            "drop_in_bin", "slide_tray_forward"} <= set(lib)
    for s in lib.values():
        v = s.verified_embodiments["agibot_g2_omnipicker"]
        assert v.source == "handwritten" and v.sim_success_rate is None  # no invented sim numbers
        assert 0.0 <= v.gripper_width_m <= grip.max_width_m
        assert abs(grip.command_for_width(v.gripper_width_m) - v.gripper_angle_rad) < 1e-3


def test_every_editable_field_is_a_persona_setting_and_round_trips():
    from roplay.persona import load_persona
    from roplay.persona.fields import FIELDS, GROUPS, get_path
    from roplay.storage.schemas import PersonaProfile

    d = load_persona("hothead").model_dump(mode="json")
    sample = {"text": "x", "longtext": "x", "lines": ["a"], "bool": True, "number": 0.5, "int": 2, "rgb": [1, 2, 3]}
    for f in FIELDS:
        assert f["group"] in GROUPS and f["uses"] in ("live", "brain", "motion", "twin", "off")
        head = f["path"].rsplit(".", 1)[0]
        assert "." not in f["path"] or get_path(d, head) is not None or head.startswith("voice.qwen3"), f["path"]
        v = f["choices"][-1] if f["kind"] == "choice" else sample[f["kind"]]
        v = max(f.get("min", v), min(f.get("max", v), v)) if f["kind"] in ("number", "int") else v
        p = load_persona("hothead", _nest(f["path"], v))
        assert get_path(p.model_dump(mode="json"), f["path"]) in (v, tuple(v) if isinstance(v, list) else v), f["path"]
    assert PersonaProfile.model_validate(d)


def _nest(path, v):
    out = cur = {}
    *head, last = path.split(".")
    for k in head:
        cur = cur.setdefault(k, {})
    cur[last] = v
    return out


def test_live_persona_settings():
    import random
    from roplay.persona import load_persona
    from roplay.role import load_role
    from roplay.voice.persona_live import greet_line, hold_hook, reply_style

    hot, role = load_persona("hothead"), load_role("fast_food")
    assert greet_line(hot, role, random.Random(0)) == role.greeting  # the scenario's greeting wins
    bare = role.model_copy(update={"greeting": ""})
    assert greet_line(hot, bare, random.Random(0)) in hot.character.lines["greet"]  # none: the persona's
    assert greet_line(load_persona("default"), role) == role.greeting
    cleanup = load_role("cleanup")  # 12-08: the rookie greeted the cleanup table with its fast-food line
    assert greet_line(load_persona("rookie"), cleanup) == "Hi! Want something off the table?"
    quiet = load_persona("hothead", {"behaviour": {"greets_first": False}})
    assert greet_line(quiet, role) == "" and greet_line(quiet, role, always=True)
    assert reply_style(hot)[1] < reply_style(load_persona("default"))[1]

    class Out:
        n = 0

        def pause(self):
            Out.n += 1

    out = Out()
    assert hold_hook(out, load_persona("rookie")) == out.pause  # yields at once
    h = hold_hook(out, hot, delay_s=0.05)  # finishes its words, unless it was a false alarm
    h()
    h.cancel_pending()
    import time
    time.sleep(0.1)
    assert Out.n == 0
    h()
    time.sleep(0.1)
    assert Out.n == 1


def test_persona_voice_comes_from_the_persona_file():
    from roplay.voice.voices import load_voices

    v = load_voices(None)
    assert {"default", "rookie", "burnout", "hothead", "synthetic"} <= set(v)
    h = v["hothead"]
    assert h.barge_in == "finish_clause" and h.qwen3["clone"] == "hothead" and h.kokoro["voice"] == "am_fenrir"
    assert h.qwen3["fillers"] == ["Yeah.", "Hold on.", "Gimme a sec.", "Hang on, hang on."] and "What do you want?" in h.qwen3["phrases"]  # pre-rendered
    assert not any("*" in x or "{" in x for x in v["burnout"].qwen3.get("phrases", []))


def test_eyes_schema_and_mood_tags_know_the_same_emotions():
    import importlib.util
    import pathlib

    from roplay.storage.schemas import EMOTIONS
    from roplay.voice.loop import MOODS

    spec = importlib.util.spec_from_file_location("eyes", pathlib.Path("roplay/runtime/g2/face/eyes.py"))
    eyes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eyes)  # no GTK / cairo needed to import
    assert set(eyes.EMOTIONS) == set(EMOTIONS) == set(MOODS)
    assert set(eyes.MANNER) <= set(EMOTIONS)
    for p in load_all().values():  # every persona's face uses emotions the eyes can draw
        assert set(p.body.face.values()) <= set(EMOTIONS)


def test_tool_brain_results_drive_the_face():
    from roplay.persona import load_persona
    from roplay.storage.schemas import MemoryState, Receipt
    from roplay.voice.persona_live import receipt_face

    class Face:
        def __init__(self):
            self.sent = []

        def send(self, **m):
            self.sent.append(m.get("emotion"))

    class World:
        memory = MemoryState()

    hot, face, w = load_persona("hothead"), Face(), World()
    on = receipt_face(face, hot, w)
    on(Receipt(tool="fetch", status="done", say=""))  # nothing to show
    on(Receipt(tool="pick", status="failed", say=""))
    w.memory.record_interruption()
    on(Receipt(tool="order", status="done", say=""))
    w.memory.record_interruption()
    on(Receipt(tool="order", status="done", say=""))  # 2nd change: escalated
    on(Receipt(tool="hand_over", status="done", say=""))
    f = hot.body.face
    assert face.sent == [f["error"], f["interrupted"], f["escalated"], f["handover"]]
    assert receipt_face(face, load_persona("default"), w) is None  # no face map: nothing


def test_mateo_loads_and_is_listed_everywhere():
    """The code-switching persona (12-12): valid, in the console's roster and the voice table, and every
    fixed line is one the TTS gets as written (speakable() drops *stars* and ¡ ¿: "*sighs*" is read out)."""
    import os

    from roplay.persona import load_persona, persona_ids
    from roplay.runtime.g2.console import setup_tools as st
    from roplay.voice.loop import speakable
    from roplay.voice.voices import load_voices

    p = load_persona("mateo")
    assert "mateo" in persona_ids() and p.display_name == "Mateo" and not p.hidden
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    card = next(x for x in st.roster(root, None) if x["id"] == "mateo")
    assert card["voice"]["key"] == "design" and "Mexican" in card["voice"]["text"]
    v = load_voices(None)["mateo"]
    assert v.qwen3["quant"] == "Q8_0" and v.kokoro["voice"] and v.qwen3["fillers"] == p.voice.fillers
    said = [x for xs in p.character.lines.values() for x in xs if "{" not in x] + p.voice.fillers
    assert all(speakable(x) == x for x in said), [x for x in said if speakable(x) != x]
    assert any(c in " ".join(said) for c in "ÁáÉéÍíÓóÚú")  # Spanish kept with its accents


def test_proctor_loads_and_is_listed_everywhere():
    """The dry lab-AI persona (12-15): valid, listed in the console's roster, speaks with synthetic's locked
    voice (no new lock), and every fixed line is one the TTS gets as written."""
    import os

    from roplay.persona import load_persona, persona_ids
    from roplay.runtime.g2.console import setup_tools as st
    from roplay.voice.loop import speakable
    from roplay.voice.voices import load_voices

    p = load_persona("proctor")
    assert "proctor" in persona_ids() and p.display_name == "Proctor" and not p.hidden
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert any(x["id"] == "proctor" for x in st.roster(root, None))
    v = load_voices(None)["proctor"]
    assert v.qwen3["clone"] == "synthetic" and v.qwen3["fillers"] == p.voice.fillers
    assert os.path.exists(os.path.join(root, "configs", "voices", "refs", "synthetic.spk"))
    said = [x for xs in p.character.lines.values() for x in xs if "{" not in x] + p.voice.fillers
    assert all(speakable(x) == x for x in said), [x for x in said if speakable(x) != x]
