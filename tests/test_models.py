"""configs/models.yaml + roplay.models: every slot resolves, and every choice point that now reads the file
picks exactly what the old code picked (the old code paths are copied here verbatim as `legacy_*`), under
today's defaults and the env / platform combinations the old code looked at."""

import itertools
import os
import re
import sys
from pathlib import Path

import pytest

from roplay import models
from roplay.models import choose, spec

REPO = Path(__file__).resolve().parents[1]
ENVS = [{}, {"ROPLAY_EYES_SEG": "projection"}, {"ROPLAY_EYES_SEG": "MLX"}, {"ROPLAY_EYES_SEG": ""},
        {"ROPLAY_SAM3": "/w/sam3"}, {"ROPLAY_VLM_MODEL": "gemma-x"}, {"ROPLAY_DATA": "/tmp/rd"}]
PLATFORMS = ["darwin", "linux"]


# --- the old code paths (before configs/models.yaml), verbatim -------------------------------------------
def legacy_segmenter_kind(kind, env, platform):  # perception/eyes/segment.py make_segmenter
    return (kind or env.get("ROPLAY_EYES_SEG") or ("mlx" if platform == "darwin" else "torch")).lower()


def legacy_sam3_path(path, env):  # perception/eyes/segment.py TorchSam3.__init__
    return path or env.get("ROPLAY_SAM3") or "facebook/sam3"


def legacy_vlm_kind(kind, platform):  # scripts/eyes_scene.py look()
    return kind or ("mlx" if platform == "darwin" else "edge")


def legacy_vlm_client(kind, env):  # scripts/eyes_scene.py make_vlm: (url, model) of the ChatVlm
    return ("http://127.0.0.1:18090/v1", "local") if kind == "edge" else (kind, env.get("ROPLAY_VLM_MODEL", "local"))


def legacy_tts_fallback(tts, tts_fallback, no_fallback):  # voice/run.py main().tts()
    return None if no_fallback else (tts_fallback or ("kokoro" if tts == "qwen3fast" else None))


def legacy_smart_turn_torch_path(env):  # voice/turn.py SmartTurn.__init__
    return os.path.join(env.get("ROPLAY_DATA", "/data/roplay"), "smart_turn_v3_2.pt")


LEGACY_RUN_DEFAULTS = {  # voice/run.py's argparse defaults
    "stt": "nemotron", "stt_fallback": "parakeet", "endpoint": "smart", "llm_model": "local", "final_stt": "whisper",
    "dtln": "", "tts": "kokoro", "tts_fallback": "", "decider_url": "http://127.0.0.1:18090/v1/chat/completions",
    "llm_url": "http://127.0.0.1:18080/v1/chat/completions"}
LEGACY_VOICE_ARGS = "--brain llm --tts qwen3fast --front board"  # console/server.py
LEGACY_EDGE_LLM = "http://127.0.0.1:18090"
LEGACY_CONSOLE_LLM = "http://127.0.0.1:18080"
LEGACY_EDGELLM_EXTRA = {"cache_prompt": None, "chat_template_kwargs": {"enable_thinking": False}}


# --- the file itself --------------------------------------------------------------------------------------
def test_every_slot_resolves_to_one_of_its_candidates():
    cfg = models.load_config()
    want = {"vad", "aec", "turn", "stt", "stt_final", "tts", "llm_chat", "decider", "vlm", "segmenter", "depth",
            "grasp", "grip_rank", "pick_skill"}
    assert want <= set(models.slots())
    for slot in models.slots():
        for plat, env in itertools.product(PLATFORMS, [{}]):
            s = spec(slot, env=env, platform=plat)
            assert s.name in cfg["slots"][slot]["candidates"], (slot, s)
            assert s.fallback is None or s.fallback in cfg["slots"][slot]["candidates"], (slot, s)
            assert s.model and s.kind


def test_precedence_arg_env_context_platform_active():
    assert choose("tts", env={}) == ("kokoro", "active")
    assert choose("tts", context="console", env={}) == ("qwen3fast", "context:console")
    assert choose("tts", context="console", env={"ROPLAY_MODEL_TTS": "qwen3"}) == ("qwen3", "env:ROPLAY_MODEL_TTS")
    assert choose("tts", "kokoro", context="console", env={"ROPLAY_MODEL_TTS": "qwen3"}) == ("kokoro", "arg")
    assert choose("segmenter", env={}, platform="darwin") == ("mlx", "platform:darwin")
    assert choose("segmenter", env={"ROPLAY_EYES_SEG": "projection"}, platform="darwin") == \
        ("projection", "env:ROPLAY_EYES_SEG")
    assert spec("stt", "some_new_backend", env={}).fallback == "parakeet"  # the slot's fallback


def test_a_broken_file_is_refused(tmp_path, monkeypatch):
    p = tmp_path / "m.yaml"
    p.write_text("slots:\n  stt: {active: nope, candidates: {a: {}}}\n")
    with pytest.raises(ValueError, match="nope"):
        models.load_config(p)
    monkeypatch.setenv("ROPLAY_MODELS", str(p))
    with pytest.raises(ValueError):
        spec("stt")


# --- every wired choice point: the same answer as the old code -------------------------------------------
def test_segmenter_choice_is_the_old_one(monkeypatch):
    from roplay.perception.eyes import segment

    for env, plat, kind in itertools.product(ENVS, PLATFORMS, [None, "", "torch", "Projection"]):
        new = (kind or choose("segmenter", env=env, platform=plat)[0]).lower()
        assert new == legacy_segmenter_kind(kind, env, plat), (env, plat, kind)
    made = {}
    for cls in ("MlxSam3", "TorchSam3", "ProjectionSegmenter"):
        monkeypatch.setattr(segment, cls, lambda cls=cls, **kw: made.setdefault(cls, cls))
    for env in ENVS:  # the function itself, with this process's platform
        monkeypatch.delenv("ROPLAY_EYES_SEG", raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        want = legacy_segmenter_kind(None, dict(os.environ), sys.platform)
        if want in ("mlx", "torch", "projection"):
            got = segment.make_segmenter()
            assert got == {"mlx": "MlxSam3", "torch": "TorchSam3", "projection": "ProjectionSegmenter"}[want]
        for k in env:
            monkeypatch.delenv(k, raising=False)
    with pytest.raises(ValueError, match="unknown segmenter"):
        segment.make_segmenter("nope")


def test_sam3_weights_and_mlx_repos_are_the_old_ones():
    for env in ENVS:
        sam = spec("segmenter", "torch", env=env)
        for path in (None, "/given"):
            assert (path or env.get(sam["path_env"]) or sam["hf"]) == legacy_sam3_path(path, env)
    assert spec("segmenter", "mlx")["hf"] == "mlx-community/sam3-8bit"
    assert spec("vlm", "mlx")["hf"] == "lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit"
    from roplay.runtime.g2.eyes_look import SAM3_THOR

    assert SAM3_THOR == "/data/roplay/models/sam3-hf"


def test_vlm_choice_and_client_are_the_old_ones():
    from roplay.perception.eyes.vlm import EDGE_URL

    assert EDGE_URL == "http://127.0.0.1:18090/v1"
    for env, plat, kind in itertools.product(ENVS, PLATFORMS, [None, "", "edge", "mlx", "none", "http://x:1/v1"]):
        new_kind = kind or choose("vlm", env=env, platform=plat)[0]
        assert new_kind == legacy_vlm_kind(kind, plat)
        served = spec("vlm", "edge")["served_name"]
        new = (EDGE_URL, served) if new_kind == "edge" else (new_kind, env.get("ROPLAY_VLM_MODEL", served))
        assert new == legacy_vlm_client(new_kind, env)


def test_run_py_defaults_are_the_old_ones():
    from roplay.runtime.g2.voice.run import build_parser

    a = vars(build_parser().parse_args(["loop"]))
    assert {k: a[k] for k in LEGACY_RUN_DEFAULTS} == LEGACY_RUN_DEFAULTS


def test_tts_fallback_is_the_old_one():
    from roplay.models import fallback_of

    for tts, fb, nofb in itertools.product(["kokoro", "qwen3", "qwen3fast", "new_one"], ["", "kokoro", "qwen3"],
                                           [False, True]):
        new = None if nofb else (fb or fallback_of("tts", tts))
        assert new == legacy_tts_fallback(tts, fb, nofb), (tts, fb, nofb)


def test_smart_turn_is_the_old_one():
    from roplay.voice import turn

    assert (turn.REPO, turn.FILE) == ("pipecat-ai/smart-turn-v3", "smart-turn-v3.2-cpu.onnx")
    for env in ENVS:
        assert models.expand(turn._SMART["torch_path"], env) == legacy_smart_turn_torch_path(env)


def test_the_decider_and_the_chat_brain_are_the_old_ones():
    from roplay.voice.brain_link import EDGELLM_EXTRA

    d = spec("decider")
    assert (d.chat_url, d["served_name"], d.server) == (LEGACY_RUN_DEFAULTS["decider_url"], "local", LEGACY_EDGE_LLM)
    assert dict(d["extra"]) == LEGACY_EDGELLM_EXTRA == EDGELLM_EXTRA
    c = spec("llm_chat")
    assert (c.chat_url, c["served_name"], c.server) == (LEGACY_RUN_DEFAULTS["llm_url"], "local", LEGACY_CONSOLE_LLM)


def test_stub_brain_defaults_are_the_old_ones(monkeypatch):
    import roplay.orchestrator.decider as decider_mod
    from roplay.voice import brain_link

    seen = {}

    class Spy:
        def __init__(self, url, model, extra, timeout):
            seen.update(url=url, model=model, extra=extra, timeout=timeout)

    monkeypatch.setattr(decider_mod, "OpenAIDecider", Spy)
    brain_link.stub_brain("fast_food_counter", "hothead")
    assert seen == {"url": "http://127.0.0.1:18090/v1/chat/completions", "model": "local",
                    "extra": LEGACY_EDGELLM_EXTRA, "timeout": 30}


def test_console_defaults_are_the_old_ones(monkeypatch):
    from roplay.runtime.g2.console import server

    assert server.VOICE_ARGS == LEGACY_VOICE_ARGS
    assert server.SETTINGS["endpoint"] == "smart"
    if "ROPLAY_EDGE_LLM" not in os.environ:
        assert server.EDGE_LLM == LEGACY_EDGE_LLM
    src = (REPO / "roplay/runtime/g2/console/server.py").read_text()
    assert '_model_spec("llm_chat").server' in src and spec("llm_chat").server == LEGACY_CONSOLE_LLM


# --- the shell scripts / unit: not read at run time (the boot unit runs a copy outside the repo), pinned --
def test_edgellm_script_serves_the_configured_decider():
    sh = (REPO / "roplay/runtime/g2/edgellm_llm.sh").read_text()
    d = spec("decider")
    m = re.search(r"^DEMO_MODEL=(\S+) DEMO_SPEC='(.*)'$", sh, re.M)
    assert m and m.group(1) == d["model_dir"] and m.group(2) == d["speculative"]
    assert "--served-model-name local" in sh and d["served_name"] == "local"
    assert "PORT=${BAKEOFF_PORT:-18090}" in sh and d.server.endswith(":18090")
    unit = (REPO / "roplay/runtime/g2/roplay-edgellm.service").read_text()
    assert f"{d['unit']}.service" == "roplay-edgellm.service" and "edgellm_llm.sh serve" in unit
    assert d["path"].endswith("/" + d["model_dir"])


def test_llama_script_serves_the_configured_chat_model():
    sh = (REPO / "roplay/runtime/g2/voice/llm.sh").read_text()
    c = spec("llm_chat")
    repo_dir = "models--" + c["hf"].replace("/", "--")
    assert f"{repo_dir}/snapshots/*/{c['file']}" in sh
    assert "--alias local" in sh and c["served_name"] == "local"
    assert "PORT=${LLM_PORT:-18080}" in sh and c.server.endswith(":18080")


def test_tts_size_and_vad_are_pinned():
    from roplay.voice import voice_lock

    assert spec("tts", "qwen3fast")["size"]["default"] == "1.7b"
    src = (REPO / "roplay/voice/voice_lock.py").read_text()
    assert 'else "1.7b"' in src and "ROPLAY_TTS_SIZE" in src and voice_lock.SIZES[0] == "1.7b"
    fb = (REPO / "roplay/runtime/g2/voice/front_board.py").read_text()
    assert 'models/silero_vad.onnx' in fb and spec("vad").name == "silero"
