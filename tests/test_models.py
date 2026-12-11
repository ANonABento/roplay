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
        def __init__(self, url, model, extra, timeout, dialect=None):
            seen.update(url=url, model=model, extra=extra, timeout=timeout, dialect=dialect)

    monkeypatch.setattr(decider_mod, "OpenAIDecider", Spy)
    brain_link.stub_brain("fast_food_counter", "hothead")
    # + the yaml's dialect (auto until the Thor capture check; tests/test_dialects.py proves gemma4 identical on the stored corpus)
    assert seen == {"url": "http://127.0.0.1:18090/v1/chat/completions", "model": "local",
                    "extra": LEGACY_EDGELLM_EXTRA, "timeout": 30, "dialect": "auto"}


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


# --- step 2: one registry for every slot; the clients it makes are the old ones ---------------------------
LEGACY_STT_BACKENDS = {
    "nemotron": "roplay.voice.backends.stt_nemotron:NemotronStreamingSTT",
    "parakeet": "roplay.voice.backends.stt_parakeet:ParakeetSTT",
    "whisper": "roplay.voice.backends.stt_whisper:WhisperSTT",
}
LEGACY_TTS_BACKENDS = {
    "qwen3": "roplay.voice.backends.tts_qwen3:Qwen3TTS",
    "kokoro": "roplay.voice.backends.tts_kokoro:KokoroTTS",
    "qwen3fast": "roplay.voice.backends.tts_sidecar:SidecarTTS",
}


def test_voice_tables_are_the_registry_s_and_unchanged():
    from roplay.models.registry import registry
    from roplay.voice import registry as voice_registry

    assert voice_registry.STT_BACKENDS == LEGACY_STT_BACKENDS and voice_registry.TTS_BACKENDS == LEGACY_TTS_BACKENDS
    assert voice_registry.STT_BACKENDS is registry("stt").table is registry("stt_final").table
    assert voice_registry.TTS_BACKENDS is registry("tts").table
    with pytest.raises(KeyError, match="unknown backend 'nope'"):
        voice_registry._load(voice_registry.STT_BACKENDS, "nope")


def test_every_configured_candidate_has_an_adapter_that_imports():
    from roplay.models.registry import registry, resolve_target

    for slot in ("stt", "stt_final", "tts", "turn", "llm_chat", "decider", "vlm", "segmenter", "grip_rank"):
        for name in models.load_config()["slots"][slot]["candidates"]:
            s = spec(slot, name)
            assert callable(resolve_target(registry(slot).table[s.kind])), (slot, name)


def test_registry_loads_lazily_once():
    from roplay.models.registry import Registry

    made = []
    r = Registry("x", {"a": lambda **kw: made.append(kw) or len(made)})
    get = r.lazy("a", k=1)
    assert made == [] and not get.loaded
    assert get() == 1 and get() == 1 and made == [{"k": 1}]


def _attrs(o, names):
    return {n: getattr(o, n) for n in names}


DECIDER_ATTRS = ("url", "model", "extra", "timeout", "temperature", "max_tokens", "stop")


def test_the_decider_client_is_the_old_one():
    from roplay.models.registry import make
    from roplay.orchestrator.decider import OpenAIDecider

    url = LEGACY_RUN_DEFAULTS["decider_url"]
    for u in (url, "http://elsewhere:1/v1/chat/completions"):  # run.py: --decider-url, timeout 60
        old = OpenAIDecider(url=u, model="local", extra=LEGACY_EDGELLM_EXTRA, timeout=60)
        assert _attrs(make("decider", url=u, timeout=60), DECIDER_ATTRS) == _attrs(old, DECIDER_ATTRS)
    old = OpenAIDecider(url=url, model="local", extra=LEGACY_EDGELLM_EXTRA, timeout=30)  # stub_brain
    assert _attrs(make("decider", url=None, model=None, timeout=30, extra=LEGACY_EDGELLM_EXTRA),
                  DECIDER_ATTRS) == _attrs(old, DECIDER_ATTRS)


def test_the_chat_brain_client_is_the_old_one():
    from roplay.models.registry import make
    from roplay.voice.loop import OpenAICompatBrain

    names = ("url", "model", "timeout", "max_turns", "max_sentences", "soft_chars")
    for url, model in ((LEGACY_RUN_DEFAULTS["llm_url"], "local"), ("http://x:1/v1/chat/completions", "")):
        old = OpenAICompatBrain(url, model=model, soft_chars=99, system="sys")
        new = make("llm_chat", url=url, model=model, soft_chars=99, system="sys")
        assert type(new) is OpenAICompatBrain and _attrs(new, names) == _attrs(old, names)


def _eyes_scene():
    import importlib.util

    s = importlib.util.spec_from_file_location("eyes_scene_t", REPO / "scripts" / "eyes_scene.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def test_the_vlm_client_is_the_old_one(monkeypatch):
    from roplay.perception.eyes import vlm as vlm_mod

    monkeypatch.setattr(vlm_mod.ChatVlm, "check", lambda self: "images")
    monkeypatch.setattr(vlm_mod.ChatVlm, "why", "test", raising=False)
    es = _eyes_scene()
    for env in ENVS:
        for kind in ("edge", "http://x:1/v1"):
            monkeypatch.delenv("ROPLAY_VLM_MODEL", raising=False)
            for k, v in env.items():
                monkeypatch.setenv(k, v)
            v, said = es.make_vlm(kind)
            url, model = legacy_vlm_client(kind, dict(os.environ))
            old = vlm_mod.ChatVlm(url, model=model)
            assert type(v) is vlm_mod.ChatVlm and _attrs(v, ("url", "model", "timeout")) == \
                _attrs(old, ("url", "model", "timeout")), (env, kind)
            for k in env:
                monkeypatch.delenv(k, raising=False)
    assert es.make_vlm("none") == (None, "none (--vlm none)")


def test_smart_turn_comes_from_the_registry():
    from roplay.models.registry import registry
    from roplay.voice.turn import SmartTurn

    assert registry("turn").factory(spec("turn").kind) is SmartTurn


# --- step 3: per-session provenance ------------------------------------------------------------------------
CONSOLE_ARGV = ["loop", "--persona", "rookie", "--brain", "tools", "--tts", "qwen3fast", "--front", "board",
                "--scenario", "cleanup", "--arm", "real", "--eyes", "local", "--decider-url",
                "http://127.0.0.1:18090/v1/chat/completions", "--table-scene", "a.yaml", "--hold-file", "/x/h"]


def test_a_console_session_lists_its_models(monkeypatch, tmp_path):
    from roplay.models.provenance import argv_models, line

    monkeypatch.setenv("ROPLAY_DATA", str(tmp_path))
    monkeypatch.delenv("ROPLAY_TTS_SIZE", raising=False)
    monkeypatch.delenv("ROPLAY_EYES_SEG", raising=False)
    ms = argv_models(CONSOLE_ARGV)
    by = {m["slot"]: m for m in ms}
    assert list(by) == ["stt", "stt_final", "turn", "tts", "decider", "segmenter", "vlm", "grip_rank"]
    assert (by["stt"]["name"], by["stt"]["fallback"], by["stt_final"]["name"]) == ("nemotron", "parakeet", "whisper")
    assert (by["tts"]["name"], by["tts"]["fallback"], by["tts"]["size"]) == ("qwen3fast", "kokoro", "1.7b")
    assert by["decider"]["url"] == "http://127.0.0.1:18090/v1/chat/completions"
    assert by["segmenter"]["name"] == ("mlx" if sys.platform == "darwin" else "torch")
    assert by["grip_rank"]["name"] == "real_grips" and by["grip_rank"]["version"] is None  # no grips.jsonl here
    (tmp_path / "a3").mkdir()
    (tmp_path / "a3" / "grips.jsonl").write_text("{}\n")
    (tmp_path / "tts_size").write_text("0.6b\n")
    by2 = {m["slot"]: m for m in argv_models(CONSOLE_ARGV)}
    assert by2["grip_rank"]["version"] and by2["tts"]["size"] == "0.6b"
    s = line(argv_models(CONSOLE_ARGV))
    assert s.startswith("stt=nemotron") and "tts=qwen3fast(0.6b)" in s and "decider=gemma4-26b-a4b-nvfp4" in s
    talk = {m["slot"] for m in argv_models(["loop", "--brain", "llm"])}
    assert talk == {"stt", "stt_final", "turn", "tts", "llm_chat"}


def test_versions_are_cheap_and_follow_the_weights(tmp_path, monkeypatch):
    from roplay.models.provenance import hf_revision, path_digest

    hub = tmp_path / "hub" / "models--nvidia--parakeet-tdt-0.6b-v3" / "refs"
    hub.mkdir(parents=True)
    (hub / "main").write_text("0123456789abcdef0123\n")
    assert hf_revision("nvidia/parakeet-tdt-0.6b-v3", {"HF_HOME": str(tmp_path), "ROPLAY_DATA": "/nope"}) == "0123456789ab"
    assert hf_revision("nvidia/nothing", {"HF_HOME": str(tmp_path), "ROPLAY_DATA": "/nope"}) is None
    f = tmp_path / "w.bin"
    f.write_bytes(b"x")
    v1 = path_digest(str(f))
    os.utime(f, ns=(1, 2))
    assert v1 and path_digest(str(f)) != v1 and path_digest(str(tmp_path / "missing")) is None


def test_warm_signature_includes_the_resolved_models(tmp_path, monkeypatch):
    import yaml

    from roplay.runtime.g2.voice import warm

    monkeypatch.setenv("ROPLAY_DATA", str(tmp_path))
    sig = warm.signature(CONSOLE_ARGV, tmp_path)
    assert sig == warm.signature(CONSOLE_ARGV[:-4] + ["--table-scene", "b.yaml", "--hold-file", "/y"], tmp_path)
    assert any(m.startswith("stt_final=whisper") for m in warm.models_of(CONSOLE_ARGV))
    cfg = yaml.safe_load((REPO / "configs" / "models.yaml").read_text())
    cfg["slots"]["stt_final"]["active"] = "parakeet"  # the console doesn't pass --final-stt: the file decides
    p = tmp_path / "models.yaml"
    p.write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("ROPLAY_MODELS", str(p))
    assert warm.signature(CONSOLE_ARGV, tmp_path) != sig


def test_the_session_records_carry_the_models(tmp_path, monkeypatch):
    import json
    import types

    from roplay.runtime.g2 import pick_place
    from roplay.runtime.g2.voice.run import build_parser, session_models
    from roplay.voice import table_live

    args = build_parser().parse_args(["loop", "--brain", "tools", "--scenario", "cleanup", "--arm", "twin"])
    ms = session_models(args)
    assert [m["slot"] for m in ms][-2:] == ["decider", "grip_rank"]  # twin arm: no eyes
    monkeypatch.setattr(table_live, "DATA", tmp_path)
    ns = types.SimpleNamespace
    fake = ns(brain=ns(turns=[], persona=ns(persona_id="rookie")), meas=None, t0=0.0, real=False, scene_path="s.yaml",
              reflex=ns(held=[]), out={}, skills=None, _closed=False, _log_path=None, _receipts=lambda: [], models=ms)
    table_live.TableLive._write_record(fake, quiet=True)
    rec = json.loads(fake._log_path.read_text())
    assert rec["models"] == json.loads(json.dumps(ms))
    assert pick_place._models()[0]["slot"] == "grip_rank"
