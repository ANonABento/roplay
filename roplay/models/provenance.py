"""Which models produced a session: slot, name, model and a cheap version, for the session records
(a4/*_live_*.json, ping_pong/*_live_*.json, a1 pick_place logs), the warm-reuse signature and the
console's Starting list (the `models` step).

A version is what can be had without loading anything: an HF repo's cached snapshot (refs/main), or
a local file / folder's size + mtime digest; None when the weights aren't on this machine (or the
model is a server's: its URL says where it ran).

    from roplay.models.provenance import voice_models, line
    ms = voice_models(lambda k: getattr(args, k, None))   # run.py's args
    line(ms)   # 'stt=nemotron@4fd6a3e1b2c4 stt_final=whisper@... turn=smart tts=qwen3fast(1.7b)@... decider=...'
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

from roplay.models.config import ModelSpec, choose, expand, fallback_of, spec


def _hf_dirs(env: Mapping[str, str]) -> List[Path]:
    out = []
    if env.get("HF_HUB_CACHE"):
        out.append(Path(env["HF_HUB_CACHE"]))
    if env.get("HF_HOME"):
        out.append(Path(env["HF_HOME"]) / "hub")
    out += [Path(env.get("ROPLAY_DATA", "/data/roplay")) / "hf" / "hub", Path.home() / ".cache" / "huggingface" / "hub"]
    return out


def hf_revision(repo: str, env: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """The cached snapshot of an HF repo (12 hex of refs/main), None when it isn't cached here."""
    env = os.environ if env is None else env
    name = "models--" + repo.replace("/", "--")
    for d in _hf_dirs(env):
        try:
            return (d / name / "refs" / "main").read_text().strip()[:12] or None
        except OSError:
            continue
    return None


def path_digest(path: Optional[str]) -> Optional[str]:
    """12 hex over a file's (size, mtime), or a folder's top-level entries' -- no reading of weights."""
    if not path:
        return None
    p = Path(path)
    try:
        if p.is_file():
            st = p.stat()
            blob = f"{st.st_size}:{st.st_mtime_ns}"
        elif p.is_dir():
            blob = ";".join(f"{c.name}:{c.stat().st_size}:{c.stat().st_mtime_ns}" for c in sorted(p.iterdir()))
        else:
            return None
    except OSError:
        return None
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def _tts_size(env: Mapping[str, str]) -> str:
    """voice_lock.tts_size() without importing it (numpy): $ROPLAY_TTS_SIZE, else the data file, else 1.7b."""
    s = spec("tts", "qwen3fast").get("size") or {}
    size = env.get(s.get("env") or "ROPLAY_TTS_SIZE")
    if not size:
        try:
            size = Path(expand(s.get("file") or "$ROPLAY_DATA/tts_size", env)).read_text().strip()
        except OSError:
            size = ""
    return size if size in ("1.7b", "0.6b") else str(s.get("default") or "1.7b")


def version(s: ModelSpec, env: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """A cheap version of the candidate on this machine (see the module), else None."""
    env = os.environ if env is None else env
    params = dict(s.params)
    local = env.get(params["path_env"]) if params.get("path_env") else None  # e.g. $ROPLAY_SAM3
    if not local and params.get("robot_path") and os.path.isdir(params["robot_path"]):
        local = params["robot_path"]  # the eyes worker's default on the Thor (eyes_look.SAM3_THOR)
    if not local and params.get("path"):
        local = expand(str(params["path"]).replace("{size}", _tts_size(env)), env)
    if local and os.path.exists(local):
        return path_digest(local)
    if params.get("hf"):
        return hf_revision(params["hf"], env)
    return None


def entry(s: ModelSpec, env: Optional[Mapping[str, str]] = None, **extra) -> Dict[str, Any]:
    """One slot's provenance: {slot, name, model, version, source[, fallback, ...extra]}."""
    out = {"slot": s.slot, "name": s.name, "model": s.model, "version": version(s, env), "source": s.source}
    if s.fallback:
        out["fallback"] = s.fallback
    out.update({k: v for k, v in extra.items() if v is not None})
    return out


def voice_models(get: Callable[[str], Any], env: Optional[Mapping[str, str]] = None) -> List[Dict[str, Any]]:
    """The models a voice session (run.py) uses, from its options (`get(dest)`: args' attribute or None):
    the speech models, the brain's server, and the eyes / grip ranking when the table job runs."""
    env = os.environ if env is None else env
    out: List[Dict[str, Any]] = []
    nofb = bool(get("no_fallback"))
    stt = get("stt") or None
    out.append(entry(spec("stt", stt), env, fallback=None if nofb else (get("stt_fallback") or None)))
    if get("final_stt") and get("final_stt") != stt:
        out.append(entry(spec("stt_final", get("final_stt")), env))
    turn = spec("turn", get("endpoint") or None)
    out.append(entry(turn, env))
    if get("dtln"):
        out.append(entry(spec("aec", "dtln_aec_128"), env, path=get("dtln")))
    tts = spec("tts", get("tts") or None)
    fb = None if nofb else (get("tts_fallback") or fallback_of("tts", tts.name))
    e = entry(tts, env, fallback=fb)
    if tts.name == "qwen3fast":
        e["size"] = _tts_size(env)
    out.append(e)
    brain = get("brain")
    if brain == "llm":
        out.append(entry(spec("llm_chat"), env, url=get("llm_url"), served=get("llm_model")))
    elif brain == "tools":
        out.append(entry(spec("decider"), env, url=get("decider_url")))
        scenario = get("scenario")
        if scenario == "cleanup":
            eyes = get("eyes") or "auto"
            eyes = eyes if eyes != "auto" else ("local" if get("arm") == "real" else "off")
            if eyes == "local":  # the eyes worker on this machine: its segmenter + VLM (eyes_scene.py)
                out.append(entry(spec("segmenter", choose("segmenter", env=env)[0]), env))
                out.append(entry(spec("vlm", choose("vlm", env=env)[0]), env))
            out.append(grip_rank(env))
    return out


def grip_rank(env: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """The rehearsal's grip ranking (sim/rehearse.py: prior=None -> the robot's own grip outcomes)."""
    return entry(spec("grip_rank"), env)


def argv_models(argv, env: Optional[Mapping[str, str]] = None) -> List[Dict[str, Any]]:
    """voice_models for a run.py command line (warm.py's signature); [{"error": ...}] when it doesn't parse."""
    try:
        from roplay.runtime.g2.voice.run import build_parser

        a, _ = build_parser().parse_known_args(list(argv))
        try:
            from roplay.scenario import resolve

            a.scenario = resolve(a.scenario, a.role)
        except Exception:  # noqa: BLE001 -- the scenario only decides the eyes / grips entries
            pass
        return voice_models(lambda k: getattr(a, k, None), env)
    except (Exception, SystemExit) as e:  # noqa: BLE001
        return [{"error": f"{type(e).__name__}: {e}"}]


def short(e: Dict[str, Any]) -> str:
    """'slot=name@version' (+ '(size)' for the TTS clone size)."""
    if "error" in e:
        return f"error={e['error']}"
    s = f"{e['slot']}={e['name']}" + (f"({e['size']})" if e.get("size") else "")
    return s + (f"@{e['version']}" if e.get("version") else "")


def line(entries: List[Dict[str, Any]]) -> str:
    return " ".join(short(e) for e in entries)
