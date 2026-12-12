"""Setup's backend pieces besides the motion gate: the persona roster (with the operator's edits and
copies), the files a Go live reads, the LLM models on the robot, the LLM test prompt and the voice
preview command. Everything the operator changes lives in $ROPLAY_DATA (a code deploy never
overwrites it); configs/ stays the starting point.

    persona_edits.json   {id: {set: {path: value}, base?}}   sparse persona settings (roplay.persona.fields
                         paths); base: this id is a copy of that persona. Old files' name / prompt /
                         voice keys still read.
    personas_live/<id>.yaml   the persona with its edits, as Go live runs it   (run.py --persona-file)
    voices_live.yaml     every persona's voice with the edits and copies         (run.py --voices)
"""

from __future__ import annotations

import copy
import glob
import json
import os
import re
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

ID = re.compile(r"^[a-z0-9_]{1,40}$")
EDITS = "persona_edits.json"
ORDER = ("default", "rookie", "burnout", "hothead", "mateo", "synthetic")  # the roster's first cards
NOT_CHAT = re.compile(r"speech|asr|parakeet|whisper|mmproj|tts|silero|nemotron", re.I)
NOT_MAIN = re.compile(r"eagle|assistant|draft|mtp", re.I)


# ---------------------------------------------------------------- edits
def load_edits(data: str) -> Dict[str, Dict[str, Any]]:
    try:
        with open(os.path.join(data, EDITS)) as f:
            d = json.load(f)
    except (OSError, ValueError):
        return {}
    if not isinstance(d, dict):
        return {}
    return {k: v for k, v in d.items() if isinstance(k, str) and ID.match(k) and isinstance(v, dict)}


def save_edits(data: str, d: Dict[str, Any]) -> None:
    path = os.path.join(data, EDITS)
    tmp = f"{path}.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(d, f, indent=1)
    os.replace(tmp, path)


def profile(root: str, pid: str) -> Dict[str, Any]:
    """configs/personas/<id>.yaml as a dict, in the current format ({} when there is none)."""
    import yaml

    from roplay.storage.schemas import _migrate_persona

    try:
        with open(os.path.join(root, "configs", "personas", f"{pid}.yaml")) as f:
            return _migrate_persona(yaml.safe_load(f) or {})
    except OSError:
        return {}


def voice_text_key(q: Dict[str, Any]) -> str:
    """Which text describes the voice: the VoiceDesign description when there is one, else the style."""
    return "design" if q.get("design") else "instruct"


def _sets(e: Dict[str, Any], base: Dict[str, Any]) -> Dict[str, Any]:
    """An edit's {path: value}, with an old file's name / prompt / voice keys turned into paths."""
    out = dict(e.get("set") or {})
    if "name" in e:
        out.setdefault("display_name", e["name"])
    if "prompt" in e:
        out.setdefault("character.prompt", e["prompt"])
    if "voice" in e:
        q = (base.get("voice") or {}).get("qwen3") or {}
        out.setdefault(f"voice.qwen3.{voice_text_key(q)}", e["voice"])
    return out


def settings(root: str, data: Optional[str], pid: str) -> Tuple[Dict[str, Any], Optional[str], List[str]]:
    """A persona with the operator's edits on top -> (validated settings dict, base id of a copy, edited paths)."""
    from roplay.persona.fields import set_path
    from roplay.storage.schemas import PersonaProfile

    edits = load_edits(data) if data else {}
    e = edits.get(pid, {})
    base = e.get("base") if not profile(root, pid) else None
    d = profile(root, base or pid)
    if not d:
        raise ValueError(f"no persona {pid!r}")
    d = PersonaProfile.model_validate(d).model_dump()
    sets = _sets(e, d)
    if base:
        d["persona_id"] = pid
        d["display_name"] = f"{d.get('display_name') or base.capitalize()} (copy)"
    for path, v in sets.items():
        set_path(d, path, v)
    return PersonaProfile.model_validate(d).model_dump(mode="json"), base, sorted(sets)


def locked(root: str, clone: Optional[str]) -> bool:
    return bool(clone) and bool(glob.glob(os.path.join(root, "configs", "voices", "refs*", f"{clone}.*")))


def persona_ids(root: str, data: Optional[str]) -> List[str]:
    """Every persona: configs/personas in roster order, then the operator's copies."""
    pdir = os.path.join(root, "configs", "personas")
    files = sorted(f[:-5] for f in os.listdir(pdir) if f.endswith(".yaml")) if os.path.isdir(pdir) else []
    ids = [i for i in ORDER if i in files] + [i for i in files if i not in ORDER]
    edits = load_edits(data) if data else {}
    return ids + sorted(i for i, e in edits.items() if e.get("base") in files and i not in files)


def roster(root: str, data: Optional[str]) -> List[Dict[str, Any]]:
    """Every persona Setup can pick, with the operator's edits on top: the card fields plus every
    setting (``settings``, for the editor; ``edited``: the paths changed from the config).
    Words are added by the caller (they need the roles)."""
    out = []
    for pid in persona_ids(root, data):
        try:
            d, base, edited = settings(root, data, pid)
        except Exception as ex:  # noqa: BLE001 -- a broken file shows as broken, the rest still list
            out.append({"id": pid, "name": pid, "error": f"{type(ex).__name__}: {ex}"[:300], "settings": None,
                        "edited": [], "base": None, "voice": {}, "prompt": "", "traits": None})
            continue
        if d.get("hidden") and not base:  # test / bench only (synthetic)
            continue
        q = d["voice"].get("qwen3") or {}
        key = voice_text_key(q)
        b, ch = d["behaviour"], d["character"]
        out.append({
            "id": pid, "base": base, "name": d["display_name"], "summary": d.get("summary", ""),
            "voice": {"speaker": q.get("speaker"), "text": q.get(key, ""), "key": key, "clone": q.get("clone"),
                      "locked": locked(root, q.get("clone"))},
            "prompt": ch.get("prompt", ""), "greet": (ch["lines"].get("greet") or [""])[0], "mood": ch.get("mood"),
            "traits": {"velocity": d["body"]["speed"], "argues_back": b["argues_back"],
                       "confirms_changes": b["confirms_changes"], "double_checks": b["double_checks"],
                       "takes_shortcuts": b["takes_shortcuts"], "escalation": b["escalation_threshold"],
                       "pause": d["body"]["pause_before_move_s"], "on_change": b["on_change"]},
            "settings": d, "edited": edited})
    return out


def edit(data: str, root: str, pid: str, fields: Dict[str, Any]) -> str:
    """Change persona settings. ``set``: {path: value} (roplay.persona.fields); ``reset``: paths back to
    the config's. Also name / prompt / voice (text) as before; '' name or None: back to the config's."""
    from roplay.persona.fields import BY_PATH, clean

    edits = load_edits(data)
    if pid not in persona_ids(root, data):
        raise ValueError(f"no persona {pid!r}")
    e = dict(edits.get(pid, {}))
    base_d = profile(root, e.get("base") or pid)
    sets = _sets(e, base_d)
    e = {k: v for k, v in e.items() if k == "base"}
    legacy = {"name": "display_name", "prompt": "character.prompt",
              "voice": f"voice.qwen3.{voice_text_key((base_d.get('voice') or {}).get('qwen3') or {})}"}
    want = dict(fields.get("set") or {})
    reset = list(fields.get("reset") or [])
    for k, path in legacy.items():
        if k in fields:
            if fields[k] is None or (k == "name" and isinstance(fields[k], str) and not fields[k].strip()):
                reset.append(path)
            else:
                want[path] = fields[k]
    for path in reset:
        sets.pop(path, None)
    for path, v in want.items():
        if path not in BY_PATH:
            raise ValueError(f"no setting {path!r}")
        sets[path] = clean(BY_PATH[path], v)
    if sets:
        e["set"] = sets
    trial = dict(edits)
    if e:
        trial[pid] = e
    else:
        trial.pop(pid, None)
    save_edits(data, trial)
    try:
        settings(root, data, pid)  # the whole persona must still be valid
    except Exception as ex:
        save_edits(data, edits)
        raise ValueError(str(ex)[:300]) from ex
    return "saved"


def copy_persona(data: str, root: str, src: str, new: str, name: Optional[str] = None) -> str:
    edits = load_edits(data)
    if not ID.match(new):
        raise ValueError("an id is a-z, 0-9 and _ (up to 40)")
    if new in persona_ids(root, data):
        raise ValueError(f"{new!r} exists")
    if src not in persona_ids(root, data):
        raise ValueError(f"no persona {src!r}")
    base = edits.get(src, {}).get("base") or src
    sets = _sets(edits.get(src, {}), profile(root, base))
    sets.pop("display_name", None)
    if name and name.strip():
        sets["display_name"] = name.strip()[:60]
    edits[new] = {"base": base, **({"set": sets} if sets else {})}
    save_edits(data, edits)
    return f"copied {src} as {new}"


def remove(data: str, root: str, pid: str) -> str:
    """A copy is deleted; an original loses its edits (back to configs/)."""
    edits = load_edits(data)
    if pid not in edits:
        raise ValueError(f"{pid!r} has no edits to remove")
    was_copy = bool(edits[pid].get("base")) and not profile(root, pid)
    del edits[pid]
    save_edits(data, edits)
    return "deleted" if was_copy else "back to the config"


def voice_table(root: str, data: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Every persona's voice (roplay.voice.voices.persona_voices' shape), with the operator's edits
    and copies when ``data`` is given, then configs/voices.yaml's overrides."""
    import yaml

    from roplay.voice.voices import DEFAULT_VOICES

    table = copy.deepcopy(DEFAULT_VOICES)
    if data:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:  # persona_voices reads persona files: write the edited ones
            for pid in persona_ids(root, data):
                try:
                    d, _, _ = settings(root, data, pid)
                except Exception:  # noqa: BLE001
                    continue
                with open(os.path.join(tmp, f"{pid}.yaml"), "w") as f:
                    yaml.safe_dump(d, f, sort_keys=False, allow_unicode=True)
            from roplay.voice.voices import persona_voices

            table.update(persona_voices(tmp))
    try:
        with open(os.path.join(root, "configs", "voices.yaml")) as f:
            over = yaml.safe_load(f) or {}
    except OSError:
        over = {}
    for k, v in over.items():
        merged = dict(table.get(k, {}))
        for key, val in (v or {}).items():
            merged[key] = {**merged.get(key, {}), **val} if isinstance(val, dict) else val
        table[k] = merged
    return table


def live_files(data: str, root: str, pid: str, overrides: Optional[Dict[str, Any]] = None) -> Tuple[str, Optional[str]]:
    """Write what a Go live reads: voices_live.yaml (every persona's voice with the edits and copies)
    and personas_live/<id>.yaml (this persona with its edits, then a scenario's ``overrides``).
    -> (voices path, persona file path)."""
    import yaml

    vpath = os.path.join(data, "voices_live.yaml")
    with open(vpath + ".tmp", "w") as f:
        yaml.safe_dump(voice_table(root, data), f, sort_keys=False, allow_unicode=True)
    os.replace(vpath + ".tmp", vpath)
    d, _, _ = settings(root, data, pid)
    if overrides:
        from roplay.persona import deep_merge
        from roplay.storage.schemas import PersonaProfile

        d = PersonaProfile.model_validate(deep_merge(d, overrides)).model_dump(mode="json")
    pd = os.path.join(data, "personas_live")
    os.makedirs(pd, exist_ok=True)
    ppath = os.path.join(pd, f"{pid}.yaml")
    with open(ppath + ".tmp", "w") as f:
        yaml.safe_dump(d, f, sort_keys=False, allow_unicode=True)
    os.replace(ppath + ".tmp", ppath)
    return vpath, ppath


# ---------------------------------------------------------------- LLMs
def llm_models(data: str, edge_dir: str) -> Dict[str, List[Dict[str, str]]]:
    """Chat models on the robot: GGUF files for llama.cpp, model folders for Edge-LLM (drafts left out)."""
    local = []
    for p in sorted(glob.glob(os.path.join(data, "hf", "hub", "models--*", "snapshots", "*", "*.gguf"))
                    + glob.glob(os.path.join(data, "bakeoff_models", "*.gguf"))):
        n = os.path.basename(p)[:-5]
        if not NOT_CHAT.search(p) and not re.search(r"-0000[2-9]-of-", n) and all(m["id"] != n for m in local):
            local.append({"id": n, "path": p})
    edge = []
    d = os.path.join(edge_dir, "models")
    for n in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if os.path.isdir(os.path.join(d, n)) and not NOT_MAIN.search(n):
            edge.append({"id": n, "path": os.path.join(d, n), "draft": draft_for(d, n)})
    return {"local": local, "edge": edge}


def draft_for(models: str, n: str) -> Optional[str]:
    """An EAGLE draft next to a model (Qwen3.8-27B-NVFP4 -> Qwen3.8-27B-EAGLE4), for speculative decoding."""
    stem = re.split(r"-NVFP4", n, flags=re.I)[0]
    for m in sorted(os.listdir(models)):
        if m != n and m.startswith(stem + "-") and re.search(r"eagle", m, re.I):
            return os.path.join(models, m)
    return None


def llm_job_cmd(brain: str, action: str, model: Optional[Dict[str, Any]], g2: str) -> Tuple[List[str], Dict[str, str]]:
    """The shell that starts / stops one LLM server (run detached; its health shows when it is up)."""
    env: Dict[str, str] = {}
    if brain == "local":
        sh = os.path.join(g2, "voice", "llm.sh")
        if action == "stop":
            return ["bash", sh, "stop"], env
        return ["bash", "-c", 'bash "$0" stop; sleep 1; exec bash "$0" start "$1"', sh, (model or {}).get("path", "")], env
    if brain == "edge":
        sh = os.path.join(g2, "edgellm_llm.sh")
        if action == "stop":
            return ["bash", sh, "stop"], env
        name = (model or {}).get("id", "")
        if re.search(r"qwen3\.[5-9]", name, re.I):  # TensorRT 10.13 can't build these (edgellm_llm.sh)
            env["TRT"] = "16"
        args = ["bash", sh, "start", name]
        if (model or {}).get("draft"):
            args.append(json.dumps({"method": "eagle3", "model": model["draft"]}))
        return args, env
    raise ValueError(f"no server to {action} for brain {brain!r}")


def model_of(cmd: bytes, brain: str) -> Optional[str]:
    """The model a running server was started with, from its command line."""
    a = cmd.decode(errors="replace").split()
    flag = "-m" if brain == "local" else "serve"
    if flag in a and a.index(flag) + 1 < len(a):
        n = os.path.basename(a[a.index(flag) + 1].rstrip("/"))
        return n[:-5] if n.endswith(".gguf") else n
    return None


def llm_test(url: str, system: str, text: str, timeout: float = 60.0) -> Dict[str, Any]:
    """One chat turn against an OpenAI-compatible server: what the persona says, and how long it took."""
    body = {"model": "local", "max_tokens": 200, "temperature": 0.7, "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}],
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "err": f"{type(e).__name__}: {e}"[:200], "ms": round((time.perf_counter() - t) * 1e3)}
    ms = round((time.perf_counter() - t) * 1e3)
    try:
        msg = d["choices"][0]["message"]
        reply = (msg.get("content") or "").strip()
        if not reply and msg.get("tool_calls"):
            reply = "(a tool call) " + json.dumps(msg["tool_calls"])[:300]
    except (KeyError, IndexError, TypeError):
        return {"ok": False, "err": "no reply in the answer", "ms": ms}
    u = d.get("usage") or {}
    return {"ok": True, "reply": reply, "ms": ms, "tokens": u.get("completion_tokens")}


def say_cmd(src: str, text: str, persona: str, voices: str, volume: int, prompt: Optional[str] = None) -> List[str]:
    """Speak one line through the robot's speaker in a persona's voice (run.py say; starts the TTS
    sidecar first if it is down -- Go live would anyway). Only while no voice loop runs."""
    return ["bash", "-c",
            'cd "$0" && source roplay/runtime/g2/voice/env.sh && '
            '(bash roplay/runtime/g2/voice/tts_sidecar.sh start >/dev/null 2>&1 || true) && '
            'exec python -u -m roplay.runtime.g2.voice.run say "$1" --persona "$2" --voices "$3" --volume "$4" '
            '--tts qwen3fast --tts-fallback kokoro --face none',
            src, text, persona, voices, str(int(volume))]
