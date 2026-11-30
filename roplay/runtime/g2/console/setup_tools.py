"""Setup's backend pieces besides the motion gate: the persona roster (with the operator's edits and
copies), the files a Go live reads, the LLM models on the robot, the LLM test prompt and the voice
preview command. Everything the operator changes lives in $ROPLAY_DATA (a code deploy never
overwrites it); configs/ stays the starting point.

    persona_edits.json   {id: {name?, prompt?, voice?, base?}}   base: a copy of that persona
    voices_live.yaml     configs/voices.yaml + the edits + the copies    (run.py --voices)
    persona_prompts/<id>.txt   an edited or copied persona's prompt     (run.py --persona-prompt)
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
ORDER = ("default", "rookie", "burnout", "hothead", "synthetic")  # the roster's first cards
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


def voice_table(root: str) -> Dict[str, Dict[str, Any]]:
    """roplay.voice's built-in voices merged with configs/voices.yaml, as plain dicts (load_voices' merge)."""
    import yaml

    from roplay.voice.voices import DEFAULT_VOICES

    table = copy.deepcopy(DEFAULT_VOICES)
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
    pdir = os.path.join(root, "configs", "personas")  # a behaviour profile with no voice of its own: the default voice
    for f in sorted(os.listdir(pdir)) if os.path.isdir(pdir) else []:
        if f.endswith(".yaml") and f[:-5] not in table:
            table[f[:-5]] = copy.deepcopy(table.get("default", {}))
    return table


def profile(root: str, pid: str) -> Dict[str, Any]:
    """configs/personas/<id>.yaml as a dict ({} for a voice-only persona)."""
    import yaml

    try:
        with open(os.path.join(root, "configs", "personas", f"{pid}.yaml")) as f:
            return yaml.safe_load(f) or {}
    except OSError:
        return {}


def voice_text_key(q: Dict[str, Any]) -> str:
    """Which text describes the voice: the VoiceDesign description when there is one, else the style."""
    return "design" if q.get("design") else "instruct"


def locked(root: str, clone: Optional[str]) -> bool:
    return bool(clone) and bool(glob.glob(os.path.join(root, "configs", "voices", "refs*", f"{clone}.*")))


def roster(root: str, data: Optional[str]) -> List[Dict[str, Any]]:
    """Every persona Setup can pick: the built-in voices, configs/voices.yaml, then the operator's
    copies; with the operator's edits on top. Words are added by the caller (they need the roles)."""
    table, edits = voice_table(root), load_edits(data) if data else {}
    ids = [i for i in ORDER if i in table] + sorted(i for i in table if i not in ORDER)
    ids += sorted(i for i, e in edits.items() if e.get("base") and i not in table and e["base"] in table)
    out = []
    for pid in ids:
        e = edits.get(pid, {})
        base = e.get("base") if pid not in table else None
        src = base or pid
        prof = profile(root, src)
        q = dict((table.get(src) or {}).get("qwen3") or {})
        key = voice_text_key(q)
        orch, ex, ch = prof.get("orchestrator") or {}, prof.get("execution") or {}, prof.get("character") or {}
        p = {"id": pid, "base": base,
             "name": e.get("name") or (prof.get("display_name") if not base else None) or
             (f"{(prof.get('display_name') or src.capitalize())} (copy)" if base else src.capitalize()),
             "voice": {"speaker": q.get("speaker"), "text": e.get("voice", q.get(key, "")), "key": key,
                       "clone": q.get("clone"), "locked": locked(root, q.get("clone"))},
             "prompt": e.get("prompt", orch.get("system_prompt_addon", "") or ""),
             "greet": ((ch.get("lines") or {}).get("greet") or [""])[0],
             "mood": ch.get("default_mood"),
             "traits": {"velocity": ex.get("velocity_scale"), "argues_back": orch.get("argues_back"),
                        "confirms_changes": orch.get("confirms_changes"), "double_checks": orch.get("double_checks"),
                        "takes_shortcuts": orch.get("takes_shortcuts"), "escalation": orch.get("escalation_threshold"),
                        "pause": ex.get("pre_motion_pause_sec")} if prof else None,
             "edited": sorted(k for k in ("name", "prompt", "voice") if k in e)}
        if pid == "default":
            p["name"] = e.get("name") or "Default"
        out.append(p)
    return out


def edit(data: str, root: str, pid: str, fields: Dict[str, Any]) -> str:
    """Save name / prompt / voice text for a persona. '' name or None: back to the config's."""
    table, edits = voice_table(root), load_edits(data)
    if pid not in table and pid not in edits:
        raise ValueError(f"no persona {pid!r}")
    e = dict(edits.get(pid, {}))
    for k in ("name", "prompt", "voice"):
        if k not in fields:
            continue
        v = fields[k]
        if v is None:
            e.pop(k, None)
            continue
        if not isinstance(v, str) or len(v) > (60 if k == "name" else 4000):
            raise ValueError(f"{k}: text, up to {60 if k == 'name' else 4000} characters")
        e[k] = v.strip()
        if k == "name" and not e[k]:
            e.pop(k)
    if e:
        edits[pid] = e
    else:
        edits.pop(pid, None)
    save_edits(data, edits)
    return "saved"


def copy_persona(data: str, root: str, src: str, new: str, name: Optional[str] = None) -> str:
    table, edits = voice_table(root), load_edits(data)
    if not ID.match(new):
        raise ValueError("an id is a-z, 0-9 and _ (up to 40)")
    if new in table or new in edits:
        raise ValueError(f"{new!r} exists")
    base = edits.get(src, {}).get("base") or src
    if base not in table:
        raise ValueError(f"no persona {src!r}")
    e = {k: v for k, v in edits.get(src, {}).items() if k in ("prompt", "voice")}
    if "prompt" not in e:  # the copy starts with what the original says now
        e["prompt"] = ((profile(root, base).get("orchestrator") or {}).get("system_prompt_addon") or "").strip()
    edits[new] = {**e, "base": base, **({"name": name.strip()[:60]} if name and name.strip() else {})}
    save_edits(data, edits)
    return f"copied {src} as {new}"


def remove(data: str, root: str, pid: str) -> str:
    """A copy is deleted; an original loses its edits (back to configs/)."""
    edits = load_edits(data)
    if pid not in edits:
        raise ValueError(f"{pid!r} has no edits to remove")
    was_copy = bool(edits[pid].get("base")) and pid not in voice_table(root)
    del edits[pid]
    save_edits(data, edits)
    return "deleted" if was_copy else "back to the config"


def live_files(data: str, root: str, pid: str) -> Tuple[str, Optional[str]]:
    """Write what a Go live reads: voices_live.yaml (every edit and copy) and, when this persona's
    prompt differs from its config, persona_prompts/<id>.txt. -> (voices path, prompt path or None)."""
    import yaml

    table, edits = voice_table(root), load_edits(data)
    out = copy.deepcopy(table)
    for i, e in edits.items():
        base = e.get("base") if i not in table else None
        if base and base in table:
            out[i] = copy.deepcopy(table[base])
        if i in out and "voice" in e:
            q = out[i].setdefault("qwen3", {})
            q[voice_text_key(q)] = e["voice"]
    vpath = os.path.join(data, "voices_live.yaml")
    with open(vpath + ".tmp", "w") as f:
        yaml.safe_dump(out, f, sort_keys=False, allow_unicode=True)
    os.replace(vpath + ".tmp", vpath)
    e = edits.get(pid, {})
    if "prompt" not in e:
        return vpath, None
    d = os.path.join(data, "persona_prompts")
    os.makedirs(d, exist_ok=True)
    ppath = os.path.join(d, f"{pid}.txt")
    with open(ppath, "w") as f:
        f.write(e["prompt"] + "\n")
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
