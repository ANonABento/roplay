"""Console's SetupMixin: setup: settings, poses, stations, word edits, models, a session's arguments, and the setup commands. Split out of server.py; mixed into Console there."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import time
from typing import Any, Dict, List, Optional

from roplay.models import default as _model
from roplay.runtime.g2.console import setup_tools as st, skillview
from roplay.runtime.navigation.base_limits import SPEEDS as NAV_SPEEDS
from roplay.runtime.g2.console.common import (
    ARM_SCENARIOS, ARM_SETS, BRAIN_NAMES, CONTACT_INFO, EDGE_DIR, ENDPOINTS, G2, ID,
    NAV_MODES, READY_PLANS, ROOT, SETTINGS, SETTING_INFO, SPEEDS, log, personas,
)


class SetupMixin:
    """Setup: settings, poses, stations, word edits, models, a session's arguments, and the setup commands. Methods of Console (server.py), moved here unchanged."""

    def start_pose_joints(self) -> Optional[Dict[str, float]]:
        """The start pose's joints from poses.json (for the 3D view's RESET ghost)."""
        try:
            with open(os.path.join(self.data, "poses.json")) as f:
                p = json.load(f).get(self.start_pose) or {}
            return {k: float(v) for k, v in (p.get("joints") or {}).items()} or None
        except (OSError, ValueError, AttributeError):
            return None

    # ---- Setup: settings ($ROPLAY_DATA/console.json), poses (poses.json), word edits (words.json)
    def load_settings(self) -> Dict[str, Any]:
        out = dict(SETTINGS)
        try:
            with open(os.path.join(self.data, "console.json")) as f:
                d = json.load(f)
        except (OSError, ValueError):
            d = {}
        if isinstance(d, dict):
            if isinstance(d.get("start_pose"), str) and ID.match(d["start_pose"]):
                out["start_pose"] = d["start_pose"]
            if d.get("brain") in BRAIN_NAMES:
                out["brain"] = d["brain"]
            if isinstance(d.get("volume"), int) and 0 <= d["volume"] <= 100:
                out["volume"] = d["volume"]
            if d.get("endpoint") in ENDPOINTS:
                out["endpoint"] = d["endpoint"]
            if d.get("speed") in SPEEDS:
                out["speed"] = d["speed"]
            if d.get("ready_plans") in READY_PLANS:
                out["ready_plans"] = d["ready_plans"]
            if d.get("arms") in ARM_SETS:
                out["arms"] = d["arms"]
            if d.get("nav_speed") in NAV_SPEEDS:
                out["nav_speed"] = d["nav_speed"]
            if d.get("nav") in NAV_MODES:
                out["nav"] = d["nav"]
            for k in ("local_model", "edge_model"):
                if isinstance(d.get(k), str) and len(d[k]) < 200:
                    out[k] = d[k]
        return out

    def save_json(self, name: str, obj) -> None:
        path = os.path.join(self.data, name)
        tmp = f"{path}.{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(obj, f, indent=1)
        os.replace(tmp, path)

    def poses(self) -> Dict[str, Any]:
        try:
            with open(os.path.join(self.data, "poses.json")) as f:
                d = json.load(f)
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def stations(self) -> Dict[str, Any]:
        try:
            with open(os.path.join(self.data, "stations.json")) as f:
                d = json.load(f)
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    @staticmethod
    def boot_id() -> str:
        """Odometry starts from zero at each robot boot: a station saved before a restart is stale."""
        try:
            with open("/proc/sys/kernel/random/boot_id") as f:
                return f.read().strip()
        except OSError:
            return ""

    def word_edits(self) -> Dict[str, Any]:
        from roplay.voice.vocab import load_edits

        return load_edits(os.path.join(self.data, "words.json"))

    def setup_msg(self) -> Dict[str, Any]:
        return {"t": "setup", "settings": {**self.settings, "start_pose": self.start_pose},
                "brains": [{"id": b, "name": BRAIN_NAMES[b], "url": u} for b, u in self.brains.items()],
                "poses": {n: {"joints": p.get("joints") or {}, "saved": p.get("saved")} for n, p in self.poses().items()
                          if isinstance(p, dict)},
                "start_joints": self.start_pose_joints(), "words": self.word_edits(),
                "stations": self.stations(), "boot": self.boot_id(), "endpoints": ENDPOINTS,
                "info": SETTING_INFO, "contact": CONTACT_INFO,
                "models": self.models(), "llm_job": {k: v for k, v in self.llm_job.items() if k != "proc"} if self.llm_job else None}

    def models(self) -> Dict[str, Any]:
        try:
            return st.llm_models(self.data, EDGE_DIR)
        except OSError:
            return {"local": [], "edge": []}

    def model_for(self, brain: str) -> Optional[Dict[str, Any]]:
        """The model Setup picked for a brain (or the first one there is)."""
        ms = self.models().get(brain) or []
        want = self.settings.get(f"{brain}_model")
        return next((m for m in ms if m["id"] == want), None) or (ms[0] if ms and brain == "edge" else None) or \
            next((m for m in ms if "Qwen3-4B-Instruct" in m["id"]), ms[0] if ms else None)

    @staticmethod
    def persona_fields() -> Dict[str, Any]:
        from roplay.persona.fields import FIELDS, GROUPS

        return {"groups": list(GROUPS), "fields": FIELDS}

    def go_args(self, persona: Optional[str] = None, sc: Optional[Dict[str, Any]] = None,
                arm: Optional[str] = None, table_scene: Optional[str] = None) -> List[str]:
        """--voice-args with the Setup brain, volume and end of turn in place of any given there, the
        operator's persona edits (voices_live.yaml, the persona file) when there is a persona, and the
        scenario's run options (brain, greeting, fillers, end of turn; the arm, Setup's pick over the
        scenario's) when there is a scenario."""
        out, a = [], list(self.voice_args)
        opts = (sc or {}).get("options") or {}
        if persona:
            try:
                vpath, ppath = st.live_files(self.data, ROOT, persona, (sc or {}).get("persona_overrides"))
                out += ["--voices", vpath] + (["--persona-file", ppath] if ppath else [])
            except Exception as e:  # noqa: BLE001 -- the configs still work
                log.warning("persona edits not written: %r", e)
            if sc:  # the persona x scenario skill set, as shown on the Session page: the brain gets exactly it (M6b)
                try:
                    out += ["--skill-set", skillview.session_file(self, persona, sc["id"])]
                except Exception as e:  # noqa: BLE001 -- the session computes the same set from the configs itself
                    log.warning("skill set not written: %r", e)
        i = 0
        while i < len(a):
            if a[i] in ("--brain", "--llm-url", "--volume", "--llm-model", "--endpoint", "--voices", "--persona-prompt",
                        "--persona-file", "--decider-url", "--greet", "--filler-after", "--scenario", "--arm",
                        "--table-scene", "--role", "--eyes", "--speed", "--ready-plans", "--skill-set", "--arms") \
                    and i + 1 < len(a):
                i += 2
                continue
            out.append(a[i])
            i += 1
        b = self.settings["brain"]
        want = opts.get("brain") or "llm"
        if want == "echo" or (want == "llm" and b == "echo"):
            out += ["--brain", "echo"]
        elif want == "tools":  # the robot's Brain: its decider is Gemma on Edge-LLM, whatever chat brain is picked
            out += ["--brain", "tools", "--decider-url", self.brains["edge"] + "/v1/chat/completions"]
        else:
            out += ["--brain", "llm", "--llm-url", self.brains[b] + "/v1/chat/completions"]
        if sc:
            out += ["--scenario", sc["id"], "--greet", opts.get("greet") or "auto",
                    "--filler-after", str(opts.get("filler_after_s", 1.5))]
            if want == "tools" and sc["id"] in ARM_SCENARIOS:  # the arm: twin or real (Setup's pick), which table
                out += ["--arm", arm or opts.get("arm") or "twin"]
                if sc["id"] == "cleanup":
                    out += ["--table-scene", table_scene or opts.get("table_scene") or "data/robot/a4/demo_table.yaml"]
                    if (arm or opts.get("arm") or "twin") == "real":  # a fresh eyes look per pick, for the person's words
                        out += ["--eyes", "local", "--speed", self.settings.get("speed", "operator"),
                                "--ready-plans", self.settings.get("ready_plans", "off"),
                                "--arms", self.settings.get("arms", "right")]
                elif sc["id"] == "social":  # the real robot's mirror (gestures rehearsed against the counter), Setup's speed
                    out += ["--table-scene", table_scene or opts.get("table_scene") or "data/robot/a4/demo_table.yaml"]
                    if (arm or opts.get("arm") or "twin") == "real":
                        out += ["--speed", self.settings.get("speed", "operator")]
        return out + ["--volume", str(self.settings["volume"]),
                      "--endpoint", opts.get("endpoint") or self.settings.get("endpoint") or _model("turn")]

    def scenario_ids(self) -> List[str]:
        return [x["id"] for x in self.scenarios if not x.get("error")]

    def scenario_id(self, sid: Optional[str], role: Optional[str] = None) -> Optional[str]:
        """A scenario id from a new or an old name (scenario or role; "live" + a role was Setup's
        no-scenario pick), None when nothing matches."""
        from roplay.scenario import resolve

        try:
            sid = resolve(sid or None, role or None)
        except ValueError:
            return None
        return sid if sid in self.scenario_ids() else None

    def scenario_for(self, sid: str, role: str = "") -> Optional[Dict[str, Any]]:
        """A scenario from the list, by its id or an old scenario / role name."""
        sid = self.scenario_id(sid, role)
        return next((x for x in self.scenarios if x["id"] == sid), None) if sid else None

    async def setup_cmd(self, ws, m: Dict[str, Any]) -> None:
        """Setup: set {key, value} / pose_save {name} / pose_delete {name} / words {scenario, add, remove}.
        None of these moves anything; they apply at the next Go live / START / RESET."""
        cmd, loop = m.get("cmd"), asyncio.get_running_loop()
        if cmd == "set":
            k, v = m.get("key"), m.get("value")
            if k == "start_pose":
                if self.homing:
                    return await self.refuse(ws, cmd, f"RESET is {self.homing}")
                if not isinstance(v, str) or v not in self.poses():
                    return await self.refuse(ws, cmd, f"no saved pose {v!r}")
                self.start_pose = v
            elif k == "brain":
                if v not in BRAIN_NAMES:
                    return await self.refuse(ws, cmd, f"unknown brain {v!r}")
                self.health.select(v)
            elif k == "volume":
                if not isinstance(v, int) or isinstance(v, bool) or not 0 <= v <= 100:
                    return await self.refuse(ws, cmd, "volume is 0-100")
            elif k == "endpoint":
                if v not in ENDPOINTS:
                    return await self.refuse(ws, cmd, f"unknown end of turn {v!r}")
            elif k == "speed":
                if v not in SPEEDS:
                    return await self.refuse(ws, cmd, f"speed is one of {', '.join(SPEEDS)}")
            elif k == "arms":
                if v not in ARM_SETS:
                    return await self.refuse(ws, cmd, f"arms is one of {', '.join(ARM_SETS)}")
            elif k == "ready_plans":
                if v not in READY_PLANS:
                    return await self.refuse(ws, cmd, f"ready_plans is one of {', '.join(READY_PLANS)}")
            elif k == "nav":
                if v not in NAV_MODES:
                    return await self.refuse(ws, cmd, f"nav is one of {', '.join(NAV_MODES)}")
            elif k == "nav_speed":
                if v not in NAV_SPEEDS:
                    return await self.refuse(ws, cmd, f"nav_speed is one of {', '.join(NAV_SPEEDS)}")
            elif k in ("local_model", "edge_model"):
                if v not in {m["id"] for m in self.models().get(k[:-6], [])}:
                    return await self.refuse(ws, cmd, f"no model {v!r} on the robot")
            else:
                return await self.refuse(ws, cmd, f"unknown setting {k!r}")
            self.settings[k] = v
            try:
                self.save_json("console.json", {**self.settings, "start_pose": self.start_pose})
            except OSError as e:
                await self.send_all(self.note(f"setting not saved: {e!r}", "warn"))
            await self.send_all(self.note(f"Settings: {k} = {v} (applies: {', '.join(SETTING_INFO[k]['applies'])})"))
            await self.send_all(self.setup_msg())  # every page's Settings and "Running with" strip, at once
            if k == "start_pose":
                await self.send_all(self.session_msg())
        elif cmd == "pose_save":
            name = str(m.get("name", ""))
            if not ID.match(name):
                return await self.refuse(ws, cmd, "a pose name is a-z, 0-9 and _ (up to 40)")
            if self.homing:
                return await self.refuse(ws, cmd, f"RESET is {self.homing}")
            self.homing = "saving a pose"
            await self.send_all(self.session_msg())
            try:
                ok, why = await loop.run_in_executor(None, self.run_home, "save", name, 30.0)
            finally:
                self.homing = None
            await self.send_all(self.note(f"pose '{name}': {why}", "info" if ok else "error"))
            await self.send_all(self.session_msg())
        elif cmd == "pose_delete":
            name, all_ = str(m.get("name", "")), self.poses()
            if name == self.start_pose:
                return await self.refuse(ws, cmd, "it is the start pose: pick another first")
            if name not in all_:
                return await self.refuse(ws, cmd, f"no saved pose {name!r}")
            del all_[name]
            self.save_json("poses.json", all_)
            await self.send_all(self.note(f"pose '{name}' deleted"))
        elif cmd == "station_save":  # where the base is now, in odometry (the page has it from the feed)
            name = str(m.get("name", ""))
            if not ID.match(name):
                return await self.refuse(ws, cmd, "a station name is a-z, 0-9 and _ (up to 40)")
            try:
                x, y, yaw = (float(m[k]) for k in ("x", "y", "yaw"))
            except (KeyError, TypeError, ValueError):
                return await self.refuse(ws, cmd, "no odometry pose: turn Odometry on")
            if not all(abs(v) < 1e4 for v in (x, y, yaw)):
                return await self.refuse(ws, cmd, "odometry pose out of range")
            all_ = self.stations()
            all_[name] = {"x": round(x, 4), "y": round(y, 4), "yaw": round(yaw, 4),
                          "saved": time.strftime("%Y-%m-%d %H:%M:%S"), "boot": self.boot_id()}
            self.save_json("stations.json", all_)
            await self.send_all(self.note(f"station '{name}' saved at x {x:.2f} y {y:.2f} m (odometry)"))
        elif cmd == "station_delete":
            name, all_ = str(m.get("name", "")), self.stations()
            if name not in all_:
                return await self.refuse(ws, cmd, f"no station {name!r}")
            del all_[name]
            self.save_json("stations.json", all_)
            await self.send_all(self.note(f"station '{name}' deleted"))
        elif cmd in ("persona_edit", "persona_copy", "persona_remove"):
            try:
                if cmd == "persona_edit":
                    why = st.edit(self.data, ROOT, str(m.get("id", "")),
                                  {k: m[k] for k in ("name", "prompt", "voice", "set", "reset") if k in m})
                elif cmd == "persona_copy":
                    why = st.copy_persona(self.data, ROOT, str(m.get("from", "")), str(m.get("id", "")), m.get("name"))
                else:
                    why = st.remove(self.data, ROOT, str(m.get("id", "")))
            except (ValueError, OSError) as e:
                return await self.refuse(ws, cmd, str(e))
            self.personas = await loop.run_in_executor(None, personas, self.scenario_ids(), self.data)
            await self.send_all({"t": "personas", "personas": self.personas})
            await self.send_all(self.note(f"persona {m.get('id')}: {why} (from the next session)"))
        elif cmd == "llm":
            brain, action = m.get("brain"), m.get("action")
            if brain not in ("local", "edge") or action not in ("start", "stop"):
                return await self.refuse(ws, cmd, "llm: brain local|edge, action start|stop")
            if self.llm_job:
                return await self.refuse(ws, cmd, f"the {self.llm_job['brain']} server is already {self.llm_job['action']}ing")
            if (self.session or self.busy) and self.settings["brain"] == brain:
                return await self.refuse(ws, cmd, "the live session uses it: END SESSION first")
            model = self.model_for(brain) if action == "start" else None
            if action == "start" and not model:
                return await self.refuse(ws, cmd, f"no {brain} model on the robot")
            args, env = st.llm_job_cmd(brain, action, model, G2)
            logf = open(os.path.join(self.data, "llm_job.log"), "w")
            proc = subprocess.Popen(args, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    env={**os.environ, **env}, start_new_session=True)
            logf.close()
            self.llm_job = {"brain": brain, "action": action, "model": (model or {}).get("id"), "since": time.time(), "proc": proc}
            await self.send_all(self.note(f"LLM {brain}: {action}{' ' + model['id'] if model else ''}"
                                          + (" (a new Edge-LLM model builds its engines first: that can take long)" if brain == "edge" and action == "start" else "")))
        elif cmd == "llm_test":
            b = self.settings["brain"]
            if b == "echo":
                return await self.refuse(ws, cmd, "the echo brain has no LLM")
            text = str(m.get("text", "")).strip()[:500]
            if not text:
                return await self.refuse(ws, cmd, "say something")
            sid = self.scenario_id(str(m.get("scenario") or ""), str(m.get("role") or "")) or "fast_food"
            system = await loop.run_in_executor(None, self.system_prompt, str(m.get("persona", "")), sid)
            res = await loop.run_in_executor(None, st.llm_test, self.brains[b], system, text)
            await self.post(ws, json.dumps({"t": "llm_test", "brain": b, "text": text, **res}))
            return
        elif cmd == "say":
            text, persona = str(m.get("text", "")).strip()[:300], str(m.get("persona", "default"))
            if not text:
                return await self.refuse(ws, cmd, "nothing to say")
            if persona not in {p["id"] for p in self.personas}:
                return await self.refuse(ws, cmd, f"no persona {persona!r}")
            if not self.session and not self.busy and self.parked is not None:  # a warm voice process: the
                await asyncio.get_running_loop().run_in_executor(None, self.live_sh, "stop")  # speaker is the preview's
                self.parked = None
                self.last_health.setdefault("procs", {})["voice"] = False
            if self.session or self.busy or self.last_health.get("procs", {}).get("voice"):
                return await self.refuse(ws, cmd, "the voice loop has the speaker: END SESSION first" if not self.busy else f"busy: {self.busy}")
            tts = m.get("tts")
            if tts in ("1.7b", "0.6b"):  # the model Setup has picked: the preview uses it (as will Go live)
                try:
                    with open(os.path.join(self.data, "tts_size"), "w") as f:
                        f.write(tts + "\n")
                except OSError:
                    pass
            self.busy = "speaking a preview"
            await self.send_all(self.session_msg())
            try:
                vpath, _ = await loop.run_in_executor(None, st.live_files, self.data, ROOT, persona)
                args = self.say_cmd(ROOT, text, persona, vpath, int(m.get("volume", self.settings["volume"])))
                r = await loop.run_in_executor(None, lambda: subprocess.run(args, capture_output=True, text=True, timeout=180))
                ok, why = r.returncode == 0, (r.stdout + r.stderr).strip().splitlines()[-1:] or [""]
            except Exception as e:  # noqa: BLE001
                ok, why = False, [repr(e)]
            finally:
                self.busy = None
            await self.send_all(self.note(f"preview ({persona}): {'spoken' if ok else 'failed · ' + why[0][-200:]}", "info" if ok else "error"))
            await self.send_all({"t": "said", "persona": persona, "ok": ok})
            await self.send_all(self.session_msg())
        elif cmd == "words":
            from roplay.voice.vocab import edit_words

            sid = self.scenario_id(str(m.get("scenario") or ""), str(m.get("role") or ""))
            if sid is None:
                return await self.refuse(ws, cmd, f"unknown scenario {m.get('scenario') or m.get('role')!r}")
            add = [str(w) for w in m.get("add") or () if isinstance(w, str)]
            rm = [str(w) for w in m.get("remove") or () if isinstance(w, str)]
            if any(len(w.strip()) > 40 or not w.strip() for w in add):
                return await self.refuse(ws, cmd, "a word is 1-40 characters")
            edit_words(os.path.join(self.data, "words.json"), sid, add, rm)
            self.personas = await loop.run_in_executor(None, personas, self.scenario_ids(), self.data)
            await self.send_all({"t": "personas", "personas": self.personas})
            await self.send_all(self.note(f"words for {sid}: " + ", ".join([f"+{w}" for w in add] + [f"-{w}" for w in rm])
                                          + " (from the next session)"))
        await self.send_all(self.setup_msg())

    def system_prompt(self, persona: str, scenario: str) -> str:
        """What the voice loop's LLM gets as its system prompt for this persona and scenario (run.py)."""
        from roplay.scenario import load_job
        from roplay.voice.loop import compose_system

        try:
            r = load_job(scenario if scenario in self.scenario_ids() else "fast_food").system_prompt
        except Exception:  # noqa: BLE001
            r = ""
        p = next((x for x in self.personas if x["id"] == persona), None)
        from roplay.voice.loop import SPOKEN_STYLE
        from roplay.voice.persona_live import VERBOSITY_STYLE

        verb = (((p or {}).get("settings") or {}).get("character") or {}).get("verbosity", "normal")
        return compose_system(r, (p or {}).get("prompt", ""), style=VERBOSITY_STYLE.get(verb, "")) + SPOKEN_STYLE
