# Modular brain: hot-swappable models (landscape, 2026-12-05)

Goal: every model in the robot can be replaced when a better one comes out, by changing config
(not code), with a score that says whether the new one is better before it reaches the demo.
Research only; nothing here is built yet.

**In short.** We are about half way there. STT and TTS already have a registry with lazy
fallbacks (`roplay/voice/registry.py`). The brain and the VLM already talk to "any OpenAI-style
server". The decider has a strong bake-off (step + episode + held-out jobs + `table_bench`). What is
missing: one place that says which model fills which slot (today it is argparse defaults, env vars,
shell scripts and a systemd unit, spread over ~10 files); a health/version contract per slot;
per-slot eval gates that run automatically on a candidate; and the same pattern for eyes, grasp
ranking and (later) a VLA skill. The field agrees on the shape: an **orchestrator LLM that calls
skills as tools, with VLAs as one kind of skill** (Gemini Robotics 1.5, Hi Robot / pi0.5, GR00T's
System 2 / System 1). That is our current architecture, so a VLA can drop in behind `pick` later
without touching the brain.

---

## 1. Model inventory (what runs today, how it is chosen)

| Slot | Current model (robot) | How chosen / loaded | Swap cost today |
|---|---|---|---|
| Mic front end (beam, AEC, VAD) | MVDR beam, DTLN-aec 128 (barge-in only, opt-in), Silero VAD x3 on the front board | `run.py --beam/--dtln/--front`; Silero hard-wired in `front_board.py` | code edit for VAD; flags for the rest |
| Turn-taking (end of speech) | Pipecat **Smart Turn v3.2** (`roplay/voice/turn.py`) | `--endpoint smart|silence`; weights path from `$ROPLAY_DATA` / HF cache | code edit (one class, no interface) |
| STT streaming | `nvidia/nemotron-speech-streaming-en-0.6b` (fallback Parakeet TDT 0.6B v3) | **registry** `STT_BACKENDS` + `--stt/--stt-fallback` | low: add a class + one registry line |
| STT final re-check | `openai/whisper-large-v3-turbo` (`--final-stt`, `--recheck selective`) | registry | low |
| TTS | Qwen3-TTS 1.7B CustomVoice in a sidecar (`qwen3fast`), Kokoro-82M fallback | **registry** + `--tts/--tts-fallback`; console hard-codes `--tts qwen3fast` (`console/server.py` `VOICE_ARGS`); size via `$ROPLAY_TTS_SIZE` / file | low for code; console string edit |
| Chat-only LLM (`--brain llm`) | Qwen3-4B-Instruct-2507 Q4_K_M, llama.cpp on :18080 | `voice/llm.sh` (model path in script) + `--llm-url/--llm-model` | medium: two servers, two scripts (roadmap open question 2) |
| Tool brain (decider) | **Gemma 4 26B-A4B NVFP4 + MTP**, TensorRT Edge-LLM 0.12 on :18090 | systemd user unit -> `edgellm_llm.sh serve` (`DEMO_MODEL` in the script); client `OpenAIDecider(url, model="local")` | medium-high: engine build (hours first time, TRT 10.13 vs 10.16 split), plus **model-specific output parsing in `decider.py`** (Gemma `<|tool_call>` regexes, thought-channel scrubbing) |
| VLM (set-of-marks choose/describe) | Same Gemma on :18090 (`ChatVlm`), MLX Gemma on the Mac | `eyes_scene.py --vlm mlx|edge|<url>`, `$ROPLAY_VLM_MODEL`; `check()` probes images vs text | low on the client (protocol exists); shares the brain's server so it can't change alone |
| Segmenter | SAM 3 (`facebook/sam3`): `TorchSam3` on Thor, `MlxSam3` on Mac, `ProjectionSegmenter` fallback | `make_segmenter()` via `$ROPLAY_EYES_SEG`, `$ROPLAY_SAM3`; warm worker `eyes_server.py` (idle 600 s) | low-medium: Protocol exists (`encode/boxes/text`), warm worker is SAM-3-shaped |
| Depth | Head RGB-D sensor (no model) | `perception/eyes/scene.py` | n/a (a learned depth/stereo model would be a new slot) |
| Grasp candidates | Analytic shape-based planner (`motion/stance.py`, `grab.py`, `skill_grips.py`) | code | high (it is the planner) |
| Grasp ranking / priors | `GripPrior` (AgiBot World teleop), `GripScorer` (logistic, JSON weights), `RealGripPrior` (robot's own `grips.jsonl`) | all share a `weight(option, kind, **item)` hook; loaded in `sim/rehearse.py`, `sim/grasp_bench.py` | low: the hook is already an interface |
| Motion | IK + RRT-connect (`jointplan.py`) + twin rehearsal + motion gate (replay of rehearsed paths) | code | n/a (safety layer; never hot-swapped) |
| VLA skill (parked) | none; SmolVLA smoke run done, RLDX-1 first if resumed (`docs/research/learned_models.md` s.6) | — | not wired |

Warm reuse exists for two slots: the voice process parks after END SESSION and is reused if the
signature matches (`runtime/g2/voice/warm.py`), and the eyes worker keeps SAM 3 loaded
(`eyes_server.py`). Both key on "same argv + same files", i.e. on the model choice, which is the
right hook for a registry.

Evals that already exist: `orchestrator/bakeoff.py` (129 step situations + episodes, any OpenAI
server), `jobbench.py` (108 held-out jobs + messy speech), `table_bench.py` (A4: 10 cmds x 3
personas, end-state graded), `runtime/g2/voice/bench/stt_bench.py` (WER, menu-word accuracy,
latency on real G2 turns; already lists Qwen3-ASR) and `tts_bench.py`, `sim/grasp_bench.py`
(A3: random tables, reason per failure). Missing: a VLM/segmenter "pick the right object" bench on
saved looks, and one runner that ties candidate -> bench -> verdict.

Small debt found while reading: `decider.py`'s and `bakeoff.py`'s docstrings still say llama.cpp /
Ollama; the console default is `--brain llm` with the scenario switching to tools.

## 2. What others do (2025-2026)

**Serving boundary = a process with a network API.** Every stack that swaps models well puts the
model behind a process boundary and a small wire contract, and keeps the robot loop as a client:
- LeRobot async inference: a `policy_server` that starts empty; the client sends which policy to
  load in the handshake, then streams observations and receives action chunks over gRPC; the client
  merges overlapping chunks ([LeRobot docs](https://huggingface.co/docs/lerobot/async)). Swapping a
  policy = a different handshake, no robot code change.
- GR00T N1.6/N1.7: a ZeroMQ request-reply policy server with msgpack; the VLM (Cosmos-Reason2-2B)
  is "System 2", the action head "System 1"; N1.7 TensorRT NVFP4 at ~25 Hz on Thor per NVIDIA
  ([GR00T LLM info](https://developer.nvidia.com/isaac/gr00t/llm-info.md),
  [Isaac GR00T](https://developer.nvidia.com/isaac/gr00t)). RLDX-1 serves 16-step joint chunks
  over ZeroMQ / WebSocket (our `learned_models.md` s.6).
- TensorRT Edge-LLM now has an experimental Python API + **OpenAI-compatible server** over the C++
  runtime and lists LLM/VLM/Omni, an ASR (Nemotron-3.5-ASR), TTS (Qwen3-TTS) and VLAs (pi0.5,
  GR00T N1.7, Cosmos3-Edge) ([overview](https://nvidia.github.io/TensorRT-Edge-LLM/overview.html),
  [server](https://nvidia.github.io/TensorRT-Edge-LLM/user_guide/examples/server.html),
  [NVIDIA blog](https://developer.nvidia.com/blog/build-next-gen-physical-ai-with-edge%E2%80%91first-llms-for-autonomous-vehicles-and-robotics/)).
  It does not describe multi-model serving or hot swap: one model per server process.
- vLLM and llama.cpp both run Gemma 4 on Thor (Jetson AI Lab: Gemma 4 12B 58 vs 34 tok/s;
  31B 8.8 vs 7.1, 21 with MTP) ([Gemma 4 26B-A4B](https://www.jetson-ai-lab.com/models/gemma4-26b-a4b),
  [12B](https://www.jetson-ai-lab.com/models/gemma4-12b), [31B](https://www.jetson-ai-lab.com/models/gemma4-31b)).
  All three speak `/v1/chat/completions`, so the engine is a deploy-time choice if our client stays
  OpenAI-shaped. Our measured Edge-LLM numbers beat these for the brain (plan.md rounds 5-7).

**Pipelines with pluggable services.** Pipecat composes STT -> LLM -> TTS as frame processors;
providers are swapped by changing a service object, and turn-taking is a strategy (VAD + Smart Turn
v3, or the STT's own end-of-turn) ([Pipecat turn strategies](https://docs.pipecat.ai/server/utilities/turn-management/user-turn-strategies),
[releases](https://github.com/pipecat-ai/pipecat/releases)). Our voice loop is the same shape with
our own barge-in/AEC; worth copying the *strategy* split for turn-taking, not adopting the framework
(our loop has robot-specific holds and system pauses).

**Lifecycle and hot reload.** ROS 2 managed (lifecycle) nodes give each component explicit states
(unconfigured -> inactive -> active, with configure/activate/deactivate/cleanup transitions), which
is the standard way to load a new model "inactive", check it, then flip it active
([ROS 2 design: managed nodes](https://design.ros2.org/articles/node_lifecycle.html)). Dora-rs
hot-reloads Python operators in a running dataflow while keeping state
([dora](https://github.com/dora-rs/dora)). We don't need either framework; we need their state
machine: *load -> warm -> health-check -> serve -> drain*, with the old instance kept until the new
one passes.

**Brain architectures: chat LLM + skills, VLAs as tools.**
- Gemini Robotics 1.5: an orchestrator VLM (GR-ER 1.5, now ER 2) plans and calls tools; the VLA
  (GR 1.5) is one tool that takes a short natural-language step; ER can also call "a specialized
  grasping model" or user functions. Reported planning failures 25.5% -> 9% vs a generic Gemini
  orchestrator ([tech report](https://arxiv.org/abs/2510.03342v2),
  [DeepMind blog](https://deepmind.google/blog/gemini-robotics-15-brings-ai-agents-into-the-physical-world/),
  [ER 2](https://deepmind.google/technologies/gemini-robotics/gemini-robotics-er-model/)).
  On-Device VLA: closed weights, trusted testers, fine-tune with 50-100 demos
  ([On-Device](https://deepmind.google/blog/gemini-robotics-on-device-brings-ai-to-local-robotic-devices/)).
- Hi Robot (PI): a VLM reads prompts and interjections, says a reply and emits atomic commands for
  a pi0 low level; beat a flat VLA and GPT-4o-as-planner. pi0.5 does the same inside one model
  (subtask prediction + action expert) ([Hi Robot](https://arxiv.org/abs/2502.19417),
  [pi0.5](https://physicalintelligence.company/download/pi05.pdf)).
- GR00T N1.x and RLDX-1 are the "System 1" half: a language-conditioned skill, not a conversation.

Conclusion for us: keep the decider as the orchestrator (it owns dialogue, persona, honesty,
refusals, which no VLA does); make each tool's *implementation* a swappable skill backend. A VLA
replaces our `pick` only when, on the same `grasp_bench` items + the A3 robot list, it beats the
planner's success rate behind the same motion gate (each chunk checked in the twin before
servoing). Before that, the most plausible first VLA use is the items the planner can't do
(cloth, deformables, laundry), not the cube.

**Eval harnesses.** LiveKit agents ship pytest-style behavioural tests: run a turn, assert the tool
call, optional LLM judge for intent, plus simulated users
([LiveKit testing](https://docs.livekit.io/agents/start/testing/test-framework/)). Our bake-off is
stronger for our case (graded on end state, held-out jobs, never on wording), so the gap is
plumbing, not method: a common runner and stored verdicts per (slot, model, version).

## 3. Target architecture

```
configs/models.yaml           one file: slot -> {active, candidates[], fallback, gate}
roplay/models/                registry + slot interfaces + health + eval runner (new, small)
  slots: vad, turn, stt, stt_final, tts, llm_chat, decider, vlm, segmenter, grip_rank, skill.pick ...
```

1. **Slot interfaces (Protocols), one per slot.** Most already exist: `STT`/`TTS`
   (`voice/types.py`), `Decider`, `Vlm.ask`, `Segmenter`, the grip `weight()` hook, `Skills`.
   Add: `TurnDetector`, `Vad`, and later `PickSkill` (receipt in, receipt out, chunks through the
   gate). Each adapter declares `name`, `version` (weights hash / engine id), `device`, `mem_gb`,
   `capabilities` (e.g. VLM: `images|text`; decider: `native_tools|text_tools`).
2. **Model-specific quirks live in the adapter, not the caller.** Move the Gemma tool-call /
   thought-channel parsing out of `decider.py` into a per-model "dialect" (`gemma4`, `qwen`,
   `openai_native`), chosen by config. This is the single biggest swap cost today.
3. **Registry from config.** Generalise `voice/registry.py`'s `name -> "module:Class"` + lazy
   `_Fallback` to all slots, reading `configs/models.yaml` (with persona/scenario overrides, env
   only for paths). The console shows and sets the active entry per slot. Example:
   ```yaml
   decider:
     active: gemma4-26b-a4b-nvfp4
     candidates:
       gemma4-26b-a4b-nvfp4: {kind: openai, url: http://127.0.0.1:18090/v1, dialect: gemma4,
                              server: {engine: edgellm, unit: roplay-edgellm}}
       qwen3.8-27b-nvfp4:    {kind: openai, url: http://127.0.0.1:18091/v1, dialect: qwen}
     fallback: qwen3-4b-q4   # llama.cpp, the chat server
     gate: {bench: [bakeoff, jobbench, table_bench], min: {episode: 0.95, wrong_action_max: 0.08},
            p90_first_word_s: 1.5}
   ```
4. **Health contract.** Every server/worker answers `ping -> {model, version, ready, warm}` (Edge-LLM
   `/v1/models`, the eyes worker's `{"ping"}` already do). The session's Starting step checks each
   slot's health and logs `slot=model@version` into the session record, so every robot-day log says
   exactly which models produced it.
5. **Warm reuse keyed on the registry.** `warm.py`'s signature becomes the resolved slot map; the
   eyes worker the same. A changed model = a fresh worker; unchanged = reuse.
6. **Hot swap between sessions, not mid-turn.** Lifecycle per slot: load new inactive -> warm-up
   request -> health -> gate verdict present? -> flip `active` at the next session start -> keep
   old one until the first session passes -> unload. Mid-session swaps only via the existing
   fallback (failure-driven). GPU memory (Thor ~128 GB shared, camera AI 5.3 GB, 60 GB cap on the
   LLM scope) means two big LLMs can't both be resident: the registry knows `mem_gb` and refuses a
   load that won't fit.
7. **Shadow mode (cheap for text slots).** For the decider and STT, the candidate can run on the same
   inputs after the turn (off the critical path, on the 5090 or when the Thor is idle) and its
   decision/transcript is logged next to the live one. Disagreements become new bench situations.
   Never for motion: skills are compared in the twin and then on robot day.
8. **Per-slot eval gate.** One runner: `python -m roplay.models.gate <slot> <candidate>` runs the
   slot's benches, writes `results/gates/<slot>/<model>@<version>.json`, compares to the active
   model's stored verdict. Gates per slot:
   - decider: bakeoff step+episode, jobbench (clean + messy), table_bench; latency p50/p90 on Thor
     with the camera AI running;
   - STT: `stt_bench` WER + menu-word accuracy + end-of-speech latency on saved G2 turns;
   - TTS: `tts_bench` time-to-first-audio + a listening check (human, short);
   - turn/VAD: false cut-ins and end-of-turn delay on saved turns (new, small);
   - VLM + segmenter: **new** "right object" bench on saved looks (`data/robot/a1/live*` already
     hold colour + depth + the chosen item): phrase -> chosen oid, ambiguous/none correct;
   - grip ranking: `grasp_bench` + replay on `grips.jsonl`;
   - pick skill (VLA): `grasp_bench` items in the twin (lower bound for a VLA, `sim_realism.md`),
     then the A3 robot list.

## 4. Migration plan (small steps, each shippable)

1. `configs/models.yaml` describing *today's* choices exactly; `run.py`, `eyes_scene.py`,
   `edgellm_llm.sh` and the console read their defaults from it (flags/env still override).
   No behaviour change. Session record logs `slot=model@version`.
2. Generalise `voice/registry.py` to `roplay/models/registry.py`; register segmenter, VLM, turn
   detector, grip rankers through it.
3. Decider dialects: move Gemma/Qwen parsing out of `decider.py`; bakeoff must stay byte-identical.
   **Done 12-05** (`roplay/models/dialects.py`: `auto`, `gemma4`, `qwen`; see "Adding a new brain
   model" below). `auto` = the old parser; `gemma4` is selected from the yaml (byte-identical on
   every stored Gemma reply); `qwen` gives the same decisions and text but cuts the first streamed
   piece differently on 16 of 25k Qwen replies, so no Qwen entry selects it yet.
4. Health/ping for all slots in the Starting step; console panel lists active models.
5. Gate runner wrapping existing benches + stored verdicts; add the saved-looks VLM/segmenter bench.
6. Warm signatures from the resolved slot map.
7. Shadow logging for decider/STT (post-turn, off-Thor first).
8. (When VLA resumes) a `PickSkill` adapter for RLDX-1's server behind the motion gate, gated by
   grasp_bench; the brain's tools don't change.
9. (Optional, roadmap Q2) one LLM server for chat + brain + VLM, or split brain/VLM to separate
   servers so each can be swapped alone; decide by measured memory.

### Adding a new brain model (decider)

1. **Dialect.** Pick how the model writes replies: `gemma4` (Gemma's channel/turn markup and
   `<|tool_call>call:...`), `qwen` (`<think>`, `<tool_call>{json}`) or `auto` (every format, the
   safe default). A new format = a new switch + entry in `DIALECTS` (`roplay/models/dialects.py`)
   and its hand cases in `dialect_check.py`'s `_GEMMA`/`_QWEN` lists; `auto` turns it on too, and
   `tests/test_dialects.py` must stay green.
2. **Yaml entry.** A candidate under `slots.decider.candidates` in `configs/models.yaml`: `kind:
   openai`, `server`, `served_name`, `dialect`, `extra` (request fields the server needs, e.g.
   Edge-LLM: `{cache_prompt: null, chat_template_kwargs: {enable_thinking: false}}`), `engine`,
   `model_dir`/`speculative` for Edge-LLM. Start with `dialect: auto`.
3. **Gate: the bake-off on the Thor.** `ENGINE=edgellm BAKEOFF_ARGS="--stream --capture" scripts/thor_bakeoff.sh <model_dir>`
   (main + hard set; `--set jobs` / `rush` / `tools` too). Compare with the active model in
   `results/bakeoff/README.md` (`scripts/bakeoff_table.py`): hard %, calls %, episodes %, median /
   p90 s. Then `python -m roplay.models.dialect_check --dialect <d> --family <gemma|qwen>
   --captures out/bakeoff/<label>.replies.jsonl` must print `0 differ` before the entry's
   `dialect:` moves from `auto` to `<d>`. Only then flip `active`.

| Slot | Candidate | Licence | Jetson fit | Notes |
|---|---|---|---|---|
| Decider | Qwen3.8 27B NVFP4 (already benched) | Apache-2.0 | runs, 2.8x slower | better accuracy, fewer wrong actions (plan.md round 7); distillation into Gemma parked |
| Decider / VLM | Gemma 4 31B, 12B ([Jetson AI Lab](https://www.jetson-ai-lab.com/tutorials/gemma4-on-jetson/)) | Gemma terms | vLLM/llama.cpp/Edge-LLM | 12B as a faster brain or a separate VLM server |
| VLM | Cosmos-Reason2 2B/8B ([HF](https://huggingface.co/nvidia/Cosmos-Reason2-8B)) | NVIDIA Open Model (commercial OK) | Edge-LLM lists Cosmos | 2D/3D pointing + boxes; physical reasoning; GR00T's own backbone |
| STT | Nemotron 3.5 ASR (multilingual, Jun 2026) ([NVIDIA](https://build.nvidia.com/nvidia/nemotron-asr-streaming/modelcard)) | NVIDIA Open Model | in Edge-LLM; Riva on Jetson | drop-in for our Nemotron streaming |
| STT final | Qwen3-ASR 0.6B/1.7B ([GitHub](https://github.com/QwenLM/Qwen3-ASR)) | Apache-2.0 | no official Jetson; in Edge-LLM per NVIDIA blog | `stt_bench` already has entries; context/hotword prompting fits menu words |
| TTS | Qwen3-TTS via Edge-LLM C++ runtime | Apache-2.0 | yes (Edge-LLM) | same model, faster engine than our sidecar? measure |
| TTS | Kokoro-82M (keep as fallback), Chatterbox (MIT), NeuTTS Air (Apache) ([overview](https://www.cekura.ai/blogs/open-source-tts)) | as listed | Kokoro yes; others untested | published latency claims disagree; trust only `tts_bench` |
| Turn | Smart Turn v3.x (current) | BSD-2 | yes | keep; add STT-native end-of-turn as an alternative strategy |
| Segmenter | SAM 3.1 ([Meta](https://ai.meta.com/blog/segment-anything-model-3/)); SAM 3 TensorRT builds ([embedl](https://huggingface.co/embedl/sam3)) | SAM licence | TRT builds; embedl warns newer TRT gives wrong masks | the warm worker hides the ~7 s load already; TRT is a latency win |
| Grasp generation | GraspGen / GraspGenX + cuRobo v2 ([NVlabs](https://github.com/NVlabs/GraspGen)) | NVIDIA (check) | not shown on Thor | a candidate *generator* feeding our ranker + rehearsal, not a replacement of the gate |
| Pick skill (VLA) | RLDX-1 (internal, ~7-8B, 16-step chunks, Thor serve image exists internally), GR00T N1.7 (commercial OK, ~25 Hz NVFP4 on Thor), pi0.5 (in Edge-LLM; Gemma-terms weights) | RLWRLD v1 (no commercial) / NVIDIA OML / Gemma | all claim Thor | parked; first use = items the planner can't grasp |

## 6. Open questions

1. One LLM server or several? Brain + VLM sharing :18090 saves memory but couples swaps; the chat
   server on :18080 duplicates a model (roadmap Q2). Measure memory with camera AI + SAM 3 running.
2. Should Edge-LLM also host STT/TTS (one runtime, one engine cache) or do we keep NeMo/torch
   backends for flexibility? Edge-LLM version upgrades (0.12 -> current) need their own gate.
3. Temperature 0 for the decider (repeatable, needed for tree drafting) vs default sampling: makes
   gates repeatable; the user's call.
4. Who owns `configs/models.yaml` — voice session, eyes, A3? Proposed: orchestrator session, each
   slot's owner signs its gate.
5. Gate thresholds: "no worse than active on every bench" vs a weighted score; and what counts on
   the robot vs twin-only.
6. VLA: RLDX-1's licence forbids commercial deployment — fine for demos, not a product; GR00T N1.7
   is the commercial-OK alternative if that matters.
7. Shadow compute: run candidates on the Thor when idle (`thor-as-compute` rules, 3 CPU cores) or
   only on the 5090 from saved turns?
