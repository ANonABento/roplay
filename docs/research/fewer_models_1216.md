# Fewer models: what could merge, in what order, and what stays ours (research, 2026-12-16)

Question: the robot runs about ten models in a chain (VAD, turn, streaming STT, STT re-check, decider LLM,
chat LLM, VLM, SAM 3, depth, grasp planner + twin, TTS). The field is moving towards fewer, bigger models.
Which of ours could a learned model replace or merge in the next 3-12 months, in what order, with what data
and on what compute? What keeps its value if models consolidate?

Research only. No code changed. Web search on 2026-12-16; primary sources where they could be read.
Numbers are the authors' own unless marked "measured by us". "Not verified" means I could not read a primary
source for it. Prior notes this builds on (not repeated): `docs/research/landscape/modular_brain.md` (slot
registry, gates, target architecture), `docs/research/learned_models.md` s.6 (RLDX-1), `docs/research/world_models.md`
(world models for the twin), `docs/voice_models.md` (our speech numbers).

## Executive summary

1. **"pi-1" is real: π1 from Physical Intelligence, announced today (2026-12-16).** An "action-native" model:
   robot actions are in pre-training from the start, beside text, images and video. Three transformers (VLM
   ~8B, an action + video generation expert, a value expert). It writes a plan, progress, next subgoal and a
   short action text before the joint commands. Reported task horizon 6 min 53 s vs 39 s for π0.7 (April 2026).
   **No weights; partner API only.** The PDF and blog were rate-limited for me; details come from press.
2. **The best systems are still hierarchies, but the levels are moving inside one set of weights.** π0.5/π0.7/π1
   reason and act in one model with a separate action expert. Gemini Robotics 2/2.5 keeps two models (ER 2
   orchestrator + VLA). Figure Helix 02 has three (S2 reasoning, S1 200 Hz, S0 1 kHz). GR00T N1.7 is S2 + S1
   in one 3B checkpoint. Nobody ships speech inside the action model.
3. **Evidence on merging is task-dependent.** Hierarchies win on long-horizon and reasoning tasks (one study:
   67 % vs 25 % long-horizon, flat VLA vs best hierarchy). One learned policy wins on dexterity, contact and
   latency (no look -> plan -> rehearse chain). Fine-tuning a VLA on narrow robot data erodes its language
   skills, which is why π0.5-style "knowledge insulation" and action-native pre-training exist.
4. **Speech: keep the cascade for now.** Open full-duplex models exist (Moshi ~200 ms; NVIDIA VoiceChat 11B,
   ~450 ms turn-taking, tool calls, research-only licence; Qwen3-Omni 234 ms "theoretical" first packet on a
   server GPU). None is shown on a Jetson Thor. Tool-calling papers put a text LLM behind the speech model anyway.
   Our cascade already answers in ~142 ms STT + LLM + ~250 ms TTS (measured by us).
5. **The first merge worth trying is not speech or brain: it is the pick.** A learned pick skill (RLDX-1.1,
   GR00T N1.7 or π0.5) replaces look + segment + grasp search + rehearsal for one skill. On Thor, 3B VLAs run at
   ~40-50 ms per chunk (NVIDIA tutorials). Our planner path is ~30-40 s from words to first motion (roadmap,
   12-10). That is the biggest latency win on the table, and latency is our top priority.
6. **Second: an audio-in brain in shadow mode.** Nemotron 3 Nano Omni (30B-A3B, audio + image in, text out) or
   Gemma 4 12B (audio in) could fold STT re-check + decider + VLM into one call. Gemma 4 26B-A4B (ours) takes no
   audio. Keep streaming STT for barge-in and the TTS as is.
7. **World models are offline tools for us, not on-robot models.** DreamZero needs 2 GB200s for 7 Hz; Cosmos 3
   Edge does 1.5 s per chunk on Thor; V-JEPA 2-AC plans in ~16 s per action on a 4090. Use them to rank
   policies, generate data and catch failures before robot day. GR00T 2 (a world action model) is announced but
   weights are not out (as of today, per the repo trackers I found).
8. **What lasts if models consolidate: the harness.** The safety layer (per-tick guard, speed caps, vendor
   safety, dead-man), the scorecard and per-slot gates, the twin as a test bed, the data engine (synchronized
   logs -> LeRobot -> fine-tune -> gate), and the dialogue/persona/honesty contract. None of the frontier labs
   gives these away; every one of them builds its own.
9. **Do now (no model change): one synchronized session recorder.** Today audio, decisions, cameras, joints and
   outcomes live in separate logs (voice text logs, pick logs, teleop episodes, head recorder). One recorder
   with a shared clock, written as LeRobot v3 + a sidecar for speech and tool calls, is what every later merge
   needs as training and eval data.
10. **Licences decide the product path.** RLDX-1: no commercial deployment (our notes). GR00T N1.7: commercial
    OK. π0.5 open weights (openpi). π1, Gemini Robotics 2.5, On-Device 2, GO-2: closed or partner-only.

## 1. What is new (about the last 12 months)

### Physical Intelligence (π)

| model | date | what it is | open? |
|---|---|---|---|
| π0.5 (+ KI) | weights Sep 2025 | VLA with subtask prediction + action expert in one model; "knowledge insulation" protects the VLM | yes, openpi (base, DROID, LIBERO checkpoints) |
| π*0.6 / Recap | Nov 2025 (RSS 2026) | RL from experience: a value function + advantage-conditioned policy; demos + autonomous runs + expert corrections; ">2x throughput" on hard tasks | no weights found |
| π0.7 | Apr 2026 | ~5B (4B Gemma 3 VLM + 860M action expert); steered by language + strategy metadata (speed, quality 1-5, mistake labels) + subgoal images from a BAGEL-based world model; trained on failures too; 50-step chunks, 5 denoising steps, trained for up to 240 ms latency at 50 Hz | no weights found |
| Pi API beta | Oct 2026 | hosted fine-tuning + inference of π0 / π0.5 (waitlist) | API |
| **π1** | **2026-12-16** | "action-native" pre-training; mixture of transformers: VLM (~8B, per press) + generation expert (actions and video frames, flow matching) + value expert; reasons at task and motion level, writes plan / progress / next subgoal / action text; zero-shot to new embodiments (FANUC arm 20 % -> 96 % task progress vs π0.7, per press) | **no weights, partner API** |

Sources: [openpi](https://github.com/Physical-Intelligence/openpi), [π*0.6 paper](https://arxiv.org/abs/2511.14759),
[π0.7 paper](https://arxiv.org/html/2604.15483v1), [Pi API coverage](https://theaiinsider.tech/2026/10/14/physical-intelligence-opens-pi-api-beta-for-robot-model-training-and-deployment/),
π1: [tech report PDF](https://www.pi.website/download/pi1.pdf) and [blog](https://www.pi.website/blog/pi1) (both
returned HTTP 429 to me: **not read**), [Reuters syndication](https://whtc.com/2026/12/16/physical-intelligence-launches-new-model-after-raising-1-5-billion-in-new-round-source-says/),
[LetsDataScience](https://letsdatascience.com/news/physical-intelligence-releases-1-robot-model-with-action-nat-ba338bf3),
[HOL summary](https://hol.org/blog/physical-intelligence-pi1), [PI on X](https://x.com/physical_int/status/2133217799464165405).
π1's inference speed, hardware and parameter counts beyond the ~8B VLM are **not stated** in anything I could read.

### Google DeepMind Gemini Robotics

- **Gemini Robotics 2 family (2026-07-30):** GR 2 (VLA, whole body, humanoids and bi-arm), **ER 2** (reasoning
  VLM: planning, talking to people, multi-robot; public in AI Studio), **On-Device 2** (smaller VLA on the robot,
  adapts to a new bi-arm body with "under 200 examples" in hours; early-access partners only). ER 2 is the
  orchestrator that calls the VLA and self-corrects. No latency figures.
  ([DeepMind blog](https://deepmind.google/blog/gemini-robotics-2-brings-whole-body-intelligence-to-robots/))
- **Gemini Robotics 2.5 (2026-11-10):** VLA for hands and arms, ER tracks the workflow; "Gemini 4 Argon"
  builds a digital twin from a camera scene and generates simulated practice; 30-100 % higher success, 20-30 %
  faster vs prior baselines; partners only. Safety: inference-time hazard reasoning, open ASIMOV-Jailbreak
  benchmark. ([DeepMind blog](https://deepmind.google/blog/gemini-robotics-2-5-accelerates-real-world-physical-intelligence/))
- Background (2025): GR 1.5 + ER 1.5 cut planning failures 25.5 % -> 9 % vs a generic Gemini orchestrator
  ([tech report](https://arxiv.org/abs/2510.03342v2)); the first On-Device model fine-tuned with 50-100 demos
  ([blog](https://deepmind.google/blog/gemini-robotics-on-device-brings-ai-to-local-robotic-devices/)).

### NVIDIA GR00T

- **GR00T N1.7 (early access 2026-04-17):** 3B "reasoning VLA": Cosmos-Reason2-2B (Qwen3-VL based) as System 2 +
  a 32-layer diffusion transformer as System 1, in one checkpoint; LeRobot format; weights under the NVIDIA Open
  Model License (commercial OK per NVIDIA). ([HF blog](https://huggingface.co/blog/nvidia/gr00t-n1-7),
  [GitHub](https://github.com/NVIDIA/Isaac-GR00T))
- **On Jetson AGX Thor** (NVIDIA tutorial, 1 camera, 4 denoising steps): 126 ms PyTorch -> 44 ms FP8 -> **40 ms
  mixed NVFP4 (25 Hz)**; backbone 13.6 ms + action head 17.2 ms.
  ([Jetson AI Lab](https://www.jetson-ai-lab.com/tutorials/groot_n17_on_thor/)) Other NVIDIA pages say ~28 Hz or
  10.7 Hz: setups differ.
- **GR00T N2 / GR00T 2:** previewed at GTC (March 2026) as based on DreamZero; "GR00T 2", a world action model built
  on Cosmos, announced at CoRL (2026-11-09). NVIDIA says it doubles success on new tasks vs leading VLAs and is
  "slated to be available by the end of the year". As of 2026-12-01 a tracker found no checkpoint; a GitHub issue
  says the project page lists "Code Available in December". **Not released as far as I can verify.**
  ([NVIDIA glossary](https://www.nvidia.com/en-us/glossary/world-action-model/),
  [GitHub issue #844](https://github.com/NVIDIA/Isaac-GR00T/issues/844),
  [tracker](https://physicalailab.io/en/nvidia-groot-n2-vs-n17/))
- **DreamZero (Feb 2026, ICLR 2026):** 14B world action model on a Wan video backbone; predicts video and actions
  together; ">2x" generalization vs VLAs; 30 min of play data for a new embodiment; **7 Hz on 2 GB200s**, ~150 ms
  per 48-action chunk. ([arXiv](https://arxiv.org/abs/2602.15922), [HTML](https://arxiv.org/html/2602.15922))
- **Cosmos 3 Edge (blog 2026-08-19):** 4B "omni" base that fits Thor; post-trained into a policy it makes a
  32-action chunk in **~1.53 s on Thor** (each chunk covers ~2.1 s). The reference post-training used 64 nodes x 4
  GB200 for ~68 h. ([NVIDIA blog](https://developer.nvidia.com/blog/post-train-nvidia-cosmos-3-edge-for-on-device-robot-control/))

### Figure Helix

- Helix (Feb 2025): S2 = 7B open VLM at 7-9 Hz, S1 = 80M transformer at 200 Hz, one GPU each, one set of weights
  for all behaviours, ~500 h teleop. ([Figure](https://www.figure.ai/news/helix))
- **Helix 02 (2026-01-27):** adds **S0**, a 10M network at 1 kHz for balance, contact and whole-body coordination,
  trained on 1,000+ h of retargeted human motion + RL in 200k simulated envs; Figure says it replaced 109,504
  lines of C++. S1 now takes head + palm cameras, fingertip touch and full proprioception. Speech is not described
  as part of Helix (earlier Figure robots used OpenAI models for speech, per 2024 press).
  ([Figure](https://www.figure.ai/news/helix-02), [TechCrunch 2024](https://techcrunch.com/2024/08/06/figures-new-humanoid-robot-leverages-openai-for-natural-speech-conversations/))

### Other open VLAs worth knowing

| model | size | licence | note |
|---|---|---|---|
| π0.5 (openpi) | ~3.3B | openpi repo Apache-2.0; weights Gemma terms (our notes) | ~49 ms on Thor FP8+NVFP4 ([Jetson AI Lab](https://www.jetson-ai-lab.com/tutorials/openpi_on_thor)); in TensorRT Edge-LLM ([docs](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/examples/vla/pi05.html)) |
| GR00T N1.7 | 3B | NVIDIA Open Model (commercial OK) | ~40 ms on Thor (above) |
| RLDX-1 / 1.1 (ours) | 6.9-8.1B | RLWRLD v1: no commercial deployment | has an `agibot_gripper` embodiment like ours; 43.7 ms/step on a 5090; arm64 Thor serving image exists internally; our manifest guesses ~86 ms on Thor 4-bit (unmeasured) (`learned_models.md` s.6, `configs/skill_manifests/pick_rldx.yaml`) |
| Xiaomi-Robotics-0 | 4.7B | Apache-2.0 | "real-time execution"; checkpoints + post-training pipeline released ([arXiv](https://arxiv.org/abs/2602.12684)) |
| Spirit v1.5 / v1.8 | ? | open weights (press) | v1.6 topped RoboArena in June then was removed after a method change ([SCMP](https://www.scmp.com/tech/tech-war/article/3362923/has-chinese-physical-ai-start-manipulated-global-ranking-beat-nvidia), [v1.8](https://roboticsandautomationnews.com/2026/12/07/spirit-ai-releases-open-source-model-to-improve-robot-learning-efficiency/108208/)) |
| SmolVLA | 450M | Apache-2.0 | cheap; our smoke run was worse than standing still (`learned_models.md`) ([paper](https://arxiv.org/abs/2506.01844)) |
| AgiBot GO-2 | ? | closed (registries) | our robot's vendor; GO-1 was open; AgiBot World 2026 data is open ([DEPLOY registry](https://registry.deploy.report/brains/agibot-go-2)) |

Leaderboards: RoboArena (real-robot pairwise, DROID platform) ([paper](https://arxiv.org/abs/2506.18123));
NVIDIA RoboLab (submissions paused) ([leaderboard](https://research.nvidia.com/labs/srl/projects/robolab/leaderboard.html)).
I could not read a current RoboArena standing, so no "best open VLA" claim here.

### World models and world action models

- **JEPA line:** V-JEPA 2 / 2-AC (Jun 2025): latent prediction, 300M action-conditioned predictor from <62 h of
  DROID video, zero-shot image-goal pick-and-place; planning **~16 s per action on one 4090** vs ~4 min for Cosmos
  (secondary sources; [paper](https://arxiv.org/abs/2506.09985)). **V-JEPA 2.1 (Mar 2026):** dense features,
  +20 points real-robot grasp success over V-JEPA 2-AC ([arXiv](https://arxiv.org/abs/2603.14482)). Follow-ups build
  on it (RoboJEPA scales a predictor to 8B, [arXiv](https://arxiv.org/html/2610.10515)). **No "V-JEPA 3" found.**
- **World action models (one model predicts video + actions):** DreamZero, GR00T 2, Cosmos 3 Edge policy, AgiBot
  GE-Act ([NVIDIA overview](https://developer.nvidia.com/blog/pretrained-to-imagine-fine-tuned-to-act-the-rise-of-world-action-models/),
  [Awesome-WAM](https://github.com/OpenMOSS/Awesome-WAM)). π0.7 uses a small world model only for subgoal images.
- **World models as evaluators:** 1X World Model ranks checkpoints ([report](https://www.1x.tech/1x-world-model.pdf));
  AgiBot GE-Sim 2.0 has a checkpoint post-trained on OmniPicker data (our gripper) ([paper](https://arxiv.org/pdf/2605.27491));
  known failure: world models trained on successes predict success (`world_models.md`).

### Speech-native / omni models and latency

| model | in -> out | latency (authors) | open? | fits us? |
|---|---|---|---|---|
| Moshi (Kyutai) | speech <-> speech, full duplex | 160 ms theoretical, ~200 ms practical ([arXiv](https://arxiv.org/abs/2410.00037)) | yes | weak reasoning, no tools |
| Qwen3-Omni 30B-A3B | audio/video/text -> text + speech | 234 ms first packet audio, 547 ms audio-video, "theoretical", cold start, single request; 728 ms at 4 concurrent ([report](https://arxiv.org/abs/2509.17765)); a third party measured ~700-740 ms time-to-first-audio ([tutorial](https://arxiv.org/pdf/2603.05413)) | Apache-2.0 | no Thor numbers found |
| NVIDIA NemotronLabs VoiceChat 11B | speech <-> speech, full duplex, native tool calls | 448 ms smooth turn, 480 ms interruption (press); 82.5 % tool-selection F1 ([arXiv](https://arxiv.org/abs/2609.21967)) | weights open but labelled research-only (press) | candidate to watch |
| Nemotron 3 Nano Omni (Apr 2026) | text/image/audio/video -> **text only** | n/a | open ([NVIDIA](https://blogs.nvidia.com/blog/nemotron-3-nano-omni-multimodal-ai-agents/)) | audio-in brain candidate (30B-A3B, Parakeet encoder) |
| Gemma 4 E2B/E4B/12B | text/image/**audio** -> text | n/a | Gemma terms ([model card](https://ai.google.dev/gemma/docs/core/model_card_4)) | **26B-A4B (ours) takes no audio**; 12B does |
| Hosted: GPT realtime / Gemini Live | speech <-> speech | ~300-600 ms (aggregator ranges, [Inworld](https://inworld.ai/resources/best-speech-to-speech)); one phone measurement ([Agora](https://prod.agora.io/en/blog/openai-didnt-publish-gpt-lives-latency-so-we-measured-it)) | API | cloud; off our "on the Thor" rule |
| **Ours today (measured)** | cascade | STT 142 ms after end of speech (Nemotron), TTS ~250 ms first audio (Qwen3-TTS 8-bit) or ~100 ms (Kokoro) (`docs/voice_models.md`) + decider | — | — |

Two 2026 papers argue for hybrids: put a text LLM behind a duplex speech front end for tool calls
([frontend-backend](https://arxiv.org/abs/2609.19334)), or keep the cascade but cut turns into micro-turns
([DuplexCascade](https://arxiv.org/abs/2603.09180)). Speech straight into a VLA exists in research (VLAS,
RoboOmni, Speech-π0.5) but not in any shipping system I found ([VLAS](https://arxiv.org/abs/2502.13508v2),
[RoboOmni](https://arxiv.org/html/2510.23763v3)).

## 2. Architecture trend: one model or a hierarchy?

**What the leaders ship.**

| system | levels | in one set of weights? | speech |
|---|---|---|---|
| π1 / π0.7 / π0.5 | reasoning (subgoals, plan text) + action expert (+ value expert in π1) | yes, one model, separate experts | not part of the model |
| Gemini Robotics 2 / 2.5 | ER 2 orchestrator + VLA (+ On-Device VLA) | no, two models with a tool-call interface | Gemini Live, separate |
| Figure Helix 02 | S2 7-9 Hz + S1 200 Hz + S0 1 kHz | S2+S1 one weight set; S0 separate; separate GPUs | separate (OpenAI in 2024) |
| GR00T N1.7 | S2 VLM + S1 diffusion head | yes (3B) | separate |
| GR00T 2 / DreamZero | world action model (video + action) | yes | separate |

So: **"one model" means one checkpoint with several heads running at different rates, not one network at one
rate.** The slow/fast split survives in every system; what moves is whether the boundary is a learned latent
(Helix, π) or a text/tool call (Gemini). Speech and dialogue stay outside the action model everywhere.

**Where one model wins.**
- Latency and smoothness: no hand-offs; 3B VLAs make a chunk in ~40-50 ms on Thor (above). Our modular pick
  spends seconds in look + plan + rehearse.
- Contact, dexterity, deformables: things physics planners model badly (cloth, bags, squishy packages). Figure's
  S0 replacing 100k lines of C++ and π's laundry/box work are the examples.
- Learning from failures and corrections: π*0.6 Recap and π0.7's metadata conditioning use failed and corrected
  episodes directly.
- Generalization across embodiments when pre-training includes actions (π1 claims; DreamZero claims 30 min of
  data for a new robot).

**Where modules win.**
- Long horizon and reasoning: best hierarchy 67 % vs flat VLA 25 % long-horizon; 81 % vs 51 % reasoning; real
  ALOHA 12/15 vs 3/15 ([systematic study](https://arxiv.org/html/2606.10267)). The same study: a success detector
  is the best replanning trigger; planner thinking matters more than planner size; it did not measure latency.
  VLA-OS and HiVLA report the same direction ([HiVLA](https://arxiv.org/pdf/2604.14125)).
- Language and honesty: narrow fine-tuning erodes VLM skills (HiVLA; PI's knowledge insulation exists for this).
  Our decider owns dialogue, persona, refusals and read-backs; no VLA does that.
- Safety and audit: a module has a checkable output (a plan, a grasp, a path) that a gate can veto. Learned
  monitors for VLAs exist but are young: velocity checks give little signal for some VLA families
  ([SafeContract](https://arxiv.org/html/2605.28726)); scoring a chunk before execution costs ~184 ms
  ([Pre-VLA](https://arxiv.org/html/2605.22446)). Gemini's safety is layered too: ER refuses unsafe VLA calls
  (ASIMOV-Agentic), plus physical safety.
- Data: a module can be trained or tuned on little data (our grip prior, hotwords); one big model needs
  thousands of episodes of the whole behaviour.
- Swapping: the slot registry (`configs/models.yaml`) swaps one module at a time behind a gate.

**For us:** the trend supports what we already have (a dialogue brain that calls skills; skills can be learned
policies), and says the action side of a skill should become one learned model with its own fast loop, while the
dialogue brain and the safety layer stay separate.

## 3. Our platform: what could be merged, in what order

Today's chain, by slot (`configs/models.yaml`): VAD -> turn -> STT (Nemotron) -> STT re-check (Whisper) ->
decider (Gemma 4 26B-A4B NVFP4, Edge-LLM) / chat (Qwen3-4B) -> VLM (same Gemma server) -> segmenter (SAM 3) ->
depth (sensor) -> grasp planner + grip ranker -> twin rehearsal + motion gate -> TTS (Qwen3-TTS / Kokoro).

| # | merge | replaces | when | data it needs | can our logs make it? | Thor compute at our latency | gate |
|---|---|---|---|---|---|---|---|
| 0 | chat LLM into the decider | Qwen3-4B server | now | none (config) | n/a | frees memory | bakeoff + jobbench |
| 1 | **learned pick skill** (RLDX-1.1 first; GR00T N1.7 for a commercial path; π0.5 as outside check) | for that skill: look, SAM 3 naming, grasp search, rehearsal, path | 1-4 months (checkpoint 3 box close already plans RLDX) | teleop episodes (have 21 vendor-teleop tries, 13k frames, `teleop_vendor_1214.md`) + planner teacher episodes from the twin (factory) + real outcomes; hundreds of episodes per skill is typical (π0.7, GR00T recipes; DeepMind: <200 examples for On-Device 2) | **yes**: factory recorder + LeRobot v2.1/v3 converters exist; head/wrist cams + joints + gripper effort at 30-50 Hz | 3B at ~40-50 ms per chunk (NVIDIA numbers); RLDX 7-8B unmeasured on Thor (manifest guess ~86 ms); runs as a separate process beside the decider; memory must fit with Gemma + SAM 3 | factory gate (student >= 0.8 x teacher on the same twin cases, 0 refusals), then scorecard L2/L3 + A3 robot list |
| 2 | **audio-in brain** (Nemotron 3 Nano Omni, Gemma 4 12B, later Qwen3-Omni) | STT re-check + decider + VLM in one call (streaming STT stays for barge-in and turn end) | 2-6 months, shadow first | saved turns: audio + the transcript + the decision + the outcome | **partly**: voice logs keep text; audio of every turn must be kept (today only bench clips, 35 turns) | 30B-A3B active size ~ our 26B-A4B; Edge-LLM lists Nemotron Omni / Qwen3-Omni modules (support not confirmed); must beat our first-word p90 | bakeoff + jobbench on audio input (messy speech set), stt_bench menu words, latency p90 on Thor |
| 3 | open-vocabulary pointing from the VLM | SAM 3 naming step ("which item is X") | 2-6 months | the saved looks with labels (`labels_1205`, scorecard L1) | **yes** | removes a model load; VLM call is already paid | scorecard L1 (`named`, `target`) |
| 4 | VLA takes the language directly ("pick the red can") | decider's item choice for picks | with #1 | language-labelled episodes | yes, if the recorder stores the spoken task | none extra | scorecard by phrase kind |
| 5 | full-duplex speech model | VAD + turn + STT + TTS | 6-12 months | hundreds of hours of our own dialogues to fine-tune voice/persona; barge-in over robot noise | **no** today (no full-session audio both ways) | no Thor numbers for any duplex model; 11B VoiceChat is research-only | turn-taking bench (new), tool-call bench, latency |
| 6 | reasoning VLA as the whole task brain (π1-style) | decider's task planning for physical tasks | 12+ months | long-horizon episodes with subgoal text, failures and corrections | partly (needs operator correction logging) | π1: API only (cloud); GR00T 2 / next RLDX if weights land | episode bench in the twin + robot day |
| 7 | world model in the loop | twin rehearsal | not in 12 months on Thor | thousands of logged tries incl. failures | partly | 1.5 s/chunk (Cosmos 3 Edge) to 2x GB200 (DreamZero) | n/a; use offline (below) |

**What never becomes a learned model:** the per-tick guard and speed caps, vendor safety, the dead-man, the
e-stop path, the kinematic part of the twin (reach, joint limits, collisions). These are what let a learned skill
run at all.

### How the harness takes a learned model (already model-agnostic)

- A learned policy is a skill with `kind: policy` (`configs/skill_manifests/pick_rldx.yaml`). It runs through
  `SkillRegistry.run` with `safety.mode: monitor`: a closed loop can't be rehearsed step by step, so every tick is
  checked (speed cap, safe ranges, joints, time limit) and refused, never slowed (`roplay/skills/registry.py`).
- The factory gate scores the student against the planner teacher on the same twin cases, judged by end state,
  not by the policy's "done" (`roplay/factory/gate.py`). This is the right shape for any VLA, RLDX or not.
- Gap to close: a **chunk pre-check** in the twin (each 16-step chunk run kinematically against the current scene
  before it is servoed) between today's per-tick guard and the full rehearsal. A kinematic chunk check should be
  milliseconds (our estimate: IK/collision is ~1 ms in the twin, `world_models.md`), far under Pre-VLA's 184 ms.
  Measure before relying on it.
- The decider keeps calling `pick`; which backend runs it is a registry choice (`pick_skill` slot). Run planner
  and learned pick side by side; route per item kind by gate verdict (planner for rigid boxes and cans it does
  well, learned for soft packages, bags, cloth).

## 4. Recommended order

1. **Now (weeks): data and eval readiness, no model change.**
   - One session recorder with one clock: mic audio (raw + beamformed), TTS audio, STT partials/finals, decider
     inputs/outputs and tool calls, head + wrist cameras, depth, joints + gripper effort at 30-50 Hz, motion-gate
     verdicts, operator actions (STOP/PAUSE/takeover) and the outcome label. Write the robot part as LeRobot v3
     (as `abw_to_lerobot.py` / the factory do) plus a JSONL sidecar for speech and tool calls keyed by timestamp.
   - Log `slot=model@version` per session (already planned in `modular_brain.md` step 4).
   - Freeze eval sets: saved turns with audio (for #2/#5), the scorecard looks (L1), twin cases (L2), the A3
     robot list, and a held-out item set. Add "words -> first motion" and "words -> in bin" as scorecard rows.
2. **1-4 months: learned pick as a second backend.** Box close (checkpoint 3) with RLDX-1.1 as planned, then a
   pick student on the items the planner fails. Gate: factory gate + scorecard + robot day. In parallel, a
   GR00T N1.7 baseline on the same data if a commercial path matters (licence).
3. **1-2 months, cheap: drop the chat server** (decider serves chat), and test VLM pointing in place of the SAM 3
   naming step on scorecard L1.
4. **2-6 months: audio-in brain in shadow.** Feed saved turns to Nemotron 3 Nano Omni / Gemma 4 12B on the 5090,
   compare decisions with the live decider (disagreements -> bench cases). Only then a Thor latency test.
5. **6-12 months: watch, don't build.** Full-duplex speech (VoiceChat licence, Thor fit), GR00T 2 / next RLDX
   weights, On-Device-class VLAs, π1 API terms. Re-run this survey when any of them ships weights that fit Thor.
6. **Offline throughout: world models as tools.** GE-Sim 2.0 (OmniPicker checkpoint) or a fine-tuned Cosmos as a
   policy ranker before robot day, trained with our failures included.

## 5. What lasts if models consolidate, and what to do now

**Lasting value.**
- **Safety layer:** guard, caps, vendor safety, dead-man, twin kinematic checks. Every frontier system keeps a
  non-learned safety layer (Gemini: "multi-layered"; Helix: S0 below the policy). Ours is model-agnostic already.
- **Eval:** the scorecard, per-slot gates, held-out items, end-state grading. Benchmarks in the field are weak
  (RoboArena entry removed after a method change; WorldArena score correlates r = 0.36 with planning success,
  `world_models.md`). Our own eval on our robot and our tasks is the only number we can trust.
- **Data engine:** synchronized logs -> labels (outcome, quality, mistakes, corrections) -> LeRobot -> fine-tune
  -> gate -> deploy. π0.7 and π*0.6 show that failure and correction data, with metadata, is what improves
  models; that data only comes from running the robot with a good recorder.
- **Interfaces:** the skill manifest, the `ActionChunk` contract, the slot registry, the OpenAI-style brain API,
  the LeRobot episode format. These let any new model drop in.
- **Product layer:** dialogue, persona, honesty, read-backs, console. No VLA does these.

**Do now.**
1. Build the synchronized recorder (section 4, step 1). It is the input to every row in section 3.
2. Store metadata per episode the way π0.7 uses it: speed (duration), quality 1-5, mistake segments, operator
   corrections. Cheap to add at labelling time; expensive to add later.
3. Keep every interface model-agnostic: no model-specific parsing outside adapters (dialects already done),
   policies only through the manifest + `ActionChunk`, observations in the episode format.
4. Add the chunk pre-check to the policy path, and a learned failure monitor later (logged, not gating, until
   it is shown on our data).
5. Keep licences in the gate: a candidate that can't be deployed commercially can win demos, not the product slot.

## 6. Open questions

1. Thor memory: Gemma 26B-A4B + SAM 3 + a 3-8B VLA + Qwen3-TTS at once? Measure before #1 goes live.
2. RLDX-1.1 latency on Thor (manifest guess 86 ms at 4-bit): measure with the internal serving image.
3. Is GR00T 2 released in December with weights and a licence? Check the Isaac-GR00T repo.
4. π1 API: latency, on-prem option, terms. Cloud control breaks our "runs on the Thor" rule; only worth it as a
   comparison.
5. Does an audio-in brain keep our hotword gains (menu words 75 % -> 96 % with boosting, `voice_models.md`)?

## Sources (most important first)

1. Physical Intelligence, π1 tech report and blog (not read: HTTP 429) — https://www.pi.website/download/pi1.pdf , https://www.pi.website/blog/pi1 ; press: https://whtc.com/2026/12/16/physical-intelligence-launches-new-model-after-raising-1-5-billion-in-new-round-source-says/ , https://letsdatascience.com/news/physical-intelligence-releases-1-robot-model-with-action-nat-ba338bf3 , https://hol.org/blog/physical-intelligence-pi1
2. π0.7 paper — https://arxiv.org/html/2604.15483v1
3. What Matters in Orchestrating Robot Policies (hierarchy vs flat) — https://arxiv.org/html/2606.10267
4. GR00T N1.7 on Jetson Thor (latency) — https://www.jetson-ai-lab.com/tutorials/groot_n17_on_thor/ ; HF blog https://huggingface.co/blog/nvidia/gr00t-n1-7
5. Gemini Robotics 2 — https://deepmind.google/blog/gemini-robotics-2-brings-whole-body-intelligence-to-robots/ ; 2.5 — https://deepmind.google/blog/gemini-robotics-2-5-accelerates-real-world-physical-intelligence/
6. Figure Helix 02 — https://www.figure.ai/news/helix-02 ; Helix — https://www.figure.ai/news/helix
7. DreamZero — https://arxiv.org/abs/2602.15922 ; GR00T 2 / WAM — https://www.nvidia.com/en-us/glossary/world-action-model/ ; https://github.com/NVIDIA/Isaac-GR00T/issues/844
8. Cosmos 3 Edge on Thor — https://developer.nvidia.com/blog/post-train-nvidia-cosmos-3-edge-for-on-device-robot-control/
9. π*0.6 / Recap — https://arxiv.org/abs/2511.14759 ; openpi — https://github.com/Physical-Intelligence/openpi
10. π0.5 on Thor — https://www.jetson-ai-lab.com/tutorials/openpi_on_thor ; Edge-LLM π0.5 — https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/examples/vla/pi05.html ; Edge-LLM overview — https://nvidia.github.io/TensorRT-Edge-LLM/overview.html
11. V-JEPA 2 — https://arxiv.org/abs/2506.09985 ; V-JEPA 2.1 — https://arxiv.org/abs/2603.14482 ; RoboJEPA — https://arxiv.org/html/2610.10515
12. Speech: Moshi https://arxiv.org/abs/2410.00037 ; Qwen3-Omni https://arxiv.org/abs/2509.17765 ; NemotronLabs VoiceChat https://arxiv.org/abs/2609.21967 ; frontend-backend tool calls https://arxiv.org/abs/2609.19334 ; DuplexCascade https://arxiv.org/abs/2603.09180 ; Nemotron 3 Nano Omni https://blogs.nvidia.com/blog/nemotron-3-nano-omni-multimodal-ai-agents/ ; Gemma 4 model card https://ai.google.dev/gemma/docs/core/model_card_4 ; voice-agent tutorial with measured Qwen3-Omni latency https://arxiv.org/pdf/2603.05413 ; Inworld S2S comparison https://inworld.ai/resources/best-speech-to-speech ; Agora GPT-Live measurement https://prod.agora.io/en/blog/openai-didnt-publish-gpt-lives-latency-so-we-measured-it
13. Speech into VLAs: VLAS https://arxiv.org/abs/2502.13508v2 ; RoboOmni https://arxiv.org/html/2510.23763v3
14. VLA safety monitors: SafeContract https://arxiv.org/html/2605.28726 ; Pre-VLA https://arxiv.org/html/2605.22446
15. Open VLAs: Xiaomi-Robotics-0 https://arxiv.org/abs/2602.12684 ; SmolVLA https://arxiv.org/abs/2506.01844 ; Spirit (SCMP) https://www.scmp.com/tech/tech-war/article/3362923/has-chinese-physical-ai-start-manipulated-global-ranking-beat-nvidia ; Spirit v1.8 https://roboticsandautomationnews.com/2026/12/07/spirit-ai-releases-open-source-model-to-improve-robot-learning-efficiency/108208/ ; GO-2 registry https://registry.deploy.report/brains/agibot-go-2 ; RoboArena https://arxiv.org/abs/2506.18123 ; RoboLab https://research.nvidia.com/labs/srl/projects/robolab/leaderboard.html ; HiVLA https://arxiv.org/pdf/2604.14125
16. World models as evaluators: 1X https://www.1x.tech/1x-world-model.pdf ; GE-Sim 2.0 https://arxiv.org/pdf/2605.27491 ; WAM overview https://developer.nvidia.com/blog/pretrained-to-imagine-fine-tuned-to-act-the-rise-of-world-action-models/ ; Awesome-WAM https://github.com/OpenMOSS/Awesome-WAM
17. Background (2025): Gemini Robotics 1.5 https://arxiv.org/abs/2510.03342v2 ; On-Device https://deepmind.google/blog/gemini-robotics-on-device-brings-ai-to-local-robotic-devices/ ; Pi API https://theaiinsider.tech/2026/10/14/physical-intelligence-opens-pi-api-beta-for-robot-model-training-and-deployment/ ; Figure speech 2024 https://techcrunch.com/2024/08/06/figures-new-humanoid-robot-leverages-openai-for-natural-speech-conversations/
18. Repo notes used: `configs/models.yaml`, `docs/roadmap.md`, `docs/voice_models.md`, `docs/research/landscape/modular_brain.md`, `docs/research/learned_models.md`, `docs/research/world_models.md`, `docs/research/teleop_vendor_1214.md`, `configs/skill_manifests/pick_rldx.yaml`, `roplay/factory/gate.py`, `roplay/skills/registry.py`.
