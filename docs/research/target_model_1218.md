# Target combined model (design, 2026-12-18)

Goal: describe the one multimodal model RoPlay should grow towards, and how to get there from today's cascade.
Design only. No code, training or downloads. Sources are those in `fewer_models_1216.md` (call it FM); anything
else is marked "unverified". Its conclusion stands: **separate models first, merge one pair at a time, each merge
gated by our scorecard and latency p90 on the Thor.** This doc is the destination, not a schedule to rush.

The idea: a model like π1. Many inputs at once, several streams, an LLM backbone, a thinking layer that sequences
actions, and a voice out. FM s.2 says what that means in practice: "one model" is one checkpoint with several
heads running at different rates, not one network at one rate. Speech stays outside the action model in every
shipping system (FM s.2). Our target puts a talker beside the action expert, which is new and unproven.

## 1. Target architecture

```
mic audio ---------> audio encoder ---\
head + wrist cams --> vision encoder --+--> backbone (omni VLM/LLM) --> thinking tokens: plan, subtask, progress
depth (patches/crop)-> depth adapter --+        slow, 5-10 Hz               |
joints, efforts ----> state adapter ---+                                    +--> talker head  --> speech out
process manager text/state -> tokens --/                                    +--> tool-call head -> harness calls
                                                                            +--> subtask latent --> action expert
                                                                                 flow matching, 50-200 Hz chunks
harness (never learned): per-tick guard, speed caps, vendor safety, dead-man, e-stop, motion gate, twin kinematics
```

**Inputs.** Mic audio (6 raw channels, beamformed mono and the echo reference are recorded today). Head camera and
two wrist cameras. Depth. Joints and efforts (21-d G2 vector, gripper efforts). Text from the process manager: the
state block (one line per running process), receipts, wake events (`processes_design_1216.md` s.1).

**Backbone.** One omni or vision-language model. It reads audio, images and text and keeps the dialogue, persona
and honesty contract (FM s.2: no VLA does these).

**Thinking layer.** The backbone writes short tokens before it acts: plan, progress, next subtask, and a short
action text. This is π0.5/π0.7 subtask prediction and the π1 behaviour (FM s.1: π1 writes plan, progress, next
subgoal and action text before joint commands; π0.7 is steered by language plus metadata such as speed and quality).
Our metadata hooks: speed, quality 1-5, mistake labels, as in FM s.5.

**Output heads.**
1. **Talker.** Speech out, Qwen-Omni thinker-talker style (FM s.1: Qwen3-Omni emits text and speech). It can also
   stay our TTS (Qwen3-TTS / Kokoro) fed by the backbone's text. The cascade TTS is the default until a talker
   beats ~250 ms to first audio (measured, FM s.1).
2. **Action expert.** Flow-matching action chunks (π0.5/π0.7: 50-step chunks, 5 denoising steps; GR00T N1.7: a
   32-layer diffusion transformer, FM s.1). It is conditioned on the thinking tokens and on fresh cameras and joints.
3. **Tool calls.** The backbone emits the same OpenAI-style calls the decider emits today. Skills, processes and
   routines stay the interface (`processes_design_1216.md`). The model proposes. The harness decides.

**Rates (targets, all unmeasured on our robot).**

| stream | rate | note |
|---|---|---|
| mic audio to audio encoder | streaming, 100 ms chunks | streaming STT stays for barge-in and turn end until shown otherwise |
| backbone (plan, subtask, tools) | 5-10 Hz | Helix S2 runs 7-9 Hz (FM s.1) |
| cameras into the backbone | 5-10 Hz | same as backbone |
| action expert | chunk at 25-50 Hz, servo 100 Hz | GR00T N1.7 ~40 ms per chunk on Thor (FM); Helix S1 200 Hz |
| joints and efforts | 30 Hz in, up to 100 Hz to the action expert | recorder samples at 30 Hz today |
| talker | 24 kHz stream, chunks of ~100 ms | |

**Outside the model forever.** Per-tick guard and speed caps, vendor safety, dead-man, the e-stop and stop-word
paths (no LLM involved), the motion gate, and the twin's kinematic checks (reach, joint limits, collisions). FM s.3
and s.5: every frontier system keeps a non-learned safety layer. A chunk pre-check in the twin sits between the guard
and the rehearsal (FM s.3: our estimate ~1 ms for IK/collision, to be measured).

## 2. Candidate open bases and licences

Licence notes are from FM. Verify before any product use.

| role | model | size | licence | Thor fit |
|---|---|---|---|---|
| omni backbone | Qwen3-Omni 30B-A3B | 30B total, ~3B active | Apache-2.0 | no Thor numbers found; has a talker |
| omni backbone | Nemotron 3 Nano Omni | 30B-A3B | "open" (terms unverified) | text out only; Edge-LLM lists it, support not confirmed |
| VLM backbone | Gemma 4 12B (audio in), E2B/E4B | 12B, small | Gemma terms | 12B takes audio; our 26B-A4B does not |
| today's decider | Gemma 4 26B-A4B NVFP4 | 26B, ~4B active | Gemma terms | runs now via Edge-LLM |
| VLA with expert | π0.5 (openpi) | ~3.3B | code Apache-2.0, weights Gemma terms | ~49 ms on Thor |
| VLA with expert | GR00T N1.7 | 3B | NVIDIA Open Model, commercial OK | ~40 ms on Thor |
| VLA with expert | RLDX-1.1 | 6.9-8.1B | RLWRLD v1: no commercial deployment | 5090 43.7 ms; Thor unmeasured (~86 ms guess) |
| speech duplex (watch) | VoiceChat 11B | 11B | weights open, research-only (press) | no Thor numbers |
| π1 | | ~8B VLM | none: partner API only | cloud; off our "runs on the Thor" rule |

Memory fit: an 8-12B VLM at 4-bit plus a 3B action expert is the realistic size for a combined prototype beside
SAM 3 and TTS. A 30B-A3B omni needs all 30B weights resident even if 3B are active. **Unmeasured:** total Thor
memory with backbone + expert + SAM 3 + TTS + streaming STT at once (FM s.6 q.1), RLDX on Thor, any omni model on Thor.
Licence rule (FM s.5): a model we cannot deploy commercially can win demos, not the product slot.

## 3. Merge path from today's cascade

Today: VAD, turn, streaming STT, Whisper re-check, decider (Gemma 26B-A4B), chat LLM, VLM, SAM 3, depth, grasp
planner, twin rehearsal and gate, TTS (FM s.3). Numbers below are from FM s.3 unless noted.

| step | what | replaces | gate |
|---|---|---|---|
| 0 | chat LLM into the decider; VLM pointing for the SAM 3 naming step | Qwen3-4B server; one SAM 3 call | bakeoff + jobbench; scorecard L1 |
| 1 | **learned pick skill** (RLDX-1.1 / GR00T N1.7 / π0.5) as a second backend | look, SAM 3, grasp search, rehearsal, for that skill | factory gate (student >= 0.8 x teacher, 0 refusals), scorecard L2/L3, A3 robot list, words-to-first-motion p90 vs the planner's ~30-40 s |
| 2 | **audio-in brain, shadow mode**: saved turns with audio to Nemotron Omni / Gemma 12B on the 5090; disagreements become bench cases | STT re-check, decider, VLM in one call (streaming STT stays) | bakeoff + jobbench on audio, menu-word accuracy (keep the hotword gains), first-word p90 on Thor |
| 3 | **small combined prototype in the twin**: one backbone + action expert, subtask tokens, tool calls, no talker | the decider's physical-task planning plus the pick backend, in the twin only | episode bench in the twin (end state, not the policy's "done"), tool-call bench, per-step latency |
| 4 | a talker or duplex speech head | VAD, turn, STT, TTS | turn-taking and barge-in bench over robot noise (new), tool-call bench, latency |
| 5 | the combined model on the robot | steps 1-3 as one process | robot day, all caps unchanged |

**Start when (prototype, step 3).** All of these:
- step 1 is live and gated, so we have a working action expert recipe on our data;
- step 2 ran in shadow with a verdict on audio-in;
- the recorder has run on the Thor and has tens of hours of real sessions (suggest 30+ h), including operator
  corrections and failures;
- one measured Thor memory and latency budget says the backbone + expert fit.

If a vendor ships open weights that already cover most of it (GR00T 2, next RLDX, FM s.6), fine-tune that instead
of building a prototype. Step 4 stays "watch, don't build" until FM's trigger fires (open duplex weights that fit
the Thor with a usable licence).

## 4. Data: what each head needs

The recorder writes one clock per session, LeRobot v3 for the robot part, and a JSONL sidecar (`session_recorder.md`).

| head | needs | recorder gives | missing |
|---|---|---|---|
| action expert | video, 21-d state, action, language task, outcome | head video + depth, state at 30 Hz, action = next measured state, task text, tool receipts, labels slots | **planner-commanded actions** (the recorder uses measured next state; a 100 Hz tap is left out on purpose); **wrist cameras on the real G2** (voice process owns the head camera only); **operator takeover events** (log lines only); mixes with factory teacher and vendor teleop episodes |
| thinking layer | subtask text per segment, progress, mistakes, corrections | tool calls with args and statuses, `llm.request/reply` (what the model saw), barge-ins, operator actions | **subtask labels**, **mistake segments and operator corrections** (CLI labelling only, no UI, no pre-fill from `barge.cut`) |
| audio-in brain | audio, transcript, decision, outcome | raw 6-ch mic, beamformed mono, TTS reference, STT finals, brain turns | per-turn "was the decision right" labels. The 12-18 speech set (about 13 h clean, 37 h with scenes, 1 h real recordings) is for STT, not for the brain |
| talker | the robot's text with its persona voice, prosody targets | TTS audio as played, persona id | voice quality labels; only needed if we leave Qwen3-TTS |
| tool-call head | context to call pairs | `llm.request` + `tool.call/result`, prompts and tools stored by hash | negative cases (wrong or refused calls) |

Metadata a later model can condition on (π0.7 style, FM s.5): duration, quality 1-5, mistake segments, corrections.
It is cheap at labelling time and costly to add later. The export to LeRobot v3 has not yet been opened with
`LeRobotDataset` (`session_recorder.md`): do that first.

## 5. Rules for building separate models now so they merge later

1. **Share encoders where it is free.** Pick one audio encoder family and one vision encoder family per candidate
   backbone. Keep depth and state as small adapters with fixed input shapes, not baked into a model.
2. **One episode format.** LeRobot v3 + sidecar for everything: planner teachers, teleop, session exports.
3. **`slot=model@version`** in every session's `meta.json`. No result without it.
4. **Skill manifest and `ActionChunk` only.** A learned policy is a skill with `kind: policy`. The harness never sees
   a model's own output shape.
5. **No model-specific parsing outside adapters** (dialects, chat templates, chunk decoding).
6. **Gates are model-agnostic:** scorecard, factory gate (end state), latency p90 on the Thor, licence check.
7. **Keep subtask and plan text** as a first-class field in the brain's traces, so a thinking layer has data later.
8. **Log failures and corrections**, not just successes (FM s.1: π0.7 and π*0.6 improve from them).
9. **Budget in milliseconds.** Every added stage states its p90 cost (speed above all).

## 6. Open questions and risks

- **Latency.** The cascade answers in ~142 ms STT + LLM + ~250 ms TTS (measured). A combined model must not be
  slower to first word. A chunk path of ~40-50 ms is shown for 3B VLAs on Thor; nothing is shown for a backbone
  plus expert plus talker together.
- **Thor memory and compute.** All the models listed must fit beside each other with our 3 CPU cores. Unmeasured.
- **Data scale.** π's models train on very large data (π1 is "action-native" pre-trained; sizes unverified). We will
  have tens to hundreds of hours. Realistic: fine-tune an open base, do not train from scratch. Narrow
  fine-tuning erodes language skills (FM s.2), so freeze or insulate the backbone.
- **Speech inside the model** has no shipping example (FM s.2). The first merge that touches voice stays a
  shadow test.
- **Hotwords and names.** Does an audio-in brain keep the menu-word gains (75% to 96% with boosting, FM s.6 q.5)?
- **Safety of a learned planner.** Learned monitors are young (FM s.2). The harness stays the authority; any learned
  monitor logs only until shown on our data.
- **Licences.** The best open action expert for us (RLDX) is non-commercial. GR00T N1.7 is the commercial path.
  π1 is API only.
- **Not verified here:** π1 internals beyond FM's summary, any omni model's Thor speed, GR00T 2 release.
