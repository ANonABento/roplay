# Decider model choice: results so far and next plan (brief for review)

Context: RoPlay runs an AgiBot G2 robot doing a fast-food counter job (demo 1). The goal is a
generalist: the job lives in a job file (`configs/roles/*.yaml`), not in code, and later jobs include
laundry. The **decider** is the on-robot LLM that listens to the customer, talks back, and calls robot
tools (`order`, `fetch`, `hand_over`, ...) one at a time. It runs on the robot's Jetson AGX Thor
(JetPack 7.1, CUDA 13.0, 120 GB unified memory, shared with voice, perception and the control loop).
Skills under the decider are the Vid2Sim → SkillPackage path; learned policies (VLA) are being tried alongside since 2026-12-02.

Branch `g2-runtime`. Detail lives in `docs/plan.md` (Stage 2h) and `results/bakeoff/README.md`;
`scripts/bakeoff_table.py` rebuilds the table below from the committed result files.

## How the models were tested

`scripts/bakeoff.py` / `roplay/orchestrator/bakeoff.py`: a fake robot plus a scripted customer.
The real `Brain` and decider code are used, so prompts, parsing and tool handling match the robot.
- **Main set:** 129 decision points in 27 episodes: simple orders, order changes, tool failures,
  chit-chat with no tool needed, add-ons.
- **Hard set:** 12 tricky kinds (interruptions, "stop", swaps, ...) × 3 customer personas
  (hothead, rookie, slacker), run twice (`-hard2`).
- **Scoring:** right tool call at each step (Calls %); every step right in an episode (Episodes %);
  hard episodes fully right (Hard %); time per decision (median and p90 seconds) on the Thor.
- **Load:** the robot's control-loop counters were logged during each run. They never changed, so
  the LLM does not disturb motor control.
- **Limit (important):** every scenario is fast food. A `tidy_up` job file and 6 tidy episodes exist
  but are not wired in. The test world (items, shelves, stock) is hard-coded to fast food in
  `bakeoff.py`.

## Results (fast food, on the Thor)

| Model / engine | Hard % (pass 1 / 2) | Calls % | Episodes % | Median / p90 s |
|---|---|---|---|---|
| **Gemma 4 26B-A4B, TensorRT Edge-LLM 0.12, NVFP4 + MTP draft** | 97.2 / 97.2 | 97.7 | 88.9 | **0.46 / 0.94** |
| **Qwen3.8-27B, Edge-LLM, NVFP4 + built-in MTP (TensorRT 10.16)** | 97.2 / 97.2 | 93.0 | 88.9 | 1.02 / 2.18 |
| Gemma 4 26B-A4B, llama.cpp Q4_K_M + stop strings | 100 / 100 | 97.7 | 85.2 | 0.97 / 1.77 |
| Qwen3.8-27B, llama.cpp Q4_K_M | 97.2 / 97.2 | 92.2 | 88.9 | 3.6 / 7.4 |
| Qwen3.6-27B, llama.cpp + draft | 94.4 / 97.2 | 96.1 | 92.6 | 3.9 / 6.0 |
| Qwen3.5-4B (best run) | 83.3 / 77.8 | 96.9 | 88.9 | 0.84 / 1.4 |
| Qwen3-30B-A3B / Qwen3.6-35B-A3B (MoE) | 75–81 | 92–95 | 81 | 0.7–1.1 |
| Gemma 4 12B | 72.2 | 96.9 | 96.3 | 1.9 / 10.4 |
| Nemotron 3 Nano 30B-A3B | 52.8 | 76.0 | 40.7 | 0.93 |
| Inkling 2 Mini | 16.7 | 55.8 | 22.2 | 11.0 |

Run suffixes (`-v2` … `-v5`) are harness rounds; only the same round is directly comparable. The
round 4–5 harness fixes are listed below. Some earlier models were not re-run on round 4–5.

**Decision so far:** Gemma 26B-A4B on Edge-LLM is the decider (same accuracy as Qwen, about 2× faster).
Qwen3.8-27B on Edge-LLM is the backup. A cascade (small model first, big model when unsure) was
dropped, because the big model alone is fast enough.

**Remaining Gemma misses:**
- Rookie persona, change-order, 0/3: puts the removed item on the counter or bins it instead of the tray.
- Once, it invented an order from slacker chit-chat. This is the worst kind of failure: acting
  without being asked.
- `swap_one`: 2/3.

## Harness and engine fixes that changed the scores (worth checking)

1. **Stop strings** `"<who>:"` / `"<who> ("`: stop the model writing the customer's next line.
   They are on for llama.cpp. Edge-LLM 0.12 also matches stop strings against the prompt, which cut
   every reply after one token; Qwen's invalid 64 % run came from this. So Edge-LLM runs send
   `stop: null` and rely on `Brain._own_words` to trim.
2. **Gemma tool calls:** Edge-LLM has no Gemma 4 tool parser, so the raw `<|tool_call>call:name{...}<tool_call|>`
   text comes back. A regex parser was added in `roplay/orchestrator/decider.py`, with tests in
   `tests/test_brain.py`. Without it, Gemma scored near zero on tools.
3. **Request fields:** Edge-LLM rejects unknown request fields, so the decider drops null-valued extras.
4. **Engine setup on the Thor, no sudo:**
   - JetPack TensorRT 10.13 debs unpacked into a uv venv.
   - Qwen3.5+ needs TensorRT 10.16.1 + CUDA 13.2 user-space libraries (Edge-LLM issue #192).
   - Edge-LLM runs in a 60 GB memory-capped scope.
   - The page cache is evicted (fadvise) before the engine build, because Jetson counts cache as used memory.
   - EAGLE together with context reuse is not supported on hybrid Qwen, so Qwen uses its built-in MTP.
   - Script: `roplay/runtime/g2/edgellm_llm.sh`.

## New plan

**Why:** on fast food both finalists hit 97 %, so this test can no longer separate them. Qwen is
known for stronger agentic and tool use, while Gemma is about 2× faster. We need to know where Qwen
actually wins before choosing what to train.

1. **Make the test world come from the job file.** The items, places, stock and menu should come
   from the role YAML, not the hard-coded fast-food world in `bakeoff.py`. This is also a generality
   gap and the first gap-log entry.
2. **Build a held-out comparison set** (never tuned on), about 60–80 episodes per model:
   - **A. New jobs:** tidy-up (exists), laundry (sort darks and lights → washer → dryer → folding
     table), shelf restocking. Different items, places and rules.
   - **B. Harder fast food:** long shifts (5+ customers), quantities, vague asks ("something to
     drink"), several changes at once, chained tool failures.
   - **C. Tool stress:** 12+ tools including irrelevant ones, multi-argument tools, rules with
     conditions ("never put wet items on the folding table"), tool receipts that report surprises.
   - **D. Messy speech:** speech-recognizer errors ("fires" for fries), filler words, half sentences.
3. **Score:** task success, unrequested actions (weighted worst), rule violations, extra steps,
   time per decision.
4. **Run Gemma and Qwen3.8,** both on Edge-LLM on the Thor, with the same harness and settings.
5. **Choose training from the results:**
   - If Qwen wins on some parts: distil Qwen → Gemma (teacher–student) on simulated-twin episodes,
     targeted at the cases where Qwen wins. Gemma keeps its speed.
   - If both are weak on new jobs: use a stronger teacher. That could be a large hosted model
     generating practice data offline, which needs approval to send prompts outside the company.
   - Alternative or extra: RL in the twin, using the bake-off checks as the reward.
   - Hardware: a LoRA fine-tune of Gemma 26B needs more than 40 GB, so it trains on an H100, not the 5090.
6. **Small fixes along the way:**
   - Rookie wording: "set it down on the tray".
   - A guard: no menu words → no order.
   - Serve Edge-LLM as the robot's real decider (today it is only the bake-off server).
   - Re-measure latency with voice and perception running at the same time.

## Speed review (2026-11-30, checked on the Thor)

An outside optimisation list was checked against Edge-LLM 0.12 on the Thor. Full notes are in
`docs/plan.md`, Stage 2h round 6.
- **Context reuse is working:** about 96 % of the prompt comes from the cache. It saves little,
  because at about 1.6k tokens, decision time is mostly *output* tokens (about 40 tokens in 1.5 s).
- **FP8 KV is silently off:** the checkpoints have no KV scales, so the engines run fp16.
- **Tree drafting (`--draft-top-k`) and EAGLE-4 / DSpark drafts exist but are untested.** Since
  reuse barely helps, Qwen can now try EAGLE-4 with reuse off.
- **Order of speed work:**
  1. Shorter replies + streaming the first clause to TTS.
  2. Warm-up / keep-warm (the first turn after idle takes 1.4 s).
  3. Tree drafting.
  4. FP8 KV.
- **Dropped:** native bindings (tens of ms), TRT-RTX JIT (not for Jetson), and servo-core pinning
  (only if the loop counters move under full load).

## Beyond fast food (2026-12-01, on the Thor)

Three held-out sets, 2 passes each. Full table and notes: `docs/plan.md`, Stage 2h round 7.
- New jobs from job files only (laundry, shelf, kitchen; 216 episodes, half with speech slips),
  harder fast food (30), and a café with 20 tools and conditional rules (30).
- **Clean speech:** Qwen 97 % vs Gemma 89 %. **Rush:** 90 vs 85 %. **Tools:** 97 vs 88 %.
- **Messy speech:** Gemma 70 % vs Qwen 65 %, but Qwen mostly *asks* about a doubtful word rather
  than guessing. Wrong actions out of 216: Qwen ~5 %, Gemma ~12 %.
- Gemma is ~2.8× faster per episode (3.1 s vs 8.7 s).
- Proposed: distil Qwen → Gemma. Fix speech slips with recognizer hints, not training.

## Questions for the reviewer

- Should "asks to confirm a doubtful word" count as a pass? How should it be graded against guessing right?

- Is the bake-off a fair test? Could the harness fixes (stop strings, the Gemma parser) favour one model?
- Is 97 % vs 97 % on 36 hard episodes (×2) enough to call a tie, or do we need more samples or seeds?
- Is Gemma's 2× speed (0.46 s vs 1.0 s median) worth more than Qwen's possible agentic edge,
  given that the reply is also spoken by TTS?
- Do parts A–D cover what a generalist robot decider will face? What's missing (e.g. multi-party
  speech, safety refusals, `cant_do` for jobs outside the robot's skills)?
- Distillation vs RL vs a stronger teacher: which is likely to pay off first for a 26B MoE student?
- Risks in running Edge-LLM 0.12 with private TensorRT 10.16 user-space libraries on JetPack 7.1
  in production.
