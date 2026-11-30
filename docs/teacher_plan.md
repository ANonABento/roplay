# Which teacher should train Gemma? (plan, 2026-12-01)

Goal: give the on-robot decider (Gemma 4 26B-A4B, NVFP4, Edge-LLM on the Thor) Qwen-level decisions
while keeping Gemma's speed. This doc chooses *how* to pick the teacher and the training method,
using our own bake-off data plus published results. It ends with experiments that settle the
question with numbers, not opinion.

## 1. What our data says (Thor, Edge-LLM, 2 passes, held-out sets; plan.md round 7)

| Set | Gemma avg / pass@2 | Qwen3.8-27B avg / pass@2 | Only Qwen solves | Only Gemma solves | Neither |
|---|---|---|---|---|---|
| New jobs, clean speech (108) | 89 % / 93 % | 97 % / 98 % | 6 | 0 | 2 |
| New jobs, messy speech (108) | 70 % / 73 % | 65 % / 68 % | 8 | 14 | 21 |
| Harder fast food (30) | 85 % / 87 % | 90 % / 93 % | 3 | 1 | 1 |
| Café, 20 tools (30) | 88 % / 93 % | 97 % / 100 % | 2 | 0 | 0 |

- **Wrong actions** (the robot did the wrong thing, out of 216 job episodes): Gemma 25–29, Qwen 9–12.
- Most of Qwen's messy-speech misses are "did you mean cereal?" with no customer reply. That is a
  bench gap, not a model gap.
- **Gemma's mistakes are fairly consistent:** trying twice only lifts clean speech from 89 % to 93 %.
  Sampling Gemma more and keeping the right runs helps, but probably can't close the whole gap alone.
- **The gap is small in absolute terms.** On clean speech it is about 9 of 108 episodes. The test
  set is too small to tell two good teachers apart, so the teacher test below needs more episodes.
- Qwen ran **with thinking off** (as the robot must). A teacher works offline, so it can think as
  long as it likes. Its real ceiling is higher than this table.

## 2. What the research says

- **The student's result is what counts, not the teacher's score.** Small students can learn
  *worse* from much stronger teachers. Their outputs are further from the student's own habits
  ("learnability gap", Li et al., ACL Findings 2025). A mix of large- and small-teacher data beat
  either alone. SmartAD (ACL Findings 2026) likewise filters out teacher trajectories the student
  can't learn. → Test teachers *by training Gemma on them*.
- **Plain supervised fine-tuning (SFT) on correct runs is a strong baseline for tool calling.**
  A controlled study across Qwen3 0.6B–32B found LoRA SFT best in-distribution in 15 of 18
  settings. GRPO (an RL method) won slightly on transfer (<1 pt on average), and SFT then GRPO
  gave no reliable extra gain at matched data. LoRA beat full fine-tuning (Laskar et al., REALM 2026).
- **Mistakes compound when the student only ever sees the teacher's runs.** Letting the student act
  and having the teacher correct only its *first* mistake (SCoRe) let a 7B student match a 72B
  teacher on 12 agentic benchmarks (Lyu et al., ICML 2026). On-policy distillation (student samples,
  teacher scores every token) is far cheaper than RL for similar gains (Thinking Machines, 2025;
  Qwen3 report). **Per-token scoring needs the same tokenizer.** Cross-tokenizer methods (ULD, DSKD,
  X-Token) exist but are less mature.
- **Filtering the student's own runs with a verifier is cheap and often competitive.** Rejection-
  sampled self-training (SD-ZERO, SDPO) matches or beats GRPO. Unfiltered agent data can *hurt*: one
  ablation fell from 0.41 to 0.21 without filtering (daVinci-Agency). Our twin grader is that
  verifier. **Every training run must pass the grader, whoever the teacher is.**
- **Short answers transfer better than long reasoning to a small student** (Li et al.). The student
  must answer without thinking (latency), so train it on the teacher's *final* reply and tool call,
  never on its reasoning.

## 3. Licences: what can legally be a teacher

| Candidate | Licence | Training Gemma on its outputs |
|---|---|---|
| Qwen3.8-27B | Apache 2.0 | allowed |
| Gemma 4 31B dense | Apache 2.0 (Gemma 4 dropped the custom Gemma terms) | allowed; **same tokenizer as our student** |
| GLM-5.1 (754B, 40B active) | MIT | allowed |
| Qwen3.8-Max (2.4T, 95B active) | custom Qwen3.8-Max licence: limits for businesses over $50M/yr in AI services; no explicit output-training ban per one reading | **check the licence text** |
| Claude (API) | Commercial Terms bar using the Services to build competing products, *including training competing AI models* | **needs a legal read before any Claude output goes into training.** A fine-tuned general LLM may count as a competing model even inside a robot. Safe meanwhile: Claude as a judge/reference in tests only, with no outputs kept for training. |
| Other cloud APIs (OpenAI, Gemini) | similar "no competing models" clauses | same as Claude |

Our current plan.md section 4 names Claude as the teacher. That stays blocked until the legal check.

## 4. Candidates and why each is in the test

Teacher speed doesn't matter (data is made offline). Cost and licence do.

1. **Qwen3.8-27B with thinking on.** Already measured, free, fits one GPU. Different tokenizer:
   SFT only.
2. **Gemma 4 31B dense, thinking on.** Untested. The only candidate sharing Gemma's tokenizer, so
   it alone allows on-policy per-token distillation. Its outputs are also closest to the student's
   habits (smallest learnability gap).
3. **GLM-5.1 (MIT).** Top open-weight model on blended tool-use rankings. Needs a multi-GPU node (or a
   hosted endpoint) for generation. The "much slower but more accurate" option.
4. **Gemma 26B itself, sampled 8× per situation, grader keeps the passes.** The no-teacher baseline.
   If it gets close, a big teacher isn't worth the cost.
5. **Claude:** as the accuracy ceiling in the teacher test (not kept for training) until legal says otherwise.

## 5. Experiments that decide it (no Thor time; H100s / 5090)

**Step 0: fix the bench first (½ day).**
- A customer who answers "did you mean …?" questions, so asking counts as a pass when a word is
  doubtful.
- **New training job files and episode generators, kept separate from the held-out sets**, so
  training never sees the test.
- More held-out episodes (~600) so a 2–3 point difference is measurable.

**Step 1: teacher test (1–2 days).** Run every candidate on the held-out sets through the same
harness, served by vLLM/SGLang on the H100s. Measure:
- wrong-action rate and episode pass rate;
- pass@8 (how many episodes it ever solves);
- how it asks when unsure;
- cost per 1,000 episodes.

**Step 2: student pilot (the real decision, 2–3 days).** Generate ~2,000 *graded* episodes on the
training job files from the top 2 teachers plus Gemma-self. LoRA-SFT Gemma 26B-A4B on each, plus
one mixed set (teacher + self, per the mix result). Then quantize to NVFP4, rebuild the engine and
run the full Thor bake-off.
- **Pick the data source with the lowest wrong-action rate on the held-out sets, at equal speed.**
- Re-check speed. Fine-tuning can lower the built-in draft head's hit rate, which would cost latency.
  If it drops, retrain the draft head on the same data.

**Step 3: close the rest.** On the student's remaining failures:
- if the winner is Gemma 31B, use on-policy per-token distillation from it;
- otherwise, SCoRe-style correction: the student acts, the teacher fixes its first mistake.

GRPO with the twin grader as reward only if failures remain after that.

## 6. Recommendation now (before the numbers)

- **Most likely winner:** a mix of Gemma 4 31B (same family, same tokenizer, permissive licence)
  and Gemma's own graded runs, then on-policy distillation from the 31B.
- **Fallbacks:** Qwen3.8-27B with thinking on, or GLM-5.1, if the 31B scores clearly lower in step 1.
- **Claude:** only after a legal read. A big cloud model is not clearly better here: the research
  says the student's ability to learn, not the teacher's score, sets the result.
- **Fix speech slips outside training:** give the speech recognizer the item names as hints.

## Sources
- Li et al., *Small Models Struggle to Learn from Strong Reasoners*, ACL Findings 2025 — https://arxiv.org/abs/2502.12143
- Laskar et al., *SFT or RL for Tool-Calling LLM Agents?*, REALM 2026 — https://arxiv.org/pdf/2609.17848
- Lyu et al., *Student-Centered Distillation Narrows the Agentic Gap*, ICML 2026 — https://arxiv.org/pdf/2509.14257
- Thinking Machines, *On-Policy Distillation* — https://thinkingmachines.ai/blog/on-policy-distillation/
- SmartAD, ACL Findings 2026 — https://aclanthology.org/2026.findings-acl.1349.pdf
- SD-ZERO — https://arxiv.org/pdf/2604.12002v2 ; SDPO — https://arxiv.org/html/2601.20802v1 ; daVinci-Agency — https://arxiv.org/pdf/2602.02619
- Cross-tokenizer: DSKD — https://arxiv.org/html/2406.17328v3 ; X-Token — https://arxiv.org/pdf/2605.21699
- Anthropic Commercial Terms — https://www.anthropic.com/legal/commercial-terms
- Gemma 4 under Apache 2.0 — https://opensource.googleblog.com/2026/03/gemma-4-expanding-the-gemmaverse-with-apache-20.html
- Qwen3.8 licences — https://www.eweek.com/news/alibaba-qwen3-8-27b-license-apac-china/ ; https://www.scmp.com/tech/tech-trends/article/3363927/alibaba-adds-commercial-restrictions-open-weight-qwen38-max-ai-model
- GLM-5.1 — https://inferencex.semianalysis.com/model/glm-5-1 ; tool-use ranking — https://benchlm.ai/best/tool-use
