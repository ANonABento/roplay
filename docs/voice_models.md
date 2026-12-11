# Voice models on the G2 (Jetson Thor)

Measured on the robot on 2026-11-28, with the live voice loop running alongside. Scripts:
`roplay/runtime/g2/voice/bench/` (`stt_bench.py`, `tts_bench.py`, `setup_qwentts.sh`). Results,
samples and test weights live on the robot in `/data/roplay/bench` (~35 GB, outside the repo).

## Summary

| | Live now | Best measured | Change |
|---|---|---|---|
| Speech-to-text | Nemotron streaming 0.6B, 11.8% word errors | Whisper turbo + menu prompt, 5.5% (+~100 ms) | add as a second pass on finished sentences |
| Text-to-speech | Kokoro 82M, ~100 ms to first audio | Qwen3-TTS 1.7B voice design, 8-bit, ~250 ms, RTF 0.40 | candidate main voice; Kokoro stays as fallback |

## Speech-to-text

Test set: 35 real turns recorded by the live loop through the head mics (beamformed, 0.5–2.4 s
each, one speaker, some spoken over the robot). The answer key (`bench/refs.json`) is the test
script plus agreement between models on unclear clips; 5 unclear clips are left out. "Menu words"
is the share of coke / cola / combo / drinks / burgers / menu / two / wait / stop heard correctly.

| Model | Word errors | Menu words | Median delay after end of speech |
|---|---|---|---|
| Nemotron streaming EN 0.6B (live) | 11.8% | 75% | 142 ms |
| Parakeet TDT 0.6B v3 | 10.9% | 71% | 82 ms |
| Rumble-2-Flash | 10.9% | 75% | 135 ms |
| Qwen3-ASR 0.6B (+ menu) | 10.9% (9.1%) | 71% (82%) | 277 ms |
| Whisper large-v3 turbo | 9.1% | 79% | 234 ms |
| **Whisper turbo + menu prompt** | **5.5%** | 86% | 248 ms |
| Qwen3-ASR 1.7B | 5.5% | 82% | 427 ms |
| Qwen3-ASR 1.7B + menu | 22.7% (≈4% without one prompt echo) | **93%** | 389 ms |

- Clips spoken *over* the robot come out garbled in every model: that is echo residue, not the model.
  The front-end comparison (2026-11-28, [g2_robot.md](g2_robot.md#our-audio-front-end-and-barge-in-2026-11-28))
  confirms it: best WER over the robot is 75% (our linear canceller); DTLN-aec output is 100%.
- Clean clips Nemotron misheard ("gifts" for drinks, "cop"/"code" for Coke, "colour" for cola),
  Whisper and Qwen mostly got right: short product words are Nemotron's weak spot.
- Whisper with a prompt can loop ("wait, wait, wait..."): cap `max_new_tokens` and set
  `no_repeat_ngram_size`. Qwen3-ASR with context once returned the context itself: drop any
  transcript that equals the prompt.
- Nemotron 3.5 (multilingual) returned nothing through our streaming wrapper: it needs language-ID
  prompting, and NVIDIA recommends the English-only model (ours) for English.

### Boosting and the re-check (2026-11-29, Mac CPU, same 28 turns)

The Mac numbers run higher than the Thor's (Nemotron 28.7% WER here vs 11.8% on the Thor, same
clips; the CPU path returns some short turns empty), so compare rows, not with the table above.

| Setup | Word errors | Menu words | Turns re-checked |
|---|---|---|---|
| Nemotron (live) | 28.7% | 76% | - |
| + phrase boosting, role hotwords (alpha 1) | 25.3% | 88% | - |
| **+ phrase boosting (alpha 2, context score 2)** | 24-25% | **96%** | - |
| + Whisper + prompt, selective (over the robot / empty / near miss) | 24.1% | 96% | 2/28 |
| + Whisper + prompt on short turns too | 23.0% | 92% | 17/28 |
| + Whisper + prompt on every turn | 20.7% | 92% | 28/28 (+~250 ms each) |

- Boosting (NeMo, decode time, no retraining) fixed coke/cola: `configs/roles/<role>.yaml`
  `hotwords` boost Nemotron. Too strong inserts words ("Just Coke burger").
- The re-check (`roplay.voice.recheck`) runs Whisper turbo prompted with the hotwords and the
  robot's last reply (it carries any item the LLM named) only on turns said over the robot,
  turns Nemotron returned empty ("No."), and near misses of a hotword ("cop" ~ coke). Re-checking
  short turns broke as many as it fixed ("Coca-Cola" -> "Coke-Cola", "Two." -> "That's two.").
- Nemotron 3.5 streaming: multilingual with a language prompt; NVIDIA recommends the English
  model for English. Nemotron 3.5 Transcribe is 30B (A4B): too big for a second pass here.
- Next accuracy step: a one-off fine-tune on this robot's acoustics, from saved turns plus
  synthetic speech mixed with recorded noise.

## Text-to-speech

Four counter lines per voice, warm runs. *First audio* is time to the first streamed chunk (for
whole-line engines, the whole line). *RTF* = generation time / audio length; under 1 is faster
than real time, which streaming playback needs.

| Engine | First audio | RTF | Live? |
|---|---|---|---|
| Kokoro 82M (live) | 90–130 ms | 0.02 | yes |
| Soprano 1.1 80M | 179 ms | 0.45 | yes, one voice |
| **Qwen3-TTS 1.7B voice design, qwentts.cpp 8-bit** | **250–260 ms** | **0.40** | **yes** |
| Qwen3-TTS 1.7B voice design, qwentts.cpp 4-bit | 210–220 ms | 0.33 | yes |
| Qwen3-TTS 0.6B built-in voices, qwentts.cpp 8-bit | 200–220 ms | 0.32 | yes |
| Qwen3-TTS 1.7B voice design, faster-qwen3-tts (PyTorch + CUDA graphs) | ~435 ms | 1.15 | no, slower than real time |
| Qwen3-TTS 0.6B cloning a designed voice, PyTorch + CUDA graphs | ~390 ms | 1.0 | borderline |
| OmniVoice | 1.1–1.4 s | 0.3–0.4 | whole line only |
| Chatterbox Turbo (clone) | ~2 s | 0.6 | whole line only |
| Pocket TTS (CPU) | ~450 ms | 1.8 | no |
| Qwen3-TTS 1.7B, reference code (`qwen-tts`, bf16) | 7–12 s | 2.1–2.3 | no |

Excluded: VibeVoice and Reverb (non-commercial licences). Chatterbox ran with its audio watermark
stubbed out for the test only (its native part did not build); a deployment keeps the watermark.
Pocket TTS voice cloning needs its Hugging Face terms accepted; without them only its 8 preset
voices load.

By ear: Qwen3 1.7B sounds best. 8-bit is clearly better than 4-bit for natural voices, but 4-bit
suited the "synthetic AI" character: quality is a per-persona choice, not a global one.

### Locked voices and cached openers (2026-11-29)

VoiceDesign draws a new speaker on every generation, and the loop generates sentence by
sentence. TitaNet speaker verification over 6 lines per persona (same speaker usually > 0.6,
rookie vs burnout 0.08):

| | rookie | burnout |
|---|---|---|
| VoiceDesign, reply to reply | 0.28 (min 0.18) | 0.41 (min 0.12) |
| Cloned from one clip, 1.7B Base (speaker embedding only) | 0.54 | 0.63 |
| **Cloned, ICL (embedding + the clip's codes and transcript)** | **0.57** | **0.70** |

Same speed on the same machine (Mac Metal, first audio): VoiceDesign 631 ms, clone ICL 633 ms.
`python -m roplay.voice.voice_lock <persona> --candidates N` renders candidates;
`--pick <wav>` saves `configs/voices/refs/<persona>.{spk,rvq,txt}`; a persona's `qwen3.clone`
then speaks through the sidecar's clone mode (only when the files exist, else its design).
Refs picked by ear (2026-11-29): rookie, burnout and synthetic (4-bit design) from the clips on
the earlier TTS comparison page (Thor, "Hi there! Welcome in..."), hothead from a new candidate.
Why some candidates sounded worse: same design text, same sampling (temperature 0.9, top-k 50)
and the same qwentts.cpp engine as on the Thor -- every generation simply draws a new speaker,
and a short lively greeting brings out more character than a long list-like line. Make more
candidates (8+) with a short natural line and pick by ear.

Openers ("Sure!", "Okay,", "Got it!" ...) are rendered once per locked voice, kept in
`$ROPLAY_DATA/openers`, and played at once when a reply starts with one; the rest is generated
while they play. Not for designed voices (the opener would be another speaker).

### Accent, other-language words and sounds per persona (2026-12-12)

`scripts/voice/tts_persona_bench.py <persona>` renders a fixed set of lines (plain English for the
accent, English with Spanish words, whole Spanish sentences, slang, sound spellings alone and before
a sentence, emotion) through each engine at the robot's sizes (VoiceDesign seeds, a clone of each
`voice_lock` candidate, Kokoro voices with Spanish or English phonemes) after the robot's own text
steps (`speakable`, one generation per sentence), and writes
`~/roplay_data/tts_bench/<persona>/index.html` (lines x engines, a player per clip). Each clip is
round-tripped through the robot's Whisper: words heard back, a "fit" (Whisper's confidence in the
line read as English: native ~0.9, a heavy accent ~0.4-0.5) and a verdict per sound spelling.
Rough checks, not listening.

First run, `mateo` (a Mexican persona, 12-12), on the Mac: Qwen3's accent is light by these numbers
(fit 0.81-0.90 vs 0.89-0.90 for native Kokoro); no design text and not the Spanish language tag
made it thicker. Spanish words and whole Spanish sentences come through. On a clone, "Hmm", "Mmm",
"Mmm-hmm", "Uh…", "Eh?", "Ay", "Uff", "Ahh…" and "Haha" are sounds; "*sighs*" / "(sighs)" are read
out as "sighs" and "Jaja" as other words. VoiceDesign does better there (a laugh on "Jaja", a
wordless sigh on "(sighs)"), but a locked voice is a clone. Kokoro with Spanish phonemes is the
only thick accent and drops words (50-85 %); it spells "Hmm" out as letters.

## How Qwen3-TTS went from 7–12 s to 250 ms

Qwen3-TTS is two autoregressive transformers (a 28-layer "talker" and a 5-layer code predictor)
that emit 12 audio frames per second, plus a codec that turns frames into a waveform. Each frame is
a long chain of small GPU steps, so the reference code spends most of its time on Python and kernel
launches, not on maths. Three changes, in order of effect:

1. **A native runtime instead of PyTorch** ([qwentts.cpp](https://github.com/ServeurpersoCom/qwentts.cpp),
   GGML, via [faster-qwen3-tts](https://github.com/andimarafioti/faster-qwen3-tts)): the whole decode
   step runs in C++/CUDA with fused kernels and graph replay, no Python per frame, and it streams
   audio every few frames instead of returning the whole line.
2. **Compiled for the Thor's GPU** (sm_110): the published wheels have no Thor kernels, so we build
   from source with CUDA 13 and the shared CUDA runtime (`setup_qwentts.sh`).
3. **8-bit weights**: decode is limited by memory bandwidth (the Thor has ~270 GB/s), and 8-bit
   halves the bytes read per step. 4-bit was only another ~15% faster: most of the gain is 1 and 2,
   not quantization.

The PyTorch route (faster-qwen3-tts with CUDA graphs) alone reached ~435 ms but stayed slower than
real time on the Thor. Stopping the live voice loop did not change it, and the GPU runs at max
clocks (MAXN), so it was not contention.

## Is 250 ms fast enough?

End of the customer's speech to the robot's first sound today (Kokoro): ~0.5–0.7 s =
STT final (~150 ms) + LLM first phrase (~150–300 ms) + TTS first chunk (~100 ms) + HAL (~120 ms).
Qwen3 adds ~150 ms, about 0.65–0.85 s: inside the 0.8–1.2 s range voice agents feel natural at,
but every 100 ms is felt.

Measured floor: chunk size does not move it (250–290 ms for 1, 2 or 4 frames per chunk), and
"Sure!" takes ~300 ms. The cost is per request (prefill of the voice description and text, first
frame, first codec decode), so the next savings attack that:

| Idea | Expected effect | Effort |
|---|---|---|
| Cache common openers ("Sure!", "Got it!", "Hi there!") as audio per voice | 0 ms for those first phrases (~150–300 ms saved on most replies) | small |
| Lock the voice: design once, then speak with the Base model cloning that clip, speaker prompt pre-encoded | steady voice across lines; prompt prefill paid once | small–medium |
| Reuse the prefix KV cache (voice description is identical every call) | cut most of the prefill | needs runtime support |
| Give TTS its own CUDA stream / priority over the LLM | protects TTS from LLM bursts | small |
| Distill the chosen voice into Qwen 0.6B or Pocket TTS | ~200 ms → lower, same voice | a day of GPU time |

Voice design regenerates the voice from the description on every call, so a persona can drift
between lines. For production use design → clone (above).

## Generalising to new use cases

Three layers, so a new demo is configuration, not training:

| Layer | Changes when | How |
|---|---|---|
| Robot acoustics (fan, mics, echo) | new robot hardware | one STT fine-tune, shared by every demo |
| Vocabulary (menu, products, names) | each use case | word list in config: Nemotron word boosting, Whisper/Qwen prompt |
| Persona voice | each character | a voice description (or licensed reference clip) and quant in config; rendered once and cached |

A `roplay voice build <usecase>` step would render each persona's reference clip and cached openers,
make a small synthetic test set from the vocabulary, and run `stt_bench.py` / `tts_bench.py` as a
regression check. No voice copies a real person or character: designs are original descriptions.

## Reproduce

```bash
# on the Thor
bash roplay/runtime/g2/voice/bench/setup_qwentts.sh            # overlay env + sm_110 build + GGUF
source /data/roplay/bench/env6/bin/activate
PYTHONPATH=~/roplay_src python roplay/runtime/g2/voice/bench/tts_bench.py gg17design-Q8_0
# STT (needs the saved turns in /data/roplay/turns that refs.json labels)
PYTHONPATH=~/roplay_src python roplay/runtime/g2/voice/bench/stt_bench.py nemotron whisper+menu
```

Model downloads from the robot run at ~2 MB/s; download on a laptop (~30 MB/s) and rsync to the
robot's Hugging Face cache instead. Copy dereferenced snapshots (`rsync --copy-links`): the
newer `hf` client nests large files behind symlinks that break when copied as-is.

## 2026-11-30: re-check bake-off, load, and what's next

**Re-check (second pass on flagged turns)**, 26 labelled 11-28 turns, every model given the live
39-word list (`bench`-style script on the robot: `/data/roplay/bench/stt_recheck.py`):

| Model | Word errors | Menu words | Median time | Verdict |
|---|---|---|---|---|
| Whisper large-v3-turbo + word prompt | 6.6% | 87.5% | 185 ms | **kept** |
| Qwen3-ASR 1.7B + word context | 7.9% | 83.3% | 247 ms | out: says its context back ("Stop. Wait. Hold on.") on echo turns |
| Parakeet-unified-en 0.6B + boost | 10.5% | 79.2% | 92 ms | out: no extra model for voice |
| Granite Speech 5.0 2B + keywords | 17.1% | 79.2% | 185 ms | out |
| (Nemotron streaming + boost, first pass) | 11.8% | 87.5% | 107 ms | live |

Whisper's weak spot is making up text over noise ("Thank you." x5 on the 24 live turns Nemotron
heard nothing in): those turns are now dropped (`recheck.keep_streamed`).

**Load on the Thor** (15 turns end to end, back to back): voice is ~5% of a core talking, ~1% idle;
GPU 71% mean / 97% peak while talking, 1% idle (LLM tokens + TTS at 0.38 GPU-s per spoken second).
GPU memory: voice loop 4.6 GB, TTS 3.5 GB (clone model only), LLM 3.2 GB. All our processes share
cpus 11-13 with `gdk_service` and vendor services (already 40-50% busy), so voice runs at nice 5.

**TTS 0.6B vs 1.7B clone** (by ear at the robot): 0.6B is "80-90% as good", 0.30 vs 0.38 GPU-s per
spoken second, ~1 GB less, no dropped words. Staying on 1.7B; to be a click-to-swap in the console.

**Live 11-30 (25 turns, `[voice] lag` line):** clean turns feel 0.74-1.0 s = board silence 224 ms +
STT 140-190 + LLM first phrase 250-520 (biggest) + TTS ~0 (cached openers) + end-of-turn check and
link 110-150. Turns over the robot felt 2-2.5 s: the Whisper re-check took 0.6-1.5 s next to the
TTS and fixed nothing (3 broken, one a Russian subtitle credit) -> no re-check for "over the robot"
alone, STT forced to English, other-script text dropped.

**Roadmap (updated 11-30)**

Now (voice, no dependencies):
1. Phrase cache: common whole lines per persona rendered once, played with no GPU (covers the
   0.7-1.1 s TTS stalls on uncached lines); plus rule-picked non-committal fillers ("Mm-hm.",
   "One sec.") while the decider thinks -- never "Sure!".
2. Short words over the robot: cancel the reply only for a stop word or 2+ real words
   ("Where" -> "Clear." cancelled a reply).
3. Keep more than one previous `live.log` (a restart rotated away a session's turns).
4. Find the 1.7-2.6 s "other" on turns queued behind a reply being cancelled.

With the brain (decider integration):
5. Streaming decider: reply text to TTS as it arrives, tool call collected at the end; the reply cap
   applies to the spoken part only. Talker = the no-LLM filler layer; a separate small talker model
   only if a big decider's first phrase is still too slow.
6. Prompt caching: fixed prefix (persona, tools, rules), only new lines read per turn.
7. Menu from the word lists into the prompt (the LLM invents items and prices today) and the
   recognizer misses seen live ("Coke" -> "I'll call" / "October", "menu" -> "medium" / "money").

With the console UI:
8. Live per-turn lag bars, word-list chips, TTS 1.7B / 0.6B click-to-swap (0.6B refs in
   /data/roplay/refs06), persona and volume.
9. Remote PAUSE / STOP with a dead-man heartbeat: one motion gate checked by every motion loop
   (Servo stream + base cancel_task); needs the motion code's owners.

Later / optional:
10. Smart Turn on the voice board (frees the Thor's shared cores 11-13); Whisper in 8-bit (~0.8 GB).
11. Boot services for the board front-end and TTS sidecar; speaker lead-in (LEAD_S) tuning.

## 2026-12-01: brain wired to the voice, where Gemma's first words go

**Wired:** `run.py loop --brain tools` answers with the robot's `Brain` (decider = Gemma 4 26B-A4B
NVFP4 on Edge-LLM :18090) through `roplay.voice.brain_link.BrainVoice`: speech from every step of
the turn streams to `clauses()` -> TTS with barge-in as before; a barge-in cancels the reply being
written and any tool after it, and the history keeps only what was heard. The robot backend is the
bake-off's instant `BenchSkills` (`stub_brain`) until the robot's skills plug in (same `Skills`
protocol). `--brain llm` (chat-only LLM on :18080) still exists; with `tools` there is one LLM.

**Measured on the Thor** (Gemma, chain-6 MTP draft, MAXN, real Brain prompts of ~1.0-1.9k tokens):
- A decode step is ~125 ms and yields ~2.5 tokens (~20 tok/s), even for a 16-token prompt: the
  speed of this model + draft, not prefill. First token ~160 ms; prefix cache hits (896/1016 tokens
  cached) save only ~90 ms.
- Gemma writes an empty thinking block (`<|channel>thought\n<channel|>`) before most replies even
  though the chat template already appends one with thinking off: ~1 step (~130 ms) on tool-only
  replies. Banning the two tokens with `logit_bias` is **rejected**: main bake-off episodes 89% ->
  59%, token-cap hits 3 -> 12, first words p90 0.72 -> 3.99 s. Edge-LLM refuses assistant prefill
  (`continue_final_message`).
- Through the link (27 turns, 3 personas, first piece handed to the TTS): median 0.93 s / p90 1.99 s
  from the final transcript; **with the request started 250 ms earlier (prefetch) 0.47 / 1.42 s**.
  The p90 is turns whose first decision is a tool with no speech (the filler covers them).
- First-piece rule: cutting at any comma (not only past 12 chars) would save ~100 ms median, only
  on uncached words ("Finally,"); cached openers ("Oh,") already split off. Not changed: a by-ear call.

**Latency changes:**
- History windows jump instead of sliding (`loop.stable_start`): the sliding window changed the
  prompt right after the system prompt every turn once the conversation outgrew it (voice brain
  from turn 7, Brain after 24 messages), defeating the server's prefix cache.
- Speculative start: each end-of-turn check (250 ms quiet) also finishes a *copy* of the Nemotron
  session (`StreamSession.fork`, side thread) -- the live partial trails the audio by the ~0.56 s
  lookahead and usually lacks the last word -- and `PrefetchDecider` starts the brain's first
  request on it; taken over if the final has the same words, cancelled otherwise. Nothing is said
  or done on a guess. Log: `[voice] peek`, `[voice] brain ... (prefetch hit, started N ms early)`.
- Filler bridge (`--filler-after`, default 1.5 s after the end of speech and at least 0.9 s after the
  transcript): a cached non-committal line ("Mm-hm.", "One sec.", persona `qwen3.fillers`), only when
  the brain has written no words yet, at most one per 15 s, never one of the last two. Until then the
  eyes' "thinking" covers the wait. A first piece that is only an interjection ("Oh!") runs on into
  the next clause; after a filler the reply's leading interjection is dropped. (Until 12-02 it was
  0.8 s and waited for reply *audio*: it played on 9 of 9 turns, often as "Mm-hm!... Oh!... <answer>",
  which sounded canned. Replayed on those turns, the new rule plays 1 in 9.)
- Eyes go to "thinking" at the first end-of-turn check (`FaceLink.heard`), back to listening if
  the voice returns; the same moment is where a motion "I heard you" cue (nod) would hang.

**Not yet measured live with audio:** the whole loop on the robot (peek hit rate, felt lag with
`--brain tools`). Run: `edgellm_llm.sh start Gemma-4-26B-A4B-NVFP4 '{"method":"mtp","model":
"/data/roplay/edgellm/models/gemma-4-26B-A4B-it-assistant"}'`, then `run.py loop --brain tools
--tts qwen3fast --persona hothead` and read the `[voice] lag` / `peek` / `brain` lines.
