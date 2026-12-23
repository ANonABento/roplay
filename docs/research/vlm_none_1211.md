# The VLM says "none": no lookalike picks for absent things (12-11, P6 of capture_1211.md)

**The problem (capture_1211.md section 2).** find()'s VLM fallback (Gemma 4 26B-A4B; SAM 3's text head finds
nothing -> the VLM picks a number over the set-of-marks image) took naming from 81 to 89 % on the capture's 24 VLM
frames, but it answered absent things with the nearest lookalike: "the can" with no can -> the black sock. For a
pick-by-voice robot, "I don't see a can" is better than the wrong item.

**Short version.**
- **Why it happened:** one call held both the phrase and "say what each object is". The phrase primed the
  looking: asked for "the can", Gemma described the black sock as "a metal can"; asked for "the mug", the paper
  cup was "a ceramic mug". The old prompt's leniency ("a toy, a rolled-up pair of socks, a part from a car can
  look like a plain blob ... pick an object if it could plausibly be what they named") did the rest. Its examples
  are the 11-30 set's items, which is also why it was good on that set. An explicit "present: true/false" in the
  same call (tried first) changed nothing: it still saw "a metal can".
- **The change** (`roplay/perception/eyes/vlm.py`, `choose`; find() and its callers unchanged): (1) say what each
  numbered object is **without the phrase**, once per look (the physics words go on `about` as before; "might be"
  guesses where it can't tell); (2) per phrase, **one word per object** against those names (same / broader /
  narrower / guess / similar / different), and **the code picks**: same or broader, else a "might be" guess, never
  narrower / similar / different; (3) nothing matched: a words-only question (is a typical one soft, how wide
  across in cm): soft or under 3 cm across (under ~10 px in the head camera) gets a **loose look** among the
  objects it couldn't name, with their measured sizes; anything else **isn't there** (`[]`: the robot says so and
  asks).
- **12-11 capture, 24 frames (168 phrases):** naming **149 -> 153 (88.7 -> 91.1 %)**, absent things answered
  **8 -> 5 of 30**, "the can" with no can **3 -> 0**. Present items the VLM handles: 21 -> 22 of 24, wrong single
  picks 2 -> 1. Left: "the mug" -> the paper cup (4, unchanged: Gemma calls them synonyms) and "the apple" -> the
  orange ball (1).
- **11-30 set (held out; the old prompt's examples came from it):** naming **125 -> 119 of 183 (68.3 -> 65.0 %)**:
  absent things answered 4 -> 1 of the 5 that reach the VLM, but present names the VLM must guess 36 -> 27 of 50:
  the dog-toy mushroom and the car part are neither soft nor thin ("would be recognised"), and Gemma can't name
  them without the phrase. A trade: fewer wrong items handed over, more "I don't see it" for odd things.
- **Cost:** a look's first VLM phrase is 2 image calls (names + match), later phrases 1; when nothing matches,
  +1 short text call (once per phrase) and, for soft / thin things, +1 image call. On the Mac, per phrase that
  reaches the VLM: 6.5 s (101 calls for 54 phrases) against 5.1 s for the old single call (harness wall time, the
  look's replay included).
- **Robot:** Edge-LLM runs the same Gemma 4 26B-A4B (NVFP4 there, MLX 4-bit QAT here) through `ChatVlm`, the same
  `choose`: image calls as before, the soft/thin question through `ask_text` (plain text, which Edge-LLM takes).
  The code path is tested against a fake OpenAI-style endpoint. **Measured on the Mac only tonight**: a 4-bit vs
  FP4 model can answer the one-word matches differently. Check: `scripts/vlm_naming_check.py --vlm <Edge-LLM URL>` on the same saved looks
  (on the Thor with the run folders copied over, or from the Mac through an ssh tunnel to its port 18090), ~10 min
  per set; an idle robot only (Edge-LLM is the brain's server too).

## How it was measured

`scripts/vlm_naming_check.py` (new): replays the saved looks of a `stage_sweep.py eyes --vlm` run and asks the VLM
again **only for the phrases that reached it** (SAM 3's text found nothing: find()'s fallback). Every other phrase
keeps the sweep's answer (the VLM doesn't touch it); grading is the sweep's (`grade_eyes.grade`; absent = `want:
none`, pass only with no hits). 5-10 min under the sweep lock, instead of ~35 for the sweep. It uses the masks
saved after all phrases (an object a later phrase promoted is there for earlier ones too): close to, not exactly,
the sweep's view. Fidelity: the old prompt through the harness vs the sweep's own answers (below).

```
E=~/.venvs/roplay-eyes/bin/python
$E scripts/vlm_naming_check.py --run out/stages/capture_1211_vlm --key data/robot/capture_1211/answers.yaml --vlm mlx
$E scripts/vlm_naming_check.py --run out/stages/items_1130_vlmfar2 --key data/robot/items_1130/answers.yaml --vlm mlx
```

Runs: the capture agent's `capture_1211_vlm` (24 frames: L01 x6, L02 x2, two per layout L03-L10) and the 12-09
`items_1130_vlmfar2` (30 frames). Baselines: the sweeps' stored answers (old prompt; `capture_1211` no-VLM run on
the same 24 frames).

## Results

**12-11 capture, 24 frames: 138 phrases naming a present item, 30 absent.**

| | no VLM | old prompt (sweep) | old prompt (harness) | **new (V8, harness)** |
|---|---|---|---|---|
| all phrases | 136 / 168 (81 %) | 149 / 168 (88.7 %) | 147 / 168 (87.5 %) | **153 / 168 (91.1 %)** |
| present items named right | 106 / 138 | 127 / 138 | 127 / 138 | **128 / 138** |
| ... of the 24 that reach the VLM | 0 / 24 | 21 / 24 (2 wrong picks) | 21 / 24 (1 wrong pick) | **22 / 24** (1 wrong pick, 1 ask) |
| absent things answered (wrong) | 0 / 30 | 8 / 30 | 10 / 30 | **5 / 30** |

The harness with the old prompt gives the sweep's own answer on 50 of the 54 phrases that reach the VLM (the
other 4: the masks saved after all phrases, 2 more "mug" answers); compare new to old within one column pair.

Absent things answered, by phrase (of n):

| phrase | n | old prompt | new | what it picked |
|---|---|---|---|---|
| the can | 6 | 3 (the sock x2, the bottle) | **0** | |
| the mug | 7 | 4 (the paper cup) | 4 | the paper cup: "a mug is a synonym for a cup" |
| the apple | 7 | 1 (the orange ball) | 1 | named "small orange sphere" (food), might be "orange, yellow ball, toy"; matched as a guess anyway |
| the banana | 4 | 0 | 0 | |
| the scissors | 6 | 0 | 0 | |

Present items that reach the VLM (SAM 3's text finds nothing):

| phrase | n | old | new | new: how |
|---|---|---|---|---|
| the sock / the black socks | 12 | 11 | 11 | soft -> loose look (without the phrase: "black and white cylinder", might be "a small motor, a battery, a spool"); 1 wrong (the flashlight) |
| the flashlight / the torch | 8 | 8 | 8 | named on sight |
| the screw | 4 | 2 (+2 wrong: a ball, the flashlight) | 3 (+1 ask: the ball or the screw) | thin -> loose look |

**11-30 set, 30 frames (held out), 183 phrases** (55 reach the VLM: 50 present names, 5 absent):

| | old prompt (sweep 12-09) | old prompt (harness) | **new (V8, harness)** |
|---|---|---|---|
| all phrases | 123 / 183 (67.2 %) | 125 / 183 (68.3 %) | **119 / 183 (65.0 %)** |
| present names that reach the VLM | | 36 / 50 | **27 / 50** |
| ... the mushroom toy / the car part | | 10 / 11, 4 / 4 | 5 / 11, 0 / 4 |
| absent things that reach the VLM, answered | 3 | 4 / 5 | **1 / 5** |
| absent, all causes (SAM 3's own hits on unkeyed things too) | 13 / 15 | 14 / 15 | 11 / 15 |

Old-prompt answers to absent things here: "the white cube" -> the mushroom, "the bottle" -> the red can, "the cup" ->
the gold can, "the can" -> the paper cup; new: only the last ("a synonym"). The cost is the names the VLM can't
make without being told: the mushroom (a red-and-white dog toy: "red and white small object", might be "a bean",
"a small stone") and the car part ("dark rectangular object", might be "a black marker") are neither soft nor thin,
so "not there". The old prompt names toys, socks and car parts as its examples: on this set it was in-sample.

## What was tried (capture set, same harness)

| variant | all (of 168) | present (of 138) | absent answered (of 30) | what it showed |
|---|---|---|---|---|
| old prompt (sweep) | 149 | 127 | 8 | |
| V1: "present" field in the one call | stopped after 10 frames | socks lost | can -> sock still | the phrase primes the looking ("Object 2 is a metal can") |
| V2: names without the phrase, then present/ids | 140 | 114 | 4 | can fixed; the decision is lexical: socks never picked |
| V3: + rules (kind, broader not narrower, "hard to recognise") | 138 | 113 | 5 | rules in words aren't followed ("a mug is a type of cup") |
| V4: + one word per object, the code picks | 141 | 116 | 5 | sock: "different" every time |
| V5: + "would you recognise it?" -> loose look | 144 | 126 | 12 | Gemma says nothing is recognisable at 1 m (the can included) |
| V6: same, grounded on the look's own names | 147 | 126 | 9 | still noisy (the can: no in 4 of 6 looks) |
| V7: soft / narrower than 2 cm (facts, the code decides) | 151 | 126 | 5 | the screw: "2.0 cm" -> lost |
| **V8: 3 cm (~10 px), + "similar" class** | **153** | **128** | **5** | the mug stays "same" |

## Open

- **The mug and the paper cup** (4 of the 5): Gemma says "synonym" whatever the class list. Whether that is wrong
  is the key's call (capture_1211.md: "arguably fair"). The robot picks the paper cup for "the mug".
- **Unusual rigid things** (the 11-30 mushroom toy, the car part): neither soft nor thin, not named without the
  phrase -> "not there". The old prompt found them by being told about toys and car parts. A robot that asks
  ("I don't see a mushroom. Is it the red and white thing?") would cover both sides: find() has no single-hit
  confirm today (one hit = pick, 0 or 2+ = ask), so that's a change in the caller, not here.
- **Relations** ("the cup left of the can") go through the same `choose` (DECIDE says an object in the wrong place
  is "different"). Not measured: the sweeps skip relations; `grade_eyes.py --vlm mlx` on items_1130 scores them.
- **On the robot:** the check above with Edge-LLM; and `choose_text` (an endpoint without images) got the same
  "present" field, untested on a model.

Files: `roplay/perception/eyes/vlm.py` (NAMES, DECIDE, HARD, LOOSE; `seen_names`, `_matched`, `recognisable`;
`CHOOSE_MODE = "one"` keeps the single call; `MlxVlm.ask_text`), `tests/test_eyes_vlm_none.py`,
`scripts/vlm_naming_check.py`. Raw answers of every variant: `vlm_naming_check.py --out` JSON (not kept in git).
