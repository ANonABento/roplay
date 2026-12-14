# Eyes naming (12-13): a clearer picture for the VLM, SAM 3 on a zoomed crop, far matches, the corner-on superquadric

Desktop (rlwrld-8, RTX 5090) only; nothing touched the robot. Branch `eyes-naming` on g2-runtime d3e4735.
The bar (roadmap, Plan 12-08 / 12-10 item 3): a spoken phrase picks the right item, or asks, or says none, in 9 of 10.

## How it was measured

- `scripts/stage_sweep.py eyes` with SAM 3 (`data/models/sam3-hf`, torch, transformers 5.24) and the VLM the robot
  runs, Gemma 4 26B-A4B, here through ollama (`gemma4:26b`, Q4) with thinking off:
  `--vlm http://127.0.0.1:11434/v1 --vlm-model gemma4:26b --vlm-extra '{"reasoning_effort": "none"}'` (new options;
  ollama's Gemma 4 thinks by default and then answers empty). The robot's Edge-LLM serves NVFP4: numbers can differ.
- Both answer-keyed sets: `items_1130` (30 looks, 183 phrases, the robot 16 cm further back than the demo: a third of
  the keyed items are out of reach) and `capture_1211` (80 looks incl. side looks, 623 phrases, the demo table).
- Ideas were tried first with `scripts/vlm_naming_check.py` (re-asks the VLM only, on the baseline's saved masks;
  new `--vlm-model/--vlm-extra/--view old/--tile/--two-images/--choose-mode`), then confirmed with full sweeps.
- Runs (not in git): `out/stages/{base,basevlm,s1,s2}_<set>`; harness runs `out/vlm_naming/<tag>_<set>.json`.

## Results

| | items_1130 | capture_1211 |
|---|---|---|
| no VLM, baseline | 89 / 183 (49 %) | 521 / 623 (84 %) |
| **VLM (live path), baseline** | **115 / 183 (63 %)** | **589 / 623 (94.5 %)** |
| s1: + VLM picture, far matches, asking words | 113 | 597 (95.8 %) |
| **s2: + SAM 3 on a zoomed crop** | **113 / 183 (62 %)** | **598 / 623 (96.0 %)** |
| fit stage (shape + size, eyes_fit_1212's rules) | 65 / 67 -> 65 / 67 | 185 / 273 -> **191 / 273** |

capture_1211 (the demo table) is over the bar and stays there. items_1130 is not, and these changes don't move it:
what is left there is mostly odd things the VLM can't name at ~25 px and the key's calls about things out of reach
(below).

## What changed (no rule names an item or a scene)

1. **The VLM's picture** (`vlm.py`: `marked`, `closeups`, `view_images`, TAGS_BESIDE, CLOSEUPS, ONE_IMAGE). The
   number tag sat on the object's middle and hid much of a 20-40 px item; now it goes beside it, where it covers no
   object and no other tag. Under the view, in the same image, each numbered object again on its own: cut from the
   head image around its box (2 x its longer side, at least 40 px) and scaled to 224 px, a thin outline just outside
   its pixels. Gemma 4 spends one token per ~48 x 48 px (550 tokens for the 1280-wide view), so a close-up gets ~20
   tokens of its own. Harness on the baseline masks: items 112 -> 116, capture 582 -> 596. One image, not two: the
   robot's endpoint may take one image per request (two images: 120 / 593, the same within noise).
2. **find, out of reach** (`objects.find`, `_far_hits`): every out-of-reach match within TIE of the best comes back
   (two cans out of reach: still "too far", never a pick), and a far match that fits the words clearly better (by
   more than TIE) than anything within reach wins over a weak near lookalike ("the cup": the far cup 0.88 against a
   near sock roll at 0.42). The caller (`eyes_look`) still sees no oid: "I can see it, it is N cm too far".
3. **The asking words** ("pick that up", "grab", "bring me") are no longer sent to SAM 3 as the thing's name.
4. **SAM 3 on a zoomed crop** (`objects._zoom`, `_text_masks`, ZOOM_TEXT; `zoom_text` on the SAM 3 classes). The
   text head saw the 640 x 400 frame squared to 1008 x 1008. It now also reads the crop around the objects (the
   VLM's crop, grown to the frame's shape), encoded once per look on its first phrase; its masks go back into the
   frame and find keeps the better score per object. SAM 3 alone, best score on the wanted item (`out/cropdiag_*`):
   toy mushroom 1 -> 9 of 16 phrases, flashlight 0 -> 12 of 32, white cube 16 -> 18 of 20, and no more answers to
   phrases for absent things (102 / 104 and 13 / 15 both ways). In the full sweep it is +3 / -3 on items_1130 (the
   mushroom found three times; a sock roll 0.80 for "cup" makes a tie, a far "bottle", "colourful cube" now goes to
   the near white cube at 0.36) and +1 on capture (the VLM already named the flashlight there). Fewer phrases fall
   to the VLM on items_1130 (61 -> 51). Cost: one more SAM 3 image encoding per look that names something.
5. **Fit: the superquadric's diagonal veto** (`fit_shape`). The far cube at L03 (5.6 cm, 0.92 m) was a 5.7 x 7.2
   superquadric (2.4 mm against the 5.6 x 5.6 box's 3.2): the mirror completion took the corner-on diagonal for a
   side; it is the 12-12 robot cube's "rounded 64-77 mm shape". A superquadric longer than DIAGONAL (1.15) x the box
   rectangle that holds the points is vetoed, as the cylinder already was. Replay of the baseline masks: capture
   183 -> 189 (cube 49 -> 51, yellow ball 15 -> 18, black sock 4 -> 5; 7 rows better, 1 worse: a yellow ball now a
   4.1 x 2.7 box for a 5.0 x 3.4 superquadric, both off), items_1130 unchanged; the full sweep: 185 -> 191.

## Tried and dropped

| idea | items | capture | why dropped |
|---|---|---|---|
| close-ups 336 px instead of 224 | 116 -> 111 | | no better (more tokens per object, smaller view share) |
| check a "guess" / loose pick on its own close-up, keep "yes" only | 116 -> 106 | 596 -> 552 | rejects right answers |
| the same, drop only "no" | 116 -> 109 | | |
| pick a unique "similar" / "narrower" object | ~ +8 | ~ -15 (absent) | "similar" is the lookalike answer (the can -> the sock) |
| one phrase-primed call (CHOOSE_MODE "one") on the new picture | 116 -> 114 | 596 -> 566 | as on 12-11: lookalikes |
| VLM check of weak (< 0.5) SAM 3 hits | | | 12 right vs 5 wrong among them: at most +3, risks the toy / cube / ball |
| another official VLM: Qwen3.5-27B (ollama) instead of Gemma 4, same picture and prompts | 116 -> 102 | 596 -> 554 | worse on both; Gemma 4 stays (and it is what the robot serves) |

## What is left (s2)

**capture_1211, 25 misses:** the black sock roll (8: SAM 3 never calls it a sock, scores 0.01-0.03; the VLM names
it "a black and white cylinder / spool"); the screw (6, all where it has no mask or is out of reach);
"the can" with no can -> the sock roll (4, the VLM's "might be: a can"); "the mug" -> the paper cup (3, SAM 3 0.41-0.51
and the VLM: "a synonym", the key's call); the L10 paper cup split in two objects, the text mask lands on the piece
without the key's pixel (3); the ping pong ball once.

**items_1130, 70 misses:**
- the key's calls about things out of reach, not the eyes' errors (~28): "absent" phrases answered with the pile by
  the laptop that the key doesn't list (8, true sightings, said "too far"); "the can" with one can in reach and two
  out of reach, where the key wants "ask which" (7) and "the tallest one" meaning a can out of reach (3): the eyes
  answer with what is in reach; "the nearest / leftmost one" -> an unkeyed thing (4); far items whose mask misses
  the key's pixel or are unkeyed (6: the pipe in pieces, a cube from the pile that fits "the cube" better than the near
  white cube). A near + far tie that asks needs the caller to say "one I can reach, one
  too far: which?" (`eyes_look` turns a far hit into "too far"): a voice-flow decision, not made here.
- odd things the VLM can't name at ~25 px (~30): the toy mushroom (9), the sock rolls (10), the pipe (6), the car
  part (4). Gemma 4 names them "a red and white object", "a black rod", "a black strip" and matches the words only
  as "similar" / "narrower", which also catches lookalikes for absent things.
- SAM 3 lookalikes (~6): a sock roll as "cup" (3), "bottle" -> the mushroom, "blue can" -> the teal sock roll.

## Next

- A robot that asks on a weak single match ("I don't see a mushroom; is it the red and white thing?") would turn the
  odd-item misses into questions without handing over lookalikes (vlm_none_1211.md "Open"): a caller change.
- The near + far tie (above), the mug / cup call, and whether "the can" with one in reach should ask: the key's and
  the user's decisions.
- On the robot: the same sweep with Edge-LLM (NVFP4), and the crop's extra SAM 3 encoding timed on the Thor.
