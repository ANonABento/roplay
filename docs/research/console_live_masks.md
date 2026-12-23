# Live masks for the console: options and a recommendation (12-08)

User feedback 12-08 on console v3: "it's not actually all fully live -- the mask is different than the current head
colour and depth". True: the masks, the look's points, the fitted shapes and the item colours on the live points all
come from the newest **look** (one frame, segmented once by SAM 3 on the Thor), while the head colour, the depth, the
joints and the LiDAR are live. This note is the proposal asked for; it does **not** add segmentation on the Thor.

## What the console does now (shipped in the "next" app, no Thor work)

1. **Honest labels.** Every look-derived thing says where it came from and how old it is ("look 14:02:11 · 35 s ago",
   amber after 15 s, red after 60 s), drawn dashed / with a clock; live things carry a pulsing green dot. The masks
   tile draws the masks over the **look's own frame**, with the live head frame beside it. The layer buttons mark
   live / look / rehearsal sources. A "head moved N° since" flag appears when the head or waist joints moved after
   the look (its frame no longer lines up with the live view).
2. **Live projection (Mac).** Each live frame (at most 5 Hz) the look's fitted items are projected into the **live**
   head camera, posed from the live joints (FK + the head calibration), and drawn as dashed outlines over the live
   head image and on the camera's image plane in the 3D world.
3. **"moved?" check (Mac).** Inside each item's projected outline, the live depth (the 320x200 RZ16 stream the views
   already get) is compared with the item's depth range: on the item = *still there*, behind it = *moved?* (the
   camera sees past where it was), in front = *covered* (a hand, the arm). The fitted shape, the legend and the item
   card turn red on *moved?*.

Measured on this Mac (Apple M5, vitest `src/next/project.bench.test.ts`): **0.5-0.6 ms per check** for 6 items on
the 320x200 depth -- 0.3 % of one laptop core at 5 Hz. Thor cost: **none** beyond the depth stream the strip / the
depth layer already ask for.

What it can't do: say what a *new* thing is, follow an item that moved (only flag it), or re-segment the table.

## Options for live masks

Thor numbers are from the 12-05 live looks (`docs/research/vision_run1.md`: SAM 3 torch bf16 on the Thor, one-shot
runs, `look.json` timings) and the 5090 bench (same doc); nothing below was run on the Thor today.

| option | what runs where | Thor GPU | Thor CPU | latency to the page | what you get |
|---|---|---|---|---|---|
| A. SAM 3 re-segment every N s while idle | Thor: the warm eyes worker re-runs encode + masks on a fresh head frame, only when the arm is idle and no look is in flight | ~0.8 s encode + ~0.5 s masks per run (12-05, torch bf16; TensorRT fp16 encode ~1.4x faster on the 5090, not built on the Thor). N = 10 s -> **~13 % of the GPU's time**, in bursts | the eyes worker's pre/post-processing ~0.2-0.5 s per run (estimate) -> ~3-5 % of one core at N = 10 s | N s + ~1.5 s | real masks, at most N s old; new items found; same masks as a look (no 3D fit unless the rest of the look runs: +~2-5 s CPU) |
| B. SAM 3 video tracking (tracker head + memory) at 2-5 Hz | Thor: image encoder every frame + memory attention per object | encoder per frame: 0.8 s on the 12-05 one-shot runs (warm likely 0.3-0.5 s, unmeasured): **2 Hz would take the GPU 60-100 %** next to Edge-LLM (Gemma), STT/TTS. Not viable at the live rate | memory bookkeeping, small | 0.5-1 s | masks that follow each item frame to frame; no new items without re-prompting |
| C. light tracker on the Mac from the look's masks | Mac: per item, template match (NCC) of its mask crop in the live head colour / depth, or flow; seeded by each look, reset at the next | **0** | **0** (the head colour / depth the strip already streams) | one frame | each mask shifted to where its pixels are now (2-D); fails on occlusion, big turns, look-alike items -- a hint, not a segmentation |
| D. (now) live projection + depth check | Mac (shipped) | 0 | 0 | one frame | where items *were*, against the live view; *moved?* / *covered* flags |

C measured here: a plain NCC search (40x40 crop, ±16 px, 320x200 grey) is **5.7 ms per item per frame** in plain
JS; 6 items at 5 Hz ~ 17 % of one laptop core (a coarse-to-fine search or WebGL would cut that 5-10x).

## Recommendation

1. **Keep D as the default** (shipped): it is honest, costs the Thor nothing and already answers the question the
   operator asked on 12-08 ("is that mask still where the thing is?").
2. **Add A, gated and cheap, when the robot day shows it's needed**: the eyes warm worker re-segments a fresh head
   frame **only when** the arm is idle, no look is in flight, the voice loop isn't mid-reply, and D flags an item as
   *moved?* (or every 30 s at most) -- so it runs when something actually changed, not on a timer. The console shows
   the result as a new look (with its own clock), so the labels stay true. Expected cost at one re-segment per 30 s:
   ~4 % of the Thor GPU's time and ~1-2 % of one CPU core, in bursts; measure on the Thor with Gemma loaded before
   turning it on (`scripts/eyes_bench.py --sync`), and build the TensorRT encoder there first (~1.4x).
3. **Skip B** on the Thor at live rates: the per-frame encoder doesn't fit next to the LLM and the voice.
4. **C only if A isn't enough** (e.g. masks should follow a hand-carried item between re-segments): Mac-only, but a
   hint that can be wrong; draw it as "tracked" (its own style) so it never reads as a real mask.
