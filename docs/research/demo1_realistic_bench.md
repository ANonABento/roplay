# Demo 1 on a realistic twin bench (12-06)

**Twin only.** Nothing touched the robot. Profile cap 0.3 rad/s, gates, margins, the 100 mrad tube, the drop
check's logic and `motion_timing.yaml` are unchanged.

`roplay/orchestrator/three_twin.py` (the "mechanics" bench) is an upper bound: an ideal scripted decider, exact
masks from the twin's segmentation render, no sensor noise on the hardware twin, the same three items, placed
only where the right arm reaches them alone, 10 cm apart. The realistic bench is a second harness next to it,
`roplay/orchestrator/realistic_twin.py`. It runs the same `three_twin.run` (TableLive + RealG2 over a hardware
twin + RehearsedSkills + the eyes' geometry + the drop check, g2-runtime 473dffd with the refusal fixes and
the recovery policy). Only the ideal parts are swapped, through one `realism=` argument. With `realism=None`
(the default) `three_twin` runs exactly as before.

    python -m roplay.orchestrator.realistic_twin --table both --seeds 0 1 2 3 4 5 6 7 8 9 --out <dir>

## What is realistic, and where each number comes from

| part | mechanics bench (`three_twin`) | realistic bench | source of the numbers |
|---|---|---|---|
| (a) depth | the eyes' render: generic random blobs; hardware twin: no noise | + holes on each item's pixels by material: **shiny** (cans) 10.7-42.6 % of the item's pixels, **dark** (black colours) 30 %, **clear** (bottle) 60 %, matte nothing extra; hardware twin's sensor noise on, and the drop check's frame gets the same material holes | shiny: the 3 real can looks (0.107 / 0.255 / 0.426 of the target mask, `out/eyes_score.json`). Matte: the 34 real cube looks average 5 %, which the generic noise already gives. **Dark and clear are not measured** (vendor note "holes on shiny/clear things", `docs/vision_plan.md`): assumptions |
| (a) head pose | exact | `--head-err` rad (1 sigma, pitch and yaw): the frames are rendered from an offset head, the eyes are told the nominal one. **Off in the run below** (no measurement of it) | - |
| (b) masks | exact outlines (segmentation render) | every outline grown / shrunk by 0-2 px and moved by ~1 px; each item missed by a look at 1/42 | 43 labelled real looks (`scripts/eyes_score.py`): items 97.6 % found, centre 2.4 mm mean error (1 px ≈ 2.5 mm at the table) |
| (b) target | always right | per look, 4/43 = 9.3 %: no usable target (the look says it can't see it) | the same 43 looks: 3 "chosen object is no item after tidy", 1 asked. **The wrong item was never chosen** in them, so `--p-wrong-item` is 0 by default (but those looks had 1-2 items on the table, not clutter) |
| (b) SAM 3 | - | **not run**: see below | - |
| (c) items | cube, can, sock roll, same sizes | 3 of 5 kinds (can, bottle, paper cup, cube, sock roll), sizes x0.92-1.08, colours incl. black, + 1-2 clutter items of the other kinds | `tabletop.KINDS` |
| (c) placement | right arm's box, 10 cm apart, each pre-checked reachable, layout pre-checked pickable | x 0.56-0.82, y -0.30..0.22 (both arms), 7 cm apart, not under the robot's resting hands (3 cm), no reach pre-check. Room allows 0-1 clutter items in most scenes (3-4 items in all) | 7 cm: `random_tabletop`'s "room for the fingers". Two first tries were thrown away: at 5 cm apart most picks were refused as "too close"; and without the hand rule a 20 cm bottle stood inside the right hand's start pose |
| (c) bin | the table's recorded bin | x 0.92-1.02, y -0.32..0.00 | 60 recorded scene files of the robot days (x 0.92-1.05, y -0.35..0.01 on the table) |
| (d) decider | ideal script | the same script, plus: each asked word misheard at 12.5 % (heard as another kind's word, given to the decider), each fetch call wrong at 2.3 % (another kind's word) | live STT menu words 87.5 % (`docs/voice_models.md`, Nemotron + boost first pass); Gemma 4 26B-A4B NVFP4 bake-off 97.7 % of calls right (`results/bakeoff/README.md`; fast-food job, not the table job) |
| arm | twin response (first-order-like) | the measured response: dead time + fitted D term per joint (`SimRobot.use_measured_arm_response`, `docs/research/arm_lag_fit.md`) | 11-28 / 11-30 records |
| cap | 0.3 | 0.3 | profile |

**Decider: scripted with measured error rates, not an LLM.** The decider in the demo is Gemma 4 26B-A4B on the
Thor (TensorRT Edge-LLM). The Mac has an MLX copy in its HF cache, but no `mlx_lm` in either venv and no local
server, and a 26B model next to a bench run on a shared 24 GB Mac would break the one-heavy-process rule. So the
script stays (it fetches each ordered item, a failed one after the others), and the errors are injected at the
measured rates. The bench can't show how the LLM recovers from a mishear (a person would correct it; nothing here does).

**Perception: measured confusion, not SAM 3 on twin renders.** MLX SAM 3 runs offline on this Mac (the eyes
venv, `~/.venvs/roplay-eyes`). But the twin's renders are flat-shaded primitives, and SAM 3 on them answers a
different question (how SAM 3 sees MuJoCo boxes, not real items). The real numbers are already measured on 43
real looks, so the bench draws from them. Running SAM 3 on twin renders is a sim-to-real question on its own.

## Results: 20 scenes at 0.3 rad/s

cube_right 0-9 and demo_table 0-9 (each its own scene: items, places, bin), mode `after`, `--fetches 1`, the default
(fitted) grip contact, g2-runtime 473dffd. Optimistic numbers: `demo1_refusals.md` on the same code (its 10 kept
scenes).

| bench | scenes | 3 in a row | asked items in the bin | false "in the bin" | wrong items put in the bin | safety stops | tube max (mrad) |
|---|---|---|---|---|---|---|---|
| mechanics (`three_twin`, 473dffd) | 10 | **8/10** | **28/30** (93 %) | 0 | 0 | 0 | 9.5 |
| **realistic** | 20 | **0/20** | **15/60** (25 %) | 0 | 1 | 0 | 12.9 |
| realistic scenes + sensors + arm, no perception / decider errors (`--scene-only`) | 20 | 1/20 | 23/60 (38 %) | 0 | 0 | 0 | 74.3 (one run; median 9.7) |

### Why asked-for items didn't go in (realistic, 45 items)

Each missing item gets one class, from the last failed fetch of it (`realistic_twin.grade`):

| class | items | what it was |
|---|---|---|
| reach / planning | 28 | "can't find a way to reach it" 22 times (IK misses on every arm and grip family tried), "too close to the bin" 6 |
| decider | 10 | the item word was misheard (never in the order) or a wrong fetch took its place |
| grip | 4 | every grip that reached slipped in the rehearsal ("it slipped when I practised it first") |
| perception | 2 | the look found no usable target (the injected 9.3 %) |
| drop | 0 | (one drop check saw an item land on the table, not the bin: a wrong item, counted under decider) |
| other | 1 | "the fingers stopped 8 mm wider than the pads" on a pick (a grip/width check) |

Across *every* rehearsal of the failed items (all arms and grip families the recovery policy tried), the refusals
were: no IK reach 45, slipped 27, too close (clearance) 26, space the eyes didn't see 7. So grip slips are behind
many more refusals than the 4 items where slipping was the last word: the reach failures are often "the grips that
reach slip, the grips that hold don't reach".

Injected errors over the 20 runs: 11 misheard words (18 % of 60: the draw ran above the 12.5 % rate), 8 looks with no
usable target, 23 items missing from a look, 0 wrong fetch calls.

What did not get worse:
- **No false "in the bin"** (0). The drop check saw the one item that landed on the table.
- **No safety stops, no violations** in either run, with the hardware twin answering like the measured arm (dead
  time + lower D term). Peak commanded 0.285 rad/s, measured 0.29. The tube compares *commands* with the rehearsal,
  so its max (12.9 mrad realistic, 9.5 mechanics) is a planning number, not the arm's lag. In the ablation one run
  (demo_table 8) commanded 74 mrad from the nearest rehearsed pose without a stop: close to the 100 mrad tube, worth
  a look (not investigated here).

Where items failed (y, robot frame; + is the robot's left): reach failures 5 at y < -0.10, 7 at -0.10..0.05, 16 at
y > 0.05; items that went in 1 / 7 / 7. Passing rehearsals: 12 with the left arm, 5 with the right. The mechanics
bench only ever places items where the right arm reaches them alone (y -0.26..0.16, each pre-checked); here the
items spread over both arms' box, and the middle and left need the left arm's retry, which then also has to reach
the bin on the right.

## Which part costs what

| | 3 in a row | asked in the bin | reach / planning | grip | decider | perception | other |
|---|---|---|---|---|---|---|---|
| mechanics bench (10 scenes, 30 items) | 8/10 | 28/30 | 1 | 1 | 0 | 0 | 0 |
| realistic scenes + sensors + arm only (20 scenes, 60 items) | 1/20 | 23/60 | 30 | 5 | - | - | 2 |
| + measured perception and decider errors (the realistic bench) | 0/20 | 15/60 | 28 | 4 | 10 | 2 | 1 |

- **The scenes cost the most:** from 93 % to 38 % of the items, with no perception or decider error at all. Varied
  kinds and sizes, items anywhere in either arm's box (no pre-check), 7 cm apart, and a moved bin: 30 of the 37
  missing items are reach / planning refusals in the rehearsal (the arm never moves). The mechanics bench's scene
  generator throws away every layout the right arm can't do; that filter is most of its 8/10.
- **The measured errors cost the rest** (38 % -> 25 %): mostly the decider (misheard words, 18 % drawn over 60
  words: above the 12.5 % rate by chance), then perception (8 looks with no target, 23 items missing from a look).
  They hit one item each, but one lost item is enough to break three in a row.
- Neither run put a false "in the bin": every claimed item was there (the drop check also caught one item on the table).

Per kind, asked items that went in (realistic / ablation): bottle 8/13 / 9/13, sock roll 5/9 / 7/9, cube 1/16 /
4/16, can 0/9 / 2/9, paper cup 1/13 / 1/13. The cube (5.5 cm catalogue size here, not the 7.5 cm robot-day cube) and
the can mostly fail on grips that slip in the rehearsal or don't reach; the paper cup (8 cm across) on reach. The can
carries the shiny-material holes: the eyes measured it 1-2 mm thin in radius and ~5 mm short; the bottle (clear) 5-8
mm thin; whether that drives the can's slips needs its own run (holes off), not done here.

Where (robot frame, + y is the robot's left): items that failed on reach, ablation: 4 at y < -0.10, 5 at -0.10..0.05,
21 at y > 0.05 (realistic: 5 / 7 / 16). Passing rehearsals: 17 left arm, 8 right (realistic 12 / 5). The left half
of the box is where the right arm can't go and the left arm must, and then it must also reach the bin on the right.

## What this means for demo 1

- The 8/10 is the right number for "can the pipeline do three in a row on a layout it can do". It is not the
  number for a table someone sets up freely: there, with the same code, about 1 item in 3 goes in.
- The biggest lever is **reach**, not perception or the decider: where items may stand (or telling the person
  where to put them: the right half, 10 cm apart), the bin's place, and the left arm's way to the bin. The
  recovery policy's "other arm" retry exists, but the left arm's passes are mostly in the left half.
- Second: the decider and STT. At the measured 12.5 % per item word, three words in a request lose one about a
  third of the time. A spoken confirmation of the order ("bottle, sock roll and cube?") before fetching would catch
  most of it; the scripted bench can't show that.
- Perception at the measured rates costs little here (2 items).

## Limits

- No LLM: the decider's recovery from a mishear (a person correcting it) isn't modelled; that makes the decider
  row pessimistic. The 2.3 % wrong-call rate is from the fast-food job.
- No SAM 3: the 9.3 % / 2.4 % / mask-pixel errors are drawn from the real looks' statistics, which had 1-2 items
  on the table; wrong-item choice among clutter is unmeasured (0 here).
- Dark and clear depth holes are assumed, not measured. Head-pose error was off.
- 20 scenes is few; the planner varies run to run (cube_right 2: 2 items in the realistic run, 0 in the ablation
  with the same scene). Read the differences between rows as large effects only.
- The measured arm response is fitted at small amplitude; the bench runs at 0.3 rad/s, inside the fit's range.
- Optimistic numbers are from `demo1_refusals.md` (10 kept scenes, the coordinator's 8/10, 28/30), not re-run here.

Results (per run JSON with receipts, rehearsals, injected events): kept outside the repo; rerun with the command at
the top (`--scene-only` for the ablation, `--regrade` to grade saved runs again).
