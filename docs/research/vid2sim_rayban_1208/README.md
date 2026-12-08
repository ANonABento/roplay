# Ray-Ban clips -> task specs: first real-data pass (2026-12-08)

8 egocentric Meta Ray-Ban clips of the user clearing the demo table into the grey tub (white cube, red can, paper
cup, sock rolls, cans, Rubik's cube, marker, basket, mushroom toy; random item and tub placement; "did whatever").
The question: run the video -> task pipeline on real glasses data for the first time and say honestly what works.
The principle is unchanged (`docs/research/vid2sim.md`, "Ray-Ban option 1"): the video gives the **what** (items,
order, which hand, where it went, timing, which side the hand came from); the gripper's **how** comes from the twin
search and robot data.

**Privacy.** Everything ran on this Mac with local models. No frame, audio or transcript left the machine. Raw clips
and all derived data stay in `~/roplay_data/rayban_1208/` and `~/roplay_data/rayban_1208/out/`. The repo only gets
the small task specs, the summary, the hand labels and three downscaled contact sheets.

## Headline

- **Works**: which items were picked, in which order, by which hand, and that they went into the tub.
  29 / 35 picks found (grasp within 1 s of my label, median 0.2 s off), 28 / 29 with the right hand, 6 false picks
  (3 of them in the one clip where the head left the table). One `tasks.Take` spec per clip.
- **Weak**: release time (16 / 29 within 1 s), item names for sock rolls (0 / 9; rigid items 18 / 20), reach
  duration (the hand is seen only mid-reach).
- **Didn't work**: speech. The audio is very quiet and holds no intelligible words; Whisper only hallucinated, so no
  item names or times came from narration.
- **Not attempted**: 3-D. No licence-OK depth model on the Mac, so approach, palm and timing are 2-D / camera-frame
  priors, and no SkillPackage grasp drafts were made.
- **Cost**: 1-8 min per clip (4-8 min for the 9-16 s clips) on the shared Mac, 94 % of it SAM 3 (~25 s of compute per second of video at 5 fps).


## What ran

`scripts/vid2sim/rayban_pass.py` (one subcommand per stage, each in the interpreter that has its model) and
`roplay/vid2sim/rayban.py` (the event logic, numpy + OpenCV, no models; tests `tests/test_vid2sim_rayban.py`).

| stage | what | model / tool (licence) | where |
|---|---|---|---|
| decode | HEVC Main10, HLG bt2020 -> SDR: `zscale` to linear, bt709 primaries, `tonemap=hable`, bt709; 10 fps, 768 px wide (portrait 768x1032); audio -> 16 kHz mono | ffmpeg 9.0.2 (`~/bin/ffmpeg`) | Mac |
| speech | high-pass + dynamic normalisation, then word-timed transcript; segments kept only if confident, not a repeat and not one of Whisper's stock lines on silence | Whisper large-v3-turbo on MLX (`mlx-whisper`, MIT; weights already cached) | Mac |
| hands | 21 image joints + 21 metric "world" joints + handedness per frame, video mode | MediaPipe HandLandmarker (Apache-2.0; `hand_landmarker.task` copied from `~/howtorobot/assets`) in a new venv `~/.venvs/roplay-rayban` | Mac |
| items + tub | SAM 3 text prompts at 5 fps: `object` + `grey tub` every frame, plus the 2 item names that found most items on frame 0; all names (can, cup, white cube, rubik's cube, sock, marker, basket, toy, bottle) every 1 s | SAM 3 8-bit on MLX (the eyes stack's `MlxSam3`, `~/.venvs/roplay-eyes`) | Mac |
| camera | table-plane homography between frames (LK corners, hands masked, RANSAC), chained to frame 0 = "table coords" | OpenCV | Mac |
| events | rest spots -> pick (spot empties after a hand was on it) -> release (item shows up in the tub where that hand was; else the hand's slowest frame over the tub) -> phases, approach, palm, aperture, head | `roplay/vid2sim/rayban.py` | Mac |
| spec | one `Take` per clip in the `roplay/vid2sim/tasks.py` format (pick + place steps, item, target, hand, times) + per-pick facts; `tasks.merge` over the clips | | Mac |

Not used: no depth. There is no licence-OK monocular depth model on the Mac (MoGe-2 / Depth Anything / ViPE are not
installed here), so everything is **2-D image + table homography**, `depth_mode: "none"`. No 3-D approach elevation,
no metric positions. The vid2sim **SkillPackage draft** (`contract.py`) needs 3-D contacts and an object track, so
no grasp drafts were made; the task spec is the `tasks.py` Take (the format "Ray-Ban option 1" defined for glasses
video), plus the per-pick "what" in 2-D.

## Results

Scored against hand labels written **before** the event detector was run on each clip
(`manual_gt.json`, from 0.5 s frame strips, times +-0.5 s). A detected pick matches a label when its grasp is within
1 s (matching uses time only, never the hand or the name). Labels for `df4f8805` (7 near-identical cans) and
`8356c1db` (big head turns) are low confidence; on re-inspection of the sheets at least one of my `8356c1db` hand
labels looks wrong (the left hand takes the Rubik's cube), so treat that clip's "hand right" as approximate.

| clip | s | true picks | found (grasp +-1 s) | missed | false | hand right | release +-1 s | found -> tub (item seen landing) | order found (hand) | reach / grasp / transport s (median) | head p90 (widths/s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8a4fa535 | 12.6 | 4 | 3 | 1 | 1 | 3 | 2 | 4 (3) | red can (R) > white cup (L) > black can (R) > white cube (L) | 1.15 / 0.6 / 2.75 | 0.15 |
| af3c1dee | 9.5 | 4 | 3 | 1 | 1 | 3 | 3 | 4 (4) | white can (R) > red can (L) > white can (R) > teal can (L) | 0.35 / 0.35 / 1.5 | 0.20 |
| 781bf169 | 11.0 | 4 | 4 | 0 | 0 | 4 | 1 | 4 (3) | white cube (L) > red can (R) > white can (L) > black marker (R) | 0.2 / 0.65 / 1.65 | 0.18 |
| 1615fd6e | 9.2 | 4 | 4 | 0 | 0 | 4 | 3 | 4 (2) | white cube (R) > white toy (L) > teal toy (R) > rubik's cube (L) | 0.35 / 0.9 / 1.5 | 0.18 |
| df4f8805 | 15.4 | 7 | 6 | 1 | 0 | 6 | 4 | 6 (6) | white can (R) > white can (L) > white can (R) > grey can (L) > red can (L) > red can (L) | 0.4 / 0.8 / 1.5 | 0.20 |
| 8356c1db | 16.1 | 6 | 4 | 2 | 3 | 3 | 0 | 6 (4) | white toy (L) > teal can (R) > red toy (L) > white cube (R) > teal toy (R) > green toy (L) > white cup (R) | 0.4 / 0.9 / 1.45 | **0.59** |
| 1378ed7d | 14.1 | 4 | 3 | 1 | 1 | 3 | 1 | 4 (3) | black marker (L) > orange can (R) > black marker (L) > white cup (R) | 0.05 / 0.75 / 1.95 | 0.25 |
| 8e348d4a | 2.7 | 2 | 2 | 0 | 0 | 2 | 2 | 2 (1) | teal item (L) > white can (R) | 0.05 / 0.35 / 0.2 | 0.23 |
| **all** | | **35** | **29 (83 %)** | 6 | 6 | **28 / 29** | 16 / 29 | 34 / 35 to the tub | | | |

- **Which items were picked, in which order, by which hand: works.** 29 / 35 picks found with the grasp a median
  0.2 s (90 % within 0.7 s) from my label; 28 / 29 with the right hand; the order follows. Counting picks per clip
  without timing: 4/4, 4/4, 4/4, 4/4, 6/7, 7 found for 6, 4/4, 2/2. Without the one messy clip (8356c1db): 25 / 29
  found, 3 false.
- **Where it went: works for this task, but it is a near-tautology here** (everything went into the tub): 34 / 35
  detected picks end in the tub, 26 of them with the item actually seen landing there, the rest from the hand alone.
- **When it was released: weak.** 16 / 29 within 1 s of my label. In 2-D a hand over the tub is not a release, and
  the user re-adjusts items inside the tub (781bf169 cube: release put at 5.2 s, really ~2.7 s, when the hand pushes
  the cube again).
- **What the item is: right for rigid demo items, never for sock rolls.** Of the 29 matched picks, the name's noun is
  right for 18 / 20 non-sock items (misses: Rubik's cube -> "toy", basket -> "cube"; one red can came out "orange"),
  and **0 / 9 sock rolls** (SAM 3 never fires on "sock" for the banded rolls; they come out can / toy / marker /
  item). The 7 near-identical cans are all "can" with a colour word that doesn't tell them apart.
- **Speech: nothing usable.** The clips' audio is very quiet (-41 to -53 dB mean) and its loud bursts are items
  hitting the tub, not words. Whisper large-v3-turbo returned hallucinations on every clip ("I have a look." x7,
  "Thank you.", "I have a really good one!"); the confidence / repeat / stock-line filter drops all of them, so no
  item names came from speech. The impact bursts are kept as release evidence (16 of 35 releases have one within
  -0.3..+1 s).
- **Depth: none.** All directions are in the image / table plane.

### Per-pick "what" (all 35 picks; `summary.json` -> `priors`)

| | median | 25-75 % | note |
|---|---|---|---|
| reach (s) | 0.3 | 0.1-0.5 | a **lower bound**: the glasses see the hand only mid-reach in most picks (`reach_from: "view"`) |
| grasp: first touch -> item leaves its spot (s) | 0.6 | 0.35-1.1 | |
| transport: lift -> release (s) | 1.6 | 1.2-2.15 | |
| thumb-index aperture at the grasp (cm) | 6.2 | 4.5-7.2 | MediaPipe's metric joints (an average hand), rough; max during the reach 6.8 |
| table scale at grasp vs clip start ("lean") | 1.13 | 1.04-1.18 | the table looks 13 % bigger at a grasp: head nearer / pitched onto it |
| approach heading (deg, table plane, 0 = straight out from the person, + = to the right) | -37 | -79..+21 | 28 / 35 with a usable 0.5 s path; 14 "from the right (moving left)", 6 straight out, 5 from the left, 3 from the far side (hand coming back from the tub) |
| palm at grasp | | | 17 palm to the table (top / front), 11 oblique turned inward, 7 sideways (side wrap) |
| hands | | | 17 right, 18 left; both hands busy at once for 0.5-9 s per clip (`bimanual_overlap_s`) |

These are in the image / table plane and the camera's frame (no gravity, no depth): good enough as **relative**
priors (which side, top vs side, how long each phase is relative to the others, when the second hand starts), not
as metric targets.

### Contact sheets

One row per detected pick: reach start, grasp, lift, release, with the picking hand's joints drawn (red = left,
blue = right). Full-size sheets for all 8 clips are in `~/roplay_data/rayban_1208/out/sheets/`; three downscaled ones
here: [8a4fa535](~/roplay_data/rayban_1208/out/sheets/, local only) (clean, 4 picks, interleaved hands), [1615fd6e](~/roplay_data/rayban_1208/out/sheets/, local only) (4 / 4,
sock rolls misnamed), [df4f8805](~/roplay_data/rayban_1208/out/sheets/, local only) (7 cans, 6 found).

How sure the spot-check is: high for 8a4fa535, af3c1dee, 781bf169, 1615fd6e, 1378ed7d, 8e348d4a (every pick visible
in the strips; times +-0.5 s); medium-low for df4f8805 (which can is which; hands of the middle picks) and low for
8356c1db (the head leaves the table twice; two items never seen being picked).

### Runtime on the Mac (seconds per clip; the Mac was shared, load average 30-50 from other agents)

| clip | video s | decode | stt | hands | SAM 3 | events | total |
|---|---|---|---|---|---|---|---|
| 8a4fa535 | 12.6 | 7.4 | 32.4 (incl. model load) | 6.3 | 327 | 1.2 | 375 |
| af3c1dee | 9.5 | 5.6 | 3.4 | 2.8 | 218 | 0.9 | 231 |
| 781bf169 | 11.0 | 6.4 | 7.6 | 3.0 | 279 | 1.2 | 297 |
| 1615fd6e | 9.2 | 4.9 | 5.1 | 2.4 | 265 | 0.9 | 278 |
| df4f8805 | 15.4 | 9.1 | 6.0 | 3.7 | 386 | 1.3 | 406 |
| 8356c1db | 16.1 | 10.0 | 7.0 | 3.8 | 448 | 1.6 | 471 |
| 1378ed7d | 14.1 | 7.8 | 8.6 | 3.5 | 356 | 1.3 | 377 |
| 8e348d4a | 2.7 | 1.6 | 6.7 | 0.6 | 59 | 0.2 | 68 |

SAM 3 is 94 % of the time: ~5 s per SAM frame (image encode ~2.2 s + ~0.6 s per text prompt, 3-4 prompts per frame,
all 9 names every 1 s) = **~25 s of compute per second of video at 5 fps**. Everything else together is ~1.5 s per
second of video. The final pass over 91 s of video took ~39 min of SAM 3 (it ran twice: once with "object" only, once
with the adaptive prompts below).

### Failure modes seen

| what | where | effect | what fixed / would fix it |
|---|---|---|---|
| SAM 3 "object" misses items standing in a crowd | df4f8805 (7 cans side by side): items found only on the 1 s name frames, picks not detectable | first run: 4 / 7 | **fixed**: the 2 names that find most items on frame 0 run every frame ("can" here) -> 6 / 7 |
| head turns away from the table | 8356c1db (to another table and the wall; head p90 0.59 widths/s vs 0.15-0.25 elsewhere) | 3 false picks, 2 missed, releases late | record with the table in view; at scale, SAM 3 video tracking keeps identities through gaps |
| item held still in the air, or hand resting on an item for seconds | 1378ed7d cup (held at the table edge ~3 s), 8a4fa535 cup (hand on it from t = 0) | grasp time off by 1.5-3 s (counted as a miss + a false) | a held-item test (an item under a hand's outline isn't at rest) fixed the duplicate cup; the long rest is ambiguous by nature |
| re-adjusting items inside the tub | 781bf169 cube, sock roll | release put at the re-adjust | 3-D (is the item still above the tub floor?) or SAM 3 tracking of the carried item |
| sock rolls (paper band, can-shaped) | all 9 | never named "sock" | name by a local VLM on the GPU box (crops), or a per-site vocabulary |
| hand enters the view mid-reach (portrait, hands low) | most picks | reach durations are lower bounds | landscape / head pitched down a little more |
| motion blur in fast transports | all, worst in the 2.75 s clip (hands found in 11 / 27 frames) | hand joints drop out for 1-3 frames | 30 fps decode for the hand model (it's cheap: 3 s / clip) |
| quiet audio | all | no transcript | see "recording" below |
| HDR (HLG Main10) | all | none after the tone map | - |
| portrait 3:4 | all | none for detection; the tub is often at the frame's edge | - |
| short clip (2.75 s) | 8e348d4a | both simultaneous picks found; no still frame before / after | start recording before reaching |

The camera step itself held up: median homography inlier ratio 0.88-0.97 per clip, no failed steps; the tub's
position in table coords wanders 5-80 px (std) over a clip (drift plus partial tub masks).

## Recommendations

### Recording next time

1. **Narration has to be audible**: speak at normal volume, item name first ("red can ... in the tub"). This
   take's mic level averaged -50 dB and Whisper heard nothing. Do a 5 s test clip and check it before a session.
2. **Keep the table and the tub in view the whole take**: look down at the table, turn the head slowly; no looking
   at other tables or the wall mid-take (8356c1db lost 2 picks and gained 3 false ones from that alone).
3. **1-2 s still at the start and the end**, hands out of the items: the start gives every item's rest spot, the end
   confirms where each one ended up.
4. **Clip length 10-20 s, 3-6 items** worked; 2.75 s also worked but has no before / after.
5. **Head pitched a little lower / landscape if the glasses allow it**, so hands are seen from the start of the reach
   (today's reach times are lower bounds).
6. **Label takes by style** in the file name or a first spoken word: "one hand", "two hands", "fast", "careful".
   Both styles are useful (the G2 has two arms), and the task model keeps them as separate variants.
7. Keep HDR on if it's easier: the tone map works.

### Move to the GPU desktop (rlwrld-8) for scale

- **SAM 3** (94 % of the time): the torch / TensorRT SAM 3 there should run all names every frame at 10 fps for
  well under real time; use SAM 3's **video tracker** (propagation from the first frame's masks) to keep item
  identities through occlusion and head turns, instead of re-detecting per frame.
- **Item naming**: Qwen3-VL-8B (Apache-2.0, `scripts/vid2sim/vlm_label.py`) on item crops for names ("sock roll",
  "basket"), and as a second opinion on step segmentation.
- **Depth / camera**: ViPE or MoGe-2 (licences per `vid2sim_tools.md`) for metric depth + camera, which turns the
  approach into 3-D (elevation: from above vs from the side), gives the gravity axis for the palm tilt, and puts
  releases above / inside the tub. Hand 3-D models with non-commercial weights (FAH, WiLoR) only as eval yardsticks.
- Keep on the Mac (cheap): decode, MediaPipe hands, camera motion, event logic, specs (~1.5 s per video second).

### How the specs feed the robot

1. **Task order and arms**: each clip's `take` is a `tasks.Take`; `tasks.merge` over takes of the same scene gives
   the invariants ("everything ends in the tub") and the ways people did it (variants: step order + hand pattern),
   and `tasks.map_arms` turns the person's hands into G2 arms. Today's 8 takes are 8 different scenes, so the merge
   finds no item common to all; it needs several takes of one table layout.
2. **Naturalness priors for the grasp search** (the gripper's *how* stays the twin's job):
   - **approach side**: the heading the hand came from, relative to where it came from (the near side, or back from
     the tub for the next item), as a soft weight on the grasp search's approach directions - "no detours", the
     same way `GripPrior` weights tilts today;
   - **top vs side**: palm-to-the-table vs side-wrap counts per item kind, as evidence for `GripPrior`'s tilt kinds,
     once a depth / gravity step makes the tilt metric (today: 17 top / front, 11 oblique, 7 side);
   - **timing shape**: grasp ~0.6 s and transport ~1.6 s median, transport ~2.7x the grasp phase; the robot's caps
     (0.3) make absolute times meaningless, but the proportions and "no stop between lift and carry" are usable for
     the motion's naturalness score;
   - **two arms at once**: people overlap the two hands' picks for most of each take; the planner can start the
     second arm's reach during the first arm's transport;
   - **lean**: the head comes ~13 % nearer the table at grasps: a cue for the torso lean / crouch policy (A3 reach),
     rough.
3. **Item names**: via the take's item string -> the eyes' find phrase. Not usable for sock rolls yet.

## Next steps

1. Re-record 5-10 takes of **one** table layout with audible narration and steady head (above), so `tasks.merge`
   has something to merge, and the transcript can be checked.
2. Move SAM 3 to rlwrld-8 with video tracking; re-run these 8 clips there and compare to this table.
3. Add a depth / camera step (ViPE or MoGe-2 on the GPU) for 3-D approach and gravity-aligned palm tilt.
4. Wire `priors` into the grasp search's naturalness score as a soft weight (behind a flag, A/B in the twin).

