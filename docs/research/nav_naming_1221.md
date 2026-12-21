# Naming the look-around's landmarks (12-21)

Robot 1, 12-21: `scripts/nav_robot.py look` found things fine but named them badly: of the 10 suggested places the
store held after the day's two look-arounds, the operator read 3 as right. The fix is
`roplay/runtime/navigation/naming.py`, behind **`ROPLAY_LOOK_NAMING=1`** (off = today's behaviour, checked
bit-identical); the bench is `scripts/nav_naming_score.py`.

## Truth (docs/research/nav_naming_1221_truth.json)

Read by eye from the 12 raw looks of `data/robot/nav_1221/20261222_050836_look` (+ the earlier run's overlays), map
positions from the depth lift of masks I checked. The robot stands at about (-0.5, 0.25).

| id | class | what it is | status |
|---|---|---|---|
| T1 | table | white standing desk, white cloth, laptops + soda cans, a person at it (the overlays tint it pink: its legs are white) | required |
| T2 | conveyor belt | steel-frame conveyor, black belt, ~2.4 m, top ~0.78 m | required |
| T3 | shelf | black wire shelving unit, 4 decks | required |
| O1 | table | the desk row with monitors right behind T1 | optional (real, partly hidden) |
| U1 | table | open-office desks ~5 m away past the pillar | optional (real, outside the room) |
| U2 | ? | look 10 top-left: a dark-teal panel in a black frame by a wooden desk top | uncertain (operator: ladder / rack; me: a cubicle panel by a desk) |
| U3 | ? | a wooden (cork?) board on a stand ~5 m away | uncertain |
| D1 | none | fire-extinguisher cabinet on the brick pillar (white metal, glass slot) | must never be suggested |
| D2 | none | dark grey fabric room-divider panels left of the pillar | " |
| D3 | none | the grey room dividers along the west side | " |
| D4 | none | blue cubicle partition behind the conveyor | " |
| D5 | none | white water jug by the shelf | " |
| D6 | none | the office chair + person at T1 | " |

The robot's 10 against it: lm1 table -> T1 right, lm2 table -> U1 (right class, outside), lm3 table -> U2 (uncertain),
lm4 + lm9 table -> O1 (right class; one is a duplicate), lm5 door -> D1 **wrong**, lm6 shelf -> T3 right, lm7
conveyor -> T2 right, lm8 table -> T2 **wrong** (the conveyor again), lm10 door -> D2 **wrong**. So: 3 wrong, 1
duplicate, 1 uncertain; where I differ from the operator's reading is lm2/lm4/lm9 (real desks, just behind or
outside the room) and lm3 (not a ladder to me, but I can't tell: not scored). lm3, lm4 and lm9 were left in the store
by the first run (`LandmarkStore` keeps suggestions it doesn't see again).

## Before / after

Real looks: the second run's 12 looks replayed on the Mac (SAM 3 8-bit mlx; the Thor runs torch bf16: 64 of the robot's
65 saved detections found again, scores within 0.005 median / 0.03 p95 / 0.11 max), the robot's own lift / merge / suggestion code. Its flag-off output is
the robot's run-2 output (the same 7 suggestions). Twins: a 12-look turn on the spot at 4 free spots of each of robot
1's room (map 4), the two-room house and 30 generated rooms (`simbench_rooms.procedural` 0-29): 128 look-arounds.

| | real: right class | real: wrong class | real: required missed | real: dup | real: wrong masks / look masks | twin: right | twin: wrong | twin: lost vs off |
|---|---|---|---|---|---|---|---|---|
| off (today) | 4 | **3** | 0 | 0 | 8 / 25 | 305 | **18** | - |
| 1 vocab + competition (+ label merge) | 4 | 1 | 0 | 0 | 4 / 20 | 305 | 5 | 0 |
| 3 geometry | 4 | 2 | 0 | 0 | 8 / 25 | 305 | 13 | 0 |
| 2 VLM second opinion | 4 | 0 | 0 | 0 | 8 / 25 | 305 | 4 | 0 |
| 1 + 3 | 4 | 1 | 0 | 0 | 4 / 20 | 305 | 4 | 0 |
| **all (flag on)** | **4** | **0** | **0** | **0** | 4 / 20 | **305** | **0** | **0** |

Real "right" = T1, T2, T3 and the far desks U1 (right class); the twin's "lost vs off" pairs each look-around with
its flag-off twin (same detector draws: `TwinDetector` keeps the distractor words' draws on a stream of their own).
Twin VLM = a namer right 85 % of the time and otherwise agreeing with the detector (the harmful error); at 60 % the
twin's wrong ones are 18 -> 2 (all), 7 (VLM alone), still none lost.

Flag on, the real look-around suggests: `table` "white table" (T1), `conveyor belt` "metal conveyor belt" (T2),
`table` "wooden table" (U1), `shelf` "metal shelf" (T3; the same shelf from a better crop: "black wire shelf").

## What each layer did

1. **Vocabulary with competition** (DISTRACTORS = cabinet, sofa, armchair; masks of different words compete when
   one covers >= 80 % of the other and they are within 3x in size; best score keeps the region; distractor regions
   dropped) + **label merge** (two entries of different labels sharing >= 50 % of a footprint: the one with more hits
   stays). Real: "cabinet" beat "door" on the fire-extinguisher cabinet in both looks (0.91 vs 0.83, 0.92 vs 0.80) ->
   lm5 gone; the conveyor's "table" entry merged into the conveyor (4 hits vs 3) -> lm8 gone. Wrong masks per look
   8 -> 4. It can't fix the dark partition "door": no word I tried (partition, room divider, curtain, wall, locker)
   scored over 0.5 on that region. Words tried and left out: bench and box (bench 0.77-0.82 on the conveyor, box
   0.89 on the grey tote: they would steal true landmarks), rack (a shelf synonym), desk (a table synonym, no gain).
2. **Geometry** (per suggestion, from the lift; not judged beyond 4 m from where it was seen: depth noise): table /
   counter / conveyor / ping pong table need a flat top at 0.45-1.15 m (>= 25 % of points within 5 cm of it); a door
   >= 0.45 m wide; a bin <= 1.0 m long, <= 1.4 m high. Real: the cabinet "door" (0.20 m wide) dropped. First tries
   that were wrong and taken out: a door's depth <= 0.5 m and its height >= 1.6 m would have dropped the partition,
   but in the twin they dropped a real open doorway (what's lifted through an open door is whatever is behind it), so
   only what holds for every door stays; the top check at ~5 m dropped the real far desks (measured level 0.44 m),
   hence the 4 m range. Twin: the sofa called a table caught (its top is lower / not flat); the cabinet called a
   counter is not (a 0.9 m box top *is* counter-like).
3. **VLM second opinion** (once per look-around, per suggestion: the entry's best crop -- biggest, whole, highest
   score -- to the on-board Gemma: which of the landmark classes or "other", and a 2-4 word name). Real: the
   partition "door" -> other ("dark curtain"), the cabinet "door" -> other ("white metal box"), the conveyor's "table"
   -> conveyor belt (already suggested there: dropped as a duplicate). 7 of 7 suggestions' classes right; 9 more
   crops probed by hand: cabinet, office chair, water jug, grey partition -> other; shelf, conveyor, desk -> right;
   the blue partition crop -> "conveyor belt" (the conveyor fills that crop's middle: fair); the teal panel (U2) ->
   "table". "other" drops a suggestion, another class relabels it only if that class's geometry holds and nothing of
   that class is suggested on the same footprint; no answer / timeout keeps the old naming. The natural name goes in
   `Suggestion.name` -> landmarks.json `name` (numbered if taken; `vlm` keeps the answer); the class label stays for
   go-to / find.

Together they overlap on purpose: on these looks layer 1 + 2 already reach 0 wrong, but each catches errors the others
can't (a region two words fight over: 1; a class contradicted by its shape: 3; a lookalike no word covers: 2), and
1 + 3 are cheap and need no server.

## Timing

- **Per look (Thor, estimate)**: the robot's 12-word looks measured 1.17 s median / 1.22 s p95 (12-21). Split with
  the Mac's encode : word ratio (mlx 8-bit: 5.0 s : 0.63 s, a loaded shared Mac) -> Thor ~0.47 s encode + ~0.06 s a
  word. Flag on = 15 words: **~1.35 s median, ~1.40 s p95** (bar `look_s_p95` 2.5 s). The module's conservative
  0.8 + 0.1 s a word gives 2.3 s, still inside. Competition, crops and the geometry stats: no measurable CPU cost
  (the Mac replay's lift + merge is 11-13 ms a look with the flag off or on).
- **VLM, once per look-around**: 0.5-1.1 s a crop on the Thor (22 requests 12-21: median 0.95 s), budget <= 2 s a
  landmark met; capped at 12 crops and 15 s total per look-around (`VLM_TOTAL_S`; a busy server leaves the rest with
  their old naming). Real look-around: 4 suggestions -> ~4 s added to its ~54 s (bar 90 s).
- Twin, the fake `nav_robot.py look --fake --room1` with the flag on: 4/4 PASS, look p95 0.46 s (twin), the same 3
  landmarks.

## Gemma 4 on the Thor takes images: yes

`GET /health` on 127.0.0.1:18090: `"input_modalities": ["text", "image"]`, max input 8192 tokens, batch 1. An
OpenAI-style `image_url` data-URL (JPEG, ~6-13 KB crop, longest side 384 px) costs ~540-600 prompt tokens and comes
back in 0.5-1.1 s with `temperature 0, max_tokens 40` (it fences its JSON in ```json; the parser takes that). 22
short requests were sent in all (12-21 ~13:30-13:50), through `ssh ... curl` and an `ssh -L 18091:127.0.0.1:18090`
tunnel; nothing on the Thor was changed (temp files in /data/roplay/tmp/nav-naming/ only). The brain shares this
server (batch 1): a second opinion waits behind a brain turn, hence the timeouts and the total cap.

## On the robot (what to test)

1. `ROPLAY_LOOK_NAMING=1 /data/roplay/eyes-venv/bin/python scripts/nav_robot.py look` in robot 1's room: expect the
   white desk, conveyor and shelf, natural names, no door at the extinguisher cabinet or the partition; summary.json
   `naming` = the words, what was dropped and why, every VLM answer and its time. Check `look s p95` <= ~1.5 s.
2. Clear the map's landmarks.json first (or reject lm3 / lm4 / lm5 / lm8 / lm9 / lm10): old suggestions stay in the
   store whatever the new look-around says.
3. Once with a brain turn running at the same time: the VLM's waits (the server takes one request at a time).
4. A room with a real door (open and closed) and a cabinet / sofa: the door must survive (the door rule is now only
   "at least 0.45 m wide").
5. Layers can be tried alone: `ROPLAY_LOOK_NAMING=vocab,geometry` (no server needed), `=vlm`.

## Caveats / not verified

- Real truth is one room, one run, 12 looks: 7 suggestions before. The real per-layer numbers are small counts.
- The Mac replay is SAM 3 8-bit mlx; the robot runs torch. Scores match closely on the 12 looks (above), but a word's
  win in a close fight (conveyor 0.58 vs table 0.73 in look 10) could flip.
- The Thor per-word cost is inferred (the Mac's ratio applied to the robot's measured look), not measured with 15
  words; the DISTRACTORS have not run on the robot.
- The twin's VLM is a model (85 % right, from 7/7 + 7/8 real crops), not the VLM. The twin detector's distractor
  behaviour (P_OWN_WORD 0.8, P_WRONG_WINS 0.25) is a TWIN GUESS from two real cases. ProcTHOR rooms (data not on this
  Mac) were not run; their distractors are named `cabinet1` ... and the twin detector's MISLABEL table only knows
  `cabinet` (pre-existing: unchanged so the flag-off twin stays identical).
- Not fixed here: the wire shelf's footprint (1.05 x 3.19 m) is smeared onto the partition behind it (depth through
  the wire), so its stand spot may be off; far landmarks (~5 m, outside the room) still get suggested.
- Side note (not built): `look` only runs in the eyes venv (the main venv's transformers lacks Sam3Model). The clean
  fix is a "text masks for these words on this frame" request in the warm eyes worker (`eyes_server` /
  `eyes_scene.py --serve`, started by `EyesProcess.warm()`): nav_robot would send the frame (or the worker grabs the
  head frame itself) and get masks + scores back, sharing the eyes' already-loaded SAM 3 instead of loading a second
  copy. The worker's protocol is phrase -> table scene today, so this is a new request type plus a detector class in
  detect.py: not small, not done.

## Reproduce

    E=~/.venvs/roplay-eyes/bin/python   # SAM 3 mlx for words not yet cached (~/.cache/roplay/nav_naming/)
    PYTHONPATH=. $E scripts/nav_naming_score.py --looks <repo>/data/robot/nav_1221/20261222_050836_look --real-only
    PYTHONPATH=. .venv/bin/python scripts/nav_naming_score.py --twin-only --seeds 0-29 --spots 4 --twin-vlm-p 0.85

`--vlm cache` (default) reads the VLM's answers from docs/research/nav_naming_1221_vlm.json (by crop hash);
`--vlm live --vlm-url http://127.0.0.1:18091` asks the on-board model through a tunnel and adds to it.
