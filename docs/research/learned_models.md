# Track D: data and learned models (started 2026-12-02)

Question: what can real G2 data (AgiBot World 2026) and learned models give demo 1 (pick everyday
items off a table, drop them in a bin) soonest, next to our skill stack? Milestone 1 = data
inventory, grip statistics prototype, VLA feasibility + smoke fine-tune, recommendation.

Everything ran on the RTX 5090 laptop under `~/roplay_data` (not committed: data, runs). Code:
`roplay/learn/` (abw.py: annotations, kinds, G2 frames; grip_stats.py), `scripts/learn/`
(abw_tar_meta.py, abw_inventory.py, grip_stats.py, abw_to_lerobot.py, vla_openloop.py); tests in
`tests/test_learn_abw.py`. Frame conventions reuse
roplay-0c's findings (`docs/research/world_models.md`) and GE-Sim's G02 body geometry.

## 1. Data inventory

### AgiBot World 2026 (`agibot-world/AgiBotWorld2026`, Hugging Face, not gated)
- **Robot:** AgiBot G2 (`robot_type: g2a`), dual arm, two-finger grippers that look like our
  OmniPicker in the wrist video. The gripper value runs 0 (open) .. -0.91 (closed); ours is
  commanded 0 closed .. -0.785 open, so the sign and range must be mapped (done in the converter).
- **License: CC BY-NC-SA 4.0** (data and code). Fine for research and for training our own models;
  a model trained on it is arguably a derivative (share-alike, non-commercial). Ask before any
  commercial use.
- **Size: 17.5 TB, 804,554 files.** By theme: ImitationLearning 4.8 TB, ReinforcementLearning 4.2 TB,
  PhysicalReasoning 4.0 TB, RichInteraction 2.5 TB, simulation (GenieSim G2 renders) 2.1 TB.
  PhysicalReasoning is unpacked LeRobot v2.1 (8,272 episodes, 158.6 h, 18 tasks); the others are
  20-40 GB tar.gz shards (334 of them) whose meta we read by streaming each tar until
  `meta/info.json` (~100-170 MB read per shard, `scripts/learn/abw_tar_meta.py`).
- **Cameras (every episode):** head RGB `top_head` 640x400, **head depth** 640x400 (16-bit mm,
  PNG-in-MP4, ~200 MB per episode, *not registered to the colour image*: its own intrinsics,
  ~2 cm beside it), two wrist RGB 640x528 (no wrist depth), three head fisheyes 960x768. Per-frame
  camera extrinsics are in the state vector; intrinsics per episode in `camera_parameters`.
- **State / action (30 Hz):** 14 arm joints, end poses (both arms), gripper position, end
  wrench (zeros in the frames we checked), head 3, waist 5, base pose; action = joint and end-pose
  targets, gripper, head, waist, base velocity.
- **Labels:** step segments with natural-language instructions and skills ("Right arm picks up
  the small empty Coke bottle on the table", Pick / Place / Rotate, start / success / end frames);
  task frames with `is_result_succeed`; error / intervention frames; 2-D boxes of the handled
  item (ImitationLearning: human; PhysicalReasoning: `affordance_annotations` made by a VLM, with a
  target point and a 2-D gripper trace). **No object poses, no 3-D boxes, no meshes.**
- **Failures:** the teleop demos are almost all successes (first-try share 97-100 % in the grip
  run below). The ReinforcementLearning theme has policy rollouts with failures and HG-DAgger
  corrections, but on other tasks (cabinet, shaver head, tape, piggy bank, socks, dish rack...).

**Pick steps by item kind** (`scripts/learn/abw_inventory.py`, keyword kinds in
`roplay/learn/abw.py`). Read from every shard's metadata (all 334 tar shards + 294 unpacked
meta files): **36,965 episodes, 754.5 h, 79,185 pick steps.** Kinds come from the words in the
instruction, so they are approximate ("orange" the colour vs the fruit, "drink" = bottle).

| kind | pick steps | with a 2-D box | where (top tasks) | examples |
|---|---|---|---|---|
| bottle | 9,947 | 4,741 | supermarket shelves 3401 (2.3k), mini-bar 96812 / 86632 (2.8k), cinema 4542, **table trash 87262 (523)** | small Fanta / Coke / oolong tea, lotion, seasoning jar |
| box | 4,615 | 4,011 | storage boxes 111349 (1.6k), dining table 87264, **table trash 87262 (727)**, meal box lids 87261 | storage box, napkin box, cigarette box, lunch box, noodle 3-pack |
| cup | 1,905 | 751 | dining table 87264 (558), homestay 4713, shop 3404, cinema 3777, **table trash 87262 (215)** | cup, paper cup, Coke paper cup, coffee / milk-tea cup, packs of cups |
| can | 480 | 0 | supermarket only: 3402 (214), 3400 (192), 3641 | canned glue, canned food (on shelves, not tables) |
| pipe-like | 1,021 | 495 | shop 3401, guest-room cleaning | pens, toilet brushes (no pipes or tubes as such) |
| cube | 0 | 0 | - | - |
| bowl / plate | 6,342 | 2,659 | dish rack 12228 (RL), cooking 75540, dining table 87264 | bowl, plate |
| bag (wrappers, snacks) | 13,400 | 4,133 | supermarket, **table trash 87262 (1.3k)** | chips, bread, kebab wrappers |
| ball-like | 1,331 | 634 | **table trash 87262 (paper balls)**, fruit | paper ball, orange |
| other | 39,371 | 12,337 | everything else | candy, biscuits, remotes, tools, chopsticks, tableware |

RichInteraction is mostly "random interaction with any object in view" (no pick labels); it
is still useful for world-model training (contact, pushes).

Best match for demo 1: **task_87262 "Table trash cleanup"** (PhysicalReasoning, 700
episodes, 3,173 pick steps): a G2 at a table picks wrappers, paper balls, empty bottles, Coke
paper cups, cigarette boxes, lunch boxes, chopsticks, turns its waist and drops them in a trash
can. That is demo 1 with a waist turn. Also close: 96812 / 86632 (mini-bar bottles), 87264
(dining table: cups, bowls, chopsticks), 111349 (storage boxes), 69701 (tools: screwdrivers etc.).
**Cubes: none. Cans: few** (canned glue / food on supermarket shelves, ImitationLearning).
**Pipes: none as such** (pens, toilet brushes, chopsticks are the nearest long thin items).

### Other public data with a G2 or a similar parallel gripper
| dataset | robot / gripper | size | depth | object pose | license |
|---|---|---|---|---|---|
| AgiBot World Beta (2025) | AgiBot G1 (Genie-1), mostly OmniPicker | 1,003,672 traj., 2,976 h, 217 tasks, 43.8 TB | head RGB-D | no | CC BY-NC-SA 4.0 (gated: contact info) |
| AgiBot World 2026 `simulation/` (GenieSim) | G2 "swift picker", rendered | 6 tasks (cup / drink / bagged food to cart, ...), 2.1 TB | yes (depth patch) | sim, so obtainable | CC BY-NC-SA 4.0 |
| DROID | Franka + Robotiq 2F-85 | 76k traj., 350 h (from memory) | stereo, no depth stream | no | CC-BY 4.0 (from memory) |
| Galaxea Open-World | Galaxea R1 Lite, two A1X 6-DoF arms | ~500 h, 100k traj., 150 tasks | yes | no | CC BY-NC-SA 4.0 (card also names a community licence) |

Only AgiBot data has our body and gripper. G1 + OmniPicker (Beta) is the same gripper on a
different arm: good for grip statistics and a grip scorer (the hand-item relation transfers), less
so for a joint-space policy.

## 2. Grip statistics (prototype)

Method (`roplay/learn/grip_stats.py`), no object pose labels needed:
1. **Close:** first frame in a pick step where the commanded gripper passes half closed.
   Stall = measured gripper 0.5-1 s later -> jaw width (linear, 120 mm open; checks out on the small
   Coke bottle: 56 mm). Regrasps = re-openings inside the step.
2. **Hand:** measured end pose -> robot base frame (GE-Sim's G02 waist geometry), grasp point 0.22 m
   along the end frame's z. That offset is **fitted from the data**: the centres of 26 paper balls
   (grasped in the middle) sit 0.238 m along the axis (IQR 0.229-0.242), bottles 0.218, bags 0.250;
   drawn on the head image 0.20 m is at the fingertips. AgiBot's own annotations use 0.15, which lands
   on the gripper body. The jaws close along end y (the wrist camera's image x is end y in every
   frame). Tilt = angle of the pointing axis from straight down (0 top grasp, 90 horizontal).
3. **Item:** head depth at the step's first frame (hand still away), back-projected with the
   depth intrinsics and the head camera pose; the depth camera is offset (-2, 0, +2) cm from the
   colour frame (fitted on 111 frames: measured gripper vs the depth cloud, median gap 12 -> 7 mm;
   our robot's factory calibration says 2.4 cm). Our own grippers and forearms are cut out (7 cm
   around the flange-to-tip segment). The table = most common height around the hand; the item =
   the connected raised blob (8 mm-40 cm above it, no depth jumps > 3 cm) nearest the grasp point.
   Gives centre, height, footprint (PCA long / short). AgiBot's VLM boxes are only an agreement
   check: they are sometimes on the wrong item.

Run: task_87262 shards 01 (episodes 0-59) and 02 (0-39), 419 pick steps, **385 with the item
measured** (92 %), ~2 min on the laptop CPU. Records: `~/roplay_data/grips/t87262_*.jsonl`.
The head frame at each close, with the grasp point (cyan), jaw axis (green = end y) and the
measured item centre (yellow): `img/learned_grips_87262.jpg`.

| kind (n measured) | tilt p10/50/90 (deg) | top / side share | open (mm) | stall (mm) | grasp point vs item | jaws vs item long axis |
|---|---|---|---|---|---|---|
| bottle (72; mostly empty, many lying) | 29 / 54 / 83 | 11 % / 45 % | 120 | **56** (= the diameter) | 28 mm from centre; 0.7 of its height; 20 mm below its top | 67 deg (across) |
| box: lunch boxes, cigarette boxes (98) | 48 / 57 / 67 | 0 % / 38 % | 108 | **11** (a rim / wall) | **65 mm** from centre (an edge); 17 mm above its top | 50 deg (spread) |
| cup: crushed Coke paper cups (21) | 52 / 61 / 70 | 0 % / 50 % | 108 | **5** (the wall) | 43 mm from centre (the rim) | 41 deg |
| bag: snack wrappers (138) | 41 / 58 / 69 | 3 % / 39 % | 120 | 0.5 (squeezed flat) | 33 mm | 60 deg |
| ball: paper balls (47) | 50 / 64 / 71 | 2 % / 64 % | 116 | 1.6 (squeezed) | 22 mm | 51 deg |

What operators do on a G2, in short:
- **Nobody comes straight down.** Tilt from vertical, all 419 grips: 0-30 deg 4 %, 30-45 11 %,
  45-60 42 %, 60-75 35 %, 75-90 8 %. Our planner's side grips tilt 0 / 25 / 50 deg *below
  horizontal* (= 90 / 65 / 40 from vertical, `motion/stance.py`): people mostly use our `side25`.
  Near-horizontal grips show up only on bottles (31 % of bottle grips); top-down almost never.
- **Open wide, always** (median 108-120 mm of 120), whatever the item's size.
- **Rigid round items are grasped across the body** (bottles: jaws across, stall = diameter,
  70 % of the height). **Wide or hollow items are pinched at an edge**: lunch boxes by the rim
  (stall 11 mm, 65 mm off centre), paper cups by the wall (5 mm). Our tray rim pinch is the same
  idea; our planner has no "pinch the rim of a box / cup" family for items wider than the jaws.
- **Squashy items are squeezed flat** (bags, paper balls: stall ~0-2 mm).
- **Teleop succeeds first time** (97-100 %, regrasps rare): the data says how to grip, not what
  makes a grip fail. Failure signal has to come from our own grip log (A3) and the RL rollouts.

Caveats: kinds come from words ("bottle", "box"), not shapes; empty bottles lie and stand mixed;
depth items are ~1 cm accurate and the grasp point ±2 cm; one scene (one table, 2 shards).
Cans, cubes and pipes need other tasks (cans: supermarket shelves in ImitationLearning task_3400 /
3402, ~200 picks; cubes / pipes: none).

## 3. VLA baselines

### Candidates (checked 2026-12-02)
LeRobot 0.7.0 (2026-11-05, Python >= 3.12) now trains most open policies with one CLI and one
dataset format: act, diffusion, pi0, pi0_fast, pi05, smolvla, groot, xvla, wall_x, molmoact2,
cosmos3 (WAM), fastwam and others. Our G2 converter writes that format, so a policy is a flag.

| model | size | fine-tune on the 5090 (24 GB) | license | notes |
|---|---|---|---|---|
| **pi0.5** (Physical Intelligence; openpi, LeRobot `pi05`) | ~3.3 B | full: no (> 70 GB). openpi JAX LoRA > 22.5 GB: not next to roplay-0c's 9 GB. LeRobot `train_expert_only` + bf16 + gradient checkpointing: probably ~12-16 GB, untested | code Apache-2.0; weights under the Gemma terms (`lerobot/pi05_base` card: gemma); **needs the gated `google/paligemma-3b-pt-224` tokenizer: our HF token gets 403, someone has to accept the licence on the Hub** | strongest open generalist; GE-Sim 2.0's client runs pi0.5, so the world model can score it closed-loop |
| GR00T N1.7 (NVIDIA, `nvidia/GR00T-N1.7-3B`) | 3 B | README: 40 GB+ recommended -> H100 | code Apache-2.0, weights NVIDIA Open Model License (commercial OK; an old non-commercial LICENSE file was replaced) | humanoid-oriented; validated on AgiBot Genie-1, no G2 tag (NEW_EMBODIMENT) |
| GO-1 / GO-1 Air (AgiBot, open 2025-09) | 3 B | unknown; own repo | **CC BY-NC-SA 4.0** | trained on AgiBot World (G1); GO-2 (2026-04) has no open weights |
| **SmolVLA** (`lerobot/smolvla_base`) | 450 M (100 M trained with the VLM frozen) | **yes: 3.8 GB at batch 8** | Apache-2.0, not gated | weakest prior, but cheap: the smoke test below |
| X-VLA, MolmoAct2, Cosmos 3 Edge, ... | 0.9-4 B | not checked | various | in LeRobot; Cosmos 3 Edge is NVIDIA's on-Thor WAM (`world_models.md`) |

**Pick: pi0.5 through LeRobot as the real baseline** (best open prior, same format as the smoke
test, and GE-Sim can evaluate it), trained on an H100 (full fine-tune, a few hours) once the
PaliGemma licence is accepted; try `train_expert_only` on the 5090 first. SmolVLA stays as the
cheap pipeline check and as a lower bound.

### Smoke test (ran)
- Data: task_87262 shard 01, episodes 0-59 -> **60 pick-and-place cycles, 15,306 frames at
  15 Hz** (`scripts/learn/abw_to_lerobot.py`; 234 MB; head + both wrists at 320 px; state and
  action = 14 arm joints, 2 grippers 0..1 closed, 5 waist joints; task = "Pick up the paper ball
  and the lunch box with leftover rice and put them into the trash can."). Cycles hold one or two
  items because the operators pick with both hands, turn the waist, then place both.
- Held-out: shard 02, 8 cycles (different episodes, same table).
- Run 1, `lerobot-train --policy.type=smolvla --policy.pretrained_path=lerobot/smolvla_base`,
  batch 8, **400 steps: 5.6 min, 1.2 steps/s, 3.8 GB GPU**, loss 2.07 -> 0.35. Open-loop over
  1 s chunks (`scripts/learn/vla_openloop.py`): joint error 0.139 rad held-out / 0.109 on training
  episodes vs 0.050 for "hold still": **worse than not moving** (the LR was still in LeRobot's
  1,000-step warm-up). Pipeline proven; policy not learned yet.
- Run 2, 2,000 steps (1.05 epochs), warm-up 100, same batch: **31 min** (the GPU was shared
  with GE-Sim and another job; 0.9 s/step), 3.8 GB GPU, < 4 GB RAM, loss 2.07 -> **0.145**.
  Open-loop, 1 s chunks:

  | | joint error (rad) | gripper error (0..1) |
  |---|---|---|
  | training episodes | 0.056 (hold still 0.052) | **0.120** (hold still 0.153) |
  | held-out episodes | 0.102 (hold still 0.050) | 0.170 (hold still 0.135) |

  It has started to fit the training cycles (gripper timing beats "hold still") but doesn't
  generalise yet: 60 cycles and one epoch is far too little, and "hold still" is a strong baseline
  over 1 s of slow teleop. Expected; the point was the pipeline. A real baseline needs thousands of
  cycles (all 700 table-trash episodes ≈ 1,400 cycles, plus the mini-bar / dining tasks) and a
  stronger prior (pi0.5).
- Inference: 280-310 ms per 50-step chunk (3.3 s of motion at 15 Hz) on the 5090 at 1.3 GB,
  unoptimised. Checkpoints: `~/roplay_data/runs/smolvla_g2_smoke_{1522,1531}`.

### How to compare a VLA against our stack
1. **Twin first, same items.** The twin needs: head + both wrist cameras rendered at the
   training resolution (MuJoCo cameras exist: `sim/g2_model._add_camera`), the 21-d state, and
   a G2 action adapter (joint targets + gripper 0..1 -> our 0 .. -0.785 command), all actions
   through the motion gate. Score both with `sim/grasp_bench.py` (same seeds, same items, same
   success test). The known catch: a VLA trained on real images sees rendered ones (the realism gap
   in `sim_realism.md`), so a twin score is a lower bound for the VLA, not for our stack. Cheap
   mitigation: fine-tune on a few hundred twin episodes too (our stack can generate them), and
   report both.
2. **World-model check (offline):** GE-Sim 2.0 runs pi0.5 closed-loop from a real first frame;
   roplay-0c's verdict is that it renders arm motion well but not contact outcomes, so use it to
   catch gross failures (wrong item, wrong place), not to score grasps.
3. **Robot day:** same item list x 3 positions as A3, the VLA behind the motion gate (joint
   limits, speed caps, collision checks on each chunk before it runs, dead-man as always), a
   person on STOP. Same success rule and the same grip log, so the numbers sit side by side.
   Needs: G2 joint order and gripper mapping verified on the robot, and our camera images matched
   to AgiBot's (head 640x400 colour, wrists at 640x528 from our 1280x1056).

## 4. Recommendation for demo 1

Ranked by what helps demo 1 soonest (pick items off a table into a bin, stationary).

1. **Grip statistics as the planner's prior (now; ~2 days, CPU only).** This is the first
   thing the data gives without a single robot try, and it replaces hand-picked grip orderings with
   measured ones. From 419 real G2 grips: 77 % approach 45-75 deg from vertical (15-45 deg below
   horizontal: our `side25` family is the mode; boxes 93 %, balls 98 %), near-horizontal
   (`side0`/`side10`) only on bottles (31 %, 8 % overall), top-down 4 %; open wide, grip round rigid items
   across the body at ~0.7 of their height, pinch wide or hollow items (lunch boxes, paper cups) at
   a rim or wall. Wire it in as the order `skill_grips` / `GrabPlanner` tries families in per item
   kind, plus a new "edge pinch" family for items wider than the jaws, and re-run
   `sim/grasp_bench.py`. Extend the run to the bottle / cup / box tasks (96812, 87264, 111349) and
   the supermarket cans (3400 / 3402) in batches when the 5090 is free; the code runs per shard.
   Limits: teleop is ~100 % success, so it says what people do, not what fails.
2. **Grip-success scorer (next; ~1-2 weeks, trains in minutes on the 5090, runs in ms on the
   Thor).** Input: the item's depth points around the grasp (as `item_at_hand` builds them) + the
   grip pose; output: P(hold). Positives: the AgiBot grips (thousands available, same gripper and
   camera). Negatives: the twin's failed grips and every robot try in the A3 grip log (the real
   failures matter most; AgiBot's ReinforcementLearning rollouts add more failures but on other
   tasks). It ranks the planner's candidates; the motion gate is unchanged. This is the
   "learn from data instead of hand-coding grasp fixes" piece, and it improves with every logged
   try.
3. **VLA baseline, pi0.5 (in parallel; H100: a few hours of training, ~1 week of
   engineering).** It answers "would end-to-end beat our stack on these items?". It's unlikely to
   win demo 1 by itself (different table, cameras and lighting from AgiBot's; the twin's
   rendering gap), but it's the honest comparison the user asked for, and the converter + LeRobot
   make it cheap. Needed first: accept the PaliGemma licence on the Hub; H100 time (ask); twin
   cameras + the G2 action adapter behind the gate.
4. **World model (later).** roplay-0c showed GE-Sim gets arm motion right and contact wrong
   zero-shot. Keep it offline as a failure-data generator / gross-error check; fine-tune once we
   have a few hundred logged tries with failures. It doesn't help demo 1 soon.

Costs in one line: grip stats = done as a prototype, days to wire in; scorer = 5090 minutes +
our failure logs; pi0.5 = H100 hours + licence click + twin cameras; world model = H100 days +
hundreds of real tries.

Open items: AgiBot World has no cubes or pipes and its cans sit on supermarket shelves, so those
kinds come from our own logs and the twin; only 100 of the 700 table-trash
episodes have been measured so far.
