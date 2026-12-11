# RoPlay — Plan (fast-food worker on AgiBot G2)

> **What's next lives in `docs/roadmap.md`.** This file holds the design, research and history.

Scope = the master handoff plan (`roplay_master_architecture_handoff_execution_plan.md`), adjusted to
what we measured on our real G2 (`docs/g2_robot.md`) and extended with a **procedural digital twin**
for robustness testing. Since 2026-12-02 we own Vid2Sim too (Person A is away), as well as the brain,
memory, runtime, character, sim and navigation. Until Vid2Sim delivers, SkillPackages are hand-written.

## The demo

A G2 in visor + apron works a fast-food counter. Customer: *"Burger on a tray, please."* The robot
drives to the counter, finds the burger box, rehearses the grasp in sim, starts picking it up.
Customer: *"Actually, a soda instead!"* The arm stops in < 400 ms and the persona decides what
happens to the burger.

Personas never override safety limits (speed caps, joint limits, collision checks).

### Personas

Three fixed personalities. Each one decides differently at the same moments: when interrupted,
when something goes wrong and when it hands over the order.

| | **The Hothead** | **The Rookie** | **The Slacker** |
|---|---|---|---|
| Who | sassy, proud, dismissive | polite, eager to impress | tired, doesn't care about image or results |
| Customer changes the order | argues back (*"Seriously? Fine."*), hmphs, finishes the item in hand first | never argues, bends to the customer right away, confirms (*"Soda instead of the burger, right?"*) | doesn't argue, just accepts it with a sigh |
| What happens to the burger | firm 5 cm drop on the tray, left there | set down neatly; tells you where it is | shortcut: straight in the bin |
| How it works | snappy, sharp stops | double-checks: re-scans before grasping, checks the grip after lifting | ~0.6× speed, nearest item, skips re-checks (safety checks still run) |
| Something goes wrong (slip, item missing) | blames it, hmph | apologizes, carefully retries | sighs, grabs whatever is closest |
| Hand-over | hands-on-hips stare at the customer | polite *"Here you go, enjoy!"*, small nod | slides the tray over without looking up |
| Memory | remembers every change and brings it up | remembers where it put things | forgets stashed items (doesn't care to remember) |

Repeated interruptions use the existing interruption counter + `escalation_threshold`: past it,
the Hothead argues harder, the Rookie gets more apologetic and the Slacker gets slower. No other
internal state.

**Parked:** a richer emotion model (stress / energy / frustration / mood moved by events,
scored decisions). Revisit only if fixed personas look too scripted.

The persona YAMLs and the `persona_id` field (currently `eager / tired / sassy`) get renamed
to `hothead / rookie / slacker` in Phase 1.

## Real-robot facts the whole stack must respect

All from `docs/g2_robot.md`; the twin models them, the fake backend enforces them.

- Everything runs onboard the Thor; Python 3.12 + `agibot_gdk`; no ROS, no external PC.
- **Gripper = OmniPicker** (1-DOF pinch), not OmniHand. 0.0 closed … −0.785 open, width =
  150 mm/rad × |angle| (120 mm max). Commanding 0.0 keeps squeezing (~22 effort).
- Arm limits incl. 0.035 rad margin, elbow j4 ≤ −0.1, wrist |j6|+|j7| ≤ 1.92, ≤ 0.3 rad/s in our servo.
- Control: joint servo 100 Hz, Cartesian pose stream 50 Hz (vendor whole-body IK), `move_arm_joint`
  blocking. Motor layer force-stops on a 15 ms command gap. Never `enable_low_latency`.
- Head RGB-D: color 640×400 (fx 305.5), depth 640×400 Z16 (fx 314.6), **depth not registered to
  color** (2.4 cm offset). Wrist color 1280×1056 on both arms, wide lens (corners pulled in ~18 %),
  no wrist depth. 30 Hz. Intrinsics + lens distortion + factory mounts are readable from the GDK.
- Camera pose in `base_link` comes from our own FK (URDF + joint states) + the factory mounts. The
  robot's TF tree (GDK `TF`, 60 frames) agrees with our FK to 0.00 mm, so it's a cross-check only.
- Base: 4 steer+drive wheels (r 71 mm); `base_link` 41 mm above the floor. Two Livox Mid-360 on
  diagonal chassis corners (front-left / rear-right, ~0.33 m up, tilted 9–10°), 10 Hz, ~20k pts,
  read with GDK `Lidar()`. GDK also has `move_chassis`, navigation, SLAM, map (not driven by us yet).
- Services need ~4 min after boot. TTS defaults to Chinese; English needs `set_language`.
- GPU load next to a 100 Hz servo passed (synthetic load); re-test with real models + camera decode.

**Unknown, must check on the robot:** driving the base through the GDK (speeds, stop accuracy,
short relative moves). 2026-11-28: `Pnc.relative_move` works (after a robot restart cleared a stuck
"collision" state): straight (< 0.3 cm sideways, < 0.1 deg) but **10 cm commands go 14-16 cm**
(controller stops ~1 cm past, then ~3-4 cm roll while the wheels park); < 1 cm is ignored. Twin's
"1-4 cm nav" guess holds only with our own final LiDAR/camera correction. Details in g2_robot.md; and why ROS 2 topics aren't visible from our login (GDK calls work, so not
needed). **MuJoCo Warp runs on the Thor** (checked 2026-11-28, pip wheels, CUDA graphs): toy scene
of 16 boxes, 64 worlds = 0.97 ms/step (66k world-steps/s), 1024 worlds = 5 ms/step (200k); the full
G2 scene still needs timing against the 150 ms rehearsal target.

## Hardware-agnostic by design, tested on the G2 first

We only have the G2 with the 2-finger OmniPicker, so that's the only thing we test now. But
nothing above the robot layer may assume it — another robot or end effector should only need
new config + a small adapter.

- **Embodiment profile** (`configs/robots/agibot_g2_omnipicker.yaml`): arms and joint limits,
  safety margins, control rates, end-effector type + calibration (OmniPicker: width ↔ angle,
  150 mm/rad, 120 mm max), cameras (intrinsics/extrinsics), base type, URDF path. The twin,
  the safety checks and FakeG2 are all built from this file.
- **End-effector interface:** `open_to(width)`, `grasp(width, max_force)`, `release()`,
  `is_holding()`. Parallel gripper first; a dexterous hand implements the same calls later.
- **Skills are robot-free:** SkillPackages describe the object, contact points and motion in
  the object's frame. The per-robot section (`verified_embodiments["agibot_g2_omnipicker"]`)
  only stores what was verified for that robot (pre-grasp pose, width / angle).
- **Robot interface** (below) hides the GDK. A new robot = new profile + URDF + backend.
- Future check: RB-Y1 or a different G2 end effector, same brain, same skills.

## Architecture (one interface, three backends)

Same building blocks as the master plan (Vid2Sim → SkillPackages, local LLM orchestrator with
tools, memory with decay, lookahead MuJoCo verifier + sensor stop, 3-layer character blender,
PersonaProfile, safety underneath). What's added is the *harness* around the LLM -- lessons from
the 2026 robot-harness papers (see "Brain design" below).

```
                 ┌──────────────────── ON THE ROBOT (Thor) ────────────────────┐
 mic ─► Reflex ──┼─► hold arm (< 0.4 s, no LLM)                                │
     └► STT ─────┼─► Decider LLM (one fast local model) ──► say ──► TTS        │
                 │      ▲ sees: persona · state · memory · last turns · notes  │
                 │      │ receipts            │ tool calls                      │
                 │   Routines (fetch, serve, stash ...) ── Unsure ──► back to LLM
                 │      │ single steps                                         │
                 │   Skills: look · go_to · pick · place · discard · hand_over · act
                 │      │                                                      │
                 │   MOTION GATE: rehearse in MuJoCo → staged run → torque /   │
                 │     gripper checks → stop + receipt   (safety limits inside)│
                 │   Perception → Memory (decay, grudge)   Character blender   │
                 └──────── Robot interface ─► FakeG2 / SimG2 / RealG2 ──────────┘

 OFF THE ROBOT:  Vid2Sim ─► SkillPackages (skills are data, looked up by tags / shape)
                 Twin = grader + data factory: a frontier teacher (Claude) runs the SAME
                 harness on many seeds → verified runs → train the decider, build/test routines
```

- **FakeG2** logs + checks commands (unit tests), **SimG2** is the digital twin (robustness tests,
  teacher runs), **RealG2** is `agibot_gdk` on the Thor.
- The brain never knows which backend it runs on. Moving from Mac to robot = swapping the backend.
- Nothing above the robot interface names fast food: the task lives in data (menu, job file,
  venue, skills, persona lines). A new task or venue = new data, not new code.

### Changes from the master plan

| Area | Master plan | Now | Why |
|---|---|---|---|
| Who decides | LLM + finite state machine | LLM calls routines and skills; a state machine only for reflex / safety states | new tasks = new routines/tools, not new FSM code |
| Speed | one loop | three lanes: reflex (< 0.4 s) / routines (no LLM) / thinking (LLM, 1–2 s) | < 400 ms halt; small model isn't asked every step |
| Tool results | unspecified | every tool returns a **receipt** (what happened, why, what's left) | biggest reliability lever in the papers |
| Rehearsal + execution | verifier + sensor stop | the same, wrapped as **one motion gate** with per-stage checks | one contract; the LLM can't bypass it |
| Persona | `interruption_policy` enum + fixed skills | prompt rule + default tool choices + decay/grudge + clips, **graded in the twin** | the LLM chooses in character; Check C becomes measurable |
| Skill lookup | vector DB | lookup by tags / shape; vector DB once there are many skills | 8 skills don't need a database |
| Data | Vid2Sim clips | Vid2Sim **+ teacher runs in the twin** | generalist data without real demos |
| Model | "quantized local LLM" | picked by a **bake-off in the twin**; ~30B MoE (~3B active) favourite | speed vs smarts measured on our hardware |

## Brain design (the harness)

Plain-language spec of how the brain works. Example throughout: *"Burger on a tray, please."* ...
*"Actually, a soda instead!"*

### 1. Tools and receipts
The LLM never moves joints or chooses coordinates. It picks from a short menu and names things:

| Tool | Example | Receipt |
|---|---|---|
| `look(place)` | `look("burgers")` | "Seen: burger_1, burger_2 on burgers table." |
| `go_to(place)` | `go_to("burgers")` | "Arrived and docked at burgers." / "Stopped: person in the way, waited 5 s." |
| `pick(item)` | `pick("burger_1")` | "Holding burger_1." / "Missed: gripper closed empty." |
| `place(item, where, style)` | `place("burger_1", "tray", "neat")` | "burger_1 on tray." |
| `discard(item)` | `discard("burger_1")` | "burger_1 in bin." |
| `hand_over(style)` | `hand_over("slide")` | "Tray slid to customer." |
| `recall(item)` | `recall("fries")` | "fries_1 last seen on drinks table 4 min ago, not sure (0.3)." |
| `say(text)`, `act(clip)` | `act("hmph")` | "Done." |

- **Names only.** Unknown names get a receipt ("no milkshake; menu: burger, soda, fries"), nothing moves.
- **Receipts say what happened and, on failure, why** -- per skill and per object part (the
  controlled study: per-skill feedback 52 % vs per-episode 25 %; Guava: informative returns ≈ +32 pts).
- **Choices are words, not numbers** (`style: neat | firm`), so a small model can't get a number wrong.
- One LLM call writes the spoken reply first (streamed to TTS) and then the tool call -- one model,
  so what it says and what it does can't disagree.

### 2. The motion gate
Every arm / gripper / base motion goes through it (Auriga's admission gateway ≈ our master plan's
lookahead verifier + sensor-driven control):
1. **Find**: item pose (perception; ground truth from the sim until Phase 4) + its SkillPackage.
2. **Rehearse**: try N grasp variations in MuJoCo, keep the safe ones.
3. **Run in stages** (approach → close → lift → retreat), each with an expected result
   (e.g. gripper ≈ 90 mm after close, item rising with the hand).
4. **Watch** torque / gripper all the time; on a mismatch stop safely there.
5. **Report**: "Stopped at lift: gripper 20 mm, expected 90 mm, burger slipped. Arm in safe pose."

Speed / joint / collision limits live inside the gate; personas can ask for "fast", the gate caps it.

### 3. Three speeds
| Lane | Time | Who | Example |
|---|---|---|---|
| Reflex | < 0.4 s | fixed rule, no LLM | customer talks mid-motion or says wait/stop/actually → arm slows and holds |
| Routines | seconds | pre-built sequence, no LLM | `fetch("soda")` = go_to drinks → look → pick → go_to counter → place on tray |
| Thinking | 1–2 s | LLM | something new was said, or a routine gave up |

- Routines are bigger tools. They run without the LLM and raise **Unsure** (RAX's
  compile-and-escalate) when a receipt isn't the expected one, e.g. "pick missed twice".
- While the LLM thinks the robot isn't frozen: the character layer plays a nod / sigh / glance
  (the master plan's "mask the latency").
- MVP routines are hand-written; later they're compiled from successful runs and admitted only
  if they pass the twin's seed tests (GaP: keep an edit only if it doesn't regress on fresh scenes).

### 4. Training data from the twin
1. A teacher (chosen by test, see `docs/teacher_plan.md`; Claude only after a legal check) drives SimG2 through exactly the same tools, receipts and prompt;
   a scripted customer orders and changes orders; seeds vary the booth; all three personas.
2. The twin injects trouble mid-run (item moved, grasp slip, blocked path, interruption) and keeps
   the recoveries (Guava's recovery branches drove generalisation to unseen tasks).
3. **The twin grades, never the brain**: right items on the tray, nothing dropped, no safety hits,
   persona behaviour as specified. Only passing runs are kept (models falsely claim success often).
4. Fine-tune the on-robot model on those turns; compare student vs teacher in the twin.

Measure plain prompting first -- our tools are higher-level than Guava's, so training may not be
needed for the MVP. Teacher runs cost API money; check before generating thousands.

**Gap log (what the brain wanted but couldn't do).** Every refusal for a missing tool, an item it
can't name, a request not in the job file, or a step with no skill is written to one log with the
moment it happened; a `cant_do(what, why)` tool lets the decider flag a gap explicitly ("napkins
asked for, no pick skill") instead of quietly working around it (it still tells the person in
words). A report after bench / twin / real runs counts them ("napkins 14x, no skill") and becomes
the priority list for new skills (Vid2Sim) and new job-file entries. It changes no decisions, so
bake-off scores carry over. Real-robot visits log state -> decision -> result the same way and
join the teacher runs as training data.

### 5. What the model sees each turn
```
[fixed, cached]  persona (who you are, how you talk, how you decide), tool list, job description
[state, fresh]   Order: soda (changed from burger, change #1)   In hand: burger_1
                 Known: soda_1, soda_2 @ drinks (0.9) · fries_1 @ ? (0.3, not sure)
[recent]         last 4 turns in full + a short rolling summary (SenseNova: +5.6 pts, -66 % tokens)
[skill notes]    "burger box: grab across the short side" (only items involved)
```
- Memory decay as in the master plan: confidence halves every `spatial_decay_half_life_sec`; below
  0.4 the model is told "not sure where" and calls `look` (that's how a forgetful persona loses items).
- Personas plug in at four spots: the prompt (voice + one-line decision rule, e.g. "on a change,
  finish the item in hand first"), default tool choices (neat / firm / bin, speed), memory decay +
  grudge counter, character clips.

### 6. Models: one decider, many specialists
No team of LLMs talking at runtime (each hand-off costs seconds; papers found extra agents rarely
help; two models can disagree). Different models for different jobs:

| Role | What | Where |
|---|---|---|
| Decider + talker | one fast LLM: reply + tool call | Thor |
| Reflex | VAD + wait/stop/actually detector, no LLM | Thor |
| Ears / mouth | STT, end-of-turn (Smart Turn), TTS -- built | Thor + voice board |
| Eyes | detector + segmenter → 3-D items (Phase 4) | Thor |
| Backup thinker (optional) | bigger local model, only when a routine gives up and the decider is unsure | Thor, rare |
| Teacher | Claude in the twin: training data, build / fix routines | Mac / cloud, never on the robot |

**Vision in the decider (stage 4, on demand).** The decider reads a text state; the Eyes turn frames
into 3-D items (the grab needs exact poses a chat model can't give). Gemma 4 / Qwen3.6 also take
images, used as a tool, not every turn (an image is ~250-1,000 tokens, +0.5-3 s on the Thor):
`check(what)` before a hand-over ("burger and soda on the tray, nothing tipped?" -- a second opinion
beside the receipts, since models claim success falsely), customer cues words miss (pointing,
"that one", someone waiting), naming unknown items (feeds the gap log), and later "is the towel
folded?" for laundry. Scored in the twin like everything else.

Thor has lots of memory (128 GB) but limited memory bandwidth, and decode speed scales with the
*active* weights. **Measured on the Thor 2026-11-28** (llama.cpp, Q4_K_M, all on GPU, ~2,100-token
context page read fresh each time; voice server + a compile running alongside, so slightly
pessimistic; script + log in `~/roplay_data/models/`):

| Model (4-bit) | Memory | Read 2.1k-token page | Write | 60-token decision | Verdict |
|---|---|---|---|---|---|
| Qwen3-4B | 2.5 GB | 1.05 s (~2,000 tok/s) | 42 tok/s | 2.5 s | fastest; maybe too weak untrained |
| Qwen3-8B dense | 5.0 GB | 1.9 s | 27 tok/s | 4.1 s | **drop**: slower *and* weaker than the MoE |
| Qwen3-30B-A3B MoE | 18.6 GB | 1.8 s | 38 tok/s | 3.4 s | **favourite**: writes nearly as fast as 4B, much smarter |
| 27–32B dense | ~16–20 GB | — | ~5–8 (est.) | ~10 s | too slow for a waiting customer |

Lesson: reading the context page costs as much as writing the answer. Keep the fixed part (rules,
tools, persona) as a stable prefix so the server caches it, and only the new lines get read each
turn. That should take most of the 1–2 s away. Also keep the decider's output short (a tool call, not prose).

The GPU is shared with the 100 Hz servo, perception, MuJoCo rehearsal and speech, so a big model
also slows those. Pick by bake-off (Phase 3 step 1), not by guess.

### Research basis
From "A bunch of robot harnesses" (29 papers, 2026; numbers self-reported):
Guava (4B tool-calling agent distilled from a frontier teacher in sim; semantic tools + per-action
replanning + informative returns), Auriga (one admission gateway, staged tolerances, receipts),
RAX (compile and escalate via `Unsure()`, verified skill library), GaP (rehearse randomised scenes
in sim, keep non-regressing edits), Agent as Policy (robot moves while the agent thinks, batched
motions with stop-on-anomaly), AMP1 (built-in skills help weak models, hurt strong ones), RPent
(frozen learned policy as a retryable tool; task memory with symbolic lookups), Controlled Study
(per-skill feedback), SenseNova (short history + rolling summary), JustRUA / Embo-Harness (accurate
3-D positions matter most), HexaShell (task-specific code overfits; keep the harness thin), SayDo /
"Refuses in Chat, Complies with Arms" (LLMs are less safe with arms → safety stays below the LLM).
Also from that list: Embodied Turing Machines (measured state + verified code, no model at test
time, 70 % on RoboDojo), ASPIRE / RoboSkill / RATs / PhysEvo (agent-refined skill libraries),
RoboARCade (false success 24-39 %).

Video and cloth (2026 search, 2026-11-29): Video2Sim2Real (arXiv 2606.08828: one human video →
digital twin → refine at object-centric keyframes → policy; rigid only), Real2Gym (2609.37089:
demos → reusable skills, physics-checked), ORION (single video → object-centric plan, AuRo 2026),
FloMo (2611.05062: 3-D scene flow as the bridge from human video), survey 2604.27621 (robot
learning from human video), FoldNet++ (2609.12433: 120k synthetic folding episodes + keypoint
folder), Instant-Fold (2606.04269), simulator-in-the-loop cloth refinement (2606.24552).

## The procedural digital twin

A MuJoCo model of *our* G2 and a **generator** that builds a different fast-food counter every run.

**Robot side (fixed — always our AgiBot G2 + OmniPicker, built from its embodiment profile):** G2 MJCF from the robot's own URDF + meshes,
real joint limits and margins, OmniPicker with the measured width table, joint impedance gains
(kp/kv from the probe), head RGB-D and wrist cameras at the measured intrinsics/extrinsics
(depth offset included), 100 Hz / 50 Hz command rates and the 15 ms watchdog, mobile base with
simulated LiDAR.

**World side (randomized per seed):**
- Layout: counter height/size, station positions (tray, bin, prep area), robot start pose.
- Items: soda cups, burger boxes, fry cartons, trays — count, position, rotation, clutter.
- Physics: size ±10 %, mass ±20 %, friction ±20 % (master plan's DR range).
- Sensors: depth noise and holes, color/lighting changes, camera pose error a few mm/deg.
- Robot errors: base stops a few cm off target, joint tracking error like the measured 6 mrad.
- Events: interruption at a random moment, item moved while robot looks away, customer repeats.

**What it tests:** run the full demo script for many seeds × 3 personas and count success,
interruption response time, collisions, safety-limit hits, memory misses, and where failures happen.
Mac CPU runs plain MuJoCo (sequential); the Thor runs batched MuJoCo Warp later.

Note: the vendor's whole-body IK is only on the robot. The twin uses our own IK, so sim and real
arm paths will differ slightly — the twin tests robustness, it doesn't predict exact motion.

## Roadmap (2026-11-29): from the fast-food demo to a generalist

The fast-food counter is demo 1. The goal is a generalist: any items, then other demos such as
folding laundry. We keep the master plan's idea -- **human video → Vid2Sim → a library of
robot-free SkillPackages → retrieve, adapt, rehearse, run** as the main line. **2026-12-02: the
"no VLA" rule is lifted.** We try learned options too (fine-tuned VLA, world models, learned grip
scoring, trained on AgiBot World's real G2 data plus our own logs) and compare them against the
skill stack on the same items; any learned policy still runs behind the motion gate.

**Why this is still the right bet (2026 evidence, numbers self-reported):**
- Measured state + verified programs beat learned and LLM policies: Embodied Turing Machines (no
  model at test time) 70 % on RoboDojo's 42 tasks vs 31 % best leaderboard / 22 % GPT-6 Astra;
  GaP / RHO compile, rehearse in sim, then run with no LLM. That is our runtime.
- Skill libraries are now improved by agents in sim, not trained as weights (ASPIRE, RAX,
  RoboSkill, RATs, PhysEvo). They start from nothing; we start from human video.
- Failures are millimetres, not decisions (Auriga, Embo-Harness, JustRUA) → calibration and 3-D
  accuracy are core work.
- Video → sim-checked skills is an active line (Video2Sim2Real, Real2Gym, ORION 2026), but each
  ends in a per-task trained policy. None keeps a reusable library adapted live inside an
  interactive agent -- that combination is ours.
- Cloth is moving to keypoints (FoldNet++: 120k synthetic episodes + keypoint folder across robots;
  Instant-Fold); no 2026 system found that folds from human video only -- an open gap.
- Agents claim false success 24-39 % of the time (RoboARCade) → the twin grades. Hazardous actions
  rise 14 % → 47 % under robot control (SayDo) → safety stays below the LLM.

**What's new in the design:**
1. **SkillPackage 1.2 = keypoints + constraints.** A skill names keypoints on the object and what
   must hold ("keypoint A follows this path", "corner A ends on corner B", "stays upright").
   A rigid object is keypoints that move together; cloth is keypoints that move on their own.
   Mesh / primitive / contact fields stay as the rigid special case. Agree with Person A first.
2. **Skill refinement loop (our twist).** Vid2Sim gives a draft (what to do, keypoints, rough
   contacts); offline, Claude rehearses it on randomised twin seeds, edits parameters, constraints
   and check code, and keeps only edits that don't regress (GaP / ASPIRE style). The video gives
   the *what*; agent + twin make the *how* robust.
3. **Runtime unchanged in spirit:** the LLM picks skills by name; skills run as verified programs
   over measured state through the motion gate. But `pick` must actually read SkillPackages --
   today `motion/stance.py` derives grasps from shape alone and bypasses the library.
4. **Train only where nothing off the shelf fills a gap** (RTX 5090 laptop to iterate, H100s for
   big runs): skill adapter (unseen items), cloth keypoint model (laundry), decider distillation
   (only if the bake-off falls short). VLA / world-model baselines are now in scope (see above).

### Stages
> **Superseded 2026-12-01 by `docs/roadmap.md`** (demo 1 = stationary grasp-anything, demo 2 = mobile fast food, Vid2Sim as a parallel track). The table below is kept for history.

Each stage ends with a check that proves it; the Phase sections below hold the details.

| # | Stage | What | Done when |
|---|---|---|---|
| 1 | **Skills drive the runtime** *(now)* | SkillPackage 1.2 schema (draft → Person A); port the 8 hand-written packages; `pick` / `place` = retrieve (tags + shape) → adapt (map keypoints / contacts onto the live object; the grab planner does this for primitives) → rehearse → staged run → receipt | Twin tests pass with grasps coming from packages; editing a package changes the grasp with no code change |
| 2 | **Brain + demo 1 in the twin** (Phase 3) | Contracts: tools + receipts; perception output = object {name, mask, points, pose, shape: primitive \| mesh \| keypoints \| unknown, confidence}. Bake-off, routines + lanes, personas, twin grader, second job file | Burger → soda across 3 personas in SimG2, graded by the twin, ≥ 80 % of seeds |
| 3 | **Skill refinement loop** | Claude-in-the-twin edits draft packages, keeps non-regressing edits, logs every edit + score. Test on hand-written packages deliberately broken the way video breaks them (contacts ±1-2 cm, wrong size, bad approach) | Broken packages recover to the hand-written success rate; time and API cost per skill measured |
| 4 | **Seeing for real + calibration** (Phase 4) | Open-vocab detection + SAM masks + depth → object points → primitive fit or keypoints; depth → colour registration; depth error model. Calibration as its own workstream: camera → base, depth vs distance, TCP / fingertips, reach grid | Twin runs on perceived items, not ground truth; real head frames put items within 1 cm at 0.8 m |
| 5 | **Demo 1 on the robot** (Phase 6) | RealG2 runs the same brain; MJWarp rehearsal timed on the Thor; real perception models; GPU gate re-run | Same script on the real counter, 3 personas back to back, e-stop person present |
| 6 | **Generalise rigid items** | Train the **skill adapter**: match keypoints from a library object to a new one + score the grasp; trained in the twin on procedural / downloaded objects (H100s). Second embodiment in sim (RB-Y1 or another gripper). One public benchmark through our harness (RoboDojo or LIBERO-PRO, pick by adapter effort) | Success on a held-out object set; the same packages work on the second embodiment; a public score next to the published ones |
| 7 | **Deformables → laundry demo** | MuJoCo flex cloth in the twin; **cloth keypoint model** (FoldNet++ data + our renders, 5090 / H100s); fold = keypoint skill drafted by Vid2Sim from human folding video (needs keypoint tracks from Person A) and refined in stage 3's loop; look again after every fold; success check | Towel then T-shirt folded in the twin, then on the robot |

**In parallel:** voice (own track); robot visits (spirit level, 30° turn for the LiDAR self-map,
real can pick at ~0.8 m, burger box / cup / tray frames, base retest, torso / reach); Person A's
Vid2Sim. Decider distillation (teacher runs → fine-tune) slots in after stage 2 only if needed.
The brain's gap log (what it wanted to do but had no tool / skill for) feeds Vid2Sim's priority
list from stage 2 on.

**What we want to be able to claim** (things an end-to-end VLA can't, measured in the twin + real):
a new skill from one human video in hours with no robot demos; the same package on a second robot
or gripper with config only; unseen items via retrieve + adapt; every motion rehearsed, halts in
< 400 ms and explains why; an interactive persona that handles order changes. For laundry the
claim is "from a few human videos, on two robots, explains its failures" -- not raw parity with
teleop-trained folding.

**Benchmarks** (from the 2026 harness list; numbers self-reported):
- **RoboDojo** (main): 42 bimanual tasks (the G2 is bimanual), public leaderboard of 40+ policies,
  not saturated (VLAs / leaderboard ~31 %, GPT-6 Astra 22 %, best code-library harness 70 %, Fable
  5.2 65 %); most 2026 harnesses report it, so it's the common yardstick.
- **Embodied First Exam** (breadth): 1,156 tasks on 47 robots in containers with an outside grader,
  best agent 34 % on the hard core -- fits the "skills aren't tied to one robot" claim.
- **Inspect Robots** later, for auditable real-robot runs; **FoldNet++**'s eval set at stage 7.
- Skip CaP-Bench (99 %) and LIBERO-PRO (87-99 %): saturated.
- Check before committing: RoboDojo's simulator and how much adapter work our harness needs.
  None of these measure learning from video, so we also report our own: skills per video,
  held-out objects, second embodiment.

**Open decisions:** (a) Person A: SkillPackage 1.2 and whether Vid2Sim will output keypoint tracks
for deformables. (The OmniPicker pinches fabric like any parallel gripper; dexterous hands later.)

**Progress.** Stage 1, 2026-11-29: schema 1.2 (`storage/schemas.py`: `Keypoint`, `Grasp`,
`Constraint`, `Stage`, `symmetry`; 1.1 packages still load), the 8 packages ported (fixed: fry
carton pads were 2 cm inside the 9 cm box), `skills/adapt.py` (retrieve by label; keypoints near
a face keep their distance to it, middle ones scale; done after the symmetry turn so a non-square
box keeps its pads on the faces), `motion/skill_grips.py` (grasp x symmetry turn x tilt x roll ->
grip options), `GrabPlanner.plan(skill=, extents=)`. The planner now also checks a grip's
180-deg-rolled twin when the first fails (the reach maps can't tell them apart). Same success as
the shape-only planner: booth seeds 0-7 46 vs 47 items (one gained, two lost, all marginal
search cases), far fry carton 18/18 docking poses; far-carton pick in SimRobot passes with the
skill found by label. Place / discard / slide now run from their packages too (stage 2c).

Stage 2, 2026-11-29: contracts (`Receipt`, `PerceivedObject` in `storage/schemas.py`),
`orchestrator/world.py` (beliefs from receipts only, persona memory decay, state block),
`orchestrator/tools.py` (names-only tools, bad names refused with the choices). `sim/skills.py`
runs them on the twin: look (twin truth behind the perception contract), pick, carry while
driving (torso upright with hands still, item raised clear, hand inside the footprint, base
squared to the table before backing off), place on tray / table (free spot, far side of the tray
first; the skill's carry / lower heights; checks it landed upright where intended), discard
(drives to the bin, drops over its near side), hand_over (pinches the near rim from above and
slides the tray 25 cm; riders must stay on). Rookie order (fries -> tray -> slide), Hothead (firm
drop, assertive slide) and Slacker (burger -> bin) all run clean in the twin.
Fixed on the way: a lean left the torso bent for the next drive (hands hit the next table); the
IK now has a `held` list (a held item may touch the palm; riders on a slid tray move with it);
the tray was modelled 6 mm too tall. The rim pinch exists because pushing the 26 mm rim from
outside would put the fingertips ~4 mm off the table (the TCP is ~1.6 cm above the fingertip end).
Known gaps: the twin's gripper reads ~15 mm wide on a 9 cm box (calibration item 1, so a burger
receipt says "looser than expected"); the held item itself isn't collision-checked while
carried / placed (only the hand is).

Stage 2d/2e, 2026-11-29: decider (`orchestrator/decider.py`, any local OpenAI-style server;
qwen3.5:4b on the Mac drives the tools for all three personas, 2-8 s per step there) + brain loop
(`orchestrator/brain.py`), `order` tool + `fetch` routine, and the **reflex lane**
(`orchestrator/reflex.py`, `session.py`): the twin's scripted customer speaks at a time or at a
robot stage; 0.25 s after onset (modelled detector delay) the control tick raises `Interrupted`,
everything holds, the persona's clip plays (no LLM), the running skill reports where it stopped
and what's in the hand, and the words reach the decider when transcribed. Demo scene with
scripted decisions: "Actually, a soda instead!" mid-lift -> held 0.25 s after onset (target
< 0.4 s); Slacker runs clean end to end (burger -> bin, soda -> tray, slide). Fixes on the way:
perception by where items are (not their starting station); held grip stored in the gripper frame
(a world-frame rotation went stale after a 90 deg drive); grab glides onto the rehearsed pre-grasp
joints and won't close if the hand is > 1 cm off the grasp point (backs off, receipt says so).
**All three personas now run the demo scene end to end in the twin** (scripted decisions,
`tests/test_sim_skills.py::test_demo_scene_burger_then_soda`): held 0.25 s after the line, the
persona's clip, Hothead firm-drops the burger on the tray and slides assertively, Rookie sets it
down neatly then fetches the soda, Slacker bins it; every tray slides 22-25 cm with its riders.
What fixed the rest: straight moves are now rehearsed as joint paths (IK every cm from the last
solution, one arm shape) and the robot servos exactly those joints -- streamed IK used to stall
or wander onto another arm shape, so execution disagreed with the plan (tcp errors now 0 mm);
riders on a tray only move with the hand once the pinch closes (before that the arm avoids them);
after letting go the hand rises clear of the item's top, then retreats in close to the body.
Next: the model bake-off (the LLM making these decisions), then the twin grader; free-space
paths between arm poses are still straight streams (fine after a retreat, not in clutter).

Stage 2f, 2026-11-29: **bake-off + twin grader.** `orchestrator/bakeoff.py`: 27 scripted episodes
(plain orders, the mid-lift change for every persona and 3 item pairs, a missed pick, "and fries
too" mid-fetch, off-menu, chit-chat) run through the real `Brain` loop on an instant backend; every
decision point is kept as a situation (129) with the calls that count as right. Two scores: each
situation on its own, and whole episodes driven by the model, graded from the backend's end state.
`scripts/bakeoff.py` runs any OpenAI-style server. `sim/grader.py` grades twin runs from MuJoCo
truth (tray contents + slide, bin, floor / tipped, health log, hold < 0.4 s, persona clip /
confirms / pushes back / terse); `scripts/grade_twin.py` sweeps seeds x personas.

Results on the Mac (M5, 24 GB, Ollama, `reasoning_effort: none`; latency is per decision with the
whole history re-read, so slower than a warm prefix cache on the Thor):

| Harness version | qwen3.5:4b right calls / episodes | qwen3.5:9b right calls / episodes | 4b / 9b median s |
|---|---|---|---|
| v0 as built | 60 % / 56 % | -- | 1.2 / -- |
| v1 place + hand_over drive themselves, item words, recovery tools hidden until trouble | 88 % / 74 % | 86 % / 78 % | 1.5 / 2.3 |
| v2 + "To do" line in the state block | 97 % / 85 % | 86 % / 89 % | 1.7 / 2.0 |
| v3 + one nudge if it stops half done, repeated call skipped not fatal | 99 % / 89 % | 85 % / 85 % | 1.8 / 2.5 |

Lessons: the harness mattered far more than model size (60 -> 99 % with the same 4B). Small models
fail at bookkeeping (forgetting the hand-over, placing from the wrong station, re-calling a tool),
so the harness keeps the books (To do line, tools that drive themselves, fetch refuses items not on
the order) and the model keeps the judgement (what to say, what to do with an unwanted item). The
9B is slower and *worse* on persona rules (bins the Rookie's item 3 times out of 3 in v3). Left for
the 4B: the Rookie sometimes asks "anything else?" instead of handing over. The ~30B MoE favourite
doesn't fit in 24 GB: run the same script against the Thor's llama.cpp server or an H100.

v4 (fetch writes the order if none, refuses items not on it; same failure twice says so; "only
order what was asked"): qwen3.5:4b 96 % of episodes. **With qwen3.5:4b deciding in the twin, the
demo passes the twin grader on seed 0 for all three personas** (same results as the scripted run).

**Twin sweep (scripted decisions, seeds 0-9 x 3 personas): 11/30 = 37 %** (bar 80 %). The brain
isn't the bottleneck any more; motion in random scenes is:
- 14 of 19 failures: burger boxes with a short side >= 9.5 cm get no clear grip (12 cm opening
  minus ~1 cm of inner finger link per side). The twin makes them 9-11 cm (10 cm +-10 %).
  **Need the real burger box size**: if the real ones are ~9 cm, the twin's range is wrong; if
  they're 10 cm+, the OmniPicker needs a different grasp (corner / diagonal pinch, or a push).
- tray placing (seed 7): no free spot for the second item / tray 3.5 cm out of reach with the burger;
- a neat place left the burger tipped (seed 1 Rookie);
- carrying to the bin, the base was blocked for 5 s (seed 1 Slacker).
Fixed on the way: up to 3 distinct stances per grip go to the IK check (seed 1's far burger);
fetch tries the next item of the same kind when one can't be reached.

Stage 2g, 2026-11-29: **the job lives in the job file (generality check).** The brain's layers were
general, but the top one (tools + working rules) still named the tray, the counter, the customer and
the order in code. Now `configs/roles/<job>.yaml` carries it: `menu` (what can be asked for),
`deliver` (tray / bin / a station), `finish` (hand_over / none), `words` (request / items / who) and
the job's `rules`; the tray's station comes from the venue. Fast food's prompts and tools are
byte-identical to before (all 129 situations + 36 hard episodes), so bake-off numbers carry over.
Second job: `tidy_up.yaml` ("the lead names old items, bin them", no hand-over), same props, **no
code changes**: qwen3.5:4b 6/6 on its episodes. In the twin the brain side works (right receipts and
To do lines; fries really end up in the bin), but motion to the bin is weak: dropping over the bin
misses by ~5 cm from some stances, the carry to the bin gets blocked -- the same failure kinds as the
fast-food sweep, met more often because this job uses the bin every time. Not yet: sauce cups /
napkins (the plan's examples) have no pick skill -- they come from Vid2Sim or stage 6's adapter.

Stage 2h, 2026-11-29: **decider bake-off on the Thor** (llama.cpp Q4_K_M, thinking off per request,
`scripts/thor_bakeoff.sh`; main = 129 situations / 27 episodes, hard = 36 episodes, run twice).
Harness frozen during the comparison.

| Model | Kind | Main calls / episodes | Hard pass 1 / 2 | Median / p90 s | Notes |
|---|---|---|---|---|---|
| Qwen3.6-27B | dense | 96.1 % / 88.9 % | **80.6 / 80.6 %** | 3.87 / 5.78 | smartest, ~4x too slow |
| Gemma 4 26B-A4B | MoE | 96.1 % / 85.2 % | 75.0 / 69.4 % | 0.97 / 1.90 | |
| Qwen3-30B-A3B-2507 | MoE | 89.1 % / 85.2 % | 72.2 / 72.2 % | **0.69 / 1.19** | never cancels (0/3) |
| Qwen3.5-4B | dense | 96.9 % / 81.5 % | 66.7 / 63.9 % | 0.75 / 1.20 | baseline (earlier run: 100 % / 75 %; runs vary) |
| Gemma 4 12B | dense | 96.9 % / 96.3 % | 72.2 / 72.2 % | 1.94 / 10.36 | invalid: 22 replies still hit the token cap |
| Muse Glimmer 30B | -- | -- | -- | -- | dropped: thinks regardless, ~46 s episodes, no tool calls |

Every model fails `second_order` (new order after a hand-over) and `part_off_menu` almost always, and
`keeps_failing` often -> those are harness wording / retry-cap problems, not model ones. Robot side:
`joint_cmd_latency_warn_count` rises ~60k/min at the same rate with and without a model loaded
(background, not the LLM); `loop_interval_warn_count` +1 over all runs; a model adds 6-10 GB, the
Thor keeps >= 53 GB free. Next, in order: (1) fix second order / off-menu wording + a retry cap on
the same failure; (2) rerun the fast models plus Qwen3.6-35B-A3B (normal and MTP), Nemotron 3 Nano
30B-A3B, and Qwen3.6-27B with the 4B as a speculative draft; (3) System One experiment: an open
decision model (Laya, 421M, ~33 ms) sorting each line (order / change / cancel / chat / stop + items)
in front of the LLM, confident -> act, unsure -> LLM, and a one-pass typed-decision layer on
Qwen3.6-27B; the choice lists come from the job file, so it stays general. Fine-tune (teacher runs ->
LoRA) only if the hard set is still well under ~85 % after that.

Round 2, same day, after the harness fixes (a repeated item after a hand-over is flagged in the
receipt; `order` keeps what's on the menu and reports the rest; the job rule no longer says
"off-menu -> no tool"; retry cap of 4 failed picks per item):

| Model | Main calls / episodes | Hard pass 1 / 2 (round 1) | Median / p90 s |
|---|---|---|---|
| Qwen3.6-27B (+4B draft) | 96.1 % / 92.6 % | **94.4 / 97.2 %** (81 / 81) | 3.87 / 5.98 |
| Gemma 4 26B-A4B | 97.7 % / 88.9 % | 86.1 / 86.1 % (75 / 69) | 1.07 / 1.82 |
| Qwen3.5-4B | 96.9 % / 88.9 % | 83.3 / 77.8 % (67 / 64) | 0.84 / 1.40 |
| Qwen3-30B-A3B-2507 | 92.2 % / 81.5 % | 77.8 / 80.6 % (72 / 72) | **0.72 / 1.25** |
| Qwen3.6-35B-A3B (new) | 94.6 % / 81.5 % | 75.0 / 80.6 % | 1.06 / 1.57 |
| Nemotron 3 Nano 30B-A3B (new) | 76.0 % / 40.7 % | 52.8 / 52.8 % | 0.93 / 1.30 |

The fixes lifted every model 6-17 points. Qwen3.6-27B is now near-perfect but still ~4 s per
decision: the 4B as a speculative draft loaded but gave no speed-up in this llama.cpp build (same
~8 tok/s; it also turns off prompt-cache reuse). Gemma 26B-A4B is the best at ~1 s; its remaining
miss is `second_order` 0/3 because it writes the customer's next line itself ("Customer: can I get a
burger too?") and acts on it -> next fix: stop the reply at "<Who>:" (the job file's word).
Control loop: `loop_interval_warn_count` unchanged (2) through all six runs. Ways to make the 27B
fast are what's left: an MTP / EAGLE draft, TensorRT Edge-LLM with NVFP4, or distilling it into
Gemma 26B / the 4B with teacher runs (it is now a good local teacher).

Round 3, same day, after cutting the reply at "<Who>:" (baf9cb2): **Gemma 4 26B-A4B 97.2 / 97.2 %
hard, 0.94 / 1.71 s** (main 96.9 % calls / 88.9 % episodes; `second_order` 3/3, only miss
`swap_one` 2/3; no token-cap hits). Qwen3.5-4B 72.2 / 83.3 % at 0.77 s (it misses `cancel`,
`two_sodas`, `part_off_menu` -- noisy, not the fix). **Decision: Gemma 26B-A4B is the demo-1
decider**, the 4B the low-memory fallback. With Gemma matching the 27B the two-model cascade
("Path 0") is dropped. Weak models (Nemotron, Qwen3-30B-A3B, Qwen3.6-35B-A3B, and the disqualified
Muse Glimmer / Gemma 12B) removed from the Thor.

Next for the decider:
1. Stop sequence in the request (`stop: ["<Who>:", "<Who> ("]` from the job file), so the model
   stops writing on the first token of an invented line; `_own_words` stays as the safety net.
2. Two new models in the 15-20 GB range: Qwen3.8-27B (Aug 2026, dense, newer 27B) and Inkling 2
   Mini (Thinking Machines, Nov 2026, 26.4B MoE / ~5.4B effective; its card admits it trails
   Qwen3.8-27B on strict multi-turn constraints). LFM2.5-24B-A2B is lower priority (thinking is
   always on, the reason Muse Glimmer was dropped).
3. Half-day test of TensorRT Edge-LLM (NVFP4 + MTP) for the 27B: NVIDIA's MLPerf Edge Agentic run
   shows Qwen3.6-27B at ~52 tok/s on Thor (14.7 ms/token, with cache reuse), i.e. ~1 s per decision
   instead of 3.9 s. **Done** in rounds 4-5 below, without Docker (`edgellm_llm.sh`). Docker is
   ready on the Thor anyway (2026-12-01: `agi` in the docker group, images on `/data/docker`, GPU
   seen in containers) if a later step needs a container.
4. Re-measure Gemma with voice + perception running.
5. Later, Path 1 (teacher runs -> LoRA): Gemma 26B-A4B LoRA needs >40 GB (Unsloth), so it trains on
   an H100, not the 5090; the 4B fits the 5090 in bf16.

Rounds 4-5, 2026-11-29/30: new models on llama.cpp, then **TensorRT Edge-LLM 0.12** (NVFP4 +
speculative decoding) on the Thor.

| Model / engine | Hard pass 1 / 2 | Main calls / episodes | Median / p90 s |
|---|---|---|---|
| **Gemma 4 26B-A4B, Edge-LLM, MTP assistant draft** | **97.2 / 97.2 %** | 97.7 / 88.9 % | **0.46 / 0.94** |
| Qwen3.8-27B, Edge-LLM (TRT 10.16), built-in MTP | 97.2 / 97.2 % | 93.0 / 88.9 % | 1.02 / 2.18 |
| Gemma 4 26B-A4B, llama.cpp + stop strings | 100 / 100 % | 97.7 / 85.2 % | 0.97 / 1.77 |
| Qwen3.8-27B (Aug 2026), llama.cpp | 97.2 / 97.2 % | 92.2 / 88.9 % | 3.60 / 7.39 |
| Inkling 2 Mini, llama.cpp | 16.7 % | 55.8 / 22.2 % | 11.05 -- thinks even at effort 0 (68 token-cap hits): out |

Edge-LLM halves Gemma's time (0.97 -> 0.46 s) at the same accuracy, and makes the 27B usable
(3.6 -> 1.0 s); `loop_interval_warn_count` unchanged. Gemma's one miss on both engines is
`swap_one` 2/3 (and the Rookie change-order rule, 0/3 on the main set). What it took on the Thor
(all without sudo; `roplay/runtime/g2/edgellm_llm.sh`, `scripts/thor_bakeoff.sh ENGINE=edgellm`):
- uv venv + the JetPack r38.4 TensorRT 10.13 debs unpacked (the image has no TRT Python / ONNX parser);
- Qwen3.5+ (gated-delta-net layers) crash the TRT 10.13 build (Edge-LLM issue #192): a private
  TensorRT 10.16.1 + CUDA 13.2 (sbsa repo) runs on the 13.0 driver (`TRT=16`); JetPack 7.2 ships 10.16.2;
- Jetson's `cudaMemGetInfo` counts page cache as used (8.8 GB "free" after downloads -> the autotuner
  ran out); the launcher drops our big files from the cache first (70.8 GB free);
- server in a memory-capped systemd scope (60 GB, no swap) so a build can't push out the robot stack;
- `--enable-context-reuse` (off by default); EAGLE + context reuse isn't supported on hybrid Qwen,
  so Qwen uses its built-in MTP layers;
- Edge-LLM has no Gemma 4 tool parser: the decider reads Gemma's own `<|tool_call>call:...` text;
- Edge-LLM 0.12 matches stop strings against the prompt too ("Customer:" ended every reply after one
  token): no stop strings there; the brain's `_own_words` cut covers invented customer lines.

Round 6, 2026-11-30: optimisation review. An outside agent's list was checked against the installed
Edge-LLM 0.12 and a live Gemma probe (1.6k-token prompt, 10 tools, 4 turns):
- **Context reuse works:** 1536 of ~1600 prompt tokens came from the cache from turn 2 on
  (`usage.prompt_tokens_details.cached_tokens`). But at this prompt size, prefill is cheap: the same
  request took 1.58 s with reuse and 1.53 s without. **Decision time is mostly output tokens:** about
  40 tokens in 1.5 s. The policy fields the agent named (`context_cache_lookup_policy` ...) are
  internal. The request field is `reuse_context`, on by default, and unknown fields get HTTP 400.
- **FP8 KV cache is NOT on:** the engines report `kv_cache_dtype=fp16`. Both checkpoints claim FP8
  KV, but Edge-LLM only honours that when the checkpoint has KV scale tensors, and these don't.
  Fixing it means re-quantizing with ModelOpt KV calibration. The win is small at our under-2k-token
  contexts.
- **Tree drafting is real** (`--draft-top-k`, `--spec-draft-step`, `--spec-verify-tokens`; DSpark and
  EAGLE-4 drafts are in the package). It needs an engine rebuild. Verification is lossless, so accuracy
  can't change; only speed needs measuring. Because reuse barely matters at our size, **Qwen can use
  EAGLE-4 without context reuse** (until now, that combination ruled EAGLE out).
- **First turn after idle is slow:** 1.4 s vs 0.3–0.6 s for later turns. Power mode is already MAXN;
  `jetson_clocks` needs root.
- **Not worth it / not applicable:**
  - Native bindings instead of HTTP: tens of ms at most, and the stop-string problem is in the engine,
    not HTTP.
  - "TRT-RTX JIT kernel cache": TRT-RTX is for RTX GPUs, not Jetson. Our engines are already cached on disk.
- The MLPerf "~40 % faster with tree drafting" figure is unverified here.

Next, decider speed, in order:
1. **Shorter spoken lines + stream text to TTS:** the biggest win, since time is output tokens. The
   decider streams; the first clause goes to TTS while the tool call finishes. The TTS side is the
   voice session's (their files); the decider side is ours.
2. **Warm-up request at server start + cheap keep-warm ping** (no root). Ask the robot owner about
   `jetson_clocks`.
3. **Tree drafting on Gemma** (`--draft-top-k 2..4`): rebuild, re-run the bake-off, compare
   median/p90. **Qwen with EAGLE-4** (reuse off) vs built-in MTP.
4. **FP8 KV** only if prompts grow (more jobs and tools) or the concurrent load test shows memory
   bandwidth contention.

Results, 2026-11-30/12-01. Measured on the Thor itself (`~/roplay_bake`, 129-step set). The robot's
own camera AI (`cosine_runner camera_copilot`, 5.3 GB of GPU memory) was running. That is likely why
the plain baseline is now 0.70 s, not round 5's 0.46 s; streaming, the ssh tunnel, nice and clocks
were ruled out.
- **1. Streaming speech** (`Brain._decide_speaking`, `bakeoff.py --stream`): same accuracy. The first
  phrase comes at 0.57 s, against 0.70 s for the whole decision; the slowest 10 % go from 1.45 to 0.82 s.
  Lines were already short (17 output tokens median, about 27 ms each), so no prompt trimming.
- **2. Warm-up:** the launcher sends one greedy request at start. Idle for 10–120 s costs nothing, so
  no keep-warm ping. Clocks are already locked at max (performance governor).
- **3. Drafting:**
  - Chain length 3 / 6 / 8: about the same (0.69 / 0.70 / 0.76 s).
  - Gemma's tree drafting only runs greedy (temperature 0).
  - At temperature 0: chain 0.72 s (first words 0.59); **tree 4×6 (`draft_top_k 4`, `verify_tokens 32`)
    0.64 s (first words 0.49), p90 1.57 → 1.36 s**, same accuracy (96–97 %). That is about 11 %, not
    the quoted 40 %.
  - Open: is temperature 0 acceptable for the decider? It gives repeatable tool choices, but the same
    line in gets the same reply out.
- **4. FP8 KV:** deferred, as planned (small contexts; needs a re-quantized checkpoint).

Robot-wide items from the same list:
- **Pin the 100 Hz servo loop** (SCHED_FIFO / isolcpus): needs root and touches the vendor stack.
  Do it only if `loop_interval_warn_count` moves in the concurrent LLM + voice + perception test; so
  far it never has.
- **Voice on Edge-LLM** (ASR/TTS endpoints, `serving_audio.py`): passed to the voice session.
- **Zero-copy camera path** (NITROS / NVMM) and **batched grip checks** (threads / MuJoCo Warp):
  Phase 4 and cluttered scenes, not now.

Round 7, 2026-12-01: Gemma vs Qwen3.8 beyond fast food (Edge-LLM on the Thor, camera AI running,
2 passes each; `results/bakeoff/thor-{jobs,rush,tools}-*`, table: `scripts/bakeoff_table.py --sets`).
All three sets are held out (nothing tuned to pass them). The new jobs are job files only.

| Set | Gemma 26B-A4B | Qwen3.8 27B |
|---|---|---|
| New jobs, clean speech (laundry, shelf, kitchen; 108) | 89.8 / 88.0 % | **97.2 / 97.2 %** |
| New jobs, messy speech (ASR slips, fillers; 108) | **68.5 / 71.3 %** | 63.9 / 65.7 % |
| Rush: harder fast food (30) | 83.3 / 86.7 % | **90.0 / 90.0 %** |
| Tools: café, 20 tools, conditional rules (30) | 90.0 / 86.7 % | **93.3 / 100 %** |
| Seconds per job episode | **3.1** | 8.7 |

- **Wrong actions are the real gap.** Qwen's messy-speech misses are mostly caution: it hears
  "serial" and asks "did you mean cereal?" (28–33 of its 37–39 messy fails took no action; the
  scripted customer never answers). Episodes where the robot *did something wrong*, out of 216:
  **Qwen 9–12 (~5 %), Gemma 25–29 (~12 %)**.
- Shelf restocking is the hardest job for both (Qwen 41/72: "serial / soap / waiter" makes it ask
  almost every time).
- Weak kinds: Gemma — two_same, instead, out_of_stock, or_else; Qwen — instead, part_off_list,
  many_changes. Both pass every chat episode (no action when none is asked for).
- No harness bugs found in this round's failures. The servo loop counters didn't move (0 warnings,
  `miss_joint_cmd_count` unchanged) over ~3 h of back-to-back decoding.

Decision (proposed): **distil Qwen3.8 → Gemma (teacher–student)** on twin-generated decisions over
many job files. Gemma keeps its ~2.8× speed; the target is Qwen's clean-speech accuracy and wrong-action
rate. Messy speech is handled outside training:
1. Pass the job's item names to the speech recognizer as hints (voice session), so slips rarely
   reach the decider.
2. Bench: count "confirm a doubtful word" as a pass, with a customer who answers.
3. Teacher data keeps Qwen's "ask when unsure" habit, as long as the ask names the likely item.
RL comes after distillation, on the remaining failure kinds, if needed.

**Decision 2026-12-01: training is parked until the MVP runs on the robot.** The MVP decider is
Gemma 4 26B-A4B NVFP4 on Edge-LLM, untrained, with streaming speech, default sampling (no tree
drafting) and the chain-6 MTP draft. The teacher study (`docs/teacher_plan.md`) waits until the robot
does a full order end to end.

Round 8, 2026-12-10: Qwen4-35B-A3B (Alibaba, 2026-12-04, Apache 2.0; MoE, ~3B active, plus a 20B
n-gram embedding table and 1 MTP layer; linear + sparse attention). Accuracy first, on llama.cpp
(ggml-org Q4_K_M, a separate llama.cpp b13146 build in `/data/roplay/llama.cpp-qwen4`; the bake-off
one is untouched), thinking off (`enable_thinking: false` + `--reasoning off`; its template rejects
round 1's `reasoning_effort: 0.0`). It never thought (no token-cap hits) and its tool calls parsed.
The harness has changed since round 7 (pick-retry golds, brain fixes), so Gemma was re-run as a
control on the same harness and engine (llama.cpp Q4_K_M, old build). Both ran on :18091 beside the
demo brain, which kept serving :18090 (`BAKEOFF_PORT=18091 scripts/thor_bakeoff.sh`, `SETS=`).
Results: `results/bakeoff/thor-*-r8*`.

| Set | Gemma 26B-A4B (control) | Qwen4-35B-A3B |
|---|---|---|
| Main calls / episodes | **96.9 / 85.2 %** | 91.5 / 85.2 % |
| Hard pass 1 / 2 | **97.2 / 97.2 %** | 80.6 / 83.3 % |
| New jobs, clean speech (108) | 76.9 / 76.9 % | **86.1 / 83.3 %** |
| New jobs, messy speech (108) | **63.0 / 63.9 %** | 57.4 / 60.2 % |
| Rush (30) | **90.0 / 86.7 %** | 63.3 / 60.0 % |
| Tools (30) | **96.7 / 96.7 %** | 80.0 / 80.0 % |
| Median / p90 s per decision (main) | 1.21 / 2.05 | 1.01 / 1.47 |

Wrong actions (failed episodes where the robot did something other than a gesture, round 7's count),
pass 1 / pass 2:

| Set | Gemma (control) | Qwen4 | (round 7, Edge-LLM: Gemma / Qwen3.8) |
|---|---|---|---|
| Jobs (216) | **26 / 28** | 28 / 30 | 25–29 / 9–12 |
| Rush (30) | **2 / 3** | 10 / 11 | 4 / 3 |
| Tools (30) | **1 / 1** | 4 / 3 | 3–4 / 0–2 |

- **Out: weak at multi-turn order keeping.** Rush `shift_of_five` 0/3 both passes (loses track over
  five customers), `count_fix` 1/3, `many_changes` / `same_again` 1–2/3; hard set `second_order`,
  `distraction`, `chat_then_order` 1–2/3 (says "coming right up" and calls nothing). More wrong
  actions than Gemma on every set (rush 10–11 vs 2–3).
- Its one win is clean-speech jobs (86 vs 77 %), still below Qwen3.8's 97 % (round 7); on messy
  speech it is the weakest of the four.
- 14 of its 174 failed episodes had a format slip (a bare `{"name": "order", ...}` JSON call or a
  "**" reply). Even all fixed, it stays well below Gemma; no parser change was made.
- Speed doesn't rescue it: ~1.0 s per decision on llama.cpp (35 tok/s decode), about Gemma's
  llama.cpp speed. Gemma's control ran while the llama.cpp build used the CPU, so its 1.21 s is a bit
  high. Step 4 (Edge-LLM) was not run: Edge-LLM 0.12.1 (2026-12-08) claims day-0 Qwen4-35B-A3B
  support with DFlash2 / DDTree drafts (our 0.12.0 only has the pre-release `qwen4_exp`). There is
  no NVIDIA or Qwen NVFP4 checkpoint, only community ones (e.g. RadixArk).
- Harness drift: on today's harness Gemma (llama.cpp) scores 77 % on clean jobs vs round 7's 89 %
  (Edge-LLM NVFP4). Engine and harness changes are mixed together here; to separate them, re-run the
  production Gemma (Edge-LLM) on today's harness before the next comparison with round 7 numbers.
- Robot: `loop_interval_warn_count` stayed 0 over all 14 runs. `miss_joint_cmd_count` rose +113 once,
  during a console motion run (17:32–17:36). The guard had frozen the candidate server and client
  then, so the misses came from that session. Otherwise it rose by at most +1 per run.
  `joint_cmd_latency_warn_count` climbed at its usual background rate.

Decision 2026-12-10 (user: yes): **Qwen4-35B-A3B is out.** It is about as fast as Gemma but weaker on the hard
set, rush and tools, and it makes more wrong actions. Gemma 26B-A4B stays the demo decider. The
weights stay on the Thor (`/data/roplay/bakeoff_models/Qwen4-35B-A3B-Q4_K_M-*`, 34 GB, plus the MTP
sidecar), and the separate llama.cpp build stays in `/data/roplay/llama.cpp-qwen4`.
The Edge-LLM Gemma re-run on today's harness is skipped for now (user, 12-10): Gemma stays either
way; run it before the next candidate is compared with round 7 numbers.


## Phases

Automated tests prove the rules (limits, persona choices, widths). 👀 marks the human checkpoints
for what tests can't judge (does it look right / feel right). Each comes with one command to run
and a short "what to look for" list; approvals get noted here.

### Phase 0 — Robot bring-up ✅
Probe, GPU gate, gripper calibration, `ee_nudge.py` (2 cm Cartesian move: 0.4 mm, waist still) and `character.py` (LEDs + head nod work; vendor `play_tts` fails -> our own TTS on the voice track) done 2026-11-27 -- see `g2_robot.md`.

### Phase 1 — Foundations (Mac) ✅
- Split pure math out of `g2common.py` (it imports the GDK at the top, so nothing imports on Mac).
- Embodiment profile for the G2 + OmniPicker; end-effector interface with the parallel-gripper adapter.
- `Robot` interface + `FakeG2` that rejects anything the real robot would reject.
- Rename personas to `hothead / rookie / slacker` (YAMLs + `persona_id`).
- Align schemas with the master plan: SkillPackage 1.1 (`physical_priors`, `mesh_uri`,
  `depth_mode`) keeping the OmniPicker fields; persona half-life decay, `MEMORY_MISS` at 0.4,
  episodic counters (interruptions, stashed, discarded); persona prompt add-on.
- Hand-write SkillPackages for the fast-food set: `pick_soda_cup`, `pick_burger_box`,
  `quick_place`, `firm_drop_on_tray`, `drop_in_bin`, `slide_tray_forward` (+ assertive).

Done 2026-11-26: `runtime/g2/g2math.py` (GDK-free), `configs/robots/agibot_g2_omnipicker.yaml` +
`roplay/embodiment/` (profile, `ParallelGripper`), `roplay/robot/` (`Robot` protocol, safety checks,
`FakeRobot` with limits / step cap / wrist / elbow / 15 ms watchdog), schemas 1.1 + Hothead / Rookie /
Slacker + half-life memory + episodic counters, 8 hand-written skills in `configs/skills/`
(`source: handwritten`, no sim numbers), empty packages for later phases, 26 tests.
G2 model sources: `AgibotTech/genie_sim_robot_model` cloned to `third_party/` (git-ignored).

### Phase 2 — Digital twin (Mac)
- G2 MJCF from the real URDF (copy URDF + meshes off the robot), OmniPicker contacts that can hold a cup.
- Our own arm IK; sim cameras + LiDAR at the real specs; mobile base.
- Procedural scene generator (seeded, reproducible) + `SimG2` backend.
- Built from the public `genie_sim_robot_model` xacro + our measurements first; tightened with the
  robot's own URDF and the calibration visit (below). Doesn't block on the robot.
- Progress 2026-11-26: robot model done (`roplay/sim/g2_model.py`, `roplay/sim/view.py`,
  `tests/test_twin.py`). Public model's arm/torso limits match ours exactly; its head limits are
  narrower (we use ours). OmniPicker = the official meshes and finger linkage; the twin takes the
  robot's gripper command as is (0 closed .. −0.785 open). Its fingertips open 34/67/98/124 mm at
  −0.2/−0.4/−0.6/−0.785 vs our ruler's 30/60/90/118, and pull back ~14 mm toward the palm when
  fully open. TCP = 1.5 cm behind the closed fingertips ≈ 14.3 cm past the flange (fingertip lengths checked on the robot 2026-11-30: 15.8 closed, ~14.4 open, ~12.4 cm gap).
  Real base = four steer+drive wheels (moves in any direction). Ready pose = IK to the measured
  rest flanges; the right one is only reachable to ~7 mm with the torso at its safe-range value,
  so the real rest torso pose probably differs. Twin runs ~35× real time on the Mac.
- 👀 **Check A — twin looks right:** viewer: G2 shape, joints bend the right way, gripper opens ~120 mm,
  a cup stays in the gripper when lifted.
- Progress 2026-11-27: gripper switched to the official OmniPicker meshes + linkage (👀 A: user
  approved the look). Scene generator done (`roplay/sim/scene.py`, `tests/test_scene.py`).
- Venues (`roplay/sim/venue.py`, `configs/venues/`, `tests/test_venue.py`): one venue file per
  place (room, tables, bin, stations with stand spots), shared by sim and, later, the robot.
  Stations: counter (tray; customer on the other side), drinks, fries, burgers, trash (bin beside a
  table). `demo_booth.yaml` = made-up 3x3 m booth until the real space is mapped (later stage:
  tape measure or LiDAR scan, then lined up with the robot's own map on a calibration visit).
  Props per station from `roles.yaml`; food items from the pick skills with DR size ±10 %, mass
  ±20 %, friction ±20 %. Two modes: our booth nudged a few cm per run, or made-up booths
  (2.6–3.6 m) for robustness. `check()`: no overlaps, robot fits at every stand spot, every station
  reachable from home. 500 seeds per mode pass; 60+60 settle with nothing moving or touching the robot.
- SimRobot (`roplay/sim/robot.py`, `tests/test_sim_robot.py`), 2026-11-27: the Robot interface on
  the twin. Same calls and safety checks as FakeRobot. Servo ticks step physics 10 ms; a gap over
  15 ms trips the watchdog and the arms freeze where they are. The gripper takes the raw command.
  `move_base_to` plans a path around the furniture (grid A*) and stops off by the scene's base error
  (1–4 cm). `go_to_station` = back away 0.42 m, tuck the arms (new TRAVEL pose: everything inside the
  footprint), drive to just short of the station, unfold, then dock (short precise roll-in,
  ~1 cm / 0.5° guessed). The trash stop stays tucked. Drives log any bump. Items are now also kept
  out of the strip the hands sweep over at every station (was only the start station), and venues
  must leave room to back away. Torso made 10× stiffer in the twin: arm moves were tipping it
  enough to drop the hands 1.2 cm. 20 booths × 5 stations: no bumps, nothing knocked over.
  To verify on the robot: real nav speeds/accuracy, whether a docking step exists, the travel
  pose, the real torso stiffness.
- Arm IK (`roplay/motion/`, `tests/test_ik.py`), 2026-11-27: same approach as the rd-rrc teleop IK,
  rebuilt on open-source `mink`. Used for sim AND real (we stream joints; the vendor's whole-body IK
  stays a fallback), so both move the same. Hand target in base_link; natural elbows = elbow pulled
  low/out in the null space (~11 cm lower than plain IK on counter targets); safety ranges, elbow
  cap and wrist rule are hard constraints; 2 cm gap to torso, other arm and scene; retries with a
  bent elbow when a straight elbow pins at its cap. ~20 ms per solve. `move_tcp` streams straight
  gripper lines through `robot.servo` at <= 0.3 rad/s. Finding: at 0.76 m tables, upright torso,
  comfortable reach is only ~0.65 m from the base (≈20 cm onto the table), top-down ~0.55 m; the
  current READY sits at the edge of reach (elbow nearly straight). Torso lean / taller tables
  extend it a lot (upright 0.65 m; lean 0.25 rad 0.75 m; lean 0.5 rad 0.90 m; +~0.1 m at 0.90 m tables).
- Reach without hard-coding (decided 2026-11-27; steps 1-2 built, 3-5 not yet). Lean, stand spot and
  grip angle are chosen per task from the model + real measurements, never fixed per station:
  1. Reach maps (main): offline, from the URDF/profile, for a range of torso poses: 3-D grid of
     where the gripper reaches comfortably and at which angles (score: elbow bend, distance from
     joint limits, effort). Robot-agnostic; fast lookup at run time.
     **Built** (`roplay/motion/reach.py`, 2026-11-27): ~1.8 M sampled safe arm poses per arm
     (uniform + nudges around the best), 5 cm cells x 48 approach directions, each keeping its
     best comfort score (joint margin, manipulability, elbow below shoulder, gravity effort) and
     that pose as an IK seed. Stored in the torso frame (arm mount), so one map covers every
     lean: transform the target with `torso_frame(model, profile, torso_q)`. Builds in ~75 s per
     arm, cached in `data/reach/` (rebuilds when the model/profile changes). Agrees with the IK
     reach table above (upright tilted 0.68 vs 0.65 m at 0.76; lean 0.5 0.92 vs 0.90 m). IK on
     map bins: score > 0.6 -> 85 % reached, 0.3-0.6 -> 75 %, < 0.3 -> 22 %; seeding the IK from
     the map: more reached and ~2x faster than from the ready pose. Limits: the other arm is left
     out (the IK checks it), lower torso contact + gravity only at upright, gripper roll not binned.
     `python -m roplay.motion.reach --png out/` draws comfort at table height for 3 leans x 4 grip angles.
  2. Stance choice per grab (main): pick torso lean + a small base shift (omni base) that make the
     target most comfortable; then the arm grabs with the torso still (predictable).
     **Built** (`roplay/motion/stance.py`, `grab.py`, 2026-11-27): a small cross-entropy search
     over the 5 torso joints + base shift (dx, dy, dyaw <= 25 cm / 0.35 rad), scored by the worst
     grab waypoint's map comfort minus torso/base motion; refuses stances with the centre of mass
     < 6 cm inside the wheels (placeholder until item 9b) or a base spot nearer anything than now;
     keeps the current stance when it's already comfy. ~0.5 s per grab. Then `verify_in_scene`
     runs the real IK (table, neighbours, other arm, gripper open, only the finger pads may touch
     the item) for the best stance of each arm x grip until one passes. `grab()` executes: re-dock
     shift, lean with both hands held still in the room (timed by the arm joint travel -- a
     lagging hand dropped onto the table and shoved the torso), straight pre-grasp / grasp / lift.
     Scene-aware (2026-11-27, `clearance.py`, `GrabPlanner`): every grip now has a full gripper
     rotation (approach + finger direction, both 180-deg rolls, side grips from 3 azimuths x 3
     tilts, top-down along the item's faces). A ghost of the real gripper meshes (opened to the
     item width + 3 cm) is swept through pre-grasp -> grasp -> lift in a tiny model of the nearby
     world (~5 ms per grip): grips that hit the table or a neighbour, or need anything but the
     pads touching the item, are dropped before the stance search. Findings: cups only clear with
     a level side pinch rolled so the wrist camera is on top (tilted, the palm meets the rim) or
     top-down; fry cartons top-down; 10-11 cm burger boxes often don't fit the 12 cm opening.
     Results: upright 0/6 demo booth, 1/39 random. GrabPlanner: 5/6 demo booth, 27/39 random
     (strict rules), 2.3-2.7 s per item. **In SimRobot from the real (noisy) docking spot: 5/6
     demo-booth items picked up and lifted 11-12 cm**, nothing else moved, no bumps, no safety
     faults; 20-28 s of robot time per grab.
     Faster + more reliable (2026-11-27): (1) lean and reach to the pre-grasp in one move (the
     other hand holds still), ending 4 cm behind the pre-grasp, then the slow straight approach --
     grabs 22-28 s -> 15-21 s; (2) when the real IK falls just short (<= 6 cm, nothing in the
     way) the base steps by the shortfall and retries -- the map's 5 cm cells / 30-deg bins were
     the cause of most misses (with collisions off they missed by the same amount); (3) torso
     motion cost per joint in the profile (`torso_motion_cost`: roll 0.8, turn 0.3, bend 0.15)
     -- full-limit side rolls gave awkward, laggy arm moves that brushed cups; (4) the IK plans
     around the gripper at its target opening (it opens while the arm travels; a closed-gripper
     model let the opening fingers knock a cup over); (5) `Robot.commanded_positions()` -- every
     stream starts from the last command, not the lagging measurement.
     A forearm-vs-table hint in the stance search was tried and dropped: no gain (26 vs 27/39,
     slower). The misses it targeted were really reach limits (fixed by (2)) and the arm meeting
     the robot's own torso while leaning (map checks that only upright).
     Results now: random booths 32/39 planned (2.5 s mean, max 10 s); SimRobot from the noisy
     dock on the demo booth + 2 random booths: 14/19 planned and **14/14 planned grabs lifted**,
     nothing else moved, no bumps or safety faults. Unplanned: burger boxes too wide for the
     12 cm opening, the far-corner cups.
     Open: (a) the gripper's real throat depth, pad length and wrist-camera side (calibration
     item 1) decide which grips exist; (b) speeds (lift, gripper waits) wait for the calibration
     visit; (c) arm vs own torso while leaning (map checks it upright only); (d) crowded cups need
     picking order (outer first).
  3. Whole-body IK (fallback): torso in the IK but expensive and slow, so it only moves when the
     arm alone can't reach comfortably.
  4. Grip choice: if a skill allows several grips (tilted / top-down / side), use the comfortable one.
  5. Calibrate toward the vendor: log how much AgiBot's own whole-body IK leans for the same
     targets and tune our scoring toward it.
  Over all of them: stability -- the centre of mass (with the heaviest item) must stay safely
  inside the wheelbase; the limit comes from real tests (calibration item 9).
  Sim before the visit: build 1-3, compare across many booths (success rate, time per grab,
  centre-of-mass shift), bring the comparison to the visit.
- 👀 Check B: passable for now (user, 2026-11-27); revisit with the real booth measurements.
- Sim cameras (`roplay/sim/sensors.py`, `roplay/perception/camera.py`, `tests/test_cameras.py`),
  2026-11-27: `Robot.camera_frame(name)` gives image + stamp + intrinsics + the joints and base pose
  at capture (no camera pose: the brain works it out with our FK + the profile mount, as on the
  robot, whose TF tree is empty). The twin renders head color + depth at the real sizes, 30 Hz
  stamps (color and depth share them), with the scene's flaws: camera module a few mm / tenths of
  a degree off its profile mount, depth Z16 mm with noise ~ z^2, readings lost at depth jumps,
  irregular hole blobs (scene draw 0-10 %; the real camera gave 85 % valid at the counter, the
  twin ~90-97 %), nothing under 0.15 m; color brightness/tint/flicker/pixel noise. Fixed on the
  way: the twin's camera principal point was mirrored in x (depth cx 3.25 px off; the color one is
  nearly centred so its test hid it). Depth + FK puts item tops within 2.8 mm (clean) / median
  3.1, max 7.4 mm (with flaws) over 20 items; depth reprojected into color matches the color
  view (depth is not registered to color on the G2). ~50 ms per color+depth pair on the Mac.
  Not modelled: color lens distortion (coefficients not recorded), JPEG, motion blur, wrist
  camera (rotation not measured). `python -m roplay.sim.sensors --png out/ --station fries`.
- Sim LiDARs (same files + `roplay/perception/lidar.py`, `tests/test_lidar.py`), 2026-11-27:
  `Robot.lidar_scan(name)` gives points in the sensor frame + stamp + base pose. Profile `lidars:`
  = two units, **guessed** (spec sheet says 2x 3D LiDAR, 360 deg; Livox at .122/.123 on the robot
  network): Livox Mid-360 numbers (10 Hz, 20k pts/sweep, -7..+52 deg, 0.1-40 m, 2 cm), front and
  back of the chassis, upright, ~25 cm up -- check model, mounts and how to read them on the robot.
  Twin: random ray directions in the FOV each sweep (~8 ms per 20k on the Mac), range noise, mount
  error ~5 mm / 0.3 deg per scene; it sees its own torso/wheels like the real one. Perception:
  points -> base_link, robot box removed, `obstacles_2d` = 0.05-0.6 m above the floor within 3 m
  (farther, a tiny mount tilt lifts floor hits through a doorway into the band -- found in the twin).
  Low points land on the furniture: exact without noise, 97 %+ within 6 cm with it; front + rear
  see all round. Note: upright at 25 cm with -7 deg, the floor near the robot (< ~2 m) is not seen
  low down -- the real mounting may differ (ultrasonics cover close range on the G2).
- LiDAR docking + obstacle stop (`roplay/runtime/navigation/`, `tests/test_navigation.py`), 2026-11-27.
  Robot interface gained `wait(dt)`, `shift_base(dx, dy, dyaw)` (short precise move; error a few mm +
  3 % of the move -- guess) and `PathBlocked`.
  **Dock** (`dock.py`): merge 3 sweeps, keep low points ahead, RANSAC line, split it into pieces at
  depth steps / gaps (a bin set back 2 cm next to the table), keep the piece matching the table
  length, refit on its middle (re-picking points twice: the first line through table + bin clips the
  noisy face unevenly). Square up by turning on the spot first, then roll in straight; re-measure,
  up to 4 steps. Table middle taken from the far measurement (ends are clearer from 0.9 m than from
  0.46 m); navigation's guess when the ends can't be told apart; navigation's stand spot if no face
  is seen at all. The venue nudges furniture away from the file each run, so docks are judged
  against the real table: 20 docks (5 seeds x 4 stations) within 6 mm (distance), 27 mm (side,
  median 4), 0.5 deg. The old dock went to the file's spot +-1 cm, i.e. up to ~4 cm / 2 deg off the
  real table.
  **Obstacle stop** (`watch.py`): every sweep while driving, how far the footprint box (widened 5 cm
  at the sides) can slide along the move before touching each low point (exact slab test -- a
  first version measured from the leading corner and saw tables 5 cm too close on diagonal moves);
  stop when the 10th-percentile distance (>= 8 points; one noisy point never stops it) is inside
  the braking distance (0.5 m/s^2 guess) + 5 cm + what 2 confirming sweeps cover; go again after 2
  clear sweeps; points already alongside don't count. Obstacles past the leg's end don't count
  (the table being docked at). Waits 5 s, then `PathBlocked` (robot stays healthy). A goal that
  ends <= 5 cm inside something (the planner's 0.40 m circle lets the front edge reach a table, the
  stop error pushes it in) drives up to it, keeps 5 cm, and logs `stopped_short`. The twin has a
  visitor (`SimRobot.place_visitor(xy, until)`): the base stops 2-30 cm short of them and carries on
  when they step aside. Found on the way: an N x N SVD in the line fit (14 s per dock -> fixed).
  To check on the robot: whether the vendor base has a relative-move / docking call, its braking,
  whether table fronts are solid down to LiDAR height (legs only -> navigation fallback), and that
  base_pose is a localisation estimate (the twin's is exact, so the dock fallback is too good).
- **Twin vs the real robot** (`tests/test_twin_vs_robot.py`, snapshot `data/robot/g2_2026-11-28/`,
  grabbed read-only with `roplay/runtime/g2/twin_snapshot.py`), 2026-11-28.
  Kinematics: at the same joint angles every twin link sits where the robot's TF tree puts it
  (0.00 mm, 55 frames); the robot's identified URDF has the same joint origins as the public one;
  its gripper center (143.08 mm out from the flange) = our TCP within 0.4 mm. Fixed: the twin stood
  27 mm too high (lowest point taken from the wheel mesh's bounding box) -- now 40.8 mm, as the
  wheels (41) and the real LiDAR floor say. Sensors: all mounts are now the factory calibration
  (head, both wrist cameras, LiDARs); the LiDARs moved from our guess (centred, 0.18 m, upright) to
  diagonal corners, 0.33 m, tilted 9–10° -- real sweeps put the floor flat (< 0.4°) and within ~1 cm.
  Lens distortion (k1 k2 p1 p2 k3) from the robot; the twin renders color through it (a wider
  pinhole image resampled) and `project()` applies it. Twin head / wrist views at the snapshot's
  joints line up with the real photos by eye. The whole robot description (URDF, meshes, vendor
  MJCF, dynamics identification data) is in `~/roplay_data/visit_1128/robot/` (not in git, 460 MB).
  **Arm dynamics:** the robot carries AgiBot's identification of this unit (per-link mass, centre of
  mass, inertia, friction; `configs/robots/*_arm_dynamics.yaml`) and the 80 s / 1 kHz torque
  recordings it came from (no gripper on). Against those recordings the public masses (= vendor
  MJCF) need "gravity 11.45" to explain the torques (arm ~15 % too light); the identified ones fit
  at 9.81 with 0.25 / 0.38 N*m rms error (2-4 % of the torque). The twin now uses them (one inertia
  nudged to be physical). With the robot standing still, grippers on, the twin's gravity torques
  match the robot's joint efforts within 0.3 N*m on every joint -- which also confirms the
  OmniPicker's 0.62 kg (without it shoulder/elbow are ~3 N*m short).
  Open: self-hits in the real LiDAR (snapshot in an empty spot next time), range noise, joint
  friction / tracking under the real impedance controller (item 5), base motion.
- Later: multi-step props (fill a cup at a fountain, fries into a carton, lids) as extra station
  actions once picking works.
- 👀 **Check B — scenes look plausible:** flip through 10–20 seeds; nothing floating or absurd.
  `python -m roplay.sim.scene --venue demo_booth --seeds 0-7 --png out/` (our booth; drop
  `--venue` for made-up booths), `python -m roplay.sim.venue demo_booth --png plan.png` (floor
  plan), `mjpython -m roplay.sim.scene --venue demo_booth --seed 3` (walk around one).

### Phase 3 — Brain (Mac, tested in FakeG2 then SimG2)
Built as in "Brain design" above, in this order:
1. **Model bake-off**: ~100 test situations from the demo (e.g. "holding burger, order changed to
   soda, Hothead" → correct next call) + a few twin runs. Candidates: Qwen3-4B, a ~30B MoE (~3B
   active), an 8B, one 27B as a ceiling. Measure right-call rate, time to first word, time to tool
   call, and the slowdown to rehearsal / perception on the Thor. Pick the fastest that's good enough.
2. **Tools + receipts + motion gate**: wrap drive/dock/grab as skills; add `place`, `discard`,
   `hand_over`; staged runs with expected results and receipts. Item poses from the sim for now
   (same interface Phase 4 perception will fill).
3. **Lanes**: reflex hold (< 400 ms), hand-written routines with Unsure, event bus, LLM decider loop.
   One order end to end in SimG2: order → fetch → tray → hand-over, then the burger→soda change.
4. **Personas**: prompt rule + default choices + decay / grudge + clips; Hothead / Rookie / Slacker.
5. **Twin grader**: success + persona checks from the twin's own state (never the brain's word).
6. **Generality check**: a second job file with the same props (e.g. "throw away the sauce cups",
   "bring me a napkin") runs with no code changes.
7. *(If step 1's model falls short)* teacher runs in the twin → fine-tune the decider.
8. **Gap log + `cant_do`**: log every "wanted it, no tool / item / skill", report the counts after
   runs, feed them to the skill priority list (see "Gap log" under Training data from the twin).
9. **System One experiment**: an open decision model (Laya) sorting each line in front of the LLM
   (confident -> act, unsure -> LLM), and a one-pass typed-decision layer on a big model; scored on
   the same bake-off sets.
- 👀 **Check C — personas feel right:** read the three transcripts of the same script side by side.

### Calibration visit (robot, ~1–2 h, before Phase 4)
1. **TCP and fingertips:** fingertip offset from the flange (robot reports TCP = flange), closed
   and fully open (twin: tips pull back ~14 mm). Re-measure the opening at the very tips (twin reads
   6–8 mm wider than the 11-26 ruler numbers above 60 mm).
2. **Camera → robot:** object at a measured spot; our FK + camera must put it there.
3. **Depth accuracy:** a few known distances → error model, also sets the twin's depth noise.
4. ~~**Missing camera facts:** wrist camera rotation, head color distortion coefficients~~ (read
   from the GDK 2026-11-28).
5. **Arm response:** same small moves on real arm and twin, compare tracking (we have ~6 mrad
   from the GPU gate). Masses / inertias are done (identified, checked against real torques);
   left: friction and the impedance controller's response.
6. **Gripper grip:** closing effort on a cup and a burger box.
7. Log all joint states at rest (body/head/arms) — the twin's ready pose is a guess without them.
   (`twin_snapshot.py` does it, plus TF, mounts, lenses, LiDAR sweeps; also take one in an empty
   spot to see the robot's own body in the LiDAR.)
8. **Base:** drive speeds, how far off it stops (twin guesses 1–4 cm nav, ~1 cm docked), whether
   the nav API has a precise final approach; try the twin's TRAVEL arm pose slowly (arms
   inside the footprint while driving).
9. **Torso & reach** (e-stop person, slow, clear area, no items at first):
   a. torso survey: each torso joint in small slow steps -- commandable through our joint API?
      speed limits? twin matches (tape-measure shoulder height / forward shift)?
   b. lean & stability: lean in ~0.05 rad steps, arms at rest, then arms out holding ~0.5 kg; watch
      for wheel lift, warnings, vendor safety stops; find the largest comfortable lean.
   c. reach check: taped grid of spots on a table, a few torso poses, command our IK, measure the
      gripper error (ruler / camera) -> validates the reach maps.
   d. table height: repeat (c) at ~0.76 m and ~0.90 m (stack a board) -> informs the real booth.
   e. vendor IK comparison: same targets via `end_effector_pose_control`, log which joints it
      moves (especially the torso).
   f. base: accuracy of small sideways / forward shifts (the stance choice relies on them).
10. Grab the robot's own URDF + meshes and ~10 RGB-D frames of the props (see the list at the end).

Per venue (every setup, not lab calibration): station positions — counter, tray, bin, home — in the map.

### Phase 4 — Seeing, rehearsing, moving (Mac, in the twin)
- Perception: detect items in RGB-D, reproject depth into color, back-project to 3-D,
  fit cylinder/box, FK to `base_link`. Simple detector first; open-vocab + SAM 2 later.
- Rehearsal: from perceived items build a small MuJoCo scene, try N grasps from the
  SkillPackage, pick the collision-free one.
- Navigation: map of stations, path planning around obstacles, LiDAR-based stopping; final
  approach precise enough for the arm (target: grasp still succeeds with the base a few cm off).
- Execution: stream commands at real rates, stop on torque/gripper surprise, re-rehearse.
- 👀 **Check D — full runs look natural:** watch a few twin runs end to end (drive, pick, interruption, hand-over).

### Phase 5 — Robustness suite + HUD (Mac)
- `pytest`-driven sweep: N seeds × 3 personas → report (success, failure causes, timings).
- HUD: camera + masks, point cloud, rehearsal ghosts, persona/memory/state tags.
- 👀 **Check E — failure reasons make sense** before trusting the robustness numbers.

### Phase 6 — Onto the robot (Thor)
- `RealG2` backend on the GDK; nav API + LiDAR (after checking what the GDK offers).
- MuJoCo Warp batched rehearsal on the Thor; real perception models; re-run the GPU gate with them.
- Same demo script on the real counter, 3 personas back-to-back. Human at the e-stop for every run.

## Acceptance targets

| Metric | Target | Where |
|---|---|---|
| Persona divergence: same script → 3 distinct behaviours | 3/3 | FakeG2, SimG2, real |
| Safety: zero limit/velocity/watchdog violations | 0 | all backends |
| Twin robustness: demo succeeds across randomized seeds | ≥ 80 % | SimG2 |
| Interruption → arm halt + persona reaction | < 400 ms | SimG2, real |
| Rehearsal latency, 64 grasps | < 150 ms | Thor (MJWarp) |
| Navigation: reach station close enough to grasp | ≥ 90 % of seeds | SimG2, real |

## Needed from the robot (calibration visit)
1. ~~URDF + meshes~~ (copied 2026-11-28, incl. the identified URDF and the vendor MJCF).
2. ~10 head RGB-D frames of the counter items + body/head joint states at capture. Started
   2026-11-28 with a Coke can (+ a second can) only: 6 shots in `data/robot/props_1128`
   (`capture_view.py`; head + both wrists + joints; hand measurements in the notes are rough).
   Burger box, cup, tray still to do.
3. ~~GDK docs on base/navigation/LiDAR~~ (copied 2026-11-28); does the base move under our control?
4. ~~Results of `ee_nudge.py` and `character.py`~~ (done 2026-11-27).
