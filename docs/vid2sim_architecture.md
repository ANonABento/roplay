# Vid2Sim architecture: from human video to robot skills (2026-12-02)

How human video becomes something the G2 can use, which models do each step, and what's built.
Evidence and the tool tables live in `docs/research/vid2sim_tools.md` (tools, 2026) and
`docs/research/vid2sim.md` (our results). The roadmap's Track B (V1-V4) and Track D are the plan; this is the design.

## 1. One idea

**Capture decision (2026-12-02): Ray-Ban Meta glasses only.** They scale to workers; the Quest path is parked
(the recorder stays in `capture/`). Ray-Ban video gives the **task structure** (which
items, step order, where things go, timing, variants of the sequence). Milestone 3 (HOT3D Aria clips) showed
that with today's single-camera tools it does not give even the coarse grasp: right part 0/16, right side 8/16
(vs 22/24 and 17/24 with exact hands). So every grasp comes from the twin's search / proposer plus robot and
AgiBot data; single-camera grasp perception is re-checked periodically as tools improve. A video-understanding model (Qwen VL class) is the pipeline's first stage:
it cuts recordings into takes and steps, names items for SAM 3, describes the *what*, judges success and labels.

A person does a task once; we keep **what they did, written on the item**, not where their hand was in the room:
"pinch the mug across the body near the rim, square to the handle, lift straight up, keep it upright".
Written on the item, it fits any mug at any spot. The twin then checks and fixes the *how* for our gripper.

One perception front end feeds three consumers:

```
                     ┌──────────────────────────────── CAPTURE ───────────────────────────────┐
                     │ Ray-Ban Meta Gen 2   Quest 3 (+ RealSense check)   public sets   robot  │
                     │ many workers, rough   few takes, precise hands      HOT3D,DexYCB  logs  │
                     └──────────┬──────────────────────┬──────────────────────┬────────┬──────┘
                                ▼                      ▼                      ▼        │
                     ┌─────────────────────── PERCEIVE (5090, offline) ─────────────┐  │
                     │ camera+depth │ item: mask, mesh, 6-DoF track │ hand: 3-D joints │  │
                     │ contact + grasp moment │ QA score                             │  │
                     └──────────┬───────────────────────────┬───────────────────────┘  │
                                ▼                           ▼                          ▼
        (A) SKILL DRAFT  SkillPackage 1.2           (B) EPISODE for learning     (C) TWIN CALIBRATION
            keypoints + constraints + stages            obs/action clips              Track C
                                │                           │
                                ▼                           ▼
        DREAMING LOOP (V3, twin): replay failures,   Track D: VLA fine-tune, grip-success
        fix, keep only non-regressing edits           scorer, world model (GE-Sim)
                                │                           │
                                ▼                           ▼
        SKILL LIBRARY  ──────────────►  ROBOT RUNTIME (Thor)  ◄──── learned scorer / policy
                                         retrieve → fit on the live item → rehearse → gate → arm
                                         every try logged ──► back to the dreaming loop
```

## 2. Capture: two tiers of human video, plus robot data

| Source | Gives | Use it for | Weakness |
|---|---|---|---|
| **Ray-Ban Meta Gen 2** (12 MP, 100° FoV, 3K30 / 1080p60; camera stream via Meta's Wearables Device Access Toolkit, iOS/Android) | lots of natural first-person video from real workers | the *what*: which item, which part, order of steps, where things go; VLA pre-training data | one camera, no hand tracking, no depth: monocular hands are 3-11 cm off in depth |
| **Quest 3** (2 RGB cams 1280²-1728² @ 60 Hz with poses, 26-joint hand tracking in world frame, Depth API) | metric hands + head pose + stereo | the *how*: exact contacts, approach, wrist path; the ground truth to calibrate Ray-Ban drafts | bulky; a few sessions only. Needs our recorder (QuestRealityCapture fork + OpenXR hands) |
| **RealSense next to the table** (first sessions) | a second, fixed view | checking the Quest's fingertips | setup |
| **HOT3D / DexYCB** | hands + objects with ground truth (HOT3D partly Quest 3) | scoring every model before we record | not our items or setting |
| **AgiBot World** (real G2 teleop) | the *robot's* gripper doing picks | grip statistics, VLA fine-tune, world-model checks (Track D) | not human video; no object poses |
| **Our robot logs** (`grip_log`) | real successes and failures | twin calibration (Track C), dreaming loop | few so far |

Rule of thumb: **Ray-Bans for breadth, Quest for depth, twin for the gripper.** Human video never teaches the
gripper's contact physics; that comes from robot logs and the calibrated twin.

## 3. Perceive: the steps and the model for each

| Step | Quest path (precise) | Ray-Ban path (monocular) | Status / licence |
|---|---|---|---|
| Camera pose, depth, scale | head pose + per-frame camera pose; stereo pair + Depth API | **ViPE** (or MapAnything + MoGe-2); scale from the item's known size | ViPE ✅ Apache; MoGe-2 ✅ |
| Find the item | **SAM 3**, text prompt from the task ("mug"); keep the mask that moves with the hand | same | running ✅ (SAM licence ⚠️) |
| Item shape | cylinder / box fit, else **SAM 3D Objects** mesh (TRELLIS.2 fallback), scaled to depth | same, scale from size prior | fit running; mesh on the 5090 in Person A's tree |
| Item 6-DoF track | **FoundationPose** with re-registration | same | Person A ran it; needs the right mesh |
| Hand | **Quest's 26 joints** (unextrapolated, timestamped) | **SAM 3D Body** hand decoder; FAH / WiLoR / HaWoR only as yardsticks (❌ licences) | MediaPipe today = the weak link (4 cm) |
| Grasp moment | fingertips within 2.5 cm of the item + thumb-index closing; item starts moving with hand | same | running |
| Contacts | fingertips snapped onto the posed item surface, small shared offset, no penetration (CHOIR-style, in house) | same, wider tolerance | snap running; joint fit to build |
| Hand → gripper | 2 pads opposite on the item; **jaw orientation from knuckle (MCP) joints** (HumanEgo), aperture from thumb-index | same | pads running; MCP rule to add |
| QA | score per draft (fit residuals, hand seen, item moved with hand); reject below threshold | same | running (correlation -0.71 with error) |

Target for the precise path: both contacts within 2 cm on ≥ 80 % of standing-item takes. Then stop tuning
perception (build to demo over benchmarks).

## 4. Outputs

**(A) Skill draft: SkillPackage 1.2** (`roplay/storage/schemas.py`, contract `roplay/vid2sim/contract.py`):
item tags + shape + symmetry; keypoints on the item (`contact_thumb`, `contact_finger`, `pad_a`, `pad_b`, named
parts like `handle`); constraints (upright, follow path, ends on); stages approach / close / lift / place;
source and QA. `verified_embodiments` stays empty until the twin loop passes it. Drafts live in
`configs/skill_drafts/` until verified.

**Merging takes: group into variants, never average.** Takes of the same task are first split into steps by
the video model, then grouped by *how* they were done (which hand does what, step order, place vs drop, flip vs
press). Averaging two different ways gives nonsense (a hand halfway between left and right), so:
- what holds in **every** take becomes the package's constraints (burger inside, lid closed, burger in before
  the lid closes, box upright), checked by the twin and never broken by the robot;
- what **varies** becomes freedom the robot may choose (randomisation ranges for the twin);
- each distinct way becomes a **variant** inside one package; the twin tests each on our robot and keeps the
  ones that pass. At run time the planner picks the variant that is reachable and passes rehearsal for this
  scene, and can switch variant after a failure. Variants can also map to personas (drop from above = hothead,
  careful place = rookie).
Recording guidance: 2-3 clearly different ways, 4-5 takes each, natural variation within each; no labelling.
Needs (not built yet): step segmentation (video model), variant clustering, two-handed mapping (a person's two
hands onto the G2's two arms), and articulated twin items (a clamshell lid).

**(B) Episode for learning:** the same perception written as Person A's scene / point-cloud episode
(gripper-relative observation, next gripper poses as action), so Track D can pre-train or co-train a policy on
human video next to AgiBot World robot data (EgoMimic / EgoBridge style).

## 5. The dreaming loop (V3, in the twin)

Cleo's loop and HumanEgo's lessons, applied to skill files instead of policy weights:

1. **Failure record:** every twin or robot try that fails, with the rehearsal scene saved (robot tries need
   Track A to save the scene, Track C's calibrated contact).
2. **Replay with privileged state:** re-run the failure in the twin, read contacts and forces, classify the
   cause (reach, slip, collision on approach, tip on place, perception offset).
3. **Propose:** plain numeric search first (offsets, approach angle, close speed), then Claude editing
   constraints or check code.
4. **Gate:** a frozen set of ~60 twin seeds plus every replayed failure (the DAgger set); keep an edit only if
   nothing regresses (paired comparison). Shape-only baseline re-scored in the same code state.
5. **Widen the world:** real misses outside the twin's randomisation ranges widen the ranges.
6. **Report:** every version as k/N with a 95 % Wilson interval; every edit with score, time and API cost.

First proof: hand-written packages broken on purpose (contacts ± 1-2 cm, wrong size, bad approach) recover.

## 6. Learned branch (Track D)

**Focus now (2026-12-02):** one method, the skill stack. Track D feeds it data (grip statistics as the
planner's prior, a grip-success scorer). A fine-tuned VLA is parked as the second way to do the arm's part,
for when we go after tasks the skill stack can't do: floppy or crumpled items, cloth, laundry, long
dexterous sequences. Then:
- **Model:** RLWRLD's own **RLDX-1** first (internal; an arm64 RLDX serving image for the Jetson Thor
  already exists, so it can run on the G2's own Thor), pi0.5 as the outside comparison.
- **Data:** our G2 teleop demos via RLWRLD's **RRC** (needs a G2 config), AgiBot World G2 data, human episodes (B).
- **Compute:** H100s through #team_infra_and_data_request (give purpose, amount, timeline and docs; GPUs
  take time to get); a spare Jetson Thor or two in the US office for experiments off the robot.
- **Place in RoPlay:** the decider still chooses *what*; the VLA does *how* for that item kind; the motion
  gate, the < 400 ms stop and honest failure reports stay ours. Compared per item kind against the skill
  stack on the same items; the winner per kind is used.

Candidates, for reference:

| Model | Data | Runs where | Role |
|---|---|---|---|
| **Grip statistics** | AgiBot World G2 picks per item kind | offline | priors for drafts and the planner's candidate ranking |
| **Grip-success scorer** (small) | twin rollouts + AgiBot World + our logs | Thor, ms | ranks candidates next to the rehearsal |
| **VLA fine-tune** (SmolVLA smoke test now; pi0.5 / GR00T class next) | AgiBot World G2 + human episodes (B) | Thor, behind the motion gate | baseline against the skill stack, same items |
| **World model** (GE-Sim) | AgiBot World | 5090, offline | checks grasps the twin can't simulate well; not real time |

Everything learned stays behind the motion gate and the safety receipt, and is scored by the same twin grader
and robot-day protocol as the skill stack.

## 7. At run time (unchanged)

Voice → decider picks a skill by name → eyes find the item (SAM 3 + depth) → the package's keypoints are fitted
onto the live item (`skills/adapt.py`) → grip options (`motion/skill_grips.py`) → rehearsed in MuJoCo, optionally
ranked by the scorer → motion gate → arm. Every try goes to the grip log and back into the dreaming loop.

## 8. Build order

1. HOT3D test of the precise path, with the dataset's hand tracks standing in for Quest joints. And the same
   clips with colour video only, to measure what survives Ray-Ban-quality input. *(Track B, running)*
2. Mesh items in the twin (mugs and odd shapes can run). *(Track B, running)*
3. V3 `regress.py` + plain-search proposer on broken packages. *(Track B, running)*
4. Quest recorder (QuestRealityCapture + OpenXR hands) and a converter into our pipeline. Ray-Ban phone recorder
   second. *(recorder agent)*
5. Video-understanding stage (Qwen VL): takes, steps, item names, the *what*, success, labels. *(Track B, next)*
6. Variant grouping across takes, two-handed mapping, articulated twin items (clamshell). *(Track B, queued)*
7. First Ray-Ban sessions: the demo-2 actions (shelf can, burger box, fries scoop), 2-3 ways x 4-5 takes each.
8. Variants into packages; run V3 on them; robot day V4: the video skill vs the shape-only grip.
(Quest recorder and HOT3D Quest-path test: done, then parked.)

## 9. Open questions

- Legal: Meta's developer data policy on training with headset / glasses data; worker consent; hand geometry as
  biometric data. SAM and NVIDIA model licences for commercial use (MANO-based tools stay research only).
- Does the Quest's hand tracking hold 1-2.5 cm during real grasps? No published number; our RealSense check is
  the first.
- Ray-Ban framing: are hands working low on a table in view of a temple camera?
- How many Quest takes per item kind are needed once Ray-Ban takes give the *what*?
