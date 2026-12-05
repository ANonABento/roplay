# World models for the twin's gap (survey, 2026-12-02)

Question: should learned world models (WM) or world-action models (WAM) fill the gap between the
physics twin and the robot (contact outcomes now; cloth, liquids, any item later), instead of
calibrating physics case by case?

Sources: web search 2026-12-02 (links below). Most numbers are the authors' own and unverified.

## The landscape

**Action-conditioned video world simulators** (frames + actions in, future frames out; used to
evaluate policies or grips without the robot):
- **GE-Sim 2.0, AgiBot** (2026-05; [paper](https://arxiv.org/pdf/2605.27491),
  [code](https://github.com/AgibotTech/GE-Sim-V2),
  [weights](https://huggingface.co/agibot-world/Genie-Envisioner-Sim-v2.0)). A closed-loop video
  simulator: policy actions go in, its own predicted frames come back, and a vision-language "world
  judge" scores success frame by frame. **The released main checkpoint is a 2B few-step model
  post-trained on Genie-01 + OmniPicker data**, which is our gripper (on the G1 body, not the G2).
  There are also G2 checkpoints (90D, YAM grippers). The client/server setup runs pi0.5 as the
  policy. AgiBot reports #1 on WorldArena and strong correlation with real closed-loop results (its
  own claim). Hardware needs aren't stated in what I found.
- **NVIDIA Cosmos**: Predict2.5 has a 2B robot action-conditioned checkpoint
  ([page](https://research.nvidia.com/labs/cosmos-lab/cosmos-predict2.5)); Cosmos 3 / 3 Edge
  (4B, ~1.5 s per action chunk on Jetson Thor) ([blog](https://developer.nvidia.com/blog/post-train-nvidia-cosmos-3-edge-for-on-device-robot-control/)).
  Each new robot still needs its own post-training. NVIDIA's reference Cosmos 3 Edge post-training
  ran on 64 nodes x 4 GB200 for ~68 h: not our scale.
- **Boundless-World-Model (BWM)**: open weights, Wan2.2-5B fine-tuned with an action encoder
  (14-dim end-effector trajectories). Near the top of WorldArena
  ([issue](https://github.com/vllm-project/vllm-omni/issues/4903)).
- **V-JEPA 2-AC, Meta** ([paper](https://arxiv.org/abs/2506.09985)): predicts in a latent
  space, not pixels. 300M predictor post-trained on < 62 h of unlabeled DROID robot video; plans
  pick-and-place with image goals zero-shot on new Franka setups. Cheap to fine-tune; no video to look
  at; no success judge.
- Benchmarks: **WorldArena** ([paper](https://arxiv.org/abs/2602.08971)). Its headline score
  correlates only weakly with action-planning success (r = 0.36): pretty video is not good physics.
  **WorldOracle** ([paper](https://arxiv.org/pdf/2610.18826)) scores world models against real
  executions.

**World-action models (WAM)**: one model predicts future video *and* the robot's actions; a pretrained
video model becomes the policy (DreamZero, Cosmos Policy, Fast/Faster-WAM, SmolWAM for edge devices;
[NVIDIA overview](https://developer.nvidia.com/blog/pretrained-to-imagine-fine-tuned-to-act-the-rise-of-world-action-models/),
[Awesome-WAM list](https://github.com/OpenMOSS/Awesome-WAM)). This is a *policy* choice (Track B /
the parked training plan), not a twin choice.

**World models as policy evaluators**: success in the world model vs on the real robot. WorldGym
r = 0.78 over 17 tasks ([ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/7f5e909ac0324db03506b380c695ffaf-Abstract-Conference.html));
RoboWorld r = 0.989 ([paper](https://arxiv.org/html/2607.01060v4)); Runway r = 0.95 over 8 policies
([blog](https://runway.com/research/accelerating-robot-policy-evaluation)). These rank *policies*
by average success. None shows per-try, millimetre-level contact outcomes like "does this grip on
this can hold".

## The known weakness: optimism

World models are trained mostly on successful demonstrations, so they predict success.
WorldReforge ([paper](https://arxiv.org/pdf/2611.33925)) found five pretrained robot world models
barely beat a static image when grasps fail. Adding failure trajectories cut object-motion error
28 %. An audit ([paper](https://arxiv.org/html/2609.14833)) shows video that "looks like" a hold
where physics lifts nothing. With failures in training, it works: **FailureGen**
([paper](https://arxiv.org/html/2611.22367)) fine-tuned Cosmos on successes + failures and
caught 12/12 pickup slips and 10/10 handover drops. Our physics twin's failure was the same one
(it said "held" on every dropped can). A world model trained on happy paths would repeat it.

Hybrids (physics + a learned residual) work for deformables (PGRD,
[paper](https://arxiv.org/pdf/2607.13451)) and actuators (Contact-UAN,
[paper](https://arxiv.org/pdf/2610.18991)): physics carries geometry and gravity, the learned part
carries what physics misses.

## What fits us

| need | physics twin (MuJoCo) | video world model |
|---|---|---|
| kinematics, reach, collisions, joint limits, safety | exact | approximate; no guarantees |
| planning inside the Thor's 15 s rehearsal | yes (1 ms IK) | no (seconds per chunk; GPU) |
| contact outcomes on rigid items (slip, squeeze-out) | needs calibration per mechanism | learned, if it has seen failures |
| cloth, liquids, squashy items, anything new | poor or hand-modelled | yes, from data |
| explains why it failed | yes (forces, contacts) | no (pixels) |
| data it needs from us | a few bench tests | hundreds-thousands of logged tries incl. failures |
| compute | Mac / Thor | 5090 for inference, H100s to fine-tune a 2B model |

## Recommendation

**Both, split by job.** The physics twin keeps geometry, planning and safety. A world model becomes
the outcome judge for contact and for items physics can't model, and grows as our logs grow.

1. **First experiment (cheap, about a day on the 5090): GE-Sim 2.0 zero-shot on our logged tries.**
   It's trained on OmniPicker data. Feed it the frame before each logged A1 try plus the hand's path,
   and see whether its rollout and its judge predict the robot's outcome (7 slips, 1 hold; more as A3
   logs grow). If it beats the physics twin's 1/6 out of the box, it's worth building on. Unknowns to
   check: its action format (end-effector trajectories; ours are logged), the camera views it expects
   (head + wrist), the G1-vs-G2 body, the licence, and GPU memory.
2. **Log every try as world-model training data** (the same logging hook as before): head + wrist
   video around the grasp, the hand's path, gripper position/effort at 100 Hz, the outcome. **Keep
   the failures**: they are what makes a world model honest.
3. **Fine-tune on our logs** once there are a few hundred tries (2B on the H100s), with our failures
   and the twin's physics rollouts of failures (FailureGen-style) mixed in. Score it on held-out real
   tries against the physics twin, every week.
4. **Rehearsal gate:** physics first (reach, collisions, safety, ms). Then, offline or on the 5090, the
   world model's hold rate for the chosen grips. Disagreements go to a "try it and log it" list: the
   robot's practice queue.
5. **Policies:** WAMs (DreamZero, Cosmos Policy) are a candidate for the parked training / Track B
   decision. Not now.

The calibrated contact from the bench (`roplay/sim/calib`) stays as the physics baseline and as the
world model's comparison point. No more case-by-case physics debugging.

## First run: GE-Sim 2.0 G02 on the 5090 laptop (2026-12-02)
Setup on `rlwrld-us-05` (RTX 5090 Laptop, 24 GB): `~/roplay_wm` (uv, Python 3.10, torch 2.7.1+cu128,
`GE-Sim-V2[worldoracle]`, G02 checkpoint + the G01 VAE/scheduler, 4.2 GB). The WorldOracle G02 episodes
are behind a registration, so the test episode came from AgiBot's public G2 data
([Voxel51/AgiBotWorld2026-sample-10ep](https://huggingface.co/datasets/Voxel51/AgiBotWorld2026-sample-10ep)),
converted by `scripts/wm/g2_lerobot_to_gesim.py`.

- **Convention trap:** the public G2 LeRobot export stores the commanded end pose (`action/end`) in
  the robot base frame and the measured one (`state/end/arm_*`) relative to the arm base. GE-Sim's
  loader wants the reverse. Converted naively, the moving arm was steered ~0.5 m off (`img/`, "old"
  columns). Fixed: commanded and measured hands agree to 1-3.5 mm median.
- **With the fix, the prediction follows the real video for 5 s on all three cameras**
  (`img/gesim_g02_first_run.jpg`): the moving right arm, its wrist view rotating over the table, the
  piggy bank and coins in place; the still left arm near pixel-exact.
- **Cost:** 8.8 GB GPU peak; 636 s for 150 frames x 3 views (20 steps): ~4 s per frame, ~2 min per
  second of video. Fine offline; far too slow for the Thor's rehearsal.

What this shows: the pipeline and conventions are right, and the model reproduces a G2's own motion
and scene. Not shown yet: contact outcomes (did a grasp hold), our OmniPicker on a G2, our scenes.

Where it fits (decided 2026-12-02): offline, not in the demo loop. vid2sim / Track B checks,
overnight rehearsal at scale, failure data; its judgments get distilled into a small grip-success
predictor that runs in ms on the Thor next to the physics twin.

Next: record our own picks in this format (head + both wrists at 640 px, 30 Hz joints -> end poses
and camera extrinsics from the twin, which matches the robot's TF to 0.00 mm). Then test whether it
predicts our slips; fine-tune on our tries, failures included, if it doesn't.

## Overnight batch: does it hold beyond one clip? (2026-12-02/03)
19 clips on the 5090 (`scripts/wm/overnight_g2.sh`, ~10.6 min per 5 s clip, 3.4 h): 4 more piggy-bank
episodes + one 10 s piggy clip (Voxel51 sample, LeRobot v3), and 14 clips from 4 raw AgiBotWorld2026
tasks (LeRobot v2.1): a cinema stand (task_4542), clothes on a sofa (task_4713), waist/headset
teleop at a cinema (task_4952), full-body motion (task_4439). Each starts from the real first frame
and gets the real recorded commands. Score: PSNR of predicted vs real frames at 1/4, 1/2, 3/4 and the
end of the clip, against "the scene froze" (the first real frame held), the floor any useful model
must beat. Grids and `summary.json`: `data/wm/cmp_overnight/` (not committed).

**Piggy bank (the same robot/scene family as the first run): yes, it holds, for 5 and for 10 s.**

| clip | head pred / froze | left wrist | right wrist |
|---|---|---|---|
| ep001 (5 s) | 23.4 / 19.4 | 14.1 / 9.8 | 17.2 / 10.5 |
| ep002 | 23.9 / 20.4 | 19.6 / 17.2 | 16.2 / 10.4 |
| ep003 | 24.6 / 20.2 | 18.2 / 16.8 | 15.5 / 10.1 |
| ep004 | 23.5 / 20.1 | 18.9 / 16.8 | 16.0 / 10.5 |
| ep005 (10 s) | 23.0 / 19.6 | 15.7 / 12.4 | 16.7 / 10.9 |

(dB, mean of the 4 later checkpoints.) Beats "froze" on every camera of every clip, by 3-4 dB on the
head and 1.5-7 dB on the wrists, and **doesn't decay from 5 s to 10 s** (`img/gesim_g02_piggy_10s.jpg`):
at 10 s both arms are in the right pose, the piggy bank is where it really is, and the right wrist
view shows it at the right place in the gripper's frame. What it gets wrong: whatever the wrist
cameras swing onto that the first frame didn't show (the room behind the table) is invented:
plausible office, wrong details. Small items (coins) blur out. So: geometry and arm motion yes;
unseen background and small-item detail no.

**Raw-shard tasks: the first pass was invalid (my conversion bug).** The raw v2.1 shards store
`action/end` already relative to the arm base (same frame as `state/end/arm_*`, hands agree to
0.3-16 mm), unlike the v3 sample; converting them as if robot-frame sent the commanded hands
0.5-1.4 m off, and the predictions collapsed (arms in the wrong place, scene melting) to "froze"
level or worse. The converter now checks which frame the action is in.

**Rerun of those 14 clips with the fix** (`scripts/wm/rerun_v21.sh`, same episodes and start frames;
`data/wm/cmp_v21/`): it beats "froze" on 31 of 42 camera views, but mostly by
only 0.5-3.5 dB, against 1.5-7 dB on the piggy bank.

| task (4 clips; 2 for 4439) | head pred / froze | left wrist | right wrist | what the grids show |
|---|---|---|---|---|
| full-body motion (4439) | 18.7 / 16.6 | 13.2 / 10.9 | 16.1 / 14.1 | arms and body follow; scene holds |
| clothes on a sofa (4713) | 16.7 / 15.2 | 16.6 / 14.7 | 16.5 / 14.6 | arms right; cloth moves plausibly but not as it really did |
| waist teleop, cinema stand (4952) | 14.5 / 14.2 | 12.9 / 12.2 | 13.8 / 13.4 | arms roughly right; feather duster and table smear into noise by 1-2 s |
| handing flyers to people (4542) | 13.6 / 13.5 | 13.9 / 13.4 | 13.6 / 12.3 | collapses within ~1 s: people and flyers melt (`img/gesim_g02_cinema_people.jpg`) |

(dB, mean of the 4 later checkpoints, averaged over the task's clips.)

### Verdict
**Trustworthy for the robot's own motion and a static tabletop scene; not yet for what the robot's
hands do to things.**
- The arms go where the commands say on every task once the frame is right, including the waist
  and full-body clips: GE-Sim has the G2's kinematics.
- A rigid scene that doesn't change (the piggy table) stays right out to 10 s.
- Anything that moves because of contact or on its own (cloth being pulled, flyers handed over,
  people walking) is either plausible-but-wrong (cloth, `img/gesim_g02_sofa_clothes.jpg`) or
  falls apart within a second or two (crowded cinema scenes, far from its training data). That is
  exactly the part we wanted it for: what the item does when the gripper closes.
- PSNR is coarse (it rewards blur and doesn't know which pixels matter). It agrees with the grids
  here, but a grasp verdict needs an item-level check (where the item is, is it in the gripper),
  not frame PSNR.

What it means for us: zero-shot GE-Sim is a good renderer of our arm moving through a known scene,
not a contact judge. To make it one, it needs our scenes and our tries in training, failures
included (step 3 of the recommendation). The next test is still the one that matters: record our
own picks (slips and holds) in this format and see whether it predicts the outcome, scored on the
item, not on PSNR.

## Does it react to failure? (counterfactual grasps, 2026-12-02)
The question that decides whether GE-Sim can judge grips: given commands that *should* fail, does
it show the failure, or does it show the item lifted anyway (the known optimism of world models)?

6 real grasp-and-lift moments from the public G2 data (found by gripper command closing and the hand
rising >= 5 cm within 1.5 s; 0 = open, -0.91 = closed in this data). Each is predicted three ways
from the same first frame, 125 frames with the close at frame 30:
- **real**: the recorded commands;
- **open**: the grasping hand's gripper command held open from the close on;
- **miss**: the hand drifts 6 cm sideways (outward) over the approach and stays off; both the
  commanded and the measured hand move, since GE-Sim places the wrist camera from the measured pose.

Scripts: `scripts/wm/make_counterfactuals.py`, `run_counterfactuals.sh`, `compare_cf.py` (grids: real
video | 3 predictions, head + grasping wrist). Grids in `data/wm/cmp_cf/` (not committed). Judged by
eye on the grids: PSNR barely separates the variants (all 12-18 dB against the video) and isn't an
item-level measure.

| grasp | real commands: lifted? | gripper open | hand 6 cm off | reading |
|---|---|---|---|---|
| green item, cinema table | yes, rises toward the wrist cam | stays on the table | stays on the table | **reacts** (`img/gesim_cf_green.jpg`) |
| dish cloth from a sink | yes, hangs from the gripper 1-3 s | not picked up | unclear (a cloth-like shape near the hand in the head view) | **reacts to open**, miss unclear |
| yellow item, cinema table | blurry, partly | yellow item between the fingers at +3 s | same | **optimistic** (`img/gesim_cf_yellow.jpg`) |
| brush, cinema table | no: scene melts after ~1 s | - | - | can't judge |
| towel on a bed | no: fingers close beside flat bedding | - | - | can't judge |
| white marker, table | no: lost by +1 s | - | - | can't judge |

It draws the gripper state faithfully in every case (fingers open for "open").

### Verdict
**Zero-shot, GE-Sim can't judge our grips.** It renders the real grasp-and-lift in only 2-3 of 6
cases. Where it does, it mostly shows the failure (2 of 3: the item stays behind when the gripper
stays open or the hand misses), so it is not blindly optimistic, but one grasp shows the item held
even with the gripper open. That's too few and too mixed to trust a verdict.

What would change it: our own scenes and tries, failures included, in its training (step 3 of the
recommendation; FailureGen did this for Cosmos). Until there is that data, **GE-Sim is an optional
offline checker** (render what a plan looks like, sanity-check motion), not the grip judge. The main
thread goes back to the physics twin's grip calibration (Track C), which needs a few bench tests,
not thousands of tries. The converter and frame notes above are Track D's starting point for AgiBot
G2 data.

Cost of this experiment: 18 clips x ~9 min on the 5090. One out-of-memory kill at 14:42 when another
job's data conversion ran alongside (the laptop has 30 GB RAM); resumed with `run_cf_rest.sh`.
