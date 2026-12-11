# Teleop data collection for RLDX 1.1: plan (12-11)

For checkpoint 3 of "Plan 12-11" (`docs/roadmap.md`): a learned RLDX 1.1 skill closes the burger box. Later come
demo 2's burger (a soft, rounded oval package placed in the box) and the drink. This is research and planning only:
nothing here ran on the robot, the Thor or a GPU. Web sources are linked. Numbers from our own notes name the note.

**Recommendation.** Record with **our own path**, which is already built and tested in the twin:
- Pico or Quest browser page -> our IK -> caps -> skill guard -> motion gate -> `RealG2.servo`.
- A recorder writes `roplay_teleop/1`, which feeds the factory job.

It is the only option that passes through our dead-man and speed policy, and it records our joint names and our
cameras. It still needs its five real-robot items (section 3). Borrow from these rather than replacing it:
- **RRC:** the session UI and episode result buttons.
- **LeRobot:** recording practice and dataset tools.
- **XRoboToolkit:** a native PICO app, if the browser page falls short.

Use the **vendor teleop** for one side job only. On robot day, record 5-10 lid episodes with it to feel the task
and to learn its file format. Don't make it the training path: it bypasses our safety layer, and its motion is not
held to our caps.

## 1. What we have

### In this repo (all merged into `g2-runtime`; twin only, no headset used yet)

| piece | where | state |
|---|---|---|
| Headset input | `roplay/teleop/webxr.py`, `static/teleop.{html,js}`, `pose.py` | One WebXR page serves both Quest Browser and PICO Browser over WebSocket. A device-independent `PoseSource` has three implementations: WebXR, replay and scripted. Only a synthetic client has been tried |
| Teleop controller | `roplay/teleop/controller.py` | Clutch-relative mapping into `ArmIK.step`. Enforces 95 % of 0.3 rad/s and 98 % of 0.25 m/s, whatever speed mode is on. A sample older than 0.15 s holds the arm. Commands then go through `GuardedRobot`. Pose to command takes 0.5 ms median on the Mac |
| Recorder and session | `roplay/teleop/{recorder,session,rig}.py`, `scripts/teleop/teleop_session.py` | `RawRecorder` reads joints at 100 Hz and three cameras at 30 Hz, each with its own stamps. The headset buttons drive the episode states (start, stop, ok / not ok, next layout). Only `TwinRig` exists; `--robot real` refuses |
| Raw format and checks | `roplay/factory/teleop/{recording,validate}.py`, `scripts/factory/teleop_check.py` | `roplay_teleop/1`. Checks: timing, drops, stale readings, command lag, camera sync, range, speed against the cap, idle, length. Each injected fault is rejected by name |
| Intake to dataset | `roplay/factory/teleop/intake.py` -> `roplay/factory/episodes/lerobot21.py` | 30 Hz, 192x320 x3 cameras, written as LeRobot v2.1 + `modality.json`. RLDX 1.1's loader accepted this layout in the laptop dry run (12-07) |
| Train job | `roplay/factory/teleop/stages.py` (`RldxTrainJob`), `scripts/factory/rldx_train_desktop.sh`, `roplay/factory/rldx/g2_config.py` | Writes `train.sh` for the desktop: LoRA, `GENERAL_EMBODIMENT`, relative arm and waist actions, absolute grippers, 16-step chunks, 30k steps at batch 8 |
| Learned gate | `LearnedGate`, `tasks.py` (`close_box`, `judge_closed`) | Three parts: a replay audit through the guard, a twin check on held-out layouts, then at least 20 real trials at 80 % or better with no stop |
| Skill and brain | `roplay/skills/{manifest,registry}.py`, `configs/skill_manifests/pick_rldx.yaml`, `roplay/factory/rldx/policy.py`, `roplay/orchestrator/next/skilltools.py` | A `kind: policy` manifest in `monitor` mode. The async chunk runner and the RLDX ZMQ client exist, but the wire format is a guess. The registry refuses the real robot until a person sets `real_ok`. The brain offer is a prototype: `tools.py` is not wired |
| Console | `console_app/src/pages/factory/` (Jobs, Library, bench) | Jobs stage by stage, and a skill viewer with replay |
| Operator docs | `docs/teleop_collection_day.md`, `docs/teleop_headset_run_sheet.md` | The day's checklist, the run sheet, and the "Before the real robot" list |
| AgiBot World tools | `roplay/learn/abw.py`, `scripts/learn/abw_to_lerobot.py` | Map AgiBot World G2 data to the same 21-dim layout (left arm 7, right arm 7, grippers 2, waist 5) |

The lesson behind the "one stroke" rule: five RLDX pick students trained on planner episodes all scored 0/10. The
likely cause is a teacher with many grips at about 50 % success, which leaves the student averaging between them
(`skill_factory_runner.md`, 12-08). A person using one stroke gives the model one mode to learn.

**RLWRLD internal tools.**
- **RRC** has a web UI and a LeRobot v2.1 saver that writes success, fail or discard per episode, plus a
  human-in-the-loop mode. It has no G2 + OmniPicker config. Its core is x86_64 only, so it cannot run on the Thor,
  and its G2 driver has no gripper control (`~/rd-rrc-release/docs/agibot_g2_handoff.md`).
- **RLDX 1.1** is the model.
- **DexBench** is an Isaac Lab benchmark. It is not needed for this task.

### What AgiBot's own teleop gives us

| question | what we know | source |
|---|---|---|
| Hardware | A Pico headset with the vendor's app. The "data collection and teleoperation kit" and the online platform are sold separately. The A2's kit adds "AimMaster" one-click record and playback | G2 manual (`skill_factory_runner.md` s.2); [A2 kit listing](https://www.robotshop.com/products/agibot-a2-ultra-a2-lite-teleoperation-kit) |
| On our robot | `teleop_main_node`, `pico_adapter` and `dds_record` were running at idle on 11-23. The HMI proxy carries `/remote/vr_data` (`genie_msgs.VRData`) and `MotionControlService/Record` / `Replay` | `skill_factory_runner.md` s.2; `~/roplay_data/visit_1128/gdk/conf/dds/hmi_proxy.prototxt` |
| Recording format on the robot | **Unknown.** The name `dds_record` suggests a raw DDS topic log. The "Record / Replay" pair looks like teach-and-replay of joint motion, not a dataset | inference: **ask the user** |
| Format after AgiBot's pipeline | [Genie Studio / Genie Data](https://genie.agibot.com/en/geniestudio) does task templates, validation, annotation and dataset management. No export format is stated. The published result, [AgiBot World 2026](https://huggingface.co/datasets/agibot-world/AgiBotWorld2026), is LeRobot v2.1: one parquet and one mp4 per camera per episode, `state/joint/position`, `action/joint/position`, `*_effector/position`. Labels: `is_result_succeed`, step segments with `success_frame_index`, 2-D boxes. Licence CC BY-NC-SA 4.0. Older AgiBot World Beta raw data is h5 + mp4, and [any4lerobot](https://github.com/Tavish9/any4lerobot) (MIT) converts it | web |
| Joint names | They match. Our converter already maps AgiBot World G2 (`robot_type g2a`) into our 21-dim layout. Arms are `idx21-27` (left) and `idx61-67` (right). The gripper differs: the data runs 0 open .. -0.91 closed, our command runs 0 closed .. -0.785 open. The converter maps this | `learned_models.md` s.1, `abw_to_lerobot.py` |
| Cameras | They match. `top_head` 640x400 is our `head_color`. `hand_left` / `hand_right` are 640x528, the same aspect as our GDK wrist frames (1280x1056) at half size. It also has fisheyes and head depth, which we don't train on | same |
| Safety | **Its commands do not pass through our motion gate, dead-man, caps or guard.** The vendor's own limits are not documented to us. Whether it fights our GDK servo for the arm (both writing) is unknown | run sheet; `skill_factory_runner.md` |
| Speed | Not held to our 0.3 rad/s. Our intake **rejects** episodes over the cap. A policy trained on faster motion would be clamped at run time and would no longer match its own training data | `teleop_collection_day.md` |

So vendor data would line up with our names and cameras through code we already have. What blocks it is the
format we haven't seen, the speed mismatch, and the safety bypass.

## 2. Options compared

| option | through our gate, dead-man and caps | our names and cameras | built today | headset | operator's view | licence | verdict |
|---|---|---|---|---|---|---|---|
| **A. Vendor teleop, then convert** | no: vendor path, e-stop only | yes, after a converter for an unknown format | works on the robot (user used it) | Pico | vendor app | vendor, closed | side job: 5-10 episodes on robot day; read the files; convert only if the format is clean and the speed is under the cap |
| **B. Our path** (`roplay/teleop`) | **yes** | **yes**, native | twin yes; real robot needs 5 items (s.3) | Quest + Pico browsers (WebXR, untried on device) | passthrough (look at the robot); panel shows state | ours | **recommended** |
| C. XRoboToolkit as the pose source for B | yes, if it only feeds poses into our controller | yes (via B) | no: one `PoseSource` class plus the PC service | PICO 4 Ultra native app; Quest via a separate app | native app; stereo video back at 82-95 ms ([paper](https://arxiv.org/html/2508.00097v2)) | PC service **Apache-2.0**; Unity client and Python samples **MIT** (the client also depends on the "PICO Integration" licence) ([org](https://github.com/XR-Robotics)) | **upgrade path** if the Pico browser's WebXR is poor or the operator needs the robot's eye view. Its service runs on Linux aarch64 (Thor untested) |
| D. Unitree xr_teleoperate (televuer) | only with its IK swapped for ours | via B | no | Vision Pro, PICO 4 Ultra **Enterprise**, Quest 3 | WebXR, WebRTC head camera | **Apache-2.0** ([repo](https://github.com/unitreerobotics/xr_teleoperate)) | borrow the WebRTC camera-to-headset idea; same transport as B otherwise |
| E. RRC on a G2 config | no: its own command path; our guard bypassed | needs a G2 + OmniPicker config | no (no stock-gripper config, x86 only, no gripper control) | Quest / Vive | RRC web UI + HMD | RLWRLD internal | borrow its UI and session states; don't drive the G2 with it now |
| F. Leader arms (ALOHA / GELLO) | only if fed through our IK | yes | no G2 leader exists; needs a matched 7-DoF build | none | direct | **MIT** ([GELLO](https://github.com/wuphilipp/gello_software)) | no: hardware project, and it mirrors joints (no IK, so no clamp before the arm) |
| G. UMI / DexUMI (no robot) | n/a | needs G2-matched fingers and camera on a handheld gripper | no | none | n/a | **MIT** ([UMI](https://github.com/real-stanford/universal_manipulation_interface)) | later, for scale; fits "Ray-Ban-first" thinking but not this checkpoint |
| others | | | | | | Open-TeleVision Apache-2.0 (stale since 2024-09), Bunny-VisionPro MIT (Vision Pro only), AnyTeleop (only dex-retargeting released, MIT), HOMIE **CC BY-NC** (non-commercial) | reference only |

Why B and not A:
1. **Safety.** B is the one path where the console's dead-man and STOP / PAUSE act on the teleop stream, where every
   command is clamped to 0.3 rad/s and 0.25 m/s *before* it is sent, and where the guard refuses out-of-range
   commands (run sheet, "Before the real robot").
2. **The data matches the runtime.** It is recorded at the speed and through the IK the learned skill will run
   with, on our clock, with our checks.
3. **Little is left to build:** five items, all in files that are not off-limits (s.3).

A's advantage is that it works today and that the user knows it. That is why it is worth 30 minutes on robot day as
a reference, not as the pipeline.

### Safety during teleop (our path)

| layer | what it does | status |
|---|---|---|
| Console dead-man | the page's 100 ms heartbeat; close the page and STOP latches. Armed from the console as for every real run | exists; the dead-man from the new page is a robot-day check |
| Hardware e-stop | a second person holds it the whole session | rule |
| Clutch (headset grip) | the arm follows only while held; let go and it brakes | built. **It is not the dead-man**, by design |
| Stale stream | a pose older than 0.15 s holds the arm, latched until the clutch is re-taken | built; to be measured with headset off / Wi-Fi off / browser closed |
| Caps | 0.3 rad/s per joint and 0.25 m/s per link point, applied before sending; NEAR caps in any speed mode | built |
| Guard + `RealG2.servo` | the skill guard (driven arm and gripper only), joint ranges, wrist rule `|j6|+|j7| <= 1.92`, elbow `j4 <= -0.1`, motion gate ownership, 15 ms watchdog | exists |
| Scene | a fresh look with the box in it, so the IK keeps the arm off the table | to build (RealRig) |
| Contact force | **none**: the contact watch only logs | open. The first real pushes are slow and done by someone who has practised in the twin |

The vendor teleop has none of these layers from us. If it is used, run it only with our runtime stopped (one writer
to the arm), with the e-stop held and the robot moved back from people. Then compare its speed against our caps
from its own logs.

## 3. Data path, step by step

| # | step | reuses | to build |
|---|---|---|---|
| 0 | **Real rig** | `RealG2`, `motion_gate`, `GuardedRobot`, `teleop/controller.py` | `RealRig` in `roplay/teleop/rig.py`: a fresh look with the box, reset = the demo crouch. `RealG2.camera_frame` for three colour cameras (GDK `get_latest_image`, `timestamp_ns`), on their own thread and shrunk at capture. Joints and cameras on one clock. One `get_joint_states` per tick. The session runs on the Thor with a certificate for its address (run sheet items 1-5) |
| 1 | **Record** | `teleop_session.py --source webxr`, `RawRecorder`, `roplay_teleop/1` | nothing beyond step 0. Episodes go to the Thor's `/data`, then are copied to the Mac. Frames stay on our machines (Ray-Ban rule) |
| 2 | **Check** | `teleop_check.py` (`validate.py`) | set `stale_image_level` from one still real recording (the twin's 0.02 means nothing on a real camera) |
| 3 | **Review in the console** | Factory page bench (replay), Jobs page | the Teleop page (s.4): per-episode video beside the replayed joints, the operator's verdict, a reviewer's verdict, a cut |
| 4 | **Intake to the dataset** | `job.py new example_teleop_close_box.json`, `TeleopDemos`, `intake.py`, `lerobot21.convert` (hold out whole layouts) | none. Stay on **LeRobot v2.1**: RLDX reads v2.1, and current LeRobot v3.0 code refuses v2.1 without conversion ([v3 docs](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)) |
| 5 | **Train on the desktop** | `RldxTrainJob` -> `train.sh` -> `rldx_train_desktop.sh` (`BASE=RLDX-1.1-PT-IMG`, `g2_config.py`) | confirm the desktop copy matches (s.6) |
| 6 | **Serve** | RLDX's server on the desktop; `RldxPolicy` ZMQ client | confirm the wire format (`RldxEnvelope` is a guess) and the real latency (manifest says 60 ms, a guess). Later on the Thor: nvfp4 at 86 ms (RRC handoff, from `RLDX-1.1/docs/optimization.md`) |
| 7 | **Gate** | `LearnedGate`: replay audit in the twin, twin on held-out layouts (`twin_required: false`), real trials from `real_trials.jsonl` (20+, 80 %, no stop) | the real success check (a fresh look reads one closed box where it stood) is described, not built |
| 8 | **Register** | `RldxTrainJob` writes the manifest from the `pick_rldx` template; `skilltools.offer` shows it to the brain | the register slot is still a stub for this route. Wiring into `orchestrator/tools.py` is an off-limits file and needs the user's go. A person sets `real_ok` after the gate |

Recovery data comes after the first student, not before. Run it, and where it is about to fail, take over, put it
back and show the correction; train on those. This is the RaC / HG-DAgger pattern
([RaC](https://arxiv.org/abs/2509.07953): its tasks include takeout-box packing and lid sealing; RRC's HIL mode and
AgiBot World's intervention segments do the same). Our session can record this if the policy and the clutch share
the arm. That handover is not built.

## 4. Console "Teleop" page

A fifth tab next to Setup / Operate / System / Factory (`console_app/src/App.tsx`, `PAGES`). It moves nothing by
itself. The top bar's safety buttons and the dead-man stay as they are.

| area | shows | borrowed from |
|---|---|---|
| Session bar | state (idle / recording / verdict), episode n of target, layout number, Start / Stop / **Success / Fail / Discard**, Move to start pose | RRC web UI ("Session" area; keys S / F / Backspace, Space start / pause) |
| Link | headset connected, `link ms`, sample age, clutch held, **HELD: <why>** | our `teleop.js` panel |
| Speed | joint and link speed against the caps, live and per-episode top | console `SpeedPill`, session `stats()` |
| Cameras | head + both wrists, live | Operate camera strip |
| After each episode | the intake's verdict line by line (timing, sync, speed, idle) within seconds; the operator's mark beside the checker's | `teleop_check.py`; LeRobot's per-episode cadence report ([docs](https://huggingface.co/docs/lerobot/il_robots)) |
| Coverage | a top-down map of where the box has stood (20 x 15 cm area, angle, lid start angle), good episodes per layout, which cells are still empty | new; the idea is AgiBot World's per-task dashboards and the "20 layouts x 4-5" rule |
| Review | any episode: the videos synced with the joint plot and the twin replay; mark good / bad, cut ends; a "problem episodes" filter (sync warnings, near-cap speeds, long idle) | Factory bench; the LeRobot visualiser's problem-episode filter ([tools](https://huggingface.co/docs/lerobot/using_dataset_tools)); Rerun for deep dives |

For one-off deep review, use Rerun (MIT / Apache-2.0, a local viewer, also the LeRobot visualiser's backend). Skip
Foxglove: it has been proprietary since 2024 and needs seats ([pricing](https://foxglove.dev/pricing)). Lichtblick
(MPL-2.0) is the open fork if MCAP logs ever matter. `lerobot-edit-dataset` (Apache-2.0) can delete, split and
merge episodes but has no trim; our intake already trims idle ends.

## 5. Recording-day checklist: close the box

The base checklist is `docs/teleop_collection_day.md`. These are the additions and the numbers behind them.

**Before (blocking):**
- [ ] Step 0 built and run on the twin from the Thor. Measure the tick's cost against the 15 ms watchdog.
- [ ] Both headsets have loaded the page and driven the twin, including the stale-stream hold (headset off, Wi-Fi
      off, browser closed: each holds within 0.15 s plus braking).
- [ ] A 30 s free-air drive on the robot at the caps, with the e-stop held. Read the top speeds.
- [ ] The dead-man from the console page is armed. Two people: an operator, and an e-stop holder who also resets the box.
- [ ] At least 5 boxes of the demo model (the crease wears out), the demo table, demo lighting.
- [ ] One test episode passes `teleop_check.py`, with camera lag under 50 ms.

**How many.**

| source | task | demos -> success |
|---|---|---|
| [ACT](https://arxiv.org/abs/2304.13705) | open a cup lid (from scratch) | 50 -> 84 % |
| [Mobile ALOHA](https://arxiv.org/abs/2401.02117) | cabinet: open, place, close | 50 -> 85 % (close step 95 %) |
| [GR00T N1](https://arxiv.org/abs/2503.14734) | place, then close a drawer / cabinet (VLA fine-tune) | 10 % / 100 % of 15 min-3 h per task -> 62 / 71 % average |
| [RLDX-1](https://arxiv.org/abs/2605.03269) | their real fine-tunes (no lid task) | 40-108 per task; object-in-box 90 -> 91.7 % |
| [pi0](https://arxiv.org/abs/2410.24164) | to-go box packing and closing, microwave close | 1-5 h; per-task counts in figures only |

**Plan:**
1. A **pilot of 20 good episodes** on 5 layouts. Train, then replay and look.
2. **Collect to 100**, ending with at least 80 good on at least 20 layouts. This is the job's `human_demos_wanted`.
3. **20-40 recovery episodes** after the first student.
4. **20+ real trials** on unseen layouts for the gate.

At our cap an episode is 20-45 s, so 100 takes about 2.5-3 h with resets. The ACT, Mobile ALOHA and RLDX-1 counts
are as reported by the papers. A search agent read the GR00T N1 and pi0 figures, and I didn't recheck them.

**Variations (one layout = box position, angle and lid start, recorded honestly):**
- Box anywhere in 20 x 15 cm in front of the right arm, turned up to ±30 deg.
- Lid from just past upright to nearly flat.
- 2-3 box copies, swapped across layouts, so wear is spread.
- Distractor items only in the last quarter.
- Keep fixed: stance, head pose, table, box model, arm (right), and **one stroke**. Close the gripper before Start,
  then push the lid over its hinge from the robot's side.

**Success label:** **ok** only if the lid is fully shut and the box moved under 2 cm. Otherwise **not ok**: kept,
not trained on (as DROID does: [paper](https://arxiv.org/abs/2403.12945)). The reviewer can overrule the mark in
the console. The checker rejects on its own rules; nothing is deleted by hand.

**After:** `job.py new ... --id close_box_v1`, copy the recordings into `stages/04_teacher/demos/`, then
`job.py run`, then train on the desktop.

**Later tasks.**
- **Burger into the box:** test the planner's pick first. It is a soft, rounded package, but a parallel pinch may
  do. Teleop only for what the planner fails. If needed, plan 100-150 episodes over burger pose, box pose and
  burger copies. AgiBot World's 13,400 bag and wrapper pick steps are candidate co-training data (licence
  CC BY-NC-SA).
- **Drink:** a planner pick plus choice. No teleop needed beyond the 10-20 grip-prior picks in Plan 12-10.
- **One RLDX model for close_box + burger_into_box** (language-conditioned) once both exist.

## 6. Open questions for the user

**On the vendor teleop you used:**
1. What did it write, and where: files on the robot, a DDS log, Genie Studio, or nothing? Which headset model
   (PICO 4 Ultra, or Enterprise) and which app? Did you see a speed setting?
2. Must `teleop_main_node` / `pico_adapter` be stopped for our GDK servo to own the arm, or do they idle harmlessly?
3. Did the vendor teleop show the robot's camera in the headset? Did you miss it, or was looking at the robot enough?

**On the task:**

4. One arm pushing (today's plan), or two hands (hold the box and flip the lid, as in the old demo-2 sketch)? Two
   hands means both arms in the controller (supported, untried) and more episodes.
5. Is the box the final demo model, and are there at least 5 copies?
6. Is a native PICO app (XRoboToolkit, option C) acceptable if the browser page disappoints? It needs developer
   mode and a sideload.

**To check on the desktop's `~/Workspace/RLDX-1.1`** (our notes come from the laptop's `RLDX-v1.1.0` copy):

7. Version and commit. Does it match v1.1.0, and does `rldx_train_desktop.sh` still match `run_train_d.sh`?
8. **The `AGIBOT_GRIPPER` embodiment tag** (in `rldx/plugins/rldx_1_5_pt/tags.py`). Can we train on it instead of
   `GENERAL_EMBODIMENT`? What state and action layout and statistics does it expect? A pretrained head for our
   layout could cut the demos needed. This is the biggest unknown.
9. Relative actions: does `meta/relative_stats.json` get written as `g2_config.py` assumes? Does `--video-length`
   > 1 or state history work for this base?
10. Recommended steps, batch and LoRA settings for about 80 episodes on one 32 GB card. Does it do gradient
    accumulation? Should a checkpoint save only adapters (a full model is about 13 GB a save)?
11. Its inference server's wire format: endpoint, msgpack layout, reply shape, `action.` keys, absolute or relative
    in the reply. Real-time chunking off or on? The language key it reads?
12. The Thor serving image (`serve-image.yml`) and nvfp4 path, and their measured latency for a 3-camera G2 setup.
13. Does its loader read success labels, or must we filter (we filter at conversion today)? Does it train several
    tasks in one run?
14. FFmpeg for torchcodec in its env (the laptop needed a workaround).

**Other:**

15. Is H100 time available if the 32 GB desktop is too small for enough passes? (It is asked for through
    #team_infra_and_data_request.)
16. Should robot-camera recordings of people be blurred or trimmed before they go to the desktop? They stay on our
    machines either way.

## Sources

- In this repo: `docs/research/skill_factory_runner.md` (Teleop route; Teleop capture; RLDX-1.1 student),
  `docs/teleop_collection_day.md`, `docs/teleop_headset_run_sheet.md`, `docs/research/learned_models.md`,
  `docs/library.md`, `roplay/factory/rldx/README.md`.
- Internal: `~/rd-rrc-release/docs/agibot_g2_handoff.md` and its `docs/getting_started/web_ui.html`,
  `docs/data/{episode_recording,lerobot_dataset}.html`.
- Web:
  - Stacks: [XRoboToolkit paper](https://arxiv.org/abs/2508.00097), [XR-Robotics org](https://github.com/XR-Robotics),
    [xr_teleoperate](https://github.com/unitreerobotics/xr_teleoperate),
    [Open-TeleVision](https://github.com/OpenTeleVision/TeleVision),
    [Bunny-VisionPro](https://github.com/Dingry/BunnyVisionPro),
    [dex-retargeting](https://github.com/dexsuite/dex-retargeting), [OpenHomie](https://github.com/OpenRobotLab/OpenHomie),
    [ALOHA](https://github.com/tonyzhaozh/aloha), [GELLO](https://github.com/wuphilipp/gello_software),
    [UMI](https://github.com/real-stanford/universal_manipulation_interface), [DexUMI](https://github.com/real-stanford/DexUMI).
  - Data and tools: [LeRobot](https://github.com/huggingface/lerobot), [Rerun](https://github.com/rerun-io/rerun),
    [Lichtblick](https://github.com/lichtblick-suite/lichtblick),
    [AgiBot World 2026](https://huggingface.co/datasets/agibot-world/AgiBotWorld2026),
    [Genie Studio](https://genie.agibot.com/en/geniestudio).
  - The papers in the tables above.
- Licences of the GitHub projects were read from their LICENSE files on 12-11 (XRoboToolkit PC service Apache-2.0,
  Unity client MIT plus PICO Integration terms, Teleop-Sample-Python MIT, xr_teleoperate Apache-2.0, LeRobot
  Apache-2.0, Rerun MIT / Apache-2.0).
- Not verified here:
  - XRoboToolkit on the Thor.
  - Whether xr_teleoperate works with a consumer PICO 4 Ultra.
  - The vendor kit's file format.
  - All the RLDX items in section 6.
