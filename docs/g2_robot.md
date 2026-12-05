# AgiBot G2 — what RoPlay runs on

Measured on our G2 (2026-11-23..25) or taken from the vendor GDK docs that ship on the robot
(`~/app/gdk/site/`). Internal company notes live elsewhere; this file holds only what RoPlay
needs.

## Constraint

**Everything runs on the robot.** One Python 3.12 process on the G2's Jetson Thor calls the
vendor GDK (`agibot_gdk` 4.1.5) directly. No ROS, no external PC while running.

| Layer | Use |
|---|---|
| Joint / gripper control | `joint_servo_control` (100 Hz stream), `move_end_effector_joint` |
| Reaching a pose | `end_effector_pose_control` (vendor whole-body IK, 50 Hz stream, small moves) |
| Seeing | head RGB-D via `Camera`, frames via `TF` |
| Character | `Interaction`: TTS, audio, video playback, ASR, 7 LED strips |
| Skills, personas, memory, orchestration | RoPlay |

## Robot facts

- **Access:** USB-C Ethernet to the robot's 10 GbE port, robot `10.42.1.101/24`, give the
  laptop a static `10.42.1.x`. SSH user `agi`. The robot has its own Wi-Fi for internet.
- **Software:** Ubuntu 24.04, PREEMPT_RT kernel, L4T R38.4, CUDA 13.0, ROS 2 kilted (unused).
  GDK: `source ~/app/env.sh` then `import agibot_gdk` (cp312, system Python 3.12).
- **Disk:** `/` is only 26 GB — venvs, weights and logs go on `/data` (1.4 TB). `/data` is
  root-owned: someone with the robot password runs `sudo install -d -o agi -g agi /data/roplay`
  once; until then scripts write to `~/roplay_data`.
- **Code on the Thor (2026-12-01):** a git checkout now sits at `~/roplay_git`, cloned from a bare
  repo `/data/roplay/roplay.git` that the laptop pushes to over SSH (no GitHub creds on the robot):
  `GIT_SSH_COMMAND="ssh -i ~/.ssh/id_ed25519_personal" git push agi@10.42.1.101:/data/roplay/roplay.git g2-runtime`,
  then `git -C ~/roplay_git pull` on the Thor. The running copies (`~/roplay_src` console + voice,
  `~/roplay_g2` A4) are untouched plain copies; move each onto the checkout only with someone at the
  robot. The four venvs in `/data/roplay` (`venv`, `brain-venv` with MuJoCo + mink, `llm-venv`,
  `vllm-venv`) are frozen in `configs/thor/*.lock.txt`; `venv` and `brain-venv` (both
  `include-system-site-packages = true`) get `agibot_gdk` and `rclpy` from the system.
- **Twin model on the Thor (2026-12-02):** the built twin is gitignored and kept once per MuJoCo
  version, `data/twin/g2/mj<version>/` (`g2.xml`, `g2.xml.source`, `meshes/`). `brain-venv` runs
  MuJoCo **4.0.1**, so the Thor needs `data/twin/g2/mj4.0.1/`, built by the Mac's main `.venv` (also
  4.0.1; the eyes venv's `mj4.1.0/` is ignored there). The Thor has no `third_party/` to rebuild
  from, so a copy whose `g2.xml.source` doesn't match the Thor's code is a hard error: after any change
  to `roplay/sim/g2_model.py`, `roplay/embodiment/profile.py` or `configs/robots/agibot_g2_omnipicker*.yaml`,
  rebuild on the Mac (`.venv/bin/python -m roplay.sim.g2_model`, then `-m roplay.motion.reach` for the
  reach maps, whose key includes the model's hash), check with `scripts/robot_day_twin_check.py`, and
  rsync `data/twin/g2/mj4.0.1/` and `data/reach/` to the checkout on the Thor.
- **Power:** at 0 % battery the robot boots and then cuts out within minutes (no clean
  shutdown in `last -x`). `Robot.get_chassis_power_state()` gives per-battery `battery_soc`,
  `battery_soh`, faults, charge current and `charge_plug_insert_state`; it runs fine on the
  charger (≈ 47.5 V, ~15 A in). Check SoC before a session.
- **CPU:** an SSH session is confined to 3 cores (11–13), shared with vendor processes.
- **Joints (22 + 2):** waist `idx01..05_body_joint1..5`, head `idx11..13_head_joint1..3`,
  arms `idx21..27_arm_l_joint1..7`, `idx61..67_arm_r_joint1..7`, grippers
  `idx31_gripper_l_inner_joint1`, `idx71_gripper_r_inner_joint1`.
- **Limits (rad):** arm j1/j3/j5 ±3.0718, j2 ±2.0595, j4 [−2.4959, 1.0123] (keep ≤ −0.1 — the
  elbow must not straighten), j6 ±1.0123, j7 ±1.5359, wrist |j6|+|j7| ≤ 1.92; head ±1.5708 /
  ±0.3491 / ±0.5236; body j1 [−1.0822, 0], j2 [0, 2.653], j3 [−1.907, 1.039], j4 ±0.4364,
  j5 ±3.0456. Stay ≥ 0.035 rad inside the reported limits: the controller's reactive limit
  zone can raise errors.
- **Gripper:** OmniPicker (1-DOF pinch), `move_end_effector_joint([rad], [0.0], "right_tool")`.
  **0.0 = closed, −0.785 = fully open.** Commanding 0.0 keeps squeezing (~22 effort).
  −0.3 reaches −0.294 within 0.5 s.
  **Opening width = 150 mm/rad × |angle|** (measured with a ruler, 2026-11-26:
  −0.785 / −0.6 / −0.4 / −0.2 / 0 → 120 / 90 / 60 / 30 / 0 mm; matches the 120 mm spec stroke).
  A 66 mm can needs ≈ −0.44 rad. The URDF's linkage approximation predicts only ~85 mm
  open — don't use it for widths. `g2common.gripper_angle_for_width()`.
- **Gripper width reading and finger fit (2026-12-03).** The width the stack reads and commands is
  the 150 mm/rad *reading*, not the gap between the pads: in the twin the tip gap is ≈ reading + 7 mm;
  on the robot (11-28 can) reading ≈ pad gap − 1.6 mm. The fingers are not parallel plates: the
  linkage turns them as they open, so open wide they are a V (twin, 95 mm reading: tip gap 103 mm,
  20 mm in from the tips ~87 mm, 30 mm in ~80 mm; nearly parallel by 60 mm). An "item + 15 mm"
  pre-shape at a 30 mm-deep top grip put a finger root on a 75 mm cube's edge (12:59 pick: hand
  8 mm high, 9.5 mm off, 92.7 mm stall). Since then `roplay/motion/fingers.py` fits each grip: the
  opening keeps every finger face ≥ max(5 mm, 2σ_xy of the item's position) off the item at every
  depth it reaches, the grasp point backs out along the approach until the fingers no longer meet
  the item first on the edge of its end nearest the palm (there only the **pads**, the distal 15 mm
  of each finger, may touch: a box's top edge) and close across (near) its widest part (a can's
  near half squeezes out), and it predicts the stall reading. The grab opens to exactly
  that opening (no narrower pre-shape), gates on the **measured** TCP (FK of the joint readings
  after a 0.25 s settle: > 4 mm short along the approach = landed on something → back off, retry
  once, then abort and look again), and after closing refuses a stall wider than predicted + 3σ
  (an edge, not the pads) before lifting. Numbers the model can't give live in
  `configs/robots/agibot_g2_omnipicker_gripper_calib.json` (JSON: editing it doesn't rebuild the twin).
  **Robot-day measurements** (fill that file):
  1. *Gauge blocks:* close on 30 / 50 / 66 / 80 / 100 mm blocks held centred on the TCP, pads only
     (block top 10 mm into the hand) and 30 mm deep; record the settled reading per block and depth
     → `reading_offset_real_m` (real reading − the twin's predicted stall) and whether the deep stall
     is wider (the V on the real fingers).
  2. *Pad length:* the rubber pad's length from the tip → `pad_len_m` (15 mm is a review estimate;
     it decides how deep every grip goes).
  3. *Closing centre:* where each block ends up along the finger axis relative to the TCP at
     3 openings → `centre_offset_m` (the twin has +4.5 mm at 95 mm, +5.6 mm fully open: maybe a
     twin linkage artefact).
  4. *Free-air settle error:* at ~6 arm poses over the table, command a pose, wait 0.25 s, FK of the
     measured joints vs the command → `free_air_settle_err_m` (the measured gate allows this on top
     of its 4 mm / 6 mm).
- **Arm moves:** `move_arm_joint(pos, vel, group)` is blocking; group 0 left / 1 right takes
  **7** values, group 2 both takes 14. 0.1 rad at 0.1 rad/s took ~1.75 s and landed ~2 mrad
  short (joint impedance).
- **Control mode:** boots in `control_mode 3` (joint impedance); 1 = joint position,
  2 = Cartesian impedance. Persists until changed or reboot. Joint APIs accept 1 and 3.
  `enable_low_latency=True` on servo calls **bypasses the controller's protections** — never use.
- **Cameras (30 Hz):** head color 640×400 JPEG, head depth 640×400 Z16 (mm), head stereo
  1920×1536, wrist color 1280×1056 (no wrist depth published). Intrinsics via
  `Camera.get_camera_intrinsic`, head RGB-D mount via `TF.get_tf_from_sensor(kHeadRGBDToHeadLink3)`.
- **URDF:** on the robot at
  `~/app/share/genie_robot_description/urdf/G2_t2v2_crs/G2_t2v2_crs_omnipicker.urdf`.

## Probe results (2026-11-26, `runtime/g2/probe.py`)

- **Boot:** GDK services answer only a few minutes after power-on — at 1 min uptime config,
  camera and motion-control reads time out; at 4 min everything worked.
- **End-effector poses** come from `get_motion_control_status()`: frames `arm_l_end_link`,
  `arm_r_end_link`, `left_tool0_body`, `right_tool0_body`, in `base_link`. TCP = flange
  (identity `tcp_transform`), payload 0. Pose-control frame: `arm_*_end_link`.
  At rest: right flange ≈ (0.637, −0.248, 0.899) m, left ≈ (0.656, 0.235, 0.947) m.
- **TF tree is empty** (`get_all_frame_names()` = `['base_link']`), so `get_tf_from_base_link`
  fails for every link. The head camera's pose in `base_link` must come from forward kinematics
  (URDF + body/head joint states) until we find what publishes TF.
  **Correction (from the 2026-11-28 snapshot, `data/robot/g2_2026-11-28/pose_tf.json`):** the GDK `TF`
  does report the tree (60 frames) once the robot has been up a while, and it agrees with our FK to
  0.00 mm (docs/plan.md). We still use our own FK; the TF is a cross-check (and the base's odometry).
- **Sensor extrinsics work:** `kHeadRGBDToHeadLink3` t=(0.0999, 0.0285, 0.1081),
  q=(0.5833, −0.6032, 0.3920, −0.3771); `kHeadDepthToHeadColor` t=(−0.0238, −0.0003, 0.0002)
  (≈ identity rotation); `kRightHandRGBDToArmREndLink` t=(−0.0024, 0.0951, 0.0664).
- **Intrinsics [fx, fy, cx, cy]:** head color 305.50, 305.44, 319.60, 200.60 (+ 5 distortion
  coeffs); head depth 314.64, 314.64, 316.75, 203.0 (no distortion); right wrist color 484.82,
  484.60, 638.89, 528.38. **Depth is not registered to color** (different intrinsics, 2.4 cm
  offset) — reproject depth into the color frame with `kHeadDepthToHeadColor`.
  **Correction (2026-12-03, from the saved images):** the head depth image we receive is already
  registered to the colour image — depth edges sit on colour edges at the same pixel (~1 px) at
  every range, and read that way the arms fit their model twice as well (12.6 -> 6.8 mm rms).
  The intrinsics above describe the depth sensor, not the image we get. Since 2026-12-04 the
  profile says so (`head_depth.registered_to_color: true`) and every reader (eyes, in-hand check,
  rally table/person watch, see_table, scene_check) reads the image on the colour camera's grid
  through `roplay.perception.camera.depth_reading` (colour pose, intrinsics 305.5 and lens); the
  twin renders it the same way. Check: `scripts/eyes_selfcal.py`; corrections on top (since 12-04: a
  -0.26 deg pitch / 0.80 deg roll of the depth reading, fitted over 60 saved looks; the file's note
  has the numbers): `configs/robots/agibot_g2_omnipicker_head_calib.json`, or `ROPLAY_HEAD_CALIB`.
- **Joint impedance (mode 3 default) kp/kv per arm joint:** 400/30, 400/30, 400/30, 500/25,
  300/25, 200/10, 200/10.
- **Enums:** `EndEffectorControlGroup` has kLeftArm / kRightArm / kBothArms plus `*Waist`,
  `*WaistLift`, `*WaistPitch` variants (use plain kRightArm so the waist stays put);
  `LedStripMode` kHold (steady), kFlash, kSequence, kReverseSequence, kSineBreath,
  kTriangleBreath, kSync; `Language` kLanguageChinese / kLanguageEnglish.
- **Voice:** current language is **Chinese**; an English voice (`lucyfa`) is configured.
  English TTS needs `set_language(kLanguageEnglish)`, which persists on the robot.
- **GPU tooling:** `/usr/local/cuda/bin/nvcc` (not on PATH; link with `-cudart shared`),
  `tegrastats`; no torch/cupy in system Python, numpy 2.3.5.

## Known risk: GPU load vs arm control

GPU interrupts share cores with the motion controller's messaging threads, and the motor layer
force-stops the arms if it sees a 15 ms command gap. Heavy GPU or camera-encoding load on the
Thor may therefore stop the arms. `runtime/g2/gpu_gate.py` measures this before any model runs
onboard.

## GPU gate result (2026-11-26) — passed

`gpu_gate.py` on the right wrist roll (±0.08 rad, 4 s period, 100 Hz servo), with
`gpu_burn` (FMA kernels + 64 MB host↔device copies) for 60 s:

| phase | servo ticks | client lateness p99 | tracking error p50 / max |
|---|---|---|---|
| hold | 200 | 0 ms | 0.7 / 0.8 mrad |
| no load (20 s) | 2001 | 0 ms | 5.8 / 10.0 mrad |
| **GPU load (60 s)** | 6001 | 0 ms | 6.1 / 10.3 mrad |
| after (10 s) | 1001 | 0 ms | 5.4 / 11.2 mrad |

- The load was real: `tegrastats` VDD_GPU 7.5 W idle → ~22 W for exactly the 60 s window.
- No motion-control, HAL or joint errors; no watchdog / force-stop in the HAL log; ended
  2 mrad from start; waist and other arm joints moved 0.0 mrad.
- The HAL logs `Message latency exceeded 1500us` about once a second at 1507–1538 µs **with and
  without load** (same range before the test) — a constant offset, not load-induced.
- One 255 ms gap in our command stream (the script waiting for the load process to exit)
  produced no error: the servo holds the last target.
- Limits: 60 s, one joint, synthetic load, no camera encoding. Re-run with the real perception
  model + camera decoding before trusting long runs.

## Bring-up results (2026-11-27)

- **Cartesian nudge** (`ee_nudge.py right --dz 0.02`, kRightArm): reached the +2 cm target within
  0.4 mm, returned within 1.4 mm, waist 0.0 mrad, no errors.
- **Character:** `set_language(kLanguageEnglish)` works (en voice `lucyfa` now current, persists).
  **`play_tts` fails in both languages** — the request reaches the voice service
  (`/aimdk_msgs/srv/TtsGenerate`) and comes back with result 1 in ~5 ms; the robot has internet.
  Open. LEDs (`set_led_strips`, kHold) return 0; head nod 0.1 rad reached 0.1003 and returned exactly.
- **Head camera** (`cam_snap.py`): color JPEG + Z16 depth with identical timestamps; 85 % valid
  depth, table ≈ 1.1 m at image centre.
- **Head camera pose by FK** (`cam_fk.py`): URDF FK of `arm_*_end_link` equals the controller's
  reported flange poses to 0.0 mm, so the URDF body/arm chain is exact. Camera in `base_link` =
  `FK(head_link3) @ T(kHeadRGBDToHeadLink3)` (quaternion x,y,z,w; **not** inverted), an optical
  frame (z forward). Verified by projecting both reported flanges into a live frame — they land
  on the wrists. At the boot pose the camera is at (0.28, 0.03, 1.46) m, looking forward-down.

### Cameras and audio (2026-11-27)

- **Streams that publish (all 30 fps):** head color 640×400 JPEG, head depth 640×400 Z16, head
  stereo left/right 1920×1536 JPEG, left/right wrist color 1280×1056 JPEG. **Not published:**
  head fisheyes (left/right/back), all wrist depth and upper/lower wrist cameras.
  (`get_image_fps` can read 0.0 on its first call while frames are fresh.)
- **The Thor has no speaker or microphone** (ALSA shows only HDMI). Voice runs on a separate
  interaction board reached through `gdk_lumina_adapter` (`~/app/gdk/config/lumina_bridge_config.json`:
  `/voice/tts/text → /aimdk_msgs/srv/TtsGenerate`, `/voice/play_audio → PlayVoiceAudio`,
  `/voice/asr/utterance`, plus `/voice/set_current_site` and `/voice/site_state`).
- `play_audio(path)` returns result 2 for a WAV on the Thor: the vendor docs say audio files must
  be put on the voice board with an ops tool, `data_push`, which is not on the robot and not in
  the docs. `play_tts` returns result 1 (cause unknown; the "site" setting is a suspect).
- RAM is not a constraint (17 GB of 123 GB used with the vendor stack running); CPU is — an SSH
  session is held to 3 cores and the vendor stack keeps the load average around 22.

### Onboard computers and buses (2026-11-27)

```
                         laptop 10.42.1.200 ──(10 GbE, xfi2.10g)──┐
   office Wi-Fi (wlan0, internet) ─────────────────────────────┐  │
   robot hotspot (wlanap0) ── 10.42.6.100 (one client, unknown)┐│  │
                                                              ▼▼  ▼
┌──────────────────────── Jetson Thor  "G2-series" ────────────────────────┐
│ Ubuntu 24.04 RT · 14 cores · 123 GB · GPU · all vendor services + GDK     │
│ 10.42.0.101 (VLAN 20) · 10.42.80.101 (VLAN 80) · 10.42.1.101 · 10.42.2.101│
│ cameras (head RGB-D, stereo, wrists) attach here; ROS 2 unused            │
└───┬──────────────┬───────────────┬────────────────┬──────────────────┬────┘
    │ VLAN 20      │ VLAN 20       │ VLAN 80 (UDP)  │ EtherCAT ecat0-2 │ CAN0-5
    ▼              ▼               ▼                ▼                  ▼
 voice/head     2× Livox lidar   lower-limb MCU   14× CoolDrive JMDT   (not yet
 board          10.42.0.122/.123 10.42.80.180     joint drives,        mapped)
 10.42.0.111                     (chassis/base,   branch G2_T1
 AISpeech RK3588S                 heartbeat :1252) 1 ms cycle
 Ubuntu 22.04, 8 cores, 8 GB
 speaker amp AD82128, 4-ch mic ES7210
 face screen (boot video), ASR/TTS agent
 reach: `adb connect 10.42.0.111:5555` from the Thor (root shell); SSH rejects the factory password
```

- **Voice/head board:** `aima-agent-app` (cwd `/agibot/software/agent_a/bin`, logs `/agibot/log/agent/`)
  does ASR, dialog, TTS and the face UI; `aima-audiohal-app` drives the speaker/mics. TTS is a cloud
  provider with an offline cache; our `play_tts` calls fail with `error_msg="offline_cache_miss"`
  (the board has internet via the Thor; why cloud synthesis isn't used is still open).
- **`play_audio` works** when the file is on the voice board under
  `/agibot/data/var/hal_audio/file/`: `adb -s 10.42.0.111:5555 push x.wav /agibot/data/var/hal_audio/file/`
  then `Interaction.play_audio("/agibot/data/var/hal_audio/file/x.wav")` (16 kHz mono WAV;
  heard on the robot's speaker 2026-11-27 — the vendor `sweep_5db.wav` and our 660 Hz beep).
  This replaces the vendor's `data_push` tool and gives us speech via our own TTS → WAV.

### Listening (2026-11-27)

- `get_asr_text()` / `register_callback("get_asr_text", fn)` only deliver text **after the wake
  word** (vendor docs); the wake switch is off (`func_status.wakeup_enabled=False`), so nothing was
  recognised. Switch: `Interaction.set_wakeup_switch(True)` (persists). `set_call_mode(True)` turns
  on noise reduction and turns wake-up/ASR **off** (it is for calls).
- Wake words (voice board `agent_a/bin/cfg/wakeup.yaml`, current profile `你好精灵`):
  **"Hi Jini" (嗨基妮, "hi ji ni")** and "你好精灵" ("ni hao jing ling"); local + cloud wake-up.
- The mic device (ES7210, 4 mics + 1 reference) is held by `aima-audiohal-app`; `arecord` gets
  "busy". The board speaks AgiBot's AimDK interfaces: `/aima/hal/audio/capture` (raw),
  `/agent/process_audio_output` (noise-reduced), `AgentWakeUp`, `AsrText`, `GetAgentPropertiesRequest`.
  These ride AimRT's ROS 2 backend (domain 4, Fast DDS) but are **not visible** to `ros2 topic list`
  on the board or the Thor yet (discovery/profile issue, open).
- **Wake test (2026-11-27), switch on:** local wake-up works — "你好精灵" and "Hi Jini" are detected
  (log: `Wakeup word 'hi ji ni' detected, using English lang`) and the robot answers with a
  short cached greeting ("我在" / "Hi"). Nothing after that: every cloud call fails
  (`CloudCapabilityManager::send failed to send message`), so cloud ASR, dialog and TTS are all
  down — only offline-cached phrases play, and our `get_asr_text` callback never fires. The
  agent config also points a `ResourceService` at an unreachable private address
  (`10.0.1.40:51057`); why the main cloud link fails (account/activation/region/config) is open.
  The wake switch was left **on**.
- AgiBot's public AimDK docs for other robots (A2/A3/X2) describe turning off the built-in
  interaction pipeline (`only_voice` mode) and reading the noise-reduced mic audio — the route to
  our own ASR/dialog on top of their mic array and speaker.

### Voice models on the Thor GPU (2026-11-27, `roplay/voice`, warm runs)

| model | role | speed | quality check |
|---|---|---|---|
| Nemotron Speech Streaming EN 0.6B | STT main (streaming, 560 ms chunks) | 45–96 ms GPU per chunk; final text **114–146 ms after end of speech**; first words 1.1 s into speech | every word right; drops some end punctuation |
| Parakeet-TDT 0.6B v3 | STT main → fallback | 93–156 ms per sentence (load 21 s) | word-perfect on both TTS voices |
| Whisper large-v3-turbo | STT fallback | 350–650 ms per sentence | word-perfect |
| Kokoro-82M (GPU) | TTS | **80–240 ms for a whole reply** (RTF 0.02) | transcribed back word-perfect |
| Qwen3-TTS 1.7B CustomVoice | TTS | **RTF 2.1 — twice slower than real time**, 1–18 s to first audio | transcribed back correctly |

Update 2026-11-28: Qwen3-TTS 1.7B now runs at ~250 ms to first audio, RTF 0.40 (qwentts.cpp built
for sm_110, 8-bit); full STT/TTS bake-off and how in [voice_models.md](voice_models.md).

Qwen3-TTS as shipped (`qwen-tts` 0.1.1, bf16, sdpa) is too slow for conversation on the Thor;
Kokoro is the working main TTS until Qwen3 is accelerated or replaced. Peak GPU memory with
Parakeet + Whisper + both TTS loaded one at a time: 9.4 GB.

Nemotron streams (`run bench-stt`): text grows while the person talks, so the brain can start
before they finish and barge-in can be detected. Its mel features must be computed over the
continuous stream — featurizing each 560 ms chunk on its own zero-pads the chunk edges and gave
"noble pickles", stray full stops and doubled words at every boundary. Main STT is now
Nemotron with Parakeet (whole utterance) as fallback; Whisper stays available for Chinese.
Speaker volume: `Interaction.set_volume(0-100)` (no getter), `run ... --volume N`.

### Vendor processed mic audio (2026-11-28, closed: not usable)

`/agent/process_audio_output` (vendor AEC/denoised, VAD-cut) never carried audio on GDK 4.1.5
offline. What was established:

- DDS: a subscriber on the voice board must be a **super client** of the discovery server
  (`ROS_SUPER_CLIENT=TRUE`); the topic is BEST_EFFORT. Agent services answer only from the Thor.
- `run_mode` is read from `/agibot/data/var/interaction/speech_config.json` at agent start only.
  Setting `only_voice` there does take effect, but with the user talking the topic still
  published 0 messages and the agent logged no VAD events. Its pipeline (AISpeech SSPE + DTLN-aec +
  Silero with 450 ms minimum speech + cloud ASR with server VAD) depends on the cloud, and the
  450 ms minimum would drop a short "stop" anyway.
- Decision: replace it with our own front-end (below), reusing the one valid piece of the recipe
  (DTLN-aec). The vendor agent (`agibot-agent.service`, ~1.3 cores + 1 GB on the board) is
  **stopped and disabled**, `run_mode` back to 0 (backup `speech_config.json.orig_roplay`);
  re-enable with `systemctl enable --now agibot-agent` if ever needed. Only the audio HAL is used.

### Our audio front-end and barge-in (2026-11-28)

```
HAL capture 6 ch (4 mics + 2 speaker ref, 16 kHz)
  -> Mvdr beam + RLS echo canceller (segment.py)  -> turn audio for STT (linear, keeps words)
  -> DTLN-aec 128 on the beam output (dtln_aec.py) -> Silero: the barge-in detector while the robot talks
  -> Segmenter: turns, barge events ("loud" = listen only, "speech" = audible pause)
```

Offline comparison on recordings from the robot (`~/roplay_data/g2_audio_1128`: robot-only,
user-only and a 50 s user-over-robot take). 17 user phrases (15 short) mixed over robot speech;
false triggers counted on 38 s of robot-only speech:

| front-end | short words caught (Silero) | false triggers | STT WER vs clean |
|---|---|---|---|
| mic mean, no AEC | 15/15 (it hears the robot) | 36 | 108% |
| ours: beam + RLS | 2/15 | 5 | **75%** |
| DTLN-aec 128 alone (vendor style) | 15/15 | 21 | 100% |
| **ours -> DTLN-aec 128** | **15/15**, median 0.10 s | **0** | 78% |

(The "false" triggers left on the chained output were all real user speech just before a robot
line.) Findings:

- Our RLS canceller removes 12-17 dB of echo (300-4000 Hz, noise-corrected). From zero it
  removes ~13 dB after ~4 s of robot speech, also on another session's audio, so it opens the
  mics after 4 s (was 10 s). An earlier "~1 dB across sessions" was a model that had not reached
  its ready threshold. Its state is saved and reloaded: copy the Thor's `mvdr_state.npz` to the
  voice board when moving the front-end there. Broadband "ERLE" is misleading here:
  the fan noise floor (~0.01 rms) dominates, and DTLN removes up to 40 dB of it too.
- DTLN-aec alone suppresses echo, fan noise **and the customer's words** in double talk (robot
  louder than the customer): on the real user-over-robot take Whisper only hallucinated. It is
  a detector input, never the STT input. Its numbers don't change with reference level (not a
  scaling or input-order bug; tensor order checked against the reference script).
- In the real Segmenter (replay): the energy trigger opens a listen-only turn at ~0.1 s; DTLN
  confirms speech and upgrades it to an audible pause for 15/17 words, median 0.22 s after onset
  (0/17 without DTLN).
- STT over the robot stays poor with every front-end (best WER 75%); still open.

Where it runs: `run.py --front thor --dtln <prefix>` (on the Thor, HAL capture) or
`--front board`: `front_board.py` on the voice board runs the whole chain and streams turns to
`front_link.BoardFront` on the Thor, which answers Smart Turn (GPU) end-of-turn questions and
pushes "reply paused" back. Latency is the same either way (~+5 ms for the link; DTLN alignment
+24 ms on the turn audio in both); the point is freeing the Thor's 3 user cores. Board cost
(one A76 core): beam + echo 2.4%, DTLN 128 9.9% (256: 17%, 512: 40%), Silero ~1% each.
Board setup: `front_board.sh` header (tflite-runtime 2.14 needs numpy<2, Silero via onnxruntime).
Not yet run on the robot.

## Robot description, sensors and calibration (2026-11-28, read-only)

- GDK 4.1.5 (built 2026-08-20). `~/app/share/genie_robot_description/urdf/G2_t2v2_crs/model.urdf`
  links to `/data/parameters/identify/urdf/...` = this unit's identified URDF; its joint origins
  equal the public model's. It adds `gripper_[lr]_center_joint` 0.14308 m along the flange z.
  `/data/parameters/identify/` also holds dynamics identification data (`dy_para_opt.yaml`, q/qd/tau
  samples); the package has vendor MJCF (`mjcf/G2_t2v2_crs_omnipicker_flat.xml`).
- `TF()` works now (60 frames incl. `odom`, wheels, `gripper_*_center_link`); it needs ~1 s after
  creation before `get_all_tf_from_base_link()` returns frames. `TF.get_tf_from_sensor(...)` gives
  factory mounts for 17 sensors ("XToY" = pose of X in Y): head RGBD/depth/stereo/fisheyes, hand
  RGBD (= wrist color), both LiDARs, IMUs.
- `Camera.get_camera_intrinsic(t)`: `.intrinsic` (fx fy cx cy) + `.distortion` (8, OpenCV k1 k2 p1
  p2 k3 0 0 0). Head color k1 -0.031 k2 0.036; wrist k1 -0.048 (wide); head depth none. Wrist
  depth types exist (`kHandRightDepth`) but no images arrive. Both wrist colors work (1280x1056 JPEG).
- `Lidar().get_latest_pointcloud(kLidarFront|kLidarBack, timeout_ms)`: ~20k points, 22 B each
  (x y z f32, reflectivity u8, tag u8, timestamp u64), sensor frame, 10 Hz (front `get_lidar_fps`
  read 0.0 while sweeps arrived). Mid-360: vertical -6..51 deg seen.
- `/data/parameters/identify/dy_para_opt.yaml`: identified arm link inertials + friction + torque
  sensor offsets; `data_files/<date>/dy-sample_{q,qd,tau}_{left,right}`: 80k rows at 1 kHz (CSV).
  `/data/parameters/hardware/arm_parameters.yaml`: gear ratios, effort coefficients, directions.
- `get_joint_states()` fields: position, velocity, effort (N*m; arms at rest read the gravity
  torque, +-0.02 noise), motor_current, motor_position, motor_velocity, mode, error_code.
- Video devices: head G300 color + depth, 5x ar0234, 2x imx185, 2x imx390.
- `ros2 topic list` from our login sees only `/rosout` + `/parameter_events` (any domain, with or
  without the GDK's DDS profile); the GDK Python calls are enough.
- Snapshot tool: `runtime/g2/twin_snapshot.py <dir>` (all of the above, read-only).

## Plan

The overall plan (scope, digital twin, phases, targets) lives in [`plan.md`](plan.md).

## Robot tests, in order (`runtime/g2/`)

1. `probe.py` — read-only: frames, intrinsics, EE poses, enum names, GPU tooling.
2. `gpu_gate.py` — wrist sine with and without GPU load (stand at the e-stop).
3. `gripper.py` — width ↔ angle table (done: 150 mm/rad); closing effort comes from the first real grasp.
4. `ee_nudge.py` — one ≤ 2 cm Cartesian move; aborts if the waist moves.
5. `character.py tts|led|nod`.
6. `cam_snap.py` — one head color + depth frame with joints.
7. `cam_fk.py` — head camera pose by FK, checked by projecting the flanges.

## Base driving -- first try (2026-11-28)

`Pnc.relative_move` (10 cm back, base_link; `runtime/g2/base_move.py`) was refused twice, even with
>= 30 cm clear around the chassis: the base didn't move (odometry 1 mm). From the vendor nav log
(`/data/logs/boot*/quark_navigation.log.INFO.*`; copy + config in `~/roplay_data/visit_1128/robot/navigation/`):
- The planner accepts it (straight path in `odom`), the four wheels switch to TO_OPTIMAL, then
  `StabilizationControllerOdom` says **"collision detected"** at once, waits
  `collision_max_wait_time_ms` 5000, and fails with error 350004 (fault module 2, code 5).
- All day: "Failed to lookup transform from base_link to map" (~18k times) -- the robot is not
  localized on a map (vendor: relocalize on the G02 Pad before navigating). Logged as "not fatal".
- The collision checker (`params/common/app.yaml`, `g02/robot_node.yaml`) tests a sphere model of
  the **whole robot incl. arms** (arm links inflated 5-10 cm, a 16 cm sphere per hand; config is for
  hand `o10_t2`, not the OmniPicker) against the 2-D costmap (LiDAR point-cloud layer, inflation 0.85 m;
  costmap frame = map). A per-LiDAR `RobotFilter` should remove the robot's own points first.
- Suspects, in order: (1) no map localization -> costmap/collision check unusable -> treated as a
  collision; (2) the arms out front (our snapshot: front LiDAR sees them at ~0.4 m) leak into the
  costmap and hit the arm spheres; (3) the hand model mismatch.
- `move_chassis` (remote control) runs a controller with `enable_collision_check: false` -- it
  would move, but with no obstacle stop; only with someone on the e-stop.
- Next: relocalize (or load a map) on the Pad and retry; retry with arms tucked; ask AgiBot.
- Odometry works (TF `odom`); `cancel_task` needs the task id; unplug the charger first
  (`charge_plug_insert_state`).

**Update after a robot restart (23:00): the base moves.** The same `relative_move` call now runs
(a brief "collision detected ... resolved" in the log, then success), so the earlier refusals were
a stuck state cleared by the restart, not the arms or the missing map. Measured (odometry, and
LiDAR scan matching of before/after sweeps, 0.2 cm fit):

| command | LiDAR | odometry | controller's own end error | time |
|---|---|---|---|---|
| 1 cm back | 0 (inside its goal tolerance; "succeeded" without moving) | 0 | 1.0 cm | 1.4 s |
| 10 cm back | **15.7 cm**, 0.0 cm sideways, 0.05 deg | 15.1 cm | 1.1 cm past | 3.6 s |
| 10 cm forward | **14.2 cm**, 0.3 cm sideways, 0.02 deg | 14.6 cm | 1.4 cm past | 2.2 s |

Straight and repeatable, but it **overshoots ~4-6 cm**: the controller stops ~1-1.5 cm past the
target, then the base rolls another ~3-4 cm while the wheels steer to their parking angle
(`TO_PARKING`, wheels to +-0.76 rad). Moves under ~1 cm are ignored. For docking: command
less than needed and close the last few cm with our own LiDAR / camera check (or ask AgiBot about
the parking roll and the goal tolerance). Odometry under-reads by ~0.5 cm on these.

**More runs (20 Hz odometry traces in `data/robot/g2_2026-11-28/base/*.json`):**
- 10 cm back -> 9.1 cm (stop-and-go, controller end error 1.5 cm short); 10 cm forward -> 15.4 cm in
  0.8 s, then stood still and failed ("collision wait time exceeded") wanting to back up.
- 10 cm sideways (left and right, crab): refused ("collision wait time exceeded"), < 0.3 cm moved.
- **The overshoot is in the drive, not the wheel parking** (odometry is flat after the stop). The
  controller's collision check flickers "detected" / "resolved" about once a second during a move;
  each "detected" brakes hard, each "resolved" goes again, so where it stops varies (9-16 cm for a
  10 cm command). Likely seeing the person at the e-stop next to the robot (ttc 0.5 s look-ahead) or
  its own arms. Re-test with nobody within ~1 m (wireless e-stop or the robot's own button from
  arm's length) and arms tucked; until then plan on +-6 cm and our own final correction.
- Then, with nobody within ~1.5 m: **7 of 7 moves refused** (back/forward/sideways), base didn't
  move -- the same "stuck collision" as before the restart, coming back right after a move that
  failed mid-way (fwd10_2). Only new LiDAR object: something ~0.6 m ahead / 0.4 m left, ~0.6 m up.
  So: a restart clears it, a failed move seems to bring it back. Ask AgiBot (logs in
  `~/roplay_data/visit_1128/robot/navigation/`); our runtime should treat "collision wait time
  exceeded" as "base blocked, ask for help", never retry in a loop.
