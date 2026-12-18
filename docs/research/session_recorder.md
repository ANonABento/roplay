# Session recorder (12-17, branch `session-recorder`)

One recorder per live session, one clock. It is the input for every learned-model track in
`fewer_models_1216.md` (section 3's table, section 4 step 1, section 5 "Do now"). Code: `roplay/recording/`.
Tools: `scripts/record/`. Tests: `tests/test_session_recorder.py`.

**Off by default.** `ROPLAY_RECORD=1` turns it on. It stays off until `scripts/record/thor_measure.py` has run on
the Thor. When off, nothing is imported and nothing is wrapped.

## What is recorded

Everything is on one clock: `time.monotonic()`, with the wall clock read at the same moment as the anchor
(`meta.json` `clock`). Every time in every file is seconds since that anchor.

| stream | where it comes from (tapped from outside, no edit in the owner's file) | file |
|---|---|---|
| mic, raw | `Segmenter.feed` (the HAL callback): all 6 channels, 4 mics + 2 speaker references | `audio/mic_raw.wav` + `.idx` |
| mic, beamformed / cleaned | `Segmenter._window`: the mono the VAD hears | `audio/mic.wav` + `.idx` |
| the robot's voice as played (echo reference) | `HalSpeaker._publish`: each 100 ms PCM chunk at its scheduled play time | `audio/tts.wav` + `.idx` |
| STT partials and finals | `listener.on_partial` / `on_final`, chained. Finals carry the backend, latency, turn id, begin/end, silence and end reason | `events.jsonl` `stt.partial` / `stt.final` |
| brain turns | `brain.hear` / `brain.see`: start (the words), end (each step's line, tool and status) | `brain.turn` |
| model requests and replies | the innermost decider's `open_chunks` / `decide`: what the model was really sent, frames included. Messages, tools, sampling params (model, temperature, max_tokens, stop, extra, dialect). Reply: content, tool calls, usage, first-token time, complete or cancelled | `llm.request` / `llm.reply`. The system prompt and tool list are stored once by hash (`brain/prompts`, `brain/tools`); images are stored as files (`brain/frames`) |
| tool calls and receipts | `brain.tb.call`: name, args, then status, say, data (gate and rehearsal verdicts, pick receipts are in `data`) | `tool.call` / `tool.result` |
| robot state, 30 Hz (`ROPLAY_RECORD_HZ`) | its own sampler thread, reads only. The 21-d G2 vector (`factory/episodes/adapter.py`), gripper efforts, head joints, base pose. On the real G2 it also records every joint's effort, from one GDK read | `robot/state.f4` + `state_t.f8` + `state.json` |
| head camera + depth | the sight lane's `frames` / `depth`: frames it reads anyway (no second camera owner) | `video/head.mkv` + `.idx`, `video/head_depth.u16` |
| twin cameras | `robot.camera_frame` (frames anyone renders), or a poll at a set rate (`ROPLAY_RECORD_CAMS`, twin only) | `video/<cam>.mkv` |
| operator | `SystemState` mode / why / changed_at (console PAUSE / RESUME / STOP / Go / muted), read by the writer | `operator.system` |
| barge-ins | `Interrupt.cuts` (time, why, source, words, the job it cut), read by the writer | `barge.cut` |
| log lines | a handler on `roplay`: gate and rehearsal verdicts, receipts, `[voice] barge/system/tool/...`, process lines | `log` |
| models, persona | `slot=model@version` (`session_models`), persona id, role, arm. The persona prompt's version is its hash: the `brain/prompts/<sha>.json` name each request points at | `meta.json` |
| outcome labels | slots, filled later: success, quality 1-5, mistake segments, operator corrections, notes | `labels.json` (`session.py label`) |

**Where:** `~/roplay_data/sessions/<YYYYmmdd_HHMMSS_scenario>/`, or `ROPLAY_RECORD_DIR`. Nothing is sent off the
machine. The recorder never uploads or links to anything.

**Hooks** (`roplay/runtime/g2/voice/run.py`):
- `_record(table, scenario, args)` sits beside the M0 `_observe`, before `_close_on_exit`. The session's close then
  also closes the recorder.
- `_record_voice(seg, out, listener)` runs once per process. Its samples go to the current session's recorder; while
  the process is parked between sessions they are dropped.
- `_record_watch(system, interrupt)` runs once per session.

Nothing is wrapped on a 100 Hz control path or a stop path:
- not the servo tick, the gesture stream or the glance tick;
- not the reflex, the gate, the dead-man, `GestureRunner.stop`, or the Interrupt's and SystemState's hooks.

Operator actions and barge-ins are read by the writer thread (attribute reads), not hooked.

**People are recorded.**
- The console shows **● REC** beside REAL / TWIN while a recorded session runs. It comes from the voice process's
  `recording` step, which also appears on the Starting list.
- Retention: `ROPLAY_RECORD_KEEP_DAYS` (default 14) and `ROPLAY_RECORD_MAX_GB` (default 50) are applied when a session
  starts, on a background thread. A folder holding a `keep` file is never pruned.
- `scripts/record/session.py delete <id>` deletes a session now. It only deletes a folder directly under the
  sessions root that holds a `meta.json`.

## Format

- **Session folder** (source of truth, exact times): `meta.json`, `labels.json`, `events.jsonl` (the sidecar), plus:
  - `audio/`: 16-bit WAV per stream, plus an index per received chunk (t, first sample, n);
  - `robot/`;
  - `video/`;
  - `brain/`.
- Audio times:
  - Continuous streams (the mics) map sample to time with a straight-line fit over the chunk times (the sample clock),
    shifted to the earliest-arriving chunks, since a delay can only add.
  - The TTS stream maps each chunk by its own play time.
- Video is H.264 in Matroska, encoded in a separate process, so a session that is cut short still plays. The encoder
  is picked once per machine and cached in `<sessions>/.encoder.json`:
  - `nvv4l2` (GStreamer NVENC, Jetson), then `nvenc` (ffmpeg), then `videotoolbox` (Mac): none of these use the CPU;
  - then `x264` and `jpeg`: these encode on the CPU and are logged as a red flag.
  - `ROPLAY_RECORD_ENCODER` forces one (`off`: no video).
- **The robot part as LeRobot v3.0:**
  - `session.py export-lerobot <id> <out> [--fps 30] [--from --to]` (`roplay/recording/lerobot3.py`) writes one
    episode in the layout abw_to_lerobot.py's lerobot 0.7 writes (`data/chunk-000/file-000.parquet`,
    `videos/<key>/chunk-000/file-000.mp4`, `meta/info.json` v3.0, `meta/episodes/...`, `meta/tasks.parquet`,
    `meta/stats.json`).
  - The episode's sidecar goes in `sidecar/episode_000000.jsonl`, with `t` = seconds from the episode start, plus the
    brain blobs.
  - Frame k is at t0 + k/fps. The state is interpolated at that time. `action[k]` = `state[k+1]`: the measured next
    pose, because a live session has no planner command for every joint. The video frame is the newest one at or
    before that time; `meta/roplay_session.json` records how stale each frame got.
  - Parquet needs pyarrow, which the Mac venv lacks. There the tables are staged, and
    `session.py finish-parquet <out>` writes the parquet files where pyarrow is installed. Checked here with
    `uv run --with pyarrow --with pandas`: `pd.read_parquet` reads the tasks with the task text as the index, the way
    LeRobot does.
- **Dreaming replay set:** `session.py export-dream <out.jsonl> <ids...>` (`roplay/recording/dream.py`) writes one
  case per model request:
  - the messages and tools exactly as sent (the system prompt text, the state block, images re-inlined as the same
    data URLs; tested byte-identical);
  - the params and the reply;
  - the turn's context: the STT final, receipts, barge-ins and operator actions inside it;
  - labels, models and persona.
  - `replay_body(case, model=...)` gives the request body to send a teacher.
- **Inspect:** `session.py inspect <id>` (`roplay/recording/sync.py`) reports:
  - per stream: the real rate, the sample clock's drift, chunk jitter, sample intervals and gaps;
  - per brain turn, the chain on the one clock: request, first token, tool call, first joint move, first TTS audio;
  - per utterance: words to first audio and words to first move.

## Sync error (measured)

**Fake session with ground truth** (`roplay/recording/fake_session.py`, `test_sync_accuracy_fake_session`). Every
source runs in real time on its own thread through the live taps and plants one marker at a time it notes itself.
The error is the recovered time minus the truth:

| marker | error, two runs on the Mac | bound | what it is |
|---|---|---|---|
| speaker click (TTS stream) | -0.05 ms, -0.48 ms | 1 ms | the speaker's own play schedule moved onto the clock |
| mic impulse, raw 6 ch | +1.0 ms, +1.2 ms | 10 ms | chunks arrive 0-5 ms late (simulated jitter) plus the Mac's sleep overshoot; the earliest-arrival fit removes the jitter, so what is left is the source's constant delivery delay |
| mic impulse, beamformed | +1.0 ms, +1.2 ms | 10 ms | same sample clock |
| joint step (50 Hz sampler) | +10.8 ms, +14.3 ms | ≤ 1 period + 5 ms | sampling quantisation: on average half a period |
| camera frame vs. the read that got it | +0.03 ms, +0.05 ms | 2 ms | a frame is timed at its read |
| camera frame vs. the flash itself | +25.9 ms, +30.5 ms | 1/15 s + 20 ms | plus the camera's own 15 Hz read period |
| model request | +0.03 ms, +0.11 ms | 5 ms | |

The recorder adds well under 1 ms to any stream. What remains is each source's own quantisation: the sampler period,
the camera read period, and the HAL transport latency below.

**Twin social session** (`test_twin_social_session_recorded_byte_identical_and_exported`, `scripts/record/demo_session.py`).
The setup:
- the twin arm in real time;
- a scripted brain;
- `act` = a small arm move at the 0.3 rad/s cap (the twin refuses the real clips' 1.5 rad/s);
- a stand-in HalSpeaker publishing tone per spoken piece.

Results:
- Brain input with the recorder on vs. off: byte-identical (system prompt, tools, state block, every message the
  decider got).
- The demo session (5 s, three turns) read back as one LeRobot v3 episode: 151 frames at 30 fps, state and action
  (151, 21), gripper effort, head, base, the head video, and 22 sidecar lines.
- Chains from `inspect`:
  - tool call to first joint move: 24 ms and 32 ms (within one 30 Hz sample);
  - TTS onset to the arm's first move: -0.60 s and -0.41 s. The line is spoken before the scripted `act` runs.

**Not measurable without the robot:** the HAL's own capture and playback latency. The mic's times are its arrival
times, and the TTS times are when chunks were handed to the HAL. Both carry a constant HAL offset.
`thor_measure.py --loopback` measures it (a click through the speaker, found on the raw capture's reference channel).
Subtract it in the reader once it is known.

## Cost

Mac, `scripts/record/thor_measure.py --seconds 30`. The synthetic live load:
- mic: 6-channel 16 kHz in 20 ms chunks, plus the beamformed mono;
- TTS chunks;
- 30 Hz state;
- head camera at 15 Hz, 640x400;
- 2 model requests per second, each with a 6 kB system prompt and 12 messages;
- 20 log lines per second.

| what | Mac (M-series Air, shared) | Thor estimate (2-3x slower per core) |
|---|---|---|
| whole process CPU added (hooks + writer + sampler), recorder on vs off | **+0.92 % of one core** (0.45 -> 1.37 %) | ~2-3 % of one core |
| writer thread | 0.53 % of one core | ~1.5 % |
| state sampler, 30 Hz | 0.30 % of one core; read 0.07 ms p50 / 0.13 ms p99 (fake robot) | GDK read cost unmeasured (`--gdk`) |
| video encoder process, 640x400 at 15 Hz (random-noise frames: the worst case) | videotoolbox 4.5 %; x264 9.0 % (CPU); jpeg on the writer thread 2.9 % | NVENC: ~0 CPU if nvv4l2 / nvenc work; x264 ~20-30 % of one core: red flag |
| memory | +0.5 MB RSS; queue peak 40 items / 2.4 MB | same (bounded: 50k items, 90 frames) |
| disk | 30 MB/min (all streams incl. 6-ch raw mic and noise video at ~14 MB/min) | same |
| a brain turn | 0.158 -> 0.182 ms median (**+0.024 ms per turn**) | < 0.1 ms |
| hook cost | audio chunk 2.4-4.3 us, event 0.6-1.1 us, mic feed tap +3.6-18 us per 20 ms chunk | ~3x |

Source: `scripts/record/thor_measure.py`. The figures are from one 30 s run on a Mac other sessions were using, so
treat them as order of magnitude.

**Thor estimate.** The Thor's cores are roughly 2-3x slower than this Mac's for Python:
- The writer thread and the sampler should stay well under 5 % of one core, at nice 15 and nice 10.
- The hooks add microseconds on the threads they touch (measured above). A brain turn gains under 1 ms (see
  `turn` above).
- The video encode is on NVENC if `nvv4l2` or `nvenc` works. If neither works, x264 at 640x400 and 15 Hz costs about
  10-20 % of one core in its own nice-19 process. That is the red flag to settle on the robot day.

**Disk:**
- Audio dominates: raw 6 ch is 11.5 MB/min, beamformed mono 1.9 MB/min, TTS 1.9 MB/min while speaking.
- `ROPLAY_RECORD_RAW_MIC=0` drops the 6-channel raw stream. `session.py compact <id>` turns WAV into FLAC offline,
  never during a session.
- Video at 2 Mbit/s is about 15 MB/min while the lane looks.

Memory is bounded:
- at most 50k queued items;
- at most 90 queued frames, dropped and counted beyond that;
- measured peak queue in the table.

## How each track consumes it

- **Dreaming.**
  1. `export-dream` over the night's sessions gives the replay set.
  2. Each case's `messages` + `tools` go to the teacher with `replay_body`. The reply is scored against ours on the
     brain bench (`bakeoff.py` / `jobbench.py` scoring) and against labels and receipts where they exist.
  3. Fine-tune the small brain on the teacher's answers; keep it only if the bench improves.
  4. Variations (other items, accents, changes of mind) are made from the case's state block and words. A cancelled
     request (`reply.complete = false`) is skipped or down-weighted.
- **Our own speech model.** Training pairs come from the recorded audio:
  - Input: `audio/mic_raw` (the 4 mics as heard on the robot) and `audio/mic` (beamformed), cut by the `stt.final`
    begin/end times.
  - Echo reference: the robot's own voice, from `audio/tts` (as played) and channels 4-5 of `mic_raw` (the hardware
    reference). Use these for overlap, barge-in and AEC training.
  - Text: the STT finals, corrected by hand for the gate set. The gate set is real played-through-the-robot turns,
    kept out of training.
- **A learned pick policy.** `export-lerobot` over each pick's time range (from the `tool.call fetch` to its
  `tool.result`) gives LeRobot v3 episodes:
  - the head and wrist video, the 21-d state, and action = next state;
  - the task text from the STT final;
  - the outcome from `labels.json` and the receipt.

  Merge the episodes with the factory's teacher episodes (v2.1 converter) and the vendor teleop episodes. RLDX reads
  v2.1: convert v3 to v2.1, or keep the factory route, until its loader takes v3.
- **Audio-in brain in shadow.** Each `llm.request` already sits beside the turn's audio on the same clock: the
  `stt.final` begin/end times cut the audio. For a shadow model, feed the cut audio plus the request's state block,
  and compare its decision with `llm.reply`.

## What is still missing

- **Thor numbers** (`thor_measure.py --gdk --loopback`), all to measure before `ROPLAY_RECORD` defaults on:
  - which encoder works (nvv4l2 / nvenc);
  - process CPU and RSS with the recorder on vs. off;
  - the GDK read cost per 30 Hz sample;
  - the HAL speaker-to-capture latency.
- **Wrist cameras on the real robot.** The voice process owns only the head camera; recording the wrists needs a
  camera-owner change (A2). In the twin they are recorded via `camera_frame` / `ROPLAY_RECORD_CAMS`.
- **The eyes' looks** (cleanup scenario) are not re-encoded. They already save their frames under their look id,
  and the log tap records the look id and stage times. Link them by id.
- **Base pose** comes from `drive.pose()` only when the session has a base driver. The nav lane's own pose stream is
  not tapped (the nav files belong to another session).
- **Commanded joints** (`action` as the planner meant it) on the real robot. The LeRobot export uses the measured
  next state. A tap on `RealG2.servo` would be on the 100 Hz path, so it is left out on purpose.
- **Teleop takeover** shows up only as log lines and system modes. There is no structured "operator took over" event
  yet: the teleop path writes its own episodes (`factory/teleop/recording.py`).
- **A labelling tool UI.** Labels are set from the CLI today (`session.py label`). Suggested corrections from
  `barge.cut` and `operator.system` are not pre-filled yet.
- **GDK reads from a second thread.** The sampler calls `get_joint_states` / `get_end_state` from its own thread in
  the voice process. The head feed already reads joints from the sight lane's thread, so this is not new, but the cost
  and contention are unmeasured (`--gdk`).
- **The twin camera poll** (`ROPLAY_RECORD_CAMS`) renders from its own thread, beside the physics. It is opt-in and
  twin only. On the Mac twin it got about 1 frame/s, so the demo's video is sparse.
- **Logging side effect, when on.** The log tap is a handler on `roplay`. In a process with no logging configured,
  Python's last-resort stderr output for warnings stops: there is now a handler. `run.py` configures logging, so the
  voice process is not affected.
- **A check with LeRobot's own loader.** The v3 layout follows lerobot 0.7's writer and this repo's v3 reader. It has
  not been opened with `LeRobotDataset` (the lerobot package is not installed on this Mac; the 5090 has it).
